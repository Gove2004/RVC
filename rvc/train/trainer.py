"""RVC 训练器 — 封装数据加载、模型训练、检查点保存与导出。

支持进度/日志/loss 回调，供训练命令行向导（rvc.train.cli）调用。
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from rvc.core.config import TrainConfig
from rvc.core.constants import (
    TRAIN_GRAD_SCALER_INIT_SCALE_DEFAULT,
    TRAIN_NUM_WORKERS_DEFAULT,
    TRAIN_PREFETCH_FACTOR_DEFAULT,
    TRAIN_SAMPLE_CACHE_BYTES_DEFAULT,
)
from rvc.models.synthesizer import SynthesizerTrnMsNSFsid
from rvc.nn import vits_blocks
from rvc.nn.discriminator import MultiPeriodDiscriminatorV2
from rvc.runtime.paths import MODELS_DIR
from rvc.train.checkpoint import (
    checkpoints_dir,
    exported_epoch,
    export_model,
    latest_checkpoint_path,
    load_checkpoint,
    load_train_json,
    prune_keep_latest,
    recorded_epoch,
    save_checkpoint_pair,
)
from rvc.train.dataset import BucketSampler, TextAudioCollateMultiNSFsid, TextAudioLoaderMultiNSFsid
from rvc.train.losses import discriminator_loss, feature_loss, generator_loss, kl_loss
from rvc.train.mel_processing import mel_spectrogram_torch, spec_to_mel_torch


def _env_nonnegative_int(name: str, default: int) -> int:
    """读取训练侧整数环境变量；空值/非法值回退默认。"""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return int(default)
    try:
        return max(0, int(raw))
    except ValueError:
        return int(default)


def grad_scaler_init_scale() -> int:
    """GradScaler 初始倍率（可用 RVC_TRAIN_INIT_SCALE 覆盖，至少为 1）。

    torch 默认 65536 对这套损失偏大，会导致前若干 batch 全程溢出、
    optimizer.step() 被跳过（生成器实际不更新），见
    TRAIN_GRAD_SCALER_INIT_SCALE_DEFAULT 的说明。
    """
    return max(1, _env_nonnegative_int(
        "RVC_TRAIN_INIT_SCALE", TRAIN_GRAD_SCALER_INIT_SCALE_DEFAULT))


def ensure_epochs_left(start_epoch: int, epochs: int) -> None:
    """续训起点必须还有轮次可跑。

    总轮次填的是终点：checkpoint 已训到的 epoch ≥ 终点时循环一次都不进，原先
    只会在 train() 末尾报「训练在首个 epoch 前已停止」，看不出是总轮次没调高。
    外来的 checkpoint（上游模型动辄训到几百轮）最容易撞上这一条。
    """
    if start_epoch > epochs:
        raise RuntimeError(
            f"checkpoint 已训到 epoch {start_epoch - 1}，总轮次 {epochs} 不大于它；"
            f"续训请把总轮次设为 {start_epoch} 以上（填的是目标终点，不是新增轮数）")


def training_dataloader_options(device: str) -> dict:
    """返回 DataLoader 的低内存选项。

    `RVC_TRAIN_WORKERS=0` 可在 Windows/低内存机器上关闭 worker；默认保留两个
    worker。持久 worker 避免每个 epoch 重新 spawn，prefetch=1 限制排队 batch 的
    峰值内存。`RVC_TRAIN_CACHE_MB` 是整个训练进程的预算，会按 worker 数均分，
    设为 0 可关闭样本内存缓存。
    """
    workers = _env_nonnegative_int("RVC_TRAIN_WORKERS", TRAIN_NUM_WORKERS_DEFAULT)
    cache_mb = _env_nonnegative_int(
        "RVC_TRAIN_CACHE_MB", TRAIN_SAMPLE_CACHE_BYTES_DEFAULT // (1024 * 1024))
    total_cache_bytes = cache_mb * 1024 * 1024
    options = {
        "num_workers": workers,
        "pin_memory": str(device).startswith("cuda") and torch.cuda.is_available(),
        "mem_cache_bytes": total_cache_bytes // max(workers, 1),
    }
    if workers:
        # 显式指定 spawn：Linux 默认 fork，而 setup() 在创建 loader 之前就把模型
        # 搬上 CUDA 并初始化了上下文，fork 出的 worker 会继承这份半初始化状态
        # （训练卡死 / "Cannot re-initialize CUDA in forked subprocess"）。
        # 两个平台统一走 spawn，行为一致。
        options["multiprocessing_context"] = "spawn"
        options["persistent_workers"] = True
        options["prefetch_factor"] = _env_nonnegative_int(
            "RVC_TRAIN_PREFETCH", TRAIN_PREFETCH_FACTOR_DEFAULT) or 1
    return options


class Trainer:
    def __init__(self, train_config: TrainConfig, progress_callback=None, log_callback=None, loss_callback=None, batch_callback=None,
                 export_dir: str | Path | None = None, ffmpeg_exe: str | None = None):
        """训练器。

        Args:
            export_dir: 导出模型目录。默认 assets/models/；训练命令行向导
                传产物模型目录（显式参数，不要改模块全局）。
            ffmpeg_exe: ffmpeg 路径，下发给 Dataset 解码。默认 None = 用
                runtime 默认路径；训练命令行向导显式传环境体检的定位结果。
        """
        self.cfg = train_config
        self.progress_callback = progress_callback
        self.log_callback = log_callback
        self.loss_callback = loss_callback
        self.batch_callback = batch_callback
        self.export_dir = Path(export_dir) if export_dir else MODELS_DIR
        self.ffmpeg_exe = ffmpeg_exe
        self.stop_requested = False
        self.json_config = load_train_json(self.cfg.sr)
        self.train_cfg = self.json_config["train"]
        self.mel_config = self.json_config["data"]
        # use_spectral_norm 只属于判别器，不能混进生成器构造参数（基类虽有 **kwargs 吞掉，但保持干净）
        self.model_cfg = self.json_config["model"].copy()
        self.use_spectral_norm = bool(self.model_cfg.pop("use_spectral_norm"))
        self.segment_size = self.train_cfg["segment_size"] // self.mel_config["hop_length"]
        self.log_file = Path(self.cfg.exp_dir) / "train.log"

    def stop(self):
        """请求软停止：当前 epoch 跑完并保存后退出（再按一次 Ctrl+C 由 CLI 强退）。"""
        self.stop_requested = True

    def cleanup(self):
        """释放 GPU 资源（用于训练停止后回收显存）"""
        loader = getattr(self, "loader", None)
        iterator = getattr(loader, "_iterator", None)
        if iterator is not None:
            # persistent_workers 不会在最后一个 epoch 自动退出；显式关闭，避免
            # 训练结束后 Python 进程仍被 worker 持有（Windows spawn 尤其明显）。
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if shutdown is not None:
                shutdown()
            loader._iterator = None
        if loader is not None:
            self.loader = None
        for attr in ("synthesizer", "net_d", "optim_g", "optim_d", "scheduler_g", "scheduler_d"):
            if hasattr(self, attr):
                setattr(self, attr, None)
        torch.cuda.empty_cache()


    def _checkpoint_dir(self) -> Path:
        """本实验的 checkpoint 目录（避免与模块函数 checkpoint.checkpoints_dir 同名遮蔽）。"""
        return checkpoints_dir(self.cfg.exp_dir)

    def log(self, message: str):
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(message.rstrip() + "\n")
        if self.log_callback:
            self.log_callback(message)

    def setup(self):
        self._configure_seeds()
        self._build_models()
        self._resume_or_load_pretrained()
        self.scheduler_g = self._make_scheduler(self.optim_g)
        self.scheduler_d = self._make_scheduler(self.optim_d)
        self._build_dataloader()

    def _configure_seeds(self):
        seed = self.train_cfg["seed"]
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        # BucketSampler 让输入尺寸集中在少数几种 shape 上，benchmark 选核收益稳定
        torch.backends.cudnn.benchmark = True

    def _build_models(self):
        spec_channels = self.mel_config["filter_length"] // 2 + 1
        # 训练走 AMP autocast，权重保持 fp32（torch.amp 的推荐用法）；合成器
        # 构造函数只收架构参数，精度由外部 .half() 决定。
        self.synthesizer = SynthesizerTrnMsNSFsid(
            spec_channels,
            self.segment_size,
            **self.model_cfg,
            sr=self.cfg.sr,
        ).to(self.cfg.device)
        self.net_d = MultiPeriodDiscriminatorV2(self.use_spectral_norm).to(self.cfg.device)
        self.optim_g = torch.optim.AdamW(self.synthesizer.parameters(), self.cfg.learning_rate, betas=self.train_cfg["betas"], eps=self.train_cfg["eps"])
        self.optim_d = torch.optim.AdamW(self.net_d.parameters(), self.cfg.learning_rate, betas=self.train_cfg["betas"], eps=self.train_cfg["eps"])
        self.start_epoch = 1
        # GradScaler 必须先于恢复逻辑创建：它的损失缩放倍率存在 checkpoint 里，
        # 不恢复就要从初始倍率重新预热（每 batch 折半），等于每次续训白烧掉
        # 前几个 batch，还会先看到一段 inf/高 loss。
        init_scale = grad_scaler_init_scale()
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.cfg.fp16_run,
                                          init_scale=init_scale)
        if self.cfg.fp16_run:
            self.log(f"AMP 初始损失倍率: {init_scale}"
                     f"（溢出时自动折半；可用 RVC_TRAIN_INIT_SCALE 覆盖）")

    def _resume_or_load_pretrained(self):
        ckpt_dir = str(self._checkpoint_dir())
        latest_g = latest_checkpoint_path(ckpt_dir, "G")
        latest_d = latest_checkpoint_path(ckpt_dir, "D")
        if latest_g and latest_d:
            # scaler 只从 G 取：G/D 成对保存，存的是同一个实例的同一份拷贝。
            _, epoch_g = load_checkpoint(latest_g, self.synthesizer, self.optim_g, self.scaler)
            _, epoch_d = load_checkpoint(latest_d, self.net_d, self.optim_d)
            self.start_epoch = min(epoch_g, epoch_d) + 1
            ensure_epochs_left(self.start_epoch, self.cfg.epochs)
            self.log(f"恢复训练: epoch {self.start_epoch}（G={Path(latest_g).name} D={Path(latest_d).name}）")
        else:
            if self.cfg.pretrain_g:
                self._load_pretrained(self.synthesizer, self.cfg.pretrain_g, "G")
            if self.cfg.pretrain_d:
                self._load_pretrained(self.net_d, self.cfg.pretrain_d, "D")

    def _build_dataloader(self):
        filelist = str(Path(self.cfg.exp_dir) / "filelist.txt")
        loader_options = training_dataloader_options(self.cfg.device)
        dataset = TextAudioLoaderMultiNSFsid(
            filelist, self.mel_config,
            spec_cache_dir=Path(self.cfg.exp_dir) / "spec_cache",
            ffmpeg_exe=self.ffmpeg_exe,
            mem_cache_bytes=loader_options.pop("mem_cache_bytes"),
        )
        sampler = BucketSampler(dataset, self.cfg.batch_size)
        self.loader = DataLoader(
            dataset, batch_sampler=sampler,
            collate_fn=TextAudioCollateMultiNSFsid(), **loader_options,
        )
        if len(self.loader) == 0:
            raise RuntimeError("训练样本不足，无法组成 batch")

    def _make_scheduler(self, optimizer):
        """重建 lr 调度；checkpoint 没有 scheduler 历史时按当前 lr 反推基准 lr。

        构造时的 initial step 不会改 lr，但 `initial_lr` 缺了就 KeyError——带优化器
        状态、却没有 scheduler 历史的 checkpoint（上游早期/外部脚本产出的都有）
        因此接不上。按 `lr / gamma^last_epoch` 反推基准 lr，构造后 lr 恰好等于
        文件里存的 lr，后续按同一 gamma 继续衰减。
        """
        gamma = self.train_cfg["lr_decay"]
        last_epoch = self.start_epoch - 2
        for group in optimizer.param_groups:
            if "initial_lr" not in group:
                group["initial_lr"] = float(group["lr"]) / (gamma ** max(last_epoch, 0))
        return torch.optim.lr_scheduler.ExponentialLR(
            optimizer, gamma=gamma, last_epoch=last_epoch)

    def _load_pretrained(self, model, path: str, label: str) -> None:
        """加载预训练权重（必须完全匹配）。

        官方资产用 legacy weight_norm 键名（weight_g/weight_v），本项目模块用
        parametrizations.weight_norm；ParametrizationList 自带旧键名映射，直接装。
        键不匹配就当场 raise：半随机模型训完才发现，排查成本极高。
        """
        # 安全前提：预训练权重为随仓库分发的官方资产，来源可信，故 weights_only=False。
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"], strict=True)
        self.log(f"加载预训练 {label}")

    def train(self):
        self.setup()
        last_epoch = None
        for epoch in range(self.start_epoch, self.cfg.epochs + 1):
            if self.stop_requested:
                break
            try:
                loss_g, loss_mel, loss_kl, loss_fm, loss_d = self._train_epoch(epoch)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                raise RuntimeError(
                    f"显存不足（OOM）：请调小 Batch size（当前 {self.cfg.batch_size}）后重试。"
                    f"已清空缓存；若反复出现可同时减小 segment（配置于 assets/configs/ 的 json）"
                ) from None
            last_epoch = epoch
            self.scheduler_g.step()
            self.scheduler_d.step()

            # 每轮 loss 落盘（挂机复盘用，train.log 末尾追加）
            self.log(f"epoch {epoch:4d} | D {loss_d:.4f} | G {loss_g:.4f} | Mel {loss_mel:.4f} | KL {loss_kl:.4f} | FM {loss_fm:.4f}")

            if epoch % self.cfg.save_every_epoch == 0 or epoch == self.cfg.epochs or self.stop_requested:
                self._save(epoch)
            if self.progress_callback:
                self.progress_callback(epoch, self.cfg.epochs)
        if last_epoch is None:
            raise RuntimeError("训练在首个 epoch 前已停止")
        # 最终模型路径（已在 _save 中导出）
        return str(self.export_dir / f"{Path(self.cfg.exp_dir).name}_e{last_epoch}.pth")

    def _move_batch_to_device(self, batch):
        """搬到训练设备；TrainBatch 字段顺序即拷贝顺序（H2D 顺序冻结），勿调换。"""
        device = self.cfg.device
        phone = batch.phone.to(device, non_blocking=True)
        phone_lengths = batch.phone_lengths.to(device, non_blocking=True)
        pitch = batch.pitch.to(device, non_blocking=True)
        pitchf = batch.pitchf.to(device, non_blocking=True)
        spec = batch.spec.to(device, non_blocking=True)
        spec_lengths = batch.spec_lengths.to(device, non_blocking=True)
        wave = batch.wav.to(device, non_blocking=True).unsqueeze(1)
        sid = batch.sid.to(device, non_blocking=True)
        return phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, sid

    def _emit_loss(self, epoch: int, batch_idx: int, losses: dict) -> None:
        """上报单 batch loss；每 batch 都上报（消费方自行汇总/节流）——小数据集
        一个 epoch 可能只有几个 batch，任何门槛都会让整个 epoch 看不到 loss。"""
        if self.loss_callback:
            self.loss_callback({"epoch": epoch, "batch": batch_idx, **losses})

    def _train_epoch(self, epoch: int) -> tuple[float, float, float, float, float]:
        """训练一个 epoch，返回 (平均 G, Mel, KL, FM, D loss)"""
        self.synthesizer.train()
        self.net_d.train()
        total_batches = len(self.loader)
        g_sum = mel_sum = kl_sum = fm_sum = d_sum = 0.0
        loss_count = 0
        for batch_idx, batch in enumerate(self.loader, 1):
            if self.stop_requested:
                break
            phone, phone_lengths, pitch, pitchf, spec, spec_lengths, wave, sid = \
                self._move_batch_to_device(batch)
            with torch.amp.autocast("cuda", enabled=self.cfg.fp16_run):
                y_hat, ids_slice, _, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = self.synthesizer(phone, phone_lengths, pitch, pitchf, spec, spec_lengths, sid)
                mel = spec_to_mel_torch(spec, self.mel_config["filter_length"], self.mel_config["n_mel_channels"], self.cfg.sr, self.mel_config["mel_fmin"], self.mel_config["mel_fmax"])
                y_mel = vits_blocks.slice_segments(mel, ids_slice, self.segment_size)
                # 与上游逐字对齐：生成音频的 mel 在**关闭 autocast** 下用 fp32 算，
                # 再按训练精度落 half（fp16 matmul 的频谱会多一层舍入）
                with torch.amp.autocast("cuda", enabled=False):
                    y_hat_mel = mel_spectrogram_torch(
                        y_hat.float().squeeze(1),
                        self.mel_config["filter_length"], self.mel_config["n_mel_channels"],
                        self.cfg.sr, self.mel_config["hop_length"], self.mel_config["win_length"],
                        self.mel_config["mel_fmin"], self.mel_config["mel_fmax"])
                if self.cfg.fp16_run:
                    y_hat_mel = y_hat_mel.half()
                wave_slice = vits_blocks.slice_segments(wave, ids_slice * self.mel_config["hop_length"], self.train_cfg["segment_size"])
                y_d_hat_r, y_d_hat_g, _, _ = self.net_d(wave_slice, y_hat.detach())
                loss_disc = discriminator_loss(y_d_hat_r, y_d_hat_g)

            self.optim_d.zero_grad(set_to_none=True)
            self.scaler.scale(loss_disc).backward()
            self.scaler.unscale_(self.optim_d)
            self.scaler.step(self.optim_d)

            with torch.amp.autocast("cuda", enabled=self.cfg.fp16_run):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = self.net_d(wave_slice, y_hat)
                loss_mel = torch.nn.functional.l1_loss(y_mel, y_hat_mel) * self.train_cfg["c_mel"]
                loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, y_mask) * self.train_cfg["c_kl"]
                loss_fm = feature_loss(fmap_r, fmap_g)
                loss_gen = generator_loss(y_d_hat_g)
                loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl

            self.optim_g.zero_grad(set_to_none=True)
            self.scaler.scale(loss_gen_all).backward()
            self.scaler.unscale_(self.optim_g)
            self.scaler.step(self.optim_g)
            self.scaler.update()

            # 先取标量再共用：每次 .item() 都是一次 GPU→CPU 同步。每个标量只取
            # 一次，回调与 epoch 累计共用同一批值——分开各取一遍会让每 batch
            # 凭空多出好几次同步。
            loss_d_v = loss_disc.item()
            loss_g_v = loss_gen.item()
            loss_mel_v = loss_mel.item()
            loss_kl_v = loss_kl.item()
            loss_fm_v = loss_fm.item()

            self._emit_loss(epoch, batch_idx, {
                "loss_d": loss_d_v,
                # G = 纯对抗分量，与上游 train.py loss_gen 口径一致（可逐字段对表）；
                # loss_total（对抗+FM+Mel+KL 的 backward 总目标）由四个已取回的
                # 分量相加——它只是诊断量，再单独 .item() 一次等于白付一次同步，
                # 而两者差异在显示精度之外。
                "loss_g": loss_g_v,
                "loss_total": loss_g_v + loss_fm_v + loss_mel_v + loss_kl_v,
                "loss_mel": loss_mel_v,
                "loss_kl": loss_kl_v,
                "loss_fm": loss_fm_v,
            })

            if self.batch_callback:
                self.batch_callback(epoch, batch_idx, total_batches)

            g_sum += loss_g_v  # 纯对抗（loss_gen_all 不进 epoch 平均，口径同上）
            mel_sum += loss_mel_v
            kl_sum += loss_kl_v
            fm_sum += loss_fm_v
            d_sum += loss_d_v
            loss_count += 1

        n = max(loss_count, 1)
        return g_sum / n, mel_sum / n, kl_sum / n, fm_sum / n, d_sum / n

    def _save(self, epoch: int):
        """保存 checkpoint 并导出可用模型，随后按保留策略清理旧文件。"""
        ckpt_dir = self._checkpoint_dir()
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        save_checkpoint_pair(
            self.synthesizer, self.optim_g, self.net_d, self.optim_d,
            self.cfg.learning_rate, epoch,
            str(ckpt_dir / f"G_{epoch}.pth"), str(ckpt_dir / f"D_{epoch}.pth"),
            self.scaler,
        )
        self.log(f"保存 checkpoint: epoch {epoch}")

        # 只留最新 N 组（checkpoint 带 optimizer 状态，体积最大）
        keep_ckpts = max(self.cfg.keep_ckpts, 1)
        removed = []
        for prefix in ("G", "D"):
            removed += prune_keep_latest(ckpt_dir, f"{prefix}_*.pth", keep_ckpts,
                                         epoch_of=recorded_epoch)
        if removed:
            self.log(f"清理旧 checkpoint: {len(removed)} 个（每组保留最新 {keep_ckpts} 个）")

        # 同时导出可用模型到 export_dir（向导传产物模型目录，默认 assets/models/）
        exp_name = Path(self.cfg.exp_dir).name
        output = self.export_dir / f"{exp_name}_e{epoch}.pth"
        export_model(self.synthesizer.state_dict(), self.cfg.sr, self.json_config, epoch, str(output))
        self.log(f"导出模型: {output}")

        # 只清理本实验的 <exp>_e<N>.pth，不碰其他/合并出来的模型
        if self.cfg.keep_models > 0:
            gone = prune_keep_latest(self.export_dir, f"{exp_name}_e*.pth", self.cfg.keep_models, epoch_of=exported_epoch)
            if gone:
                self.log(f"清理旧导出模型: {len(gone)} 个（保留最新 {self.cfg.keep_models} 个）")
