import glob
import json
import logging
import os
import re
import zipfile
from collections import OrderedDict
from pathlib import Path

import torch

from rvc.models.state_dict_keys import to_legacy, to_parametrized, weight_norm_style
from rvc.runtime import train_config_path
from rvc.train.atomic_save import save_torch_atomic

logger = logging.getLogger(__name__)


def save_checkpoint(model, optimizer, learning_rate: float, epoch: int, path: str,
                    scaler=None):
    """保存训练 checkpoint（{model, iteration, optimizer, learning_rate, scaler}），原子写。

    scaler 是可选的：fp32 训练没有 GradScaler。
    保存它是因为 fp16 的损失缩放倍率要靠逐 batch 折半才收敛（默认 65536 对
    fp16 上限 65504 没有余量），不存就每次续训都从 65536 重新预热、白烧
    前几个 batch。整个 state 只有几个标量，体积可忽略。
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_torch_atomic(path, {
        "model": model.state_dict(),
        "iteration": epoch,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "learning_rate": learning_rate,
        "scaler": scaler.state_dict() if scaler is not None else None,
    })


def save_checkpoint_pair(g_model, g_opt, d_model, d_opt, learning_rate: float,
                         epoch: int, g_path: str, d_path: str, scaler=None):
    """成对保存 G/D checkpoint。

    先写完两个 .tmp 再连续 os.replace——把「G 已落、D 未落」的中断窗口从
    一次 torch.save（数十秒）压缩到两次 replace（微秒）。若中断仍恰好落在
    替换之间，会留下单边孤儿 .pth 与 *.pairtmp 残骸，由
    prune_orphan_checkpoints 在下次训练前一并清理。

    scaler 是 G/D 共用的一个实例，两个文件里存的是同一份拷贝（几字节）。
    """
    save_checkpoint(g_model, g_opt, learning_rate, epoch, g_path + ".pairtmp", scaler)
    save_checkpoint(d_model, d_opt, learning_rate, epoch, d_path + ".pairtmp", scaler)
    os.replace(g_path + ".pairtmp", g_path)
    os.replace(d_path + ".pairtmp", d_path)


def load_checkpoint(path: str, model, optimizer=None, scaler=None):
    """加载训练 checkpoint（{model, iteration, optimizer, learning_rate, scaler}）。

    权重必须**完全匹配**：缺键、多键、形状不符都直接 raise。跳过不匹配的权重
    只会得到一个半随机模型，而续训日志上看不出任何异样。

    scaler 缺省不恢复（fp32 训练本就没有）。

    传了 optimizer 但文件里没有优化器状态时直接 raise：官方预训练底模
    （f0G40k.pth）和导出模型都只有权重，按续训接下去等于把 Adam 动量清零、
    lr 时间表从头算，而日志上看不出任何异样。
    """
    # 安全前提：训练 checkpoint 由本流程 torch.save 产出，来源可信，故 weights_only=False。
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    saved_optimizer = checkpoint.get("optimizer")
    if optimizer is not None and saved_optimizer is None:
        raise RuntimeError(
            f"checkpoint 不含优化器状态，不能按续训载入: {path}\n"
            "它多半是预训练底模或导出模型；从底模开始训请用「预训练底模」选项"
            "（只加载权重），导出模型要先在训练里产出对应 checkpoint")
    if optimizer is not None and saved_optimizer is not None:
        optimizer.load_state_dict(saved_optimizer)
    saved_scaler = checkpoint.get("scaler")
    if scaler is not None and saved_scaler is not None:
        scaler.load_state_dict(saved_scaler)
    return checkpoint["learning_rate"], checkpoint["iteration"]


CHECKPOINT_DIR_NAME = "4_checkpoints"


def checkpoints_dir(exp_dir: str | Path) -> Path:
    return Path(exp_dir) / CHECKPOINT_DIR_NAME


def _epoch_extractor(pattern: str):
    regex = re.compile(pattern)

    def extract(path):
        match = regex.search(str(path))
        return int(match.group(1)) if match else -1

    return extract


checkpoint_epoch = _epoch_extractor(r"_(\d+)\.pth$")
exported_epoch = _epoch_extractor(r"_e(\d+)\.pth$")


def recorded_epoch(path) -> int:
    """checkpoint 里记录的 epoch（权威），读不到时回退文件名序号。

    文件名里的数字不一定是 epoch：上游把它写成 global_step（`G_1560.pth`
    里 iteration 是 20），`if_latest` 模式下干脆固定写 `G_2333333.pth`。
    按文件名排序/取最大值会把这类文件当成最新或最旧，续训起点、向导的
    「已训到 epoch N」、淘汰顺序会一起错位。

    读的是 map_location="meta"：只解析 pickle 不落张量（50MB 文件约 50ms），
    与文件体积基本无关。
    """
    try:
        state = torch.load(path, map_location="meta", weights_only=False)
        return int(state["iteration"])
    except KeyError:
        return checkpoint_epoch(path)


def _checkpoint_order(path):
    return (recorded_epoch(path), checkpoint_epoch(path))


def latest_checkpoint_path(dir_path: str, prefix: str):
    paths = glob.glob(os.path.join(dir_path, f"{prefix}_*.pth"))
    if not paths:
        return None
    return max(paths, key=_checkpoint_order)


def prune_keep_latest(dir_path, pattern: str, keep: int, epoch_of=checkpoint_epoch) -> list:
    """按 epoch 序号淘汰旧文件，只保留最新 keep 组；返回被删除的路径列表。"""
    if keep < 1:
        return []
    directory = Path(dir_path)
    if not directory.is_dir():
        return []
    files = [p for p in directory.glob(pattern) if epoch_of(p) >= 0]
    files.sort(key=epoch_of)
    removed = files[:-keep]
    deleted = []
    for path in removed:
        try:
            path.unlink()
        except OSError:
            # Windows 下文件可能被杀毒/索引器短暂占用；淘汰失败只降级不崩训练
            logger.warning("checkpoint 淘汰失败（跳过）: %s", path)
            continue
        deleted.append(path)
    return deleted


def prune_orphan_checkpoints(exp_dir: str | Path) -> int:
    """删除孤儿 checkpoint 与中断残留的临时文件，返回删除数。

    孤儿（只有 G 或只有 D）会同时污染淘汰逻辑（新训低 epoch 被删、陈旧孤儿永存）
    与续训起点（_detect_ckpt_epoch 按 min(G, D) 取 epoch），必须在检测前清理。

    临时文件（*.pairtmp / *.pairtmp.tmp）是成对保存被中断的残骸：它们不以 .pth
    结尾，G/D 配对扫描对它们完全盲，每中断一次就泄漏 1~2 个模型大小的文件
    （G + 优化器状态，数百 MB 级），随中断次数线性累积。任何 pairtmp 都无保留价值。
    """
    directory = checkpoints_dir(Path(exp_dir))
    if not directory.is_dir():
        return 0

    removed = 0
    for tmp in directory.glob("*.pairtmp*"):
        try:
            tmp.unlink()
            removed += 1
        except OSError:
            logger.warning("中断残留文件删除失败（跳过）: %s", tmp)

    def _by_epoch(prefix: str) -> dict:
        return {
            checkpoint_epoch(p): p
            for p in directory.glob(f"{prefix}_*.pth") if checkpoint_epoch(p) >= 0
        }

    g, d = _by_epoch("G"), _by_epoch("D")

    def _drop(path) -> None:
        nonlocal removed
        try:
            path.unlink(missing_ok=True)
            removed += 1
        except OSError:
            # 与上面 *.pairtmp 一致：Windows 下被占用时只告警，不让清理失败
            # 掀翻整个训练启动流程
            logger.warning("孤儿 checkpoint 删除失败（跳过）: %s", path)

    for e in set(g) - set(d):
        _drop(g[e])
    for e in set(d) - set(g):
        _drop(d[e])
    if removed:
        logger.warning("清理孤儿 checkpoint / 中断残留: %d 个", removed)
    return removed


def load_train_json(sr: int):
    path = train_config_path(sr)
    return json.loads(path.read_text(encoding="utf-8"))


def export_model(state_dict, sr: int, config: dict, epoch: int, output_path: str):
    """导出推理可用模型：剥离 enc_q、权重转 fp16，附带 config/sr/version 元数据。"""
    weights = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("enc_q"):
            continue
        weights[key] = value.detach().cpu().half()
    # 落盘用 legacy weight_norm 命名（weight_g/weight_v），与本仓库已有模型文件、
    # 上游工具一致。加载侧两种命名都能读（ParametrizationList 自带键名映射）。
    weights = to_legacy(weights)
    model_config = build_model_config(sr, config)
    name = re.sub(r"_e\d+$", "", Path(output_path).stem)
    ckpt = {
        "weight": weights,
        "config": model_config,
        "info": name,
        "sr": f"{sr // 1000}k",
        "f0": 1,
        "version": "v2",
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_torch_atomic(output_path, ckpt)


def merge_models(path_a: str, path_b: str, ratio: float, output_path: str):
    """按 ratio 加权合并两个同架构模型（config 不同则拒绝）；独有权重原样保留。"""
    # 安全前提：两个待合并模型均由用户提供或本流程导出，来源可信，故 weights_only=False。
    ckpt_a = torch.load(path_a, map_location="cpu", weights_only=False)
    ckpt_b = torch.load(path_b, map_location="cpu", weights_only=False)
    if ckpt_a["config"] != ckpt_b["config"]:
        raise ValueError("两个模型架构不一致（config 不同），无法合并")
    merged = OrderedDict()
    # 两个来源可能一个 legacy 一个 parametrized（上游模型 vs 本流程导出的文件）。
    # 这里是两份字典按裸键名取交集，没有 torch 的键名映射层，不归一化同一层就会
    # 被当成两个不同的键：权重不参与平均，结果还同时带两套键名。
    style_a = weight_norm_style(ckpt_a["weight"])
    style_b = weight_norm_style(ckpt_b["weight"])
    if {style_a, style_b} == {"legacy", "parametrized"}:
        logger.info("合并的两个模型 weight_norm 命名不同（%s / %s），已归一化后比较",
                    style_a, style_b)
    weight_a = to_parametrized(ckpt_a["weight"])
    weight_b = to_parametrized(ckpt_b["weight"])
    for key in weight_a:
        if key in weight_b:
            merged[key] = (weight_a[key].float() * ratio
                           + weight_b[key].float() * (1 - ratio)).half()
        else:
            merged[key] = weight_a[key]
    for key in weight_b:
        if key not in merged:
            merged[key] = weight_b[key]
    ckpt = {
        "weight": to_legacy(merged),
        "config": ckpt_a["config"],
        "info": Path(output_path).stem,
        "sr": ckpt_a["sr"],
        "f0": ckpt_a.get("f0", 1),
        "version": ckpt_a.get("version", "v2"),
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    save_torch_atomic(output_path, ckpt)


def _zip_archive_name(path: str):
    with zipfile.ZipFile(path) as z:
        for n in z.namelist():
            if n.endswith("data.pkl"):
                return n.split("/")[0]
    return None


def inspect_model(path: str) -> str:
    """检视模型：返回多行摘要（模型信息 / zip 原名 / 大小 / 采样率 / 版本 / F0）。"""
    # 安全前提：仅检视用户提供的模型文件，来源可信，故 weights_only=False。
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    lines = []
    archive = _zip_archive_name(path)
    # 首行优先展示 info；info 为空时回退 zip 原名 / 文件 stem
    model_info = str(ckpt.get("info", "")).strip()
    name = model_info if model_info else (archive if archive else Path(path).stem)
    lines.append(f"模型信息: {name}")
    # zip 归档原名独立成行——info 为空时与首行可能重复，属可接受冗余，不得省略。
    # archive=None（非 zip 打包）时该行如实显示 None。
    lines.append(f"zip 原名: {archive}")
    sr = ckpt.get("sr", "unknown")
    version = ckpt.get("version", "unknown")
    f0 = ckpt.get("f0", 1)
    file_size_mb = Path(path).stat().st_size / (1024 * 1024)
    lines.append(f"文件大小: {file_size_mb:.1f} MB")
    lines.append(f"采样率: {sr}")
    lines.append(f"版本: {version}")
    lines.append(f"F0 支持: {'是' if f0 == 1 else '否'}")
    return "\n".join(lines)


# 导出 config 的 segment_size（帧）：与上游 RVC 导出 config 的固定值一致。
# 推理端不使用该值（实时按 block_time 动态计算），仅为保持 config 结构完整可加载。
_MODEL_CONFIG_SEGMENT_SIZE = 32


def build_model_config(sr: int, config: dict):
    mel_config = config["data"]
    model = config["model"]
    return [
        mel_config["filter_length"] // 2 + 1,
        _MODEL_CONFIG_SEGMENT_SIZE,
        model["inter_channels"],
        model["hidden_channels"],
        model["filter_channels"],
        model["n_heads"],
        model["n_layers"],
        model["kernel_size"],
        model["p_dropout"],
        model["resblock"],
        model["resblock_kernel_sizes"],
        model["resblock_dilation_sizes"],
        model["upsample_rates"],
        model["upsample_initial_channel"],
        model["upsample_kernel_sizes"],
        model["spk_embed_dim"],
        model["gin_channels"],
        sr,
    ]
