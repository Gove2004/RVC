"""上游 checkpoint 续训契约 — 键名、文件名语义、参数注册顺序。

上游（Retrieval-based-Voice-Conversion-WebUI）的训练 checkpoint 与本仓库有
三处不同，任一处错都会让「拿上游 checkpoint 续训」静默走偏：

1. 权重名是 legacy weight_norm（weight_g/weight_v）——torch 的
   parametrizations 自带映射，strict 装载即可，不用手工改名；
2. 文件名里的数字是 global_step（`G_1560.pth` 里 iteration 是 20），
   `if_latest` 模式下干脆固定写 `G_2333333.pth`——epoch 只能从文件里读；
3. 参数注册顺序不同（上游 768 子类 `del self.enc_p` 再重建，把编码器排到
   末尾）——AdamW 的 state 按下标对齐，顺序不一致时权重对得上、动量却装
   到别的层上。
"""
import os
import tempfile
import unittest
from pathlib import Path

import torch

from rvc.core.config import TrainConfig
from rvc.models.state_dict_keys import to_legacy
from rvc.models.synthesizer import SynthesizerTrnMsNSFsid
from rvc.nn.discriminator import MultiPeriodDiscriminatorV2
from rvc.train.checkpoint import (
    latest_checkpoint_path,
    load_checkpoint,
    prune_keep_latest,
    recorded_epoch,
)
from rvc.train.trainer import Trainer, ensure_epochs_left

# 只影响规模，不影响键名与注册顺序
_MODEL_CFG = dict(
    inter_channels=8, hidden_channels=8, filter_channels=8, n_heads=2, n_layers=1,
    kernel_size=3, p_dropout=0.0, resblock="1", resblock_kernel_sizes=[3],
    resblock_dilation_sizes=[[1, 3, 5]], upsample_rates=[2, 2],
    upsample_initial_channel=16, upsample_kernel_sizes=[4, 4],
    spk_embed_dim=1, gin_channels=8,
)
_BASE_LR = 1e-4


def _build_g():
    return SynthesizerTrnMsNSFsid(513, 8, **_MODEL_CFG, sr=16000)


def _build_d():
    return MultiPeriodDiscriminatorV2(False)


def _touch(model, optimizer):
    """跑一次真实优化，让 optimizer.state 非空（空 state 测不出对齐）。"""
    loss = sum(p.float().pow(2).mean() for p in list(model.parameters())[:6])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


def _upstream_save(model, optimizer, epoch: int, path) -> None:
    """按上游 utils.save_checkpoint 的四个键 + legacy 键名落盘。"""
    torch.save({
        "model": to_legacy(model.state_dict()),
        "iteration": epoch,
        "optimizer": optimizer.state_dict(),
        "learning_rate": _BASE_LR,
    }, path)


class TestUpstreamCheckpointLoads(unittest.TestCase):
    def test_legacy_weight_norm_keys_load_strictly(self):
        """weight_g/weight_v 必须能直接装进 parametrize 过的模块。"""
        g = _build_g()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "G_20.pth"
            _upstream_save(g, torch.optim.AdamW(g.parameters(), _BASE_LR), 20, path)

            fresh = _build_g()
            missing, unexpected = fresh.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=False)["model"],
                strict=False)
            self.assertEqual(missing, [])
            self.assertEqual(unexpected, [])
            for key, value in g.state_dict().items():
                self.assertTrue(torch.equal(value, fresh.state_dict()[key]), key)

    def test_upstream_four_key_format_resumes(self):
        """上游四个键（无 scaler/scheduler）要能被 load_checkpoint 接住。"""
        g, d = _build_g(), _build_d()
        g_opt = torch.optim.AdamW(g.parameters(), _BASE_LR, betas=(0.8, 0.99), eps=1e-9)
        d_opt = torch.optim.AdamW(d.parameters(), _BASE_LR, betas=(0.8, 0.99), eps=1e-9)
        _touch(g, g_opt)
        _touch(d, d_opt)

        with tempfile.TemporaryDirectory() as tmp:
            g_path, d_path = Path(tmp) / "G_1560.pth", Path(tmp) / "D_1560.pth"
            _upstream_save(g, g_opt, 20, g_path)
            _upstream_save(d, d_opt, 20, d_path)

            g2, d2 = _build_g(), _build_d()
            g_opt2 = torch.optim.AdamW(g2.parameters(), _BASE_LR, betas=(0.8, 0.99), eps=1e-9)
            d_opt2 = torch.optim.AdamW(d2.parameters(), _BASE_LR, betas=(0.8, 0.99), eps=1e-9)
            lr_g, epoch_g = load_checkpoint(str(g_path), g2, g_opt2)
            lr_d, epoch_d = load_checkpoint(str(d_path), d2, d_opt2)

        self.assertEqual((lr_g, epoch_g), (_BASE_LR, 20))
        self.assertEqual((lr_d, epoch_d), (_BASE_LR, 20))
        self.assertEqual(min(epoch_g, epoch_d) + 1, 21, "续训起点是已训轮次 + 1")
        self.assertEqual(len(g_opt2.state), len(g_opt.state), "G 的动量必须全部恢复")
        self.assertEqual(len(d_opt2.state), len(d_opt.state), "D 的动量必须全部恢复")
        # 上游的学习率超参随 param_groups 一起恢复，不沿用本仓库配置文件
        self.assertEqual(g_opt2.param_groups[0]["betas"], (0.8, 0.99))
        # 动量按下标对齐：第 i 个参数的状态必须是同一个张量（optimizer.state 以
        # Parameter 对象为键，跨模型比较只能先按下标换成新模型的 Parameter）
        saved = list(g.parameters())
        for index, param in enumerate(list(g2.parameters())):
            if saved[index] not in g_opt.state:
                continue
            self.assertTrue(torch.equal(g_opt.state[saved[index]]["exp_avg"],
                                        g_opt2.state[param]["exp_avg"]), str(index))
            self.assertEqual(int(g_opt.state[saved[index]]["step"]),
                             int(g_opt2.state[param]["step"]), str(index))


class TestOptimizerlessCheckpointRejected(unittest.TestCase):
    """官方预训练底模/导出模型只有权重，按续训接下去会静默丢优化器状态。"""

    def test_pretrain_file_rejected_as_resume(self):
        g = _build_g()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "G_77.pth"
            torch.save({"model": to_legacy(g.state_dict()), "iteration": 77,
                        "learning_rate": _BASE_LR}, path)  # 上游底模就是这个形状
            with self.assertRaises(RuntimeError) as ctx:
                load_checkpoint(str(path), _build_g(),
                                torch.optim.AdamW(g.parameters(), _BASE_LR))
            self.assertIn("优化器状态", str(ctx.exception))

    def test_weights_only_load_still_allowed(self):
        """不传 optimizer 时就是纯权重装载（预训练流程走这条）。"""
        g = _build_g()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "G_77.pth"
            torch.save({"model": to_legacy(g.state_dict()), "iteration": 77,
                        "learning_rate": _BASE_LR}, path)
            fresh = _build_g()
            _, epoch = load_checkpoint(str(path), fresh, None)
            self.assertEqual(epoch, 77)


class TestSchedulerRebuildWithoutHistory(unittest.TestCase):
    """带优化器状态但没有 scheduler 历史的 checkpoint 必须能接上 lr。

    torch 的 ExponentialLR 在 last_epoch >= 0 时要求 param_groups 里有
    initial_lr（KeyError），而 initial_lr 只是上一次构造 scheduler 时留下的。
    外部产出的 checkpoint 没有它，续训不能在这里崩，也不能凭空多衰减一次。
    """

    def _trainer(self, tmp) -> Trainer:
        return Trainer(TrainConfig(exp_dir=str(Path(tmp) / "exp"), epochs=10),
                       export_dir=Path(tmp) / "models")

    def test_lr_preserved_then_decays_once(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        trainer = self._trainer(tmp.name)
        gamma = trainer.train_cfg["lr_decay"]
        trainer.start_epoch = 6  # 已训到 epoch 5

        model = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters(), lr=7e-5)
        _touch(model, opt)
        self.assertNotIn("initial_lr", opt.param_groups[0],
                         "用例前提：checkpoint 里没有 scheduler 历史")

        sched = trainer._make_scheduler(opt)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 7e-5, places=12,
                               msg="续训后的第一个 epoch 必须沿用文件里的 lr")
        opt.step()  # 换到 epoch 末再走调度（顺序与训练循环一致）
        sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 7e-5 * gamma, places=14,
                               msg="epoch 末只衰减一次")


class TestParameterOrderMatchesUpstream(unittest.TestCase):
    """AdamW 的 state 按 param_groups 下标对齐，注册顺序就是契约。

    上游 768 子类在 init 末尾 `del self.enc_p` 再重建，编码器因此排到最后；
    本仓库按同样顺序注册（dec, enc_q, flow, emb_g, enc_p）。把这个顺序改回去
    不会让任何权重装载失败，只会让续训后的动量错位——所以必须由用例钉住。
    """

    def test_encoder_is_registered_last(self):
        names = [name for name, _ in _build_g().named_parameters()]
        self.assertTrue(names[0].startswith("dec."), f"首参应属于 dec，实际 {names[0]}")
        first_enc_p = next(i for i, n in enumerate(names) if n.startswith("enc_p."))
        self.assertTrue(all(n.startswith("enc_p.") for n in names[first_enc_p:]),
                        "enc_p 之后不许再有其它模块的参数")

    def test_top_level_order(self):
        names = [name.split(".")[0] for name, _ in _build_g().named_parameters()]
        seen = []
        for name in names:
            if not seen or seen[-1] != name:
                seen.append(name)
        self.assertEqual(seen, ["dec", "enc_q", "flow", "emb_g", "enc_p"])


class TestRecordedEpochBeatsFilename(unittest.TestCase):
    def _save(self, directory: Path, filename: str, epoch: int) -> Path:
        model = _build_g()
        path = directory / filename
        torch.save({"model": to_legacy(model.state_dict()), "iteration": epoch,
                    "optimizer": None, "learning_rate": _BASE_LR}, path)
        return path

    def test_recorded_epoch_falls_back_to_filename(self):
        """导出模型没有 iteration 键，回退文件名序号。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "G_7.pth"
            torch.save({"weight": {}}, path)
            self.assertEqual(recorded_epoch(path), 7)

    def test_latest_uses_recorded_epoch_not_filename(self):
        """上游的 global_step 文件名不许把续训钉在旧文件上。"""
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._save(directory, "G_1560.pth", 20)   # 上游：文件名 1560 实为 epoch 20
            self._save(directory, "G_21.pth", 21)     # 本仓库续训后
            self.assertEqual(os.path.basename(latest_checkpoint_path(tmp, "G")), "G_21.pth")

    def test_if_latest_constant_filename(self):
        """上游 if_latest 模式固定写 G_2333333.pth，读出来应是真实 epoch。"""
        with tempfile.TemporaryDirectory() as tmp:
            path = self._save(Path(tmp), "G_2333333.pth", 3)
            self.assertEqual(recorded_epoch(path), 3)
            self.assertEqual(os.path.basename(latest_checkpoint_path(tmp, "G")),
                             "G_2333333.pth")

    def test_prune_keeps_recorded_newest(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            self._save(directory, "G_1560.pth", 20)
            keep = self._save(directory, "G_21.pth", 21)
            removed = prune_keep_latest(directory, "G_*.pth", 1, epoch_of=recorded_epoch)
            self.assertEqual([p.name for p in removed], ["G_1560.pth"])
            self.assertTrue(keep.exists())


class TestWizardDetectsRecordedEpoch(unittest.TestCase):
    def test_detect_ckpt_epoch_reads_recorded_epoch(self):
        from rvc.train.cli.wizard import _detect_ckpt_epoch
        from rvc.train.checkpoint import CHECKPOINT_DIR_NAME

        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp"
            ckpt = exp / CHECKPOINT_DIR_NAME
            ckpt.mkdir(parents=True)
            for prefix, name in (("G", "G_1560.pth"), ("D", "D_1560.pth")):
                model = _build_g() if prefix == "G" else _build_d()
                torch.save({"model": to_legacy(model.state_dict()), "iteration": 20,
                            "optimizer": None, "learning_rate": _BASE_LR},
                           ckpt / name)
            # 按文件名是 1560，按内容才是 20——向导的「总轮次必须大于它」靠这个值
            self.assertEqual(_detect_ckpt_epoch(exp), 20)


class TestEpochsMustExceedCheckpoint(unittest.TestCase):
    def test_raises_when_no_epochs_left(self):
        with self.assertRaises(RuntimeError) as ctx:
            ensure_epochs_left(21, 20)
        self.assertIn("20", str(ctx.exception))
        self.assertIn("总轮次", str(ctx.exception))

    def test_passes_with_one_epoch_left(self):
        ensure_epochs_left(21, 21)
        ensure_epochs_left(1, 1)


if __name__ == "__main__":
    unittest.main()