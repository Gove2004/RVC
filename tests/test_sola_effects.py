"""SOLA 拼接与输出效果链 — CPU 单元测试。

锁定的核心契约：
- apply_sola 输出恒为 block_samples 定长（SOLA 对齐契约）
- 平滑周期信号的连续块经 SOLA 拼接后无跳变（不产生咔哒/重影）
- 交叉淡化长于块长（buf > block）时稳态仍逐样本还原输入
- NaN 防护：buffer 污染后输出仍有限值，buffer 复位为零
- RmsMixEffect：rms_mix=1 恒等旁路；rms_mix=0 跟随参考响度
- AudioProcessor 全链可在 CPU 上 setup/process 往返
"""
import unittest

import numpy as np
import torch

from rvc.dsp.sola import apply_sola
from rvc.streaming.effects import AudioProcessor, RmsMixEffect, SolaEffect

BLOCK = 1000
BUF = 100
SEARCH = 100


def _make_sola_effect() -> SolaEffect:
    eff = SolaEffect()
    eff.setup(block_samples=BLOCK, sola_buffer_samples=BUF,
              sola_search_samples=SEARCH, device="cpu")
    return eff


def _periodic_blocks(n_blocks: int):
    """生成连续周期信号的推理块序列（模拟合成器输出：块长 = block+buf+search）。

    周期 200 样本整除搜索窗，保证每块最优 offset 都落在整数周期上，
    SOLA 拼接后应还原出连续正弦（无跳变）。
    """
    period = 200
    total = n_blocks * BLOCK + BUF + SEARCH
    t = np.arange(total, dtype=np.float32)
    x = 0.5 * np.sin(2 * np.pi * t / period)
    blocks = []
    for i in range(n_blocks):
        start = i * BLOCK
        blocks.append(torch.from_numpy(x[start:start + BLOCK + BUF + SEARCH].copy()))
    return x, blocks


class TestApplySola(unittest.TestCase):
    def test_output_is_fixed_length(self):
        eff = _make_sola_effect()
        _, blocks = _periodic_blocks(3)
        for b in blocks:
            out = eff.process(b)
            self.assertEqual(out.shape[0], BLOCK)

    def test_concatenated_output_is_smooth(self):
        """连续周期块拼接后无跳变：相邻样本差不超过正弦自身斜率的容差。"""
        eff = _make_sola_effect()
        n = 6
        _, blocks = _periodic_blocks(n)
        outs = [eff.process(b) for b in blocks]
        joined = torch.cat(outs).numpy()
        diff = np.abs(np.diff(joined))
        # 正弦 amp=0.5、period=200 的最大斜率 ≈ 0.0157；拼接若产生跳变
        # （重复/缺段）会在此处留下接近幅度级的差分。给足余量。
        self.assertLess(diff.max(), 0.05,
                        f"SOLA 拼接产生跳变，max|diff|={diff.max():.4f}")

    def test_nan_in_buffer_is_contained(self):
        """buffer 被 NaN 污染：本块输出仍有限、buffer 被新块有限 tail 覆盖。

        契约：NaN buffer 在交叉淡化混合时被零替代（本块不受污染）；
        buffer 更新取新块 tail（有限），NaN 不会经 buffer 跨块传播。
        """
        eff = _make_sola_effect()
        _, blocks = _periodic_blocks(2)
        eff.process(blocks[0])
        eff.sola_buffer.fill_(float("nan"))
        out = eff.process(blocks[1])
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(eff.sola_buffer).all())

    def test_nan_in_infer_head_does_not_persist(self):
        """infer 头部含 NaN：本块输出不可救（信号本身坏），但 tail 有限使
        buffer 保持有限，下一干净块输出恢复正常——NaN 不跨块持续。"""
        eff = _make_sola_effect()
        _, blocks = _periodic_blocks(3)
        bad = blocks[1].clone()
        bad[:BUF] = float("nan")
        eff.process(blocks[0])
        eff.process(bad)
        self.assertTrue(torch.isfinite(eff.sola_buffer).all())
        out_next = eff.process(blocks[2])
        self.assertTrue(torch.isfinite(out_next).all(),
                        "NaN 经 buffer 跨块传播——违反防护设计目标")

    def test_reset_clears_buffer(self):
        eff = _make_sola_effect()
        _, blocks = _periodic_blocks(1)
        eff.process(blocks[0])
        eff.reset()
        self.assertTrue((eff.sola_buffer == 0).all())


class TestApplySolaBufferLongerThanBlock(unittest.TestCase):
    """buf > block 的良性证明：嵌套淡入被互补抵消，稳态逐样本还原输入。

    buf 存的 tail 在落盘前已被原地淡入，但下一块混合时它的搭档是同一段
    音频的另一次合成，fade_in + fade_out ≡ 1 会精确抵消；输出又只消费
    buffer[:block]。若以后把 SOLA 换成归一化 OLA 或改 buffer 语义，这里
    会立刻失败——届时必须同步约束 crossfade_time ≤ block_time。
    """

    def test_steady_state_restores_input(self):
        block, buf, search = 1000, 2000, 100
        n_blocks = 10
        total = n_blocks * block + buf + search
        t = np.arange(total, dtype=np.float32)
        # 三段不可通约的正弦叠加：非周期，否则重复段同相会掩盖增益偏差
        x = (0.5 * np.sin(2 * np.pi * t / 173)
             + 0.3 * np.sin(2 * np.pi * t / 419)
             + 0.2 * np.sin(2 * np.pi * t / 997)).astype(np.float32)
        eff = SolaEffect()
        eff.setup(block_samples=block, sola_buffer_samples=buf,
                  sola_search_samples=search, device="cpu")
        outs = []
        for i in range(n_blocks):
            seg = torch.from_numpy(x[i * block:i * block + block + buf + search].copy())
            outs.append(eff.process(seg).numpy())
        joined = np.concatenate(outs)
        # 启动淡入时长 = crossfade（与 block 无关），跳过 buf 样本再看稳态
        np.testing.assert_allclose(
            joined[buf:], x[:joined.size][buf:], atol=1e-5, rtol=0,
            err_msg="buf > block 时稳态拼接不再还原输入（应恒等，容差 1e-5）",
        )


class TestApplySolaLengthContract(unittest.TestCase):
    """apply_sola 的长度契约：输入必须 >= block + buffer + search。

    不足时 tail 为空张量，`sola_buffer[:] = safe_tail` 会抛尺寸错，且**是否崩
    取决于 argmax 选中的 offset**——是概率性的、难复现的崩溃（实测 L=need-1
    时约 4/200 概率、L=need-3 时 19/20 成功）。故在入口显式校验，
    与 rvc/dsp/rms.py 的 fast_rms 同风格。
    """

    def _args(self, block, buf, search):
        return dict(
            sola_buffer=torch.zeros(buf),
            sola_norm_kernel=torch.ones(1, 1, buf),
            fade_in=torch.ones(buf),
            fade_out=torch.ones(buf),
            block_samples=block,
            sola_buffer_samples=buf,
            sola_search_samples=search,
        )

    def test_short_input_raises_valueerror(self):
        block, buf, search = 2000, 4000, 400
        need = block + buf + search
        for length in (0, 1, need - 1000, need - 1):
            with self.subTest(length=length):
                with self.assertRaises(ValueError) as ctx:
                    apply_sola(torch.randn(length), **self._args(block, buf, search))
                # 报错必须点明期望长度与三项组成，否则等于没报
                msg = str(ctx.exception)
                self.assertIn(str(need), msg)
                self.assertIn(str(block), msg)
                self.assertIn(str(buf), msg)
                self.assertIn(str(search), msg)

    def test_short_input_is_deterministic_not_flaky(self):
        """同一非法长度必须**每次**都报错（修复前是概率性崩溃）。"""
        block, buf, search = 2000, 4000, 400
        need = block + buf + search
        for _ in range(20):
            with self.assertRaises(ValueError):
                apply_sola(torch.randn(need - 1), **self._args(block, buf, search))

    def test_exact_length_is_accepted(self):
        """边界：恰好等于 need 必须正常返回 block 长输出。"""
        block, buf, search = 2000, 4000, 400
        out = apply_sola(torch.randn(block + buf + search),
                         **self._args(block, buf, search))
        self.assertEqual(tuple(out.shape), (block,))


class TestRmsMixEffect(unittest.TestCase):
    def test_mix_one_is_identity_bypass(self):
        eff = RmsMixEffect()
        eff.setup(16000)
        infer = torch.linspace(-1, 1, 1000)
        ref = torch.zeros(1000)
        out = eff.process(infer, ref, 1.0)
        self.assertIs(out, infer, "rms_mix=1 应恒等旁路（不分配）")

    def test_mix_zero_follows_quiet_reference(self):
        eff = RmsMixEffect()
        eff.setup(16000)
        infer = 0.5 * torch.sin(2 * torch.pi * 220 * torch.arange(8000) / 16000)
        ref = 0.02 * torch.sin(2 * torch.pi * 220 * torch.arange(8000) / 16000)
        out = eff.process(infer, ref, 0.0)
        rms_out = float(out.pow(2).mean().sqrt())
        rms_ref = float(ref.pow(2).mean().sqrt())
        self.assertLess(rms_out, rms_ref * 1.5)


class TestAudioProcessorChain(unittest.TestCase):
    def test_setup_process_roundtrip_on_cpu(self):
        """全链（RMS→SOLA）在 CPU 上 setup+连续处理，长度正确、输出有限。"""
        ap = AudioProcessor()
        ap.setup(sr=16000, block_samples=BLOCK, sola_buffer_samples=BUF,
                 sola_search_samples=SEARCH, device="cpu")
        _, blocks = _periodic_blocks(3)
        ref = torch.zeros(BLOCK)
        for b in blocks:
            out = ap.process_output(b, ref, rms_mix=1.0)
            self.assertEqual(out.shape[0], BLOCK)
            self.assertTrue(torch.isfinite(out).all())

    def test_reset_is_safe_before_setup(self):
        ap = AudioProcessor()
        ap.reset()  # 未 setup 时 reset 不应抛异常（离线 process_file 会先 reset）


if __name__ == "__main__":
    unittest.main()