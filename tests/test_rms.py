"""rvc.dsp.rms — 响度混合的边界语义。"""
import unittest

import torch

from rvc.dsp.rms import apply_rms_mix, fast_rms


def make_signal(sr=16000, sec=0.5, amp=0.5):
    t = torch.arange(int(sr * sec), dtype=torch.float32) / sr
    return amp * torch.sin(2 * torch.pi * 220 * t)


class TestRmsMix(unittest.TestCase):
    def test_mix_one_keeps_converted(self):
        ref, conv = make_signal(amp=0.2), make_signal(amp=0.5)
        out = apply_rms_mix(ref, conv, rms_mix=1.0, samples_per_centis=160)
        self.assertTrue(torch.allclose(out, conv, atol=1e-6))

    def test_mix_zero_follows_reference_envelope(self):
        # 参考很安静、转换很响：rms_mix=0 时输出应被压到接近参考电平
        ref, conv = make_signal(amp=0.02), make_signal(amp=0.5)
        out = apply_rms_mix(ref, conv, rms_mix=0.0, samples_per_centis=160)
        rms_out = float(out.pow(2).mean().sqrt())
        rms_ref = float(ref.pow(2).mean().sqrt())
        self.assertLess(rms_out, rms_ref * 1.5, "输出应跟随参考响度")

    def test_output_length_preserved(self):
        ref, conv = make_signal(), make_signal()
        out = apply_rms_mix(ref, conv, rms_mix=0.5, samples_per_centis=160)
        self.assertEqual(out.shape[0], conv.shape[0])


class TestFastRmsLeftContext(unittest.TestCase):
    """包络是连续流的函数，与块怎么切无关。

    窗口是 40ms 居中滑动窗（帧中心落在 i·hop）：左半段必须取块之前的真实
    内容，块内镜像会把块开头倒放当历史——有声起始处响度算低、增益算高，
    每块开头一次电平凸起。右半段是未来，实时路径上取不到，只能镜像。
    """

    SR = 16000
    HOP = SR // 100
    FRAME = 4 * HOP
    HALF = FRAME // 2
    BLK = 3200

    def _step(self, n: int) -> torch.Tensor:
        """前半安静、后半响：块边界处电平阶跃，镜像与真实历史的差异最大。"""
        t = torch.arange(n, dtype=torch.float32) / self.SR
        level = torch.where(torch.arange(n) < self.BLK, 0.02, 0.5)
        return level * torch.sin(2 * torch.pi * 180 * t)

    def test_frame_count_is_identical_with_and_without_context(self):
        """两种调用方式的帧栅格必须一样，否则插值会整体偏移半帧。"""
        for n in (1600, 3200, 8000):
            seg = torch.randn(n)
            ctx = torch.randn(self.HALF)
            self.assertEqual(
                fast_rms(seg, self.FRAME, self.HOP, left_context=ctx).shape,
                fast_rms(seg, self.FRAME, self.HOP).shape)

    def test_interior_frames_match_whole_signal(self):
        """带真实历史分块算 == 整段一次算（块尾半窗以内除外：那块未来不可知）。"""
        x = self._step(4 * self.BLK)
        whole = fast_rms(x, self.FRAME, self.HOP)
        last_ok = (self.BLK - self.HALF) // self.HOP
        for k in range(3):
            start = (k + 1) * self.BLK
            chunk = fast_rms(x[start:start + self.BLK], self.FRAME, self.HOP,
                             left_context=x[start - self.HALF:start])
            base = start // self.HOP
            torch.testing.assert_close(
                chunk[:last_ok + 1], whole[base:base + last_ok + 1],
                rtol=0, atol=1e-6,
                msg=f"块 {k} 的包络与整段不一致——左端没接上真实过去")

    def test_mirrored_left_edge_is_wrong(self):
        """不给历史时块首包络偏离真实值——这正是要接历史的原因。"""
        x = self._step(2 * self.BLK)
        start = self.BLK
        seg = x[start:start + self.BLK]
        truth = fast_rms(x, self.FRAME, self.HOP)[start // self.HOP]
        mirrored = fast_rms(seg, self.FRAME, self.HOP)[0]
        self.assertGreater(abs(float(mirrored) - float(truth)), 1e-3,
                           "镜像与真实历史的包络差值消失了，测试信号不再有区分度")

    def test_apply_rms_mix_keeps_output_length(self):
        """对外接口不暴露帧数差异：输出长度恒等于输入长度。"""
        for n in (1600, 3200, 8000):
            ref = torch.randn(n) * 0.2
            conv = torch.randn(n) * 0.5
            out = apply_rms_mix(ref, conv, 0.1, self.HOP)
            self.assertEqual(out.shape[0], n, f"n={n} 的输出长度变了")


class TestRmsMixEffectHistory(unittest.TestCase):
    """跨块历史按 block_samples 推进，不按块尾。

    相邻块的合成窗重叠 `sola_buffer + sola_search` 个样本：下一块的起点是本块
    的 block_samples 处，所以历史要取 [block_samples-半窗, block_samples)；
    取块尾那半窗等于把未来当过去，增益又错位一次。
    """

    SPSC = 160
    BLOCK = 1000

    def _effect(self):
        from rvc.streaming.effects import RmsMixEffect
        eff = RmsMixEffect()
        eff.setup(self.SPSC * 100, self.BLOCK)
        return eff

    def test_history_taken_at_block_advance(self):
        eff = self._effect()
        infer = torch.arange(1500, dtype=torch.float32)
        ref = torch.arange(1500, dtype=torch.float32) + 10000.0
        eff.process(infer, ref, rms_mix=1.0)
        half = 2 * self.SPSC
        self.assertTrue(torch.equal(eff._history[1],
                                    infer[self.BLOCK - half:self.BLOCK]))
        self.assertTrue(torch.equal(eff._history[0],
                                    ref[self.BLOCK - half:self.BLOCK]))
        self.assertFalse(torch.equal(eff._history[1], infer[-half:]),
                         "历史取了块尾——块尾在下一块里是更靠后的内容位置")

    def test_bypass_still_advances_history(self):
        """rms_mix=1 旁路时也要推进：否则拖下滑块的第一块会拿陈旧内容当过去。"""
        eff = self._effect()
        infer = torch.arange(1500, dtype=torch.float32)
        eff.process(infer, infer, rms_mix=1.0)
        self.assertGreater(float(eff._history[1].abs().sum()), 0.0)

    def test_reset_clears_history(self):
        eff = self._effect()
        eff.reset()
        self.assertEqual(float(eff._history.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
