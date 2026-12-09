"""rvc.dsp.channel — 输出信道（带宽 + 房间）的核心语义。

关键契约：
- **旁路必须逐样本相同**：两项默认关闭，升级后听感不能变。带宽拉满 = 恒等，
  房间为 0 = 恒等，包括跨块历史在内不留任何痕迹。
- **分块 == 整段**：FIR 是有限记忆的，历史拼接是精确的，不是「预热多少样本
  就够」。这条一旦破了，块边界会有周期性咔哒，而且只有长块听不出来。
- **直达不许多出延迟**：房间的直达在 IR[0]，`conv1d` 是互相关，IR 必须翻转，
  否则整体后移 IR 长度（90 ms）——那是听得出来的口型不同步。
- **历史的推进与当前是否旁路无关**：任意时刻开关都不会在块首留下断口。
"""
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from rvc.core.constants import BANDWIDTH_MAX_HZ
from rvc.dsp.channel import (
    BANDWIDTH_TAPS,
    ROOM_IR_SECONDS,
    ChannelSim,
    lowpass_taps,
    room_ir,
)

SR = 48000


def _stream(x, bw, room, block):
    sim = ChannelSim()
    sim.setup(SR, "cpu")
    return torch.cat([sim.process(x[i:i + block], bw, room)
                      for i in range(0, x.numel(), block)])


def _reference(x, taps):
    """整段参考：与 ChannelSim 同一套语义（翻转后的 IR 做 valid 互相关）。"""
    t = torch.from_numpy(np.asarray(taps, dtype=np.float32))
    return F.conv1d(F.pad(x.view(1, 1, -1), (t.numel() - 1, 0)),
                    t.flip(0).view(1, 1, -1)).view(-1)


class TestBypass(unittest.TestCase):
    """默认参数必须等于「没装这一级」。"""

    def test_default_parameters_are_bit_identical(self):
        x = torch.randn(SR) * 0.1
        y = _stream(x, BANDWIDTH_MAX_HZ, 0.0, 4800)
        self.assertTrue(torch.equal(x, y), "旁路时必须逐样本相同")

    def test_bypass_on_short_blocks_too(self):
        # 块比历史还短：_push 走跨块拼接分支
        x = torch.randn(4000) * 0.1
        y = _stream(x, BANDWIDTH_MAX_HZ, 0.0, 137)
        self.assertTrue(torch.equal(x, y))


class TestBlockConsistency(unittest.TestCase):
    """分块处理必须与整段卷积逐样本一致（历史拼接是精确的）。"""

    def test_bandwidth_matches_full_convolve(self):
        x = torch.randn(SR) * 0.1
        y = _stream(x, 7000.0, 0.0, 777)  # 非整块长，覆盖通用分支
        self.assertLess(float((y - _reference(x, lowpass_taps(BANDWIDTH_TAPS, 7000.0, SR))).abs().max()), 1e-6)

    def test_room_matches_full_convolve(self):
        x = torch.randn(SR) * 0.1
        y = _stream(x, BANDWIDTH_MAX_HZ, 0.7, 4321)
        self.assertLess(float((y - _reference(x, room_ir(SR, 0.7))).abs().max()), 1e-5)

    def test_block_size_does_not_change_the_result(self):
        x = torch.randn(SR // 2) * 0.1
        a = _stream(x, 5000.0, 0.5, 4800)
        b = _stream(x, 5000.0, 0.5, 1000)
        self.assertLess(float((a - b).abs().max()), 1e-6)


class TestBandwidth(unittest.TestCase):
    def _band_db(self, x, lo, hi):
        X = np.abs(np.fft.rfft(x))
        f = np.fft.rfftfreq(len(x), 1 / SR)
        return 20 * np.log10(np.sqrt((X[(f >= lo) & (f < hi)] ** 2).sum()) + 1e-12)

    def test_lowpass_cuts_only_the_top(self):
        x = torch.randn(SR) * 0.1
        y = _stream(x, 7000.0, 0.0, 4800).numpy()
        xi = x.numpy()[BANDWIDTH_TAPS:]  # 丢掉块首的历史瞬态
        y = y[BANDWIDTH_TAPS:]
        self.assertLess(self._band_db(y, 9000, 16000) - self._band_db(xi, 9000, 16000), -30.0)
        self.assertGreater(self._band_db(y, 500, 3000) - self._band_db(xi, 500, 3000), -1.0)

    def test_narrower_bandwidth_cuts_more(self):
        x = torch.randn(SR) * 0.1
        wide = _stream(x, 10000.0, 0.0, 4800).numpy()[BANDWIDTH_TAPS:]
        narrow = _stream(x, 3500.0, 0.0, 4800).numpy()[BANDWIDTH_TAPS:]
        xi = x.numpy()[BANDWIDTH_TAPS:]
        self.assertGreater(self._band_db(wide, 5000, 14000), self._band_db(narrow, 5000, 14000) + 20.0)

    def test_taps_have_unit_dc_gain(self):
        for hz in (3000.0, 7000.0, 12000.0):
            self.assertAlmostEqual(float(lowpass_taps(BANDWIDTH_TAPS, hz, SR).sum()), 1.0, places=6)


class TestRoom(unittest.TestCase):
    def test_direct_sound_does_not_move(self):
        """直达必须落在输入的同一样本上（IR 翻转正确）。"""
        imp = torch.zeros(SR)
        imp[5000] = 0.5
        for d in (0.0, 0.2, 1.0):
            sim = ChannelSim()
            sim.setup(SR, "cpu")
            y = sim.process(imp, BANDWIDTH_MAX_HZ, d)
            self.assertEqual(int(torch.argmax(y.abs())), 5000, f"d={d} 时直达位移了")

    def test_distance_zero_is_a_pure_delta(self):
        ir = room_ir(SR, 0.0)
        self.assertEqual(ir.size, round(SR * ROOM_IR_SECONDS))
        self.assertAlmostEqual(float(ir[0]), 1.0, places=9)
        self.assertEqual(float(np.abs(ir[1:]).max()), 0.0)

    def test_ir_length_is_constant_so_history_stays_valid(self):
        """长度随距离变会让块间历史长度对不上，直接错位。"""
        lengths = {room_ir(SR, d).size for d in (0.0, 0.3, 0.6, 1.0)}
        self.assertEqual(len(lengths), 1)

    def test_farther_is_wetter_and_weaker_direct(self):
        near, far = room_ir(SR, 0.2), room_ir(SR, 1.0)
        self.assertLess(far[0], near[0], "远场直达应该更弱")
        # 3ms 之后的能量占比（反射 + 尾巴）
        cut = int(0.003 * SR)
        near_ratio = float((near[cut:] ** 2).sum() / (near ** 2).sum())
        far_ratio = float((far[cut:] ** 2).sum() / (far ** 2).sum())
        self.assertGreater(far_ratio, near_ratio)

    def test_loudness_stays_in_the_same_ballpark(self):
        """加房间不该让输出大幅变响或变轻（否则 A/B 会被响度骗）。"""
        x = torch.randn(SR) * 0.05
        base = float(x.pow(2).mean().sqrt())
        for d in (0.2, 0.6, 1.0):
            y = _stream(x, BANDWIDTH_MAX_HZ, d, 4800)
            ratio_db = 20 * np.log10(float(y.pow(2).mean().sqrt()) / base)
            self.assertLess(abs(ratio_db), 2.0, f"d={d} 响度偏了 {ratio_db:+.1f} dB")


class TestHistory(unittest.TestCase):
    def test_switch_on_mid_stream_has_no_seam(self):
        """中途从旁路切到启用：输出必须与「一开始就启用」一致。

        成立的前提是旁路时也推进历史——否则块首那段历史是零，会在开启处
        留下一段 -inf 的断口（听感是一次极短的静音）。
        """
        x = torch.randn(SR) * 0.1
        block = 4800
        sim = ChannelSim()
        sim.setup(SR, "cpu")
        switched = torch.cat([
            sim.process(x[i:i + block], BANDWIDTH_MAX_HZ if i < SR // 2 else 6000.0, 0.0)
            for i in range(0, x.numel(), block)])
        # 从第二块开始才启用：前面那段旁路，之后与「一直启用」逐样本相同
        always = _stream(x, 6000.0, 0.0, block)
        start = (SR // 2) // block * block
        self.assertLess(float((switched[start:] - always[start:]).abs().max()), 1e-6)

    def test_reset_clears_history(self):
        x = torch.randn(SR) * 0.1
        sim = ChannelSim()
        sim.setup(SR, "cpu")
        sim.process(x[:4800], 6000.0, 0.5)
        sim.reset()
        fresh = ChannelSim()
        fresh.setup(SR, "cpu")
        a = sim.process(x[:4800], 6000.0, 0.5)
        b = fresh.process(x[:4800], 6000.0, 0.5)
        self.assertLess(float((a - b).abs().max()), 1e-6)


if __name__ == "__main__":
    unittest.main()
