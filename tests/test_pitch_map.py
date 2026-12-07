"""rvc.pipeline.pitch.postprocess — 音域映射与清音插值的核心语义。

关键契约（用户裁定，勿动）：
- 半音尺度线性映射（音程按常数斜率 k 缩放，k<1 时压缩——刻意行为）
- 界外钳制到模型音域边界（不静音）——**双边**。只钳上限会让低音帧外推到
  模型音域外，实听"作用不到"。不要去掉下限。
- 清音帧（0）在映射阶段保持 0（插值在映射之前由 interpolate_unvoiced 完成）
"""
import math
import unittest

import torch

from rvc.dsp.hz_midi import hz_to_midi
from rvc.pipeline.pitch.postprocess import apply_pitch_map, interpolate_unvoiced


class TestPitchMap(unittest.TestCase):
    def test_identity_when_domains_equal(self):
        f0 = torch.tensor([80.0, 200.0, 400.0, 600.0])
        out = apply_pitch_map(f0, 80.0, 640.0, 80.0, 640.0)
        self.assertTrue(torch.allclose(out, f0, rtol=1e-4))

    def test_interval_scaled_by_constant_slope(self):
        # 设计行为：半音尺度线性映射，音程按常数斜率 k 缩放（k<1 时压缩——
        # 用户明确裁定保留该效果，勿以修 bug 名义改动）
        f0 = torch.tensor([200.0, 400.0])  # 相距 12 半音
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        dist_in = 12.0
        dist_out = math.log2(float(out[1]) / float(out[0])) * 12
        k = (float(hz_to_midi(torch.tensor(720.0))) - float(hz_to_midi(torch.tensor(120.0)))) / (
            float(hz_to_midi(torch.tensor(640.0))) - float(hz_to_midi(torch.tensor(40.0))))
        self.assertAlmostEqual(dist_out, dist_in * k, places=3)

    def test_clamp_above_dst_max(self):
        # >640Hz 全部钳到 720（保持有声，不变静音）
        f0 = torch.tensor([650.0, 800.0, 1000.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        for v in out:
            self.assertAlmostEqual(float(v), 720.0, places=1)

    def test_clamp_below_dst_min(self):
        """低于 src_min 的帧钳到 dst_min（双边钳制，用户裁定保留）。"""
        f0 = torch.tensor([10.0, 20.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        for v in out:
            self.assertAlmostEqual(float(v), 120.0, places=1)

    def test_low_frames_collapse_to_dst_min(self):
        """气泡音段（30~60Hz）全部落到 dst_min —— 这是既定行为，不是 bug。

        曾试过只钳上限让它们沿直线外推，用户实听"感觉作用不到"，已回退。
        """
        fry = torch.tensor([30.0, 40.0, 50.0, 60.0])
        out = apply_pitch_map(fry, 80.0, 640.0, 180.0, 800.0)
        vals = [float(v) for v in out]
        for v in vals:
            self.assertAlmostEqual(v, 180.0, places=1)

    def test_uv_frames_stay_zero(self):
        f0 = torch.tensor([0.0, 200.0, 0.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        self.assertEqual(float(out[0]), 0.0)
        self.assertEqual(float(out[2]), 0.0)

    def test_invalid_params_raise(self):
        f0 = torch.tensor([200.0])
        with self.assertRaises(ValueError):
            apply_pitch_map(f0, 640.0, 40.0, 120.0, 720.0)  # src 倒置


class TestInterpolateUnvoiced(unittest.TestCase):
    """清音插值必须与上游 RVC 的 `f0[uv] = np.interp(...)` 逐值一致。

    模型（含现存 assets/models/*.pth）是用上游训练流程出的，那条流程把连续
    F0 的清音帧全插成邻帧值——模型从没见过 0。推理侧保持同口径，才不会在
    清音/静音处喂它没学过的静音激励。
    """

    RAW = [0.0, 0.0, 200.0, 0.0, 0.0, 300.0, 0.0]

    def _upstream(self, raw):
        """上游公式的独立重写（np.interp + 只改清音帧）。"""
        import numpy as np

        idx = np.arange(len(raw))
        uv = raw == 0
        out = raw.copy()
        out[uv] = np.interp(idx[uv], idx[~uv], raw[~uv])
        return out

    def test_numpy_matches_upstream(self):
        import numpy as np

        raw = np.array(self.RAW, dtype=np.float32)
        np.testing.assert_allclose(interpolate_unvoiced(raw), self._upstream(raw), rtol=0)

    def test_torch_matches_upstream(self):
        import numpy as np

        raw = np.array(self.RAW, dtype=np.float32)
        got = interpolate_unvoiced(torch.from_numpy(raw)).numpy()
        np.testing.assert_allclose(got, self._upstream(raw), rtol=0, atol=1e-5)

    def test_voiced_frames_untouched_and_no_zeros_left(self):
        raw = torch.tensor([0.0, 0.0, 200.0, 0.0, 0.0, 300.0, 0.0])
        got = interpolate_unvoiced(raw)
        self.assertTrue(torch.equal(got[2], raw[2]))
        self.assertTrue(torch.equal(got[5], raw[5]))
        self.assertFalse(bool((got <= 0).any()), "插值后不该残留 0（模型没见过清音帧）")

    def test_leading_and_trailing_extrapolate_constant(self):
        raw = torch.tensor([0.0, 0.0, 200.0, 250.0, 0.0, 0.0])
        got = interpolate_unvoiced(raw)
        self.assertEqual(float(got[0]), 200.0)
        self.assertEqual(float(got[1]), 200.0)
        self.assertEqual(float(got[4]), 250.0)
        self.assertEqual(float(got[5]), 250.0)

    def test_all_voiced_is_identity(self):
        raw = torch.tensor([100.0, 200.0, 300.0])
        self.assertTrue(torch.equal(interpolate_unvoiced(raw), raw))

    def test_all_unvoiced_stays_zero(self):
        raw = torch.zeros(5)
        self.assertTrue(torch.equal(interpolate_unvoiced(raw), raw))

    def test_single_voiced_frame_fills_everything(self):
        raw = torch.tensor([0.0, 0.0, 220.0, 0.0])
        got = interpolate_unvoiced(raw)
        self.assertTrue(torch.equal(got, torch.full((4,), 220.0)))

    def test_empty_input(self):
        self.assertTrue(torch.equal(interpolate_unvoiced(torch.zeros(0)), torch.zeros(0)))


class TestCoarseF0MatchesUpstream(unittest.TestCase):
    """离散 pitch 的 bin 划分必须与上游 RVC 逐值一致。

    背景：`f0_mel_min/max` 的取值很容易被"凭记忆"误判成上游硬编码的 112.0/1975.0
    （网上流传的说法），从而被当成 bug 去"修正"。实际上游源码
    （`train/dataset/extract_f0.py` 与 `infer/rtrvc.py::get_f0_post`）写的是：

        f0_min, f0_max = 50.0, 1100.0
        f0_mel_min = 1127 * log(1 + f0_min / 700)
        f0_mel_max = 1127 * log(1 + f0_max / 700)
        f0_mel = 1127 * log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = round(f0_mel)

    与本项目的 normalize_f0_to_coarse 等价。本类把上游公式独立重写一份做对照，
    一旦有人"修正"常量就会失败。注意模型是从上游 f0G40k.pth 微调的，
    bin 划分错位不会让音高明显跑调（输出音高由连续 nsff0 决定），
    只会让 enc_p 收到训练时没见过的音高条件 —— 表现为咬字/音色发闷，
    非常难归因，所以必须用测试钉死。
    """

    F0_MIN = 50.0
    F0_MAX = 1100.0

    @classmethod
    def _upstream_reference(cls, f0):
        """逐字照抄上游公式的独立实现（numpy）。"""
        import numpy as np

        f0 = np.asarray(f0, dtype=np.float64).copy()
        mel_min = 1127 * math.log(1 + cls.F0_MIN / 700)
        mel_max = 1127 * math.log(1 + cls.F0_MAX / 700)
        f0_mel = 1127 * np.log(1 + f0 / 700)
        mask = f0_mel > 0
        f0_mel[mask] = (f0_mel[mask] - mel_min) * 254 / (mel_max - mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        return np.rint(f0_mel).astype(np.int64)

    def test_mel_bounds_use_f0_formula(self):
        """常量必须是公式算出来的，不能是 112.0/1975.0。"""
        from rvc.dsp.mel import F0_MEL_MAX, F0_MEL_MIN

        self.assertAlmostEqual(F0_MEL_MIN, 1127 * math.log(1 + 50.0 / 700), places=9)
        self.assertAlmostEqual(F0_MEL_MAX, 1127 * math.log(1 + 1100.0 / 700), places=9)
        self.assertNotAlmostEqual(F0_MEL_MIN, 112.0, places=1)
        self.assertNotAlmostEqual(F0_MEL_MAX, 1975.0, places=1)

    def test_bins_match_upstream_across_range(self):
        """50~1100Hz 全量程逐值对照上游。"""
        import numpy as np

        from rvc.pipeline.pitch.postprocess import normalize_f0_to_coarse

        f0 = np.linspace(1.0, 1200.0, 1200)
        mine = normalize_f0_to_coarse(f0.astype(np.float32))
        ref = self._upstream_reference(f0)
        np.testing.assert_array_equal(
            np.asarray(mine), ref,
            err_msg="离散 pitch 与上游不一致：bin 划分被改动了")

    def test_uv_maps_to_one(self):
        """清音帧（f0=0）上游给 1，本项目 where(...,0)+clip(下限1) 也应是 1。"""
        import numpy as np

        from rvc.pipeline.pitch.postprocess import normalize_f0_to_coarse

        out = normalize_f0_to_coarse(np.array([0.0, 0.0], dtype=np.float32))
        self.assertEqual(list(np.asarray(out)), [1, 1])


if __name__ == "__main__":
    unittest.main()
