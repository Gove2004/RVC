"""上下文锚点提取契约 — 固定 2.0s、跳过静音、优先稳定片段、保守归一化。"""
import unittest

import numpy as np

from rvc.streaming.anchor import (
    ANCHOR_SAMPLES,
    ANCHOR_SR,
    extract_stable_anchor,
    normalize_anchor_duration,
)


def _sine(seconds, *, freq=200.0, amp=0.1, sr=ANCHOR_SR):
    t = np.arange(int(round(seconds * sr)), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


class TestAnchorExtraction(unittest.TestCase):
    def test_returns_fixed_length_normalized_float32(self):
        out = extract_stable_anchor(_sine(4.0), ANCHOR_SR)
        self.assertEqual(out.shape, (ANCHOR_SAMPLES,))
        self.assertEqual(out.dtype, np.float32)
        rms = float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))
        self.assertAlmostEqual(rms, 0.03, delta=0.003)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.5 + 1e-6)
        self.assertLess(abs(float(out.mean())), 1e-3)

    def test_skips_leading_and_trailing_silence(self):
        """锚点窗必须落在活动语音里，不能选到两端静音段。"""
        silence = np.zeros(2 * ANCHOR_SR, dtype=np.float32)
        wav = np.concatenate([silence, _sine(2.0, amp=0.15), silence])
        out = extract_stable_anchor(wav, ANCHOR_SR)
        interior = out[160:-160]  # 去掉首尾 5ms 淡入淡出之外的主体
        rms = float(np.sqrt(np.mean(interior.astype(np.float64) ** 2)))
        self.assertGreater(rms, 0.015, "选到了静音窗")
        frames = interior[: interior.size // 160 * 160].reshape(-1, 160)
        active = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)) > 0.001
        self.assertGreater(float(active.mean()), 0.95, "锚点窗内混入了静音段")

    def test_prefers_energy_stable_window(self):
        """调制段与稳态段并存时，选帧能量变异系数更小的稳态段。"""
        sr = ANCHOR_SR
        t_mod = np.arange(int(2.5 * sr), dtype=np.float32) / sr
        mod = (0.08 * np.sin(2 * np.pi * 200.0 * t_mod)
               * (0.25 + 0.75 * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t_mod))))
        wav = np.concatenate([mod.astype(np.float32), _sine(2.0, amp=0.08)])
        out = extract_stable_anchor(wav, sr)
        interior = out[160:-160]
        frames = interior[: interior.size // 160 * 160].reshape(-1, 160)
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        cv = float(frame_rms.std() / frame_rms.mean())
        self.assertLess(cv, 0.05, f"没选到能量稳定片段（帧能量 CV={cv:.3f}）")

    def test_short_audio_pads_to_fixed_length(self):
        out = extract_stable_anchor(_sine(0.5, amp=0.1), ANCHOR_SR)
        self.assertEqual(out.shape, (ANCHOR_SAMPLES,))
        self.assertGreater(float(np.max(np.abs(out))), 0.0)
        self.assertTrue(bool((out[ANCHOR_SR:] == 0).all()), "尾部应补零到 2.0s")

    def test_duration_options(self):
        """下拉五个时长都要能精确产出对应样本数；非法时长回落默认 2.0s。"""
        wav = _sine(4.0)
        for seconds in (0.5, 1.0, 1.5, 2.0, 2.5):
            with self.subTest(seconds=seconds):
                out = extract_stable_anchor(wav, ANCHOR_SR, seconds)
                self.assertEqual(out.shape, (int(round(seconds * ANCHOR_SR)),))
        self.assertEqual(normalize_anchor_duration(1.5), 1.5)
        self.assertEqual(normalize_anchor_duration("1.0"), 1.0)
        self.assertEqual(normalize_anchor_duration(0.75), 2.0)
        self.assertEqual(normalize_anchor_duration("abc"), 2.0)
        self.assertEqual(normalize_anchor_duration(None), 2.0)

    def test_invalid_input_raises(self):
        with self.assertRaises(ValueError):
            extract_stable_anchor(np.zeros(ANCHOR_SR * 2, dtype=np.float32), ANCHOR_SR)
        with self.assertRaises(ValueError):
            extract_stable_anchor(np.zeros(0, dtype=np.float32), ANCHOR_SR)
        with self.assertRaises(ValueError):
            extract_stable_anchor(_sine(2.0), 48000)


if __name__ == "__main__":
    unittest.main()
