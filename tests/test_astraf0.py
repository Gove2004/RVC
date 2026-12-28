"""AstraF0 第三档 F0 — 帧坐标契约、清音不插值、缓存与权重接入。"""
import unittest
from pathlib import Path
from unittest import mock

import torch
from torch import nn

from rvc.core.config import InferenceParams
from rvc.core.errors import F0ExtractionError
from rvc.pipeline.cache import InferenceCache
from rvc.pipeline.pitch.extractor import (
    AstraF0Extractor,
    create_f0_extractor,
)
from rvc.runtime.paths import ASTRAF0_PATH


class _StubModel(nn.Module):
    """按模型契约返回 floor(samples/160)+1 帧；第 2 帧故意清音（f0=0）。"""

    def __init__(self, frames: int, confidence: float = 0.5):
        super().__init__()
        self.frames = frames
        self.confidence = confidence

    def forward(self, audio, sample_rate=16000, *, threshold=0.06, period_weight=0.0):
        hz = torch.full((audio.shape[0], self.frames + 1), 220.0, device=audio.device)
        hz[:, 2] = 0.0
        conf = torch.full_like(hz, self.confidence)
        return torch.where(conf > threshold, hz, torch.zeros_like(hz)), conf


def _bare_extractor(frames: int, confidence: float = 0.5) -> AstraF0Extractor:
    ext = AstraF0Extractor.__new__(AstraF0Extractor)
    ext.device = torch.device("cpu")
    ext.model = _StubModel(frames, confidence)
    ext.config = InferenceParams()
    ext._threshold_value = None
    ext._threshold_t = torch.zeros(1, dtype=torch.float32)
    return ext


class TestFrameContractNoInterpolation(unittest.TestCase):
    def test_drops_extra_tail_frame_and_keeps_frame_coordinates(self):
        ext = _bare_extractor(frames=10)
        f0, conf = ext.extract_raw(torch.zeros(1600), 16000)
        self.assertEqual(f0.shape, (10,))
        self.assertEqual(conf.shape, (10,))
        self.assertEqual(float(f0[0]), 220.0)

    def test_unvoiced_frames_stay_zero_without_interpolation(self):
        ext = _bare_extractor(frames=10)
        f0, _ = ext.extract_raw(torch.zeros(1600), 16000)
        self.assertEqual(float(f0[2]), 0.0, "清音帧必须保持 0，不得被邻帧插值填平")
        self.assertTrue(bool((f0[[0, 1, 3, 4]] > 0).all()))

    def test_threshold_above_confidence_mutes_all_frames(self):
        ext = _bare_extractor(frames=10, confidence=0.5)
        ext.config.f0.astraf0_confidence_threshold = 0.9
        f0, _ = ext.extract_raw(torch.zeros(1600), 16000)
        self.assertEqual(int((f0 > 0).sum()), 0)


class TestMissingWeights(unittest.TestCase):
    def test_missing_weight_raises_clear_error(self):
        with tempfile_missing() as missing:
            with mock.patch("rvc.pipeline.pitch.extractor.ASTRAF0_PATH", missing):
                with self.assertRaises(F0ExtractionError) as ctx:
                    AstraF0Extractor(torch.device("cpu"))
                self.assertIn("AstraF0", str(ctx.exception))


def tempfile_missing():
    import tempfile

    class _Ctx:
        def __enter__(self):
            self._dir = tempfile.TemporaryDirectory()
            return Path(self._dir.name) / "astraf0.pt"

        def __exit__(self, *exc):
            self._dir.cleanup()

    return _Ctx()


class _DummyExtractor:
    def __init__(self):
        self.released = 0

    def release(self):
        self.released += 1


class TestCacheSlot(unittest.TestCase):
    def test_switch_releases_astraf0_and_clears_slot(self):
        cache = InferenceCache()
        a = _DummyExtractor()
        cache.set_astraf0("cpu", a)
        self.assertIs(cache.get_astraf0("cpu"), a)
        cache.switch_f0_method("astraf0")
        cache.switch_f0_method("fcpe")
        self.assertEqual(a.released, 1)
        self.assertIsNone(cache.get_astraf0("cpu"))

    def test_eviction_releases_previous_extractor(self):
        cache = InferenceCache()
        first, second = _DummyExtractor(), _DummyExtractor()
        cache.set_astraf0("cuda:0", first)
        cache.set_astraf0("cuda:1", second)
        self.assertEqual(first.released, 1)
        self.assertEqual(second.released, 0)


@unittest.skipUnless(ASTRAF0_PATH.exists(), "缺少本地 assets/astraf0/astraf0.pt，跳过真实模型测试")
class TestRealModel(unittest.TestCase):
    def test_frame_count_and_silence_are_zero(self):
        from rvc.models.astraf0 import AstraF0

        model = AstraF0(str(ASTRAF0_PATH)).eval()
        sr = 16000
        t = torch.arange(sr, dtype=torch.float32) / sr
        tone = 0.3 * torch.sin(2 * torch.pi * 220 * t)
        audio = torch.cat([tone, torch.zeros(sr), tone])
        with torch.inference_mode():
            hz, conf = model(audio[None], sample_rate=sr, threshold=0.06)
        frames = audio.numel() // 160
        self.assertEqual(hz.shape[-1], frames + 1)
        voiced = hz[0, :frames]
        self.assertEqual(int((voiced[sr // 160 + 5: 2 * sr // 160 - 5] > 0).sum()), 0,
                         "静音段必须保持 0（不插值）")
        self.assertTrue(bool((conf >= 0).all()))

    def test_factory_caches_astraf0_extractor(self):
        cache = InferenceCache()
        device = torch.device("cpu")
        ext = create_f0_extractor("astraf0", device, cache, config=InferenceParams())
        self.assertIsInstance(ext, AstraF0Extractor)
        self.assertIs(
            create_f0_extractor("astraf0", device, cache, config=InferenceParams()),
            ext,
        )


if __name__ == "__main__":
    unittest.main()
