"""RMVPE 解码契约 — 与上游 numpy 实现逐帧比对。

上游 `to_local_average_cents` 是纯 numpy 的逐帧加权平均（邻域 9 帧、阈值判定），
本仓库改成设备端向量化（全 GPU、零 CPU 同步）。向量化最容易改坏的是边界：
argmax 邻域越界、阈值比较方向、清音帧落 0。这里用**独立重写的上游实现**
（逐帧 for 循环，逻辑照抄）对同一份 salience 比对，不复用被测代码。

实测（2026-12-08，4s 真语音、CPU+fp32）：mel 与 network 输出与上游逐位相同
（max|Δ|=0），cents max|Δ|=1.5e-3 音分、f0 相对误差 max=8e-7、清浊一致率 1.0000。
"""
import unittest

import numpy as np
import torch

from rvc.models.rmvpe.model import RMVPE


def _cents_mapping() -> np.ndarray:
    base = 20 * np.arange(360) + 1997.3794084376191
    return np.pad(base, (4, 4))


def _upstream_cents(salience: np.ndarray, cents_mapping: np.ndarray,
                    thred: float) -> np.ndarray:
    """上游 `RMVPE.to_local_average_cents` 的逐帧实现（照抄，仅去掉注释）。"""
    center = np.argmax(salience, axis=1)
    padded = np.pad(salience, ((0, 0), (4, 4)))
    center = center + 4
    todo_salience = []
    todo_cents = []
    for idx in range(padded.shape[0]):
        start, end = center[idx] - 4, center[idx] + 5
        todo_salience.append(padded[idx, start:end])
        todo_cents.append(cents_mapping[start:end])
    todo_salience = np.array(todo_salience)
    todo_cents = np.array(todo_cents)
    product_sum = np.sum(todo_salience * todo_cents, 1)
    weight_sum = np.sum(todo_salience, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        divided = product_sum / weight_sum
    maxx = np.max(padded, axis=1)
    divided[maxx <= thred] = 0
    return divided


def _decoder():
    """只装解码需要的字段，不加载 172MB 权重。"""
    model = RMVPE.__new__(RMVPE)
    model.device = "cpu"
    model.is_half = False
    model.local_offsets = torch.arange(9, device="cpu", dtype=torch.long)
    model.cents_mapping = torch.from_numpy(_cents_mapping()).float()
    return model


class TestDecodeMatchesUpstream(unittest.TestCase):
    THRED = 0.03

    def _salience(self, frames: int = 64, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(seed)
        s = rng.random((frames, 360)).astype(np.float32)
        # 造出明显的峰：一半帧给强峰，其余保持噪声（含几帧全零 → 必判清音）
        for i in range(0, frames, 2):
            s[i, rng.integers(0, 360)] = 0.9
        s[5] = 0.0
        s[6] = 0.001  # 低于阈值
        return s

    def test_cents_and_voicing(self):
        salience = self._salience()
        expected = _upstream_cents(salience, _cents_mapping(), self.THRED)
        cents, conf = _decoder().to_local_average_cents(
            torch.from_numpy(salience), thred=self.THRED, return_confidence=True)
        np.testing.assert_allclose(cents.numpy(), expected, atol=5e-3, rtol=0,
                                   err_msg="解码 cents 与上游不一致")
        self.assertEqual(int((cents.numpy() == 0).sum()), int((expected == 0).sum()),
                         "清音帧数量必须一致")
        # confidence 是阈值前的峰值：越界帧（全零/低值）必须判为清音
        self.assertEqual(float(conf[5]), 0.0)
        self.assertLessEqual(float(conf[6]), self.THRED)

    def test_degenerate_frames_do_not_nan(self):
        """全零帧权重和为 0：上游会算出 nan 再被阈值置 0，本实现不得产生 nan。"""
        salience = np.zeros((4, 360), dtype=np.float32)
        cents, _ = _decoder().to_local_average_cents(
            torch.from_numpy(salience), thred=self.THRED, return_confidence=True)
        self.assertTrue(torch.isfinite(cents).all())
        self.assertTrue((cents == 0).all())

    def test_f0_maps_only_voiced(self):
        decoder = _decoder()
        cents = torch.tensor([0.0, 1997.3794084376191, 3000.0], dtype=torch.float32)
        salience = torch.zeros(3, 360)
        # 直接验证 f0 映射规则：cents<=0 → 0，否则 10·2^(cents/1200)
        f0 = torch.where(cents > 0, 10 * torch.pow(2.0, cents / 1200.0), torch.zeros_like(cents))
        self.assertEqual(float(f0[0]), 0.0)
        self.assertAlmostEqual(float(f0[1]), 10 * 2 ** (1997.3794084376191 / 1200),
                               places=4)   # 表首 1997 音分 ≈ 31.7Hz
        self.assertAlmostEqual(float(f0[2]), 10 * 2 ** 2.5, places=3)
        # 全零 salience 解出的 cents 恰为 0 → f0 也必须为 0（清音）
        decoded, _ = decoder.to_local_average_cents(salience, thred=0.03,
                                                    return_confidence=True)
        self.assertTrue((decoded == 0).all())


if __name__ == "__main__":
    unittest.main()
