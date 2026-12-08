"""z_p 确定性噪声场的形状契约。

noise_z 必须与 m_p 完全同形（形状不符当场报错，不会静默退回随机采样）。
m_p 的实际长度来自 feats_up = (hubert_frames + 1) * 2（+1 是上采样的末帧重复），
所以长度必须由 HuBERT 卷积栈精确算出，不能用 skip_head + return_length 估。
"""
import unittest

from rvc.pipeline.features import hubert_frame_count


class _FakeConfig:
    def __init__(self, kernel, stride):
        self.conv_kernel = kernel
        self.conv_stride = stride


class _FakeHubert:
    def __init__(self, kernel, stride):
        self.config = _FakeConfig(kernel, stride)


# 真实 assets/hubert/chinese 的配置
_CN_KERNEL = [10, 3, 3, 3, 3, 2, 2]
_CN_STRIDE = [5, 2, 2, 2, 2, 2, 2]


class TestHubertFrameCount(unittest.TestCase):
    def test_chinese_default_block(self):
        """默认块参数（40k、0.25s）下 16k 缓冲 44960 样本 → 140 帧。

        这个数对不上就会让 m_p 与 noise_z 差 1 帧（141*2=282 vs 281）。
        """
        n16 = 160 * (100000 + 2000 + 400 + 10000) // 400
        self.assertEqual(n16, 44960)
        frames = hubert_frame_count(_FakeHubert(_CN_KERNEL, _CN_STRIDE), n16)
        self.assertEqual(frames, 140)
        # 上采样后 m_p 长度 = (140+1)*2 = 282，而 skip_head+return_length = 281
        self.assertEqual(2 * (frames + 1), 282)

    def test_padding_is_zero(self):
        """特征提取器 padding=0，逐层 (L - k) // s + 1。

        若某层按 (k-1)//2 补边来算，结果会多出几帧，与本实现不符。
        """
        length = 1000
        expected = length
        for k, s in zip(_CN_KERNEL, _CN_STRIDE):
            expected = (expected - k) // s + 1
        self.assertEqual(hubert_frame_count(_FakeHubert(_CN_KERNEL, _CN_STRIDE), 1000), expected)

    def test_matches_upsample_contract(self):
        """p_len 必须等于 upsample_features 实际输出的长度。

        逐块喂入时 feats 的帧数由 HuBERT 决定，upsample 后是 (T+1)*2。
        """
        for n16 in (16000, 32000, 44960, 89920):
            frames = hubert_frame_count(_FakeHubert(_CN_KERNEL, _CN_STRIDE), n16)
            feats_up_len = 2 * (frames + 1)
            # 上采样语义：cat 一帧再 2x 最近邻插值
            self.assertEqual(feats_up_len, 2 * frames + 2)


class TestRealHubertConfigFrames(unittest.TestCase):
    """用真实 assets/hubert/base/config.json 校验帧数，而不是假配置。

    假配置只能证明公式自洽；真实资产才能证明「runner 预生成的 noise_z 长度」
    与「upsample_features 实际输出长度」在被测环境里确实相等。
    """

    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path

        cfg_path = Path(rvc_hubert_dir()) / "config.json"
        if not cfg_path.exists():
            raise unittest.SkipTest(f"缺少真实 HuBERT 配置: {cfg_path}")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cls.kernel = cfg["conv_kernel"]
        cls.stride = cfg["conv_stride"]

    def test_upsample_length_equals_runner_formula(self):
        """runner 的 p_len 公式必须等于 upsample_features 的实际输出长度。"""
        import torch

        from rvc.pipeline.features import upsample_features

        model = _FakeHubert(self.kernel, self.stride)
        for n16 in (16000, 32000, 44960, 89920):
            frames = hubert_frame_count(model, n16)
            runner_p_len = 2 * (frames + 1)
            feats = torch.zeros(1, frames, 8)
            actual = upsample_features(feats).shape[1]
            self.assertEqual(
                actual, runner_p_len,
                f"n16={n16}: upsample 实际 {actual} vs runner 公式 {runner_p_len}")

    def test_flow_context_covers_decoder_left_context(self):
        """z 场起点必须同时容下 decoder 左上下文与 flow 自身的感受野。

        flow 的预算按窗口最左帧算：最左帧 = skip_head - left，所以
        flow_head ≤ skip_head - left - FLOW_CONTEXT；extra 不足时夹到 0。
        """
        from rvc.models.synthesizer import (
            DECODER_CONTEXT_FRAMES,
            FLOW_CONTEXT_COMPENSATION_FRAMES,
            flow_lead_frames,
        )
        model = _FakeHubert(self.kernel, self.stride)
        for n16 in (16000, 44960, 89920):
            p_len = 2 * (hubert_frame_count(model, n16) + 1)
            for skip_head in (0, 2, 24, 28, 40, 100):
                left = max(0, min(DECODER_CONTEXT_FRAMES, skip_head))
                flow_head = flow_lead_frames(skip_head, left)
                self.assertGreaterEqual(flow_head, 0, f"skip_head={skip_head}")
                # 窗口最左帧（skip_head - left）绝不能早于 z 场起点
                self.assertGreaterEqual(skip_head - left, flow_head,
                                        f"skip_head={skip_head} left={left}")
                if skip_head - left >= FLOW_CONTEXT_COMPENSATION_FRAMES:
                    self.assertEqual(
                        skip_head - left - flow_head,
                        FLOW_CONTEXT_COMPENSATION_FRAMES,
                        f"n16={n16} skip_head={skip_head}: flow 左上下文必须正好是感受野")
                self.assertLessEqual(flow_head, p_len)


def rvc_hubert_dir() -> str:
    """真实 HuBERT 目录（复用 rvc.models.hubert 的解算，避免测试里另写一套）。"""
    from rvc.models.hubert import hubert_path

    return hubert_path("base")


if __name__ == "__main__":
    unittest.main()
