"""F0 帧坐标契约 — 「下标 j = 输入第 j 个 10ms 帧」，两条提取路径都不许漂。

100fps 的特征帧 j 从第 160j 个样本起算（HuBERT 卷积栈 padding=0），所以 F0 帧 j
必须覆盖同一段起点，合成器里音高与内容才对得上。两处会破坏它：

1. FCPE 尾窗若直接取 `[-n_tail:]`，起点落在两个帧栅格点之间（差 `total % 160`
   个样本），前导零一补，坐标就整体偏了那点余量；
2. `_sync_f0_parallel` 若把帧数差额补在**头部**，整段 F0 会往后推。

两处都不报错、不崩，只是音高与内容错开不到一帧——所以在这里钉死。
"""
import unittest

import torch

from rvc.core.constants import FCPE_TAIL_WINDOW_SEC, HUBERT_FRAME_SIZE, HUBERT_SAMPLE_RATE
from rvc.pipeline.context import InferenceContext
from rvc.pipeline.pipeline import InferencePipeline
from rvc.pipeline.pitch.extractor import _tail_window
from rvc.pipeline.state import EngineState

_N_TAIL = (int(HUBERT_SAMPLE_RATE * FCPE_TAIL_WINDOW_SEC) // HUBERT_FRAME_SIZE) * HUBERT_FRAME_SIZE


class TestTailWindowGrid(unittest.TestCase):
    def test_start_lands_on_frame_grid(self):
        """起点必须是帧长的整数倍——前导零才补得回原坐标。"""
        for total in (18560, 18500, 16077, 40000, 9999, 9601):
            start, skip = _tail_window(total, HUBERT_SAMPLE_RATE)
            self.assertEqual(start, skip * HUBERT_FRAME_SIZE,
                             f"total={total}: 起点 {start} 不在 {HUBERT_FRAME_SIZE} 栅格上")
            if start:
                self.assertGreater(skip, 0, f"total={total} 走了尾窗就必须补前导零")

    def test_window_covers_tail_and_only_overshoots_by_a_sub_frame(self):
        """窗口至少 0.6s，最多多带不到一帧（多带是为了对齐栅格）。"""
        for total in (18560, 18500, 16077, 40000, 9999, 9601):
            start, _ = _tail_window(total, HUBERT_SAMPLE_RATE)
            covered = total - start
            self.assertGreaterEqual(covered, _N_TAIL, f"total={total}: 窗口不够长")
            self.assertLess(covered, _N_TAIL + HUBERT_FRAME_SIZE,
                            f"total={total}: 多带的内容超过一帧，白算")

    def test_frame_coordinates_add_up(self):
        """前导零帧数 × 帧长 + 窗口长度 == 原输入长度（坐标严格可还原）。"""
        for total in (18560, 18500, 16077, 40000, 9999, 9601):
            start, skip = _tail_window(total, HUBERT_SAMPLE_RATE)
            self.assertEqual(skip * HUBERT_FRAME_SIZE + (total - start), total)

    def test_short_buffer_uses_whole_audio(self):
        for total in (_N_TAIL, 4000, 0):
            self.assertEqual(_tail_window(total, HUBERT_SAMPLE_RATE), (0, 0),
                             f"total={total} 不该截窗")


class TestSyncF0Alignment(unittest.TestCase):
    def _pipeline(self):
        pipe = InferencePipeline.__new__(InferencePipeline)
        pipe.state = EngineState(device="cpu")   # f0_stream=None：不走流同步
        return pipe

    def test_short_f0_is_padded_at_tail(self):
        ctx = InferenceContext()
        ctx.p_len = 6
        ctx._f0_raw_untruncated = torch.tensor([1.0, 2.0, 3.0, 4.0])
        InferencePipeline._sync_f0_parallel(self._pipeline(), ctx)
        self.assertEqual(ctx.f0_raw.tolist(), [[1.0, 2.0, 3.0, 4.0, 0.0, 0.0]],
                         "缺的帧补在尾部：补在头部会把 F0 整体往后推")

    def test_long_f0_is_truncated_from_head(self):
        ctx = InferenceContext()
        ctx.p_len = 3
        ctx._f0_raw_untruncated = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        InferencePipeline._sync_f0_parallel(self._pipeline(), ctx)
        self.assertEqual(ctx.f0_raw.tolist(), [[1.0, 2.0, 3.0]])

    def test_exact_length_is_untouched(self):
        ctx = InferenceContext()
        ctx.p_len = 3
        ctx._f0_raw_untruncated = torch.tensor([1.0, 2.0, 3.0])
        InferencePipeline._sync_f0_parallel(self._pipeline(), ctx)
        self.assertEqual(ctx.f0_raw.tolist(), [[1.0, 2.0, 3.0]])


if __name__ == "__main__":
    unittest.main()
