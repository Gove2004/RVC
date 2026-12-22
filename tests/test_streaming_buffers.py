"""推理运行器的缓冲区契约 — 几何换算、滚动缓冲、formant 档位覆盖。

这些算术此前埋在 init_processing / prewarm_formant 里，只能开流实跑验证。
抽到 rvc.streaming.buffers 后无需 GPU 即可锁住；滚动缓冲用假重采样器在 CPU
张量上跑真实的 _stage_preprocess，锁住"历史不被改写"这条最易回归的性质。
"""
import unittest

import numpy as np
import torch

from rvc.core.config import FORMANT_MAX, FORMANT_MIN
from rvc.core.constants import HUBERT_FRAME_SIZE
from rvc.pipeline.state import EngineState
from rvc.pipeline.synthesis import quantize_formant_frames
from rvc.streaming.buffers import buffer_geometry, formant_frame_range
from rvc.streaming.runner import InferenceRunner


class TestBufferGeometry(unittest.TestCase):
    def test_lengths_align_to_10ms(self):
        for sr in (40000, 44100, 48000, 96000):
            with self.subTest(sr=sr):
                g = buffer_geometry(sr, 0.2537, 0.1173, 2.3456)
                zc = sr // 100
                for name in ("block_samples", "crossfade_samples", "extra_samples",
                             "sola_buffer_samples", "sola_search_samples"):
                    self.assertEqual(getattr(g, name) % zc, 0, name)

    def test_sola_overlap_never_exceeds_block(self):
        """淡化区不许越过当前块：越过后存下的尾巴是已淡化的采样。

        apply_sola 原地改 `infer[:sola_buffer]`，存给下一块的尾巴是
        `infer[block:block+sola_buffer]`。S > block 时两者重叠，下一块的交叉淡化
        再乘一次窗，`fade_in + fade_out = 1` 不再成立（实测常量信号第二块塌到 0.5）。
        """
        for sr in (32000, 40000, 44100, 48000, 96000):
            for block in (0.02, 0.05, 0.1, 0.25, 0.5):
                for crossfade in (0.02, 0.05, 0.1, 0.5, 1.0):
                    with self.subTest(sr=sr, block=block, crossfade=crossfade):
                        g = buffer_geometry(sr, block, crossfade, 1.0)
                        self.assertLessEqual(g.sola_buffer_samples, g.block_samples)

    def test_sola_overlap_capped_at_100ms(self):
        """上限只约束"能调多长"，用户自己的 crossfade_time 更短时原样保留。"""
        g = buffer_geometry(40000, 0.25, 0.50, 2.0)
        self.assertEqual(g.sola_buffer_samples, 10 * 400)
        self.assertEqual(g.crossfade_samples, 20000)
        short = buffer_geometry(40000, 0.25, 0.04, 2.0)
        self.assertEqual(short.sola_buffer_samples, short.crossfade_samples)
        # crossfade 比 block 长时，重叠被压到 block（见上一条不变量）
        narrow = buffer_geometry(40000, 0.05, 0.10, 2.0)
        self.assertEqual(narrow.sola_buffer_samples, narrow.block_samples)

    def test_return_length_is_block_plus_sola(self):
        g = buffer_geometry(48000, 0.25, 0.10, 2.0)
        self.assertEqual(
            g.return_length * g.samples_per_centis,
            g.block_samples + g.sola_buffer_samples + g.sola_search_samples,
        )
        self.assertEqual(g.skip_head, g.extra_samples // g.samples_per_centis)

    def test_16k_lengths_scale_by_frame_size(self):
        for sr in (40000, 44100, 48000, 96000):
            with self.subTest(sr=sr):
                g = buffer_geometry(sr, 0.25, 0.10, 2.0)
                self.assertEqual(g.block_samples_16k,
                                 HUBERT_FRAME_SIZE * g.block_samples // g.samples_per_centis)
                # 16k 缓冲仍必须含 extra 上下文窗（HuBERT/F0 要看全窗），且尾巴
                # 按 crossfade 算：比 work 缓冲多出的那截是 decoder 的右侧上下文
                self.assertEqual(g.buffer_16k_samples,
                                 HUBERT_FRAME_SIZE
                                 * (g.extra_samples + g.crossfade_samples
                                    + g.sola_search_samples + g.block_samples)
                                 // g.samples_per_centis)

    def test_work_buffer_holds_only_output_tail(self):
        """work 缓冲只服务输出侧（RMS 参考 + work→16k 重采样），不含 extra。

        长度不变量：`work - 合成窗 == crossfade - sola_buffer`。`apply_rms_mix`
        取的是缓冲**前** n 个样本，参考区间要落在与 `infer` 同一段内容上，就必须
        让缓冲比窗口长出「消费窗末端到缓冲末端」的那段距离——它恰好等于
        `crossfade - sola_buffer`（HuBERT 卷积栈 padding=0，p_len 比缓冲的 10ms
        帧数多 0~1 帧，多出来的部分就是 dec_context_right 的来源）。
        取少了参考整体后移、取多了前移，都是几十到上百毫秒级的包络错位。
        """
        for bt, cf in ((0.25, 0.10), (0.05, 0.10), (0.02, 0.20), (0.05, 0.05),
                       (0.03, 0.06), (0.10, 0.10)):
            with self.subTest(block=bt, crossfade=cf):
                g = buffer_geometry(48000, bt, cf, 1.0)
                window = g.return_length * g.samples_per_centis
                # 由 16k 缓冲反推：它铺满 C 个 10ms 帧，消费窗只吃末尾
                # return_length 帧，末端因此比缓冲末端早 C - need 帧。
                c_frames = g.buffer_16k_samples // HUBERT_FRAME_SIZE
                need = g.skip_head + g.return_length
                self.assertEqual(
                    g.work_buffer_samples - window,
                    (c_frames - need) * g.samples_per_centis,
                    "work 比合成窗多出的那段，必须等于消费窗末端到缓冲末端的距离")
                self.assertEqual(
                    g.work_buffer_samples,
                    g.crossfade_samples + g.sola_search_samples + g.block_samples)
                # 两条缓冲的尾巴必须等长（换算到 16k 域后）：同一个几何量，
                # 16k 侧那一截就是 dec_context_right 的全部来源。
                self.assertEqual(
                    g.buffer_16k_samples
                    - HUBERT_FRAME_SIZE * g.extra_samples // g.samples_per_centis,
                    HUBERT_FRAME_SIZE * g.work_buffer_samples // g.samples_per_centis)
        g = buffer_geometry(40000, 0.25, 0.10, 2.0)
        # extra 不得混进 work 缓冲
        self.assertLess(g.work_buffer_samples, g.extra_samples)
        # 且够重采样取尾部上下文
        self.assertGreaterEqual(g.work_buffer_samples,
                                g.block_samples + 2 * g.samples_per_centis)


class TestFormantFrameRange(unittest.TestCase):
    def test_covers_every_quantized_frame_in_range(self):
        """预捕获少覆盖一档，运行中拖到那档就会在回调线程里现场捕获（断音）。"""
        for rl in (1, 7, 30, 36, 101):
            with self.subTest(return_length=rl):
                covered = set(formant_frame_range(rl, FORMANT_MIN, FORMANT_MAX))
                for semitone in np.linspace(FORMANT_MIN, FORMANT_MAX, 201):
                    factor = 2.0 ** (float(semitone) / 12.0)
                    frames = quantize_formant_frames(rl, factor)
                    self.assertIn(frames, covered)

    def test_matches_quantized_frames_at_both_ends(self):
        rl = 36
        rng = formant_frame_range(rl, FORMANT_MIN, FORMANT_MAX)
        self.assertEqual(rng.start, quantize_formant_frames(rl, 2.0 ** (FORMANT_MIN / 12.0)))
        self.assertEqual(rng.stop - 1, quantize_formant_frames(rl, 2.0 ** (FORMANT_MAX / 12.0)))

    def test_never_below_one_frame(self):
        self.assertGreaterEqual(formant_frame_range(1, FORMANT_MIN, FORMANT_MAX).start, 1)


class TestWindowFitsInFeatureFrames(unittest.TestCase):
    """消费窗必须落在 HuBERT 上采样帧数内：p_len >= skip_head + return_length。

    `p_len = 2×(HuBERT 帧数+1)`，与缓冲时长不整除时会比需求多 0~1 帧
    （crossfade>100ms 时更多，因为 16k 缓冲按原始 crossfade 预留、合成窗按
    sola_buffer 上限算）。多出来是合法上下文，**少**则消费窗被截断。
    """

    class _Cfg:
        conv_kernel = [10, 3, 3, 3, 3, 2, 2]
        conv_stride = [5, 2, 2, 2, 2, 2, 2]

    class _Hub:
        config = None

    def test_never_negative_over_grid(self):
        from rvc.pipeline.features import hubert_frame_count

        hub = self._Hub()
        hub.config = self._Cfg()
        for sr in (32000, 40000, 44100, 48000):
            for block in (0.02, 0.05, 0.10, 0.20):
                for cross in (0.02, 0.05, 0.10, 0.30):
                    for extra in (0.3, 1.0, 2.5):
                        with self.subTest(sr=sr, block=block, cross=cross, extra=extra):
                            g = buffer_geometry(sr, block, cross, extra)
                            p_len = 2 * (hubert_frame_count(hub, g.buffer_16k_samples) + 1)
                            self.assertGreaterEqual(
                                p_len, g.skip_head + g.return_length,
                                "消费窗超出特征帧数：会被截断成静默/错位")


class _FakeResampler:
    """记录输入长度、返回定长零，替代 work_sr→16k 的 TatResample。"""

    def __init__(self, out_len):
        self.out_len = out_len
        self.input_lengths = []

    def __call__(self, x):
        self.input_lengths.append(int(x.numel()))
        return torch.zeros(self.out_len, dtype=torch.float32)


def _rolling_runner(sr=40000, block_time=0.10, crossfade_time=0.10, extra_time=0.50):
    """在 CPU 上搭一个只够跑 _stage_preprocess 的 runner。"""
    g = buffer_geometry(sr, block_time, crossfade_time, extra_time)
    state = EngineState(device="cpu")
    state.work_sr = sr
    state.samples_per_centis = g.samples_per_centis
    state.block_samples = g.block_samples
    state.block_samples_16k = g.block_samples_16k
    state.input_wav_work = torch.zeros(g.work_buffer_samples)
    state.input_wav_work_swap = torch.empty_like(state.input_wav_work)
    state.input_wav_16k = torch.zeros(g.buffer_16k_samples)
    state.input_wav_16k_swap = torch.empty_like(state.input_wav_16k)
    # 输出比真实重采样多 HUBERT_FRAME_SIZE 个样本，供 _stage_preprocess 切掉头部
    state.resampler_work_to_16k = _FakeResampler(g.block_samples_16k + HUBERT_FRAME_SIZE)
    runner = InferenceRunner.__new__(InferenceRunner)
    runner.state = state
    return runner, g


class TestRollingBuffers(unittest.TestCase):
    def test_work_buffer_keeps_block_history_in_order(self):
        runner, g = _rolling_runner()
        state = runner.state
        blocks = [torch.full((g.block_samples,), float(i + 1)) for i in range(12)]
        for b in blocks:
            runner._stage_preprocess(b)
        # 缓冲长度不必是整块数，只校验末尾若干个整块的顺序与内容
        n_whole = g.work_buffer_samples // g.block_samples
        expected = torch.cat(blocks[-n_whole:])
        self.assertTrue(torch.equal(state.input_wav_work[-expected.numel():], expected))

    def test_16k_write_only_touches_current_block(self):
        """重采样输出只写当前块尾部；写进修正帧会改写上一块尾部，让 HuBERT
        看到的历史每块都被"修正"，连续累积后特征漂移。"""
        runner, g = _rolling_runner()
        state = runner.state
        total = g.buffer_16k_samples
        state.input_wav_16k[:] = torch.arange(total, dtype=torch.float32) + 1.0
        before = state.input_wav_16k.clone()
        runner._stage_preprocess(torch.zeros(g.block_samples))
        shifted = before[g.block_samples_16k:]
        self.assertTrue(torch.equal(
            state.input_wav_16k[:total - g.block_samples_16k], shifted))
        self.assertTrue(torch.equal(
            state.input_wav_16k[-g.block_samples_16k:],
            torch.zeros(g.block_samples_16k)))

    def test_resampler_sees_two_centis_of_context(self):
        runner, g = _rolling_runner()
        runner._stage_preprocess(torch.zeros(g.block_samples))
        self.assertEqual(runner.state.resampler_work_to_16k.input_lengths,
                         [g.block_samples + 2 * g.samples_per_centis])

    def test_double_buffer_swaps_objects(self):
        runner, _ = _rolling_runner()
        state = runner.state
        work_a, work_b = state.input_wav_work, state.input_wav_work_swap
        k_a, k_b = state.input_wav_16k, state.input_wav_16k_swap
        runner._stage_preprocess(torch.zeros(state.block_samples))
        self.assertIs(state.input_wav_work, work_b)
        self.assertIs(state.input_wav_work_swap, work_a)
        self.assertIs(state.input_wav_16k, k_b)
        self.assertIs(state.input_wav_16k_swap, k_a)


class TestAnchorPinning(unittest.TestCase):
    def test_anchor_prefix_survives_every_block(self):
        """每块滚动后锚点仍固定在最旧端前缀，不被实时历史挤掉。"""
        runner, g = _rolling_runner()
        n = 4 * HUBERT_FRAME_SIZE
        anchor = torch.arange(1, n + 1, dtype=torch.float32)
        runner._anchor_16k = anchor
        runner._anchor_samples = n
        for step in range(3):
            runner._stage_preprocess(torch.full((g.block_samples,), float(step + 1)))
            self.assertTrue(torch.equal(runner.state.input_wav_16k[:n], anchor),
                            f"第 {step + 1} 块后锚点前缀被改写")
            # 锚点右侧仍是实时历史区（当前块后面不会在左侧被覆盖）
            self.assertEqual(runner.state.input_wav_16k.shape,
                             (g.buffer_16k_samples,))

    def test_no_anchor_keeps_original_rolling(self):
        """未配置锚点时行为不变：前缀按原样左移，不额外回写。"""
        runner, g = _rolling_runner()
        state = runner.state
        state.input_wav_16k[:] = torch.arange(g.buffer_16k_samples, dtype=torch.float32)
        before = state.input_wav_16k.clone()
        runner._stage_preprocess(torch.zeros(g.block_samples))
        self.assertTrue(torch.equal(
            state.input_wav_16k[:g.buffer_16k_samples - g.block_samples_16k],
            before[g.block_samples_16k:]))


if __name__ == "__main__":
    unittest.main()