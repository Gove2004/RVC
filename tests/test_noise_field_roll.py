"""噪声场「内容锁定」契约 — 滚动语义、步长与乒乓缓冲。

两类噪声场（z_p 后验噪声、NSF 激励噪声）都必须是**内容的函数**：
同一绝对内容位置在任何块里都要拿到同一个 ε。缓冲每块左移 adv 帧，所以噪声场
必须同步左移，尾部补新噪声。

只生成一次然后每块原样复用会让内容与噪声脱钩 —— 等价于每块重抽噪声，交接处
两份渲染谱包络不同，交叉淡化即产生重影/梳状。这里锁死三条：

1. 滚动 = 前 L-adv 个值逐位保留（顺序不变），只换尾部 adv 个；
2. z 场步长 = 每块 10ms 帧数；激励场步长 = 帧数 × upp（未拉伸域）；
3. 乒乓：滚完 scratch 变成当前场，不分配新张量（热路径零分配）。
"""
import unittest

import torch

from rvc.pipeline.state import EngineState
from rvc.streaming.runner import InferenceRunner


def _runner(block_samples=2000, zc=400, z_len=10, upp=4, exc_len=40):
    st = EngineState(device="cpu")
    st.samples_per_centis = zc
    st.block_samples = block_samples
    st.noise_z = torch.arange(z_len, dtype=torch.float32).view(1, 1, z_len).repeat(1, 2, 1)
    st.noise_z_scratch = torch.empty_like(st.noise_z)
    st.exc_noise = (torch.arange(exc_len, dtype=torch.float32)
                    .view(1, exc_len, 1).repeat(1, 1, 1))
    st.exc_noise_scratch = torch.empty_like(st.exc_noise)
    st.exc_noise_upp = upp
    runner = InferenceRunner.__new__(InferenceRunner)
    runner.state = st
    return runner, st


class TestRollNoiseField(unittest.TestCase):
    def test_z_field_keeps_history_and_refills_tail(self):
        runner, st = _runner()
        before = st.noise_z.clone()
        runner._advance_noise_fields()          # adv = 2000 // 400 = 5 帧
        after = st.noise_z
        self.assertTrue(torch.equal(after[..., :5], before[..., 5:]),
                        "前 L-adv 个值必须逐位保留（内容与噪声的绑定就靠它）")
        self.assertFalse(torch.equal(after[..., 5:], before[..., 5:]),
                         "尾部 adv 个必须是新噪声，否则内容推进后没有新随机量")

    def test_exc_field_step_is_frames_times_upp(self):
        runner, st = _runner()
        before = st.exc_noise.clone()
        runner._advance_noise_fields()          # 5 帧 × upp 4 = 20 样本
        # 激励场形状 (1, L, 1)：样本轴是 dim=1，不是最后一维
        self.assertTrue(torch.equal(st.exc_noise[:, :20], before[:, 20:]))
        self.assertFalse(torch.equal(st.exc_noise[:, 20:], before[:, 20:]))

    def test_ping_pong_swaps_buffers(self):
        runner, st = _runner()
        z0, s0 = st.noise_z, st.noise_z_scratch
        e0, es0 = st.exc_noise, st.exc_noise_scratch
        runner._advance_noise_fields()
        self.assertIs(st.noise_z, s0, "滚动后 scratch 必须变成当前场（零分配）")
        self.assertIs(st.noise_z_scratch, z0)
        self.assertIs(st.exc_noise, es0)
        self.assertIs(st.exc_noise_scratch, e0)

    def test_step_larger_than_field_resamples_whole_field(self):
        runner, st = _runner(block_samples=12000)   # adv = 30 帧 > 场长 10
        before = st.noise_z.clone()
        runner._advance_noise_fields()
        self.assertFalse(torch.equal(st.noise_z, before),
                         "步长覆盖整场时必须整体重采样")

    def test_zero_samples_per_centis_is_noop(self):
        runner, st = _runner()
        st.samples_per_centis = 0
        before = st.noise_z.clone()
        runner._advance_noise_fields()
        self.assertTrue(torch.equal(st.noise_z, before))


class TestDeterministicFieldsRequired(unittest.TestCase):
    def test_missing_fields_raise_instead_of_random(self):
        """三类确定性场都是必填：缺一个就当场失败，没有静默随机回退。"""
        from rvc.pipeline.synthesis import infer_synth_audio

        with self.assertRaises(TypeError):
            infer_synth_audio(None, None, None, None, None, None, True,
                              0, 0, 0, z_noise=None, exc_noise=torch.zeros(1, 4, 1))


class _FakeDec:
    def __init__(self, upp):
        self.upp = upp


class _FakeSynth:
    def __init__(self, upp=4):
        self.inter_channels = 8
        self.dec = _FakeDec(upp)


class _FakeCfg:
    conv_kernel = [10, 3, 3, 3, 3, 2, 2]
    conv_stride = [5, 2, 2, 2, 2, 2, 2]


class _FakeHubert:
    config = _FakeCfg()


class TestNoiseFieldShapes(unittest.TestCase):
    """两类确定性场的长度公式（形状错 = 当场报错，不会有静默回退）。"""

    def _build(self, skip_head=100, return_length=16):
        from rvc.pipeline.features import hubert_frame_count

        st = EngineState(device="cpu")
        st.skip_head = skip_head
        st.return_length = return_length
        st.synthesizer = _FakeSynth(upp=4)
        st.hubert_model = _FakeHubert()
        st.input_wav_16k = torch.zeros(160 * (100000 + 6400) // 400)   # 16k 缓冲
        runner = InferenceRunner.__new__(InferenceRunner)
        runner.state = st
        runner._init_deterministic_fields()
        p_len = 2 * (hubert_frame_count(_FakeHubert(), st.input_wav_16k.numel()) + 1)
        return st, p_len

    def test_length_matches_m_p(self):
        from rvc.models.synthesizer import flow_lead_frames

        st, p_len = self._build()
        flow_head = flow_lead_frames(st.skip_head, st.dec_context_left)
        self.assertEqual(st.noise_z.shape[-1], p_len - flow_head,
                         "z 场长度必须等于 m_p 长度")

    def test_flow_context_covers_decoder_left_context(self):
        """decoder 补的左侧上下文自己也必须有完整 flow 感受野。

        flow 的上下文预算按窗口**最左帧**算：最左帧 = skip_head - left，所以
        flow_head 必须再往前 left 帧。按 skip_head 算会让新补的 left 帧只有
        FLOW_CONTEXT-left 帧历史，补进来的上下文本身是边缘产物。
        """
        from rvc.models.synthesizer import (
            DECODER_CONTEXT_FRAMES,
            FLOW_CONTEXT_COMPENSATION_FRAMES,
            flow_lead_frames,
        )

        st, _ = self._build()                       # skip_head=100
        self.assertEqual(st.dec_context_left, DECODER_CONTEXT_FRAMES)
        flow_head = flow_lead_frames(100, st.dec_context_left)
        self.assertEqual(
            100 - flow_head, DECODER_CONTEXT_FRAMES + FLOW_CONTEXT_COMPENSATION_FRAMES,
            "flow 历史必须覆盖「decoder 左上下文 + flow 自身感受野」")
        # extra 不够时夹到 0，绝不给负起点
        self.assertEqual(flow_lead_frames(10, 4), 0)
        self.assertEqual(flow_lead_frames(0, 0), 0)

    def test_exc_field_length(self):
        """激励场覆盖**整个合成窗**（输出窗 + decoder 两侧上下文），不是只盖输出窗。"""
        from rvc.models.synthesizer import DECODER_CONTEXT_FRAMES

        st, _ = self._build()
        self.assertEqual(st.dec_context_left, DECODER_CONTEXT_FRAMES)
        self.assertEqual(st.dec_context_right, DECODER_CONTEXT_FRAMES)
        self.assertEqual(st.synth_window_frames,
                         16 + 2 * DECODER_CONTEXT_FRAMES)
        self.assertEqual(st.exc_noise.shape[1], st.synth_window_frames * 4)
        self.assertEqual(st.exc_noise_upp, 4)
        self.assertIsNotNone(st.sine_phase0)

    def test_context_clamped_to_available_frames(self):
        """左侧受 extra、右侧受消费窗余量限制：取不满就夹小，绝不允许越界。"""
        _, p_len = self._build()
        # 消费窗右侧只余 2 帧
        st_tight, _ = self._build(return_length=p_len - 100 - 2)
        self.assertEqual(st_tight.dec_context_right, 2)
        # extra 只给得起 2 帧左侧历史
        st_short, _ = self._build(skip_head=2)
        self.assertEqual(st_short.dec_context_left, 2)
        self.assertEqual(st_short.exc_noise.shape[1], st_short.synth_window_frames * 4)


class TestSinePhaseAccumulator(unittest.TestCase):
    """谐波源绝对相位 = 绝对内容时间的函数。

    SineGen 内部相位从「本块 f0 的第 0 帧」起算，等价于把窗口起点当相位零点；
    缓冲每块左移 adv 帧，同一段内容在不同块里起始相位就不同 —— 交叉淡化会混
    两个相位不同的波形。绝对相位每块必须前进「已滚出窗口的那 adv 帧」的周期数。
    """

    def _runner(self, f0_hz=217.0, adv_frames=5, upp=400, sr=40000, p_len=116):
        st = EngineState(device="cpu")
        st.samples_per_centis = sr // 100
        st.block_samples = adv_frames * st.samples_per_centis
        st.skip_head = 100
        st.model_sr = sr
        st.sine_upp = upp
        st.sine_phase0 = torch.zeros(1, 1, 1)
        runner = InferenceRunner.__new__(InferenceRunner)
        runner.state = st
        pitchf = torch.full((1, p_len), f0_hz)
        return runner, st, pitchf

    def test_phase_equals_analytic_content_time(self):
        runner, st, pitchf = self._runner()
        f0, block_sec = 217.0, 5 * 0.01
        for n in (1, 2, 7, 13, 40, 101):
            st.sine_phase0.zero_()             # 从头累加到第 n 块
            for _ in range(n):
                runner._advance_sine_phase(pitchf)
            expected = (f0 * block_sec * n) % 1.0
            got = float(st.sine_phase0.item())
            # 相位是环上的量：0.99998 与 0 只差 1.7e-5 周（约 0.01°），必须按环距判等
            err = abs(got - expected)
            err = min(err, 1.0 - err)
            self.assertLess(err, 1e-3,
                            f"第 {n} 块：相位 {got:.5f} 应等于 f0·t 的小数部分 {expected:.5f}")

    def test_phase_stays_in_unit_interval(self):
        runner, st, pitchf = self._runner()
        for _ in range(200):
            runner._advance_sine_phase(pitchf)
            v = float(st.sine_phase0.item())
            self.assertGreaterEqual(v, 0.0)
            self.assertLess(v, 1.0)


class TestSineGenUsesProvidedNoise(unittest.TestCase):
    def _gen(self):
        from rvc.models.synthesizer_decoder import SineGen
        return SineGen(samp_rate=40000)

    def test_same_noise_gives_identical_output(self):
        from rvc.models.synthesizer_decoder import SineGen  # noqa: F401

        g = self._gen()
        f0 = torch.full((1, 4), 200.0)
        noise = torch.randn(1, 4 * 400, 1)
        with torch.no_grad():
            a = g(f0, 400, noise=noise)[0]
            b = g(f0, 400, noise=noise)[0]
        self.assertTrue(torch.equal(a, b),
                        "同一份激励噪声必须给出逐位相同的激励（内容↔噪声绑定）")

    def test_shape_mismatch_raises(self):
        g = self._gen()
        f0 = torch.full((1, 4), 200.0)
        with torch.no_grad(), self.assertRaises(ValueError):
            g(f0, 400, noise=torch.randn(1, 10, 1))


if __name__ == "__main__":
    unittest.main()