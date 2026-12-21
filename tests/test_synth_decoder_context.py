"""合成窗口契约 — decoder 两侧上下文帧的补与丢（不需要 GPU、不需要权重）。

`return_length` 窗口的第一帧就是要输出的那一帧，而 decoder 的卷积会在窗口边缘
读到零填充：不补上下文，每块输出的前 4 帧都是「左边没有上下文」时合成的产物，
与整段推理不一致（实测 GeneratorNSF 的帧级感受野正是 ±4 帧）。

这里用桩件把窗口切片与「丢弃量」钉死：dec 输出的样本值等于其下标，于是返回
张量的首尾样本值直接暴露出丢了多少帧。
"""
import math
import unittest

import torch

from rvc.models.synthesizer import _SynthesizerTrnMsBase


class _Dec:
    """桩 decoder：upp=4，输出每个样本的值 = 其在拉伸后窗口内的下标。"""

    upp = 4

    def __init__(self):
        self.seen = None

    def __call__(self, z, f0, g=None, n_res=None, noise=None, phase0=None):
        self.seen = (z.shape[-1], f0.shape[-1], n_res)
        frames = z.shape[-1] if n_res is None else int(n_res)
        return torch.arange(frames * self.upp, dtype=torch.float32).view(1, 1, -1)


class _Flow:
    def __init__(self):
        self.seen_len = None

    def __call__(self, z, mask, g=None, reverse=False):
        self.seen_len = z.shape[-1]
        return z


class _EncP:
    def __init__(self, inter=2):
        self.inter = inter

    def __call__(self, phone, pitch, lengths, head):
        b, _, t = phone.shape
        t = t - head
        m = torch.zeros(b, self.inter, t)
        logs = torch.zeros(b, self.inter, t)
        mask = torch.ones(b, 1, t)
        return m, logs, mask


def _fake_synth(p_len, inter=2):
    synth = _SynthesizerTrnMsBase.__new__(_SynthesizerTrnMsBase)
    synth.emb_g = lambda sid: torch.zeros(1, 4, 1)
    synth.enc_p = _EncP(inter)
    synth.flow = _Flow()
    synth.dec = _Dec()
    return synth


def _z_noise_len(p_len, skip_head, left):
    """z 场长度必须与 m_p 同形（起点 = flow_lead_frames）。"""
    from rvc.models.synthesizer import flow_lead_frames

    return p_len - flow_lead_frames(skip_head, left)


class TestDecoderContext(unittest.TestCase):
    def _run(self, skip_head, length, left, right, p_len=60, return_length2=None):
        synth = _fake_synth(p_len)
        win = left + length + right
        # 上游口径：无 formant 时 return_length2 = return_length（不是整窗帧数）
        rl2 = length if return_length2 is None else return_length2
        out = _SynthesizerTrnMsBase.infer(
            synth,
            phone=torch.zeros(1, 1, p_len),
            phone_lengths=torch.tensor([p_len]),
            pitch=torch.ones(1, p_len, dtype=torch.long),
            nsff0=torch.full((1, p_len), 100.0),
            sid=torch.tensor([0]),
            skip_head=skip_head,
            return_length=length,
            return_length2=rl2,
            z_noise=torch.zeros(1, 2, _z_noise_len(p_len, skip_head, left)),
            exc_noise=torch.zeros(1, win * 4, 1),
            phase0=torch.zeros(1, 1, 1),
            dec_context=(left, right),
        )[0]
        return synth, out

    def test_window_covers_both_sides_and_output_drops_them(self):
        left, right, length = 4, 3, 11
        synth, out = self._run(30, length, left, right)
        # decoder 实际吃 left+length+right 帧，两侧都喂到了
        frames, f0_frames, n_res = synth.dec.seen
        self.assertEqual(frames, left + length + right)
        self.assertEqual(f0_frames, left + length + right)
        self.assertIsNone(n_res, "无 formant 时不该触发拉伸")
        # 返回的正好是丢掉左右上下文之后的那一段（样本值 = 下标）
        self.assertEqual(out.shape[-1], length * 4)
        self.assertEqual(float(out[0, 0, 0]), left * 4)
        self.assertEqual(float(out[0, 0, -1]), (left + length) * 4 - 1)

    def test_zero_context_keeps_previous_behaviour(self):
        synth, out = self._run(30, 11, 0, 0)
        frames, f0_frames, _ = synth.dec.seen
        self.assertEqual(frames, 11)
        self.assertEqual(f0_frames, 11)
        self.assertEqual(out.shape[-1], 11 * 4)
        self.assertEqual(float(out[0, 0, 0]), 0.0)

    def test_flow_context_precedes_decoder_left_edge(self):
        """z 场起点在「窗口最左帧」再往前 FLOW_CONTEXT 帧。

        decoder 补了 left 帧左上下文后，最左帧 = skip_head - left；flow 在那几帧
        上同样需要完整感受野，否则补进来的上下文本身是边缘产物。
        """
        from rvc.models.synthesizer import (
            FLOW_CONTEXT_COMPENSATION_FRAMES,
            flow_lead_frames,
        )

        left, skip_head, p_len = 4, 30, 60
        synth, _ = self._run(skip_head, 11, left, 0)
        flow_head = p_len - synth.flow.seen_len
        self.assertEqual(flow_head, flow_lead_frames(skip_head, left))
        self.assertEqual(skip_head - left - flow_head,
                         FLOW_CONTEXT_COMPENSATION_FRAMES)

    def test_window_out_of_range_is_readable_error(self):
        with self.assertRaises(ValueError) as ctx:
            self._run(2, 11, 4, 0)          # 左侧要 4 帧，f0 里只剩 2 帧
        self.assertIn("合成窗口越界", str(ctx.exception))

    def test_formant_stretch_applies_to_window_then_drops_scaled(self):
        """上游 return_length2 是消费区帧数；上下文整窗按同一拉伸比换算。"""
        left, right, length = 4, 0, 10
        win = left + length + right           # 14
        base_rl2 = 20                         # 消费区拉 2 倍（factor=2）
        synth = _fake_synth(60)
        out = _SynthesizerTrnMsBase.infer(
            synth,
            phone=torch.zeros(1, 1, 60),
            phone_lengths=torch.tensor([60]),
            pitch=torch.ones(1, 60, dtype=torch.long),
            nsff0=torch.full((1, 60), 100.0),
            sid=torch.tensor([0]),
            skip_head=30, return_length=length, return_length2=base_rl2,
            z_noise=torch.zeros(1, 2, _z_noise_len(60, 30, left)),
            exc_noise=torch.zeros(1, win * 4, 1),
            phase0=torch.zeros(1, 1, 1),
            dec_context=(left, right),
        )[0]
        total = int(math.ceil(win * (base_rl2 / length)))
        self.assertEqual(synth.dec.seen[2], total)
        scale = total / win
        self.assertEqual(float(out[0, 0, 0]), round(left * scale) * 4)
        self.assertEqual(out.shape[-1], math.ceil(length * scale) * 4)


if __name__ == "__main__":
    unittest.main()
