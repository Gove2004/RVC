"""Synthesizer 推理调用 — 走 CUDA Graph（如果启用）。"""
import math

import torch
from torchaudio.transforms import Resample as TatResample

from rvc.runtime.graph import run_cuda_graph

# formant 重采样核缓存上限（达到该长度时整表 clear）
_RESAMPLE_KERNEL_LIMIT = 64


def cached_long_tensor(cache: dict, value: int, device: str) -> torch.Tensor:
    value = int(value)
    tensor = cache.get(value)
    if tensor is None:
        tensor = torch.tensor([value], dtype=torch.long, device=device)
        cache[value] = tensor
    return tensor


def cast_pitch_tensors(pitch: torch.Tensor, pitchf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """音高张量落到合成器的 dtype/索引类型（bins 用 long，连续 F0 用 fp16）。"""
    return pitch.long(), pitchf.half()


def infer_synth_audio(
    synthesizer,
    feats,
    p_len_t,
    pitch,
    pitchf,
    sid,
    skip_head: int,
    return_length: int,
    return_length2: int,
    z_noise,
    exc_noise,
    sine_phase0,
    dec_context: tuple[int, int] = (0, 0),
) -> torch.Tensor:
    """合成一块音频。

    skip_head/return_length/return_length2 与 dec_context 是标量，不能作为 CUDA
    Graph 输入，只能经闭包捕获，因此必须进 graph_key。feats/p_len_t/pitch/pitchf/sid
    与三类确定性场（z_noise/exc_noise/sine_phase0）是张量：作为图输入传入，回放时
    才用静态张量地址；写成外部变量会让图读到陈旧数据（沙哑/失真）。

    dec_context=(left, right)：decoder 两侧补的上下文帧数（见
    synthesizer.DECODER_CONTEXT_FRAMES）。它改变窗口形状，故进 graph_key。
    """
    tail = (skip_head, return_length, return_length2)
    graph_key = (f"synth-f0-rl2-{return_length2}-head-{skip_head}-len-{return_length}"
                 f"-ctx-{dec_context[0]}-{dec_context[1]}")
    pitch, pitchf = cast_pitch_tensors(pitch, pitchf)
    tensor_inputs = (feats, p_len_t, pitch, pitchf, sid, z_noise, exc_noise, sine_phase0)

    def call(feats_, p_len_t_, pitch_, pitchf_, sid_, z_noise_, exc_noise_, phase0_):
        return synthesizer.infer(
            feats_, p_len_t_, pitch_, pitchf_, sid_, *tail,
            z_noise=z_noise_, exc_noise=exc_noise_, phase0=phase0_,
            dec_context=dec_context)[0]

    # 只回传音频：infer 的 x_mask 与 (z, z_p, m_p, logs_p) 都是块内中间量，
    # 图回放必须 clone 输出（静态缓冲下一块就被覆写）。
    return run_cuda_graph(synthesizer, graph_key, call, *tensor_inputs)


def quantize_formant_frames(return_length: int, formant_factor: float) -> int:
    """formant 因子 → 合成器帧数（与上游 rtrvc.py 一致：向上取整，最小 1）。

    上游写法：
        return_length2 = int(np.ceil(return_length * factor))
    返回值是「消费区 return_length 帧」拉伸后的帧数；带 decoder 上下文时，
    合成器内部会按同一比例换算整个合成窗（见 Synthesizer.infer）。
    """
    return max(1, int(math.ceil(return_length * formant_factor)))


def formant_resample_freqs(formant_factor: float, sr: int) -> tuple[int, int]:
    """上游 formant 重采样的一对整数频率：(upp_res, sr // 100)。

    上游 rtrvc.py：
        upp_res = int(np.floor(factor * tgt_sr // 100))
        if upp_res != tgt_sr // 100:
            Resample(orig_freq=upp_res, new_freq=tgt_sr // 100)
    与拉伸帧数 `ceil(return_length * factor)` 配合使用；结果在模型采样率域
    重采样，之后才做模型率 → 工作采样率重采样。
    """
    target = int(sr) // 100
    upp_res = max(1, int(math.floor(float(formant_factor) * int(sr) / 100.0)))
    return upp_res, target


def apply_formant_resample(audio: torch.Tensor, orig_freq: int, new_freq: int,
                           resample_kernel: dict, device: str) -> torch.Tensor:
    """formant 偏移用重采样实现（保留共振峰位置，改变音高）。

    频率对由 `formant_resample_freqs` 按上游公式给出；缓存键就是那对频率，
    不存在复用错核的可能。
    """
    if orig_freq == new_freq:
        return audio
    key = (orig_freq, new_freq)
    if key not in resample_kernel:
        if len(resample_kernel) >= _RESAMPLE_KERNEL_LIMIT:
            resample_kernel.clear()
        resample_kernel[key] = TatResample(
            orig_freq=orig_freq,
            new_freq=new_freq,
            dtype=torch.float32,
        ).to(device)
    return resample_kernel[key](audio)
