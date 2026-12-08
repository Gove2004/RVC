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
    """formant 因子 → 合成器帧数（最近整数，最小 1 帧）。

    帧数只能取整，所以实际生效的比例是 n/return_length：分辨率 1/return_length
    是"可变速率（varispeed）式共振峰搬移"的固有代价——内部拉伸比例必须与输出
    重采样严格相等，否则音高和时长都会跟着偏，不存在更细的连续档位。

    用四舍五入而非向上取整：向上取整会让 (−1/L, 0] 这一段完全无效，滑条中性点
    两侧的误差也不对称。
    """
    return max(1, int(math.floor(return_length * formant_factor + 0.5)))


def formant_resample_pair(return_length2: int, window_frames: int) -> tuple[int, int]:
    """formant 压缩重采样的一对整数频率：(orig_freq, new_freq)。

    合成器把 `window_frames` 帧摊成 `return_length2` 帧（拉伸比 rl2/win），
    输出侧必须按**同一比例的倒数**把 rl2 帧压回 win 帧。取整数频率对
    (rl2, win) 时这个比例精确相等——重采样器只接受整数频率，一旦按采样率
    的厘秒率去近似（orig ≈ factor·sr/100），两者就差了千分之一量级：
    formant=1.1 时压缩比 1.10417 对拉伸比 1.10526，音高偏低 1.7 音分、
    每块还漏掉几个样本的内容。

    两个数很小（现役 21 与 19）不影响质量：TatResample 的核按频率**比**构建，
    归一化截止频率只由比例决定（≈0.45 倍奈奎斯特），与频率的绝对大小无关，
    核长 `2·ceil(6·orig/(0.99·min)) + orig` 约 35 个输入样本。
    """
    return int(return_length2), int(window_frames)


def apply_formant_resample(audio: torch.Tensor, orig_freq: int, new_freq: int,
                           resample_kernel: dict, device: str) -> torch.Tensor:
    """formant 偏移用重采样实现（保留共振峰位置，改变音高）。

    比例由 `formant_resample_pair` 给出，缓存键就是那对频率，不存在复用
    错核的可能。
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
