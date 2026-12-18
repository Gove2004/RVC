"""实时音量包络混合。

通过RMS（均方根）包络提取，将转换音频的音量动态调整到参考音频的音量水平，
实现自然的音色过渡和音量一致性。rms_mix参数控制混合比例：
- 0.0: 完全跟随参考音量
- 1.0: 保持原始转换音量
- 中间值: 混合效果
"""
import torch
import torch.nn.functional as F


def fast_rms(wav: torch.Tensor, frame_length: int, hop_length: int,
             left_context: torch.Tensor | None = None) -> torch.Tensor:
    """快速计算音频的RMS包络（支持 1D [N] 和 2D [B, N] 批处理）。

    通过在平方后进行平均池化实现，注意避免除以零（加clamping）。

    帧栅格：输出第 i 帧是输入第 i·hop 个样本**为中心**、宽 frame_length 的
    均方根，故帧数 = N // hop + 1（比 N//hop 多 1 帧）。调用方
    （`apply_rms_mix`）靠插值到目标长度消化这个差。

    窗口两端在真实信号里都延伸到输入之外，处理方式不同：

    - **左端用 left_context（真实过去）**，不要改回镜像。包络是连续流的函数，
      与块怎么切无关；块内镜像把当前块开头 `frame_length//2`（现役 20ms）倒放
      当历史，有声起始处会算出偏低的响度，增益随即偏高——每块开头一次电平凸起。
    - **右端只能镜像**：实时路径上未来样本还没产生。它的影响范围是本块最后
      `frame_length // 2` 个样本；而 `infer` 的尾部留了 sola_buffer + search
      的余量（SOLA 只从里面取 block+sola_buffer 的样本），所以右端镜像落不到
      实际输出的音频上（sola_buffer ≥ frame_length//2 时）。

    不给 left_context 时左端也退回镜像——那是"整段一次算"的语义（离线分析、
    测试）。两条生产路径都是分块调用，且都带历史（见 `RmsMixEffect`）。

    Args:
        wav: 输入音频张量 [N] 或 [B, N]
        frame_length: RMS计算的帧长
        hop_length: 帧移
        left_context: 可选 [B, frame_length//2]（1D 输入时 [frame_length//2]）
            的真实历史样本，替换左端镜像

    Returns:
        RMS包络张量 [frame_count] 或 [B, frame_count]
    """
    padding = frame_length // 2
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    squared = _pad_for_rms(wav, frame_length, left_context)
    # pad 结果是本函数私有张量，原地平方省一次 [B,1,N] 分配（数值与 **2 完全一致）
    squared = squared.mul_(squared)
    result = torch.sqrt(torch.clamp(F.avg_pool1d(squared, frame_length, hop_length).squeeze(1), min=1e-8))
    return result.squeeze(0) if squeeze else result


def _pad_for_rms(wav: torch.Tensor, frame_length: int,
                 left_context: torch.Tensor | None) -> torch.Tensor:
    """按帧栅格给 2D 输入补左右 padding；有历史时左端接真实过去。"""
    padding = frame_length // 2
    if left_context is None:
        # reflect padding 要求 pad < 输入长度；过短输入给清晰报错而不是晦涩的 RuntimeError
        if wav.shape[-1] <= padding:
            raise ValueError(
                f"fast_rms: 输入长度 {wav.shape[-1]} 必须 > 帧长一半 {padding}"
                f"（frame_length={frame_length} 的 reflect padding 限制）"
            )
        return F.pad(wav.unsqueeze(1), (padding, padding), mode="reflect")
    ctx = left_context.unsqueeze(0) if left_context.dim() == 1 else left_context
    if ctx.shape[-1] != padding or ctx.shape[0] != wav.shape[0]:
        raise ValueError(
            f"fast_rms: left_context 形状 {tuple(ctx.shape)} 与 "
            f"输入 {tuple(wav.shape)} 不匹配（要求 [{wav.shape[0]}, {padding}]）"
        )
    # 左端拼接真实历史后不再补 pad，帧中心仍在输入的第 i·hop 个样本上
    return F.pad(torch.cat([ctx.to(wav.dtype), wav], dim=-1).unsqueeze(1),
                 (0, padding), mode="reflect")


def apply_rms_mix(
    reference: torch.Tensor,
    converted: torch.Tensor,
    rms_mix: float,
    samples_per_centis: int,
    history: torch.Tensor | None = None,
) -> torch.Tensor:
    """应用RMS音量包络混合（实时/离线共用）。

    参考与转换音频的 RMS 合并为一次批处理计算（2 通道 stack），
    比两次独立 fast_rms 少一半 pad/avg_pool kernel launch。

    Args:
        reference: 参考音频张量 [samples]，须与 converted 逐点同内容位置
        converted: 转换后的音频张量 [samples]
        rms_mix: 混合比例 0~1，0表示完全跟随参考音量，1表示保持原始
        samples_per_centis: 每厘秒（10ms）样本数（即 sr//100）
        history: 可选 [2, 2*samples_per_centis] 跨块历史（只读）。给了它，
            包络就是连续流的函数，与块切法无关。推进由调用方负责——
            只有它知道本块推进了多少样本（见 `RmsMixEffect.process`）

    Returns:
        音量调整后的转换音频 [samples]
    """
    n = converted.shape[0]
    # 合并为 [2, N] 批处理：通道0=参考，通道1=转换
    stacked = torch.stack([reference[:n], converted], dim=0)
    r = fast_rms(stacked, 4 * samples_per_centis, samples_per_centis,
                 left_context=history)  # [2, M]
    r1 = r[0]
    r2 = r[1]

    # size=N+1 再 [:-1]：linear 插值在 align_corners=True 下首尾锚定到端点，
    # 多取一帧再截断可让第 i 个采样点对应第 i 帧的中心，避免整体偏移半帧。
    r1 = F.interpolate(r1[None, None], size=n + 1, mode="linear", align_corners=True)[0, 0, :-1]
    r2 = F.interpolate(r2[None, None], size=n + 1, mode="linear", align_corners=True)[0, 0, :-1]
    r2 = torch.clamp(r2, min=1e-3)
    return converted * torch.pow(r1 / r2, 1 - rms_mix)
