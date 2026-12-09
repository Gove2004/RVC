"""音频效果器 — RMS 混合 / SOLA / 信道痕迹，统一 torch.Tensor（GPU）接口。

输出侧处理链：
  RMS 混合 → SOLA 拼接 → 信道（带宽 + 房间）→ 硬件输出

所有效果器在 setup() 时初始化，热路径纯向量化（零 Python 循环）。
"""
import numpy as np
import torch

from rvc.dsp.channel import ChannelSim
from rvc.dsp.rms import apply_rms_mix
from rvc.dsp.sola import apply_sola


class RmsMixEffect:
    """RMS 响度包络混合 — 让转换后音量参考原始音量。

    `_history` 是跨块状态，不是缓存优化：包络窗是 40ms 居中滑动窗，块的开头
    20ms 需要块之前的内容。没有历史就只能拿块内开头倒放当过去，有声起始处
    响度算低、增益算高，每块开头一次电平凸起。带上真实历史后，同一内容位置的
    增益不再依赖块怎么切。

    推进量按 `block_samples` 而不是块尾：相邻块的合成窗重叠
    `sola_buffer + sola_search` 个样本，下一块的历史是「本块 block_samples
    处再往前一个半窗」，块尾那截在下一块里已是更靠后的内容位置。
    """

    def __init__(self):
        self._samples_per_centis = 0
        self._block_samples = 0
        self._history = None

    def setup(self, sr: int, block_samples: int, device: str = "cpu"):
        self._samples_per_centis = sr // 100
        self._block_samples = int(block_samples)
        # 半窗宽 = 帧长//2 = 2 厘秒：reflect 只补右端时，左端靠这段真实过去
        self._history = torch.zeros(
            2, 2 * self._samples_per_centis, device=device)

    def reset(self):
        """清空历史（warmup 后调用，见 AudioProcessor.reset）。"""
        if self._history is not None:
            self._history.zero_()

    def process(self, infer: torch.Tensor, ref: torch.Tensor, rms_mix: float) -> torch.Tensor:
        out = (infer if rms_mix >= 1.0
               else apply_rms_mix(ref, infer, rms_mix,
                                  self._samples_per_centis, self._history))
        # 旁路时也要推进：否则用户把 rms_mix 从 1 拖下来，第一块会拿一段陈旧
        # 内容当过去。两次小拷贝，相比整条 RMS 链路可忽略。
        self._advance_history(ref, infer)
        return out

    def _advance_history(self, ref: torch.Tensor, infer: torch.Tensor) -> None:
        """把历史推进到「内容走到 block_samples 之前」——唯一推进点。

        块长 ≥ 半窗时取本块的 `[block-half, block)`；块比半窗还短（把搬运算得
        比 20ms 窗口更细）要跨两块拼——那段历史块内根本不存在。
        """
        half = 2 * self._samples_per_centis
        b = self._block_samples
        if b >= half:
            self._history[0].copy_(ref[b - half:b])
            self._history[1].copy_(infer[b - half:b])
        else:
            stacked = torch.stack([ref[:b], infer[:b]], dim=0)
            self._history = torch.cat([self._history[:, b:], stacked], dim=1)


class SolaEffect:
    """SOLA 时间对齐 — 消除块间不连续（相位对齐 + 交叉淡化）。"""

    def __init__(self):
        self.sola_buffer = None
        self._fade_in = None
        self._fade_out = None
        self._sola_norm_kernel = None
        self._block_samples = 0
        self._sola_buffer_samples = 0
        self._sola_search_samples = 0

    def setup(self, block_samples: int, sola_buffer_samples: int,
              sola_search_samples: int, device: str):
        self._block_samples = block_samples
        self._sola_buffer_samples = sola_buffer_samples
        self._sola_search_samples = sola_search_samples
        self.sola_buffer = torch.zeros(self._sola_buffer_samples, device=device)
        ls = torch.linspace(0, 1, steps=self._sola_buffer_samples, device=device)
        self._fade_in = torch.sin(0.5 * np.pi * ls) ** 2
        self._fade_out = 1 - self._fade_in
        self._sola_norm_kernel = torch.ones(1, 1, self._sola_buffer_samples, device=device)

    def reset(self):
        if self.sola_buffer is not None:
            self.sola_buffer.zero_()

    def process(self, infer: torch.Tensor) -> torch.Tensor:
        return apply_sola(
            infer, self.sola_buffer, self._sola_norm_kernel,
            self._fade_in, self._fade_out,
            self._block_samples, self._sola_buffer_samples, self._sola_search_samples,
        )


class AudioProcessor:
    """音频处理编排器 — 持有 RMS / SOLA / 信道。

    输出侧处理链：RMS 混合 → SOLA 拼接 → 信道痕迹（带宽 + 房间）
    """

    def __init__(self):
        self.rms_mix = RmsMixEffect()
        self.sola = SolaEffect()
        self.channel = ChannelSim()

    def setup(self, sr: int, block_samples: int, sola_buffer_samples: int,
              sola_search_samples: int, device: str):
        self.rms_mix.setup(sr, block_samples, device)
        self.sola.setup(block_samples, sola_buffer_samples, sola_search_samples, device)
        self.channel.setup(sr, device)

    def reset(self):
        """重置所有有状态的效果器（warmup 后调用）。"""
        # RMS 也得重置：预热会喂静音并跑 prop 出真实输出，历史里留下的是那一段，
        # 不对应新会话的起点。
        self.rms_mix.reset()
        self.sola.reset()
        self.channel.reset()

    def process_output(self, infer, ref, rms_mix, bandwidth_hz, room):
        """输出侧处理：RMS 混合 → SOLA → 信道痕迹。

        信道放在 SOLA **之后**：SOLA 用 sin² 窗把同一段内容的两次渲染叠起来，
        带随机性的瑕疵在两侧不同步，会在交叉淡化区互相抵消成相位跳动。放在
        这里只经过一次，也就不需要按内容位置滚动的确定性噪声场。
        """
        infer = self.rms_mix.process(infer, ref, rms_mix)
        block = self.sola.process(infer)
        return self.channel.process(block, bandwidth_hz, room)