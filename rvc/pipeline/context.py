"""单块推理上下文 — 每块复用同一实例，调用 reset() 重置。

所有只在当前块内有效的中间产物都放这里。
每个阶段填充自己的字段，下游阶段读取。

设计原则：
- 复用同一实例，避免每块分配 dataclass 的开销
- reset() 直接赋值字段，避免 dataclasses.fields 反射开销（热路径每块调用）
- 字段按数据流顺序排列
"""
import torch

from rvc.core.config import InferenceParams


class InferenceContext:
    """单块推理上下文 — 每块 reset() 后复用。

    不用 @dataclass：热路径每块调用 reset()，dataclasses.fields 反射比直接赋值慢一个数量级。
    字段少，直接手写 reset 既快又清晰。
    """

    __slots__ = (
        "config",
        "p_len",
        "f0_raw",
        "_f0_raw_untruncated",
        "return_length2",
        "pitch_map",
    )

    def __init__(self):
        self.config: InferenceParams | None = None
        self.p_len: int = 0
        self.f0_raw: torch.Tensor | None = None
        self._f0_raw_untruncated: torch.Tensor | None = None
        self.return_length2: int = 0
        self.pitch_map: tuple[float, float, float, float, float] | None = None

    def reset(self, config: InferenceParams) -> None:
        """每块开始时重置所有字段，复用实例避免分配开销。

        `pitch_map` 与 `rms_mix`/`volume` 同属「块首快照组」：GUI 拖音域映射
        滑条时逐字段写五元组，回调线程在两次 setattr 之间读到「新下限 + 旧上限」
        就会拿到非法区间，`apply_pitch_map` 为它 raise——一次跨线程写换来三块
        错误计数、进而停流。这里整体取一次并校验，非法时沿用上一块的一致快照。
        """
        self.config = config
        self.p_len = 0
        self.f0_raw = None
        self._f0_raw_untruncated = None
        self.return_length2 = 0

        voice = config.voice
        pm = (voice.pitch_map_src_min, voice.pitch_map_src_max,
              voice.pitch_map_dst_min, voice.pitch_map_dst_max,
              voice.pitch_map_knee_hz)
        # 首块没有「上一块」可沿用，无论合法与否都采纳：加载路径已把倒置区间
        # 收敛过（gui.state.bindings._sorted_pair），走到这里就说明配置真的坏了，
        # 应该让人看见而不是静默替换。
        if self.pitch_map is None or (pm[0] < pm[1] and pm[2] < pm[3]):
            self.pitch_map = pm
