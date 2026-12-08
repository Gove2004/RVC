"""推理管线跨块持续状态 — 启动时创建，关闭时销毁，每块推理时复用。

采样率术语：work_sr = 实时流的工作采样率（设备默认，如 44100/96000），
model_sr = 模型原生采样率。缓冲区/重采样器都按 work_sr 命名，不要写 "48k"
（device 模式下那是字面谎言）。

输出效果器（RMS/SOLA）不属于推理状态，由 streaming 的 runner 直接持有——
pipeline 的产物止于「合成音频块」。单块临时状态在 InferenceContext。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class EngineState:
    """跨块持续状态：InferencePipeline 创建并持有，InferenceRunner 共享引用。"""

    # ── 模型引用（load 后注入）──
    hubert_model: Any = None
    synthesizer: Any = None
    f0_extractor: Any = None
    f0_extractor_method: str = ""

    # ── 采样率（work_sr / model_sr 语义各自独立，互不覆盖）──
    model_sr: int | None = None   # 模型原生采样率，load()/init_processing() 时设置
    work_sr: int | None = None    # 工作采样率，setup() 时设置
    device: str = "cuda"
    sid: int = 0

    # ── work_sr 滚动缓冲区（引擎层）──
    input_wav_work: torch.Tensor | None = None
    input_wav_work_swap: torch.Tensor | None = None
    block_samples: int = 0
    crossfade_samples: int = 0
    sola_buffer_samples: int = 0
    sola_search_samples: int = 0
    extra_samples: int = 0
    skip_head: int = 0
    return_length: int = 0
    # decoder 两侧补的上下文帧数（见 synthesizer.DECODER_CONTEXT_FRAMES）：
    # 合成窗口 = left + return_length + right，两侧各占几帧，输出时丢弃。
    # 由 _init_deterministic_fields 按实测感受野与可用余量算出，缺上下文时可为 0。
    dec_context_left: int = 0
    dec_context_right: int = 0
    samples_per_centis: int = 0  # 每厘秒（10ms）样本数 = sr//100
    channels: int = 1

    # ── 16kHz 滚动缓冲区（HuBERT / F0 用）──
    input_wav_16k: torch.Tensor | None = None
    input_wav_16k_swap: torch.Tensor | None = None
    block_samples_16k: int = 0
    resampler_work_to_16k: Any = None
    resampler_model_to_work: Any = None

    # ── 输入传输（pinned memory 双缓冲，CPU→GPU 异步 DMA）──
    in_pin: list | None = None  # [pin_a, pin_b] 交替使用
    in_pin_np: list | None = None  # 上面两块 pinned 的 numpy 视图（单声道化直接写入）
    in_pin_idx: int = 0         # 当前块使用的缓冲索引
    input_gpu: torch.Tensor | None = None  # GPU 侧单声道输入暂存

    # ── 输出传输（pinned memory 单缓冲：D2H 同步，不存在两块在飞）──
    out_pin: torch.Tensor | None = None

    # ── 合成器相关缓存 ──
    resample_kernel: dict = field(default_factory=dict)
    long_tensor_cache: dict = field(default_factory=dict)

    # ── 确定性场：必须随内容滚动，使同一绝对内容位置永远对应同一组随机量 ──
    #
    # z_p 后验采样噪声 (1, inter_channels, L)。逐块重新采样会让重复内容的每次
    # 渲染咬字漂移；只生成一次又不滚动，则等价于每块重抽——缓冲每块左移 adv
    # 帧，同一段内容会落到噪声场的不同下标上。见 runner._advance_noise_fields。
    noise_z: torch.Tensor | None = None
    # 上一项的滚动伙伴（乒乓缓冲，避免热路径每块分配）
    noise_z_scratch: torch.Tensor | None = None

    # NSF 激励噪声场，形状 (1, 合成窗帧数·upp, 1)。逐样本随机量且会被
    # CUDA Graph 固化（curand 状态进图），不滚动就是「按缓冲坐标锁定」的静态
    # 噪声场：同一清音每块拿到不同噪声，交叉淡化时电平与频谱抖动。
    exc_noise: torch.Tensor | None = None
    exc_noise_scratch: torch.Tensor | None = None
    # 一帧（10ms）激励对应多少样本 = decoder 的 upp
    exc_noise_upp: int = 0

    # 谐波源的绝对相位（单位：周，形状 (1,1,1)，[0,1)）。SineGen 的相位从
    # 「本块 f0 的第 0 帧」起算 = 把窗口起点当相位零点；缓冲左移后同一段内容
    # 起始相位不同，交叉淡化就混两个相位不同的波形。每块加上已滚出窗口的
    # adv 帧相位增量，使相位成为绝对内容时间的函数。
    sine_phase0: torch.Tensor | None = None
    sine_upp: int = 0

    # 本块的输入音高（Hz，音域映射前；全清音时为 0）。由 runner 在同步 D2H
    # 写完主输出之后取回成 Python float——那一刻 GPU 队列已排空，几乎零等待。
    input_pitch_hz: float = 0.0

    # ── 性别因子（formant）──
    # 下次启动生效：init_processing 从配置取值后会话内不再改写。代价只体现在
    # 合成器图签名上——return_length2 决定图输出形状，换一档就是另一张图；
    # 启动时预捕获全量程档位，运行中只回放。
    formant_factor: float = 1.0

    # 量化后的有效共振峰比例（= 合成帧数 / 合成窗帧数）。输出侧重采样按它
    # 把合成结果拉回 return_length 帧；必须用取整后的比例，才能与合成器帧数
    # 严格配套。基准是含 decoder 上下文的整个窗口，不是 return_length。
    formant_ratio: float = 1.0

    # ── 模型缓存（ModelCache 实例）──
    inference_cache: Any = None

    # ── F0 side stream（调用时机契约见 pipeline.extract_features）──
    f0_stream: Any = None

    # ── 性能统计：只留端到端单块耗时（GUI 遥测消费）。分阶段排查用 nsys，
    #    别在音频回调里常年挂计时器。──
    infer_ms: float = 0.0

    # ── 输入音高（GUI 显示用，音域映射之前的原始值）──
    # 热路径只留 GPU 定形统计 (pitch_sum, count)，不做 .item() 强制同步。
    last_input_pitch_gpu: tuple | None = None

    # ── 错误状态 ──
    error_count: int = 0
    max_error_count: int = 3
    last_error: str = ""
    runtime_error_pending: bool = False

    @property
    def synth_window_frames(self) -> int:
        """decoder 实际吃进去的帧数 = 左侧上下文 + 输出窗 + 右侧上下文。"""
        return self.dec_context_left + self.return_length + self.dec_context_right

    def reset_error_state(self) -> None:
        self.error_count = 0
        self.last_error = ""
        self.runtime_error_pending = False

    def handle_error(self, error: Exception) -> bool:
        self.error_count += 1
        self.last_error = str(error)
        if self.error_count >= self.max_error_count and not self.runtime_error_pending:
            self.runtime_error_pending = True
            return True
        return False
