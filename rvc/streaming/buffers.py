"""缓冲区几何与 formant 档位量程 — 纯算术，不碰设备、不分配张量。

数值契约（10ms 对齐、SOLA 重叠上限、HuBERT 帧数换算、预捕获档位覆盖）在这里
单源定义，无需 GPU 即可锁住。

两条缓冲的长度口径**不同**，不要合并成一个和式：
- `work_buffer_samples`（work_sr 域）：只服务输出侧（RMS 参考 + work_sr→16k
  重采样），故 = sola_buffer + sola_search + block，**不含 extra**，且必须
  逐个样本等于合成窗长度 `return_length × samples_per_centis`——RMS 参考取
  缓冲**前** n 个样本与 `infer` 逐点对齐，两者不等就是整体错位。
- `buffer_16k_samples`（16k 域）：服务 HuBERT/F0，含 extra 上下文窗；尾巴按
  crossfade 算（不是 sola_buffer），多出的 `crossfade - sola_buffer` 是消费窗
  右侧的余量，`dec_context_right` 就取它（见 runner._init_deterministic_fields）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rvc.core.constants import HUBERT_FRAME_SIZE


@dataclass(frozen=True)
class BufferGeometry:
    """一次 init_processing 算出的全部长度参数，单位见各字段名。"""

    samples_per_centis: int
    block_samples: int
    crossfade_samples: int
    sola_buffer_samples: int
    sola_search_samples: int
    extra_samples: int
    block_samples_16k: int
    skip_head: int
    return_length: int
    work_buffer_samples: int
    buffer_16k_samples: int


def buffer_geometry(work_sr: int, block_time: float, crossfade_time: float,
                    extra_time: float) -> BufferGeometry:
    """把时长参数换算成样本数与帧数，全部对齐到 10ms 边界。

    Args:
        work_sr: 工作采样率（流实际跑的采样率，不必是模型率）
        block_time / crossfade_time / extra_time: 秒
    """
    zc = work_sr // 100
    block_samples = int(np.round(block_time * work_sr / zc)) * zc
    crossfade_samples = int(np.round(crossfade_time * work_sr / zc)) * zc
    # 重叠上限两道，别只留一道：
    # - 10*zc：只决定参数"能调到多长"，实际取多长由用户自己的 crossfade_time 决定。
    # - **block_samples：硬不变量**。交叉淡化改的是 `infer[:sola_buffer]`，存给下一块
    #   的尾巴是 `infer[block : block+sola_buffer]`；两者重叠时被淡化过的采样会当作
    #   "干净尾巴"存起来，下一块再一次窗 ⇒ fade_in + fade_out ≠ 1。
    #   实测（block=50ms、S=100ms 的现役配置）：尾巴被污染 max|Δ|=0.156，常量信号
    #   第二块输出塌到 0.5（S≤block 时严格恒等）。重叠越长，错位相消区也越长。
    sola_buffer_samples = min(crossfade_samples, block_samples, 10 * zc)
    sola_search_samples = zc
    extra_samples = int(np.round(extra_time * work_sr / zc)) * zc
    # 输出侧（RMS 参考 + work_sr→16k 重采样）只需要「当前块 + SOLA 缓冲 + SOLA 搜索」
    # 这段尾巴：extra 上下文只对 16k 缓冲（HuBERT/F0 要看全窗）有意义。两者必须
    # 分开算——work 若复用同一个和式，每块会白搬 extra 段并放大常驻缓冲。
    #
    # 这里用 sola_buffer_samples 而非 crossfade_samples。SOLA 只读
    # min(crossfade, block, 10·zc) 这一段，多出来的部分没人读；更要紧的是
    # `apply_rms_mix` 拿参考时取的是缓冲**前** n 个样本（n = 合成窗长度），
    # 缓冲比 n 长多少，RMS 参考就整体前移多少——block 20ms / crossfade 200ms
    # 时错位 8640 样本（180ms），响度包络跟的全是一百多毫秒前的内容。
    tail_samples = sola_buffer_samples + sola_search_samples + block_samples
    # 16k 缓冲的尾巴仍按 crossfade 算：它只决定 16k 缓冲有多长，而 16k 缓冲
    # 比消费窗长出 `crossfade - sola_buffer`，正是 dec_context_right 的来源。
    ctx_16k_samples = crossfade_samples + sola_search_samples + block_samples
    return BufferGeometry(
        samples_per_centis=zc,
        block_samples=block_samples,
        crossfade_samples=crossfade_samples,
        sola_buffer_samples=sola_buffer_samples,
        sola_search_samples=sola_search_samples,
        extra_samples=extra_samples,
        block_samples_16k=HUBERT_FRAME_SIZE * block_samples // zc,
        skip_head=extra_samples // zc,
        # 传给合成器的帧数 = 当前块 + SOLA 缓冲 + SOLA 搜索。尾窗只有
        # return_length 帧进合成器；输出侧按同样三项之和截齐。
        return_length=(block_samples + sola_buffer_samples + sola_search_samples) // zc,
        work_buffer_samples=tail_samples,
        # 16k 缓冲仍需 extra：HuBERT 与 F0 的上下文窗由 extra_time 决定。
        buffer_16k_samples=HUBERT_FRAME_SIZE * (extra_samples + ctx_16k_samples) // zc,
    )


def formant_frame_range(return_length: int, formant_min: float,
                        formant_max: float) -> range:
    """formant 量程内会出现的全部合成器帧数（含两端）。

    取整口径单源在 `rvc.pipeline.synthesis.quantize_formant_frames`：预捕获少
    覆盖一档，运行中拖到那一档就会在音频回调线程里现场捕获，对听者是一次断音。
    """
    from rvc.pipeline.synthesis import quantize_formant_frames

    lo = quantize_formant_frames(return_length, 2.0 ** (formant_min / 12.0))
    hi = quantize_formant_frames(return_length, 2.0 ** (formant_max / 12.0))
    return range(lo, hi + 1)