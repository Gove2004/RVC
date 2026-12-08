"""通用 mel 频谱处理函数（numpy 版）

只依赖 numpy，不依赖 torch。推理侧（RMVPE）与训练侧共用同一实现，
避免两处独立滤波器导致的频谱口径漂移。
"""
from typing import Any

import numpy as np

# HTK mel 刻度（mel = 1127·ln(1 + f/700)）——全仓唯一字面量来源
MEL_HTK_SLOPE = 1127.0
MEL_HTK_F0 = 700.0

# Slaney mel 刻度（librosa 默认 htk=False）：1kHz 以下线性（200/3 Hz 每 mel），
# 以上对数。参数逐字取自 librosa.filters.mel / hz_to_mel。
MEL_SLANEY_F_SP = 200.0 / 3.0
MEL_SLANEY_MIN_LOG_HZ = 1000.0
MEL_SLANEY_MIN_LOG_MEL = MEL_SLANEY_MIN_LOG_HZ / MEL_SLANEY_F_SP   # 15.0
MEL_SLANEY_LOGSTEP = float(np.log(6.4) / 27.0)

# 人声 F0 量程（RMVPE 的输出范围；F0 → mel 归一化边界共用同一公式）
F0_MIN = 50.0   # Hz
F0_MAX = 1100.0  # Hz
F0_MEL_MIN = MEL_HTK_SLOPE * np.log(1.0 + F0_MIN / MEL_HTK_F0)
F0_MEL_MAX = MEL_HTK_SLOPE * np.log(1.0 + F0_MAX / MEL_HTK_F0)


def hz_to_mel_htk(freq, xp=np):
    """Hz → HTK mel。xp 参数接受 numpy 或 torch（两种后端共用同一公式）。"""
    return MEL_HTK_SLOPE * xp.log(1.0 + freq / MEL_HTK_F0)


def _hz_to_mel(freq: np.ndarray | float, htk: bool = False) -> Any:
    """Hz → mel 刻度：htk=True 走 HTK，htk=False 走 Slaney（librosa 默认口径）。

    两个刻度**不等价**（1kHz 以下 Slaney 线性、HTK 对数），用途也因此分开：
    - HTK：RMVPE 的 mel 前端（官方权重按 `librosa.filters.mel(..., htk=True)` 训练）；
    - Slaney：训练侧 mel 损失（上游 `train/mel_processing.py` 用的是 librosa 默认）。
    """
    freq = np.asarray(freq, dtype=np.float64)
    if htk:
        return 2595.0 * np.log10(1.0 + freq / MEL_HTK_F0)
    mels = freq / MEL_SLANEY_F_SP
    log_t = freq >= MEL_SLANEY_MIN_LOG_HZ
    if np.any(log_t):
        mels = np.where(
            log_t,
            MEL_SLANEY_MIN_LOG_MEL + np.log(np.maximum(freq, 1e-12) / MEL_SLANEY_MIN_LOG_HZ) / MEL_SLANEY_LOGSTEP,
            mels,
        )
    return mels


def _mel_to_hz(mel: np.ndarray | float, htk: bool = False) -> Any:
    """mel 刻度 → Hz（_hz_to_mel 的逆）。"""
    mel = np.asarray(mel, dtype=np.float64)
    if htk:
        return MEL_HTK_F0 * (10.0 ** (mel / 2595.0) - 1.0)
    freqs = MEL_SLANEY_F_SP * mel
    log_t = mel >= MEL_SLANEY_MIN_LOG_MEL
    if np.any(log_t):
        freqs = np.where(
            log_t,
            MEL_SLANEY_MIN_LOG_HZ * np.exp(MEL_SLANEY_LOGSTEP * (mel - MEL_SLANEY_MIN_LOG_MEL)),
            freqs,
        )
    return freqs


def _fft_frequencies(sr: float, n_fft: int) -> np.ndarray:
    """FFT 频段中心频率。"""
    return np.linspace(0, sr / 2, 1 + n_fft // 2, dtype=np.float64)


def _mel_frequencies(n_mels: int, fmin: float, fmax: float,
                     htk: bool = False) -> np.ndarray:
    """mel 刻度上均匀分布的频率点。"""
    mel_min = _hz_to_mel(fmin, htk=htk)
    mel_max = _hz_to_mel(fmax, htk=htk)
    mels = np.linspace(mel_min, mel_max, n_mels, dtype=np.float64)
    return _mel_to_hz(mels, htk=htk)


def mel_filter_bank(sr: float, n_fft: int, n_mels: int = 128,
                    fmin: float = 0.0, fmax: float | None = None,
                    htk: bool = False, norm: str | None = "slaney") -> np.ndarray:
    """生成 mel 滤波器矩阵，shape (n_mels, 1 + n_fft//2)。

    **不是 librosa 的通用实现**：
    - `htk=True` 与 `librosa.filters.mel(..., htk=True)` 逐位一致（推理侧 RMVPE
      走的正是这一支，官方权重按它训练）。
    - `htk=False` **不是** librosa 默认的 Slaney 刻度（1kHz 以下线性、以上对数），
      而是 HTK 的另一写法，与 `htk=True` 数值等价到 1e-17。本仓训练侧也显式传
      `htk=True`，两侧口径自洽。
    - 要与 librosa 默认对齐（例如迁移外部用 librosa 预训练的权重）必须实现
      Slaney 分段，翻转这个布尔值没用。
    """
    if fmax is None:
        fmax = float(sr) / 2

    n_mels = int(n_mels)
    weights = np.zeros((n_mels, 1 + n_fft // 2), dtype=np.float32)

    # FFT 频段中心频率
    fftfreqs = _fft_frequencies(sr, n_fft)

    # mel 频率点（n_mels + 2 个，包含上下边界）
    mel_f = _mel_frequencies(n_mels + 2, fmin=fmin, fmax=fmax, htk=htk)

    # 计算所有 mel 频率点与 FFT 频率点的差（向量化）
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)  # (n_mels+2, n_fft//2+1)

    for i in range(n_mels):
        # 上升沿：从左边界到中心
        lower = -ramps[i] / fdiff[i]
        # 下降沿：从中心到右边界
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0, np.minimum(lower, upper))

    # Slaney 归一化：让每个滤波器的面积为 1
    if norm == "slaney":
        enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
        weights *= enorm[:, np.newaxis]
    elif norm is not None:
        raise ValueError(f"mel_filter_bank: 不支持的 norm={norm!r}（仅支持 'slaney' 或 None）")

    return weights

