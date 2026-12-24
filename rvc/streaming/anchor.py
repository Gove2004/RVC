"""上下文锚点：从 WAV 提取稳定的 2.0 秒 16k 片段，供实时/离线滚动窗最旧端常驻。

目的：连续重复输入（如同一句话反复说）在 16k 窗填满后，HuBERT 全窗注意力只看到
高度重复的 token，容易退化；保留一段固定的、非重复的语音前缀作为上下文锚点，
让窗口始终有可区分的参考内容。锚点只进入 16k 缓冲（HuBERT / F0），不进入设备
采样率 work 缓冲（work 缓冲只有尾部，不含 extra 上下文）。
"""
from __future__ import annotations

import logging
import os

import numpy as np

from rvc.core.constants import (
    ANCHOR_DURATION_DEFAULT,
    ANCHOR_DURATION_OPTIONS,
    HUBERT_FRAME_SIZE,
    HUBERT_SAMPLE_RATE,
)
from rvc.io.audio_file import load_audio

logger = logging.getLogger(__name__)

# 默认取 2.0 秒；可选 0.5/1.0/1.5/2.0/2.5 秒。16k 域下 2.0s = 32000 样本 = 200 帧
ANCHOR_DURATION_SEC = ANCHOR_DURATION_DEFAULT
ANCHOR_SR = HUBERT_SAMPLE_RATE
ANCHOR_FRAME_SAMPLES = HUBERT_FRAME_SIZE
ANCHOR_SAMPLES = int(round(ANCHOR_DURATION_SEC * ANCHOR_SR))
ANCHOR_WINDOW_FRAMES = ANCHOR_SAMPLES // ANCHOR_FRAME_SAMPLES


def normalize_anchor_duration(value) -> float:
    """把任意输入收敛到锚点时长白名单；非法/缺省回落默认 2.0s。"""
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return ANCHOR_DURATION_DEFAULT
    return seconds if seconds in ANCHOR_DURATION_OPTIONS else ANCHOR_DURATION_DEFAULT

# 活动帧判定阈值相对 95 分位帧能量取比例（避免被单个削顶尖峰拉高）
_ACTIVE_P95_FRAC = 0.05
_ACTIVE_FLOOR = 1e-4
# 候选窗内活动帧占比下限（剩余少量自然换气/辅音间隙仍允许）
_ACTIVE_FRACTION_MIN = 0.8
# 保守归一化：目标 RMS 与峰值上限，避免锚点比实时输入响太多
_TARGET_RMS = 0.03
_MAX_PEAK = 0.5
# 首尾 5ms 淡入淡出，避免拼接边界咔哒
_EDGE_FADE_SAMPLES = 80


def extract_stable_anchor(wav: np.ndarray, sr: int = ANCHOR_SR,
                          duration: float = ANCHOR_DURATION_DEFAULT) -> np.ndarray:
    """从 16k 单声道音频中取能量最稳定的连续 duration 秒片段（默认 2.0s）。

    步骤：去直流 → 10ms 帧能量判静音 → 只在首尾活动区间内滑窗，选活动帧占比
    达标且均方根能量变异系数最小的窗 → 保守归一化 → 首尾淡入淡出。

    Args:
        wav: 单声道 float 数组，采样率须为 16k
        sr: 采样率

    Returns:
        长度恰为 duration × 16k 的 float32 数组

    Raises:
        ValueError: 音频为空、全静音或采样率不为 16k
    """
    if int(sr) != ANCHOR_SR:
        raise ValueError(f"锚点提取要求 {ANCHOR_SR}Hz，实际 {sr}")
    duration = normalize_anchor_duration(duration)
    samples = int(round(duration * ANCHOR_SR))
    win = samples // ANCHOR_FRAME_SAMPLES
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        raise ValueError("锚点音频为空")

    # 去直流（整段均值），避免静音段带偏置影响能量门限
    wav = wav - float(wav.mean())

    n_frames = wav.size // ANCHOR_FRAME_SAMPLES
    if n_frames == 0:
        raise ValueError("锚点音频过短")
    frames = wav[:n_frames * ANCHOR_FRAME_SAMPLES].reshape(n_frames, ANCHOR_FRAME_SAMPLES)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    p95 = float(np.percentile(rms, 95))
    if p95 <= 0.0:
        raise ValueError("锚点音频全静音")
    threshold = max(p95 * _ACTIVE_P95_FRAC, _ACTIVE_FLOOR)
    active = rms > threshold
    active_idx = np.flatnonzero(active)
    if active_idx.size == 0:
        raise ValueError("锚点音频没有有效语音帧")

    if n_frames < win:
        # 有效音频不足所选时长：从首个活动帧起取完整音频，末尾补零
        start_sample = int(active_idx[0]) * ANCHOR_FRAME_SAMPLES
        seg = np.zeros(samples, dtype=np.float32)
        tail = wav[start_sample:start_sample + samples]
        seg[:tail.size] = tail
    else:
        first = int(active_idx[0])
        last = int(active_idx[-1]) + 1
        # 只在首尾活动区间内取窗；若活动区间不足所选时长，则退化为全片搜索
        st_lo = first if last - first >= win else 0
        st_hi = last - win if last - first >= win else n_frames - win
        st_hi = max(st_lo, st_hi)

        candidates = []
        fallback = []
        for st in range(st_lo, st_hi + 1):
            seg_rms = rms[st:st + win]
            mean_rms = float(seg_rms.mean())
            if mean_rms <= 0.0:
                continue
            active_frac = float(active[st:st + win].mean())
            # 变异系数：越小能量越稳定；同时避免选到几乎全静音的窗
            cv = float(seg_rms.std() / mean_rms)
            fallback.append((active_frac, -cv, st))
            if active_frac >= _ACTIVE_FRACTION_MIN and active_frac > 0:
                candidates.append((cv, -mean_rms, st))
        if candidates:
            candidates.sort()
            st = candidates[0][2]
        elif fallback:
            # 退化：优先活动帧占比高，其次能量稳定（-cv 大即 cv 小）
            fallback.sort(reverse=True)
            st = fallback[0][2]
        else:
            raise ValueError("锚点音频没有可用的语音窗口")
        start_sample = st * ANCHOR_FRAME_SAMPLES
        seg = wav[start_sample:start_sample + samples].astype(np.float32).copy()
        if seg.size < samples:
            seg = np.pad(seg, (0, samples - seg.size))

    # 保守音量归一化：不削顶，也不比常见干声输入明显更响
    seg_rms = float(np.sqrt(np.mean(seg.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(seg)))
    if seg_rms > 1e-7 and peak > 0:
        gain = min(_TARGET_RMS / seg_rms, _MAX_PEAK / peak)
        seg = seg * np.float32(gain)

    # 首尾短淡入淡出，避免与静音/实时语音相邻处产生突变
    fade = min(_EDGE_FADE_SAMPLES, seg.size // 2)
    if fade > 0:
        seg[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        seg[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return np.ascontiguousarray(seg, dtype=np.float32)


def load_anchor_16k(path: str, duration: float = ANCHOR_DURATION_DEFAULT) -> np.ndarray | None:
    """读取 WAV 并按 duration 提取 16k 稳定锚点；路径无效/读取失败返回 None（不打断启动）。"""
    if not path or not os.path.isfile(path):
        if path:
            logger.warning("锚点文件不存在，已禁用锚点: %s", path)
        return None
    try:
        duration = normalize_anchor_duration(duration)
        wav, _ = load_audio(path, ANCHOR_SR)
        anchor = extract_stable_anchor(wav, ANCHOR_SR, duration)
        logger.info("已加载上下文锚点: %s（%.1fs / %d 样本，RMS=%.4f）",
                    path, anchor.size / ANCHOR_SR, anchor.size,
                    float(np.sqrt(np.mean(anchor.astype(np.float64) ** 2))))
        return anchor
    except Exception:
        logger.warning("锚点提取失败，已禁用锚点: %s", path, exc_info=True)
        return None
