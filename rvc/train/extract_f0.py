"""训练用 F0 提取 — 批量把切片 wav 转成离散/连续 F0 npy。

与推理侧同一套规则（`pitch/postprocess` 单源）：先因果中值滤波去单帧离群帧，
再对清音帧插值，连续 F0（`2b-f0nsf`）与离散 bin（`2a_f0`）都取插值后的值。
上游训练也是插值后再存（`compute_f0` 里 `f0[uv] = np.interp(...)`），本仓库
因此与上游权重同分布。
"""
import json
from pathlib import Path

import numpy as np
import torch

from rvc.core.constants import HUBERT_SAMPLE_RATE, RMVPE_THRESHOLD_TRAIN
from rvc.io.atomic import atomic_write_text
from rvc.io.audio_file import load_audio
from rvc.models.rmvpe import RMVPE
from rvc.pipeline.pitch.postprocess import (
    interpolate_unvoiced,
    median_filter_f0,
    normalize_f0_to_coarse,
)
from rvc.runtime.paths import RMVPE_PATH
from rvc.train.atomic_save import save_npy_atomic

# F0 产物语义版本：改动提取/后处理口径就 +1。版本不符时旧 npy 会被整体重算——
# 不同口径的文件大小/形状完全相同，光看文件本身发现不了差异。
F0_PIPELINE_VERSION = 5
_MARKER_NAME = "f0_pipeline.json"


def _marker_path(exp: Path) -> Path:
    return exp / _MARKER_NAME


def _marker_matches(exp: Path) -> bool:
    try:
        data = json.loads(_marker_path(exp).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return data.get("version") == F0_PIPELINE_VERSION


class TrainF0Extractor:
    """训练用 F0 提取器（批量处理切片 wav → 离散/连续 F0 npy）。

    与推理侧 `rvc.pipeline.pitch.extractor.F0Extractor`（抽象基类，RMVPE/FCPE 二选一）
    职责不同，名字刻意区分，避免混淆。
    """

    def __init__(self, device: str = "cuda:0", is_half: bool = True, ffmpeg_exe: str | None = None):
        self.device = device
        self.is_half = is_half
        self.ffmpeg_exe = ffmpeg_exe
        self.model = RMVPE(str(RMVPE_PATH), is_half=is_half, device=device)

    def run(self, exp_dir: str, progress_callback=None, stop_check=None):
        exp = Path(exp_dir)
        wav_dir = exp / "1_16k_wavs"
        coarse_dir = exp / "2a_f0"
        continuous_dir = exp / "2b-f0nsf"
        coarse_dir.mkdir(parents=True, exist_ok=True)
        continuous_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(wav_dir.glob("*.wav"))
        # 口径变过（或目录来路不明）就整体重算，不信任已有 npy
        reuse = _marker_matches(exp)
        done = 0
        for i, path in enumerate(files, 1):
            if stop_check is not None and stop_check():
                break
            done = i
            out_coarse = coarse_dir / f"{path.stem}.npy"
            out_cont = continuous_dir / f"{path.stem}.npy"
            if reuse and out_coarse.exists() and out_cont.exists():
                continue
            wav, _ = load_audio(path, HUBERT_SAMPLE_RATE, ffmpeg_exe=self.ffmpeg_exe)
            # 与推理侧完全相同的提取路径（infer_from_audio_with_confidence），
            # 训练侧忽略 confidence，只取 f0。
            f0, _ = self.model.infer_from_audio_with_confidence(wav, thred=RMVPE_THRESHOLD_TRAIN)
            # 推理侧解码已搬上 GPU，训练侧要落盘 npy 才转回 CPU
            f0 = f0.detach().float().cpu().numpy()
            # 与推理侧同一套后处理：先中值滤波（清音帧仍保持 0），再清音插值。
            # 滤波在前，插值填平的清音帧就不会被它当成离群值改掉。
            f0 = median_filter_f0(torch.from_numpy(f0), kernel=3).numpy()
            f0 = interpolate_unvoiced(f0)
            # 原子写：中途强杀不留截断 npy 被续跑逻辑静默复用
            save_npy_atomic(out_cont, f0.astype(np.float32))
            save_npy_atomic(out_coarse, normalize_f0_to_coarse(f0))
            if progress_callback:
                progress_callback(i, len(files))
        # 全部处理完才标记口径；中途停止时不写，下次会继续重算，避免新旧口径混存
        if done == len(files):
            atomic_write_text(
                _marker_path(exp),
                json.dumps({"version": F0_PIPELINE_VERSION}),
            )
        # 返回实际完成的条数（中止时 ≠ 全量，调用方据此打准确的完成日志）
        return done