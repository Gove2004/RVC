"""WAV 文件结构化读写（替代 soundfile 依赖）。

职责：WAV 文件的结构化读写——写 FLOAT32/PCM16 格式，读 WAV 头元信息。
非 WAV 格式的元信息用 ffmpeg 解析（后备方案）。

与 audio_file 的分工：
- wav_file.py:  WAV 文件读写（结构化，不需要解码）
- audio_file.py: 任意格式解码到 numpy 数组（需要 ffmpeg）
"""
import re
import struct
import subprocess
from pathlib import Path

import numpy as np

from rvc.io import CREATE_NO_WINDOW
from rvc.io.audio_file import resolve_ffmpeg

_RIFF_HEADER_FMT = "<4sI4s"
_CHUNK_HEADER_FMT = "<4sI"
_FMT_FMT = "<HHIIHH"


def _read_riff_header(f, path: Path) -> int:
    """校验 RIFF/WAVE 头；返回 RIFF 声明长度（不含前 8 字节）。"""
    riff, size, wave = struct.unpack(_RIFF_HEADER_FMT, f.read(12))
    if riff != b"RIFF" or wave != b"WAVE":
        raise ValueError(f"不是有效的 WAV 文件: {path}")
    return size


def _next_chunk(f):
    """读下一个 chunk 头，返回 (id, size)；不足 8 字节返回 None。"""
    header = f.read(8)
    if len(header) < 8:
        return None
    return struct.unpack(_CHUNK_HEADER_FMT, header)


def _seek_next_chunk(f, chunk_start: int, chunk_size: int) -> None:
    """跳到 chunk 末尾。RIFF 规定 chunk 按 2 字节对齐，奇数长度补 1 字节 pad。"""
    f.seek(chunk_start + chunk_size + (chunk_size & 1))


def _read_fmt(f):
    """读 16 字节 fmt 核心字段（扩展块由调用方按 chunk_size 跳过）。"""
    return struct.unpack(_FMT_FMT, f.read(16))


def _encode_samples(samples: np.ndarray, subtype: str) -> tuple[int, int, bytes]:
    """按 subtype 编码样本，返回 (WAV audio_format, bits_per_sample, raw)。"""
    if subtype == "FLOAT":
        # WAVE_FORMAT_IEEE_FLOAT
        return 3, 32, np.ascontiguousarray(samples, dtype=np.float32).tobytes()
    if subtype == "PCM_16":
        # WAVE_FORMAT_PCM。与读侧 /32768 对称（libsndfile 口径）：先 ×32768
        # 四舍五入再钳到 int16 范围；用 ×32767 直接截断会让 -1.0 只能到
        # -32767，带 ≤1 LSB 的负偏。
        scaled = np.rint(np.clip(samples, -1.0, 1.0) * 32768.0)
        return 1, 16, np.clip(scaled, -32768, 32767).astype(np.int16).tobytes()
    raise ValueError(f"不支持的 subtype: {subtype}（仅支持 FLOAT / PCM_16）")


def write_wav(path: str | Path, samples: np.ndarray, samplerate: int,
              subtype: str = "FLOAT") -> None:
    """写 WAV 文件。

    Args:
        samples: 1D（单声道）或 2D（frames, channels）数组，取值范围 [-1, 1]
        samplerate: 采样率
        subtype: "FLOAT"（32-bit IEEE float）或 "PCM_16"（16-bit 整数）

    异常契约：
    - ValueError: subtype 不在 {FLOAT, PCM_16}（调用方编程错误，立即失败）
    - PCM_16 写入时对越界样本做 clip（[-1,1] 之外静默钳制，不报错）——
      与 libsndfile 行为一致：先 ×32768 四舍五入，再钳到 int16 范围。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if samples.ndim == 1:
        samples = samples.reshape(-1, 1)
    frames, channels = samples.shape
    audio_format, bits_per_sample, raw = _encode_samples(samples, subtype)

    byte_rate = samplerate * channels * bits_per_sample // 8
    block_align = channels * bits_per_sample // 8
    pcm_size = len(raw)

    # RIFF header (12 bytes) + fmt chunk (24 bytes)
    fmt_chunk = struct.pack(
        "<4sIHHIIHH",
        b"fmt ", 16, audio_format, channels, samplerate,
        byte_rate, block_align, bits_per_sample,
    )
    # 非 PCM（IEEE float）按规范需要 fact 块：样本数 = 每声道帧数
    fact_chunk = b""
    if audio_format == 3:
        fact_chunk = struct.pack("<4sII", b"fact", 4, frames)

    riff_size = 4 + 24 + len(fact_chunk) + 8 + pcm_size
    header = struct.pack(_RIFF_HEADER_FMT, b"RIFF", riff_size, b"WAVE")
    # data chunk (8 + data)
    pcm_chunk = struct.pack("<4sI", b"data", pcm_size) + raw

    with open(path, "wb") as f:
        f.write(header + fmt_chunk + fact_chunk + pcm_chunk)


def read_wav_metadata(path: str | Path) -> dict:
    """读取 WAV 文件元信息。

    Returns:
        {samplerate, channels, frames, duration, bits_per_sample}

    异常契约：
    - ValueError: 不是 RIFF/WAVE 结构，或缺少 fmt/data 块。
      刻意保持裸 ValueError（不进 RVCError 体系）：调用方（GUI 工具页）
      已按 ValueError 捕获并展示，换类型属对外行为变化。
    - OSError: 文件不存在/不可读，原样抛出。
    """
    path = Path(path)
    with open(path, "rb") as f:
        riff_size = _read_riff_header(f, path)
        samplerate = channels = bits_per_sample = None
        pcm_size = 0

        while f.tell() < riff_size + 8:
            chunk = _next_chunk(f)
            if chunk is None:
                break
            chunk_id, chunk_size = chunk
            chunk_start = f.tell()
            if chunk_id == b"fmt ":
                # fmt 块可能长于 16 字节（cbSize 扩展 / WAVE_FORMAT_EXTENSIBLE
                # 的 40 字节变体），下方按 chunk_size 跳到块尾，否则后续块错位。
                _, channels, samplerate, _, _, bits_per_sample = _read_fmt(f)
            elif chunk_id == b"data":
                pcm_size = chunk_size
                break
            _seek_next_chunk(f, chunk_start, chunk_size)

        if (samplerate is None or channels is None or bits_per_sample is None
                or pcm_size == 0):
            raise ValueError(f"无法解析 WAV 元信息: {path}")

        frames = pcm_size // (bits_per_sample // 8) // channels
        duration = frames / samplerate
        return {
            "samplerate": samplerate,
            "channels": channels,
            "frames": frames,
            "duration": duration,
            "bits_per_sample": bits_per_sample,
        }


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """读取 WAV 文件样本，返回 (samples, samplerate)。

    samples: float32，单声道为 (frames,)、多声道为 (frames, channels)，取值 [-1, 1]
    （与 soundfile 的返回形状一致）。仅支持本模块写出的两种编码：FLOAT（32-bit
    IEEE float）与 PCM_16——离线产物恒由 ``write_wav(..., subtype="FLOAT")`` 落盘，
    无需解码任意格式（那是 audio_file.load_audio 的职责，且要 ffmpeg）。

    异常契约：
    - ValueError: 非 RIFF/WAVE、缺 fmt/data 块、或不支持的编码（非 FLOAT32/PCM16）
    - OSError: 文件不存在/不可读，原样抛出
    """
    path = Path(path)
    with open(path, "rb") as f:
        riff_size = _read_riff_header(f, path)
        audio_format = channels = samplerate = bits_per_sample = None
        data_bytes = None

        while f.tell() < riff_size + 8:
            chunk = _next_chunk(f)
            if chunk is None:
                break
            chunk_id, chunk_size = chunk
            chunk_start = f.tell()
            if chunk_id == b"fmt ":
                audio_format, channels, samplerate, _, _, bits_per_sample = _read_fmt(f)
            elif chunk_id == b"data":
                data_bytes = f.read(chunk_size)
                break
            _seek_next_chunk(f, chunk_start, chunk_size)

        if (audio_format is None or not channels or samplerate is None
                or bits_per_sample is None or not data_bytes):
            raise ValueError(f"无法解析 WAV 数据: {path}")

        if audio_format == 3 and bits_per_sample == 32:
            audio = np.frombuffer(data_bytes, dtype="<f4")
        elif audio_format == 1 and bits_per_sample == 16:
            audio = np.frombuffer(data_bytes, dtype="<i2").astype(np.float32) / 32768.0
        else:
            raise ValueError(
                f"不支持的 WAV 编码: format={audio_format} bits={bits_per_sample}"
                f"（仅支持 FLOAT32 / PCM16）: {path}"
            )

        # 截掉不完整的末帧（data 块尾部可能有对齐填充/残缺采样）
        usable = (audio.size // channels) * channels
        audio = audio[:usable].reshape(-1, channels)
        if channels == 1:
            audio = audio[:, 0]
        return np.ascontiguousarray(audio, dtype=np.float32), samplerate


def read_audio_metadata(path: str | Path, ffmpeg_path: str | None = None) -> dict:
    """读取任意音频格式的元信息。

    WAV 直接解析头（快）；其他格式用 ffmpeg 解析 stderr。

    Returns:
        {samplerate, channels, frames, duration}

    异常契约：
    - ValueError: WAV 头无法解析，或 ffmpeg 输出中找不到 Duration 行
    - FileNotFoundError: ffmpeg 可执行文件不存在（经 resolve_ffmpeg）
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".wav":
        metadata = read_wav_metadata(path)
        return {k: metadata[k] for k in ("samplerate", "channels", "frames", "duration")}

    # 非 WAV：用 ffmpeg 解析
    if ffmpeg_path is None:
        ffmpeg_path = str(resolve_ffmpeg())

    # encoding 必须显式指定 utf-8。ffmpeg 的输出是 UTF-8（文件名会原样出现在
    # "Input #0 ... from '...'" 里），而 text=True 不带 encoding 时按 locale 解码
    # ——Windows 中文环境是 GBK，含非 ASCII 文件名的每一行都会在 subprocess 的
    # 读线程里抛 UnicodeDecodeError，stderr 变成空串，于是 Duration 解析失败、
    # 这个文件被 probe_dataset 静默丢弃（素材时长统计整段缺失）。
    # errors="replace" 兜住个别 tag 的编码异常：这里只用正则取 ASCII 的
    # "Duration: / Stream #" 行，替换字符不影响结果，但能让探测继续。
    result = subprocess.run(
        [ffmpeg_path, "-hide_banner", "-i", str(path), "-f", "null", "-"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=15, creationflags=CREATE_NO_WINDOW, stdin=subprocess.DEVNULL,
    )
    stderr = result.stderr

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.\d+)", stderr)
    if not dur_match:
        raise ValueError(f"ffmpeg 无法解析时长: {path}")

    h, m, s = dur_match.groups()
    duration = int(h) * 3600 + int(m) * 60 + float(s)

    stream_match = re.search(
        r"Stream #\d+:\d+.*Audio:\s*\S+,\s*(\d+)\s*Hz,\s*([a-z0-9.()]+)",
        stderr,
    )
    if stream_match:
        samplerate = int(stream_match.group(1))
        ch_str = stream_match.group(2).lower()
        ch_map = {"mono": 1, "stereo": 2, "2.1": 3, "quad": 4, "5.1": 6, "7.1": 8}
        channels = ch_map.get(ch_str, 2)
    else:
        samplerate = 0
        channels = 0

    frames = int(duration * samplerate) if samplerate else 0

    return {
        "samplerate": samplerate,
        "channels": channels,
        "frames": frames,
        "duration": duration,
    }
