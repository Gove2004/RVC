"""WAV I/O 契约：编码对称、RIFF 块跳过、元信息与错误边界。

覆盖 rvc/io/wav_file.py 的两条读路径（元信息 / 样本）与两条写编码（FLOAT32 / PCM16），
以及非 WAV 走 ffmpeg 解析 stderr 的时长/声道映射契约。
"""
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from rvc.io.wav_file import (
    read_audio_metadata,
    read_wav,
    read_wav_metadata,
    write_wav,
)


def _chunk(chunk_id: bytes, payload: bytes) -> bytes:
    """打包一个 RIFF chunk，奇数长度补 1 字节 pad。"""
    pad = b"\x00" if len(payload) % 2 else b""
    return struct.pack("<4sI", chunk_id, len(payload)) + payload + pad


def _riff(*chunks: bytes) -> bytes:
    body = b"WAVE" + b"".join(chunks)
    return struct.pack("<4sI4s", b"RIFF", len(body), b"WAVE") + b"".join(chunks)


class TestWavRoundtrip(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_float_stereo_roundtrip_and_metadata(self):
        samples = np.array(
            [[0.0, 0.25], [-0.5, 0.75], [0.125, -0.125], [1.0, -1.0]],
            dtype=np.float32,
        )
        path = self.dir / "stereo_float.wav"
        write_wav(path, samples, 48000, "FLOAT")

        audio, sr = read_wav(path)
        self.assertEqual(sr, 48000)
        self.assertEqual(audio.dtype, np.float32)
        np.testing.assert_array_equal(audio, samples)

        meta = read_wav_metadata(path)
        self.assertEqual(meta, {
            "samplerate": 48000,
            "channels": 2,
            "frames": 4,
            "duration": 4 / 48000,
            "bits_per_sample": 32,
        })
        generic = read_audio_metadata(path)
        self.assertEqual(generic, {
            "samplerate": 48000,
            "channels": 2,
            "frames": 4,
            "duration": 4 / 48000,
        })

    def test_float_mono_keeps_1d_shape(self):
        samples = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
        path = self.dir / "mono_float.wav"
        write_wav(path, samples, 16000, "FLOAT")
        audio, sr = read_wav(path)
        self.assertEqual(sr, 16000)
        self.assertEqual(audio.shape, (16,))
        np.testing.assert_array_equal(audio, samples)

    def test_pcm16_roundtrip_and_clipping(self):
        # ±32768 非对称：-1.0 精确到 -32768，+1.0 钳到 +32767
        samples = np.array(
            [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0], dtype=np.float32)
        path = self.dir / "mono_pcm16.wav"
        write_wav(path, samples, 32000, "PCM_16")

        audio, sr = read_wav(path)
        self.assertEqual(sr, 32000)
        self.assertEqual(audio.dtype, np.float32)
        expected = np.array(
            [-1.0, -1.0, -0.5, 0.0, 0.5, 32767 / 32768.0, 32767 / 32768.0],
            dtype=np.float32,
        )
        np.testing.assert_allclose(audio, expected, atol=1e-6, rtol=0)

        meta = read_wav_metadata(path)
        self.assertEqual(meta["bits_per_sample"], 16)
        self.assertEqual(meta["frames"], 7)
        self.assertEqual(meta["channels"], 1)

    def test_write_creates_missing_parent_dirs(self):
        path = self.dir / "nested" / "deeper" / "a.wav"
        write_wav(path, np.zeros(4, dtype=np.float32), 16000, "FLOAT")
        self.assertTrue(path.is_file())

    def test_unsupported_subtype_raises(self):
        path = self.dir / "bad.wav"
        with self.assertRaises(ValueError):
            write_wav(path, np.zeros(4, dtype=np.float32), 16000, "PCM_24")
        self.assertFalse(path.exists())


class TestWavParsing(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_skips_odd_junk_chunk_and_extended_fmt(self):
        # fmt 扩展块 18 字节（>16 核心字段）+ 奇数长度 JUNK（带 pad）
        fmt_payload = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16) + b"\x00\x00"
        raw = np.array([1000, -1000], dtype="<i2").tobytes()
        path = self.dir / "chunks.wav"
        path.write_bytes(_riff(
            _chunk(b"fmt ", fmt_payload),
            _chunk(b"JUNK", b"abc"),
            _chunk(b"data", raw),
        ))

        audio, sr = read_wav(path)
        self.assertEqual(sr, 16000)
        np.testing.assert_allclose(
            audio, np.array([1000, -1000], dtype=np.float32) / 32768.0)

        meta = read_wav_metadata(path)
        self.assertEqual(meta["samplerate"], 16000)
        self.assertEqual(meta["bits_per_sample"], 16)
        self.assertEqual(meta["frames"], 2)

    def test_not_riff_wave_raises(self):
        path = self.dir / "not_wav.wav"
        path.write_bytes(b"NOPE\x00\x00\x00\x00WAVE")
        for fn in (read_wav, read_wav_metadata):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ValueError) as ctx:
                    fn(path)
                self.assertIn("不是有效的 WAV 文件", str(ctx.exception))

    def test_missing_fmt_raises(self):
        path = self.dir / "no_fmt.wav"
        path.write_bytes(_riff(_chunk(b"data", b"\x00\x00")))
        for fn in (read_wav, read_wav_metadata):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ValueError):
                    fn(path)

    def test_empty_data_raises(self):
        fmt_payload = struct.pack("<HHIIHH", 1, 1, 16000, 32000, 2, 16)
        path = self.dir / "empty_data.wav"
        path.write_bytes(_riff(_chunk(b"fmt ", fmt_payload),
                               _chunk(b"data", b"")))
        with self.assertRaises(ValueError):
            read_wav(path)
        with self.assertRaises(ValueError):
            read_wav_metadata(path)

    def test_unsupported_encoding_raises(self):
        fmt_payload = struct.pack("<HHIIHH", 3, 1, 16000, 64000, 8, 64)
        path = self.dir / "float64.wav"
        path.write_bytes(_riff(_chunk(b"fmt ", fmt_payload),
                               _chunk(b"data", b"\x00" * 16)))
        # 元信息可读（只依赖 fmt），样本读取明确拒绝非 FLOAT32/PCM16
        self.assertEqual(read_wav_metadata(path)["bits_per_sample"], 64)
        with self.assertRaises(ValueError) as ctx:
            read_wav(path)
        self.assertIn("不支持的 WAV 编码", str(ctx.exception))


class TestReadAudioMetadataFfmpeg(unittest.TestCase):
    STDERR = (
        "Input #0, mov,mp4,m4a,3gp,3g2,mj2, from 'a.m4a':\n"
        "  Duration: 00:01:02.50, start: 0.000000, bitrate: 128 kb/s\n"
        "    Stream #0:0(und): Audio: aac, "
        "44100 Hz, stereo, fltp, 128 kb/s\n"
    )

    def _run(self, stderr: str):
        result = SimpleNamespace(stderr=stderr, returncode=0)
        with mock.patch("rvc.io.wav_file.subprocess.run", return_value=result) as run:
            meta = read_audio_metadata("a.m4a", ffmpeg_path="ffmpeg.exe")
        return meta, run

    def test_parses_duration_and_stereo_stream(self):
        meta, run = self._run(self.STDERR)
        self.assertEqual(meta["duration"], 62.5)
        self.assertEqual(meta["samplerate"], 44100)
        self.assertEqual(meta["channels"], 2)
        self.assertEqual(meta["frames"], int(62.5 * 44100))
        argv = run.call_args.args[0]
        self.assertEqual(argv[:3], ["ffmpeg.exe", "-hide_banner", "-i"])
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["encoding"], "utf-8")
        self.assertEqual(kwargs["errors"], "replace")
        self.assertEqual(kwargs["timeout"], 15)

    def test_channel_layout_map(self):
        stderr = self.STDERR.replace("stereo", "5.1")
        meta, _ = self._run(stderr)
        self.assertEqual(meta["channels"], 6)

    def test_missing_stream_falls_back_to_zero(self):
        stderr = "  Duration: 00:00:00.10, start: 0.000000\n"
        meta, _ = self._run(stderr)
        self.assertEqual(meta["duration"], 0.1)
        self.assertEqual(meta["samplerate"], 0)
        self.assertEqual(meta["channels"], 0)
        self.assertEqual(meta["frames"], 0)

    def test_missing_duration_raises(self):
        with self.assertRaises(ValueError):
            self._run("  Duration: N/A\n")

    def test_wav_short_circuits_without_ffmpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.wav"
            write_wav(path, np.zeros(8, dtype=np.float32), 16000, "FLOAT")
            with mock.patch("rvc.io.wav_file.subprocess.run") as run:
                meta = read_audio_metadata(path)
        run.assert_not_called()
        self.assertEqual(meta["duration"], 8 / 16000)


if __name__ == "__main__":
    unittest.main()
