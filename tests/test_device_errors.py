"""音频设备查询、校验与原声直通流的错误契约测试。

锁一条用户可见的契约：**设备不可用时的报错必须可读**。

背景：`sd.query_devices` 对越界/已拔出的索引抛 `PortAudioError`，原文是
「Error querying device N」——英文、无设备名、无处置建议。最典型的触发场景
是**设备热插拔后索引失效**（配置里存的是索引，拔掉 USB 声卡再启动就命中）。
`AudioStreams.query_device` 负责把它翻译成 `AudioDeviceError`，本测试防止
这层翻译被删掉后悄悄退回 PortAudio 原文。

不依赖真实声卡：用 mock 替换 `sd.query_devices` / `sd.Stream`；原声直通流另锁
「采样率回退到输出设备默认值」「start/stop 幂等」「通道映射」。
"""
import unittest
from unittest import mock

import numpy as np

from rvc.core.errors import AudioDeviceError
from rvc.streaming.passthrough import PassthroughStream
from rvc.streaming.stream import AudioStreams


def _device(name: str, in_ch: int = 2, out_ch: int = 2) -> dict:
    return {"name": name, "max_input_channels": in_ch,
            "max_output_channels": out_ch, "index": 0}


class TestQueryDeviceErrorTranslation(unittest.TestCase):
    def test_out_of_range_index_becomes_readable_error(self):
        """越界索引：必须是 AudioDeviceError，且消息可读。"""
        streams = AudioStreams()
        with mock.patch("rvc.streaming.stream.sd.query_devices",
                        side_effect=Exception("Error querying device 9999")):
            with self.assertRaises(AudioDeviceError) as ctx:
                streams.query_device(9999)
        msg = str(ctx.exception)
        self.assertIn("9999", msg, "消息里要有出问题的索引")
        self.assertTrue(any("\u4e00" <= c <= "\u9fff" for c in msg),
                        "消息应是中文（与其它设备错误一致）")
        self.assertIn("重新选择", msg, "要有可操作的处置建议")

    def test_success_path_is_untouched(self):
        """正常查询必须原样返回设备信息，不引入包装层。"""
        streams = AudioStreams()
        rec = _device("扬声器")
        with mock.patch("rvc.streaming.stream.sd.query_devices",
                        return_value=rec):
            self.assertIs(streams.query_device(0), rec)


class TestValidateAndLogDevices(unittest.TestCase):
    def test_input_without_capture_channels_rejected(self):
        streams = AudioStreams()
        with mock.patch("rvc.streaming.stream.sd.query_devices",
                        side_effect=lambda i: _device("仅输出卡", 0, 2)):
            with self.assertRaises(AudioDeviceError) as ctx:
                streams.validate_and_log_devices(0, 1)
        self.assertIn("输入设备", str(ctx.exception))

    def test_output_without_playback_channels_rejected(self):
        streams = AudioStreams()
        with mock.patch("rvc.streaming.stream.sd.query_devices",
                        side_effect=lambda i: _device("仅输入卡", 2, 0)):
            with self.assertRaises(AudioDeviceError) as ctx:
                streams.validate_and_log_devices(0, 1)
        self.assertIn("输出设备", str(ctx.exception))

    def test_channels_is_min_of_both_capped_at_two(self):
        """channels = min(输入, 输出, 2)：单声道设备要退化到 1。"""
        streams = AudioStreams()
        with mock.patch("rvc.streaming.stream.sd.query_devices",
                        side_effect=lambda i: _device("单声道", 1, 1)):
            self.assertEqual(streams.validate_and_log_devices(0, 1), 1)

    def test_invalid_index_reported_as_device_error_not_portaudio(self):
        """校验入口的越界索引同样要变成可读错误（回归：曾漏出 PortAudioError）。"""
        streams = AudioStreams()
        with mock.patch("rvc.streaming.stream.sd.query_devices",
                        side_effect=Exception("Error querying device 9999")):
            with self.assertRaises(AudioDeviceError):
                streams.validate_and_log_devices(9999, 0)


def _passthrough_dev(in_ch: int, out_ch: int, sr: float, name: str = "设备") -> dict:
    return {"name": name, "max_input_channels": in_ch,
            "max_output_channels": out_ch, "default_samplerate": sr}


class TestPassthroughStream(unittest.TestCase):
    """原声直通流的设备校验、采样率回退与通道映射（全部 mock 声卡）。"""

    def _fake_stream_cls(self, created, fail_samplerates=()):
        class _FakeStream:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                self.callback = kwargs["callback"]
                self.active = False
                self.aborted = False
                self.closed = False

            def start(self):
                if self.kwargs["samplerate"] in fail_samplerates:
                    raise RuntimeError(f"unsupported samplerate {self.kwargs['samplerate']}")
                self.active = True
                created.append(self)

            def abort(self):
                self.aborted = True
                self.active = False

            def close(self):
                self.closed = True
                self.active = False

        return _FakeStream

    def test_input_without_capture_channels_rejected(self):
        ps = PassthroughStream()
        with mock.patch("rvc.streaming.passthrough.sd.query_devices",
                        side_effect=lambda i: _passthrough_dev(0, 2, 48000, "仅输出")):
            with self.assertRaises(AudioDeviceError) as ctx:
                ps.start(0, 1)
        self.assertIn("输入设备", str(ctx.exception))
        self.assertFalse(ps.running)

    def test_output_without_playback_channels_rejected(self):
        ps = PassthroughStream()
        with mock.patch("rvc.streaming.passthrough.sd.query_devices",
                        side_effect=lambda i: _passthrough_dev(2, 0, 48000, "仅输入")):
            with self.assertRaises(AudioDeviceError) as ctx:
                ps.start(0, 1)
        self.assertIn("输出设备", str(ctx.exception))
        self.assertFalse(ps.running)

    def test_fallback_samplerate_start_idempotent_and_stop(self):
        created = []
        fake_cls = self._fake_stream_cls(created, fail_samplerates={44100.0})
        in_rec = _passthrough_dev(1, 0, 44100, "麦克风")
        out_rec = _passthrough_dev(0, 3, 48000, "扬声器")
        with mock.patch("rvc.streaming.passthrough.sd.query_devices",
                        side_effect=lambda i: in_rec if i == 0 else out_rec), \
                mock.patch("rvc.streaming.passthrough.sd.Stream", side_effect=fake_cls):
            ps = PassthroughStream()
            ps.start(0, 1)
            self.assertTrue(ps.running)
            self.assertEqual(len(created), 1)
            st = created[0]
            self.assertEqual(st.kwargs["samplerate"], 48000.0)
            self.assertEqual(st.kwargs["channels"], (1, 2))
            self.assertEqual(st.kwargs["blocksize"], int(48000 * 0.05))
            self.assertEqual(st.kwargs["device"], (0, 1))
            ps.start(0, 1)  # 幂等：已在跑不再重开
            self.assertEqual(len(created), 1)
            ps.stop()
            self.assertFalse(ps.running)
            self.assertTrue(st.aborted)
            self.assertTrue(st.closed)
            ps.stop()  # 幂等

    def test_all_samplerates_fail_raises_device_error(self):
        ps = PassthroughStream()
        dev = _passthrough_dev(1, 1, 48000)
        with mock.patch("rvc.streaming.passthrough.sd.query_devices",
                        return_value=dev), \
                mock.patch("rvc.streaming.passthrough.sd.Stream",
                           side_effect=RuntimeError("端口被占用")):
            with self.assertRaises(AudioDeviceError) as ctx:
                ps.start(0, 1)
        self.assertIn("原声直通流打开失败", str(ctx.exception))
        self.assertIn("端口被占用", str(ctx.exception))
        self.assertFalse(ps.running)

    def test_callback_channel_mapping(self):
        indata = np.arange(8, dtype=np.float32).reshape(4, 2)

        # 等通道：原样拷贝
        out_eq = np.zeros((4, 2), dtype=np.float32)
        PassthroughStream._make_callback(2, 2)(indata, out_eq, 4, None, None)
        np.testing.assert_array_equal(out_eq, indata)

        # 输入多于输出：取前 out_ch 列
        out_trunc = np.zeros((4, 1), dtype=np.float32)
        PassthroughStream._make_callback(2, 1)(indata, out_trunc, 4, None, None)
        np.testing.assert_array_equal(out_trunc[:, 0], indata[:, 0])

        # 单声道输入：广播到全部输出通道
        mono = indata[:, :1]
        out_broadcast = np.zeros((4, 2), dtype=np.float32)
        PassthroughStream._make_callback(1, 2)(mono, out_broadcast, 4, None, None)
        np.testing.assert_array_equal(out_broadcast, np.repeat(mono, 2, axis=1))


if __name__ == "__main__":
    unittest.main()
