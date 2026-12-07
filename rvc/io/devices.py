"""音频设备枚举 — 轻量模块，仅依赖 sounddevice，避免启动时加载 torch。"""
import logging

import sounddevice as sd

logger = logging.getLogger(__name__)


def rescan_audio_devices() -> None:
    """重建 PortAudio 设备列表（热插拔后 query_devices 可能返回空）。

    ⚠ 依赖 sounddevice 私有 API `_terminate`/`_initialize`——公开 API 没有
    等价的"重扫"入口。sounddevice 升级前必须核对这两个名字仍存在；
    若上游移除，本函数是唯一的故障点（显式集中，便于排查）。
    """
    sd._terminate()
    sd._initialize()


def get_audio_devices(
        hostapi_name: str | None = None,
) -> tuple[list[str], list[str], list[str], list[int], list[int]]:
    """枚举音频设备，仅在设备列表为空时重新初始化 sounddevice。

    hostapi_name 为 hostapi 显示名（'Windows WASAPI' / 'MME' / ...）。
    请求的 hostapi 不存在时（驱动卸载/改名）**打警告并枚举首个可用 hostapi**：
    设备枚举是 GUI 启动路径，直接 raise 会让窗口起不来，但静默换表也不行。

    Returns:
        (hostapi 名列表, 输入设备名列表, 输出设备名列表,
         输入设备索引列表, 输出设备索引列表)
    """
    if not sd.query_devices():
        rescan_audio_devices()
    devices = sd.query_devices()
    hostapis = sd.query_hostapis()
    for ha in hostapis:
        for idx in ha["devices"]:
            devices[idx]["hostapi_name"] = ha["name"]

    def _has_channels(device: dict, channel_key: str) -> bool:
        return device[channel_key] > 0 and device.get("hostapi_name") == filter_name

    ha_names = [h["name"] for h in hostapis]
    if hostapi_name in ha_names:
        filter_name = hostapi_name
    else:
        filter_name = ha_names[0]
        logger.warning("请求的音频 hostapi %r 不存在，改用 %r", hostapi_name, filter_name)
    inputs = [d["name"] for d in devices if _has_channels(d, "max_input_channels")]
    outputs = [d["name"] for d in devices if _has_channels(d, "max_output_channels")]
    input_indices = [d["index"] for d in devices if _has_channels(d, "max_input_channels")]
    output_indices = [d["index"] for d in devices if _has_channels(d, "max_output_channels")]
    return ha_names, inputs, outputs, input_indices, output_indices
