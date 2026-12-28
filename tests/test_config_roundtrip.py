"""rvc.core.config — 参数拷贝/序列化的全字段不变量。

防「protect 漏传事故」复发：任何给参数分组新增的字段，必须自动被
update_from / params_to_dict / params_from_dict 覆盖。本测试动态遍历
__dataclass_fields__ 对比全部字段，新增字段漏拷贝会立刻失败。
"""
import unittest

from gui.state.bindings import (
    GROUP_NAMES,
    TOP_LEVEL_FIELDS,
    f0_active_threshold,
    f0_store_threshold,
    f0_threshold_label,
    f0_threshold_tooltip,
    output2_enabled,
    params_from_dict,
    params_to_dict,
)
from rvc.core.config import HUBERT_DEFAULT, InferenceParams, OfflineParams


def _snapshot(p: InferenceParams) -> dict:
    """拍下全部字段（含嵌套分组；不含派生属性 enable_out2）。"""
    out = {}
    for g in GROUP_NAMES:
        group = getattr(p, g)
        for f in group.__dataclass_fields__:
            if f == "enable_out2":
                continue
            out[f"{g}.{f}"] = getattr(group, f)
    for t in TOP_LEVEL_FIELDS:
        out[t] = getattr(p, t)
    return out


def _non_default() -> InferenceParams:
    """构造一份所有字段都偏离默认值的参数。"""
    p = InferenceParams()
    p.voice.formant = 0.37
    p.voice.pitch_map_src_min = 40.0
    p.voice.pitch_map_src_max = 640.0
    p.voice.pitch_map_dst_min = 120.0
    p.voice.pitch_map_dst_max = 720.0
    p.f0.method = "fcpe"
    p.f0.rmvpe_threshold = 0.04
    p.f0.fcpe_confidence_threshold = 0.02
    p.f0.astraf0_confidence_threshold = 0.08
    p.buffer.block_time = 0.1
    p.buffer.crossfade_time = 0.03
    p.buffer.extra_time = 1.5
    p.audio.sr_mode = "device"
    p.audio.input_device = "mic"
    p.audio.output_device = "spk"
    p.audio.output2_device = "不使用"
    p.audio.enable_out2 = True
    p.audio.device_index = 1
    p.rms_mix = 0.6
    p.model_path = "X:/model.pth"
    p.hubert = "chinese"
    p.anchor_path = "X:/anchor.wav"
    p.anchor_duration = 1.5
    return p


class TestParamsCopy(unittest.TestCase):
    def test_update_from_copies_every_field(self):
        src = _non_default()
        dst = InferenceParams()
        dst.update_from(src)
        snap_src, snap_dst = _snapshot(src), _snapshot(dst)
        self.assertEqual(set(snap_src), set(snap_dst))
        for k, v in snap_src.items():
            self.assertEqual(snap_dst[k], v, f"update_from 漏拷字段: {k}")

    def test_from_inference_carries_every_field(self):
        src = _non_default()
        task = OfflineParams.from_inference(
            src, input_path="a.wav", output_path="b.wav"
        )
        snap_src, snap_task = _snapshot(src), _snapshot(task)
        self.assertEqual(set(snap_src), set(snap_task))
        for k, v in snap_src.items():
            self.assertEqual(snap_task[k], v, f"from_inference 漏拷字段: {k}")
        self.assertEqual(task.input_path, "a.wav")
        self.assertEqual(task.output_path, "b.wav")

    def test_dict_round_trip(self):
        p = _non_default()
        restored = params_from_dict(params_to_dict(p))
        snap_src, snap_rest = _snapshot(p), _snapshot(restored)
        self.assertEqual(set(snap_src), set(snap_rest))
        for k, v in snap_src.items():
            self.assertEqual(snap_rest[k], v, f"dict 往返丢失/篡改字段: {k}")

    def test_dict_round_trip_enable_out2_derived(self):
        # enable_out2 不持久化，从 output2_device 派生：真实设备名 → True
        p = _non_default()
        p.audio.output2_device = "HDMI 电视"
        restored = params_from_dict(params_to_dict(p))
        self.assertTrue(restored.audio.enable_out2)
        # 占位文本「不使用」→ False
        p.audio.output2_device = "不使用"
        self.assertFalse(params_from_dict(params_to_dict(p)).audio.enable_out2)

    def test_from_dict_missing_keys_use_defaults(self):
        # 缺键（旧配置文件）回落默认值，不抛异常
        p = params_from_dict({})
        d = InferenceParams()
        self.assertEqual(p.f0.method, d.f0.method)
        self.assertEqual(p.buffer.block_time, d.buffer.block_time)
        self.assertEqual(p.hubert, d.hubert)

    def test_from_dict_ignores_removed_airflow_key(self):
        """旧存档残留已移除的 airflow 键：加载不抛异常、不复活字段。

        params_from_dict 只按当前 dataclass 字段取值，多余键天然忽略；
        再序列化时 params_to_dict 只写当前字段，残留键随之丢弃。
        """
        p = params_from_dict({"airflow": 0.7, "rms_mix": 0.4})
        self.assertFalse(hasattr(p, "airflow"))
        self.assertEqual(p.rms_mix, 0.4)
        self.assertNotIn("airflow", params_to_dict(p))

    def test_from_dict_sanitizes_runtime_fields(self):
        """存档可被手改：hubert 非白名单回落默认，device_index 强制转 int。"""
        p = params_from_dict({"hubert": "不存在的变体", "audio": {"device_index": "2"}})
        self.assertEqual(p.hubert, HUBERT_DEFAULT)
        self.assertEqual(p.audio.device_index, 2)
        self.assertIsInstance(p.audio.device_index, int)

        p2 = params_from_dict({"hubert": "ktum", "audio": {"device_index": 3.0}})
        self.assertEqual(p2.hubert, "ktum")
        self.assertEqual(p2.audio.device_index, 3)
        self.assertIsInstance(p2.audio.device_index, int)

    def test_from_dict_sanitizes_anchor_duration(self):
        """锚点时长只接受 0.5/1.0/1.5/2.0/2.5；缺键/非法值回落默认 2.0。"""
        self.assertEqual(params_from_dict({}).anchor_duration, 2.0)
        self.assertEqual(
            params_from_dict({"anchor_duration": 1.5}).anchor_duration, 1.5)
        self.assertEqual(
            params_from_dict({"anchor_duration": 1}).anchor_duration, 1.0)
        for bad in (0.75, 3.0, "abc", None):
            p = params_from_dict({"anchor_duration": bad})
            self.assertEqual(p.anchor_duration, 2.0, f"非法值 {bad!r} 应回落默认")

    def test_to_dict_rounds_float_noise(self):
        """滑条物理值是 int×step 的浮点乘积，落盘前必须收敛长尾噪声。"""
        p = InferenceParams()
        p.rms_mix = 0.1 * 3  # 0.30000000000000004
        d = params_to_dict(p)
        self.assertEqual(d["rms_mix"], 0.3)
        self.assertIsInstance(d["audio"]["device_index"], int)
        self.assertNotIn("enable_out2", d["audio"])


class TestF0ThresholdHelpers(unittest.TestCase):
    """bindings 的 F0 阈值单源 helper —— 四处消费点（apply/collect/window 信号
    与方法切换）共用同一逻辑，这里锁定行为防漂移。"""

    def test_active_threshold_follows_method(self):
        p = _non_default()  # method=fcpe, rmvpe=0.04, fcpe=0.02, astraf0=0.08
        self.assertEqual(f0_active_threshold(p), 0.02)
        p.f0.method = "rmvpe"
        self.assertEqual(f0_active_threshold(p), 0.04)
        p.f0.method = "astraf0"
        self.assertEqual(f0_active_threshold(p), 0.08)

    def test_store_threshold_targets_active_method_only(self):
        p = _non_default()
        f0_store_threshold(p, 0.09)
        self.assertEqual(p.f0.fcpe_confidence_threshold, 0.09)
        self.assertEqual(p.f0.rmvpe_threshold, 0.04)  # 非活动方法不受影响
        self.assertEqual(p.f0.astraf0_confidence_threshold, 0.08)
        p.f0.method = "rmvpe"
        f0_store_threshold(p, 0.07)
        self.assertEqual(p.f0.rmvpe_threshold, 0.07)
        self.assertEqual(p.f0.fcpe_confidence_threshold, 0.09)
        p.f0.method = "astraf0"
        f0_store_threshold(p, 0.03)
        self.assertEqual(p.f0.astraf0_confidence_threshold, 0.03)
        self.assertEqual(p.f0.rmvpe_threshold, 0.07)

    def test_threshold_labels(self):
        self.assertEqual(f0_threshold_label("rmvpe"), "RMVPE 阈值")
        self.assertEqual(f0_threshold_label("fcpe"), "FCPE 阈值")
        self.assertEqual(f0_threshold_label("astraf0"), "AstraF0 阈值")

    def test_threshold_tooltip_uses_active_label(self):
        for method in ("rmvpe", "fcpe", "astraf0"):
            tip = f0_threshold_tooltip(method)
            self.assertIn(f0_threshold_label(method), tip)
            self.assertIn("清音", tip)

    def test_output2_enabled(self):
        self.assertFalse(output2_enabled(""))
        self.assertFalse(output2_enabled("不使用"))
        self.assertTrue(output2_enabled("HDMI 电视"))


class TestBindingsOrdering(unittest.TestCase):
    """BINDINGS 表内顺序即 apply_params 的回填顺序，某些绑定存在顺序约束。"""

    def test_hostapi_precedes_device_combos(self):
        """hostapi 必须先于 input/output 回填。

        apply_params 依序执行：hostapi 的 currentTextChanged 触发按驱动
        重扫重填，其后 input/output 的回填才能在正确的设备列表里命中
        存档中的名字。顺序颠倒会让设备回填全部落空（静默回落首项）。
        """
        from gui.state.bindings import BINDINGS

        paths = [path for path, _w, _k in BINDINGS]
        ha, inp, outp = paths.index("audio.hostapi"), paths.index("audio.input_device"), paths.index("audio.output_device")
        self.assertLess(ha, inp)
        self.assertLess(ha, outp)


if __name__ == "__main__":
    unittest.main()
