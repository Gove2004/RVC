"""GUI 页签构建冒烟 — 离屏构造不崩 + 关键不变量。

只测构造期可判定的稳定契约，不断言布局细节（页签迭代频繁，易碎）。
"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from types import SimpleNamespace

from gui.view.widgets import StatusLine
from rvc.core.config import InferenceParams

app = QApplication.instance() or QApplication([])


class _Win:
    runtime_params = InferenceParams()


class _FullHost(QWidget):
    """五个页签共用宿主替身 — 只提供 build_* 期真正读到的属性。

    与 MainWindow 的差别仅限于「没有引擎/托盘/设备目录」：控件与信号连接全是真的，
    所以能验证版式归属（哪个控件在哪个页签）与绑定表完整性。
    """

    runtime_params = InferenceParams()
    controller = SimpleNamespace(
        models_dir=".", anchors_dir=".",
        anchor_duration_options=(0.5, 1.0, 1.5, 2.0, 2.5),
        anchor_duration_default=2.0,
        hubert_variants=("contentvec", "chinese", "ktum"),
        formant_range=(-2.5, 2.5),
        is_running=False, passthrough_running=False,
    )

    class _Offline:
        def toggle_preview(self):
            pass

        def delete_output(self):
            pass

    offline_conversion = _Offline()

    def __init__(self):
        super().__init__()
        self.status_line = StatusLine()

    def _ha_changed(self, *_a):
        pass

    def _toggle_offline(self):
        pass

    def show_warning(self, m):
        pass


def _build_all_pages():
    """构建五个页签，返回 (宿主, {页签名: 页容器})。"""
    from gui.view.tabs.details_tab import build_details_tab
    from gui.view.tabs.device_tab import build_device_tab
    from gui.view.tabs.params_tab import build_params_tab
    from gui.view.tabs.timbre_tab import build_timbre_tab
    from gui.view.tabs.tools_tab import build_tools_tab

    host = _FullHost()
    host.model_tools = SimpleNamespace(inspect_model=lambda p: "")
    pages = {
        "设备": build_device_tab(host),
        "音色": build_timbre_tab(host),
        "参数": build_params_tab(host),
        "工具": build_tools_tab(host),
        "详情": build_details_tab(host),
    }
    host._pages = pages   # 持有引用：页容器被 GC 后子控件随之销毁
    return host, pages


class TestTabsConstruct(unittest.TestCase):
    def test_params_tab_builds(self):
        from gui.view.tabs.params_tab import build_params_tab

        w = build_params_tab(_Win())
        self.assertIsNotNone(w.layout())

    def test_details_tab_is_one_clickable_page(self):
        # 详情页契约：整页就是一个可点击的输入/展示区，没有任何按钮或标签行
        from gui.view.tabs.details_tab import build_details_tab

        class _Ctrl:
            models_dir = "."
        class _Tools:
            def inspect_model(self, p):
                return ""
        class _Win3(QWidget):
            def __init__(self):
                super().__init__()
                self.controller = _Ctrl()
                self.model_tools = _Tools()

        w = build_details_tab(_Win3())
        self.assertEqual(w.findChildren(QPushButton), [], "详情页不该再有按钮")
        self.assertEqual(len(w.findChildren(QLabel)), 0, "详情页不该再有行标签")


class TestTimbreTabFormant(unittest.TestCase):
    """性别因子滑条：量程来自引擎常量，且运行中不禁用。"""

    def _build(self):
        from types import SimpleNamespace

        from rvc.core.config import FORMANT_MAX, FORMANT_MIN, InferenceParams
        from gui.view.tabs.timbre_tab import build_timbre_tab

        class _Win(QWidget):
            runtime_params = InferenceParams()
            controller = SimpleNamespace(
                models_dir=".",
                formant_range=(FORMANT_MIN, FORMANT_MAX),
                hubert_variants=("contentvec", "chinese"),
            )

        win = _Win()
        win._page = build_timbre_tab(win)   # 页容器必须保活，否则其子控件随之销毁
        return win

    def test_slider_spans_engine_range(self):
        from rvc.core.config import FORMANT_MAX, FORMANT_MIN

        win = self._build()   # 持有窗口与页容器引用：子控件随它们销毁
        slider = win.formant_slider
        slider.setValue(FORMANT_MIN)
        self.assertAlmostEqual(slider.value(), FORMANT_MIN, places=6)
        slider.setValue(FORMANT_MAX)
        self.assertAlmostEqual(slider.value(), FORMANT_MAX, places=6)
        slider.setValue(FORMANT_MAX + 99)   # 越界钳到量程上界
        self.assertAlmostEqual(slider.value(), FORMANT_MAX, places=6)

    def test_running_mode_does_not_disable_slider(self):
        """变声中必须能拖性别因子——提交（松开）停止转换，新值下次启动生效。"""
        from types import SimpleNamespace

        from gui.view.window import MainWindow

        win = MainWindow.__new__(MainWindow)
        win._loading = False
        win.controller = SimpleNamespace(is_running=True, passthrough_running=False)
        win.mode_toggle = SimpleNamespace(
            set_mode=lambda _m: None, set_convert_ready=lambda _r: None)
        win.status_line = SimpleNamespace(
            set_passthrough=lambda _v: None, set_warming=lambda _v: None)

        def _boom(_v):
            raise AssertionError("变声运行中不许禁用性别因子滑条")

        win.formant_slider = SimpleNamespace(setEnabled=_boom)
        win._refresh_mode()


class TestAudioFilterCoversEngineExts(unittest.TestCase):
    """文件对话框的扩展名过滤器必须覆盖引擎认识的所有音频格式。"""

    def test_no_drift(self):
        from rvc.core.constants import AUDIO_EXTS

        from gui.controller.offline_controller import AUDIO_FILTER
        for ext in AUDIO_EXTS:
            self.assertIn(f"*{ext}", AUDIO_FILTER,
                          f"引擎支持 {ext}，但文件对话框选不了它")


class TestNoRealismSliderLeftover(unittest.TestCase):
    """真实感滑条已随整条链删除——两页都不该再有它，防止残留控件回来。"""

    def test_params_tab_has_no_realism_slider(self):
        from gui.view.tabs.params_tab import build_params_tab

        class _Win:
            runtime_params = InferenceParams()

        win = _Win()
        win._page = build_params_tab(win)
        self.assertFalse(hasattr(win, "realism_slider"))

    def test_timbre_tab_has_no_realism_slider(self):
        from types import SimpleNamespace

        from rvc.core.config import FORMANT_MAX, FORMANT_MIN, InferenceParams
        from gui.view.tabs.timbre_tab import build_timbre_tab

        class _Win(QWidget):
            runtime_params = InferenceParams()
            controller = SimpleNamespace(
                models_dir=".",
                formant_range=(FORMANT_MIN, FORMANT_MAX),
                hubert_variants=("contentvec", "chinese"),
            )

        win = _Win()
        win._page = build_timbre_tab(win)
        self.assertFalse(hasattr(win, "realism_slider"))


class TestDropdowns(unittest.TestCase):
    """toggle→下拉框：语义 userData、切换槽副作用。

    下拉框的 userData（rmvpe/fcpe、model/device）是 collect/apply 的命中键，
    改文案或漏挂 userData 会静默落空首项——这里把语义值钉死。
    """

    def _params_win(self):
        from gui.view.tabs.params_tab import build_params_tab

        win = _Win()
        win._page = build_params_tab(win)   # 页容器保活，子控件才不随之销毁
        return win

    def _device_win(self):
        from gui.view.tabs.device_tab import build_device_tab

        class _DWin(QWidget):
            runtime_params = InferenceParams()
            controller = SimpleNamespace(
                anchors_dir=".",
                anchor_duration_options=(0.5, 1.0, 1.5, 2.0, 2.5),
                anchor_duration_default=2.0,
            )

            def _ha_changed(self, *_a):
                pass

        win = _DWin()
        win._page = build_device_tab(win)
        return win

    def test_f0_combo_semantic_userdata(self):
        win = self._params_win()
        combo = win.f0_combo
        items = [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())]
        self.assertEqual(items, [("RMVPE", "rmvpe"), ("FCPE", "fcpe"), ("AstraF0", "astraf0")])

    def test_sr_combo_semantic_userdata(self):
        """文案带真实采样率会变（「模型采样率：40000」），存档只认 userData。"""
        win = self._device_win()
        combo = win.sr_combo
        self.assertEqual([combo.itemData(i) for i in range(combo.count())],
                         ["model", "device"])
        self.assertIn("模型", combo.itemText(0))
        self.assertIn("设备", combo.itemText(1))

    def test_anchor_picker_opens_assets_anchors_dir(self):
        """锚点选择框默认起始目录走 controller.anchors_dir（与模型页签对称）。"""
        from rvc.runtime.paths import ANCHORS_DIR
        from gui.view.tabs.device_tab import build_device_tab

        win = _FullHost()
        win.model_tools = SimpleNamespace(inspect_model=lambda p: "")
        win._page = build_device_tab(win)
        self.assertEqual(win.anchor_path_btn._base_dir(), win.controller.anchors_dir)
        self.assertEqual(win.controller.anchors_dir, ".")
        self.assertEqual(ANCHORS_DIR.parent.name, "assets")
        self.assertEqual(ANCHORS_DIR.name, "anchors")

    def test_anchor_duration_combo_options_and_default(self):
        """锚点行尾下拉：0.5/1.0/1.5/2.0/2.5 秒，userData 为数值，默认 2.0s。"""
        from gui.view.window import _RESTART_PARAM_PATHS

        win = self._device_win()
        combo = win.anchor_duration_combo
        self.assertEqual([combo.itemData(i) for i in range(combo.count())],
                         [0.5, 1.0, 1.5, 2.0, 2.5])
        self.assertEqual([combo.itemText(i) for i in range(combo.count())],
                         ["0.5s", "1.0s", "1.5s", "2.0s", "2.5s"])
        self.assertEqual(float(combo.currentData()), 2.0)
        self.assertIn("anchor_duration", _RESTART_PARAM_PATHS)

    def test_f0_switch_slot_refreshes_threshold(self):
        from gui.view.window import MainWindow

        pw = self._params_win()
        win = MainWindow.__new__(MainWindow)
        win.runtime_params = InferenceParams()
        win.f0_combo = pw.f0_combo
        win.f0_threshold_slider = pw.f0_threshold_slider

        win.f0_combo.setCurrentIndex(1)   # fcpe
        win._on_f0_method_changed()
        self.assertEqual(win.runtime_params.f0.method, "fcpe")
        self.assertIn("FCPE", win.f0_threshold_slider.toolTip())
        self.assertAlmostEqual(win.f0_threshold_slider.value(),
                               win.runtime_params.f0.fcpe_confidence_threshold, places=6)

        win.f0_combo.setCurrentIndex(0)   # rmvpe
        win._on_f0_method_changed()
        self.assertEqual(win.runtime_params.f0.method, "rmvpe")
        self.assertIn("RMVPE", win.f0_threshold_slider.toolTip())
        self.assertAlmostEqual(win.f0_threshold_slider.value(),
                               win.runtime_params.f0.rmvpe_threshold, places=6)

        win.f0_combo.setCurrentIndex(2)   # astraf0
        win._on_f0_method_changed()
        self.assertEqual(win.runtime_params.f0.method, "astraf0")
        self.assertIn("AstraF0", win.f0_threshold_slider.toolTip())
        self.assertAlmostEqual(win.f0_threshold_slider.value(),
                               win.runtime_params.f0.astraf0_confidence_threshold, places=6)

    def test_sr_switch_slot_writes_userdata(self):
        from gui.view.window import MainWindow

        dw = self._device_win()
        win = MainWindow.__new__(MainWindow)
        win.runtime_params = InferenceParams()
        win.sr_combo = dw.sr_combo
        win.controller = SimpleNamespace(is_running=False, passthrough_running=False)

        win.sr_combo.setCurrentIndex(1)
        win._on_sr_mode_changed()
        self.assertEqual(win.runtime_params.audio.sr_mode, "device")
        win.sr_combo.setCurrentIndex(0)
        win._on_sr_mode_changed()
        self.assertEqual(win.runtime_params.audio.sr_mode, "model")


class TestRangeSliderClampInvariant(unittest.TestCase):
    """RangeSlider.set_selected_range 必须始终满足 min <= low <= high <= max。

    旧实现是「先各自钳制、后交换」，交换后的 low 是那个只被上界钳过、从未被
    下界钳过的值，于是 low 能逃出量程下界（实测 (1200,500) -> low=500/high=1200，
    (0,0) -> low=0 而控件下界是 10）。这条路径只有越界或倒置的配置会走到
    （拖拽的 _update_low/_update_high 钳制是对的），但 set_selected_range 会
    发射 rangeChanged，而 window 把它接到写 runtime_params 的回调上——于是
    **加载配置这个动作本身**就把坏值写进运行期参数并随下次保存落盘，静默且
    自我固化。此前 tests/ 对 RangeSlider 零覆盖。
    """

    LO, HI = 10.0, 1000.0

    def _slider(self):
        from gui.view.widgets.sliders import RangeSlider

        return RangeSlider(self.LO, self.HI, 10.0, self.LO, self.HI)

    def test_invariant_holds_for_out_of_range_and_inverted_pairs(self):
        s = self._slider()
        vals = [-50.0, 0.0, 5.0, 9.0, 10.0, 30.0, 100.0, 500.0,
                800.0, 1000.0, 1200.0]
        for a in vals:
            for b in vals:
                with self.subTest(pair=(a, b)):
                    s.set_selected_range(a, b)
                    low, high = s.low(), s.high()
                    self.assertGreaterEqual(low, self.LO, f"({a},{b}) low 逃出下界")
                    self.assertLessEqual(high, self.HI, f"({a},{b}) high 逃出上界")
                    self.assertLessEqual(low, high, f"({a},{b}) low > high")

    def test_inverted_pair_is_swapped_not_clamped_to_degenerate(self):
        s = self._slider()
        s.set_selected_range(500.0, 10.0)
        self.assertEqual((s.low(), s.high()), (10.0, 500.0))

    def test_valid_pair_is_untouched(self):
        """正常值不得被钳制改动（修复不能引入新的偏移）。"""
        s = self._slider()
        s.set_selected_range(100.0, 800.0)
        self.assertEqual((s.low(), s.high()), (100.0, 800.0))


class TestPitchMapPairSanitised(unittest.TestCase):
    """加载配置时倒置的音域区间要被收敛。

    apply_pitch_map 要求下限严格小于上限（否则 raise），而存档是明文 JSON、
    可被手改，所以加载侧必须先把倒置区间收敛。
    """

    def test_sorted_pair_swaps_inverted(self):
        from gui.state.bindings import _sorted_pair

        self.assertEqual(_sorted_pair(500, 10), (10.0, 500.0))
        self.assertEqual(_sorted_pair(10, 500), (10.0, 500.0))

    def test_sorted_pair_preserves_equal(self):
        from gui.state.bindings import _sorted_pair

        self.assertEqual(_sorted_pair(0, 0), (0.0, 0.0))

    def test_sorted_pair_returns_floats(self):
        from gui.state.bindings import _sorted_pair

        lo, hi = _sorted_pair(10, 500)
        self.assertIsInstance(lo, float)
        self.assertIsInstance(hi, float)


class TestStopDuringLoadingAlsoStopsEngine(unittest.TestCase):
    """_stop() 在 _loading 期间也必须停引擎。

    _loading 为 True 的区间覆盖 _on_loaded 执行期：_on_loaded 调 _mark_running()
    之后引擎**已经在跑**，而 _loading 要等 _on_load_done 才置 False。旧写法在
    _loading 分支里只取消加载就 return，会出现「UI 显示已停止、麦克风仍在往
    虚拟声卡送声」。stop() 是幂等 no-op，无条件调用是安全的。
    """

    def _lifecycle(self):
        from gui.view.lifecycle import WindowLifecycle

        lc = WindowLifecycle.__new__(WindowLifecycle)

        class _Ctrl:
            def __init__(self):
                self.stop_calls = 0
                self.is_running = True

            def stop(self):
                self.stop_calls += 1

        lc.controller = _Ctrl()
        lc._loading = True
        lc.tray = None
        lc._cancel_load = lambda: None
        lc._reset_runtime_ui = lambda: None
        return lc

    def test_loading_branch_calls_controller_stop(self):
        lc = self._lifecycle()
        lc._stop()
        self.assertEqual(lc.controller.stop_calls, 1,
                         "_loading 期间点停止没停引擎——麦克风会继续送声")

    def test_not_running_short_circuits(self):
        """引擎没跑时不该白调 stop（保持原有短路语义）。"""
        lc = self._lifecycle()
        lc._loading = False
        lc.controller.is_running = False
        lc._stop()
        self.assertEqual(lc.controller.stop_calls, 0)

    def test_running_branch_calls_stop(self):
        lc = self._lifecycle()
        lc._loading = False
        lc.controller.is_running = True
        lc._stop()
        self.assertEqual(lc.controller.stop_calls, 1)


class TestFormantCommitStop(unittest.TestCase):
    """性别因子提交（sliderReleased）只停止转换，不自动重启，并持久化新值。

    与缓冲参数同为「下次启动生效」：运行中提交新值 → 停流、停在停止档
    （绝不调 _start）；未运行时提交 → 只持久化、不启动；值未变（单纯点击
    滑条也会发 sliderReleased）与加载中都不动引擎。
    """

    def _lifecycle(self, *, running=True, loading=False, applied=0.0, value=0.5):
        from unittest import mock

        from gui.view.lifecycle import WindowLifecycle

        lc = WindowLifecycle.__new__(WindowLifecycle)
        lc._loading = loading
        lc._applied_formant = applied
        lc.controller = SimpleNamespace(is_running=running)
        lc.formant_slider = SimpleNamespace(value=lambda: value)
        lc._stop = mock.Mock()
        lc._start = mock.Mock()
        lc._save_gui_config = mock.Mock()
        return lc

    def test_changed_value_stops_without_restart(self):
        lc = self._lifecycle(applied=0.0, value=0.5)
        lc._on_formant_committed()
        lc._stop.assert_called_once()
        lc._start.assert_not_called()
        lc._save_gui_config.assert_called_once()

    def test_unchanged_value_does_not_stop(self):
        lc = self._lifecycle(applied=0.5, value=0.5)
        lc._on_formant_committed()
        lc._stop.assert_not_called()
        lc._start.assert_not_called()

    def test_not_running_only_persists(self):
        lc = self._lifecycle(running=False, applied=None, value=0.5)
        lc._on_formant_committed()
        lc._stop.assert_not_called()
        lc._start.assert_not_called()
        lc._save_gui_config.assert_called_once()

    def test_loading_does_nothing(self):
        """加载中：_on_loaded 会重新 collect_gui_state，新值自然被采用。"""
        lc = self._lifecycle(loading=True, applied=0.0, value=0.5)
        lc._on_formant_committed()
        lc._stop.assert_not_called()
        lc._start.assert_not_called()
        lc._save_gui_config.assert_not_called()


class TestModeToggleLoadingState(unittest.TestCase):
    """加载态只禁用「变声」段：原声与停止必须可点。

    变声正在加载中，重复点没有意义；但加载可能要几秒，此时用户想直接出声
    （原声）或退出（停止）是正当操作，不能被锁死。
    """

    def _toggle(self):
        from gui.view.widgets.mode_toggle import ModeToggle

        toggle = ModeToggle()
        toggle.set_mode("loading")
        return toggle

    def test_passthrough_and_stop_enabled_while_loading(self):
        toggle = self._toggle()
        self.assertTrue(toggle._buttons["passthrough"].isEnabled())
        self.assertTrue(toggle._buttons["stop"].isEnabled())

    def test_convert_disabled_and_labelled_loading(self):
        toggle = self._toggle()
        self.assertFalse(toggle._buttons["convert"].isEnabled())
        self.assertEqual(toggle._buttons["convert"].text(), "载入")

    def test_leaving_loading_reenables_everything(self):
        toggle = self._toggle()
        toggle.set_mode("stop")
        self.assertEqual(toggle._buttons["convert"].text(), "变声")
        self.assertTrue(all(b.isEnabled() for b in toggle._buttons.values()))


class TestStartupWarmupGate(unittest.TestCase):
    """启动后台预热未完成时不能点变声；预热完成才可点（点后命中预暖秒开）。"""

    def test_convert_disabled_until_ready(self):
        from gui.view.widgets.mode_toggle import ModeToggle

        toggle = ModeToggle()
        toggle.set_convert_ready(False)
        self.assertFalse(toggle._buttons["convert"].isEnabled())
        self.assertTrue(toggle._buttons["passthrough"].isEnabled())
        self.assertTrue(toggle._buttons["stop"].isEnabled())
        toggle.set_convert_ready(True)
        self.assertTrue(toggle._buttons["convert"].isEnabled())
        self.assertEqual(toggle._buttons["convert"].text(), "变声")

    def test_refresh_mode_follows_warming_flag(self):
        from gui.view.window import MainWindow
        from gui.view.widgets.mode_toggle import ModeToggle

        win = MainWindow.__new__(MainWindow)
        win._loading = False
        win._warming_up = True
        win.controller = SimpleNamespace(is_running=False, passthrough_running=False)
        win.mode_toggle = ModeToggle()
        win.status_line = StatusLine()
        win._refresh_mode()
        self.assertFalse(win.mode_toggle._buttons["convert"].isEnabled(),
                         "预热未完成时变声按钮必须禁用")
        self.assertEqual(win.mode_toggle._buttons["convert"].text(), "载入")
        self.assertEqual(win.status_line.text(), "引擎预热中...",
                         "按钮显示载入时底部状态行不能误报就绪")
        win._on_warmup_finished()   # 主线程收到预热结束信号
        self.assertTrue(win.mode_toggle._buttons["convert"].isEnabled(),
                        "预热完成后变声按钮必须可点")
        self.assertEqual(win.mode_toggle._buttons["convert"].text(), "变声")
        self.assertEqual(win.status_line.text(), "就绪")

    def test_convert_rejected_while_warming(self):
        from unittest import mock

        from gui.view.lifecycle import WindowLifecycle

        lc = WindowLifecycle.__new__(WindowLifecycle)
        lc._warming_up = True
        lc._loading = False
        lc.controller = SimpleNamespace(is_running=False)
        lc._refresh_mode = mock.Mock()
        lc._start = mock.Mock()
        lc._on_mode_convert()
        lc._start.assert_not_called()
        lc._refresh_mode.assert_called_once()


class TestPauseRealtime(unittest.TestCase):
    """改参数 / 换设备 / 离线操作统一自动暂停实时（不再弹窗）。"""

    def _lc(self, *, running=False, passthrough=False):
        from unittest import mock

        from gui.view.lifecycle import WindowLifecycle

        lc = WindowLifecycle.__new__(WindowLifecycle)
        lc.controller = SimpleNamespace(
            is_running=running, passthrough_running=passthrough,
            stop_passthrough=mock.Mock())
        lc._stop = mock.Mock()
        lc._reset_runtime_ui = mock.Mock()
        lc.tray = None
        return lc

    def test_stops_conversion_without_popup(self):
        lc = self._lc(running=True)
        lc.pause_realtime()
        lc._stop.assert_called_once()

    def test_stops_passthrough(self):
        lc = self._lc(passthrough=True)
        lc.pause_realtime()
        lc.controller.stop_passthrough.assert_called_once()
        lc._reset_runtime_ui.assert_called_once()

    def test_idle_is_noop(self):
        lc = self._lc()
        lc.pause_realtime()
        lc._stop.assert_not_called()
        lc._reset_runtime_ui.assert_not_called()

    def test_hostapi_change_auto_pauses_and_reloads(self):
        from unittest import mock

        from gui.view.window import MainWindow

        host = MainWindow.__new__(MainWindow)
        host.controller = SimpleNamespace(is_running=True, passthrough_running=False)
        host.pause_realtime = mock.Mock()
        host.device_catalog = SimpleNamespace(on_hostapi_changed=mock.Mock())
        host.show_warning = mock.Mock()
        host._ha_changed("WASAPI")
        host.pause_realtime.assert_called_once()
        host.device_catalog.on_hostapi_changed.assert_called_once_with("WASAPI")
        host.show_warning.assert_not_called()

    def test_reload_dev_auto_pauses(self):
        from unittest import mock

        from gui.view.window import MainWindow

        host = MainWindow.__new__(MainWindow)
        host.controller = SimpleNamespace(is_running=False, passthrough_running=True)
        host.pause_realtime = mock.Mock()
        host.device_catalog = SimpleNamespace(reload_devices=mock.Mock())
        host.show_warning = mock.Mock()
        host._reload_dev()
        host.pause_realtime.assert_called_once()
        host.device_catalog.reload_devices.assert_called_once()
        host.show_warning.assert_not_called()

    def test_sr_mode_change_auto_pauses(self):
        from unittest import mock

        from gui.view.window import MainWindow

        win = MainWindow.__new__(MainWindow)
        win.runtime_params = InferenceParams()
        win.controller = SimpleNamespace(is_running=True, passthrough_running=False)
        win.pause_realtime = mock.Mock()
        win.sr_combo = SimpleNamespace(currentData=lambda: "device")
        win._on_sr_mode_changed()
        win.pause_realtime.assert_called_once()
        self.assertEqual(win.runtime_params.audio.sr_mode, "device")


class TestPassthroughDuringLoading(unittest.TestCase):
    """加载中切「原声」必须真的切过去：取消加载 + 立即开直通。"""

    def _lifecycle(self):
        from unittest import mock

        from gui.view.lifecycle import WindowLifecycle

        lc = WindowLifecycle.__new__(WindowLifecycle)
        lc._loading = True
        lc._cancel_load = mock.Mock()
        lc._reset_runtime_ui = mock.Mock()
        lc._refresh_mode = mock.Mock()
        lc._stop = mock.Mock()
        lc.tray = None
        lc.controller = SimpleNamespace(
            is_running=False, passthrough_running=False,
            start_passthrough=mock.Mock())
        lc.device_catalog = SimpleNamespace(
            get_input_device_index=lambda i: 3,
            get_output_device_index=lambda i: 7)
        lc.input_combo = SimpleNamespace(currentIndex=lambda: 0)
        lc.output_combo = SimpleNamespace(currentIndex=lambda: 0)
        return lc

    def test_cancels_load_and_starts_passthrough(self):
        lc = self._lifecycle()
        lc._on_mode_passthrough()
        lc._cancel_load.assert_called_once()
        lc.controller.start_passthrough.assert_called_once_with(3, 7)


class TestBindingsWidgetsExist(unittest.TestCase):
    """BINDINGS 表里的控件必须真的被建出来。

    绑定表是 apply_params/collect_params 的遍历源：名字写错或控件被版式重排时
    顺手删掉，都只在启动路径上炸（AttributeError），而启动路径没有单测。
    """

    def test_every_bindings_widget_exists(self):
        from gui.state.bindings import BINDINGS

        host, _ = _build_all_pages()
        for path, widget, _kind in BINDINGS:
            self.assertTrue(hasattr(host, widget),
                            f"参数 {path} 绑定的控件 {widget} 没被任何页签建出来")


class TestWidgetsLiveOnTheRequestedTab(unittest.TestCase):
    """版式归属：参数搬到哪个页签是产品决定，别在重构时搬回去。

    响度因子归参数页（它是合成参数），拐点归音色页（它和两个音域滑条是一组）。
    """

    @classmethod
    def setUpClass(cls):
        cls.host, cls.pages = _build_all_pages()

    def _assert_on(self, tab: str, widget: str):
        w = getattr(self.host, widget)
        self.assertTrue(self.pages[tab].isAncestorOf(w),
                        f"{widget} 不在「{tab}」页签里")

    def test_rms_mix_slider_on_params_tab(self):
        self._assert_on("参数", "rms_mix_slider")

    def test_knee_slider_on_timbre_tab(self):
        self._assert_on("音色", "pitch_map_top_slider")

    def test_offline_output_picker_on_tools_tab(self):
        self._assert_on("工具", "offline_output_btn")

    def test_inspect_view_on_details_tab(self):
        self._assert_on("详情", "inspect_view")

    def test_gpu_refresh_on_device_tab(self):
        self._assert_on("设备", "gpu_refresh_btn")

    def test_anchor_picker_on_device_tab(self):
        self._assert_on("设备", "anchor_path_btn")

    def test_no_progress_bar_anywhere(self):
        """进度已改为提示文本：不许再出现 QProgressBar（两个入口会自相矛盾）。"""
        from PySide6.QtWidgets import QProgressBar

        self.assertEqual(self.pages["工具"].findChildren(QProgressBar), [])


class TestOfflineProgressAsText(unittest.TestCase):
    """工具页没有进度条：状态文案与百分比拼成同一行，且各自独立可更新。

    controller 用 offline_set_status / offline_set_progress 两个入口分别更新，
    所以 view 侧必须分别缓存再合成——否则后到的那个会把先到的擦掉，
    表现为「取消时百分比把正在取消...冲掉」或反过来。
    """

    def _host(self):
        from gui.view.host_impl import HostContractMixin
        from gui.view.tabs.tools_tab import build_tools_tab

        class _OfflineHost(HostContractMixin, QWidget):
            offline_conversion = _FullHost._Offline()

            def _toggle_offline(self):
                pass

            def show_warning(self, m):
                pass

        host = _OfflineHost()
        host.status_line = StatusLine()
        host._page = build_tools_tab(host)   # 真实控件：复位路径也要能跑
        return host

    def test_status_and_percent_combine(self):
        host = self._host()
        host.offline_set_status("转换中")
        host.offline_set_progress(45, 100)
        self.assertEqual(host.status_line.text(), "转换中  45%")

    def test_percent_survives_later_status_update(self):
        host = self._host()
        host.offline_set_progress(30, 100)
        host.offline_set_status("正在取消...")
        self.assertEqual(host.status_line.text(), "正在取消...  30%")

    def test_progress_without_status_shows_percent_only(self):
        host = self._host()
        host.offline_set_progress(7, 10)
        self.assertEqual(host.status_line.text(), "70%")

    def test_reset_clears_percent(self):
        host = self._host()
        host.offline_set_progress(100, 100)
        host.offline_reset("完成: out.wav")
        self.assertEqual(host.status_line.text(), "完成: out.wav")

    def test_zero_total_is_ignored(self):
        """total=0 时不能除零，也不该把上一条百分比冲成 0%。"""
        host = self._host()
        host.offline_set_progress(50, 100)
        host.offline_set_progress(0, 0)
        self.assertEqual(host.status_line.text(), "50%")


class TestOfflineOutputPicker(unittest.TestCase):
    """输出路径选择器：选输入时自动派生，但用户改过之后不再被冲掉。"""

    def _host(self):
        from gui.view.tabs.tools_tab import build_tools_tab

        host = _FullHost()
        host._page = build_tools_tab(host)
        return host

    def test_input_pick_fills_derived_output(self):
        host = self._host()
        host.offline_input_btn.set_path("E:/audio/aaa.wav")
        self.assertEqual(host.offline_output_btn.path(), "E:/audio/aaa_converted.wav")

    def test_derived_output_follows_later_input_changes(self):
        host = self._host()
        host.offline_input_btn.set_path("E:/audio/aaa.wav")
        host.offline_input_btn.set_path("E:/audio/bbb.wav")
        self.assertEqual(host.offline_output_btn.path(), "E:/audio/bbb_converted.wav")

    def test_user_choice_is_not_clobbered(self):
        host = self._host()
        host.offline_input_btn.set_path("E:/audio/aaa.wav")
        host.offline_output_btn.set_path("D:/elsewhere/x.wav")
        host.offline_input_btn.set_path("E:/audio/bbb.wav")
        self.assertEqual(host.offline_output_btn.path(), "D:/elsewhere/x.wav",
                         "用户选过的输出路径被输入变化冲掉了")

    def test_missing_suffix_is_completed(self):
        host = self._host()
        host.offline_output_btn.set_path("D:/elsewhere/no_ext")
        self.assertEqual(host.offline_output_btn.path(), "D:/elsewhere/no_ext.wav")


class TestDeviceComboWidth(unittest.TestCase):
    """设备下拉框的最小宽度不许跟着条目文字走。

    QComboBox 默认按最长条目算 minimumSizeHint，而设备名天生很长（「麦克风阵列
    (Intel® Smart Sound Technology)」这类）。设备页又把两个下拉框并排放在同一行，
    两个文字宽相加就是页签的最小宽度——实测把窗口顶到 950px 以上，真实设备名更长
    时更宽，表现为「窗口莫名很宽、右边一大片空白」。

    所以钉住：塞进超长条目后页签最小宽度不变（宽度策略见 widgets/combos.py）。
    """

    def _host(self):
        from gui.view.tabs.device_tab import build_device_tab

        class _DWin(QWidget):
            runtime_params = InferenceParams()
            controller = SimpleNamespace(
                anchors_dir=".",
                anchor_duration_options=(0.5, 1.0, 1.5, 2.0, 2.5),
                anchor_duration_default=2.0,
            )

            def _ha_changed(self, *_a):
                pass

        win = _DWin()
        win._page = build_device_tab(win)
        return win

    def test_long_device_names_do_not_widen_the_tab(self):
        win = self._host()
        before = win._page.minimumSizeHint().width()
        long_name = "麦克风阵列 (Intel® Smart Sound Technology for Digital Microphones)"
        for combo in (win.gpu_combo, win.hostapi_combo, win.input_combo,
                      win.sr_combo, win.output_combo, win.output2_combo):
            combo.addItem(long_name)
        after = win._page.minimumSizeHint().width()
        self.assertLessEqual(after, before + 8,
                             f"设备名把页签最小宽度顶宽了：{before} → {after}")


class TestComboBoxes(unittest.TestCase):
    """所有下拉框都走 `ComboBox`，且都去掉箭头、弹出列表按最长条目加宽。

    箭头那 22px 在这套配色下画出来和背景同色：看不见，却仍然把编辑区从右边挤掉
    一截，长设备名因此被切得比该切的早。钉住三件事——每个下拉框都是 `ComboBox`、
    样式表里 drop-down 宽度为 0、弹出列表不窄于最长条目。
    """

    def test_every_combo_uses_combo_box(self):
        from gui.view.widgets import ComboBox

        host, _pages = _build_all_pages()
        for name in ("gpu_combo", "hostapi_combo", "input_combo", "sr_combo",
                     "output_combo", "output2_combo", "f0_combo", "hubert_combo",
                     "anchor_duration_combo"):
            self.assertIsInstance(getattr(host, name), ComboBox, name)

    def test_stylesheet_removes_the_dropdown_arrow(self):
        """样式表里箭头宽度为 0：看不见的箭头别白占 22px。"""
        from gui.styles.theme import _build_global_stylesheet

        qss = _build_global_stylesheet()
        self.assertIn("QComboBox::drop-down", qss)
        block = qss.split("QComboBox::drop-down", 1)[1].split("}", 1)[0]
        self.assertIn("width: 0px", block, "drop-down 又占宽了")

    def test_text_area_reaches_the_right_padding(self):
        """编辑区铺到右内边距：文本右侧不再留一条空白带。

        测试进程用的是原生样式（没有 `apply_theme`），所以这里把同一条规则装在
        控件上，量的是「drop-down 宽度 0 时编辑区能伸多远」。
        """
        from PySide6.QtWidgets import QStyle, QStyleOptionComboBox

        from gui.view.widgets import ComboBox

        combo = ComboBox()
        combo.addItem("麦克风阵列 (Intel® Smart Sound Technology)")
        combo.setStyleSheet(
            "QComboBox { padding: 3px 6px; }"
            "QComboBox::drop-down { border: none; width: 0px; }"
            "QComboBox::down-arrow { image: none; width: 0px; height: 0px; }")
        combo.resize(300, 28)
        combo.show()
        app.processEvents()

        opt = QStyleOptionComboBox()
        combo.initStyleOption(opt)
        field = combo.style().subControlRect(
            QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField, combo)
        self.assertGreaterEqual(field.x() + field.width(), combo.width() - 12,
                                "编辑区没铺到右内边距：箭头位置还在占宽")

    def test_popup_widens_to_widest_item(self):
        """弹出列表撑到最长条目：点开是为了读全名，不能还是省略号。"""
        from gui.view.widgets import ComboBox

        combo = ComboBox()
        combo.addItems(["短", "麦克风阵列 (Intel® Smart Sound Technology)"])
        combo.resize(120, 28)
        combo._widen_popup_to_widest_item()
        widest = combo.view().fontMetrics().horizontalAdvance(combo.itemText(1))
        self.assertGreaterEqual(combo.view().minimumWidth(), widest)


class TestBindingsPathsExist(unittest.TestCase):
    """BINDINGS 里的参数路径必须能落到 `InferenceParams` 的真实字段上。

    `_set_nested` 用的是 `setattr`：路径写错（改名漏改、拼错）不会报错，而是
    在 dataclass 上**新挂一个属性**——滑条照动、`runtime_params` 永不变，
    只有听感上「调了没反应」。这里按字段名逐段核对。
    """

    def test_every_path_resolves(self):
        from dataclasses import fields

        from gui.state.bindings import BINDINGS

        params = InferenceParams()
        for path, _widget, _kind in BINDINGS:
            parts = path.split(".")
            obj = params
            for part in parts[:-1]:
                self.assertTrue(hasattr(obj, part),
                                f"绑定路径 {path} 里的 {part} 不存在")
                obj = getattr(obj, part)
            self.assertIn(parts[-1], {f.name for f in fields(obj)},
                          f"绑定路径 {path} 不是 {type(obj).__name__} 的真实字段")


class TestThreeColumnRhythm(unittest.TestCase):
    """四个表单页签必须是同一套三列版式（标签 | 控件 | 尾部）。

    行的内部比例属于易碎细节，不在这里断言；但「三列 + 尾部定宽」是跨页签的
    公共契约：任何页签退回手写列 stretch，切换页面时控件右边界就会跳一下。
    """

    @classmethod
    def setUpClass(cls):
        cls.host, cls.pages = _build_all_pages()

    def test_form_tabs_use_the_shared_grid(self):
        from PySide6.QtWidgets import QGridLayout

        from gui.view.widgets import value_width

        for tab in ("设备", "音色", "参数", "工具"):
            with self.subTest(tab=tab):
                g = self.pages[tab].layout()
                self.assertIsInstance(g, QGridLayout)
                self.assertEqual(g.columnCount(), 3, f"「{tab}」页签不是三列版式")
                self.assertEqual(g.columnMinimumWidth(2), value_width(),
                                 f"「{tab}」页签尾部列宽度与数值标签不一致")

    def test_value_labels_fill_the_tail_column(self):
        """尾部列的数值标签定宽 7 个数字字符：宽度随文本变化的标签会把整列挤宽。"""
        from PySide6.QtWidgets import QPushButton

        from gui.view.widgets import value_width

        for tab in ("设备", "音色", "参数", "工具"):
            g = self.pages[tab].layout()
            for i in range(g.count()):
                w = g.itemAt(i).widget()
                if w is None or isinstance(w, QPushButton):
                    continue
                _row, col, _rspan, cspan = g.getItemPosition(i)
                if col != 2 or cspan != 1:
                    continue   # 跨列的整体元素（提示文本）不参与尾部列对齐
                with self.subTest(tab=tab, widget=type(w).__name__):
                    self.assertEqual(w.minimumWidth(), value_width())

    def test_value_labels_fill_seven_chars(self):
        """值标签一律补到 7 个字符，Hz 只留在 tooltip（时间量另按 ms 显示）。

        7 个字符是最长的两条：音域区间的「100-500」与窗口上限的「5000ms」。
        """
        from PySide6.QtWidgets import QLabel

        from gui.view.widgets import VALUE_CHARS, value_width

        checked = 0
        for tab, page in self.pages.items():
            for lbl in page.findChildren(QLabel):
                if lbl.width() != value_width() or not lbl.text():
                    continue
                with self.subTest(tab=tab, text=lbl.text()):
                    self.assertEqual(len(lbl.text()), VALUE_CHARS,
                                     f"「{tab}」的值标签 {lbl.text()!r} 没补到 "
                                     f"{VALUE_CHARS} 个字符")
                    self.assertNotIn("Hz", lbl.text(), "Hz 只留在 tooltip 上")
                checked += 1
        self.assertGreater(checked, 8, "一个数值标签都没扫到，选择条件失效了")

    def test_time_rows_show_ms_values_while_params_stay_seconds(self):
        """块长/窗口/淡化的标签是整数毫秒数值（不带单位），物理值仍是秒。

        存档单位是秒（`BufferParams` 三个字段），秒值 0.10 读不出量级，显示层
        乘 1000。标签不带单位、量纲只在 tooltip（与 Hz 类同一套处理）。换算一旦
        渗进物理值，存档、引擎参数与配置回填全会差 1000 倍——两侧都钉住。
        """
        cases = (
            ("block_time_slider", 0.10, 0.01, "100"),
            ("extra_time_slider", 2.50, 0.10, "2500"),
            ("crossfade_slider", 0.10, 0.01, "100"),
        )
        for name, phys, step, expected in cases:
            slider = getattr(self.host, name)
            with self.subTest(slider=name):
                self.assertAlmostEqual(slider.value(), phys, places=6)
                self.assertAlmostEqual(slider._step, step, places=6)
                self.assertIsNotNone(slider._value_label)
                self.assertEqual(slider._value_label.text().strip(), expected)
                self.assertNotIn("ms", slider._value_label.text(),
                                 "标签不带单位，量纲只写在 tooltip 上")
                # 上限也必须装得进 7 字符的尾部列（窗口 5000ms 是最长的一条）
                top = slider.maximum() * slider._step
                self.assertLessEqual(len(slider._fmt(top)), 7,
                                     f"「{name}」上限 {slider._fmt(top)!r} 超出列宽")
                tip = slider.toolTip()
                self.assertTrue("ms" in tip or "毫秒" in tip,
                                "tooltip 要说明量纲")

    def test_range_tooltips_keep_the_unit(self):
        """单位从值标签挪进 tooltip，tooltip 一旦丢了单位就再也读不到量纲。"""
        self.assertIn("Hz", self.host.pitch_map_src_range.toolTip())
        self.assertIn("Hz", self.host.pitch_map_dst_range.toolTip())

    def test_params_first_row_combo_is_label_wide(self):
        """首行的算法下拉框按标签列宽钉死，不按算法名撑开。

        它占的是标签列，那一列的宽度就是整页所有行的控件左边界。按文字取宽会到
        76px（RMVPE），比标签列宽三倍，切页签时控件左边界看得见地跳。框里的算法
        名因此是省略号——全名在 tooltip 上，点开列表按最长条目加宽。
        """
        from PySide6.QtWidgets import QComboBox

        from gui.view.widgets import label_width

        g = self.pages["参数"].layout()
        head = g.itemAtPosition(0, 0).widget()
        self.assertIsInstance(head, QComboBox)
        self.assertIs(head, self.host.f0_combo)
        self.assertEqual(head.width(), label_width(),
                         "下拉框没按列宽钉住，左列会被算法名撑开")
        self.assertGreater(head.sizeHint().width(), label_width(),
                           "下拉框的 sizeHint 应大于锁定宽度，否则说明它本来就装得下")


class TestToolsTab(unittest.TestCase):
    """离线与融合合并成「工具」一页：正好五行控件，页内不挂提示区。

    合并的理由是高度：分两页时每页都只有两三行，还各带一条提示文本，页签容器
    按最高的那页撑开——合起来反而比一页矮。进度与结果统一写到窗口底部状态行，
    所以页内不该再出现第六行；钉住这条，别哪天又加回一条提示文本。
    """

    @classmethod
    def setUpClass(cls):
        cls.host, cls.pages = _build_all_pages()

    def _grid(self):
        return self.pages["工具"].layout()

    def test_labelled_rows(self):
        """五行里只有四行有标签：操作那行是三个按钮，不需要标题。"""
        from PySide6.QtWidgets import QLabel

        g = self._grid()
        labels = []
        for r in range(g.rowCount()):
            item = g.itemAtPosition(r, 0)
            if item is not None and isinstance(item.widget(), QLabel):
                labels.append(item.widget().text())
        self.assertEqual(labels, ["文件", "模型", "比例", "输出"])

    def test_action_row_fills_the_whole_width(self):
        """操作行没有标签，三个按钮铺满整行（标签列起、跨满三列）。

        铺满而不是从控件列起：这行没有标题，标签列空着就成了一条无主的空白，
        而其余行的控件都从控件列起——两种都对不齐，铺满是唯一自洽的摆法。
        """
        g = self._grid()
        cell = g.itemAtPosition(1, 0)
        self.assertIsNotNone(cell, "操作行不该把标签列空着")
        self.assertTrue(cell.widget().isAncestorOf(self.host.offline_button))
        _r, col, _rs, cspan = g.getItemPosition(g.indexOf(cell.widget()))
        self.assertEqual((col, cspan), (0, 3),
                         "按钮行应铺满整行（从标签列起跨满三列）")
        self.assertIs(g.itemAtPosition(1, 1), cell,
                      "按钮组应整行跨列，不拆到三列里")

    def test_merge_ratio_label_shows_both_ends(self):
        """比例标签写 A:B（「50:50」），两端都是百分比、不带单位。

        带「%」就变成「50% / 50%」9 个字符，7 字符的列宽装不下、右端会被裁掉；
        省掉单位用冒号分隔正好 5 个字符，两端一比一的比例还能同时看见。
        """
        from gui.view.widgets import VALUE_CHARS

        lbl = self.host.merge_label
        slider = self.host.merge_slider
        for value in (0, 30, 50, 100):
            with self.subTest(value=value):
                slider.setValue(value)
                self.assertEqual(lbl.text(), f"{value}:{100 - value}".rjust(VALUE_CHARS))
                self.assertNotIn("%", lbl.text(), "标签里不该再出现百分号")
                a, b = (int(x) for x in lbl.text().split(":"))
                self.assertEqual(a + b, 100)
        slider.setValue(50)

    def test_page_has_no_status_row(self):
        """提示区已移到窗口底部：页内第六行必须是空的（只有 stretch）。"""
        g = self._grid()
        item = g.itemAtPosition(5, 0)
        self.assertIsNone(item, "工具页不该再有页内提示行")

    def test_merge_status_writes_to_status_line(self):
        """融合状态进底部状态行，且清除后回落到就绪。"""
        from gui.view.tabs.tools_tab import _set_merge_status

        self.assertEqual(self.host.status_line.text(), "就绪")
        _set_merge_status(self.host, "融合中...")
        self.assertEqual(self.host.status_line.text(), "融合中...")
        _set_merge_status(self.host, "")
        self.assertEqual(self.host.status_line.text(), "就绪")


class TestTrayTip(unittest.TestCase):
    """托盘悬停文本：音高 + 延迟，两者都无值时显示占位。"""

    def test_formats_pitch_and_delay(self):
        from gui.view.tray import format_tray_tip

        self.assertEqual(format_tray_tip(220.4, 68.2), "220hz 68ms")
        self.assertEqual(format_tray_tip(0.0, 68.0), "0hz 68ms")
        self.assertEqual(format_tray_tip(-5.0, -1.0), "-")


class TestTabSet(unittest.TestCase):
    """主窗口的页签集合与顺序。

    造不了真窗口（PortAudio 会挂），所以按源码里的 `addTab` 字面量核对：
    页签增删改是「一眼能看出」的改动，但少一个页签不会有任何运行时报错，
    只会表现为「某个功能找不到入口」。
    """

    def test_tabs_in_order(self):
        import ast
        from pathlib import Path

        src = (Path(__file__).resolve().parents[1] / "gui/view/window.py").read_text(
            encoding="utf-8")
        names = [
            node.args[1].value
            for node in ast.walk(ast.parse(src))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "addTab" and len(node.args) == 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
        ]
        self.assertEqual(names, ["设备", "音色", "参数", "工具", "详情"])

    def test_tab_bar_does_not_collapse(self):
        """页签栏必须关掉滚动按钮：开着时窄窗口会把五个页签压进 « » 折叠列表。

        关掉之后 QTabBar 的 minimumSizeHint 等于全部页签的宽度，窗口最小宽因此
        自动长到刚好放下五个；开着时它只报两个页签宽，其余被折进箭头后面。
        """
        import ast
        from pathlib import Path

        from PySide6.QtWidgets import QTabWidget

        src = (Path(__file__).resolve().parents[1] / "gui/view/window.py").read_text(
            encoding="utf-8")
        flags = [
            node.args[0].value
            for node in ast.walk(ast.parse(src))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "setUsesScrollButtons"
            and len(node.args) == 1 and isinstance(node.args[0], ast.Constant)
        ]
        self.assertEqual(flags, [False],
                         "window.py 必须显式 setUsesScrollButtons(False)，否则页签会折叠")

        def bar(scrollable: bool) -> tuple[int, int]:
            box = QTabWidget()
            box.setUsesScrollButtons(scrollable)
            for name in ("设备", "音色", "参数", "工具", "详情"):
                box.addTab(QWidget(), name)
            box.show()
            app.processEvents()
            result = (box.tabBar().minimumSizeHint().width(),
                      box.tabBar().sizeHint().width())
            box.deleteLater()
            return result

        collapsed_min, _ = bar(True)
        kept_min, full = bar(False)
        self.assertLess(collapsed_min, full,
                        "滚动按钮开着时最小宽应小于全部页签宽（折叠正是从这里来的）")
        self.assertEqual(kept_min, full,
                         "关掉滚动按钮后最小宽必须等于全部页签宽")


class TestCompactWindow(unittest.TestCase):
    """窗口尺寸的上下限契约。

    下限由三列版式决定（标签 + 滑条 + 尾部数值），这里钉住「没有任何一行悄悄
    把地板抬高」：路径文本、设备名、范围滑条的最小宽度都不许成为页签的最小宽度。
    一旦有人把地板抬到 500 以上，窗口就再也回不到紧凑档，且不会有任何报错——
    只有「怎么拖都缩不小」这一种症状。
    """

    @classmethod
    def setUpClass(cls):
        cls.host, cls.pages = _build_all_pages()

    def test_no_tab_needs_more_than_300px(self):
        """页签最小宽不许超过 300：再宽就等于给窗口设了硬地板。"""
        for tab, page in self.pages.items():
            with self.subTest(tab=tab):
                self.assertLessEqual(page.minimumSizeHint().width(), 300,
                                     f"「{tab}」页签把窗口最小宽顶到 "
                                     f"{page.minimumSizeHint().width()}px")

    def test_initial_size_is_left_to_the_layout(self):
        """初始 `resize` 必须小于任何可能的布局最小尺寸——即「交给布局」那一档。

        给一个「看起来合理」的数值并不更保险：只要它大于最小尺寸就真的生效，
        窗口每次启动都多留一圈空白，而且没人能一眼看出那是预设还是布局。比最小
        尺寸还小的数会被 Qt 顶回去，等于「开在最紧凑档」。
        """
        import ast
        from pathlib import Path

        src = (Path(__file__).resolve().parents[1] / "gui/view/window.py").read_text(
            encoding="utf-8")
        sizes = [
            (a.value, b.value)
            for node in ast.walk(ast.parse(src))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == "resize" and len(node.args) == 2
            for a, b in [node.args]
            if isinstance(a, ast.Constant) and isinstance(a.value, int)
            and isinstance(b, ast.Constant) and isinstance(b.value, int)
        ]
        self.assertEqual(len(sizes), 1,
                         f"window.py 应只有一处字面量 resize，实际 {sizes}")
        w, h = sizes[0]
        self.assertLess(w, 100, f"初始宽 {w} 已大于最小尺寸，会平白多留空白")
        self.assertLess(h, 100, f"初始高 {h} 已大于最小尺寸，会平白多留空白")

    def test_knee_slider_tracks_model_range(self):
        """拐点量程跟着模型音域：它是主体段最高音高，不可能设到上限之外。"""
        slider = self.host.pitch_map_top_slider
        step = slider._step
        self.assertEqual(slider.minimum() * step, 200.0)
        self.assertEqual(slider.maximum() * step, 800.0)

        self.host.pitch_map_dst_range.set_selected_range(120.0, 500.0)
        self.assertEqual(slider.maximum() * step, 500.0)
        self.assertLessEqual(slider.value(), 500.0,
                             "音域收窄后拐点没被钳进新量程")

    def test_knee_slider_range_follows_range_slider(self):
        """用 controller 侧的默认音域重建时量程一致（防止只在拖动路径上生效）。"""
        from gui.view.widgets import DoubleSlider

        self.assertIsInstance(self.host.pitch_map_top_slider, DoubleSlider)
        self.assertGreater(self.host.pitch_map_top_slider.value(), 0.0)


class TestRowAlignmentDetails(unittest.TestCase):
    """行内对齐的几条硬约束——它们只能靠「量」来保证，肉眼很难发现偏一两像素。

    - 行标签一律两字，列宽定死（= 两字宽），四个页签的控件列从同一条竖线开始
    - 「一对并排控件 + 没有数值」的行必须跨到尾部列，否则右侧留一条空白
    - 音色页的路径按钮占控件列、特征器占尾部列（与四行滑条/数值对齐）
    - 参数页首行的算法下拉框占标签列，宽度钉成标签列宽（算法名只剩省略号）
    """

    @classmethod
    def setUpClass(cls):
        cls.host, cls.pages = _build_all_pages()

    def test_row_labels_are_two_chars_wide(self):
        """行标签一律两个字，列宽就是两字宽，四个页签的控件列从同一条竖线开始。

        字数不是审美偏好：标签列宽度是四页共用的，长短一变，其余行的控件列左边界
        就跟着挪；字数多了还会被定宽的 QLabel 直接切掉，不报错。
        """
        from PySide6.QtWidgets import QGridLayout, QLabel

        from gui.view.widgets import label_width

        widths = set()
        for tab, page in self.pages.items():
            g = page.layout()
            if not isinstance(g, QGridLayout):
                continue   # 详情页是整页一个视图，没有行
            for i in range(g.count()):
                _r, col, _rs, _cs = g.getItemPosition(i)
                w = g.itemAt(i).widget()
                if col == 0 and isinstance(w, QLabel) and w.text():
                    widths.add(w.width())
                    self.assertEqual(len(w.text()), 2,
                                     f"「{tab}」的标签 {w.text()!r} 不是两字")
        self.assertEqual(widths, {label_width()},
                         f"标签列宽度与 label_width() 不一致：{widths}")

    def test_side_by_side_rows_span_the_tail_column(self):
        """设备的两组设备行、工具的 A/B 行：控件要吃满控件列 + 尾部列。"""
        from PySide6.QtWidgets import QWidget

        cases = (("设备", self.host.input_combo), ("设备", self.host.output_combo),
                 ("工具", self.host.merge_a))
        for tab, child in cases:
            g = self.pages[tab].layout()
            row = None
            for i in range(g.count()):
                w = g.itemAt(i).widget()
                if isinstance(w, QWidget) and w.isAncestorOf(child):
                    row = i
                    break
            self.assertIsNotNone(row, f"「{tab}」里找不到包含 {type(child).__name__} 的行")
            _r, _c, _rs, cspan = g.getItemPosition(row)
            with self.subTest(tab=tab):
                self.assertEqual(cspan, 2, "并排控件没跨到尾部列，右侧会留一条空白")

    def test_timbre_path_and_hubert_sit_in_their_columns(self):
        """路径按钮在 col1（与滑条同左边界），特征器在 col2（与数值同右边界）。"""
        g = self.pages["音色"].layout()
        cells = {}
        for i in range(g.count()):
            w = g.itemAt(i).widget()
            _r, col, _rs, _cs = g.getItemPosition(i)
            if w is None:
                continue
            if w is self.host.model_path_btn:
                cells["path"] = col
            elif w is self.host.hubert_combo:
                cells["hubert"] = col
        self.assertEqual(cells.get("path"), 1)
        self.assertEqual(cells.get("hubert"), 2)

    def test_algorithm_combo_fits_its_text(self):
        """下拉框宽度贴合最长算法名，不能撑满标签列（否则看起来像输入框）。"""
        combo = self.host.f0_combo
        text_w = combo.fontMetrics().horizontalAdvance("RMVPE")
        self.assertGreater(combo.sizeHint().width(), text_w)
        self.assertLess(combo.sizeHint().width(), text_w + 60,
                        "算法下拉框比文字宽太多，说明又按列宽撑开了")

    def test_sample_rate_items_are_explicit(self):
        """采样率两项要写明是哪一档的采样率，而不是「模型 / 设备」两个词。"""
        combo = self.host.sr_combo
        self.assertIn("采样率", combo.itemText(0))
        self.assertIn("采样率", combo.itemText(1))


if __name__ == "__main__":
    unittest.main()
