"""推理 GUI 主窗口 — View 层：窗口装配 + 信号绑定。

GUI 分层后职责划分：
- 本文件：UI 构建（tabs/控制栏）、参数控件信号绑定、UI 状态更新（按钮文案/标签）、
  委托业务逻辑给 InferController
- lifecycle.py：生命周期（配置持久化、预热、启动/停止、托盘退出、关闭行为）

业务逻辑（参数应用、引擎控制、错误处理）由 InferController 承担。
"""
import logging
import sys
from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from gui.controller.device_controller import DeviceCatalog
from gui.controller.engine_controller import InferController
from gui.controller.offline_controller import OfflineConversion
from gui.controller.tool_controller import ModelToolController
from gui.state.bindings import (
    apply_params,
    collect_params,
    f0_active_threshold,
    f0_store_threshold,
    f0_threshold_tooltip,
)
from gui.styles import Layout
from gui.view.host_impl import HostContractMixin
from gui.view.lifecycle import WindowLifecycle
from gui.view.tabs.details_tab import build_details_tab
from gui.view.tabs.device_tab import build_device_tab
from gui.view.tabs.params_tab import build_params_tab
from gui.view.tabs.timbre_tab import build_timbre_tab
from gui.view.tabs.tools_tab import build_tools_tab
from gui.view.widgets import ModeToggle, StatusLine

if TYPE_CHECKING:
    # 类型注解用的 rvc 类型：仅 TYPE_CHECKING，本文件运行时不 import。
    # 但「view 层不依赖 rvc」只对本文件直接 import 成立——gui.state.bindings
    # 在模块级 import 了 rvc.core.config（轻量，不拉 torch），
    # tests/test_layering.py 的 AST 检查看不到这条传递依赖，别把它当强保证。
    from rvc.core.config import InferenceParams

logger = logging.getLogger(__name__)

# 遥测（延迟/音高/错误计数）刷新周期，毫秒。
# 数据真正的更新频率是块率（block_time 越短刷新越快）；这里取 50ms 只是为了让
# 「看到新值」的滞后小于人眼可辨阈值，代价是一次读缓存 + 可能一次 setText。
# 之所以能这么密，是因为数值已由音频线程算成 Python float，GUI 侧不触发
# 任何 GPU 同步。
_TELEMETRY_INTERVAL_MS = 50

# 修改后需重启实时流才生效的绑定路径：变更时自动暂停实时（不弹窗），
# 新值下次点「变声」生效。热生效参数（pitch_map / F0 阈值 / rms_mix /
# f0.method）不在此列，运行中照常实时生效。
_RESTART_PARAM_PATHS = frozenset({
    "audio.sr_mode",
    "audio.input_device",
    "audio.output_device",
    "audio.output2_device",
    "model_path",
    "hubert",
    "anchor_path",
    "anchor_duration",
})


class MainWindow(WindowLifecycle, HostContractMixin, QMainWindow):
    """推理主窗口 — 实现 View 宿主契约 `gui.view.contracts.InferWindowHost`。

    装配顺序：UI 构建（含各 tab 控件挂载）→ 信号绑定 → 管理器初始化 →
    配置加载 → 托盘。生命周期行为在 `WindowLifecycle` 混入中。
    """

    # 音频回调线程产生的运行时错误通过此信号转发到主线程（禁止回调线程操作 Qt）
    runtime_error = Signal(str)
    # 引擎预热线程探测到的显卡列表 → 主线程回填「显卡」下拉框
    gpu_list_ready = Signal(list)
    # 预热线程的初始化失败 → 主线程弹错误框（后台线程不能直接操作 Qt，
    # 也不能用无 context 的 QTimer.singleShot——非 Qt 线程上定时器回调永不执行）
    warmup_error = Signal(str)
    # 后台预热（含预加载模型与图捕获）结束 → 主线程解除变声档禁用
    warmup_finished = Signal()

    # 后台预热是否尚未完成：为 True 时禁点「变声」，就绪后点击即可秒开。
    # 类级缺省供 MainWindow.__new__ 测试桩使用。
    _warming_up: bool = False

    def __init__(self):
        super().__init__()
        self.setWindowTitle("v26.12.28")
        # 初始尺寸交给布局：给一个小于最小尺寸的数，Qt 会把它顶到最小尺寸，
        # 于是窗口开在最紧凑的一档（离屏实测 290×252）。宽度地板是页签栏——
        # 五个页签关掉滚动按钮后要 270px，比任何一页的内容都宽（见 _build_ui）。
        # 写死一个「看起来合理」的数值反而会平白多留一圈空白——那个数值一旦
        # 大于最小尺寸就生效，而最小尺寸本来就已经是能用的下限。
        # 想要更大的画面用户自己拉：所有控件都允许压缩，拉宽只会让滑条行程变长。
        self.resize(40, 30)
        self.controller = InferController(on_runtime_error=self._on_runtime_error)
        self.runtime_params = self.controller.runtime_params
        self.runtime_error.connect(self._handle_runtime_error)
        self.warmup_error.connect(self.show_error)
        self.warmup_finished.connect(self._on_warmup_finished)
        self.gpu_list_ready.connect(self._populate_gpu_combo)
        self._warming_up = True
        self._loading = False
        self._lt = None
        # 当前运行中引擎已生效的 formant 值（_on_loaded 成功启动后记录）。
        # 滑条提交时与它比对：值没变不停流（单纯点击滑条也会发 sliderReleased）。
        self._applied_formant = None
        # 遥测定时器。音高/延迟都由音频线程算好成 Python 数值
        # （见 VoiceEngine.input_pitch），GUI 只读缓存并交给状态行；
        # 文本未变不重绘的判重在 StatusLine 内部做。
        # 周期取值见 _TELEMETRY_INTERVAL_MS。
        self._timer = QTimer()
        self._timer.setInterval(_TELEMETRY_INTERVAL_MS)
        self._timer.timeout.connect(self._update_timer)
        # 管理器先于 UI 创建：tools_tab 构建时会连接 offline_conversion 的信号
        self.offline_conversion = OfflineConversion(self)
        self._build_ui()
        self._connect_all_param_signals()

        # 初始化管理器
        self.device_catalog = DeviceCatalog(self)
        self.model_tools = ModelToolController()
        self.tool_runner = None
        self.tool_queue = []

        # 同步加载设备（PortAudio ~170ms 在窗口出现前完成）：
        # 先填下拉框再载入配置，_load_gui_config 的 COMBO 回填才能直接命中
        self.device_catalog.refresh_devices()
        self._load_gui_config()
        # 初始三档按钮 UI（停止档）
        self._refresh_mode()
        # device_catalog 就绪后再连接刷新按钮信号
        self.refresh_btn.clicked.connect(self._reload_dev)
        self.gpu_refresh_btn.clicked.connect(self._reload_gpus)
        # 窗口事件循环启动后立即后台预热引擎（torch 加载 ~1.7s，后台线程不抢主线程；
        # 预热越早完成，点「开始」越不容易撞上预热）
        QTimer.singleShot(0, self._warmup_engine)

        # 系统托盘：关闭=最小化到托盘；托盘不可用时直接报错退出
        self.tray = None
        try:
            from gui.view.tray import SystemTray

            idle_icon, active_icon, pass_icon = self.controller.tray_icon_paths
            self.tray = SystemTray(self, on_quit=self._tray_quit,
                                    icon_idle=idle_icon, icon_active=active_icon,
                                    icon_passthrough=pass_icon)
            # 按实际运行状态刷新一次三态图标（初始为停止档红色）
            self.tray.update_status()
        except Exception as e:
            QMessageBox.critical(self, "错误", f"托盘初始化失败：{e}\n程序将退出。")
            sys.exit(1)

    # ── UI 辅助方法 ──

    def show_warning(self, message: str) -> None:
        QMessageBox.warning(self, "提示", message)

    def show_error(self, message: str) -> None:
        QMessageBox.critical(self, "错误", message)

    # ── 窗口装配 ──

    def _build_ui(self):
        cw = QWidget()
        self.setCentralWidget(cw)
        root = QVBoxLayout(cw)
        root.setSpacing(6)
        root.setContentsMargins(8, 8, 8, 8)

        tabs = QTabWidget()
        # 页签栏不折叠：默认允许 Qt 把五个页签压缩成 « » 滚动列表，于是窗口一窄
        # 就只剩两三个页签可见、其余藏在箭头后面。关掉之后 QTabBar 的
        # minimumSizeHint 等于全部页签的宽度，窗口最小宽自动长到刚好放下五个页签。
        # 代价是窗口不能再拉得比页签栏更窄——这正是要的，页签永远全部可见。
        tabs.setUsesScrollButtons(False)

        tabs.addTab(build_device_tab(self), "设备")
        tabs.addTab(build_timbre_tab(self), "音色")
        tabs.addTab(build_params_tab(self), "参数")
        tabs.addTab(build_tools_tab(self), "工具")
        tabs.addTab(build_details_tab(self), "详情")
        root.addWidget(tabs)

        # ── 底部控制栏 ──
        ctrl = QHBoxLayout()
        ctrl.setSpacing(Layout.SPACING_SMALL)

        # 左侧：三档运行态 toggle（原声/停止/变声，分段互斥单选）——
        # 控件只发 modeChanged，档位执行由 lifecycle 分发；UI 勾选态由
        # _refresh_mode 按实际流状态回写
        btn_group = QHBoxLayout()
        self.mode_toggle = ModeToggle()
        self.mode_toggle.modeChanged.connect(self._on_mode_changed)
        btn_group.addWidget(self.mode_toggle)

        # 右侧：统一状态行 —— 实时音高/延迟、离线进度、融合结果、加载态
        # 共用这一处（优先级见 gui/view/widgets/status.py）。用 stretch 吃满
        # 按钮右侧的剩余宽度，不再额外放 Expanding 空项：两者并存时谁分到
        # 多余空间取决于分配顺序，状态行会时宽时窄。
        # 宽度不参与窗口最小宽 —— 它是 `Ignored` 水平策略的 ElidedLabel，
        # 窄窗口下按中间省略号截断、全文进 tooltip；显式 setMinimumWidth
        # 会让窗口最小宽跟着文本走（一条长提示就能把它从 256px 顶到 412px）。
        self.status_line = StatusLine()
        btn_group.addWidget(self.status_line, 1)

        ctrl.addLayout(btn_group)
        root.addLayout(ctrl)

    # ── 信号绑定 ──

    def _connect_all_param_signals(self) -> None:
        """统一连接所有参数控件的变化信号 → 实时更新 runtime_params（只在 __init__ 调用一次）。"""
        self._connect_binding_signals()
        self._connect_pitch_map_signals()
        self._connect_f0_threshold_signal()
        self._connect_buffer_param_signals()
        self._connect_aux_param_signals()

    def _connect_binding_signals(self) -> None:
        """连接 BINDINGS 表驱动的通用参数控件（FLOAT/COMBO/PATH/COMBO_F0/COMBO_SR/COMBO_FLOAT）。"""
        from gui.state.bindings import (
            BINDINGS, FLOAT, COMBO, PATH, COMBO_F0, COMBO_SR, COMBO_FLOAT, _set_nested,
        )

        for path, widget, kind in BINDINGS:
            w = getattr(self, widget)
            if kind == FLOAT:
                # DoubleSlider 的 valueChanged 发射内部编码整数值，必须读取
                # w.value() 拿物理值，不能用信号参数。
                def _on_val(_v, p=path, slider=w):
                    _set_nested(self.runtime_params, p, slider.value())
                w.valueChanged.connect(_on_val)
            elif kind == COMBO:
                def _on_text(_t, p=path):
                    if p in _RESTART_PARAM_PATHS:
                        self._auto_pause_for_param(p)
                    _set_nested(self.runtime_params, p, _t)
                w.currentTextChanged.connect(_on_text)
            elif kind == PATH:
                def _on_path(new_path, p=path):
                    if p in _RESTART_PARAM_PATHS:
                        self._auto_pause_for_param(p)
                    _set_nested(self.runtime_params, p, new_path)
                w.pathChanged.connect(_on_path)
            elif kind == COMBO_F0:
                w.currentIndexChanged.connect(lambda _: self._on_f0_method_changed())
            elif kind == COMBO_SR:
                w.currentIndexChanged.connect(lambda _: self._on_sr_mode_changed())
            elif kind == COMBO_FLOAT:
                def _on_float(_idx, p=path, combo=w):
                    data = combo.currentData()
                    if data is None:
                        return
                    if p in _RESTART_PARAM_PATHS:
                        self._auto_pause_for_param(p)
                    _set_nested(self.runtime_params, p, float(data))
                w.currentIndexChanged.connect(_on_float)

    def _connect_pitch_map_signals(self) -> None:
        """连接音域映射双端滑条（RangeSlider.rangeChanged）。"""
        def _on_src_range(low, high):
            self.runtime_params.voice.pitch_map_src_min = float(low)
            self.runtime_params.voice.pitch_map_src_max = float(high)
        self.pitch_map_src_range.rangeChanged.connect(_on_src_range)

        def _on_dst_range(low, high):
            self.runtime_params.voice.pitch_map_dst_min = float(low)
            self.runtime_params.voice.pitch_map_dst_max = float(high)
        self.pitch_map_dst_range.rangeChanged.connect(_on_dst_range)

    def _connect_f0_threshold_signal(self) -> None:
        """连接 F0 阈值滑条：按当前 F0 方法更新对应字段（同样读 slider.value()）。"""
        def _on_f0_threshold(_v, slider=self.f0_threshold_slider):
            f0_store_threshold(self.runtime_params, slider.value())
        self.f0_threshold_slider.valueChanged.connect(_on_f0_threshold)

    def _connect_buffer_param_signals(self) -> None:
        """连接缓冲区参数滑块（块时长/交叉淡化/额外上下文）→ 运行中改动自动停止转换。

        这三个值在启动时一次性决定缓冲区分配（runner.init_processing），运行中改动对
        当前流不生效；为避免「改了没反应」的错觉，运行中拖动即自动停止，新值在下次启动
        生效（_on_loaded → setup_engine 重读滑块）。加载中不停止：_on_loaded 会重新
        collect_gui_state，拖动的新值自然被采用；配置加载/启动回填触发的 valueChanged
        靠 is_running 守卫过滤（此时为 False）。
        """
        for slider_name in ("block_time_slider", "crossfade_slider", "extra_time_slider"):
            def _on_buffer_param_changed(_v):
                if self.controller.is_running:
                    logger.info("缓冲区参数（块时长/交叉淡化/额外上下文）变更，自动停止转换（新值下次启动生效）")
                    self._stop()
            getattr(self, slider_name).valueChanged.connect(_on_buffer_param_changed)

    def _connect_aux_param_signals(self) -> None:
        """连接副输出派生字段、显卡下拉框与性别因子提交信号。"""
        # enable_out2 是 output2_device 的派生值：BINDINGS 的通用处理器只写
        # output2_device，这里补上派生字段，否则「选了副输出设备但没重启过」时
        # collect_params 之外的地方读到旧值。
        self.output2_combo.currentTextChanged.connect(self._on_output2_changed)
        # 显卡下拉框无 BINDINGS 路径，直接写 runtime_params.audio.device_index。
        self.gpu_combo.currentIndexChanged.connect(self._on_gpu_changed)
        # 性别因子：拖动中只写 runtime_params（供持久化与下次启动读）；滑条提交
        # （松开鼠标/键盘调整结束）时若正在运行则停止转换（与缓冲参数一致，不自动
        # 重启），新值下次启动生效；运行中没有切档抓图路径。
        self.formant_slider.sliderReleased.connect(self._on_formant_committed)

    def _on_output2_changed(self, text: str) -> None:
        """副输出选择变化时同步派生字段 enable_out2。"""
        from gui.state.bindings import output2_enabled

        self.runtime_params.audio.enable_out2 = output2_enabled(text)

    def _on_gpu_changed(self, index: int) -> None:
        """显卡选择变化时写入 runtime_params（重启后经 RuntimeDeviceConfig 生效）。"""
        if index >= 0:
            self._auto_pause_for_param("audio.device_index")
            self.runtime_params.audio.device_index = int(index)

    def _auto_pause_for_param(self, path: str) -> None:
        """实时运行中修改重启生效的参数：自动暂停实时（不弹窗），新值下次启动生效。"""
        if self.controller.is_running or self.controller.passthrough_running:
            logger.info("参数 %s 变更，自动暂停实时（新值下次启动生效）", path)
            self.pause_realtime()

    def _populate_gpu_combo(self, names: list) -> None:
        """回填显卡下拉框（引擎预热线程探测完成后经信号投递到主线程）。

        names 为空（无 CUDA / 探测失败）时保持占位项不动。
        """
        if not names:
            return
        combo = self.gpu_combo
        combo.blockSignals(True)
        combo.clear()
        for i, name in enumerate(names):
            combo.addItem(f"GPU {i}: {name}")
        index = int(self.runtime_params.audio.device_index)
        if 0 <= index < len(names):
            combo.setCurrentIndex(index)
        else:
            # 越界（换卡/删卡）回落到 GPU 0，并且**同步写回状态**：
            # 回填全程屏蔽信号，_on_gpu_changed 不会触发；只改 UI 会让
            # runtime_params 里的旧索引一直留着，下次保存配置就又写回文件。
            logger.warning("配置的 GPU 编号 %d 超出本机显卡数 %d，回落到 GPU 0", index, len(names))
            combo.setCurrentIndex(0)
            self.runtime_params.audio.device_index = 0
        combo.blockSignals(False)

    def _on_sr_mode_changed(self):
        """采样率模式切换时，更新 runtime_params.audio.sr_mode（读 userData）。"""
        self._auto_pause_for_param("audio.sr_mode")
        self.runtime_params.audio.sr_mode = self.sr_combo.currentData()

    def _on_f0_method_changed(self):
        """F0 方法切换时，更新 runtime_params 和阈值滑动条（读 userData）。"""
        self.runtime_params.f0.method = self.f0_combo.currentData()
        self.f0_threshold_slider.setValue(f0_active_threshold(self.runtime_params))
        self.f0_threshold_slider.setToolTip(
            f0_threshold_tooltip(self.runtime_params.f0.method))

    # ── 设备/离线委托 ──

    def _reload_dev(self):
        """委托给 DeviceCatalog（运行中先自动暂停实时，防止重扫杀掉活动流）。"""
        if self.controller.is_running or self.controller.passthrough_running:
            logger.info("刷新设备，自动暂停实时")
            self.pause_realtime()
        self.device_catalog.reload_devices()

    def _reload_gpus(self):
        """重新探测显卡列表（后台线程，结果经 gpu_list_ready 回主线程回填）。

        首次探测在引擎预热线程里做（torch 那会儿才加载完）；这个按钮负责的是
        「预热没赶上」与「换卡后手工重扫」。探测本身是只读查询，不碰音频流，
        故运行中也可用；换卡本身仍需重启程序才生效（权重与 CUDA Graph 已驻留）。
        """
        import threading

        threading.Thread(
            target=lambda: self.gpu_list_ready.emit(self.controller.list_gpus()),
            daemon=True, name="gpu-probe",
        ).start()

    def _ha_changed(self, name):
        """音频驱动切换（下拉框直选）— 与刷新按钮是同一条「全量重扫+重填」链路。

        运行中先自动暂停实时再重扫：重扫会把四个下拉框清空重填，活动流占着
        旧驱动设备时不能直接重扫；与刷新按钮统一为「改参数自动暂停实时」，
        不再弹窗要求用户手动停止。
        """
        if self.controller.is_running or self.controller.passthrough_running:
            logger.info("音频驱动变更，自动暂停实时")
            self.pause_realtime()
        self.device_catalog.on_hostapi_changed(name)

    def _toggle_offline(self):
        """离线 tab 的开始/取消单按钮调度（空闲时保存配置并开始）。"""
        if self.offline_conversion.is_converting:
            self.offline_conversion.cancel_conversion()
            return
        # 保存配置（在开始转换前保存当前设置）
        try:
            self._save_gui_config()
            logger.debug("配置已保存")
        except Exception as e:
            logger.warning("保存配置失败：%s", e)
        self.offline_conversion.start_conversion()

    # ── 参数应用（委托给 controller）──

    def _apply_runtime_params(self):
        """全量同步所有参数到 runtime_params（启动时和点击开始时调用）。

        信号连接已实时同步，这里做一次全量原地更新确保一致性。
        使用 update_from 原地复制字段，不替换对象引用，
        engine/runner/pipeline 持有的引用自动生效。
        """
        state = self.collect_gui_state()
        self.runtime_params.update_from(state)

    # ── UI 状态管理 ──

    def _refresh_mode(self):
        """按实际运行状态收敛三档 toggle UI（唯一事实源 = 实际流状态）。"""
        if self._loading:
            mode = "loading"
        elif self.controller.is_running:
            mode = "convert"
        elif self.controller.passthrough_running:
            mode = "passthrough"
        else:
            mode = "stop"
        self.mode_toggle.set_mode(mode)
        self.mode_toggle.set_convert_ready(not getattr(self, "_warming_up", False))
        # 直通档遥测定时器不跑（没有音高/延迟可测），状态行靠这里同步
        self.status_line.set_passthrough(self.controller.passthrough_running)
        # 启动预热门禁与底部状态行同源：预热未完成时不能显示「就绪」
        self.status_line.set_warming(getattr(self, "_warming_up", False))
        # 性别因子不随运行状态禁用：运行中拖动只改配置值，松开滑条（提交）
        # 停止转换，新值下次启动生效（见 _on_formant_committed）。

    def _reset_runtime_ui(self):
        self._timer.stop()
        # 状态行回到就绪；显示判重缓存由 StatusLine 自己复位
        self.status_line.reset()
        self._refresh_mode()

    def _mark_loading(self):
        """加载中：三档 toggle 落到加载态；遥测定时器停掉（流还没起）。"""
        self._timer.stop()
        self.status_line.set_loading(True)
        self._refresh_mode()

    def _mark_running(self):
        self._timer.start()
        self.status_line.set_loading(False)
        self.status_line.set_running(True)
        self._refresh_mode()

    def collect_gui_state(self) -> "InferenceParams":
        return collect_params(self)

    def apply_gui_state(self, state: "InferenceParams") -> None:
        apply_params(self, state)
