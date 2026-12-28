"""底部统一状态行 — 把「现在发生了什么」收敛成一行文字。

窗口底部只有这一处在说话，按来源优先级选一个显示：

    实时遥测  >  原声直通  >  离线转换 / 结果  >  模型融合 / 结果  >  加载中  >  预热中  >  就绪

实时优先：正在变声（或直通）时，用户此刻盯的是这一行的实时状态；此时离线与
融合本来也开不了（它们要引擎空闲），真正被压住的是上一次任务留下的终态文本
（完成 / 已取消 / 失败）——那属于历史，不该盖住正在跑的流。停流之后终态
自动回到可见，不需要重新触发操作。

直通与变声同属三档运行态，所以排在同一级：直通时没有可测的音高与延迟，
只报「原声直通」。

同一来源内部分成「进行中」与「终态」两种文本，终态会一直留着直到下一次
操作——用户需要能读到结果，而不是看着它自己消失。
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget

from gui.styles.colors import Colors
from gui.view.widgets.pickers import ElidedLabel

# 来源标识（内部用，避免拼字符串比较）
_OFFLINE = "offline"
_MERGE = "merge"


class StatusLine(ElidedLabel):
    """底部状态行 — 按来源优先级合成一行文本，超宽时中间省略、全文进 tooltip。

    占三档按钮右侧的剩余宽度（`addWidget(self.status_line, 1)` 的 stretch）。
    水平策略继承 `ElidedLabel` 的 `Ignored`，所以宽度不参与窗口最小尺寸计算，
    窄窗口下按中间省略号截断；**不要给它 `setMinimumWidth`**，那会让窗口最小
    宽跟着文本走。旁边也不要再放 `Expanding` 空项，两者会争抢多余空间。

    各区段由各自的调用方推进来，互不覆盖：
    - 遥测（音高/延迟/错误）由 `_update_timer` 每 tick 写；
    - 离线进度由 `HostContractMixin` 的状态/百分比缓存写；
    - 融合进度由工具页写；
    - 加载态由 `_mark_loading` / `_mark_running` 写；启动预热态由 `_refresh_mode`
      按 `_warming_up` 同步（`set_warming`），预热结束才允许回落到「就绪」。

    所以内部不能「谁后到谁覆盖」，必须按来源分别存再合成。

    刷新频率是遥测 tick（50ms），因此显示侧三样东西（文本、tooltip、颜色）
    都各自比对上一次的值，未变不重写——`setText`/`setStyleSheet` 都会触发
    重排与重绘，按 tick 无条件写等于让窗口每秒重绘 20 次。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("就绪", parent)
        self.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self._running = False
        self._passthrough = False
        self._loading = False
        self._warming = False
        self._pitch_hz = 0.0
        self._delay_ms = 0.0
        self._delay_detail = ""
        self._errors = 0
        # 各来源的文本：空串 = 该来源此刻无话可说
        self._text = {_OFFLINE: "", _MERGE: ""}
        self._merge_color = ""
        # 显示侧缓存（未变不重写）
        self._shown_text = ""
        self._shown_tooltip = ""
        self._shown_color = ""

    # ── 遥测 ──

    def set_running(self, running: bool) -> None:
        """变声流是否在跑。停止时遥测整体让位给就绪/其它来源。"""
        if running != self._running:
            self._running = running
            self._refresh()

    def set_passthrough(self, on: bool) -> None:
        """原声直通：没有可测的延迟与音高，只报状态本身。"""
        if on != self._passthrough:
            self._passthrough = on
            self._refresh()

    def set_loading(self, loading: bool) -> None:
        """模型加载中（此时流还没起来，遥测无值）。"""
        if loading != self._loading:
            self._loading = loading
            self._refresh()

    def set_warming(self, warming: bool) -> None:
        """启动后台预热中：torch/上次模型/推理图尚未就绪，变声档被门禁禁用。"""
        if warming != self._warming:
            self._warming = warming
            self._refresh()

    def set_pitch(self, hz: float) -> None:
        self._pitch_hz = hz or 0.0
        self._refresh()

    def set_delay(self, ms: float, detail: str = "") -> None:
        """端到端延迟与悬停分解（detail 仅在遥测正在显示时生效）。"""
        self._delay_ms = ms or 0.0
        self._delay_detail = detail
        self._refresh()

    def set_errors(self, count: int) -> None:
        self._errors = max(0, int(count or 0))
        self._refresh()

    # ── 离线 / 融合 ──

    def set_offline(self, text: str) -> None:
        """离线转换的进度与结果（百分比由宿主侧拼进文本）。空串清除该来源。"""
        self._text[_OFFLINE] = text or ""
        self._refresh()

    def set_merge(self, text: str, color: str = "") -> None:
        """模型融合的进度与结果。color 为空串表示默认前景色。"""
        self._text[_MERGE] = text or ""
        self._merge_color = color if text else ""
        self._refresh()

    # ── 复位 ──

    def reset(self) -> None:
        """回到就绪（停止实时链路时调用）：清遥测显示，保留离线/融合的终态。

        不动 `_warming`：启动预热仍在进行时，停止/取消实时链路不能把状态误报成就绪；
        预热态由 `_refresh_mode → set_warming` 按真实生命周期同步。
        """
        self._running = False
        self._passthrough = False
        self._loading = False
        self._pitch_hz = 0.0
        self._delay_ms = 0.0
        self._delay_detail = ""
        self._errors = 0
        self._refresh()

    # ── 合成 ──

    def _compose(self) -> tuple[str, str]:
        """返回 (要显示的文本, 悬停详情)。"""
        if self._running:
            pitch = f"音高: {self._pitch_hz:.0f}Hz" if self._pitch_hz > 0 else "音高: -"
            delay = f"延迟: {self._delay_ms:.0f}ms" if self._delay_ms > 0 else "延迟: -"
            return self._with_errors(f"{pitch}    {delay}", self._delay_detail)
        if self._passthrough:
            return self._with_errors("原声直通", "麦克风原样转发到输出，不经模型")
        if self._text[_OFFLINE]:
            return self._text[_OFFLINE], self._text[_OFFLINE]
        if self._text[_MERGE]:
            return self._text[_MERGE], self._text[_MERGE]
        if self._loading:
            return "加载模型...", "正在读入模型并构建推理缓存，首次加载耗时较长"
        if self._warming:
            return "引擎预热中...", "正在后台加载 torch、上次模型并预捕获推理图；完成后即可点击「变声」秒开"
        return self._with_errors("就绪", "")

    def _with_errors(self, text: str, detail: str) -> tuple[str, str]:
        """给实时链路自身的状态附加错误计数，并补充悬停说明。

        只挂在遥测 / 直通 / 就绪上：错误计数属于实时链路，离线与融合是一次性
        任务，在它们的文本后面缀一个实时错误数是串味。
        """
        if not self._errors:
            return text, detail
        text += f"    错误: {self._errors}"
        detail = (detail + "\n\n" if detail else "") + (
            f"音频回调累计 {self._errors} 次错误：输出已清零但引擎仍在跑，"
            f"检查设备与缓冲参数")
        return text, detail

    def _refresh(self) -> None:
        text, detail = self._compose()
        if text != self._shown_text:
            self._shown_text = text
            ElidedLabel.setText(self, text)   # 内部按宽度截断，并把全文设为 tooltip
        if detail != self._shown_tooltip:
            self._shown_tooltip = detail
            self.setToolTip(detail or text)
        # 配色：融合状态自带颜色；有错误计数时整行转错误色（音频回调整段
        # 吞错是静默故障，只有这里会说出来，值得整行变色）；其余用默认色。
        # 不做富文本局部着色——那会让 ElidedLabel 的按宽度截断失效。
        # 融合的颜色只在该来源真正显示时生效，避免污染遥测/直通/离线态。
        # 判据与 _compose 的优先级一致：实时链路（变声/直通）在跑时轮不到融合。
        showing_merge = (
            not self._running and not self._passthrough
            and not self._text[_OFFLINE] and bool(self._text[_MERGE])
        )
        if showing_merge:
            color = self._merge_color
        elif self._errors:
            color = Colors.ERROR
        else:
            color = ""
        if color != self._shown_color:
            self._shown_color = color
            self.setStyleSheet(f"color: {color};" if color else "")
