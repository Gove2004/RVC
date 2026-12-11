"""滑动条控件 — 浮点滑杆、滑杆行辅助、双滑块范围选择器。"""
from PySide6.QtCore import Qt, QRect, Signal
from PySide6.QtGui import QMouseEvent, QPaintEvent, QPainter, QColor, QPen
from PySide6.QtWidgets import QLabel, QSizePolicy, QSlider, QWidget

from gui.styles import Layout
from gui.styles.colors import Colors
from gui.view.widgets.grid import value_text, value_width


class DoubleSlider(QSlider):
    """支持浮点值的滑动条，基于步长动态编码。

    对外暴露物理值（float），内部用整数编码：
        整数值 = round(物理值 / step)
        物理值 = 整数值 × step

    拖动时的最小变化量即 step；存档直接存物理值，不需要编码转换。
    """

    def __init__(self, min_val: float, max_val: float, step: float,
                 parent: QWidget | None = None,
                 value_label: QLabel | None = None,
                 label_fmt: str = ".2f",
                 label_factor: float = 1.0,
                 label_suffix: str = "") -> None:
        super().__init__(Qt.Orientation.Horizontal, parent)
        self._step = float(step)
        self._int_min = round(min_val / self._step)
        self._int_max = round(max_val / self._step)
        super().setMinimum(self._int_min)
        super().setMaximum(self._int_max)
        super().setSingleStep(1)
        # 值标签与格式化参数。factor/suffix 只改**显示**，物理值仍是 step 编码的
        # 那一套：单位换算是显示层的事，不能渗进存档与引擎参数。
        self._value_label = value_label
        self._label_fmt = label_fmt
        self._label_factor = float(label_factor)
        self._label_suffix = label_suffix

    def value(self) -> float:  # 刻意放宽：对外是物理值(float)
        """返回物理值（float）。"""
        return super().value() * self._step

    def setValue(self, value: float) -> None:
        """设置物理值（float）。"""
        super().setValue(round(float(value) / self._step))

    def _fmt(self, v: float) -> str:
        return f"{v * self._label_factor:{self._label_fmt}}{self._label_suffix}"

    def set_range(self, min_val: float, max_val: float) -> None:
        """改量程（物理值），内部整数编码按 step 重算。

        不要直接用 QSlider.setMaximum/setMinimum：那两个接口吃的是内部编码值，
        传物理值会把量程缩小 step 倍（720 变成 720 个 step 宽）。当前值若落到
        新量程外会被 Qt 钳回来，并触发 valueChanged。
        """
        self._int_min = round(min_val / self._step)
        self._int_max = round(max_val / self._step)
        # 先改上限再改下限：Qt 在 max < min 时会反过来抬/压另一侧，
        # 这个顺序让最终区间正好是 [_int_min, _int_max]
        super().setMaximum(self._int_max)
        super().setMinimum(self._int_min)

    def update_label(self) -> None:
        """刷新值标签：拖动经 valueChanged 自动触发；程序化 setValue 不触发
        valueChanged 时（如控件未显示）由调用方手动调用。"""
        if self._value_label is not None:
            self._value_label.setText(value_text(self._fmt(self.value())))


def create_slider_row(mn: float, mx: float, st: float, dv: float,
                       fmt: str = ".2f",
                       factor: float = 1.0,
                       suffix: str = "") -> tuple[DoubleSlider, QLabel]:
    """创建「滑杆 + 自动格式化值标签」，返回 (slider, label)。

    基于 DoubleSlider，对外直接暴露物理值（float），拖动最小变化量 = step。
    fmt/factor/suffix 只影响标签文本（`factor` 换显示单位，如秒→毫秒），物理值
    与存档格式不变。标签定宽 `value_width()`（7 个数字字符）。
    控件由调用点具名挂载，helper 不做 setattr 动态挂窗口。
    """
    lbl = QLabel()
    lbl.setFixedWidth(value_width())
    lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
    s = DoubleSlider(mn, mx, st, value_label=lbl, label_fmt=fmt,
                     label_factor=factor, label_suffix=suffix)
    s.setFixedHeight(Layout.SLIDER_HEIGHT)
    s.setValue(dv)
    s.update_label()
    s.valueChanged.connect(s.update_label)
    return s, lbl


class RangeSlider(QWidget):
    """双滑块范围选择器 — 一个控件同时控制下限和上限。

    内部直接存物理值（float），基于步长量化，和 DoubleSlider 统一。
    low()/high() 返回物理值（float）。拖动时的最小变化量 = step。
    """
    rangeChanged = Signal(float, float)  # low, high（物理值）

    def __init__(self, min_val: float, max_val: float, step: float,
                 low_val: float, high_val: float,
                 fmt: str = ".0f", unit: str = "Hz",
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._min = float(min_val)
        self._max = float(max_val)
        self._step = float(step)
        self._low = float(low_val)
        self._high = float(high_val)
        self._fmt = fmt
        self._unit = unit
        self._dragging: str | None = None  # 'low' or 'high'
        self.setFixedHeight(Layout.SLIDER_HEIGHT)
        # 不再锁 180：那会成为整个页签的最小宽度地板，窗口压不到窄屏能用的尺寸。
        # 100 仍够拖出可辨的档位，窗口拉宽后行程照常变长。
        self.setMinimumWidth(100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._update_tooltip()

    def set_selected_range(self, low_val: float, high_val: float) -> None:
        """设置当前选中区间（物理值），并发射 rangeChanged 信号。

        刻意**不叫** setRange：QAbstractSlider 家族里 setRange 是「改上下限」，
        这里改的是选中区间，同名会被误读成改量程。

        顺序要紧：**先排序、后钳制**。旧写法是先各自钳制再交换，交换后的 low
        是那个只被上界钳过、从未被下界钳过的值，于是 low 能逃出量程下界（实测
        (1200, 500) -> low=500/high=1200，(0,0) -> low=0 而控件下界是 10）。
        这条路径只有越界或倒置的配置会走到（拖拽的 _update_low/_update_high
        钳制是对的），但它在加载配置时就会发射 rangeChanged，把坏值写进
        runtime_params 并随下次保存落盘——静默且自我固化。
        """
        lo, hi = float(low_val), float(high_val)
        if lo > hi:
            lo, hi = hi, lo
        self._low = min(max(lo, self._min), self._max)
        self._high = min(max(hi, self._min), self._max)
        self.update()
        self._update_tooltip()
        self.rangeChanged.emit(self._low, self._high)

    def low(self) -> float:
        return self._low

    def high(self) -> float:
        return self._high

    def _update_tooltip(self) -> None:
        # unit 只在这里用：值标签不带单位，但 tooltip 里要能读到「100-500Hz」。
        self.setToolTip(f"{self._low:{self._fmt}}{self._unit} - "
                        f"{self._high:{self._fmt}}{self._unit}")

    def paintEvent(self, event: QPaintEvent | None) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        track_h = 4
        track_y = h // 2 - track_h // 2  # 轨道居中
        margin = 6
        track_w = w - 2 * margin

        # 背景轨道
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(Colors.BORDER))
        painter.drawRoundedRect(QRect(margin, track_y, track_w, track_h), 2, 2)

        # 选中范围
        low_x = self._value_to_x(self._low)
        high_x = self._value_to_x(self._high)
        painter.setBrush(QColor(Colors.PRIMARY))
        painter.drawRoundedRect(QRect(low_x, track_y, high_x - low_x, track_h), 2, 2)

        # 滑块（方形，和 QSlider 样式一致）
        handle_size = 12
        for x in (low_x, high_x):
            painter.setBrush(QColor(Colors.PRIMARY))
            painter.setPen(QPen(QColor(Colors.INPUT_BG), 1))
            handle_rect = QRect(x - handle_size // 2,
                                track_y + track_h // 2 - handle_size // 2,
                                handle_size, handle_size)
            painter.drawRoundedRect(handle_rect, 2, 2)

    def _value_to_x(self, value: float) -> int:
        ratio = (value - self._min) / (self._max - self._min)
        return int(6 + ratio * (self.width() - 12))

    def _x_to_value(self, x: int) -> float:
        ratio = max(0.0, min(1.0, (x - 6) / (self.width() - 12)))
        value = self._min + ratio * (self._max - self._min)
        return round(value / self._step) * self._step

    def _event_x(self, event: QMouseEvent | None) -> int:
        """鼠标事件的 x 坐标（QMouseEvent 的 position 是 QPointF，取整到像素）。"""
        if event is None:
            return 0
        return event.position().toPoint().x()

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        x = self._event_x(event)
        low_x = self._value_to_x(self._low)
        high_x = self._value_to_x(self._high)
        if abs(x - low_x) < 12:
            self._dragging = 'low'
        elif abs(x - high_x) < 12:
            self._dragging = 'high'
        else:
            # 点击轨道时，移动最近的滑块
            if abs(x - low_x) < abs(x - high_x):
                self._dragging = 'low'
                self._update_low(x)
            else:
                self._dragging = 'high'
                self._update_high(x)

    def mouseMoveEvent(self, event: QMouseEvent | None) -> None:
        x = self._event_x(event)
        if self._dragging == 'low':
            self._update_low(x)
        elif self._dragging == 'high':
            self._update_high(x)

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        self._dragging = None

    def _update_low(self, x: int) -> None:
        new_low = self._x_to_value(x)
        new_low = min(new_low, self._high - self._step)
        new_low = max(new_low, self._min)
        if new_low != self._low:
            self._low = new_low
            self.update()
            self._update_tooltip()
            self.rangeChanged.emit(self._low, self._high)

    def _update_high(self, x: int) -> None:
        new_high = self._x_to_value(x)
        new_high = max(new_high, self._low + self._step)
        new_high = min(new_high, self._max)
        if new_high != self._high:
            self._high = new_high
            self.update()
            self._update_tooltip()
            self.rangeChanged.emit(self._low, self._high)
