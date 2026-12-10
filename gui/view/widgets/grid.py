"""页签表单网格 — 全 GUI 共用同一套「三列」行版式。

每一行都是三个部件，位置固定：

    标签 | 控件 | 值

- **标签列**：定宽两个汉字（`row_label`），就是标签本身的宽。后台异步填充的列表
  （显卡、音频驱动）不会把它撑宽，各页签的控件列因此从同一条竖线上开始。
- **控件列**：吃掉全部富余宽度，各页签的滑条因此拿到同样宽的行程。
- **尾部列**：恒定 80px（与 `create_slider_row` 的值标签同宽）。有数值的行放
  数值标签，有按钮的行放按钮（刷新 / 开始），两类行的右边缘逐像素对齐，切页签
  时右边界不跳动。

一行里有两个对等控件、且这行没有数值时（麦克风+采样率、主+副输出、模型 A/B），
两个控件塞进 `pair(...)` 并用 `span=2` 吃掉控件列 + 尾部列——尾部列反正没有值，
留着就成了一条无意义的空白条。**别把第二个控件单放到尾部列**：跨列 span 的
stretch 分配不精确，1:1 会变成 1:0.3。

例外是「模型路径 + 特征器」：特征器不是对等控件，它放尾部列，右边缘与数值标签对齐。
"""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QWidget,
)

# 尾部列宽度，单位 px —— 与 create_slider_row / RangeSlider 的值标签同源
VALUE_WIDTH = 80

# 标签列宽度，按汉字计：两个汉字（24px）—— 行标签一律只写两个字，列宽正好装下。
# 参数页首行的算法下拉框也钉在这个宽度上（框里只剩省略号，全名在 tooltip 与展开
# 列表里）：它要是按算法名撑开，整页左列跟着变宽，切页签时控件左边界会跳。
LABEL_CHARS = 2
_FILL = "\u3000"   # 全角空格：一个字符正好一个汉字宽


def form_grid(owner: QWidget) -> QGridLayout:
    """建立三列表单网格（标签 | 控件 | 尾部）。

    列 stretch 必须显式设置：全 0 时 Qt 把富余宽度分给布局外边距，内容整体居中、
    左右边缘各多出几十 px，看起来与其他页签不一致。
    """
    g = QGridLayout(owner)
    g.setSpacing(6)
    g.setContentsMargins(8, 8, 8, 8)
    g.setColumnStretch(0, 0)
    g.setColumnStretch(1, 1)
    g.setColumnStretch(2, 0)
    g.setColumnMinimumWidth(2, VALUE_WIDTH)
    return g


def label_width() -> int:
    """行标签列的定宽（px）——两个汉字。

    也是「左列」的宽度：往标签列里放非文字控件时（参数页的算法下拉框），宽度取这
    个值才能和各行标签共用同一条列宽，否则整页左列会被它撑开——那个下拉框要按文字
    取宽就得 76px，是这一列的三倍。
    """
    return QLabel().fontMetrics().horizontalAdvance(_FILL * LABEL_CHARS)


def row_label(text: str) -> QLabel:
    """行标签 — 两个字，定宽，**靠右对齐**。

    定宽而不是按自身文字宽：标签列一旦被某个长标签撑开，其余行的控件列左边界
    就会跟着偏移。列宽正好是两字，靠右对齐让标签紧贴自己那一行的控件。
    """
    lbl = QLabel(text)
    lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    lbl.setFixedWidth(label_width())
    lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
    return lbl


def pair(*widgets: QWidget, ratios=None) -> QWidget:
    """把多个控件并排塞进控件列，按 ratios 分配宽度（默认 1:1）。

    用嵌套 HBox 而不是 grid 跨列：跨列 span 的 stretch 分配不精确，
    需要等宽的地方一律走这里。ratios 里给 0 表示该控件保持自身定宽。
    """
    box = QWidget()
    h = QHBoxLayout(box)
    h.setContentsMargins(0, 0, 0, 0)
    h.setSpacing(6)
    if ratios is None:
        ratios = [1] * len(widgets)
    for widget, ratio in zip(widgets, ratios):
        h.addWidget(widget, ratio)
    return box


def add_row(g: QGridLayout, r: int, head, control, tail=None, span: int = 1) -> int:
    """按三列节奏加一行，返回下一行的行号。

    head 是 `row_label(...)`（或一行里有多个控件时，`pair(...)` 里的第一个）。
    head 为 None 表示这一行没有标签：标签列空着，控件仍从控件列开始，左边界与
    其余行对齐。工具页那行操作按钮就是这么摆的（三个按钮地位对等，没有标题）。
    tail 为 None 时尾部列留空。

    `span=2` 让控件吃掉控件列 + 尾部列（一行里两个对等控件、且该行没有数值时用）：
    否则右侧会空出一条与数值标签同宽的空白，看起来像控件没铺满。

    head 按右对齐摆放，与 `row_label` 的对齐方式一致。
    """
    if head is not None:
        g.addWidget(head, r, 0, Qt.AlignRight | Qt.AlignVCenter)
    if span > 1:
        g.addWidget(control, r, 1, 1, span)
    else:
        g.addWidget(control, r, 1)
    if tail is not None:
        g.addWidget(tail, r, 2)
    return r + 1
