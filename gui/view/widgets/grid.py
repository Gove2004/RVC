"""页签表单网格 — 全 GUI 共用同一套「三列」行版式。

每一行都是三个部件，位置固定：

    标签 | 控件 | 值

- **标签列**：定宽四个汉字（`row_label`）。行标签本身只用两个字，列宽仍按四字
  留（见下面的常量注释）；后台异步填充的列表（显卡、音频驱动）不会把它撑宽，
  各页签的控件列因此从同一条竖线上开始。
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

# 标签列宽度，按汉字计：四个汉字（48px）。行标签本身只写两个字，列宽留四字是
# 因为参数页首行的算法下拉框占这一列——它要放下「RMVPE」，两字宽（24px）只够
# 显示一个省略号，选中了哪个算法就看不出来了。
LABEL_CHARS = 4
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
    """行标签列的定宽（px）——四个汉字。

    也是「左列」的宽度：往标签列里放非文字控件时（参数页的算法下拉框），
    宽度取这个值才能和各行标签共用同一条列宽，否则整页左列会被它撑开。

    行标签本身是两字；这个宽度不是「最长标签的量法」，而是列宽（见常量注释）。
    """
    return QLabel().fontMetrics().horizontalAdvance(_FILL * LABEL_CHARS)


def row_label(text: str) -> QLabel:
    """行标签 — 两字，占四字宽的列，**靠右对齐**。

    定宽而不是按自身文字宽：标签列一旦被最长的标签撑开，其余行的控件列左边界
    就会跟着偏移。

    靠右对齐：列比标签宽出的那两字留在**左边**，标签于是紧贴自己那一行的控件；
    换成靠左对齐会在标签与控件之间空出一段，看着像两列不相关的东西，而且每行
    左侧的空白会跑到视觉重心上。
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
    tail 为 None 时尾部列留空。

    `span=2` 让控件吃掉控件列 + 尾部列（一行里两个对等控件、且该行没有数值时用）：
    否则右侧会空出一条与数值标签同宽的空白，看起来像控件没铺满。

    head 按右对齐摆放，与 `row_label` 的对齐方式一致。
    """
    g.addWidget(head, r, 0, Qt.AlignRight | Qt.AlignVCenter)
    if span > 1:
        g.addWidget(control, r, 1, 1, span)
    else:
        g.addWidget(control, r, 1)
    if tail is not None:
        g.addWidget(tail, r, 2)
    return r + 1
