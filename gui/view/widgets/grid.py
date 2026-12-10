"""页签表单网格 — 全 GUI 共用同一套「三列」行版式。

每一行都是三个部件，位置固定：

    标签 | 控件 | 值

- **标签列**：定宽两个汉字（`row_label`），就是标签本身的宽。后台异步填充的列表
  （显卡、音频驱动）不会把它撑宽，各页签的控件列因此从同一条竖线上开始。
- **控件列**：吃掉全部富余宽度，各页签的滑条因此拿到同样宽的行程。
- **尾部列**：恒定 7 个数字字符宽（`value_width()`，与 `create_slider_row` 的
  值标签同宽）。有数值的行放数值标签，有按钮的行放按钮（刷新 / 开始），两类行的
  右边缘逐像素对齐，切页签时右边界不跳动。数值文本一律由 `value_text()` 补空格
  到 7 个字符、**不带单位**（「100 Hz」→「100」），单位只留在 tooltip 上：单位占
  的是标签里最贵的那几 px，而滑条旁边永远只有一个量，读的人不需要每个值都重申。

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

# 尾部列宽度，按字符计：7 个数字字符 —— 最长的一条数值是音域区间的「100-500」。
# 不写 px：字体会随系统与 DPI 变化，按字符度量才能保证「100-500」永远装得下。
VALUE_CHARS = 7
_VALUE_METRIC = "0" * VALUE_CHARS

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
    g.setColumnMinimumWidth(2, value_width())
    return g


def value_width() -> int:
    """尾部数值列的定宽（px）—— 7 个数字字符。

    与 `create_slider_row` 的值标签、`RangeSlider` 行的值标签、工具页比例标签、
    特征器下拉框共用，四页的右边缘因此落在同一条竖线上。
    """
    return QLabel().fontMetrics().horizontalAdvance(_VALUE_METRIC)


def value_text(text: str) -> str:
    """数值标签的文本 —— 补空格到 7 个字符（补在前面），标签本身仍居中。

    补在前面而不是后面：位数不同的值右端对齐，滑条从「5」拖到「100」时末位不左右横跳。
    空格是真实字符：QLabel 按纯文本渲染会保留它们，截图与无障碍读出的也是等长文本。
    """
    return text.rjust(VALUE_CHARS)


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

    head 是 `row_label(...)`。tail 为 None 时尾部列留空。

    没有标签的行不归这里——`head` 是必需参数。整行只有一个无标题控件组时用
    `add_full_row`（它从标签列起跨满三列）。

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


def add_full_row(g: QGridLayout, r: int, control) -> int:
    """无标签、铺满整行的一组控件，返回下一行的行号。

    工具页那行操作按钮：三个按钮地位对等、也没有标题，铺满整行（从标签列起跨到
    尾部列），左边界落在页面左边距、右边缘与尾部列的数值标签对齐。

    **别改成 `add_row(g, r, None, ..., span=2)`**：那样按钮会从控件列起，左边界比
    上下两行（文件 / 模型）的控件右移一个标签列，看着像一行没对齐的东西；也别把
    标签列留给它空着——既然没有标题，那一格就该被按钮吃掉。
    """
    g.addWidget(control, r, 0, 1, 3)
    return r + 1
