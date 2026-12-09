"""页签表单网格 — 全 GUI 共用同一套「三列」行版式。

每一行都是三个部件，位置固定：

    标签 | 控件 | 值

- **标签列**：宽度只取文字宽，不参与拉伸。后台异步填充的列表（显卡、音频驱动）
  不会因此把它撑宽。
- **控件列**：吃掉全部富余宽度，各页签的滑条因此拿到同样宽的行程。
- **尾部列**：恒定 80px（与 `create_slider_row` 的值标签同宽）。有数值的行放
  数值标签，有按钮的行放按钮（刷新 / 开始），两类行的右边缘逐像素对齐，切页签
  时右边界不跳动。

一行里有两个对等控件时（麦克风+采样率、主+副输出、模型 A/B、路径+特征器），
两个控件塞进控件列的嵌套 HBox，尾部列留空。**别把第二个控件借放到尾部列**：
跨列 span 的 stretch 分配不精确，1:1 会变成 1:0.3；而且它恰好与别行的数值同宽，
看着像巧合而不是刻意等分。
"""
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QLabel, QSizePolicy, QWidget,
)

# 尾部列宽度，单位 px —— 与 create_slider_row / RangeSlider 的值标签同源
VALUE_WIDTH = 80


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


def row_label(text: str) -> QLabel:
    """行标签 — 宽度钉死在文字宽度（Maximum 不参与拉伸）。"""
    lbl = QLabel(text)
    lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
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


def add_row(g: QGridLayout, r: int, head, control, tail=None) -> int:
    """按三列节奏加一行，返回下一行的行号。

    head 通常是 `row_label(...)`；参数页首行用它放下拉框——下拉框自己就是那一行的
    标题，不再另配文字标签。tail 为 None 时尾部列留空。
    """
    g.addWidget(head, r, 0)
    g.addWidget(control, r, 1)
    if tail is not None:
        g.addWidget(tail, r, 2)
    return r + 1
