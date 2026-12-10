"""推理 GUI 通用组件包 — 按职责分模块，符号在此聚合再导出。

调用方统一 `from gui.view.widgets import X`；子模块按职责划分：
- grid：页签三列行版式（标签 | 控件 | 值）与行内并排容器
- combos：下拉框（长设备名不参与最小宽度、弹出列表按最长条目加宽）
- pickers：路径选择按钮、中间省略标签、整页可点击文本视图
- sliders：浮点滑杆、滑杆行辅助、双滑块范围选择器
- mode_toggle：三档运行态切换
- loading：模型加载后台线程
- status：窗口底部统一状态行（遥测 / 离线进度 / 融合进度共用一行）
"""
from gui.view.widgets.combos import ComboBox, elide_contents
from gui.view.widgets.grid import (
    VALUE_CHARS, add_full_row, add_row, form_grid, label_width, pair,
    row_label, value_text, value_width,
)
from gui.view.widgets.pickers import ClickableTextView, ElidedLabel, PathPickerButton
from gui.view.widgets.sliders import DoubleSlider, RangeSlider, create_slider_row
from gui.view.widgets.mode_toggle import ModeToggle
from gui.view.widgets.loading import LoadThread
from gui.view.widgets.status import StatusLine

__all__ = [
    "LoadThread", "create_slider_row", "DoubleSlider", "RangeSlider",
    "PathPickerButton", "ElidedLabel", "ClickableTextView", "ModeToggle",
    "StatusLine", "VALUE_CHARS", "value_width", "value_text", "form_grid",
    "row_label", "label_width", "pair", "add_row", "add_full_row",
    "elide_contents", "ComboBox",
]
