"""参数 Tab — 音高算法（+阈值）/ 块时长 / 上下文 / 淡化 / 响度因子。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：
    [RMVPE ▾]  [阈值滑条]   数值
    块时长     [滑条]       数值
    上下文     [滑条]       数值
    淡化       [滑条]       数值
    响度因子   [滑条]       数值

首行没有文字标签：算法下拉框就是那一行的标题，占标签列。所以它的宽度必须钉在
四字标签宽（`label_width()`）——这一列宽就是整页的左列宽，下拉框按文字撑开
（RMVPE + 箭头约 90px）会把下面四行的控件左边界一起推右，切页签时看得见跳。
宽度不够时 Qt 会把算法名省略成「RM…」，全名与说明在 tooltip 上。

阈值不单独占一行：它只对左面选中的那个算法有意义，所以和下拉框并排——
「选哪个算法、调哪个阈值」在视觉上就是一句话。
"""
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QComboBox, QSizePolicy, QWidget

from gui.state import bindings
from gui.view.widgets import (
    add_row, create_slider_row, form_grid, label_width, row_label,
)

if TYPE_CHECKING:
    from gui.view.contracts import InferWindowHost


def build_params_tab(win: "InferWindowHost"):
    """参数 Tab — 音高算法与阈值同排，其后是缓冲与响度参数。"""
    params = win.runtime_params
    w = QWidget()
    g = form_grid(w)
    r = 0

    # ── 音高算法 + 音高阈值 ──
    win.f0_combo = QComboBox()
    win.f0_combo.addItem("RMVPE", "rmvpe")
    win.f0_combo.addItem("FCPE", "fcpe")
    win.f0_combo.setMinimumHeight(28)
    # 宽度 = 四字标签宽：与另外四页共用同一条左列线。按文字取宽会到 90px，
    # 那 42px 会平摊到整页左列上。放不下的算法名由 Qt 省略，tooltip 给全名。
    win.f0_combo.setFixedWidth(label_width())
    # 弹出列表仍按内容宽（否则两个算法名在浮层里也被截）
    win.f0_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    win.f0_combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    win.f0_combo.setCurrentIndex(0 if params.f0.method == "rmvpe" else 1)
    win.f0_combo.setToolTip(
        "音高提取算法（RMVPE / FCPE）。右侧阈值滑条始终作用于当前选中的算法。")

    # 阈值/标签文案统一走 bindings 单源 helper（与 apply_params/方法切换共用，防漂移）
    win.f0_threshold_slider, f0_threshold_label = create_slider_row(
        0.01, 0.10, 0.01,
        bindings.f0_active_threshold(params), fmt=".2f",
    )
    win.f0_threshold_slider.setToolTip(bindings.f0_threshold_tooltip(params.f0.method))
    r = add_row(g, r, win.f0_combo, win.f0_threshold_slider, f0_threshold_label)

    # ── 采样长度（block_time）──
    win.block_time_slider, block_time_label = create_slider_row(0.01, 0.20, 0.01, params.buffer.block_time)
    r = add_row(g, r, row_label("块时长"), win.block_time_slider, block_time_label)

    # ── 上下文长度（extra_time）──
    win.extra_time_slider, extra_time_label = create_slider_row(0.10, 5.0, 0.10, params.buffer.extra_time)
    r = add_row(g, r, row_label("上下文"), win.extra_time_slider, extra_time_label)

    # ── 交叉淡化（crossfade_time；上限 0.10 = SOLA 实际生效的 100ms）──
    win.crossfade_slider, crossfade_label = create_slider_row(0.01, 0.10, 0.01, params.buffer.crossfade_time)
    r = add_row(g, r, row_label("淡化"), win.crossfade_slider, crossfade_label)

    # ── 响度因子（rms_mix；0=全用模型自身响度，1=全贴合原声包络）──
    win.rms_mix_slider, rms_mix_label = create_slider_row(0.0, 1.0, 0.05, params.rms_mix)
    win.rms_mix_slider.setToolTip("输出响度贴合原声的程度：1 = 完全跟随原声包络，0 = 全用模型自身响度。")
    add_row(g, r, row_label("响度因子"), win.rms_mix_slider, rms_mix_label)

    return w
