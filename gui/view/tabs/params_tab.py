"""参数 Tab — 音高算法（+阈值）/ 块时长 / 上下文 / 淡化 / 响度因子。"""
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QWidget, QGridLayout, QLabel, QComboBox

from gui.state import bindings
from gui.view.widgets import create_slider_row

if TYPE_CHECKING:
    from gui.view.contracts import InferWindowHost


def build_params_tab(win: "InferWindowHost"):
    """参数 Tab — 音高算法与阈值同排，其后是缓冲与响度参数。

    音高阈值不单独占一行：它只对左面选中的那个算法有意义，所以和算法下拉框
    并排——「选哪个算法、调哪个阈值」在视觉上就是一句话。算法下拉框自己就是
    这一行的标题，不再额外配文字标签。
    """
    params = win.runtime_params
    w = QWidget()
    g = QGridLayout(w)
    g.setSpacing(6)
    g.setContentsMargins(8, 8, 8, 8)
    # 两列控件：col1 给下拉框/滑条，col2 给与下拉框同排的阈值滑条，
    # 其余行的滑条跨 col1+col2，宽度与「音色」页签的滑条接近。
    g.setColumnStretch(0, 4)
    g.setColumnStretch(1, 7)
    g.setColumnStretch(2, 8)
    g.setColumnStretch(3, 3)
    r = 0

    # ── 音高算法（下拉框自带名称，不再另配文字标签）+ 音高阈值 ──
    win.f0_combo = QComboBox()
    win.f0_combo.addItem("RMVPE", "rmvpe")
    win.f0_combo.addItem("FCPE", "fcpe")
    win.f0_combo.setMinimumHeight(28)
    win.f0_combo.setCurrentIndex(0 if params.f0.method == "rmvpe" else 1)
    win.f0_combo.setToolTip("音高提取算法。右侧阈值滑条始终作用于当前选中的算法。")

    # 阈值/标签文案统一走 bindings 单源 helper（与 apply_params/方法切换共用，防漂移）
    win.f0_threshold_slider, f0_threshold_label = create_slider_row(
        0.01, 0.10, 0.01,
        bindings.f0_active_threshold(params), fmt=".2f",
    )
    win.f0_threshold_slider.setToolTip(bindings.f0_threshold_tooltip(params.f0.method))

    # 下拉框占 col0+col1：左侧与其他行的文字标签同一起点，宽度也够放下算法名。
    g.addWidget(win.f0_combo, r, 0, 1, 2)
    g.addWidget(win.f0_threshold_slider, r, 2)
    g.addWidget(f0_threshold_label, r, 3)
    r += 1

    # ── 采样长度（block_time）──
    win.block_time_slider, block_time_label = create_slider_row(0.01, 0.20, 0.01, params.buffer.block_time)
    g.addWidget(QLabel("块时长"), r, 0)
    g.addWidget(win.block_time_slider, r, 1, 1, 2)
    g.addWidget(block_time_label, r, 3)
    r += 1

    # ── 上下文长度（extra_time）──
    win.extra_time_slider, extra_time_label = create_slider_row(0.10, 5.0, 0.10, params.buffer.extra_time)
    g.addWidget(QLabel("上下文"), r, 0)
    g.addWidget(win.extra_time_slider, r, 1, 1, 2)
    g.addWidget(extra_time_label, r, 3)
    r += 1

    # ── 交叉淡化（crossfade_time；上限 0.10 = SOLA 实际生效的 100ms）──
    win.crossfade_slider, crossfade_label = create_slider_row(0.01, 0.10, 0.01, params.buffer.crossfade_time)
    g.addWidget(QLabel("淡化"), r, 0)
    g.addWidget(win.crossfade_slider, r, 1, 1, 2)
    g.addWidget(crossfade_label, r, 3)
    r += 1

    # ── 响度因子（rms_mix；0=全用模型自身响度，1=全贴合原声包络）──
    win.rms_mix_slider, rms_mix_label = create_slider_row(0.0, 1.0, 0.05, params.rms_mix)
    win.rms_mix_slider.setToolTip("输出响度贴合原声的程度：1 = 完全跟随原声包络，0 = 全用模型自身响度。")
    g.addWidget(QLabel("响度因子"), r, 0)
    g.addWidget(win.rms_mix_slider, r, 1, 1, 2)
    g.addWidget(rms_mix_label, r, 3)
    r += 1

    return w
