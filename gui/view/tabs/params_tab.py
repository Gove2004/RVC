"""参数 Tab — 音高算法（+阈值）/ 块时长 / 上下文 / 淡化 / 响度因子。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：
    音高算法   [RMVPE ▾] [阈值滑条]   数值
    块时长     [滑条]                数值
    上下文     [滑条]                数值
    淡化       [滑条]                数值
    响度因子   [滑条]                数值

首行四件东西：算法下拉与阈值滑条用 `pair(...)` 并排塞进控件列。阈值不单独占一行，
它只对左面选中的那个算法有意义，「选哪个算法、调哪个阈值」在视觉上就是一句话。
下拉框在 pair 里按 ratios=0 保持自身文字宽，不撑满控件列——既不会把滑条挤成一截，
也不会因为宽得像输入框而抢眼。
"""
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QComboBox, QSizePolicy, QWidget

from gui.state import bindings
from gui.view.widgets import add_row, create_slider_row, form_grid, pair, row_label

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
    # 宽度贴合文字：AdjustToContents 取最长项（RMVPE / FCPE）的宽 + 箭头，
    # 不跟随标签列被撑宽，也不会省略算法名
    win.f0_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
    win.f0_combo.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    win.f0_combo.setCurrentIndex(0 if params.f0.method == "rmvpe" else 1)
    win.f0_combo.setToolTip("音高提取算法。右侧阈值滑条始终作用于当前选中的算法。")

    # 阈值/标签文案统一走 bindings 单源 helper（与 apply_params/方法切换共用，防漂移）
    win.f0_threshold_slider, f0_threshold_label = create_slider_row(
        0.01, 0.10, 0.01,
        bindings.f0_active_threshold(params), fmt=".2f",
    )
    win.f0_threshold_slider.setToolTip(bindings.f0_threshold_tooltip(params.f0.method))
    r = add_row(g, r, row_label("音高算法"),
                pair(win.f0_combo, win.f0_threshold_slider, ratios=(0, 1)),
                f0_threshold_label)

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
