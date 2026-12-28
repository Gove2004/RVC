"""参数 Tab — 音高算法（+阈值）/ 窗口 / 块长 / 淡化 / 响度。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：
    [RMVPE ▾] [阈值滑条]   数值
    窗口      [滑条]       2500
    块长      [滑条]       100
    淡化      [滑条]       100
    响度      [滑条]       0.85

窗口 / 块长 / 淡化三个时间量的存档单位是**秒**（`rvc.core.config.BufferParams`），
标签按**毫秒**显示（`create_slider_row(factor=1000)`）：秒值 0.10 读不出量级，
毫秒数值才一眼分得清 10 / 100 / 1000。标签不带单位（与 Hz 类的处理一致），
量纲只写在 tooltip 上；换算只在显示层，物理值、存档与引擎参数一律保持秒。

首行没有文字标签：算法下拉框就是那一行的标题，占标签列——列宽（两字，24px）装
不下算法名，框里只显示省略号，全名在 tooltip 上、展开列表按最长算法名加宽。
它按列宽钉死而不是按文字撑开：否则 76px 的「RMVPE」会把整页左列推开，切页签时
下面四行的控件左边界跟着跳。

阈值不单独占一行：它只对左面选中的那个算法有意义，所以和下拉框并排——
「选哪个算法、调哪个阈值」在视觉上就是一句话。
"""
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QSizePolicy, QWidget

from gui.state import bindings
from gui.view.widgets import (
    ComboBox, add_row, create_slider_row, form_grid, label_width, row_label,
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
    win.f0_combo = ComboBox()
    win.f0_combo.addItem("RMVPE", "rmvpe")
    win.f0_combo.addItem("FCPE", "fcpe")
    win.f0_combo.addItem("AstraF0", "astraf0")
    win.f0_combo.setMinimumHeight(28)
    # 宽度 = 标签列宽（两字，24px）：它占的是标签列，不与其余行共用就会被算法名
    # 撑到 76px，整页左列跟着变宽、控件左边界也跟着跳。框里的算法名因此只剩
    # 省略号——全名在 tooltip 上，点开列表按最长算法名加宽。
    win.f0_combo.setFixedWidth(label_width())
    win.f0_combo.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    method_idx = win.f0_combo.findData(params.f0.method)
    win.f0_combo.setCurrentIndex(method_idx if method_idx >= 0 else 0)
    win.f0_combo.setToolTip(
        "音高提取算法（RMVPE / FCPE / AstraF0）。右侧阈值滑条始终作用于当前选中的算法。")

    # 阈值/标签文案统一走 bindings 单源 helper（与 apply_params/方法切换共用，防漂移）
    win.f0_threshold_slider, f0_threshold_label = create_slider_row(
        0.01, 0.10, 0.01,
        bindings.f0_active_threshold(params), fmt=".2f",
    )
    win.f0_threshold_slider.setToolTip(bindings.f0_threshold_tooltip(params.f0.method))
    r = add_row(g, r, win.f0_combo, win.f0_threshold_slider, f0_threshold_label)

    # ── 窗口（extra_time：上下文长度；存档单位秒，标签显示毫秒）──
    win.extra_time_slider, extra_time_label = create_slider_row(
        0.10, 5.0, 0.10, params.buffer.extra_time, fmt=".0f", factor=1000,
    )
    win.extra_time_slider.setToolTip(
        "额外上下文长度（毫秒）：模型每次能看到的历史音频。越长越稳、延迟越高；"
        "运行中改动会停止转换，新值下次启动生效。")
    r = add_row(g, r, row_label("窗口"), win.extra_time_slider, extra_time_label)

    # ── 块长（block_time；存档单位秒，标签显示毫秒）──
    win.block_time_slider, block_time_label = create_slider_row(
        0.01, 0.20, 0.01, params.buffer.block_time, fmt=".0f", factor=1000,
    )
    win.block_time_slider.setToolTip(
        "每块送入模型的音频时长（毫秒）。越短延迟越低、显存与算力占用越高；"
        "运行中改动会停止转换，新值下次启动生效。")
    r = add_row(g, r, row_label("块长"), win.block_time_slider, block_time_label)

    # ── 淡化（crossfade_time；上限 0.10 = SOLA 实际生效的 100ms）──
    win.crossfade_slider, crossfade_label = create_slider_row(
        0.01, 0.10, 0.01, params.buffer.crossfade_time, fmt=".0f", factor=1000,
    )
    win.crossfade_slider.setToolTip(
        "块间交叉淡化时长（毫秒），上限 100ms——再长 SOLA 也不再吃，"
        "多出的部分会退化成块内淡化。运行中改动会停止转换，新值下次启动生效。")
    r = add_row(g, r, row_label("淡化"), win.crossfade_slider, crossfade_label)

    # ── 响度（rms_mix；0=全用模型自身响度，1=全贴合原声包络）──
    win.rms_mix_slider, rms_mix_label = create_slider_row(0.0, 1.0, 0.05, params.rms_mix)
    win.rms_mix_slider.setToolTip("输出响度贴合原声的程度：1 = 完全跟随原声包络，0 = 全用模型自身响度。")
    add_row(g, r, row_label("响度"), win.rms_mix_slider, rms_mix_label)

    return w
