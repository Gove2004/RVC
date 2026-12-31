"""参数 Tab — 音高阈值 / 窗口 / 块长 / 淡化 / 响度。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：
    音高      [阈值滑条]   数值
    窗口      [滑条]       2500
    块长      [滑条]       100
    淡化      [滑条]       100
    响度      [滑条]       0.85

窗口 / 块长 / 淡化三个时间量的存档单位是**秒**（`rvc.core.config.BufferParams`），
标签按**毫秒**显示（`create_slider_row(factor=1000)`）：秒值 0.10 读不出量级，
毫秒数值才一眼分得清 10 / 100 / 1000。标签不带单位（与 Hz 类的处理一致），
量纲只写在 tooltip 上；换算只在显示层，物理值、存档与引擎参数一律保持秒。
"""
from typing import TYPE_CHECKING

from PySide6.QtWidgets import QWidget

from gui.state import bindings
from gui.view.widgets import add_row, create_slider_row, form_grid, row_label

if TYPE_CHECKING:
    from gui.view.contracts import InferWindowHost


def build_params_tab(win: "InferWindowHost"):
    """参数 Tab — 音高阈值，其后是缓冲与响度参数。"""
    params = win.runtime_params
    w = QWidget()
    g = form_grid(w)
    r = 0

    # ── 音高阈值（AstraF0）──
    win.f0_threshold_slider, f0_threshold_label = create_slider_row(
        0.01, 0.10, 0.01,
        params.f0.astraf0_confidence_threshold, fmt=".2f",
    )
    win.f0_threshold_slider.setToolTip(bindings.F0_THRESHOLD_TOOLTIP)
    r = add_row(g, r, row_label("音高"), win.f0_threshold_slider, f0_threshold_label)

    # ── 窗口（extra_time：上下文长度；存档单位秒，标签显示毫秒）──
    win.extra_time_slider, extra_time_label = create_slider_row(
        0.10, 5.0, 0.10, params.buffer.extra_time, fmt=".0f", factor=1000,
    )
    win.extra_time_slider.setToolTip(
        "额外上下文长度（毫秒）：模型每次能看到的历史音频。越长越稳、计算量越大；"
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
