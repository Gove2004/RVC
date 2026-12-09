"""设备 Tab — 推理显卡 / 音频驱动 / 输入输出设备 / 输出音量。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：
    推理显卡   [显卡]              [刷新]
    音频驱动   [驱动]              [刷新]
    输入设备   [麦克风]      [采样率]
    输出设备   [主输出]           [副输出]
    输出音量   [滑条]              [数值]

输入/输出设备两行是一对并排控件、这行又没有数值，所以跨「控件列 + 尾部列」铺满：
尾部列留着只会变成一条无意义的空白。采样率那格给的比例更宽（它要显示
「模型采样率：40000」这种长文案）。

刷新按钮与输出音量的数值同占尾部列（80px）：右边缘与「音色 / 参数 / 融合」页签的
数值标签对齐，切页签时右边界不跳动。

「刷新」两行各一个：显卡刷新重新探测 CUDA 设备（torch 就绪后才有列表），
音频驱动刷新走 PortAudio 全量重扫。两者互不相干，所以按钮也各自独立。
"""
from PySide6.QtWidgets import QPushButton, QSizePolicy, QWidget

from gui.styles import ButtonStyles
from gui.view.widgets import (
    ElidedCombo, add_row, create_slider_row, elide_contents, form_grid, pair,
    row_label,
)


# 采样率两条选项的初始文案（引擎启动后由 lifecycle 回写成带真实采样率的文本）
SR_PLACEHOLDER = ("模型采样率：—", "设备采样率：—")


def _refresh_button() -> QPushButton:
    """刷新按钮 — 填满尾部列。

    横向用 Minimum 而不是 Fixed：Fixed 只占文字宽（约 58px），在 80px 的列里
    会空出一截，右边缘与同列的数值标签对不上。
    """
    btn = QPushButton("刷新")
    btn.setStyleSheet(ButtonStyles.secondary())
    btn.setSizePolicy(QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Fixed)
    return btn


def build_device_tab(win):
    w = QWidget()
    g = form_grid(w)
    r = 0

    # ── 推理显卡（多卡机器选卡）──
    # 列表在引擎预热线程里探测后回填（torch 晚加载，见 window._populate_gpu_combo）；
    # 此处的占位项保证控件无条件存在，避免契约里出现「有时有有时无」的属性。
    win.gpu_combo = elide_contents(ElidedCombo())
    win.gpu_combo.addItem("GPU 0")
    win.gpu_combo.setToolTip(
        "推理使用的 NVIDIA GPU（多卡机器）。\n"
        "切换后需重启程序生效：模型权重与 CUDA Graph 已按当前显卡驻留。"
    )
    win.gpu_refresh_btn = _refresh_button()
    win.gpu_refresh_btn.setToolTip("重新探测本机显卡（torch 加载完成后才有列表）")
    r = add_row(g, r, row_label("推理显卡"), win.gpu_combo, win.gpu_refresh_btn)

    # ── 音频驱动（刷新按钮由 window 在 device_catalog 就绪后连信号）──
    win.hostapi_combo = elide_contents(ElidedCombo())
    win.hostapi_combo.currentTextChanged.connect(win._ha_changed)
    win.refresh_btn = _refresh_button()
    r = add_row(g, r, row_label("音频驱动"), win.hostapi_combo, win.refresh_btn)

    # ── 输入设备（麦克风 + 采样率）──
    # 采样率与麦克风同排：它只影响输入流的取样口径，和下面的输出设备无关。
    # userData 存语义值（model/device），项文案启动后由 lifecycle 回写成带真实
    # 采样率的文本（「模型采样率：40000」/「设备采样率：48000」）；收集/回填都
    # 按 userData，所以文案怎么改都不影响存档。
    # 比例 1:1.5：采样率那格要放下「模型采样率：40000」，与麦克风等宽会被省略。
    win.input_combo = elide_contents(ElidedCombo())
    win.input_combo.setToolTip("麦克风（输入设备）")
    win.sr_combo = elide_contents(ElidedCombo())
    win.sr_combo.addItem(SR_PLACEHOLDER[0], "model")
    win.sr_combo.addItem(SR_PLACEHOLDER[1], "device")
    win.sr_combo.setMinimumHeight(28)
    win.sr_combo.setToolTip("模型采样率：流按模型原生采样率跑；\n"
                            "设备采样率：按输入设备默认采样率跑（低采样率模型更省算力）。")
    r = add_row(g, r, row_label("输入设备"),
                pair(win.input_combo, win.sr_combo, ratios=(1, 1.5)), span=2)

    # ── 输出设备（主输出 + 副输出，等宽）──
    win.output_combo = elide_contents(ElidedCombo())
    win.output_combo.setToolTip("主输出设备（变声结果送这里）")
    win.output2_combo = elide_contents(ElidedCombo())
    win.output2_combo.setToolTip("副输出设备（可选；首项「不使用」= 只走主输出）")
    r = add_row(g, r, row_label("输出设备"),
                pair(win.output_combo, win.output2_combo), span=2)

    # ── 输出音量（volume；纯标量增益，1=原始，>1 放大，<1 衰减）──
    # 量程经 controller 下发（单源仍是 rvc.core.config，与热路径钳位同一常量）
    vol_min, vol_max = win.controller.volume_range
    win.volume_slider, volume_label = create_slider_row(
        vol_min, vol_max, 0.1, win.runtime_params.volume, fmt=".2f",
    )
    add_row(g, r, row_label("输出音量"), win.volume_slider, volume_label)

    return w
