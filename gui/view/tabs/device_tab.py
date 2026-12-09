"""设备 Tab — 推理显卡 / 音频驱动 / 输入输出设备 / 输出音量。

版式（自上而下，标签 | 控件 A | 控件 B | 刷新）：
    推理显卡   [显卡]            [刷新]
    音频驱动   [驱动]            [刷新]
    输入设备   [麦克风] [采样率]
    输出设备   [主输出] [副输出]
    输出音量   [滑条]            [数值]

「刷新」两行各一个：显卡刷新重新探测 CUDA 设备（torch 就绪后才有列表），
音频驱动刷新走 PortAudio 全量重扫。两者互不相干，所以按钮也各自独立。
"""
from PySide6.QtWidgets import (
    QWidget, QGridLayout, QLabel, QComboBox,
    QPushButton, QSizePolicy,
)

from gui.styles import ButtonStyles
from gui.view.widgets import create_slider_row


def _label(text: str) -> QLabel:
    """行标签 — 宽度钉死在文字宽度（Maximum 不参与拉伸）。

    设备列表是后台异步填充的，窗口先出现后下拉框才就位；若标签列
    允许拉伸，网格重排时文本列会被撑宽。Maximum 让文本列恒为最宽
    标签的文字宽度，多余空间全部让给右侧控件列。
    """
    lbl = QLabel(text)
    lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return lbl


def _refresh_button() -> QPushButton:
    """刷新按钮 — Fixed 尺寸：只占文字宽度，不随列拉伸。"""
    btn = QPushButton("刷新")
    btn.setStyleSheet(ButtonStyles.secondary())
    btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return btn


def build_device_tab(win):
    w = QWidget()
    g = QGridLayout(w)
    g.setSpacing(6)
    g.setContentsMargins(8, 8, 8, 8)
    # 列 stretch 必须显式设置：全 0 时 Qt 把富余宽度分给布局外边距（内容整体居中，
    # 左右边缘各多出几十 px），而不是拉伸控件列——与其他页签观感不一致的根源。
    # 富余宽度平摊给两个控件列（col1/col2），标签列与刷新列只占自身内容宽。
    g.setColumnStretch(0, 0)
    g.setColumnStretch(1, 1)
    g.setColumnStretch(2, 1)
    g.setColumnStretch(3, 0)
    r = 0

    # ── 推理显卡（多卡机器选卡）──
    # 列表在引擎预热线程里探测后回填（torch 晚加载，见 window._populate_gpu_combo）；
    # 此处的占位项保证控件无条件存在，避免契约里出现「有时有有时无」的属性。
    win.gpu_combo = QComboBox()
    win.gpu_combo.addItem("GPU 0")
    win.gpu_combo.setToolTip(
        "推理使用的 NVIDIA GPU（多卡机器）。\n"
        "切换后需重启程序生效：模型权重与 CUDA Graph 已按当前显卡驻留。"
    )
    win.gpu_refresh_btn = _refresh_button()
    win.gpu_refresh_btn.setToolTip("重新探测本机显卡（torch 加载完成后才有列表）")
    g.addWidget(_label("推理显卡"), r, 0)
    g.addWidget(win.gpu_combo, r, 1, 1, 2)
    g.addWidget(win.gpu_refresh_btn, r, 3)
    r += 1

    # ── 音频驱动（刷新按钮由 window 在 device_catalog 就绪后连信号）──
    win.hostapi_combo = QComboBox()
    win.hostapi_combo.currentTextChanged.connect(win._ha_changed)
    win.refresh_btn = _refresh_button()
    g.addWidget(_label("音频驱动"), r, 0)
    g.addWidget(win.hostapi_combo, r, 1, 1, 2)
    g.addWidget(win.refresh_btn, r, 3)
    r += 1

    # ── 输入设备（麦克风 + 采样率）──
    # 采样率与麦克风同排：它只影响输入流的取样口径，和下面的输出设备无关。
    # userData 存语义值（model/device），项文案启动后由 lifecycle 回写成带真实
    # 采样率的文本（「模型 40000」/「设备 48000」）；收集/回填都按 userData。
    win.input_combo = QComboBox()
    win.input_combo.setToolTip("麦克风（输入设备）")
    win.sr_combo = QComboBox()
    win.sr_combo.addItem("模型", "model")
    win.sr_combo.addItem("设备", "device")
    win.sr_combo.setMinimumHeight(28)
    win.sr_combo.setToolTip("模型：流按模型采样率跑；设备：按输入设备默认采样率跑。")
    g.addWidget(_label("输入设备"), r, 0)
    g.addWidget(win.input_combo, r, 1)
    g.addWidget(win.sr_combo, r, 2)
    r += 1

    # ── 输出设备（主输出 + 副输出）──
    win.output_combo = QComboBox()
    win.output_combo.setToolTip("主输出设备（变声结果送这里）")
    win.output2_combo = QComboBox()
    win.output2_combo.setToolTip("副输出设备（可选；首项「不使用」= 只走主输出）")
    g.addWidget(_label("输出设备"), r, 0)
    g.addWidget(win.output_combo, r, 1)
    g.addWidget(win.output2_combo, r, 2)
    r += 1

    # ── 输出音量（volume；纯标量增益，1=原始，>1 放大，<1 衰减）──
    # 量程经 controller 下发（单源仍是 rvc.core.config，与热路径钳位同一常量）
    vol_min, vol_max = win.controller.volume_range
    win.volume_slider, volume_label = create_slider_row(
        vol_min, vol_max, 0.1, win.runtime_params.volume, fmt=".2f",
    )
    g.addWidget(_label("输出音量"), r, 0)
    g.addWidget(win.volume_slider, r, 1, 1, 2)
    g.addWidget(volume_label, r, 3)
    r += 1

    return w
