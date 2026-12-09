"""音色 Tab — 模型路径 / 音域映射（原声、模型、拐点）/ 性别因子。"""
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QWidget, QGridLayout, QLabel, QComboBox

from gui.view.widgets import create_slider_row, RangeSlider, PathPickerButton

if TYPE_CHECKING:
    from gui.view.contracts import InferWindowHost


def _range_row(min_val, max_val, step, low_val, high_val,
               fmt=".0f", unit="Hz", label_w=80):
    """创建「双滑块范围 + 自动格式化值标签」，返回 (range_slider, label)。"""
    rs = RangeSlider(min_val, max_val, step, low_val, high_val, fmt=fmt, unit=unit)
    lbl = QLabel()
    lbl.setFixedWidth(label_w)
    lbl.setAlignment(Qt.AlignCenter)

    def _fmt(low, high):
        return f"{low:{fmt}}-{high:{fmt}}{unit}"

    lbl.setText(_fmt(rs.low(), rs.high()))
    rs.rangeChanged.connect(lambda low, high: lbl.setText(_fmt(low, high)))
    return rs, lbl


def build_timbre_tab(win: "InferWindowHost"):
    """音色 Tab — 模型路径 / 原声音域 / 模型音域 / 拐点 / 性别因子。"""
    params = win.runtime_params
    w = QWidget()
    g = QGridLayout(w)
    g.setSpacing(6)
    g.setContentsMargins(8, 8, 8, 8)
    g.setColumnStretch(0, 4)
    g.setColumnStretch(1, 13)
    g.setColumnStretch(2, 3)
    r = 0

    # ── 模型路径 + 特征器 ──
    # 路径由按钮自带（path()），不另存 win.model_path 平行字段；
    # 参数绑定里 model_path 走 PATH 方式直接读按钮。
    win.model_path_btn = PathPickerButton(
        win, title="选择模型", filter_str="模型 (*.pth)",
        placeholder="选择模型...",
        base_dir=lambda: win.controller.models_dir,
    )

    win.hubert_combo = QComboBox()
    win.hubert_combo.addItems(win.controller.hubert_variants)
    win.hubert_combo.setMinimumHeight(28)
    win.hubert_combo.setToolTip("此模型训练时用的特征器（base=原版 hubert_base，chinese=腾讯中文 hubert，ktum=KtUltraMorph 自训练版）。训练与推理必须一致，选错会变噪音。")
    win.hubert_combo.setMaximumWidth(90)

    g.addWidget(QLabel("模型路径"), r, 0)
    g.addWidget(win.model_path_btn, r, 1)
    g.addWidget(win.hubert_combo, r, 2)
    r += 1

    # ── 原声音域 ──
    win.pitch_map_src_range, pitch_map_src_label = _range_row(
        10.0, 1000.0, 10.0,
        params.voice.pitch_map_src_min, params.voice.pitch_map_src_max,
        fmt=".0f", unit="Hz",
    )
    win.pitch_map_src_range.setToolTip(
        "原声（输入）音域。低于下限的帧按清音处理，高于上限的帧走上尾饱和。"
        "设窄了会把正常音高判成越界。")
    g.addWidget(QLabel("原声音域"), r, 0)
    g.addWidget(win.pitch_map_src_range, r, 1)
    g.addWidget(pitch_map_src_label, r, 2)
    r += 1

    # ── 模型音域 ──
    win.pitch_map_dst_range, pitch_map_dst_label = _range_row(
        10.0, 1000.0, 10.0,
        params.voice.pitch_map_dst_min, params.voice.pitch_map_dst_max,
        fmt=".0f", unit="Hz",
    )
    win.pitch_map_dst_range.setToolTip(
        "目标（模型）音域。上限即模型能力边界，输出永不越过它；"
        "下限决定变声后整体音高。")
    g.addWidget(QLabel("模型音域"), r, 0)
    g.addWidget(win.pitch_map_dst_range, r, 1)
    g.addWidget(pitch_map_dst_label, r, 2)
    r += 1

    # ── 拐点（上尾余量，半音）──
    # 主体线性段顶端停在模型音域上限以下多少：0 = 越过原声上限后音高不再上升
    # （等于硬钳制），越大过渡越平缓、但整体音高被压得越低。
    win.pitch_map_knee_slider, pitch_map_knee_label = create_slider_row(
        0.0, 6.0, 0.25, params.voice.pitch_map_knee, fmt=".2f", unit=" 半音",
    )
    win.pitch_map_knee_slider.setToolTip(
        "拐点：模型音域上限往下留多少半音给高音做饱和过渡。\n"
        "0 = 到顶就停（音高不再上升，听感接近钳制）；越大越平缓，"
        "但主体段可用宽度被挤压、整体音高会更低。")
    g.addWidget(QLabel("拐点"), r, 0)
    g.addWidget(win.pitch_map_knee_slider, r, 1)
    g.addWidget(pitch_map_knee_label, r, 2)
    r += 1

    # ── 性别因子（formant）──
    # 量程经 controller 下发（单源 rvc.core.config，View 不直接 import rvc 常量）。
    # 「下次启动生效」：启动时全量程预捕获合成器图，运行中松开滑条（提交）停止
    # 转换、不自动重启（见 lifecycle._on_formant_committed）。
    f_min, f_max = win.controller.formant_range
    win.formant_slider, formant_label = create_slider_row(f_min, f_max, 0.05, params.voice.formant, fmt="+.2f")
    win.formant_slider.setToolTip(
        "性别因子（共振峰偏移）：下次启动生效。变声运行中松开滑条会停止转换，需再点「变声」应用新值。"
        "数值为半音，正数偏女、负数偏男。")
    g.addWidget(QLabel("性别因子"), r, 0)
    g.addWidget(win.formant_slider, r, 1)
    g.addWidget(formant_label, r, 2)
    r += 1

    return w
