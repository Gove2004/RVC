"""音色 Tab — 模型路径 / 音域映射（原声、目标、拐点）/ 共振（性别因子）。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：
    模型  [路径按钮]        [特征器]
    原声  [双滑块]          数值
    目标  [双滑块]          数值
    拐点  [滑条]            数值
    共振  [滑条]            数值

路径按钮占控件列（左边界与四行滑条同一条竖线），特征器占尾部列（右边界与数值
标签同一条竖线）——它是这个模型自带的属性，不是一行的结果值，但宽度上正好与
尾部列对齐，视觉上不会多出第三条竖线。
"""
from typing import TYPE_CHECKING

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QWidget

from gui.view.widgets import (
    ComboBox, PathPickerButton, RangeSlider, add_row, create_slider_row,
    form_grid, row_label, value_text, value_width,
)

if TYPE_CHECKING:
    from gui.view.contracts import InferWindowHost


def _range_row(min_val, max_val, step, low_val, high_val,
               fmt=".0f", unit="Hz"):
    """创建「双滑块范围 + 自动格式化值标签」，返回 (range_slider, label)。

    值标签只写两个端点（「100-500」），单位交给 RangeSlider 的 tooltip；宽度用
    `value_width()`（7 个数字字符），正好是「100-500」的长度。
    """
    rs = RangeSlider(min_val, max_val, step, low_val, high_val, fmt=fmt, unit=unit)
    lbl = QLabel()
    lbl.setFixedWidth(value_width())
    lbl.setAlignment(Qt.AlignCenter)

    def _fmt(low, high):
        return value_text(f"{low:{fmt}}-{high:{fmt}}")

    lbl.setText(_fmt(rs.low(), rs.high()))
    rs.rangeChanged.connect(lambda low, high: lbl.setText(_fmt(low, high)))
    return rs, lbl


def build_timbre_tab(win: "InferWindowHost"):
    """音色 Tab — 模型路径 / 原声 / 目标 / 拐点 / 共振。"""
    params = win.runtime_params
    w = QWidget()
    g = form_grid(w)
    r = 0

    # ── 模型（路径按钮）+ 特征器 ──
    # 路径由按钮自带（path()），不另存 win.model_path 平行字段；
    # 参数绑定里 model_path 走 PATH 方式直接读按钮。
    win.model_path_btn = PathPickerButton(
        win, title="选择模型", filter_str="模型 (*.pth)",
        placeholder="选择模型...",
        base_dir=lambda: win.controller.models_dir,
    )

    win.hubert_combo = ComboBox()
    win.hubert_combo.addItems(win.controller.hubert_variants)
    win.hubert_combo.setMinimumHeight(28)
    win.hubert_combo.setToolTip(
        "此模型训练时用的特征器，训练与推理必须一致，选错会变噪音：\n"
        "contentvec = 官方 v2 ContentVec（默认，旧 base 权重与它相同）\n"
        "chinese = 腾讯中文 hubert\n"
        "ktum = KtUltraMorph 自训练版")
    # 宽度 = 尾部列宽：与四行数值标签共用一条竖线。代价是 "chinese" 只剩
    # "chi…"，全名与说明在 tooltip 上。
    win.hubert_combo.setFixedWidth(value_width())
    r = add_row(g, r, row_label("模型"), win.model_path_btn, win.hubert_combo)

    # ── 原声（输入音域）──
    win.pitch_map_src_range, pitch_map_src_label = _range_row(
        10.0, 1000.0, 10.0,
        params.voice.pitch_map_src_min, params.voice.pitch_map_src_max,
        fmt=".0f", unit="Hz",
    )
    win.pitch_map_src_range.setToolTip(
        "原声（输入）音域（Hz）。低于下限的帧按清音处理，高于上限的帧走上尾饱和。"
        "设窄了会把正常音高判成越界。")
    r = add_row(g, r, row_label("原声"),
                win.pitch_map_src_range, pitch_map_src_label)

    # ── 目标（模型音域）──
    win.pitch_map_dst_range, pitch_map_dst_label = _range_row(
        10.0, 1000.0, 10.0,
        params.voice.pitch_map_dst_min, params.voice.pitch_map_dst_max,
        fmt=".0f", unit="Hz",
    )
    win.pitch_map_dst_range.setToolTip(
        "目标（模型）音域（Hz）。上限即模型能力边界，输出永不越过它；"
        "下限决定变声后整体音高。")
    r = add_row(g, r, row_label("目标"),
                win.pitch_map_dst_range, pitch_map_dst_label)

    # ── 拐点（主体段最高音高，绝对值 Hz）──
    # 量程跟着模型音域走：拐点高于模型上限就没意义（等于硬钳制），低于下限则
    # 主体段没有宽度。滑条贴着这两个边界，用户不用记 720 这个数。
    win.pitch_map_top_slider, pitch_map_top_label = create_slider_row(
        params.voice.pitch_map_dst_min, params.voice.pitch_map_dst_max, 10.0,
        params.voice.pitch_map_top_hz, fmt=".0f",
    )
    win.pitch_map_top_slider.setToolTip(
        "拐点：主体线性段的最高音高（绝对值，Hz）。再高的帧走指数饱和，"
        "音高继续上升但被压在模型上限以下，所以输出永远不会超限。\n"
        "量程跟着上面的模型音域走。贴着上限 = 到顶就停（听感接近钳制）；"
        "往下调则过渡更平缓，但整体音高会被压低。")
    win.pitch_map_dst_range.rangeChanged.connect(
        lambda low, high: win.pitch_map_top_slider.set_range(low, high))
    r = add_row(g, r, row_label("拐点"),
                win.pitch_map_top_slider, pitch_map_top_label)

    # ── 共振（性别因子 / formant）──
    # 量程经 controller 下发（单源 rvc.core.config，View 不直接 import rvc 常量）。
    # 「下次启动生效」：启动时全量程预捕获合成器图，运行中松开滑条（提交）停止
    # 转换、不自动重启（见 lifecycle._on_formant_committed）。
    f_min, f_max = win.controller.formant_range
    win.formant_slider, formant_label = create_slider_row(f_min, f_max, 0.05, params.voice.formant, fmt="+.2f")
    win.formant_slider.setToolTip(
        "性别因子（共振峰偏移）：下次启动生效。变声运行中松开滑条会停止转换，需再点「变声」应用新值。"
        "数值为半音，正数偏女、负数偏男。")
    add_row(g, r, row_label("共振"), win.formant_slider, formant_label)

    return w
