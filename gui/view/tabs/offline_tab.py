"""离线 Tab — 离线音频文件转换。

版式（自上而下）：
    文件   [输入文件]  [输出文件]
    [开始]  [监听]  [删除]
    提示文本（进度以文字形式附在末尾）

输出文件是可选的第二个路径选择器：选输入时自动填一条派生路径
（同目录 `<原名>_converted.wav`），想换地方就直接点它另存。派生值只覆盖
「用户没动过」的情况，手动改过之后就不再被输入变化冲掉。
"""
from PySide6.QtWidgets import (
    QWidget, QLabel, QPushButton, QGridLayout, QHBoxLayout, QSizePolicy,
)
from gui.controller.offline_controller import AUDIO_FILTER, default_output_path
from gui.styles import ButtonStyles
from gui.view.widgets import PathPickerButton, row_label

# 未选输入文件时输出按钮的占位文案（按钮很窄，只留最短的可辨文本）
OUTPUT_PLACEHOLDER = "输出文件"


def _on_input_picked(win, path: str) -> None:
    """选完输入文件后刷新输出路径——只在用户没手动改过输出时覆盖。"""
    derived = default_output_path(path)
    current = win.offline_output_btn.path()
    if current and current != win._offline_auto_output:
        return   # 用户自己选过输出位置，不抢
    win._offline_auto_output = derived
    win.offline_output_btn.set_path(derived, emit=False)


def _on_output_picked(win, path: str) -> None:
    """输出路径补全后缀（另存对话框在部分平台不会自动追加扩展名）。"""
    if path and not path.lower().endswith(".wav"):
        win.offline_output_btn.set_path(path + ".wav", emit=False)


def _pin_button_width(btn) -> None:
    """固定按钮宽度语义：统一最小宽（2 汉字 + 内边距）+ 横向可伸展。

    按钮宽度由布局（列 stretch）决定而不是由文案 intrinsic 宽度决定，
    这样 开始↔取消、监听↔停止 切换时列宽不会跳变。
    """
    btn.setMinimumWidth(btn.fontMetrics().horizontalAdvance("取消") + 32)
    btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)


def build_offline_tab(win):
    """3 行布局：文件（输入+输出）/ 按钮组 / 提示文本。"""
    w = QWidget()
    g = QGridLayout(w)
    g.setSpacing(6)
    g.setContentsMargins(8, 8, 8, 8)
    g.setColumnStretch(0, 0)
    g.setColumnStretch(1, 1)
    g.setColumnStretch(2, 1)
    r = 0

    # ── 文件行：输入 + 输出（两个路径选择器，地位对等）──
    win.offline_input_btn = PathPickerButton(
        win, title="选择输入文件", filter_str=AUDIO_FILTER,
        placeholder="输入文件",
    )
    win._offline_auto_output = ""
    win.offline_input_btn.pathChanged.connect(lambda p: _on_input_picked(win, p))

    win.offline_output_btn = PathPickerButton(
        win, title="选择输出文件", filter_str="WAV (*.wav)",
        placeholder=OUTPUT_PLACEHOLDER, mode="save",
        # 起始位置直接给派生路径：对话框带着 <原名>_converted.wav 打开
        base_dir=lambda: default_output_path(win.offline_input_btn.path()),
    )
    win.offline_output_btn.pathChanged.connect(lambda p: _on_output_picked(win, p))

    # 文件行是唯一不带尾部列的行：两个路径选择器要分掉全部宽度，
    # 没有「数值」可放（按钮组与提示文本各自跨满三列）。
    g.addWidget(row_label("文件"), r, 0)
    g.addWidget(win.offline_input_btn, r, 1)
    g.addWidget(win.offline_output_btn, r, 2)
    r += 1

    # ── 按钮组：开始 / 监听 / 删除（等宽，文案恒 2 字）──
    win.offline_button = QPushButton("开始")
    win.offline_button.setMinimumHeight(32)
    win.offline_button.setToolTip("开始离线转换（转换中点击取消）")
    win.offline_button.setStyleSheet(ButtonStyles.primary())
    win.offline_button.clicked.connect(win._toggle_offline)
    _pin_button_width(win.offline_button)

    win.offline_preview_btn = QPushButton("监听")
    win.offline_preview_btn.setMinimumHeight(32)
    win.offline_preview_btn.setToolTip("播放输出文件（播放中再点一次停止）")
    win.offline_preview_btn.clicked.connect(win.offline_conversion.toggle_preview)
    _pin_button_width(win.offline_preview_btn)

    win.offline_delete_btn = QPushButton("删除")
    win.offline_delete_btn.setMinimumHeight(32)
    win.offline_delete_btn.setToolTip("删除输出文件（移入回收站）")
    win.offline_delete_btn.setStyleSheet(ButtonStyles.danger())
    win.offline_delete_btn.clicked.connect(win.offline_conversion.delete_output)
    _pin_button_width(win.offline_delete_btn)

    btn_row = QWidget()
    btn_h = QHBoxLayout(btn_row)
    btn_h.setContentsMargins(0, 0, 0, 0)
    btn_h.setSpacing(6)
    for btn in (win.offline_button, win.offline_preview_btn, win.offline_delete_btn):
        btn_h.addWidget(btn, 1)
    g.addWidget(btn_row, r, 0, 1, 3)
    r += 1

    # ── 提示文本（进度以文字追加在末尾，不再单占一条进度条）──
    win.offline_status = QLabel("")
    win.offline_status.setWordWrap(True)
    win.offline_status.setMinimumHeight(28)
    g.addWidget(win.offline_status, r, 0, 1, 3)
    r += 1

    g.setRowStretch(r, 1)
    return w
