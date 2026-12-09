"""工具 Tab — 离线文件转换 + 模型融合，两件「跑完就出结果」的事放一页。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：

    离线文件   [输入文件]          [输出文件]
    离线操作   [开始] [监听] [删除]
    融合模型   [模型 A]            [模型 B]
    融合比例   [滑条]              百分比
    融合输出   [输出名]            [开始]
    提示区（离线进度一行、融合结果一行，没内容的那个不占高度）

两件工具都不参与实时链路，也不改运行参数，所以按「工具」而不是按「离线/融合」
分页：分两页时每页都只有两三行，中间还各留一条提示文本，加起来比一页还高。

输出文件是可选的第二个路径选择器：选输入时自动填一条派生路径
（同目录 `<原名>_converted.wav`），想换地方就直接点它另存。派生值只覆盖
「用户没动过」的情况，手动改过之后就不再被输入变化冲掉。
"""
import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QSizePolicy,
    QSlider, QVBoxLayout, QWidget,
)

from gui.controller.offline_controller import AUDIO_FILTER, default_output_path
from gui.controller.tool_controller import run_tool_async
from gui.styles import ButtonStyles, Layout
from gui.styles.colors import Colors
from gui.view.widgets import (
    VALUE_WIDTH, PathPickerButton, add_row, form_grid, pair, row_label,
)

# 未选输入文件时输出按钮的占位文案（按钮很窄，只留最短的可辨文本）
OUTPUT_PLACEHOLDER = "输出文件"


# ── 离线：路径派生 ──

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


# ── 页签装配 ──

def build_tools_tab(win):
    """五行控件：离线文件 / 离线操作 / 融合模型 / 融合比例 / 融合输出。"""
    w = QWidget()
    g = form_grid(w)
    r = 0

    # ── 离线文件：输入 + 输出（两个路径选择器，地位对等）──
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

    r = add_row(g, r, row_label("离线文件"),
                pair(win.offline_input_btn, win.offline_output_btn), span=2)

    # ── 离线操作：开始 / 监听 / 删除（等宽，文案恒 2 字）──
    win.offline_button = QPushButton("开始")
    win.offline_button.setMinimumHeight(28)
    win.offline_button.setToolTip("开始离线转换（转换中点击取消）")
    win.offline_button.setStyleSheet(ButtonStyles.primary())
    win.offline_button.clicked.connect(win._toggle_offline)
    _pin_button_width(win.offline_button)

    win.offline_preview_btn = QPushButton("监听")
    win.offline_preview_btn.setMinimumHeight(28)
    win.offline_preview_btn.setToolTip("播放输出文件（播放中再点一次停止）")
    win.offline_preview_btn.clicked.connect(win.offline_conversion.toggle_preview)
    _pin_button_width(win.offline_preview_btn)

    win.offline_delete_btn = QPushButton("删除")
    win.offline_delete_btn.setMinimumHeight(28)
    win.offline_delete_btn.setToolTip("删除输出文件（移入回收站）")
    win.offline_delete_btn.setStyleSheet(ButtonStyles.danger())
    win.offline_delete_btn.clicked.connect(win.offline_conversion.delete_output)
    _pin_button_width(win.offline_delete_btn)

    r = add_row(g, r, row_label("离线操作"),
                pair(win.offline_button, win.offline_preview_btn, win.offline_delete_btn),
                span=2)

    # ── 融合模型 A / B（并排在控件列内，等宽）──
    win.merge_a = PathPickerButton(
        win, title="选择模型 A", placeholder="模型 A...",
        base_dir=lambda: win.controller.models_dir,
    )
    win.merge_a.pathChanged.connect(lambda _: _update_merge_label(win, win.merge_slider.value()))
    win.merge_b = PathPickerButton(
        win, title="选择模型 B", placeholder="模型 B...",
        base_dir=lambda: win.controller.models_dir,
    )
    win.merge_b.pathChanged.connect(lambda _: _update_merge_label(win, win.merge_slider.value()))
    r = add_row(g, r, row_label("融合模型"), pair(win.merge_a, win.merge_b), span=2)

    # ── 融合比例（A 的占比；B = 100 - A）──
    # 比例值必须是定宽标签（同 create_slider_row 的 80px）：宽度随文本变化的裸
    # QLabel 会以整段文本作为最小宽，把尾部列挤宽、滑块与别的页签对不齐。
    win.merge_slider = QSlider(Qt.Orientation.Horizontal)
    win.merge_slider.setRange(0, 100)
    win.merge_slider.setValue(50)
    win.merge_slider.setFixedHeight(Layout.SLIDER_HEIGHT)
    win.merge_slider.valueChanged.connect(lambda v: _update_merge_label(win, v))

    win.merge_label = QLabel()
    win.merge_label.setFixedWidth(VALUE_WIDTH)
    win.merge_label.setAlignment(Qt.AlignCenter)
    r = add_row(g, r, row_label("融合比例"), win.merge_slider, win.merge_label)

    # ── 融合输出名（落 assets/models/<名>.pth）+ 开始按钮 ──
    win.merge_name = QLineEdit("merged")
    win.merge_name.setPlaceholderText("输出模型名（不含 .pth）")
    win.merge_name.setMinimumHeight(28)
    win.merge_name.returnPressed.connect(lambda: _run_merge(win))

    win.btn_merge = QPushButton("开始")
    win.btn_merge.setMinimumHeight(28)
    win.btn_merge.setToolTip("按当前比例融合 A 与 B，保存到 assets/models/<名称>.pth")
    win.btn_merge.setStyleSheet(ButtonStyles.primary())
    win.btn_merge.clicked.connect(lambda: _run_merge(win))
    r = add_row(g, r, row_label("融合输出"), win.merge_name, win.btn_merge)

    # ── 提示区：两件工具各一条，空的那条不占高度 ──
    # 共用一个网格行而不是各占一行：两页合并后每多一行就多 34px，而这两条
    # 提示永远不会同时有内容（离线转换和融合都在等引擎空闲）。
    win.offline_status = QLabel("")
    win.offline_status.setWordWrap(True)
    # 只占一行文字的高度：内容长了靠 wordWrap 自己往下撑，不用固定预留两行
    win.offline_status.setMinimumHeight(20)

    win.merge_status = QLabel("")
    win.merge_status.setWordWrap(True)
    win.merge_status.setVisible(False)

    status_box = QWidget()
    status_v = QVBoxLayout(status_box)
    status_v.setContentsMargins(0, 0, 0, 0)
    status_v.setSpacing(2)
    status_v.addWidget(win.offline_status)
    status_v.addWidget(win.merge_status)
    g.addWidget(status_box, r, 0, 1, 3)
    r += 1

    _update_merge_label(win, win.merge_slider.value())

    g.setRowStretch(r, 1)
    return w


# ── 融合：比例标签与执行 ──

def _update_merge_label(win, value: int):
    """刷新比例值标签 — 只显示百分比（宽 80px），完整模型名放 tooltip。

    模型名在上面两个路径按钮上已经可见，值标签不重复占用宽度。
    """
    a = Path(win.merge_a.path()).stem or "A"
    b = Path(win.merge_b.path()).stem or "B"
    win.merge_label.setText(f"{value}% / {100 - value}%")
    win.merge_label.setToolTip(f"{a}: {value}%    {b}: {100 - value}%")


def _set_merge_status(win, text: str, color: str = "") -> None:
    win.merge_status.setStyleSheet(f"color: {color};" if color else "")
    win.merge_status.setText(text)
    # 空文本时收起这一行：提示区是按行分配的，常驻空标签会白占一条高度
    win.merge_status.setVisible(bool(text))


def _run_merge(win):
    a = win.merge_a.path().strip()
    b = win.merge_b.path().strip()
    name = win.merge_name.text().strip()
    if not a or not b or not name:
        _set_merge_status(win, "请填写所有字段", Colors.ERROR)
        return
    # 输出名会拼进 MODELS_DIR 路径：只允许安全字符，防路径逃逸/覆盖目录外文件
    if not re.fullmatch(r"[\w\-]+", name):
        _set_merge_status(win, "名称只能包含中文、字母、数字、下划线和连字符", Colors.ERROR)
        return
    if not Path(a).exists():
        _set_merge_status(win, "模型 A 不存在", Colors.ERROR)
        return
    if not Path(b).exists():
        _set_merge_status(win, "模型 B 不存在", Colors.ERROR)
        return
    out = win.model_tools.merge_output_path(name)
    if Path(out).exists():
        answer = QMessageBox.question(
            win, "覆盖确认", f"同名模型已存在：\n{out}\n\n要覆盖它吗？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            _set_merge_status(win, "已取消，未覆盖现有模型", Colors.TEXT_SECONDARY)
            return
    ratio = win.merge_slider.value() / 100.0
    win.btn_merge.setEnabled(False)
    win.btn_merge.setStyleSheet(ButtonStyles.secondary())
    _set_merge_status(win, "融合中...", Colors.TEXT_SECONDARY)
    run_tool_async(win, win.model_tools.merge_models, a, b, ratio, out,
                   on_done=lambda ok, msg: _on_merge_done(win, ok, msg, out))


def _on_merge_done(win, success, message, out_path):
    win.btn_merge.setEnabled(True)
    win.btn_merge.setStyleSheet(ButtonStyles.primary())
    if success:
        _set_merge_status(win, f"完成：已保存到 {out_path}", Colors.SUCCESS)
    else:
        _set_merge_status(win, f"失败：{message}", Colors.ERROR)
