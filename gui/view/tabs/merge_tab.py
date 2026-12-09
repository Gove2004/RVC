"""融合 Tab — 模型合并：两个模型按比例融合为一个新模型。

版式（三列：标签 | 控件 | 尾部，见 `gui/view/widgets/grid.py`）：
    模型       [模型 A] [模型 B]
    融合比例   [滑条]            百分比
    输出       [输出名]          [开始]

业务逻辑经 `ModelToolController`，耗时操作在 `ToolRunner` 后台线程执行。
"""
import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QLineEdit, QMessageBox, QPushButton, QSlider, QWidget

from gui.controller.tool_controller import run_tool_async
from gui.styles import ButtonStyles, Layout
from gui.styles.colors import Colors
from gui.view.widgets import (
    VALUE_WIDTH, PathPickerButton, add_row, form_grid, pair, row_label,
)


def build_merge_tab(win) -> QWidget:
    w = QWidget()
    g = form_grid(w)
    r = 0

    # ── 模型 A / 模型 B（并排在控件列内，等宽）──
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
    # 跨列铺满：这一行没有数值，尾部列留着就是一条空白
    r = add_row(g, r, row_label("模型"), pair(win.merge_a, win.merge_b), span=2)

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

    # ── 输出模型名（落 assets/models/<名>.pth）+ 开始按钮 ──
    win.merge_name = QLineEdit("merged")
    win.merge_name.setPlaceholderText("输出模型名（不含 .pth）")
    win.merge_name.setMinimumHeight(32)
    win.merge_name.returnPressed.connect(lambda: _run_merge(win))

    win.btn_merge = QPushButton("开始")
    win.btn_merge.setMinimumHeight(32)
    win.btn_merge.setToolTip("按当前比例融合 A 与 B，保存到 assets/models/<名称>.pth")
    win.btn_merge.setStyleSheet(ButtonStyles.primary())
    win.btn_merge.clicked.connect(lambda: _run_merge(win))
    r = add_row(g, r, row_label("输出"), win.merge_name, win.btn_merge)

    # ── 提示文本 ──
    win.merge_status = QLabel("")
    win.merge_status.setWordWrap(True)
    g.addWidget(win.merge_status, r, 0, 1, 3)
    r += 1

    _update_merge_label(win, win.merge_slider.value())

    g.setRowStretch(r, 1)
    return w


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
