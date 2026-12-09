"""融合 Tab — 模型合并：两个模型按比例融合为一个新模型。

业务逻辑经 `ModelToolController`，耗时操作在 `ToolRunner` 后台线程执行。
"""
import re
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QWidget, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSlider,
)

from gui.controller.tool_controller import run_tool_async
from gui.styles import ButtonStyles, Layout
from gui.styles.colors import Colors
from gui.view.widgets import PathPickerButton


def build_merge_tab(win) -> QWidget:
    w = QWidget()
    g = QGridLayout(w)
    g.setSpacing(6)
    g.setContentsMargins(8, 8, 8, 8)
    # 与「音色 / 参数」页签同一套列比例（col0=4 / col1=13 / col2=3），
    # 三个页签的滑块行因此逐像素对齐。
    g.setColumnStretch(0, 4)
    g.setColumnStretch(1, 13)
    g.setColumnStretch(2, 3)
    r = 0

    # ── 模型 A / 模型 B（并排两个路径按钮，自带文件对话框）──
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
    # A/B 等宽：grid 跨列 span 的 stretch 分配不精确（col2 只有 3 份），
    # 嵌套 HBox 才能保证两个按钮 1:1
    ab_row = QWidget()
    ab_h = QHBoxLayout(ab_row)
    ab_h.setContentsMargins(0, 0, 0, 0)
    ab_h.setSpacing(6)
    ab_h.addWidget(win.merge_a, 1)
    ab_h.addWidget(win.merge_b, 1)
    g.addWidget(QLabel("模型"), r, 0)
    g.addWidget(ab_row, r, 1, 1, 2)
    r += 1

    # ── 融合比例（A 的占比；B = 100 - A）──
    # 版式与「音色 / 参数」页签的滑块行完全一致：标签 | 滑块(col1) | 值(col2)。
    # 值列必须是定宽标签（同 create_slider_row 的 label_w=80）：定宽后三页签
    # 列宽一致，滑块拿到相同宽度与左边界；长度随内容变化的裸 QLabel 会以整段
    # 文本作为 minimumSizeHint，把 col2 挤掉、多余宽度全归滑块。
    win.merge_slider = QSlider(Qt.Orientation.Horizontal)
    win.merge_slider.setRange(0, 100)
    win.merge_slider.setValue(50)
    win.merge_slider.setFixedHeight(Layout.SLIDER_HEIGHT)
    win.merge_slider.valueChanged.connect(lambda v: _update_merge_label(win, v))

    win.merge_label = QLabel()
    win.merge_label.setFixedWidth(80)
    win.merge_label.setAlignment(Qt.AlignCenter)

    g.addWidget(QLabel("融合比例"), r, 0)
    g.addWidget(win.merge_slider, r, 1)
    g.addWidget(win.merge_label, r, 2)
    r += 1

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

    g.addWidget(QLabel("输出"), r, 0)
    g.addWidget(win.merge_name, r, 1)
    g.addWidget(win.btn_merge, r, 2)
    r += 1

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
