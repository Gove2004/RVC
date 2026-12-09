"""路径与文本展示控件 — 文件选择按钮、中间省略标签、整页可点击文本视图。"""
from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QResizeEvent, QTextCursor
from PySide6.QtWidgets import (
    QLabel, QPushButton, QFileDialog, QSizePolicy, QTextEdit, QWidget,
)

from gui.styles import ButtonStyles, Layout


class PathPickerButton(QPushButton):
    """路径选择按钮 — 自带文件对话框的路径控件。

    按钮文本显示所选文件名（未选时显示 placeholder），tooltip 显示完整路径；
    路径由控件自身持有（`path()` / `set_path()`），调用方不需要维护平行的
    字符串字段。

    音色页签的模型路径、离线页签的输入/输出文件、融合/详情页签的模型文件统一
    使用本控件，交互一致（点一下即弹选择框）。不要退回「只读文本框 + 浏览按钮」
    两件套——那是两个控件同步一份状态。

    `mode="save"` 走另存对话框：起始位置可以是一个完整文件路径（由 base_dir
    提供），对话框会带着该文件名打开，用来给「输出文件」预填派生路径。
    """

    pathChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None, *, title: str = "选择文件",
                 filter_str: str = "PyTorch (*.pth)", placeholder: str = "选择文件...",
                 base_dir: str | Callable[[], str] | None = None,
                 mode: str = "open") -> None:
        super().__init__(placeholder, parent)
        self._placeholder = placeholder
        self._title = title
        self._filter = filter_str
        # base_dir 允许传 callable：起始目录可能来自惰性构造的 controller
        self._base_dir = base_dir
        self._mode = mode
        self._path = ""
        self.setMinimumHeight(Layout.BTN_HEIGHT_NORMAL)
        # 水平 Ignored：按钮文本是文件路径，天生的长 → 用 sizeHint 会让窗口
        # 最小宽跟着路径长度走。宽度完全交给布局分配，文本在按钮内省略。
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setStyleSheet(ButtonStyles.path_button())
        self.setToolTip(self._idle_tooltip())
        self.clicked.connect(self._pick)

    def _idle_tooltip(self) -> str:
        return f"点击{self._placeholder.rstrip('.')}"

    def _pick(self) -> None:
        base = self._base_dir() if callable(self._base_dir) else (self._base_dir or "")
        if self._mode == "save":
            path, _ = QFileDialog.getSaveFileName(self, self._title, str(base), self._filter)
        else:
            path, _ = QFileDialog.getOpenFileName(self, self._title, str(base), self._filter)
        if path:
            self.set_path(path)

    def path(self) -> str:
        """当前选中的完整路径（未选择时为空串）。"""
        return self._path

    def set_path(self, path: str, *, emit: bool = True) -> None:
        """程序化设置路径（配置回填 / 清空）；emit=False 时不触发 pathChanged。"""
        self._path = path or ""
        if self._path:
            self.setText(Path(self._path).name)
            self.setToolTip(self._path)
        else:
            self.setText(self._placeholder)
            self.setToolTip(self._idle_tooltip())
        if emit:
            self.pathChanged.emit(self._path)


class ClickableTextView(QTextEdit):
    """整页可点击的只读文本视图 — 点任意位置即弹文件选择框。

    用来做「选中即展示」的模型信息页：页面上不摆任何按钮/标签，正文就是控件
    本身（可滚动、可复制）。按下鼠标直接开对话框，不调父类，于是不会出现
    「点一下只是挪光标」的空动作；再点一次就是重选。
    """

    pathChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None, *, title: str = "选择文件",
                 filter_str: str = "PyTorch (*.pth)", placeholder: str = "选择文件...",
                 base_dir: str | Callable[[], str] | None = None) -> None:
        super().__init__(parent)
        self._title = title
        self._filter = filter_str
        self._base_dir = base_dir
        self._path = ""
        self.setReadOnly(True)
        self.setPlaceholderText(placeholder)
        self.setToolTip(placeholder)

    def path(self) -> str:
        """当前选中的完整路径（未选择时为空串）。"""
        return self._path

    def set_path(self, path: str, *, emit: bool = True) -> None:
        """程序化设置路径（不改正文，正文由调用方按解析结果填写）。"""
        self._path = path or ""
        if emit:
            self.pathChanged.emit(self._path)

    def show_text(self, text: str) -> None:
        """显示正文（纯文本，保留换行与缩进），并把视图滚回顶部。"""
        self.setPlainText(text)
        self.moveCursor(QTextCursor.MoveOperation.Start)

    def mousePressEvent(self, event) -> None:
        """单击 = 重新选择文件（不调用父类，避免只移动光标）。"""
        base = self._base_dir() if callable(self._base_dir) else (self._base_dir or "")
        path, _ = QFileDialog.getOpenFileName(self, self._title, str(base), self._filter)
        if path:
            self.set_path(path)


class ElidedLabel(QLabel):
    """单行只读文本标签 — 超宽时按中间省略号截断，完整内容放在 tooltip。

    用于展示「由其它输入派生、用户不可编辑」的路径/结果文本：既不使用输入框
    （不可编辑，视觉上也不是输入控件），又不会因文本过长把所在页签撑宽
    （sizeHint 被 Ignored，宽度完全跟随布局分配）。
    """

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full = text or ""
        self.setToolTip(self._full)
        self._relayout()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._relayout()

    def _relayout(self) -> None:
        fm = self.fontMetrics()
        width = max(0, self.width() - 2)
        super().setText(fm.elidedText(self._full, Qt.TextElideMode.ElideMiddle, width))
