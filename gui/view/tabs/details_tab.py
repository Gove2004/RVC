"""详情 Tab — 整页模型信息查看器。

页面上没有任何按钮或标签：正文就是输入器本身。点任意位置弹文件选择框，
选好即在原处显示解析结果（可上下滚动、可复制），再点一次就是重新选择。
业务逻辑经 `ModelToolController`，耗时操作在 `ToolRunner` 后台线程执行。
"""
from pathlib import Path

from PySide6.QtWidgets import QWidget, QVBoxLayout

from gui.controller.tool_controller import run_tool_async
from gui.view.widgets import ClickableTextView

# 未选模型时的占位文案（同时是 tooltip）
PLACEHOLDER = "点击此处选择模型文件（再次点击可重新选择）"


def build_details_tab(win) -> QWidget:
    w = QWidget()
    v = QVBoxLayout(w)
    v.setSpacing(6)
    v.setContentsMargins(8, 8, 8, 8)

    # 整页视图：本身既是「选择器」也是「展示区」，不另设路径行与信息区。
    win.inspect_view = ClickableTextView(
        win, title="选择模型文件", filter_str="模型 (*.pth)",
        placeholder=PLACEHOLDER,
        base_dir=lambda: win.controller.models_dir,
    )
    win.inspect_view.pathChanged.connect(
        lambda path: _run_inspect(win) if path.strip() else None
    )
    v.addWidget(win.inspect_view)
    return w


def _run_inspect(win):
    path = win.inspect_view.path().strip()
    if not path:
        win.show_warning("请选择模型文件")
        return
    if not Path(path).exists():
        win.show_warning("文件不存在")
        return
    win.inspect_view.show_text("加载中...")
    run_tool_async(win, win.model_tools.inspect_model, path,
                   on_done=lambda ok, msg: _on_inspect_done(win, ok, msg))


def _on_inspect_done(win, success, result):
    if success:
        win.inspect_view.show_text(result)
    else:
        win.inspect_view.show_text(f"解析失败：{result}")
