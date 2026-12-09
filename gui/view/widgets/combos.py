"""下拉框宽度策略 — 最小宽度不跟随条目文字。

QComboBox 的 minimumSizeHint 默认取「最长条目文字宽」，而设备名天生很长
（「扬声器 (Realtek(R) Audio)」「麦克风阵列 (Intel® Smart Sound Technology)」）。
两个这样的下拉框并排，页签的最小宽度就是两者文字宽之和——窗口被顶到 950px，
右边一大片空白，用户看到的是「窗口莫名很宽」。

改成按固定字数（`MIN_CONTENTS_CHARS`）给最小宽度：窗口能缩回正常尺寸，长设备名
在框内省略，完整名称由下拉列表展示。需要看当前选中项全名时补一条 tooltip。
"""
from PySide6.QtWidgets import QComboBox

# 最小宽度按几个字符算：够显示「扬声器 (Real…」这类，又不至于把窗口撑开
MIN_CONTENTS_CHARS = 8


def elide_contents(combo: QComboBox, min_chars: int = MIN_CONTENTS_CHARS) -> QComboBox:
    """让下拉框的最小宽度与条目文字长度脱钩（长文本在框内省略）。"""
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    combo.setMinimumContentsLength(min_chars)
    return combo
