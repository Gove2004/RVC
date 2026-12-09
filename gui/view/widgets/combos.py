"""下拉框 — 文本占满整行，宽度不跟随条目文字。

两件事都源于同一个矛盾：设备名天生很长（「麦克风阵列 (Intel® Smart
Technology)」），而一行的宽度是有限的。

**最小宽度与文字脱钩**。QComboBox 的 minimumSizeHint 默认取最长条目文字宽，
两个这样的下拉框并排，页签的最小宽度就是两者文字宽之和——窗口被顶到 950px。
改成按固定字数（`MIN_CONTENTS_CHARS`）给最小宽度，再把水平策略设为 `Ignored`，
长文本就不参与布局最小尺寸，放不下时由样式表里的内边距决定切在哪。

**弹出列表按最长条目加宽**。Qt 让弹出列表跟随框宽，于是长设备名点开也只能看到
省略号——而屏幕右侧大半是空的。每次弹出前把列表最小宽度设成最长条目宽。

框内文本用 Qt 自己的绘制（`CE_ComboBoxLabel`）：它在编辑区边界处硬裁。这条边界
由样式表决定，`QComboBox::drop-down { width: 0 }` 之后编辑区一直延伸到右内边距，
左右留白对称，不会出现「右边空着一大片却不写」。
"""
from PySide6.QtWidgets import QComboBox, QSizePolicy

# 最小宽度按几个字符算：够显示「扬声器 (Real…」这类，又不至于把窗口撑开
MIN_CONTENTS_CHARS = 8

# 压到极限时每个下拉框至少留这么宽（再窄连一行字都放不下）
MIN_COMBO_WIDTH = 56

# 弹出列表里文字两侧的留白：贴着边框读起来太挤
_POPUP_PADDING = 24


class ComboBox(QComboBox):
    """弹出列表按最长条目加宽的下拉框。

    箭头由样式表去掉（见 `gui/styles/theme.py`），框内文本因此能占到右内边距。
    """

    def showPopup(self):
        self._widen_popup_to_widest_item()
        super().showPopup()

    def _widen_popup_to_widest_item(self) -> None:
        """把弹出列表撑到最长条目宽（受屏幕可用宽度约束）。

        Qt 的列表宽度默认跟随下拉框，长设备名点开也只能看到省略号。
        """
        view = self.view()
        fm = view.fontMetrics()
        widest = max((fm.horizontalAdvance(self.itemText(i))
                      for i in range(self.count())), default=0)
        if widest <= 0:
            return
        limit = self.width()
        screen = self.screen()
        if screen is not None:
            limit = max(limit, screen.availableGeometry().width() - 80)
        view.setMinimumWidth(min(widest + _POPUP_PADDING, limit))


def elide_contents(combo: QComboBox, min_chars: int = MIN_CONTENTS_CHARS) -> QComboBox:
    """让下拉框的最小宽度与条目文字长度脱钩。

    水平 `Ignored` 让 `minimumSizeHint` 不再参与布局最小尺寸——否则两个下拉框
    并排就等于给窗口设了 900px 的下限（设备名一长就顶死）。
    """
    combo.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    combo.setMinimumContentsLength(min_chars)
    combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
    combo.setMinimumWidth(MIN_COMBO_WIDTH)
    return combo
