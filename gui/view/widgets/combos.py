"""下拉框 — 宽度不跟随条目文字，放不下时用省略号收尾。

三件事都源于同一个矛盾：设备名天生很长（「麦克风阵列 (Intel® Smart Sound
Technology)」），而一行的宽度是有限的。

1. **最小宽度与文字脱钩**。QComboBox 的 minimumSizeHint 默认取最长条目文字宽，
   两个这样的下拉框并排，页签的最小宽度就是两者文字宽之和——窗口被顶到 950px。
   改成按固定字数（`MIN_CONTENTS_CHARS`）给最小宽度，再把水平策略设为
   `Ignored`，长文本就不参与布局最小尺寸。
2. **关着的框里用省略号收尾**。Qt 画非可编辑下拉框走 `CE_ComboBoxLabel`，它只
   按编辑区裁剪（`drawItemText` + clip），文字放不下时切在字形中间、也不给
   省略号，看上去像「右边还空着一片却不写了」。`ElidedCombo` 自己画这一层：
   先让样式画边框和箭头，再用 `elidedText` 画文本。
3. **展开的列表按最长条目加宽**。Qt 让弹出列表跟随框宽，于是长设备名点开也只
   看到省略号——而屏幕右侧大半是空的。每次弹出前把列表最小宽度设成最长条目宽。
"""
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import (
    QComboBox, QSizePolicy, QStyle, QStyleOptionComboBox, QStylePainter,
)

# 最小宽度按几个字符算：够显示「扬声器 (Real…」这类，又不至于把窗口撑开
MIN_CONTENTS_CHARS = 8

# 压到极限时每个下拉框至少留这么宽（再窄连箭头都放不下）
MIN_COMBO_WIDTH = 56

# 弹出列表里文字两侧的留白：贴着边框读起来太挤
_POPUP_PADDING = 24


class ElidedCombo(QComboBox):
    """关着时按省略号收尾、弹出时按最长条目加宽的下拉框。"""

    def paintEvent(self, event):
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        # 带图标或可编辑的形态没有现成的「一行文字」可替，交回 Qt 自己画
        if opt.editable or not opt.currentIcon.isNull():
            super().paintEvent(event)
            return

        painter = QStylePainter(self)
        painter.drawComplexControl(QStyle.CC_ComboBox, opt)
        rect = self.style().subControlRect(
            QStyle.CC_ComboBox, opt, QStyle.SC_ComboBoxEditField, self)
        text = self.fontMetrics().elidedText(
            opt.currentText, Qt.TextElideMode.ElideRight, rect.width())
        painter.drawItemText(rect, Qt.AlignLeft | Qt.AlignVCenter,
                             opt.palette, self.isEnabled(), text)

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
