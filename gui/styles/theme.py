"""全局主题 — QPalette + 全局 QSS 样式表。

所有颜色取自 Colors 类，布局尺寸取自 Layout 类，避免硬编码分散在多处。

用法:
    from gui.styles import apply_theme
    apply_theme(app)
"""
from PySide6.QtGui import QPalette, QColor
from PySide6.QtWidgets import QApplication

from gui.styles.colors import Colors
from gui.styles.layout import Layout


def _build_palette() -> QPalette:
    """构建 Windows 11 深色模式 QPalette。"""
    pal = QPalette()

    # 背景层
    pal.setColor(QPalette.ColorRole.Window, QColor(Colors.WINDOW_BG))
    pal.setColor(QPalette.ColorRole.Base, QColor(Colors.INPUT_BG))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(Colors.ALTERNATE_BG))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(Colors.TOOLTIP_BG))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(Colors.TEXT_WHITE))

    # 文字
    pal.setColor(QPalette.ColorRole.WindowText, QColor(Colors.TEXT_WHITE))
    pal.setColor(QPalette.ColorRole.Text, QColor(Colors.TEXT_INPUT))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(Colors.TEXT_WHITE))
    pal.setColor(QPalette.ColorRole.BrightText, QColor(Colors.TEXT_WHITE))

    # 控件
    pal.setColor(QPalette.ColorRole.Button, QColor(Colors.SECONDARY))

    # 强调色（Windows Blue）
    pal.setColor(QPalette.ColorRole.Highlight, QColor(Colors.PRIMARY))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(Colors.TEXT_WHITE))
    pal.setColor(QPalette.ColorRole.Link, QColor(Colors.LINK))

    # 禁用态
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, QColor(Colors.DISABLED_TEXT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, QColor(Colors.DISABLED_TEXT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, QColor(Colors.DISABLED_TEXT))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Button, QColor(Colors.DISABLED_BG))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor(Colors.INPUT_BG))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(Colors.DISABLED_HIGHLIGHT))

    return pal


def _qss_groupbox() -> str:
    return """
        /* GroupBox */
        QGroupBox {
            font-weight: bold;
            margin-top: 6px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 8px;
            padding: 0 3px;
        }
    """


def _qss_slider() -> str:
    return f"""
        /* Slider（高度与 widgets 的 setFixedHeight 单源 Layout.SLIDER_HEIGHT）*/
        QSlider {{
            height: {Layout.SLIDER_HEIGHT}px;
        }}
        QSlider::groove:horizontal {{
            height: 4px;
            margin: 0 6px;
            background: {Colors.BORDER};
            border-radius: 2px;
        }}
        QSlider::handle:horizontal {{
            width: 12px;
            height: 12px;
            margin: -4px 0;
            padding: 0px;
            background-color: {Colors.PRIMARY};
            border: 1px solid {Colors.INPUT_BG};
            border-radius: 2px;
        }}
    """


def _qss_inputs() -> str:
    r = Layout.RADIUS_NORMAL
    return f"""
        /* 输入控件 */
        QLineEdit, QSpinBox, QDoubleSpinBox, QTextEdit {{
            border: 1px solid {Colors.BORDER};
            border-radius: {r}px;
            background-color: {Colors.INPUT_BG};
            padding: 3px 6px;
            selection-background-color: {Colors.PRIMARY};
        }}
        QComboBox {{
            border: 1px solid {Colors.BORDER};
            border-radius: {r}px;
            background-color: {Colors.SECONDARY};
            color: {Colors.TEXT_PRIMARY};
            padding: 3px 6px;
        }}
        QComboBox:hover {{
            border-color: {Colors.PRIMARY};
        }}
        QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QTextEdit:focus {{
            border-color: {Colors.PRIMARY};
        }}
        /* 下拉框不带箭头：这套配色下箭头画出来和背景同色，看不见却仍占 22px，
           文本框里就凭空少掉一截宽度（长设备名被切得早）。去掉之后文本占到
           右内边距，左右留白对称；点框内任意位置照样展开。 */
        QComboBox::drop-down {{
            border: none;
            width: 0px;
        }}
        QComboBox::down-arrow {{
            image: none;
            width: 0px;
            height: 0px;
        }}
        QComboBox QAbstractItemView {{
            border: 1px solid {Colors.BORDER};
            background-color: {Colors.SECONDARY};
            selection-background-color: {Colors.PRIMARY};
            outline: none;
        }}
    """


def _qss_tabs() -> str:
    return f"""
        /* TabWidget */
        QTabWidget::pane {{
            border: 1px solid {Colors.BORDER};
            top: -1px;
        }}
        QTabBar::tab {{
            background-color: {Colors.WINDOW_BG};
            padding: 6px 14px;
            border: 1px solid {Colors.BORDER};
            border-bottom: none;
        }}
        QTabBar::tab:selected {{
            background-color: {Colors.SECONDARY};
        }}
        QTabBar::tab:hover:!selected {{
            background-color: {Colors.ALTERNATE_BG};
        }}
    """


def _qss_scrollbars() -> str:
    return f"""
        /* ScrollBar */
        QScrollBar:vertical {{
            background: {Colors.WINDOW_BG};
            width: 10px;
            margin: 0;
        }}
        QScrollBar::handle:vertical {{
            background: {Colors.BORDER};
            border-radius: 5px;
            min-height: 30px;
        }}
        QScrollBar::handle:vertical:hover {{
            background: {Colors.SCROLLBAR_HOVER};
        }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
            height: 0;
        }}
        QScrollBar:horizontal {{
            background: {Colors.WINDOW_BG};
            height: 10px;
            margin: 0;
        }}
        QScrollBar::handle:horizontal {{
            background: {Colors.BORDER};
            border-radius: 5px;
            min-width: 30px;
        }}
        QScrollBar::handle:horizontal:hover {{
            background: {Colors.SCROLLBAR_HOVER};
        }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
            width: 0;
        }}
    """


def _qss_menu() -> str:
    r = Layout.RADIUS_NORMAL
    return f"""
        /* Menu */
        QMenu {{
            background-color: {Colors.SECONDARY};
            border: 1px solid {Colors.BORDER};
            padding: 4px;
        }}
        QMenu::item {{
            padding: 5px 20px;
            border-radius: {r}px;
        }}
        QMenu::item:selected {{
            background-color: {Colors.PRIMARY};
        }}
        QMenu::separator {{
            height: 1px;
            background: {Colors.BORDER};
            margin: 4px 8px;
        }}
    """


def _qss_checks() -> str:
    return f"""
        /* CheckBox / RadioButton */
        QCheckBox::indicator, QRadioButton::indicator {{
            width: 14px;
            height: 14px;
            border: 1px solid {Colors.CHECKBOX_BORDER};
            border-radius: 3px;
            background: {Colors.INPUT_BG};
        }}
        QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
            background: {Colors.PRIMARY};
            border-color: {Colors.PRIMARY};
        }}
    """


def _qss_progress() -> str:
    r = Layout.RADIUS_NORMAL
    return f"""
        /* ProgressBar */
        QProgressBar {{
            border: 1px solid {Colors.BORDER};
            border-radius: {r}px;
            background-color: {Colors.INPUT_BG};
            text-align: center;
        }}
        QProgressBar::chunk {{
            background-color: {Colors.PRIMARY};
            border-radius: 3px;
        }}
    """


def _build_global_stylesheet() -> str:
    """构建全局 QSS 样式表（Windows 11 风格控件）。"""
    return "\n".join(build() for build in (
        _qss_groupbox,
        _qss_slider,
        _qss_inputs,
        _qss_tabs,
        _qss_scrollbars,
        _qss_menu,
        _qss_checks,
        _qss_progress,
    ))


def apply_theme(app: QApplication) -> None:
    """应用全局主题（QPalette + QSS）。

    Args:
        app: QApplication 实例
    """
    app.setStyle("Fusion")
    app.setPalette(_build_palette())
    app.setStyleSheet(_build_global_stylesheet())
