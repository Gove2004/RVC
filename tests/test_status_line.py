"""底部状态行的合成契约 — 四个来源在同一处显示时的优先级与回落。

这一行同时被实时遥测（每 50ms）、离线进度、融合结果、加载态写入，所以
「谁说的话算」必须有确定规则；把这四条规则钉在测试里，改动时才不会
悄悄把某个来源挤掉。
"""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from gui.styles.colors import Colors
from gui.view.widgets import StatusLine

app = QApplication.instance() or QApplication([])


class TestStatusLinePriority(unittest.TestCase):
    def setUp(self):
        self.line = StatusLine()

    def test_idle_by_default(self):
        self.assertEqual(self.line.text(), "就绪")

    def test_running_shows_pitch_and_delay(self):
        self.line.set_running(True)
        self.line.set_pitch(220.4)
        self.line.set_delay(68.2)
        self.assertEqual(self.line.text(), "音高: 220Hz    延迟: 68ms")

    def test_running_without_pitch_shows_dashes(self):
        """无声段（音高 0）与未测到延迟时给占位符，不留空位。"""
        self.line.set_running(True)
        self.line.set_pitch(0.0)
        self.line.set_delay(0.0)
        self.assertEqual(self.line.text(), "音高: -    延迟: -")

    def test_telemetry_beats_offline(self):
        """实时优先：正在变声时用户盯的是音高与延迟，不是上次任务的进度。

        离线与融合此时本来也开不了（要引擎空闲），真正被压住的是上一次任务
        留下的终态文本——那属于历史。
        """
        self.line.set_offline("转换中  45%")
        self.line.set_running(True)
        self.line.set_pitch(220.0)
        self.line.set_delay(68.0)
        self.assertEqual(self.line.text(), "音高: 220Hz    延迟: 68ms")

    def test_offline_final_text_comes_back_after_stream_stops(self):
        """停流后终态文本重新浮现：只是被实时压住，不是被丢弃。"""
        self.line.set_offline("完成: out.wav")
        self.line.set_running(True)
        self.line.set_pitch(220.0)
        self.line.set_delay(68.0)
        self.line.reset()
        self.assertEqual(self.line.text(), "完成: out.wav")

    def test_offline_final_text_persists_after_reset(self):
        """终态文本（完成/已取消）在停止实时后仍可读，不会被 reset 清掉。"""
        self.line.set_offline("完成: out.wav")
        self.line.reset()
        self.assertEqual(self.line.text(), "完成: out.wav")

    def test_passthrough_beats_offline(self):
        """直通与变声同属三档运行态，一起压过上一次任务留下的终态文本。"""
        self.line.set_offline("完成: out.wav")
        self.line.set_passthrough(True)
        self.assertEqual(self.line.text(), "原声直通")
        self.line.set_passthrough(False)
        self.assertEqual(self.line.text(), "完成: out.wav")

    def test_merge_is_below_offline(self):
        """融合状态让位于离线：两者都在等引擎空闲，离线是更早的请求。"""
        self.line.set_merge("融合中...")
        self.line.set_offline("转换中  10%")
        self.assertEqual(self.line.text(), "转换中  10%")
        self.line.set_offline("")
        self.assertEqual(self.line.text(), "融合中...")

    def test_loading_beats_idle_but_not_offline(self):
        self.line.set_loading(True)
        self.assertEqual(self.line.text(), "加载模型...")
        self.line.set_offline("初始化...  0%")
        self.assertEqual(self.line.text(), "初始化...  0%")
        self.line.set_offline("")
        self.assertEqual(self.line.text(), "加载模型...")

    def test_warming_replaces_ready_until_finished(self):
        """启动预热期间状态行不能显示就绪（变声按钮此刻正显示「载入」）。"""
        self.line.set_warming(True)
        self.assertEqual(self.line.text(), "引擎预热中...")
        self.line.set_warming(False)
        self.assertEqual(self.line.text(), "就绪")

    def test_loading_beats_warming_and_reset_keeps_warming(self):
        """手动加载高于启动预热；停止链路 reset 不清预热态，避免误报就绪。"""
        self.line.set_warming(True)
        self.line.set_loading(True)
        self.assertEqual(self.line.text(), "加载模型...")
        self.line.reset()
        self.assertEqual(self.line.text(), "引擎预热中...")
        self.line.set_offline("转换中  10%")
        self.assertEqual(self.line.text(), "转换中  10%")

    def test_passthrough_reports_state_not_telemetry(self):
        """直通没有可测的延迟与音高，只报状态本身。"""
        self.line.set_passthrough(True)
        self.assertEqual(self.line.text(), "原声直通")
        self.line.set_running(True)
        self.line.set_pitch(220.0)
        self.line.set_delay(68.0)
        self.assertEqual(self.line.text(), "音高: 220Hz    延迟: 68ms")

    def test_errors_appended_to_telemetry(self):
        """错误计数是音频回调吞错的唯一可见信号，必须跟着当前文本走。"""
        self.line.set_running(True)
        self.line.set_pitch(220.0)
        self.line.set_delay(68.0)
        self.line.set_errors(3)
        self.assertEqual(self.line.text(), "音高: 220Hz    延迟: 68ms    错误: 3")

    def test_errors_clearable(self):
        self.line.set_errors(2)
        self.assertEqual(self.line.text(), "就绪    错误: 2")
        self.line.set_errors(0)
        self.assertEqual(self.line.text(), "就绪")

    def test_merge_color_only_while_merge_shows(self):
        """融合的配色只在它自己显示时生效，不污染遥测/离线态的正文颜色。"""
        self.line.set_merge("失败：读不出模型", Colors.ERROR)
        self.assertIn(Colors.ERROR, self.line.styleSheet())
        self.line.set_offline("转换中  50%")
        self.assertNotIn(Colors.ERROR, self.line.styleSheet())
        self.line.set_offline("")
        self.assertIn(Colors.ERROR, self.line.styleSheet())

    def test_merge_color_yields_to_realtime_states(self):
        """实时链路在跑时融合不显示，配色也不能跟过来。"""
        self.line.set_merge("失败：读不出模型", Colors.ERROR)
        self.line.set_running(True)
        self.assertNotIn(Colors.ERROR, self.line.styleSheet())
        self.line.set_running(False)
        self.line.set_passthrough(True)
        self.assertNotIn(Colors.ERROR, self.line.styleSheet())
        self.line.set_passthrough(False)
        self.assertIn(Colors.ERROR, self.line.styleSheet())

    def test_errors_turn_the_line_error_colored(self):
        """吞错是静默故障，只有这一行会说，整行转错误色（不做富文本局部着色）。"""
        self.line.set_errors(2)
        self.assertIn(Colors.ERROR, self.line.styleSheet())
        self.line.set_errors(0)
        self.assertNotIn(Colors.ERROR, self.line.styleSheet())

    def test_offline_text_hides_error_count(self):
        """离线态是当前唯一在发生的事，错误计数让位（它属于实时链路）。"""
        self.line.set_errors(5)
        self.line.set_offline("转换中  50%")
        self.assertEqual(self.line.text(), "转换中  50%")

    def test_reset_clears_telemetry_only(self):
        self.line.set_running(True)
        self.line.set_pitch(220.0)
        self.line.set_delay(68.0)
        self.line.set_errors(1)
        self.line.reset()
        self.assertEqual(self.line.text(), "就绪")


class TestStatusLineLayout(unittest.TestCase):
    """状态行与三档按钮同排：宽度必须完全由布局给。

    它是 `Ignored` 水平策略的 `ElidedLabel` —— 布局忽略它的 sizeHint / 最小宽，
    剩余空间靠 stretch 吃。一旦给它 `setMinimumWidth` 或换掉策略，窗口最小宽
    就会跟着文本长度走（一条长提示就能把 256px 顶到 412px，窄窗口下还会顶出屏幕）。
    """

    def test_horizontal_policy_is_ignored(self):
        from PySide6.QtWidgets import QSizePolicy

        line = StatusLine()
        self.assertEqual(
            line.sizePolicy().horizontalPolicy(), QSizePolicy.Policy.Ignored)

    def test_no_explicit_minimum_width(self):
        """显式最小宽会重新参与窗口最小尺寸计算，这里必须保持 0。"""
        self.assertEqual(StatusLine().minimumWidth(), 0)

    def test_long_text_does_not_raise_container_minimum_width(self):
        """同排时容器最小宽不随状态文本变化——这是「不撑窗」的直接保证。"""
        from PySide6.QtWidgets import QHBoxLayout, QPushButton, QWidget

        host = QWidget()
        lay = QHBoxLayout(host)
        lay.addWidget(QPushButton("停止"))
        line = StatusLine()
        lay.addWidget(line, 1)
        before = host.minimumSizeHint().width()
        line.set_offline("完成: " + "x" * 300)
        self.assertEqual(host.minimumSizeHint().width(), before)


if __name__ == "__main__":
    unittest.main()
