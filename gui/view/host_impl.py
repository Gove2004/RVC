"""MainWindow 的控制器契约实现 — OfflineViewHost / DeviceViewHost 的控件机械操作。

controller 层禁止触碰控件；本模块把「语义」归结为「控件机械操作」。
独立成 mixin 只为文件组织：window.py 保留装配 / 信号连接 / 模式切换，
全部宿主契约方法集中在这里。按钮文案恒 2 字（换长度会撑动整列宽度，刻意设计）。

离线提示只有底部状态行这一处，进度不单占一条进度条：这里把「状态文案」和
「百分比」拼成同一行（`状态  45%`），两者各自被 controller 独立更新，所以
必须分别缓存再合成，不能谁后到谁覆盖。
"""
from PySide6.QtWidgets import QMessageBox

from gui.state.bindings import OUTPUT2_NONE_TEXT


class HostContractMixin:
    """MainWindow 混入：离线转换与设备下拉框的宿主契约实现。"""

    # 类级缺省：契约方法可能被测代码直接调用（不经过 __init__），
    # 用类属性兜底比在每个构造路径里重复初始化更稳。
    _offline_pct: int | None = None
    _offline_status_text: str = ""

    # ── 离线转换 OfflineViewHost ──

    def offline_input_path(self) -> str:
        return self.offline_input_btn.path().strip()

    def offline_output_path(self) -> str:
        return self.offline_output_btn.path().strip()

    def offline_model_path(self) -> str:
        return self.model_path_btn.path().strip()

    def is_engine_loading(self) -> bool:
        """模型是否正在后台加载（供离线转换等需要互斥的路径判断）。

        不能只看 _loading 布尔量：停止路径取消加载时只是放弃结果，线程本身
        仍在 load_model 里（拿不到安全中断点），仍占着 engine._load_lock。
        以「线程实际是否在跑」为准，离线 worker 才不会静默卡在那把锁上。
        """
        if self._loading:
            return True
        lt = self._lt
        if lt is None:
            return False
        try:
            return lt.isRunning()
        except RuntimeError:
            return False  # C++ 对象已随 deleteLater 回收

    def offline_confirm_delete(self, path: str) -> bool:
        ans = QMessageBox.question(
            self, "删除输出文件",
            f"确定删除该输出文件吗？\n{path}\n\n文件将移入回收站。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return ans == QMessageBox.StandardButton.Yes

    def offline_enter_converting(self) -> None:
        self.offline_button.setText("取消")
        # 输入/输出都锁住：转换途中改路径会让「完成」之后的监听/删除指向
        # 另一个文件（用户听到或删掉的是旧产物）
        self.offline_input_btn.setEnabled(False)
        self.offline_output_btn.setEnabled(False)
        self.offline_preview_btn.setEnabled(False)
        self.offline_delete_btn.setEnabled(False)
        self._offline_pct = 0
        self._offline_status_text = "初始化..."
        self._refresh_offline_text()

    def offline_enter_cancelling(self) -> None:
        self.offline_button.setEnabled(False)
        self._offline_status_text = "正在取消..."
        self._refresh_offline_text()

    def offline_reset(self, status: str) -> None:
        self.offline_button.setEnabled(True)
        self.offline_button.setText("开始")
        self.offline_input_btn.setEnabled(True)
        self.offline_output_btn.setEnabled(True)
        self.offline_preview_btn.setEnabled(True)
        self.offline_delete_btn.setEnabled(True)
        self._offline_pct = None
        self._offline_status_text = status
        self._refresh_offline_text()

    def offline_set_progress(self, current: int, total: int) -> None:
        """只更新百分比。状态文案由 controller 经 offline_set_status 单独控制——
        取消时文案要停在「正在取消...」，不能被进度覆盖。"""
        if total > 0:
            self._offline_pct = int(current * 100 / total)
            self._refresh_offline_text()

    def offline_set_status(self, text: str) -> None:
        self._offline_status_text = text
        self._refresh_offline_text()

    def offline_set_previewing(self, on: bool, name: str = "") -> None:
        self.offline_preview_btn.setText("停止" if on else "监听")
        if on:
            self._offline_status_text = f"监听中: {name}"
            self._refresh_offline_text()

    def _refresh_offline_text(self) -> None:
        """把缓存的状态文案与百分比合成一行，写进窗口底部状态行。

        进度条已取消，进度就是这几个字；状态行与音高/延迟共用一处，
        显示优先级由 StatusLine 决定（离线态优先于遥测）。
        """
        pct = self._offline_pct
        text = self._offline_status_text or ""
        if pct is not None:
            text = f"{text}  {pct}%" if text else f"{pct}%"
        self.status_line.set_offline(text)

    # ── 设备下拉框 DeviceViewHost ──

    def device_current_selections(self) -> tuple[str, str, str, str]:
        return (
            self.hostapi_combo.currentText(),
            self.input_combo.currentText(),
            self.output_combo.currentText(),
            self.output2_combo.currentText(),
        )

    def device_populate(self, hostapis, ins, outs, sel) -> None:
        """重填四个设备下拉框并恢复原选择。

        四个下拉框全部屏蔽信号后再重填：currentTextChanged 会触发
        _ha_changed 递归刷新（PortAudio 全量枚举跑两遍）；副输出重填期间的
        clear() 还会让 _on_output2_changed 把 enable_out2 瞬时写成 False
        （设备不在新列表时甚至会永久脱节）。派生字段在重填后统一同步一次。
        副输出首项恒为占位「不使用」（单源 bindings）。
        """
        ha, inp, outp, out2 = sel
        combos = (self.hostapi_combo, self.input_combo,
                  self.output_combo, self.output2_combo)
        for combo in combos:
            combo.blockSignals(True)
        try:
            self.hostapi_combo.clear()
            self.hostapi_combo.addItems(hostapis)
            self._select_combo(self.hostapi_combo, ha)

            self.input_combo.clear()
            self.input_combo.addItems(ins)
            self.output_combo.clear()
            self.output_combo.addItems(outs)
            self.output2_combo.clear()
            self.output2_combo.addItem(OUTPUT2_NONE_TEXT)
            self.output2_combo.addItems(outs)
            for combo, text in ((self.input_combo, inp),
                                (self.output_combo, outp),
                                (self.output2_combo, out2)):
                self._select_combo(combo, text)
            # 信号屏蔽期间不会触发，这里补一次派生同步（也保证恢复失败时
            # 派生字段如实反映「不使用」）
            self._on_output2_changed(self.output2_combo.currentText())
        finally:
            for combo in combos:
                combo.blockSignals(False)

    @staticmethod
    def _select_combo(combo, text: str) -> None:
        """若 text 仍在列表中则恢复选中，否则保持默认首项。"""
        idx = combo.findText(text)
        if idx >= 0:
            combo.setCurrentIndex(idx)
