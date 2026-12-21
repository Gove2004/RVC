"""推理 GUI 生命周期 — MainWindow 的生命周期职责单元。

职责：配置持久化、引擎预热、启动/停止（加载线程管理）、
运行时错误处理、托盘退出、关闭行为。UI 装配与信号绑定在 window.py。

Mixin 形式：方法挂在 MainWindow 上，通过 self 访问窗口的控件与 controller。
"""
import logging

from PySide6.QtWidgets import QApplication

from gui.view.widgets import LoadThread

logger = logging.getLogger(__name__)


class WindowLifecycle:
    """启动/停止/退出/持久化 — 生命周期职责单元。

    宿主契约：`gui.view.contracts.InferWindowHost`（MainWindow 结构化满足之；
    本混入不重复声明属性，contracts.py 为唯一事实源）。
    """

    # ── 配置持久化 ──

    def _load_gui_config(self) -> None:
        """从持久化配置加载 GUI 状态。"""
        from gui.configs import load_config

        from gui.state.bindings import params_from_dict

        config = load_config()
        saved_params = config.get("gui", {})

        state = params_from_dict(saved_params)
        # 原地更新 runtime_params 字段（不替换对象引用，engine/runner 自动生效）
        self.runtime_params.update_from(state)
        # apply_params 把控件值设置为 params 的值（模型路径按钮由 PATH 方式一并回填）
        self.apply_gui_state(state)

    def _save_gui_config(self) -> None:
        """保存当前 GUI 状态到持久化配置。

        重建整份 dict 而非 load 后只替换 gui：save_state.json 里可能残留旧版本
        写下的顶层块（如 models / train），已无人读取。整份回写会让这些死块永久
        存续、看起来像权威配置，故保存时只写本次真正持有的 gui。
        """
        from gui.configs import save_config

        from gui.state.bindings import params_to_dict

        save_config({"gui": params_to_dict(self.collect_gui_state())})

    # ── 托盘退出与窗口关闭 ──

    def _tray_quit(self):
        """托盘退出：完整清理（停 timer/加载线程/离线转换/引擎/保存配置）后退出应用。

        线程清理整体包在一个 try 里：此刻托盘图标已被 hide，任何异常冒出都会
        让后面的保存配置/停引擎/quit 全部跳过——用户看到的是「图标没了、
        窗口没了、进程还在」，只能去任务管理器。清理失败也要把剩下的事做完。
        """
        self._timer.stop()

        try:
            self._stop_background_threads()
        except Exception:
            logger.exception("退出前清理后台线程失败，继续退出")

        try:
            self._save_gui_config()
        except Exception as e:
            logger.error("保存配置失败：%s", e, exc_info=True)

        self.controller.stop()
        self.controller.stop_passthrough()

        QApplication.instance().quit()

    def _stop_background_threads(self) -> None:
        """退出路径专用：等三个后台 QThread 结束（唯一的允许等待之处）。"""
        # LoadThread.run() 内部没有事件循环，quit() 对它无效（只会留下残线程），
        # 必须先 request_stop() 让 run() 自己退出，再等它结束。
        lt = self._lt
        if lt is not None:
            try:
                if lt.isRunning():
                    lt.request_stop()
                    if not lt.wait(3000):
                        logger.warning("加载线程 3s 内未结束，继续退出")
            except RuntimeError:
                pass  # C++ 对象已回收

        # 离线转换 worker 是 QThread（非 daemon），且可能正卡在 CUDA 推理中。
        # 不处理会让进程挂在退出上（表现为「点了退出没反应」）。
        self.offline_conversion.shutdown()

        # 模型工具线程（合并 / 检视）同为 QThread，退出前等它结束；
        # 排队中的请求随退出丢弃（没人再消费队列，也不该在关窗后写模型文件）
        runner = self.tool_runner
        if runner is not None:
            try:
                if runner.isRunning() and not runner.wait(5000):
                    logger.warning("模型工具线程 5s 内未结束，继续退出")
            except RuntimeError:
                pass
        self.tool_queue.clear()

    def closeEvent(self, event):
        """点关闭按钮 → 隐藏到托盘继续运行（变声不中断），不退出。"""
        event.ignore()
        self.hide()
        if self.tray is not None:
            self.tray.notify_minimized()

    # ── 引擎预热 ──

    def _warmup_engine(self):
        """后台线程预热 engine — 首次构造会加载 torch 并做 CUDA 探测。"""
        import threading

        # 预暖参数必须在主线程解析（读下拉框/控件是 Qt 操作，后台线程碰不得）。
        # 此刻设备下拉已在窗口构造期同步回填，解析结果反映持久化配置的选择。
        prewarm_args = self._collect_prewarm_args()

        def _do():
            try:
                self.controller.warmup()
                logger.info("引擎预热完成")
                # torch 此刻已就绪，把显卡列表投递回主线程回填下拉框
                # （信号跨线程，Qt 自动走队列投递，不违反「后台线程不碰 Qt」）
                self.gpu_list_ready.emit(self.controller.list_gpus())
                # 顺手预加载上次模型（同在后台线程）：点「变声」时跳过
                # torch.load + 搬 GPU（~1-2s），只剩 warmup + 开流
                self.controller.preload_last_model()
                # 模型就绪后接着预暖推理图：首次点击「变声」省去现场捕获图的等待
                if prewarm_args is not None:
                    self.controller.prewarm_engine(*prewarm_args)
            except Exception as e:
                logger.warning("引擎预热失败（点开始时将再次尝试）", exc_info=True)
                # 无 GPU 等致命错误：经信号投递到主线程弹提示（后台线程不能
                # 直接操作 Qt；singleShot 在非 Qt 线程上回调永不执行）
                self.warmup_error.emit(
                    f"引擎初始化失败: {e}\n\n请确认已安装 NVIDIA 显卡驱动并支持 CUDA。"
                )
            finally:
                # 预热（含预加载模型与图捕获）结束，无论成败都解除变声档的启动门禁：
                # 成功时点「变声」命中预暖签名秒开；失败时点击走原有报错路径重试。
                self.warmup_finished.emit()

        threading.Thread(target=_do, daemon=True, name="engine-warmup").start()

    def _on_warmup_finished(self):
        """后台预热结束：解除变声档禁用并收敛三档 UI。"""
        self._warming_up = False
        self._refresh_mode()

    def _collect_prewarm_args(self):
        """主线程解析后台预暖所需的设备索引与缓冲参数；失败返回 None（跳过预暖）。

        与 _on_loaded 的 setup_engine 取同一套控件值，保证预暖几何与点击几何一致。
        预暖是纯优化，设备未就绪/越界等任何异常都不该阻断预热流程。
        """
        try:
            state = self.collect_gui_state()
            in_idx = self.device_catalog.get_input_device_index(self.input_combo.currentIndex())
            out_idx = self.device_catalog.get_output_device_index(self.output_combo.currentIndex())
            return (state.audio.sr_mode, in_idx, out_idx,
                    state.buffer.block_time, state.buffer.crossfade_time, state.buffer.extra_time)
        except Exception:
            logger.debug("预暖参数解析失败，跳过后台预暖", exc_info=True)
            return None

    # ── 实时遥测刷新 ──

    def _update_timer(self):
        snap = self.controller.snapshot()

        # 底部状态行统一收口：音高/延迟/错误计数/直通态都走同一处，
        # 显示什么由 StatusLine 按来源优先级决定（见 widgets/status.py）。
        self.status_line.set_running(snap.running)
        self.status_line.set_passthrough(self.controller.passthrough_running)
        self.status_line.set_errors(snap.error_count)

        if snap.running and snap.measure_ms > 0:
            # 悬停分解：只在状态行正显示遥测时才生效。文本与 tooltip 的重写
            # 判重都在 StatusLine 内部（这里是每 tick 重建一次字符串）。
            tooltip = (
                f"端到端延迟 = 2×采样长度 + 推理 + 驱动补偿\n"
                f"  输入侧: {snap.driver_in_ms:.0f}ms（块收集 + 补偿×0.4）\n"
                f"  推理耗时: {snap.infer_ms:.0f}ms（GPU 端到端）\n"
                f"  输出侧: {snap.driver_out_ms:.0f}ms（块缓冲 + 补偿×0.6）\n"
                f"  合计: {snap.measure_ms:.0f}ms\n"
                f"注：驱动补偿是实测校准值，覆盖虚拟线/系统混音器这类 PortAudio 测不"
                f"到的缓冲，换输出设备需重新标定。"
            )
            self.status_line.set_delay(snap.measure_ms, tooltip)
            self.status_line.set_pitch(snap.input_pitch)
        elif snap.running:
            self.status_line.set_delay(0.0)
            self.status_line.set_pitch(snap.input_pitch)

        # 主循环已持有快照，传给托盘复用，避免同 tick 内二次 snapshot()
        if self.tray is not None:
            self.tray.update_status(snap)

    # ── 三档运行态（原声直通 / 停止 / 变声）──

    def _on_mode_changed(self, mode: str):
        """ModeToggle 档位分发：控件只报意图，档位执行与 UI 收敛在这里。"""
        {"passthrough": self._on_mode_passthrough,
         "stop": self._on_mode_stop,
         "convert": self._on_mode_convert}[mode]()

    def _on_mode_passthrough(self):
        """原声档：麦克风原样转发到主输出（不经模型）。

        从停止档进入；从变声档点击则先停引擎再开直通（同一路径逐级让位）；
        加载中点原声 = 放弃这次加载（模型加载无法安全中断，线程照常跑完由
        finished 自行回收），立刻开直通——用户要的是现在能出声。
        """
        if self._loading:
            self._cancel_load()
            self._reset_runtime_ui()
        if self.controller.is_running:
            self._stop()
        if self.controller.passthrough_running:
            return
        try:
            in_idx = self.device_catalog.get_input_device_index(
                self.input_combo.currentIndex()
            )
            out_idx = self.device_catalog.get_output_device_index(
                self.output_combo.currentIndex()
            )
            self.controller.start_passthrough(in_idx, out_idx)
        except Exception as e:
            self._refresh_mode()
            self.show_error(f"原声直通启动失败：{e}")
            return
        self._refresh_mode()
        if self.tray is not None:
            self.tray.update_status()
        logger.info("原声直通已开启")

    def _on_mode_convert(self):
        """变声档：停直通（若有）→ 校验模型 → 加载引擎并启动推理。"""
        if getattr(self, "_warming_up", False) or self._loading or self.controller.is_running:
            # 启动预热未完成（按钮已禁用）或加载中点「变声」：拒绝执行并回弹档位，
            # 否则 UI 显示「变声」勾选而实际仍处加载/预热态
            self._refresh_mode()
            return
        # 直通先让位：同一对输入/输出设备（_on_loaded setup 前还会再关一次，双保险）
        self.controller.stop_passthrough()
        self._start()

    def _on_mode_stop(self):
        """停止档：停掉当前运行态（加载中→取消加载；变声→停引擎；原声→停直通）。"""
        if self._loading:
            self._cancel_load()
            self._reset_runtime_ui()
        elif self.controller.is_running:
            self._stop()
        else:
            self.controller.stop_passthrough()
            self._reset_runtime_ui()
        if self.tray is not None:
            self.tray.update_status()
        logger.info("停止")

    # ── 启动/停止 ──

    def _on_formant_committed(self):
        """性别因子提交（滑条松开/键盘调整结束）：与缓冲参数同为「下次启动生效」。

        运行中提交新值 → 只停流（**不自动重启**），停在停止档，用户自己再点
        「变声」时新值经 init_processing 生效；未运行时提交 → 只更新配置并
        持久化，不启动。全量程合成器图已在启动时预捕获，运行中没有任何切档
        抓图路径。

        值未变不动引擎：sliderReleased 在单纯点击滑条（未拖动）时也会发射。
        加载中不动引擎：_on_loaded 会重新 collect_gui_state，新值自然被采用。
        """
        if self._loading:
            return
        value = self.formant_slider.value()
        if self.controller.is_running:
            if value == self._applied_formant:
                return
            logger.info("性别因子 %.2f → %.2f，停止转换（新值下次启动生效）",
                        self._applied_formant, value)
            self._stop()
        # 持久化新值（运行中停止后 / 未运行时都保存）
        try:
            self._save_gui_config()
        except Exception as e:
            logger.warning("保存配置失败：%s", e)

    def _start(self):
        pth = self.model_path_btn.path().strip()

        if not pth:
            self.show_warning("请先在「音色」中选择模型文件")
            self._refresh_mode()  # 拒绝启动：toggle 勾选态回弹到实际状态
            return

        # 离线/实时共用同一 engine/runner（process_file 会替换 _runner），
        # 离线转换进行中启动实时会并发 load_model 竞态——双向互斥
        if self.offline_conversion.is_converting:
            self.show_warning("离线转换进行中，请等待完成或取消后再启动实时")
            self._refresh_mode()
            return

        hubert = self.hubert_combo.currentText()

        self._apply_runtime_params()

        # 保存配置（在启动前保存当前设置）
        try:
            self._save_gui_config()
            logger.debug("配置已保存")
        except Exception as e:
            logger.warning("保存配置失败：%s", e)

        self._start_engine(pth, hubert)

    def _start_engine(self, pth, hubert):
        """起一个后台加载线程（调用方已保证此刻没有别的加载在跑）。

        唯一调用方 _on_mode_convert 在入口就挡掉了加载中的情况，所以这里不需要
        额外的清理。真正可能并存的旧线程来自「取消加载后线程仍在跑」，由
        _on_load_done(lt) 认代回收。
        """
        self._loading = True

        self._mark_loading()
        self._lt = LoadThread(self.controller, pth, hubert)
        self._lt.ok.connect(self._on_loaded)
        self._lt.err.connect(self._on_err)
        # 线程实例绑进连接：迟到的那一代线程只回收自己，绝不 deleteLater
        # 当前正在跑的新线程（否则 Qt 报 "Destroyed while thread is still running"）
        lt = self._lt
        self._lt.finished.connect(lambda: self._on_load_done(lt))
        self._lt.start()

    def _on_load_done(self, lt=None):
        """线程结束收尾（lt = 发出 finished 的那一代线程）。"""
        if lt is not None and lt is not self._lt:
            # 已被取消并让位给新加载的旧线程：只回收它自己，不动 UI 状态
            logger.info("旧加载线程结束（已被新一代取代），仅回收")
            lt.deleteLater()
            return
        self._loading = False
        if self._lt is not None:
            self._lt.deleteLater()
            self._lt = None
        # 加载结束（成功→引擎已运行；失败→引擎未运行）：按实际状态收敛三档 UI
        self._refresh_mode()

    def _on_loaded(self, sr):
        if not self._loading:
            # 停止路径已取消这次加载（信号可能在断开之前就已入队）：迟到的
            # 加载结果绝不能把引擎拉起来——「点了停止却开始变声」是本应用最忌讳的故障。
            logger.info("忽略已取消的加载结果（sr=%s）", sr)
            return
        try:
            # 直通流先让位：它占着同一对设备，推理流起来前必须关（否则双重出声）
            self.controller.stop_passthrough()
            state = self.collect_gui_state()
            stats = self.controller.setup_engine(
                sr_mode=state.audio.sr_mode,
                input_device_idx=self.device_catalog.get_input_device_index(self.input_combo.currentIndex()),
                output_device_idx=self.device_catalog.get_output_device_index(self.output_combo.currentIndex()),
                output2_device_idx=self.device_catalog.get_output_device_index(self.output2_combo.currentIndex() - 1),
                block_time=state.buffer.block_time,
                crossfade_time=state.buffer.crossfade_time,
                extra_time=state.buffer.extra_time,
                enable_out2=state.audio.enable_out2,
            )
        except Exception as e:
            self._on_err(str(e))
            return

        # 回写带真实采样率的项文案（userData 保持 model/device 不变）。
        # setItemText 不改当前索引，sr_combo 的 currentIndexChanged 不会触发。
        self.sr_combo.setItemText(0, f"模型采样率：{stats.model_sr}")
        self.sr_combo.setItemText(1, f"设备采样率：{stats.device_sr}")
        # 记录本次启动生效的 formant：滑条提交时与它比对，值没变不重启
        self._applied_formant = state.voice.formant
        self._mark_running()
        if self.tray is not None:
            self.tray.update_status()

        # 存配置单独 try：磁盘满/只读目录/文件被占用都属于「引擎已正常起流、
        # 只是记不住偏好」，与推理失败不是一类事。若与 setup_engine 共用一个
        # try，写盘失败会走 _on_err 弹出「实时推理错误」并把遥测面板复位成
        # 停止态——用户看到报错却仍在变声，之后整段会话不再刷新遥测。
        try:
            self._save_gui_config()
        except Exception as e:
            logger.warning("保存配置失败（不影响本次变声）：%s", e)

    def _on_err(self, e):
        if not self._loading:
            # 同 _on_loaded：已取消的加载不该再弹错误框打扰用户
            logger.info("忽略已取消加载的错误：%s", e)
            return
        # 不变量：出错一律收敛到停止档，严禁回落原声——目标软件固定录
        # 虚拟声卡，错误后突然传出原声会露馅。直通在这里显式关掉
        # （即使理论上没开），_refresh_mode 只读状态、绝不自动开直通。
        # controller.stop() 兜住「流已起来、后续步骤才失败」的半启动状态：
        # 只复位 UI 不停引擎的话，界面显示停止而麦克风仍在往虚拟声卡送声音。
        self.controller.stop_passthrough()
        self.controller.stop()
        self._reset_runtime_ui()
        self.show_error(str(e))

    def _on_runtime_error(self, message):
        # 在音频回调线程（PortAudio）调用：只发信号，所有 Qt 操作转发主线程执行
        self.runtime_error.emit(message)

    def _handle_runtime_error(self, message):
        # 主线程：流已在音频回调内通过 CallbackStop 安全停止；委托 controller 处理业务逻辑
        self.controller.handle_runtime_error(message)
        # 不变量：运行时错误 → 停止档，绝不回落原声（露馅风险）。
        # 显式关直通做双保险，UI 由 _reset_runtime_ui 按流状态收敛为停止。
        self.controller.stop_passthrough()
        self._reset_runtime_ui()
        if self.tray is not None:
            self.tray.update_status()
        self.show_error(f"实时推理错误: {message}")

    def _cancel_load(self) -> None:
        """取消正在进行的模型加载（停止路径调用，避免各写一遍漏掉断连）。

        **必须先断开 ok/err**：LoadThread.run() 只在入口检查一次停止标志，
        加载一旦开始就一定会 emit 结果；这些信号若仍连着，_on_loaded 会把
        引擎启动起来——用户点了「停止」却开始变声。

        **不等待线程**：在 GUI 线程 wait 会把界面按到加载结束（大模型冷盘/
        机械盘会真的卡满 3 秒，Windows 判定「无响应」），而且超时后线程仍在跑、
        _loading 已置 False，反而让 is_engine_loading 守卫失效。等待想保证的
        两件事各有明确机制：
        - 不误起引擎：断开 ok/err + _on_loaded/_on_err 的「已取消」守卫；
        - 不误删线程：_on_load_done(lt) 按线程实例认代，迟到的旧线程只回收自己。
        线程照常跑完（load_model 无法安全中断），由 finished 自行回收。
        """
        lt = self._lt
        self._loading = False
        if lt is None:
            return
        for sig in (lt.ok, lt.err):
            try:
                sig.disconnect()
            except (RuntimeError, TypeError):
                pass
        if lt.isRunning():
            lt.request_stop()  # 仅在 run() 下一次检查点生效；真要等就等下一块
        else:
            lt.deleteLater()
            if self._lt is lt:
                self._lt = None

    def pause_realtime(self) -> None:
        """自动暂停实时（变声 / 原声直通），供改参数、换设备或离线操作前调用。

        统一交互：不再弹窗要求用户手动停止，而是直接停下并收敛到停止档；
        未运行时为无操作。不取消正在进行的模型加载（加载完成后按新参数启动）。
        """
        stopped = False
        if self.controller.is_running:
            self._stop()
            stopped = True
        if self.controller.passthrough_running:
            self.controller.stop_passthrough()
            self._reset_runtime_ui()
            if self.tray is not None:
                self.tray.update_status()
            stopped = True
        if stopped:
            logger.info("实时已自动暂停")

    def _stop(self):
        """停引擎（变声档 → 停止档）。取消加载与停直通走 _on_mode_stop。"""
        if self._loading:
            self._cancel_load()
            # 无条件停一次引擎：_loading 为 True 的区间覆盖 _on_loaded 执行期，
            # 而 _on_loaded 在 _mark_running() 之后引擎**已经在跑**（加载线程已
            # 结束、但 _on_load_done 还没把 _loading 置 False）。此时用户点停止
            # 若只取消加载就直接返回，会出现「UI 说停了、麦克风还在往虚拟声卡
            # 送声」。stop() 本身是幂等 no-op（引擎没跑时无副作用），所以这里
            # 无条件调用是安全的。
            self.controller.stop()
            self._reset_runtime_ui()
            if self.tray is not None:
                self.tray.update_status()
            return

        if not self.controller.is_running:
            return

        self.controller.stop()
        self._reset_runtime_ui()
        if self.tray is not None:
            self.tray.update_status()
        logger.info("停止")
