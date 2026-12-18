"""离线推理管理器 — 离线音频文件转换（含输出文件监听/删除）。

分层契约：本类是 controller，唯一 UI 依赖是 `gui.view.contracts.OfflineViewHost`
（MainWindow 实现）。禁止触碰任何控件——控件机械操作（置灰/文案/进度条/对话框）
全部经宿主语义方法完成，本类因此可无头测试（FakeHost 替身）。
"""

import logging
import os
import traceback
from typing import TYPE_CHECKING

from PySide6.QtCore import QTimer, QThread, Signal

from gui.controller.recycle import recycle_file
from rvc.core.config import OfflineParams
from rvc.core.constants import AUDIO_EXTS
from rvc.core.errors import CancelledError
from rvc.io.wav_file import read_wav

if TYPE_CHECKING:
    from gui.controller.engine_controller import InferController
    from gui.view.contracts import OfflineViewHost

logger = logging.getLogger(__name__)

# 文件对话框过滤器：扩展名单源在 rvc.core.constants，引擎新增格式时自动跟上。
# 放在 controller 层（view 层禁止运行时 import rvc，见 tests/test_layering.py）。
AUDIO_FILTER = "音频 (" + " ".join(f"*{ext}" for ext in sorted(AUDIO_EXTS)) + ")"

# 输出文件默认后缀：输出默认与输入同目录，只在文件名后追加该后缀。
# 这只是**默认值**——界面上的「输出文件」是可改的路径选择器。
OUTPUT_SUFFIX = "_converted.wav"


def default_output_path(input_path: str) -> str:
    """由输入路径派生输出路径：同目录 + `<原名>_converted.wav`。"""
    if not input_path:
        return ""
    base, _ = os.path.splitext(input_path)
    return base + OUTPUT_SUFFIX


class OfflineConversion:
    """管理离线音频文件转换流程（controller — 只依赖 OfflineViewHost）。"""

    def __init__(self, host: "OfflineViewHost"):
        self.host = host
        self.worker = None
        self._converting = False
        self._preview_timer = None

    @property
    def is_converting(self) -> bool:
        """是否有离线转换在跑（供实时侧做互斥守卫）。"""
        return self._converting

    def _preflight_paths(self) -> tuple[str, str] | None:
        """启动前守卫与路径读取；不满足条件时提示用户并返回 None。"""
        if self._converting:
            self.host.show_warning("已有转换任务正在运行")
            return None

        # 实时推理运行时禁止离线转换（共享模型缓存，同时运行会互相干扰 CUDA Graph）。
        # 经 controller.is_running 判断：引擎未构造时短路返回 False，不会触发惰性加载。
        if self.host.controller.is_running:
            self.host.show_warning("实时推理正在运行，请先停止实时推理再进行离线转换")
            return None

        # 模型加载中也要拒：实时/离线共用同一个 engine，离线 worker 会在
        # engine._load_lock 上静默阻塞整个加载时长，进度条停在「初始化」，
        # 用户没有任何反馈（加载线程本身没有结束，is_running 仍为 False）。
        if self.host.is_engine_loading():
            self.host.show_warning("模型正在加载中，请等待加载完成再开始离线转换")
            return None

        inp = self.host.offline_input_path()
        if not inp:
            self.host.show_warning("请选择输入文件")
            return None
        if not os.path.exists(inp):
            self.host.show_warning(f"文件不存在: {inp}")
            return None

        # 输出路径来自界面上那个可改的「输出文件」；空着才回落到派生路径
        out = self._output_path()
        if not self.host.offline_model_path():
            self.host.show_warning("请先在「音色」中选择模型文件")
            return None
        return inp, out

    def start_conversion(self) -> None:
        """开始离线转换。"""
        paths = self._preflight_paths()
        if paths is None:
            return
        inp, out = paths

        # 构建配置并启动转换（效果/音高参数统一从 GUI 状态读取，与实时一致）
        # from_inference 整体拷贝——逐字段手抄会漏新字段（protect 漏传事故）
        try:
            # hubert 变体随 collect_gui_state 一起进来（音色页是唯一选择器），
            # 不单独传一次——那会造出一个并不存在的「离线独立选择器」概念
            config = OfflineParams.from_inference(
                self.host.collect_gui_state(),
                input_path=inp,
                output_path=out,
            )
        except Exception as exc:
            logger.error("离线转换初始化失败:\n%s", traceback.format_exc())
            self.host.show_error(f"离线转换初始化失败: {exc}")
            return

        self.worker = OfflineWorker(
            config,
            controller=self.host.controller,
            parent=self.host,
        )
        self._converting = True
        # QThread 结束后不会自动销毁（无 WA_DeleteOnClose）；不挂 deleteLater
        # 就会在 MainWindow 名下累积 —— 每次转换泄漏一个含完整 OfflineParams
        # 的线程对象。接内建 finished（线程真正结束后由事件循环回收，不违反
        # _on_finished 注释里担心的「提前析构」竞态），不要接自定义 result_ready。
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.progress.connect(self._on_progress)
        self.worker.result_ready.connect(self._on_finished)
        self.worker.error.connect(self._on_error)
        self.worker.cancelled.connect(self._on_cancelled)
        self.worker.start()

        # 转换会覆写输出文件：先停监听（按钮置灰等 UI 三态由 enter_converting 统一收）
        self.stop_preview()
        self.host.offline_enter_converting()

    def cancel_conversion(self) -> None:
        """请求取消当前离线转换（worker 在下一个块检查时中止）。"""
        if self.worker and self._converting:
            self.worker.request_stop()
            self.host.offline_enter_cancelling()

    # ── 输出文件监听 / 删除 ──

    def _output_path(self) -> str:
        """输出路径：界面选过的优先，未选则按输入派生（未选输入返回空串）。

        派生值只是**默认值**（选输入时由 view 自动填进输出选择器）；用户改成
        别处之后，转换/监听/删除都必须跟着他选的那条路径走，否则会出现
        「转换写到 A、删除删掉 B」这种分叉。
        """
        return self.host.offline_output_path() or default_output_path(
            self.host.offline_input_path())

    def _preview_active(self) -> bool:
        import sounddevice as sd
        try:
            s = sd.get_stream()
        except RuntimeError:
            return False  # 尚未调用过 play()，必然未在播放
        return s is not None and s.active

    def toggle_preview(self) -> None:
        """监听输出文件：播放 / 再点停止（按钮文案由宿主切换）。"""
        import sounddevice as sd

        if self._preview_active():
            sd.stop()
            self._stop_preview_ui()
            return

        # 实时变声/直通运行中禁止监听：engine.setup 把 sd.default.device 改成了
        # 实时输出设备，而 sd.play 不指定 device 就走全局默认——整段原文件会被
        # 直接播进虚拟声卡（对端听到未变声的原声），采样率不匹配时还会 -9997。
        if self.host.controller.is_running or self.host.controller.passthrough_running:
            self.host.show_warning("实时变声/原声直通运行中，监听会把文件直接播到输出设备，请先停止")
            return

        path = self._output_path()
        if not path:
            self.host.show_warning("请先选择输入文件")
            return
        if not os.path.exists(path):
            self.host.show_warning("输出文件不存在，请先完成一次转换")
            return
        try:
            data, sr = read_wav(path)
        except Exception as exc:
            self.host.show_error(f"无法读取音频文件: {exc}")
            return
        if data.ndim == 1:
            data = data[:, None]
        try:
            sd.play(data, sr)
        except Exception as exc:
            self.host.show_error(f"播放失败: {exc}")
            return

        self.host.offline_set_previewing(True, name=os.path.basename(path))
        if self._preview_timer is None:
            self._preview_timer = QTimer(self.host)
            self._preview_timer.setInterval(150)
            self._preview_timer.timeout.connect(self._poll_preview)
        self._preview_timer.start()

    def _poll_preview(self) -> None:
        """播放自然结束后复位按钮（sounddevice 的 play 流是自动关闭的）。"""
        if not self._preview_active():
            self._stop_preview_ui()

    def _stop_preview_ui(self) -> None:
        if self._preview_timer is not None:
            self._preview_timer.stop()
        self.host.offline_set_previewing(False)

    def stop_preview(self) -> None:
        """外部强制停止监听（开始转换 / 删除前调用，任意状态安全）。"""
        if self._preview_active():
            import sounddevice as sd
            sd.stop()
        self._stop_preview_ui()

    def delete_output(self) -> None:
        """删除输出文件——二次确认（宿主弹窗）后移入回收站（可恢复）。"""
        path = self._output_path()
        if not path:
            self.host.show_warning("请先选择输入文件")
            return
        if not os.path.exists(path):
            self.host.show_warning("输出文件不存在，无需删除")
            return

        if not self.host.offline_confirm_delete(path):
            return

        self.stop_preview()
        try:
            recycle_file(path)
        except Exception as exc:
            self.host.show_error(f"删除失败: {exc}")
            return
        self.host.offline_set_status("输出文件已移入回收站")

    def shutdown(self, timeout_ms: int = 5000) -> None:
        """退出程序时的清理：请求取消并等待 worker 结束。

        OfflineWorker 是 QThread（非 daemon），run() 里可能正卡在 CUDA 推理或
        模型加载中；不等待就退出会让进程挂起（「点了退出没反应」）。
        取消标志在下一个块边界被检查，故正常情况零点几秒即返回；
        仍在加载模型等长阻塞阶段时可能等到 timeout_ms，超时后照常退出，
        不让退出流程无限期卡住。

        本方法是退出路径上的最后一环，**不允许抛异常**：托盘图标此时已被
        hide，一旦异常冒出，后面的保存配置/停引擎/quit 全部不执行，表现为
        「图标没了、窗口没了、进程还在」。
        """
        worker = self.worker
        self.worker = None
        self._converting = False
        if worker is None:
            return
        try:
            running = worker.isRunning()
        except RuntimeError:
            return  # C++ 对象已随 finished→deleteLater 回收
        if not running:
            return
        worker.request_stop()
        if not worker.wait(timeout_ms):
            logger.warning("离线转换线程 %dms 内未结束（可能卡在模型加载/CUDA 调用中），继续退出", timeout_ms)

    def _release_worker(self) -> None:
        """本次转换收尾：立刻解引用 worker。

        QThread 对象的销毁由 finished→deleteLater 负责，但「还有没有 worker」
        必须当场改回 None。否则 shutdown()/cancel_conversion() 会拿到已被
        销毁的包装对象，isRunning() 抛 RuntimeError（PySide6 的 "Internal C++
        object already deleted"），退出流程在中途断掉。
        """
        self.worker = None
        self._converting = False

    def _on_progress(self, current: int, total: int) -> None:
        self.host.offline_set_progress(current, total)

    def _on_finished(self, path: str) -> None:
        """转换完成 — 线程由 finished→deleteLater 自行回收，这里只收敛状态。"""
        self._release_worker()
        self.host.offline_reset(f"完成: {os.path.basename(path)}")
        # 不调用 wait()：result_ready 在 run() 内发出，此刻线程可能尚未退出，
        # 阻塞等待会冻住 UI；对象回收交给 start_conversion 里挂的
        # finished→deleteLater（线程真正结束后才触发）。

    def _on_cancelled(self) -> None:
        self._release_worker()
        self.host.offline_reset("已取消")

    def _on_error(self, msg: str) -> None:
        """转换出错。"""
        self._release_worker()
        self.host.offline_reset("错误")
        # 与 _on_finished 一致：error 信号在 run() 内发出，此刻线程可能尚未
        # 真正退出，故不在此处析构；回收由 start_conversion 挂的
        # finished→deleteLater 保证（线程结束后才触发）。
        self.host.show_error(f"离线推理错误: {msg}")


class OfflineWorker(QThread):
    """离线推理线程：模拟播放→转换→写录，复用实时引擎全链路。

    信号名说明：完成信号叫 result_ready 而非 finished——finished 会遮蔽
    QThread 的内建 C++ 信号，两种语义分叉后极易接错（内建 finished() 表示
    线程结束、无参数；本信号携带输出路径且发出时线程可能尚未退出）。
    """

    progress = Signal(int, int)
    result_ready = Signal(str)
    error = Signal(str)
    cancelled = Signal()

    def __init__(self, params: OfflineParams, controller: "InferController", parent=None):
        super().__init__(parent)
        self.params = params
        self._controller = controller
        self._cancel_requested = False

    def request_stop(self) -> None:
        """请求取消（线程安全：bool 赋值在 GIL 下原子）。"""
        self._cancel_requested = True

    def run(self):
        try:
            # 惰性导入（避免 GUI 启动加载 torch）；置于 try 内，导入失败也经
            # error 信号上报，而不是异常逸出 QThread.run 让离线 UI 卡死。
            import torch
            self._do_run()
        except CancelledError:
            self.cancelled.emit()
        except Exception:
            tb = traceback.format_exc()
            logger.error("离线推理失败:\n%s", tb)
            self.error.emit(tb.strip())
        finally:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _do_run(self):
        # 复用实时共享引擎（经 InferController 操作，带 inference_cache）：
        # process_file 的设计契约就是离线/实时共用同一 engine（见 engine.process_file
        # 文档）。同 pth 时 load_model 命中快路径零加载，也避免与实时引擎并存导致
        # 的显存双份。互斥由 start_conversion 的 is_running 守卫保证。
        self.progress.emit(0, 100)
        self._controller.load_model(self.params.model_path, self.params.hubert)
        self.progress.emit(20, 100)

        def _progress(cur, total):
            # 推理进度占 80%（模型加载占前 20%），避免进度回退
            pct = 20 + int(cur * 80 / total) if total > 0 else 20
            self.progress.emit(pct, 100)

        def _cancel_check():
            return self._cancel_requested

        self._controller.process_file(self.params, progress_cb=_progress, cancel_cb=_cancel_check)
        self.progress.emit(100, 100)
        self.result_ready.emit(self.params.output_path)
