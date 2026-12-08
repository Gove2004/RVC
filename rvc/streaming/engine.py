"""变声引擎门面 — 实时与离线共用的唯一入口。

VoiceEngine 作为门面（Facade），内部委托给子组件：

- AudioStreams: 设备/流管理（PortAudio 封装）
- InferenceRunner: 推理调度（缓冲区/推理/效果器）
- ModelSessions: 模型生命周期（通过 InferencePipeline 间接使用）

对外接口：
- 实时: setup() / setup_out2() / stop() / running / measure_ms / infer_ms
- 模型: load_model(pth, force=False, hubert=...)
- 离线: process_file(task, pad_sec=3.0, progress_cb=None)

离线与实时走同一 InferenceRunner.process_block，保证音质一致；
文件读写的纯步骤在 rvc.streaming.offline，本层只做调度。
"""

import gc
import logging
import threading

import sounddevice as sd
import torch

from rvc.streaming import offline
from rvc.streaming.runner import InferenceRunner
from rvc.streaming.stream import AudioStreams
from rvc.core.config import FORMANT_MAX, FORMANT_MIN, HUBERT_DEFAULT, InferenceParams
from rvc.runtime import RuntimeDeviceConfig

logger = logging.getLogger(__name__)


# 实时启动预热迭代次数。职能是 GPU 时钟爬坡 + cuDNN/L2 缓存热身（与 CUDA
# Graph 无关——图捕获发生在首块缺失处，不受次数影响）。图跨重启复用时预热
# 退化为纯 replay，10 次（笔记本 GPU ≈0.3s）足够爬频，彻底去掉会让冷 GPU
# 首几秒卡顿。
_WARMUP_ITERATIONS = 10

# 后台预暖已捕获图时的点击 warmup 次数。图已就绪，warmup 退化为纯 replay，
# 只需少量迭代爬 GPU 时钟；省去首次点击现场捕获图的 ~1s 等待。
_PREWARMED_WARMUP_ITERATIONS = 2

# 驱动层延迟补偿（毫秒）。WASAPI 共享模式下 PortAudio 拿不到「系统混音器 + 声卡
# 驱动缓冲」的真实深度（硬件时间戳偏小、stream.latency 偏大），只能靠校准值补。
# 100.0 是用 tools/vb_loopback_latency.py 对拍得出的固定开销（虚拟线 + 系统混音器，
# 与块长无关）：往 CABLE Input 写噪声脉冲、从 CABLE Output 录回，扣掉写入时刻取相关峰。
# 换输出设备就不成立：走真实声卡时这一项要重新测，或直接改回 0。
_DRIVER_LATENCY_COMPENSATION_MS = 100.0


class VoiceEngine:
    """变声引擎门面 — 委托 AudioStreams 管流、InferenceRunner 推理。"""

    def __init__(self, runtime_params: InferenceParams, inference_cache=None, on_runtime_error=None):
        self.runtime_params = runtime_params
        self.inference_cache = inference_cache
        self.on_runtime_error = on_runtime_error
        self.pipeline = None
        self.running = False

        # 子组件
        self._streams = AudioStreams()
        self._runner = None  # InferenceRunner（setup 时创建）

        # 性能统计（GUI 读取）
        self.infer_ms = 0.0
        self.measure_ms = 0.0  # 端到端延迟（算法 + 驱动补偿）
        self.driver_in_ms = 0.0  # 输入延迟（块收集 + 驱动补偿）
        self.driver_out_ms = 0.0  # 输出延迟（块缓冲 + 驱动补偿）
        # 驱动层延迟补偿（毫秒）。默认取 _DRIVER_LATENCY_COMPENSATION_MS，
        # measure_ms = 2×块时长 + 推理 + 该项。取值依据见该常量。
        self._driver_latency_compensation_ms = _DRIVER_LATENCY_COMPENSATION_MS

        # 错误状态由 InferenceRunner 管理（通过属性代理访问）
        # 单例缓存，避免多处重复获取；设备编号只在首次构造时生效（见 RuntimeDeviceConfig）
        self._cfg = RuntimeDeviceConfig(self.runtime_params.audio.device_index)
        self.pth_path = ""
        self.model_sr = 0  # 模型原生采样率（load_model / setup 时赋值）
        self.device_sr = 0  # 输入设备的默认采样率（setup 时赋值，供 sr_mode="device" 用）
        # setup 会改写 sd.default.device（实时的输入/输出设备），stop 时恢复。
        # 不恢复的话，进程内其它 sounddevice 播放（离线页「监听」的 sd.play）
        # 会落到实时输出设备、以模型采样率开流——设备不接受即
        # PaErrorCode-9997「Invalid sample rate」。None = 未改写过。
        self._saved_default_device = None
        # load_model 互斥锁：后台预加载与点击变声（LoadThread）/离线转换并发
        # 调用时串行化，避免双载竞态。后到的调用方拿锁等待后命中同 pth 快路径。
        self._load_lock = threading.Lock()
        # 离线转换互斥锁：process_file 会替换 self._runner，两个并发调用会互相
        # 破坏 CUDA Graph 捕获。用非阻塞获取，冲突时立刻报错而非静默出错。
        # 后台预暖也持这把锁（它同样在建 runner），持有者身份靠 _prewarm_active 区分。
        self._offline_lock = threading.Lock()
        # runner 构建互斥锁：串行化 setup（主线程）、后台预暖 prewarm_runner 与
        # 离线 process_file。三者都经 _make_runner 写共享 pipeline.state（缓冲几何、
        # 确定性场、CUDA Graph）并捕获图，必须互斥；预暖持锁期间点击 setup 会等它
        # 完成，随后命中已捕获的图走纯 replay。
        self._setup_lock = threading.Lock()
        # 后台预暖是否正持 _offline_lock。process_file 拿锁失败时靠它区分「离线转换
        # 在跑」与「预暖在捕获图」：两种情况给用户的建议完全不同（前者要等当前转换
        # 结束或取消，后者只是引擎在后台热图，压根没有转换）。
        # 读侧不加锁——只用于挑报错措辞。写入方（预暖）在拿到锁之后置位、放锁之前
        # 清位，所以读到 True 就说明预暖确实还持着锁；最坏窗口只有收尾那几条指令。
        self._prewarm_active = False
        # 后台预暖成功时的几何签名（见 _runner_sig）。setup 命中同签名时把
        # warmup 退化为少量 replay（图已捕获，无需 10 次爬频），缩短点击出声。
        self._prewarm_sig = None

        # 不做周期性 empty_cache：稳态下分配模式固定、缓存池不再增长，回收没有
        # 收益，反而可能经分配器锁与音频回调竞争造成周期性抖动。setup/stop 各有
        # 一次 empty_cache，已覆盖真实需要回收的时机。

    # ── 错误状态属性代理（委托给 InferenceRunner） ──

    @property
    def error_count(self):
        return self._runner.state.error_count if self._runner else 0

    @property
    def last_error(self):
        return self._runner.state.last_error if self._runner else ""

    @property
    def input_pitch(self) -> float:
        """当前输入音高（Hz，音域映射之前的原始值；无声/未运行为 0）。

        只读遥测——GUI 延迟/音高显示经此门面取数，禁止穿透 pipeline 内部状态。

        **本属性不做任何 GPU 访问**：数值由音频线程在写完主输出后取回成
        Python float（此刻队列已排空，.item() 零等待），这里只读缓存。
        所以 GUI 想多快刷就多快刷，刷新频率不会反过来影响音频管线。
        """
        if self._runner is None:
            return 0.0
        return self._runner.state.input_pitch_hz

    @property
    def driver_latency_compensation(self) -> float:
        """驱动层延迟补偿（毫秒），默认见 _DRIVER_LATENCY_COMPENSATION_MS。

        该值覆盖 PortAudio 拿不到的设备侧缓冲（WASAPI 共享 + 虚拟声卡可达百毫秒）。
        换输出设备后默认值不成立，需按新设备实测后再写入。
        """
        return self._driver_latency_compensation_ms

    @property
    def runtime_error_pending(self):
        return self._runner.state.runtime_error_pending if self._runner else False

    @runtime_error_pending.setter
    def runtime_error_pending(self, value):
        if self._runner:
            self._runner.state.runtime_error_pending = value

    # ── 模型加载 ──

    def load_model(self, pth, force=False, hubert=HUBERT_DEFAULT):
        """加载模型（创建 InferencePipeline）。

        全程持 _load_lock：串行化后台预加载与 GUI/离线的并发加载请求。

        刻意**不**清 F0 提取器的 CUDA Graph：
        F0 提取器与 pth 无关，其图跨重启复用是安全的——图失效的各类根因都已
        在源头处理掉（阈值等 Python 标量编进图缓存 key、inference_mode 污染隔离、
        purge 取锁 + 同步）。各场景兜底：换 F0 方法走 switch_f0_method→release
        自清；换模型时旧模型在 InferenceCache 被淘汰的那一刻回收图缓存；
        改阈值/块时长经签名 key 自动重捕获。
        注意「静音捕获会污染图」是错误认知：图只固化计算结构，数据经静态输入
        张量每块 copy_，本架构就是静音捕获 + 真实语音回放。
        """
        with self._load_lock:
            # 快路径必须同时比对 pth 与 hubert 变体：变体是离线任务自带的参数
            # （音色页选择器 → OfflineParams），可以先 base 转一次、再 chinese 转
            # 同一个 pth。只比 pth 会命中旧 pipeline，整条链路静默用错特征器
            # （音色发闷/咬字错），无任何告警。
            if (not force and self.pipeline and self.pth_path == pth
                    and self.pipeline.hubert_variant == hubert):
                return self.pipeline.model_sr
            from rvc.pipeline.pipeline import InferencePipeline

            try:
                self.pipeline = InferencePipeline(self._cfg, pth, self.inference_cache, hubert=hubert)
                self.pipeline.load()
                # 模型权重已搬到 GPU，释放加载过程中 CPU 侧的临时张量缓存还给 OS
                torch.cuda.empty_cache()
                gc.collect()
                self.pth_path = pth
                return self.pipeline.model_sr
            except Exception as e:
                logger.error("模型加载失败：%s", e, exc_info=True)
                self.pipeline = None
                raise

    # ── 引擎启动/停止 ──

    def setup(self, sr_mode, in_dev, out_dev, block_time, crossfade_time, extra_time,
              out2_dev_idx=None):
        """启动实时变声引擎。

        Args:
            sr_mode: "model"（流按模型采样率跑）或 "device"（按设备默认采样率跑）；
                与配置层 InferenceParams.audio.sr_mode 同一套词表，不做二次翻译。
            block_time / crossfade_time / extra_time: 时长参数（秒），与
                InferenceParams.buffer 同名字段一一对应。
        """
        # 全程持 _setup_lock：与后台预暖 prewarm_runner 互斥（两者都经
        # _make_runner 写共享 pipeline.state 并捕获图）。预暖在跑时点击会等它
        # 完成，随后命中已捕获的图；running=True 也在锁内置位，预暖复检即跳过。
        with self._setup_lock:
            if self._streams.main_stream is not None:
                self.stop()
            # 仅首次保存系统默认设备（重启引擎时 stop 已恢复为系统默认，保存值不变）
            if self._saved_default_device is None:
                self._saved_default_device = tuple(sd.default.device)
            sd.default.device = [in_dev, out_dev]
            self.device_sr = int(sd.query_devices(in_dev)["default_samplerate"])
            self.model_sr = self.pipeline.model_sr
            sr = self.model_sr if sr_mode == "model" else self.device_sr

            # 设备校验与日志
            self._streams.validate_and_log_devices(in_dev, out_dev, out2_dev_idx)
            channels = self._streams.channels

            # 后台预暖已为同一几何捕获过图时，warmup 退化为少量 replay。
            sig = self._runner_sig(sr, channels, block_time, crossfade_time, extra_time)
            iters = (_PREWARMED_WARMUP_ITERATIONS if self._prewarm_sig == sig
                     else _WARMUP_ITERATIONS)

            # 推理运行器初始化（实时模式：预热后重置缓冲区）
            self._runner = self._make_runner(
                sr, channels, block_time, crossfade_time, extra_time, self.model_sr,
                reset_buffers=True, prewarm_formant=True, warmup_iters=iters)

            # 启动主流（显式指定设备，不依赖 sd.default.device）
            self._streams.start_main_stream(
                self._cb, sr, channels, self._runner.state.block_samples,
                in_dev=in_dev, out_dev=out_dev,
            )
            self.running = True
            # 本次 setup 已为该几何捕获全部图（warmup + 全量程 formant 预捕获）。
            # 记下签名：同几何再次启动（如停止后重新点「变声」）warmup 退化为
            # 少量 replay，不再付 10 次爬频的等待。
            self._prewarm_sig = sig

            # 启动副输出（如果指定）
            if out2_dev_idx is not None:
                self.setup_out2(out2_dev_idx)

    def _runner_sig(self, work_sr, channels, block_time, crossfade_time, extra_time):
        """runner 几何签名：决定图缓存键的全部输入（含模型与特征器）。

        后台预暖与点击 setup 用同一签名比对：一致说明预暖捕获的图可直接复用。
        formant 不入签名——启动时全量程档位都已预捕获（prewarm_formant），
        改 formant 只走「停止转换 → 下次启动回放已捕获的图」，几何签名与
        formant 取值无关。
        """
        return (work_sr, channels, block_time, crossfade_time, extra_time,
                self.pipeline.model_sr, self.pth_path, self.pipeline.hubert_variant)

    def prewarm_runner(self, sr_mode, in_dev, out_dev, block_time, crossfade_time,
                       extra_time):
        """后台预暖：提前捕获图，让首次点击「变声」省去现场捕获的等待。

        纯优化，失败只告警（点击路径会正常预热）。用当前配置 anticipated 几何造一个
        **临时** runner 跑 warmup + prewarm_formant，把图捕获到共享缓存的模型上；
        不挂 self._runner、不开流、不置 running。点击 setup 命中同签名即纯 replay。

        互斥：持 _offline_lock（非阻塞，离线在跑则跳过）+ _setup_lock（与 setup
        串行）。几何与点击不一致时只是图签名不命中，setup 照常现场捕获，不会出错。
        """
        if self.pipeline is None or self.running:
            return
        if not self._offline_lock.acquire(blocking=False):
            return
        # 置位后才算「预暖在跑」：process_file 拿不到 _offline_lock 时靠它区分是
        # 预暖还是真在转换（清位在放锁之前，见 __init__ 里该字段的说明）。
        self._prewarm_active = True
        try:
            with self._setup_lock:
                if self.pipeline is None or self.running:
                    return
                model_sr = self.pipeline.model_sr
                device_sr = int(sd.query_devices(in_dev)["default_samplerate"])
                sr = model_sr if sr_mode == "model" else device_sr
                in_max = int(sd.query_devices(in_dev)["max_input_channels"])
                out_max = int(sd.query_devices(out_dev)["max_output_channels"])
                channels = min(in_max, out_max, 2)
                # 临时 runner：只捕获图，不挂载、不开流（与 setup 的 _make_runner 同一函数）
                self._make_runner(
                    sr, channels, block_time, crossfade_time, extra_time, model_sr,
                    reset_buffers=True, prewarm_formant=True)
                self._prewarm_sig = self._runner_sig(
                    sr, channels, block_time, crossfade_time, extra_time)
                logger.info("后台预暖完成，首次点击「变声」将直接就绪")
        except Exception:
            logger.warning("后台预暖失败（点击变声时正常预热）", exc_info=True)
        finally:
            self._prewarm_active = False
            self._offline_lock.release()

    def _make_runner(self, work_sr, channels, block_time, crossfade_time, extra_time,
                     model_sr, *, reset_buffers=True, prewarm_formant=False,
                     warmup_iters=_WARMUP_ITERATIONS):
        """构造并初始化 InferenceRunner（实时 setup 与离线 process_file 共用）。

        只负责「造一个可用的 runner」，不写 self——由调用方决定挂在哪里。

        Args:
            work_sr: 工作采样率（流实际跑的采样率）
            channels: 通道数
            block_time: 块时长（秒）
            crossfade_time: 交叉淡化时长（秒）
            extra_time: 额外上下文时长（秒）
            model_sr: 模型原生采样率
            reset_buffers: 是否在预热后重置缓冲区（实时需要，离线不需要）
            prewarm_formant: 是否预捕获合成器图（只有实时需要）。预捕获**全量程**
                档位（FORMANT_MIN..FORMANT_MAX）：formant 下次启动才生效，运行中
                没有任何切档抓图路径，启动时必须把滑条量程内每一档的图都备好。
                图挂在共享缓存的模型上，再次启动（同模型同几何）直接回放复用。
            warmup_iters: 预热块数。图已预捕获时调用方传少量（纯 replay 爬频即可），
                否则用默认 10 次（含首块现场捕获图）。
        """
        runner = InferenceRunner(self.pipeline, self.runtime_params)
        runner.init_processing(
            work_sr, block_time, crossfade_time, extra_time, channels, model_sr)
        runner.reset_error_state()
        # 预热职能 = GPU 升频 + cuDNN/L2 缓存热身（图捕获发生在首块缺失处，
        # 与次数无关；图跨重启复用后预热已是纯 replay，见 _WARMUP_ITERATIONS 注释）。
        runner.warmup(warmup_iters)
        if prewarm_formant:
            # 全量程预捕获：formant 下次启动才生效，运行中不再有切档抓图
            # 路径，滑条量程内每一档的图都必须在流启动前备好（缺档 = 首块在
            # 回调线程现场捕获，对听者就是一次断音）。
            runner.prewarm_formant(FORMANT_MIN, FORMANT_MAX)
        if reset_buffers:
            runner.reset_buffers()
        # 预热完成后推理用固定张量尺寸，归还 PyTorch GPU 内存池中未用的缓存。
        # 混合显卡模式下 GPU 内存计入进程系统内存，这一步可省 ~300-500MB。
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return runner

    def setup_out2(self, dev_idx):
        """启动副输出流。"""
        if self._runner is None:
            raise RuntimeError("请先启动主引擎再设置副输出")
        self._streams.start_out2_stream(
            dev_idx, self._runner.state.work_sr, self._runner.state.channels, self._runner.state.block_samples
        )

    def stop(self):
        """停止引擎，关闭所有流。"""
        self.running = False
        if self._runner:
            self._runner.reset_error_state()
        self._streams.stop_all()
        # 恢复 sounddevice 全局默认设备（setup 改写过；见 _saved_default_device 注释）
        if self._saved_default_device is not None:
            sd.default.device = self._saved_default_device
            self._saved_default_device = None
        # 等待 GPU 上所有推理操作完成，确保快速 stop→start 时旧 kernel 已结束。
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        # 释放 F0 并行 stream（已同步，无在途 kernel）。下次推理惰性重建，
        # 避免每次 stop 后仍驻留一条不再使用的 CUDA stream。
        state = self._runner.state if self._runner is not None else None
        if state is not None:
            state.f0_stream = None
        # 显式回收：gc 释放 Python 侧引用（如临时张量/效果器缓存），
        # empty_cache 把 PyTorch 缓存池中的空闲块还给 CUDA 驱动。
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── 音频回调 ──

    def _cb(self, indata, outdata, frames, times, status):
        """sounddevice 回调函数 — 委托给 InferenceRunner.process_block。"""
        try:
            self._runner.process_block(indata, outdata, frames)
            self.infer_ms = self._runner.state.infer_ms
            state = self._runner.state

            # 端到端延迟 = 算法延迟 + 驱动延迟补偿
            #   算法延迟 = 2×块时长 + 推理（输入块收集 + 输出块缓冲 + GPU推理）
            #   驱动延迟 = WASAPI系统混音器 + 麦克风/声卡驱动缓冲，PortAudio 无法准确获取：
            #     - times 硬件时间戳偏小（不含系统混音器完整缓冲）
            #     - stream.latency 偏大（WASAPI共享模式下重复计算缓冲，可达500ms+）
            #   故驱动延迟只用校准值补偿（见 _DRIVER_LATENCY_COMPENSATION_MS，当前 100ms）。
            #   0.4 / 0.6 是「输入侧 / 输出侧」的分配比例。实测的 100ms 全在输出侧
            #   （写入→读出虚拟线），这个比例是沿用旧约定的估计，不是测出来的。
            block_ms = state.block_samples / state.work_sr * 1000.0 if state.work_sr else 0.0
            drv_ms = self._driver_latency_compensation_ms
            self.driver_in_ms = block_ms + drv_ms * 0.4
            self.driver_out_ms = block_ms + drv_ms * 0.6
            self.measure_ms = self.driver_in_ms + self.infer_ms + self.driver_out_ms

            # 副输出路由
            if self._streams.enable_out2:
                self._streams.push_out2(outdata)

            self._runner.acknowledge_success()
        except Exception as e:
            should_stop = self._runner.handle_error(e)
            # 先静音再打日志：这是回调线程里唯一会做格式化/文件 I/O 的地方，
            # traceback 格式化 + 写盘可能花掉可观时间，而设备此刻正等着这块
            # 数据。顺序反了就是「为了记错误而多丢一块」。
            outdata[:] = 0
            logger.error("音频回调异常(%d/%d)：%s", self._runner.state.error_count, self._runner.state.max_error_count, e, exc_info=True)

            if should_stop:
                self.running = False
                if self.on_runtime_error:
                    self.on_runtime_error(self._runner.state.last_error or "实时推理失败")
                raise sd.CallbackStop

    # ── 离线文件推理 ──

    def process_file(self, task, *, pad_sec=3.0, progress_cb=None, cancel_cb=None):
        """离线文件流式推理：「模拟播放→转换→写录」。

        把整段音频当作持续输入流，逐块走实时过程（RMS/SOLA/缓存轮换），
        与实时完全同一算法。显存封顶，音质 = 实时音质。
        块/交叉淡化/额外上下文参数从 task（InferenceParams）中读取，与实时一致。

        调用契约（现状语义，用户裁定保持）：离线与实时共用同一 engine/runner，
        本方法会替换 self._runner 并原地更新 runtime_params——
        因此**实时运行中不得调用**；先 stop() 再离线转换。

        步骤顺序有意为之：先读音频（失败即刻抛出，不动引擎状态）→ 再同步
        runtime_params → 建 runner → 逐块推理 → 写盘。

        Args:
            cancel_cb: 可选回调，返回 True 时中止推理（抛出 CancelledError）。
        """
        # 离线全程按模型原生采样率跑（work_sr == model_sr），不做设备率重采样：
        # 输出文件要和模型同域，多一次重采样只丢精度。
        #
        # 互斥：本方法会替换 self._runner 并原地改 runtime_params，两个并发调用
        # 会互相踩（实测两线程同时进来，CUDA Graph 捕获被对方破坏，抛
        # AcceleratorError，且**两路都没产出文件、只有一路报错**）。
        # GUI 侧有三道守卫（_converting / is_running / is_engine_loading），当前
        # 不可达；这里兜住的是「非 GUI 调用方 / 将来守卫被改」的情况——
        # 拿到锁失败时给出可读报错，而不是让它变成难查的 CUDA 错误。
        #
        # 这把锁也由后台预暖持有（prewarm_runner），必须区分两种持有者：否则
        # 窗口刚开、预暖还在全量程捕获 formant 图时点「离线转换」，用户会被告知
        # 「已有离线转换正在进行」——而实际上一个转换都没有。
        if not self._offline_lock.acquire(blocking=False):
            if self._prewarm_active:
                raise RuntimeError(
                    "后台预暖正在进行（正在预捕获 CUDA Graph，通常几秒到几十秒），"
                    "当前并没有离线转换在跑。等预暖结束后再试即可。"
                )
            raise RuntimeError(
                "已有离线转换正在进行（process_file 不可重入）。"
                "离线与实时共用同一 engine/runner，请等当前转换结束或取消后再试。"
            )
        try:
            return self._process_file_locked(task, pad_sec, progress_cb, cancel_cb)
        finally:
            self._offline_lock.release()

    def _process_file_locked(self, task, pad_sec, progress_cb, cancel_cb):
        """process_file 的实际实现（持 _offline_lock 时调用）。"""
        model_sr = self.pipeline.model_sr
        wav = offline.load_audio_at_sr(task.input_path, model_sr)

        # 与 setup 互斥，只包住「写共享 state」的这一小段——不是整个转换：
        # update_from 会改所有持有该对象引用者看到的参数，_make_runner 会重写
        # 缓冲几何/确定性场并捕获图，此刻若 setup 正在启动实时流，两边会互相
        # 踩坏（engine 注释里记过并发捕获抛 AcceleratorError 的先例）。
        # 锁序与 prewarm_runner 一致（先 offline 后 setup），不会成环。
        # 非阻塞：setup 持锁直到开流完成（含 10 次预热与全量程 formant 预捕获），
        # 等它会卡住调用方几十秒；直接报可读错更符合「引擎正在启动」这个事实。
        if not self._setup_lock.acquire(blocking=False):
            raise RuntimeError(
                "实时引擎正在启动（尚未完成开流），此刻不能开始离线转换。"
                "请等启动结束，或先停止实时变声再试。"
            )
        try:
            # 原地更新 runtime_params 字段（不替换对象引用，已创建的 runner 自动生效）
            self.runtime_params.update_from(task)

            # 从 task 中读取缓冲区参数，与实时 setup 保持一致
            self._runner = self._make_runner(
                model_sr, 1,
                task.buffer.block_time, task.buffer.crossfade_time, task.buffer.extra_time,
                model_sr,
                reset_buffers=False,   # 离线不清 pipeline 缓冲，避免丢掉 pad 上下文
            )
        finally:
            self._setup_lock.release()
        # 但必须重置有状态效果器（SOLA 缓冲等），避免 warmup 零块污染上下文缓存
        self._runner.effects.reset()

        result = offline.run_stream(
            wav, self._runner, self._runner.state.block_samples, int(model_sr * pad_sec),
            progress_cb, cancel_cb,
        )
        offline.write_output(result, task.output_path, model_sr)
        return result

