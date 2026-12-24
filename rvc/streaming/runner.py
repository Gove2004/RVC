"""推理运行器 — 封装实时推理的缓冲区管理、推理调用、效果器链。

架构：
- 所有跨块持续状态统一放在 EngineState（与 InferencePipeline 共享）
- InferenceRunner 只持有 pipeline/runtime_params 引用，不重复持有状态字段
- 每块复用 InferenceContext（单块临时状态）
- process_block 按阶段执行：
    stage_input：硬件输入 + 缓冲区滚动 + work_sr→16k 重采样
    stage_features：HuBERT 特征提取（pipeline.extract_features，F0 原始提取也在此启动）
    stage_f0：F0 同步/截断 + 后处理 + 特征上采样（pipeline.postprocess_features）
    stage_synthesis：合成器推理 + 模型→工作采样率重采样 + formant + 长度对齐
    stage_output：RMS 混合 + SOLA + 硬件输出
- formant 下次启动生效：启动时全量程档位预捕获（prewarm_formant），运行中
  只回放已捕获的图；改 formant 由 GUI 停止转换，新值下次启动生效，无运行中抓图
"""
import logging
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchaudio.transforms import Resample as TatResample

from rvc.core.constants import (
    HUBERT_FRAME_SIZE,
    HUBERT_SAMPLE_RATE,
)
from rvc.pipeline.synthesis import apply_formant_resample, formant_resample_freqs
from rvc.streaming.buffers import buffer_geometry, formant_frame_range
from rvc.streaming.effects import AudioProcessor
from rvc.streaming.output import write_main_output

logger = logging.getLogger(__name__)


class InferenceRunner:
    """推理运行器 — 管理实时推理的缓冲区与处理流程。

    所有跨块持续状态放在 EngineState（与 pipeline 共享），本类不重复持有。
    process_block 按角色名阶段闭环执行：stage_input → stage_features/stage_f0
    → stage_synthesis → stage_output。
    """

    # 类级缺省供测试用 InferenceRunner.__new__ 桩直接调 _stage_preprocess
    _anchor_16k = None
    _anchor_samples = 0

    def __init__(self, pipeline, runtime_params):
        self.pipeline = pipeline
        self.runtime_params = runtime_params

        # 共享 EngineState（pipeline 创建并持有，device 已在 pipeline 构造时设置）
        self.state = pipeline.state

        # 单块上下文（复用实例，每块 reset()）
        self.ctx = pipeline.ctx

        # 输出效果器（RMS 混合 + SOLA）由 runner 直接持有：
        # 它们是输出侧效果，不属于推理状态（pipeline 产物止于合成音频块）
        self.effects = AudioProcessor()

        # 上下文锚点（16k 域固定前缀；空/加载失败 = 不启用）
        self._anchor_16k = None
        self._anchor_samples = 0

    def init_processing(self, work_sr: int, block_time: float, crossfade_time: float,
                        extra_time: float, channels: int, model_sr: int) -> None:
        """初始化所有缓冲区和计算参数，直接写入 EngineState。

        Args:
            work_sr: 工作采样率（流实际跑的采样率，模型率或设备率之一）
            block_time: 块时长（秒）
            crossfade_time: 交叉淡化时长（秒）
            extra_time: 额外上下文时长（秒）
            channels: 通道数
            model_sr: 模型原生采样率
        """
        state = self.state
        state.work_sr = work_sr
        state.model_sr = model_sr
        state.channels = channels

        geo = buffer_geometry(work_sr, block_time, crossfade_time, extra_time)
        state.samples_per_centis = geo.samples_per_centis
        state.block_samples = geo.block_samples
        state.crossfade_samples = geo.crossfade_samples
        state.sola_buffer_samples = geo.sola_buffer_samples
        state.sola_search_samples = geo.sola_search_samples
        state.extra_samples = geo.extra_samples
        state.block_samples_16k = geo.block_samples_16k
        state.skip_head = geo.skip_head
        state.return_length = geo.return_length

        # 启动时以配置值初始化，会话内不再改写：formant 下次启动才生效，
        # 改值由 GUI 停止转换，下次启动的新 runner 重新从这里取配置值。
        # 每换一个 formant 档位就是另一张合成器图（输出形状随 return_length2 变），
        # 全量程档位在 prewarm_formant 里预捕获，运行中只回放（上游 rtrvc 口径）。
        state.formant_factor = 2.0 ** (float(self.runtime_params.voice.formant) / 12.0)

        # work_sr 滚动缓冲区
        state.input_wav_work = torch.zeros(geo.work_buffer_samples, device=state.device)
        state.input_wav_work_swap = torch.empty_like(state.input_wav_work)

        # 16k 滚动缓冲区（HuBERT / F0 用）
        state.input_wav_16k = torch.zeros(geo.buffer_16k_samples, device=state.device)
        state.input_wav_16k_swap = torch.empty_like(state.input_wav_16k)

        # pinned memory 双缓冲（异步 DMA 交替使用，避免下一块覆写时上一块 DMA 未完成）
        state.in_pin = [
            torch.empty(state.block_samples, dtype=torch.float32, pin_memory=True),
            torch.empty(state.block_samples, dtype=torch.float32, pin_memory=True),
        ]
        # 对应的 numpy 视图：每块单声道化直接写进 pinned，省掉一次分配与一次拷贝
        # （pinned 张量尺寸在会话内固定，视图可以一直复用）
        state.in_pin_np = [buf.numpy() for buf in state.in_pin]
        state.in_pin_idx = 0

        # pinned memory 用于快速 GPU→CPU 传输（输出侧）。单缓冲即可：D2H 是
        # 同步的，拷完立刻被复制进设备缓冲，不存在两块同时在飞。
        # SOLA 输出恒为 block_samples（对齐契约），长度异常块由 write_main_output
        state.out_pin = torch.empty(state.block_samples, dtype=torch.float32, pin_memory=True)

        # 重采样器（work_sr → 16k）
        state.resampler_work_to_16k = TatResample(work_sr, HUBERT_SAMPLE_RATE, dtype=torch.float32).to(state.device)

        # 重采样器（模型采样率 → work_sr）。两者相同（sr_mode="model"）时不需要
        if model_sr != work_sr:
            state.resampler_model_to_work = TatResample(model_sr, work_sr, dtype=torch.float32).to(state.device)
        else:
            state.resampler_model_to_work = None

        # z_p 固定噪声场（须在 CUDA Graph 捕获前预生成，形状精确等于 m_p）
        self._init_deterministic_fields()
        # 上下文锚点：须在 deterministic fields 之后读 dec_context_left 做边界裁剪
        self._init_anchor()

        # 效果器（RMS + SOLA）；sola_buffer_samples 已在上面统一计算（单源）
        self.effects.setup(
            work_sr, state.block_samples, state.sola_buffer_samples,
            state.sola_search_samples, state.device,
        )

    def _init_deterministic_fields(self) -> None:
        """预生成三类确定性场：z_p 后验噪声、NSF 激励噪声、谐波源绝对相位。

        形状必须精确：z 场与 m_p 严格同形；激励场长度 = 合成窗帧数·upp
        （SineGen 收到的是**未拉伸**的窗口帧）。
        """
        state = self.state
        if state.synthesizer is None or state.hubert_model is None:
            raise RuntimeError("init_processing 需要已加载的 HuBERT 与合成器")

        # 必须在任何 CUDA Graph 捕获**之前**预生成（捕获期间建张量会落进图的
        # 私有内存池，跨图复用直接报错）。每次 init_processing 重建（块参数可能变）。
        # 长度按 HuBERT 卷积栈精确算出，不能用 skip_head + return_length 估：
        # feats_up 的实际长度是 (hubert_frames + 1) * 2（+1 是上采样的末帧重复）。
        from rvc.models.synthesizer import (
            DECODER_CONTEXT_FRAMES,
            flow_lead_frames,
        )
        from rvc.pipeline.features import hubert_frame_count

        p_len = 2 * (hubert_frame_count(state.hubert_model, state.input_wav_16k.numel()) + 1)
        # 消费区 [skip_head, skip_head+return_length) 必须落在 p_len 内：p_len 是
        # 2×(HuBERT 帧数+1)，与缓冲时长不整除时会比需求多 0~1 帧（crossfade>
        # 100ms 时更多），但绝不能少——少了消费窗会被截断成静默/错位。
        need = int(state.skip_head) + int(state.return_length)
        if p_len < need:
            raise RuntimeError(
                f"缓冲几何与 HuBERT 帧数不匹配：p_len={p_len} < skip_head+return_length={need}"
                f"（extra={state.extra_samples}, return_length={state.return_length}）"
            )

        # decoder 两侧上下文：左靠 extra 提供的 skip_head 帧，右靠消费窗右侧的
        # 余量 (p_len - need)。两者都不一定够（extra_time 很小、crossfade≈S 时余量
        # 为 0），所以按实际可用量夹一次——夹到 0 就退化成"窗口裸边合成"，即
        # 没有上下文补偿时的行为，不会越界。
        state.dec_context_left = max(0, min(DECODER_CONTEXT_FRAMES, int(state.skip_head)))
        state.dec_context_right = max(0, min(DECODER_CONTEXT_FRAMES, p_len - need))

        # z 场从 flow_head 起（长度 = p_len - flow_head）：flow 的左侧上下文按
        # decoder 窗**最左帧**再往前算，所以补了 left 帧之后 flow_head 必须跟着
        # 前移 left 帧——不然新补的那 left 帧只有 24-left 帧 flow 历史，是边缘产物。
        flow_head = flow_lead_frames(state.skip_head, state.dec_context_left)
        # m_p 长度 = p_len - flow_head：infer 里 enc_p 收 flow_head 后统一切头，
        # z 场必须与它同形。
        length = p_len - flow_head

        dtype = torch.float16
        state.noise_z = torch.randn(
            1, state.synthesizer.inter_channels, length,
            device=state.device, dtype=dtype)
        state.noise_z_scratch = torch.empty_like(state.noise_z)

        upp = int(state.synthesizer.dec.upp)
        n_exc = state.synth_window_frames * upp
        state.exc_noise = torch.randn(
            1, n_exc, 1, device=state.device, dtype=dtype)
        state.exc_noise_scratch = torch.empty_like(state.exc_noise)
        state.exc_noise_upp = upp
        # 谐波源绝对相位：从 0 起累加，每块推进"已滚出窗口"的帧相位增量。
        # dtype 与噪声场分开：相位是 [0,1) 的周期数，fp16 的半 ulp 在这里是
        # 2.4e-4 周 = 0.088°，每块给正弦激励一次 -56dB 量级的相位量化；fp32
        # 直接到 1e-7 量级，而 SineGen 内部本来就按 fp32 算相位（见 _f02sine）。
        # 噪声场保持 fp16：它们是 fp16 卷积的直接输入，多存几位没有意义。
        state.sine_phase0 = torch.zeros(1, 1, 1, device=state.device, dtype=torch.float32)
        state.sine_upp = upp

    def _init_anchor(self) -> None:
        """加载上下文锚点并限制在纯上下文区（不侵入合成窗/decoder 左侧上下文）。"""
        self._anchor_16k = None
        self._anchor_samples = 0
        path = (getattr(self.runtime_params, "anchor_path", "") or "").strip()
        if not path:
            return
        from rvc.core.constants import ANCHOR_DURATION_DEFAULT
        from rvc.streaming.anchor import load_anchor_16k

        duration = getattr(self.runtime_params, "anchor_duration", ANCHOR_DURATION_DEFAULT)
        anchor = load_anchor_16k(path, duration)
        if anchor is None:
            return
        state = self.state
        # 合成窗口起点 = skip_head - dec_context_left；锚点只能占这个位置之前的帧，
        # 否则会被 decoder/合成器当作真实左上下文直接消费。
        head_frame = max(0, int(state.skip_head) - int(state.dec_context_left))
        max_samples = head_frame * HUBERT_FRAME_SIZE
        n = min(int(anchor.size), max_samples)
        if n <= 0:
            logger.warning(
                "当前额外推理时长过短，放不下上下文锚点，已禁用锚点（需在合成窗起点前留出上下文区）")
            return
        if n < anchor.size:
            logger.warning("额外推理时长较短，上下文锚点截短为 %.2fs（原始 %.2fs）",
                           n / 16000.0, anchor.size / 16000.0)
        self._anchor_16k = torch.from_numpy(anchor[:n].copy()).to(device=state.device)
        self._anchor_samples = n

    def _pin_anchor_prefix(self) -> None:
        """把锚点写回 16k 窗最旧端前缀；每块左移后调用，保证锚点常驻。"""
        if self._anchor_samples <= 0 or self.state.input_wav_16k is None:
            return
        self.state.input_wav_16k[:self._anchor_samples].copy_(self._anchor_16k)

    def _advance_noise_fields(self) -> None:
        """让两类噪声场随缓冲内容前进（内容 ↔ 噪声样本逐一绑定）。

        每块调用一次，且必须在 `_stage_preprocess`（缓冲已左移）之后、合成之前。
        步长按**内容**算：z 场按 10ms 帧（adv 帧），激励场按未拉伸域的样本
        （adv·upp）。都是整数步长，不会随块数累积分数偏移。
        """
        state = self.state
        zc = int(state.samples_per_centis)
        if zc <= 0:
            return
        adv_frames = int(state.block_samples // zc)
        # z 场形状 (1, C, L)：帧轴在最后一维
        self._roll_noise_field("noise_z", adv_frames, axis=-1)
        # 激励场形状 (1, L·upp, 1)：样本轴在 dim=1（SineGen 的 (B, T, dim) 布局）
        self._roll_noise_field("exc_noise", adv_frames * state.exc_noise_upp, axis=1)

    def _roll_noise_field(self, attr: str, adv: int, axis: int) -> None:
        """把噪声场沿 `axis` 左移 adv 并给尾部补新噪声（乒乓缓冲，零分配）。"""
        state = self.state
        cur = getattr(state, attr)
        scratch = getattr(state, attr + "_scratch")
        length = cur.shape[axis]
        step = min(int(adv), length)
        # inference_mode(False)：本方法在 process_block 的 inference_mode 内被调用，
        # 而 .normal_() 之后这块张量还要作为图输入参与 copy_，必须保持普通张量语义。
        with torch.inference_mode(False):
            if step >= length:
                # 整场重新采样（块长 >= 场长）
                scratch.normal_()
            else:
                scratch.narrow(axis, 0, length - step).copy_(
                    cur.narrow(axis, step, length - step))
                scratch.narrow(axis, length - step, step).normal_()
        setattr(state, attr, scratch)
        setattr(state, attr + "_scratch", cur)

    def warmup(self, n: int = 2) -> None:
        """预热引擎：用静音数据跑 n 个完整块（GPU 爬频 + cuDNN/L2 热身）。

        CUDA Graph 的**捕获**发生在第一个「签名未命中」的块上，与 n 无关（n 只
        决定随后还能回放几次）。
        """
        state = self.state
        if self.pipeline is None or state.input_wav_16k is None:
            return
        frames = state.block_samples
        indata = np.zeros((frames, state.channels), dtype=np.float32)
        outdata = np.zeros((frames, state.channels), dtype=np.float32)
        try:
            with torch.inference_mode():
                for _ in range(n):
                    self.process_block(indata, outdata, frames)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as exc:
            logger.warning("预热失败，不影响运行: %s", exc)

    def prewarm_formant(self, formant_min: float, formant_max: float) -> None:
        """预捕获给定 formant 量程内各档位的合成器图（必须在音频流启动前调用）。

        formant 经 return_length2 决定合成器输出形状，每换一个整数帧数就是另一
        张图，各持一份私有显存池。帧数的基准是消费区 **return_length**（上游
        `ceil(return_length * factor)`；decoder 上下文的比例由此在 infer 内部
        换算，不增加档位）。缺图时捕获发生在音频回调线程里，单张捕获约 1s
        （实测，首张含 cuDNN 冷启更贵），对听者就是一次断音。实时启动传入全量程
        （FORMANT_MIN..FORMANT_MAX，见 VoiceEngine._make_runner）：formant 下次
        启动才生效，运行中只回放，量程内每一档都必须在开流前备好。图挂在共享缓存
        的模型上，同模型同几何的再次启动直接回放复用，不再重新捕获。

        只在流启动前调用：此刻没有在途回放，捕获不会与回放互相干扰。各档位用
        静音输入，调用方随后 reset_buffers() 清掉静音上下文。

        Args:
            formant_min / formant_max: 量程（半音）；两者相等即只捕获一档
        """
        state = self.state
        if self.pipeline is None or state.input_wav_16k is None or state.return_length <= 0:
            return

        saved = state.formant_factor
        ratio = state.return_length
        frames = state.block_samples
        indata = np.zeros((frames, state.channels), dtype=np.float32)
        outdata = np.zeros((frames, state.channels), dtype=np.float32)
        try:
            with torch.inference_mode():
                for frames_rl2 in formant_frame_range(state.return_length, formant_min, formant_max):
                    # 该档位的代表因子：ceil(rl * (rl2/rl)) 恰为 rl2（上游帧数口径）
                    state.formant_factor = frames_rl2 / ratio
                    self.process_block(indata, outdata, frames)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as exc:
            logger.warning("formant 图预捕获失败，缺图档位的首块将在回调线程现场捕获: %s", exc)
        finally:
            state.formant_factor = saved

    def _advance_sine_phase(self, pitchf) -> None:
        """推进谐波源绝对相位：加上「已滚出窗口」的 adv 帧相位增量。

        SineGen 的相位从本块 f0 第 0 帧起算（= 把窗口起点当相位零点），同一段
        内容在相邻块里起始相位因此不同。这里维护跨块累加的绝对相位：本块窗口
        起点相对下一块前进 adv 帧，故增量 = Σ(f0·upp/sr) 周，取模 1 保持有界。
        累加与推进同口径，于是**同一绝对内容位置的相位在相邻块里相等**。

        `pitchf` 是整窗后处理后的连续 F0 (1, p_len)，首 adv 帧正是被下一块
        窗口起点跨过的那几帧。

        窗口起点是 `skip_head - dec_context_left`（decoder 吃了左侧上下文，
        激励也必须从同一帧起算，否则窗口内的正弦相位整体偏几帧）。
        """
        state = self.state
        adv = max(1, int(state.block_samples // state.samples_per_centis))
        head = int(state.skip_head) - int(state.dec_context_left)
        seg = pitchf[:, head:head + adv]
        # fp32 里算增量再落回场的 dtype：一帧的周期数 = f0·upp/sr，与 SineGen
        # 内部的 cumsum+fmod 同口径
        cycles = (seg.float().sum() * (float(state.sine_upp) / float(state.model_sr))).to(
            state.sine_phase0.dtype)
        state.sine_phase0.add_(cycles).fmod_(1.0)

    def reset_buffers(self) -> None:
        """重置所有缓冲区与确定性场（warmup/预捕获后调用，避免静音数据污染）。

        噪声场在这里重新随机：预热跑过多轮 process_block，每次都推进噪声场，
        结束后它已不对应新会话的起点。相位归零。
        """
        state = self.state
        self.effects.reset()
        if state.input_wav_work is not None:
            state.input_wav_work.zero_()
        if state.input_wav_16k is not None:
            state.input_wav_16k.zero_()
            self._pin_anchor_prefix()
        state.noise_z.normal_()
        state.exc_noise.normal_()
        state.sine_phase0.zero_()

    def reset_error_state(self) -> None:
        self.state.reset_error_state()

    def acknowledge_success(self) -> None:
        """每块推理成功后清零错误计数（连续 N 次错误才停止）。"""
        self.state.error_count = 0

    def handle_error(self, error: Exception) -> bool:
        return self.state.handle_error(error)

    # ── 主处理入口（五阶段闭环） ──

    def process_block(self, indata: np.ndarray, outdata: np.ndarray, frames: int) -> None:
        """处理一块音频，执行完整的五阶段闭环，直接写入 outdata。

        stage_input：硬件输入 + 缓冲区滚动 + work_sr→16k 重采样
        stage_features / stage_f0：HuBERT 特征 + F0 原始提取
        （F0 后处理 + 特征上采样在 postprocess_features）
        stage_synthesis：合成器推理 + formant（模型率域）+ 模型→工作采样率重采样 + 长度对齐
        stage_output：RMS 混合 + SOLA + 硬件输出

        Args:
            indata: 输入音频（numpy array，shape=(frames, channels)）
            outdata: 输出音频缓冲区（numpy array，shape=(frames, channels)）
            frames: 帧数
        """
        state = self.state
        ctx = self.ctx
        t0 = time.perf_counter()
        # 热读 runtime_params：GUI 线程可能正在写，但 CPython float 赋值原子，
        # 读到旧值或新值都安全（最多影响当前块的混合比例，不会崩溃）。
        # 标量在块首一次性快照：它在块尾才被消费。
        p_rms_mix = self.runtime_params.rms_mix

        with torch.inference_mode():
            # ── stage_input：硬件输入 + 缓冲区滚动 + work_sr→16k 重采样 ──
            mono = self._stage_input(indata)
            self._stage_preprocess(mono)
            # 缓冲已左移 adv，噪声场同步前进：同一绝对内容位置必须对应同一个 ε
            self._advance_noise_fields()

            # ── stage_features / stage_f0：HuBERT 特征 + F0 原始提取 ──
            ctx.reset(self.runtime_params)
            feats = self.pipeline.extract_features()

            # ── stage_f0 后处理（F0 后处理 + 特征上采样） ──
            pitch, pitchf, feats = self.pipeline.postprocess_features(feats)

            # ── stage_synthesis：合成器推理 + formant（模型率域）→ 模型→工作采样率重采样 ──
            infer = self.pipeline.synthesize_audio(feats, pitch, pitchf)
            # 相位场前进：下一块窗口起点跨过的正是本块 F0 的前 adv 帧
            self._advance_sine_phase(pitchf)
            # formant 重采样按上游在模型采样率域完成（upp_res → sr//100），
            # 之后才做模型率 → 工作采样率重采样
            infer = self._stage_formant(infer)
            # 模型采样率 → 工作采样率 重采样（如果需要）
            if state.resampler_model_to_work:
                infer = state.resampler_model_to_work(infer)
            # 长度对齐到 SOLA 固定消费窗
            infer = self._stage_align(infer)

            # ── stage_output：RMS + SOLA + 硬件输出 ──
            # work 缓冲不含 extra 上下文（见 buffer_geometry），但它比合成窗长
            # `crossfade - sola_buffer`：那段正是消费窗末端到缓冲末端的距离，
            # RMS 取缓冲前 n 个样本时才与 infer 落在同一段内容上。
            ref = state.input_wav_work
            block = self.effects.process_output(infer, ref, p_rms_mix)

            # 硬钳位到 [-1, 1]：写设备前的最后一道保护，**必须无条件执行**。
            # RMS 混合（rvc/dsp/rms.py）会乘上 (r1/r2)^(1-rms_mix) 这个增益源，
            # 参考音量更大时该增益 > 1，block 可能越界。钳位是一次逐元素比较，
            # 相对块预算可忽略。
            block.clamp_(min=-1.0, max=1.0)

            # 硬件输出（写入 outdata；out_pin 走 pinned DMA，避免每块分配 pageable 临时内存）
            write_main_output(block, outdata, state.channels, state.out_pin)

            # 音高遥测取回成 Python float：放在同步 D2H 之后，本块的 GPU 队列
            # 已经排空，.item() 几乎零等待。反过来（让 GUI 线程自己 .item()）
            # 每一次刷新都是一次真实的队列排空——刷得越快，越会踩停音频管线。
            stat = state.last_input_pitch_gpu
            if stat is None:
                state.input_pitch_hz = 0.0
            else:
                pitch_sum, count = stat
                state.input_pitch_hz = float((pitch_sum / count.clamp(min=1)).item())

        state.infer_ms = (time.perf_counter() - t0) * 1000

    # ── stage_input：硬件输入 ──

    def _upload_input(self, indata: np.ndarray) -> torch.Tensor:
        """单声道化 + pinned 双缓冲 + CPU→GPU 异步上传。

        返回 GPU 上的单声道张量。

        双缓冲：块 N 用 pin_a 做异步 DMA，块 N+1 用 pin_b，互不干扰。
        异步 DMA（non_blocking=True）：CPU 不等待传输完成，立即提交后续
        GPU 算子（HuBERT 等），传输与计算在 GPU 侧自动重叠。
        后续 GPU 算子在同一 stream 上，会自动等待 DMA 完成，无需显式同步。
        """
        state = self.state
        n = indata.shape[0]
        # 交替使用双缓冲
        pin = state.in_pin[state.in_pin_idx]
        pin_np = state.in_pin_np[state.in_pin_idx]
        state.in_pin_idx ^= 1
        # 直接写进 pinned 内存：indata.mean(axis=1) 会为每块新分配一个 float32
        # 数组，再经 torch.from_numpy 拷进 pinned —— 双声道输入就是每块一次
        # 8KB 分配 + 一次多余的 CPU→CPU 拷贝，而回调线程最不该做的就是这个。
        if indata.ndim == 1:
            np.copyto(pin_np[:n], indata)
        elif indata.shape[1] == 1:
            np.copyto(pin_np[:n], indata[:, 0])
        else:
            np.mean(indata, axis=1, out=pin_np[:n])
        if state.input_gpu is None or state.input_gpu.shape[0] < n:
            state.input_gpu = torch.empty(n, device=state.device, dtype=torch.float32)
        state.input_gpu[:n].copy_(pin[:n], non_blocking=True)  # 异步 DMA，CPU 不等
        return state.input_gpu[:n]

    def _stage_input(self, indata: np.ndarray) -> torch.Tensor:
        """stage_input：硬件输入 → GPU（复用 _upload_input）。"""
        return self._upload_input(indata)

    # ── stage_input：输入预处理（缓冲区滚动 + work_sr→16k 重采样） ──

    def _stage_preprocess(self, mono: torch.Tensor) -> None:
        """缓冲区滚动 + work_sr→16k 重采样。

        使用双缓冲交换避免额外拷贝。16k 重采样只处理新块（带额外上下文抵消重采样延迟）。
        """
        state = self.state

        # 16k 缓冲区左移（双缓冲交换）— 末尾块随后被重采样输出覆盖，无需 zero_
        state.input_wav_16k_swap[:-state.block_samples_16k].copy_(state.input_wav_16k[state.block_samples_16k:])
        state.input_wav_16k, state.input_wav_16k_swap = state.input_wav_16k_swap, state.input_wav_16k

        # work_sr 缓冲区左移（双缓冲交换）— 末尾块随后被 mono 覆盖，无需 zero_
        state.input_wav_work_swap[:-state.block_samples].copy_(state.input_wav_work[state.block_samples:])
        state.input_wav_work, state.input_wav_work_swap = state.input_wav_work_swap, state.input_wav_work
        state.input_wav_work[-mono.shape[0]:] = mono

        # 只重采样新块（带额外 2 厘秒样本上下文抵消重采样延迟），输出跳过前 HUBERT_FRAME_SIZE 样本
        resampler_in = state.input_wav_work[-mono.shape[0] - 2 * state.samples_per_centis:]
        resampler_out = state.resampler_work_to_16k(resampler_in)[HUBERT_FRAME_SIZE:]
        # 只写当前块（最后 block_samples_16k 样本），不写修正帧（前 160 样本）：
        # 修正帧会覆盖上一块最后 10ms，让 HuBERT 看到的历史在每次推理中都被改写，
        # 连续累积后特征漂移。
        target_len = state.block_samples_16k
        state.input_wav_16k[-target_len:] = resampler_out[-target_len:]
        # 锚点常驻最旧端：窗口左移后把固定前缀写回，实时历史仍占其余区域
        self._pin_anchor_prefix()

    # ── stage_synthesis：formant 重采样 + 长度对齐 ──

    def _stage_formant(self, infer: torch.Tensor) -> torch.Tensor:
        """formant 共振峰偏移（模型采样率域，按上游 rtrvc.py 公式）。

        拉伸在合成器里（按 `return_length2 = ceil(return_length * factor)` 帧
        合成），压缩在这里按上游的 `upp_res = floor(factor * model_sr / 100)`
        → `model_sr // 100` 重采样：只取前 `return_length * upp_res` 个样本，
        重采样后长度回到 `return_length * (model_sr // 100)`。之后才交给
        模型率 → 工作采样率重采样。

        因子落在 0 半音附近导致 `upp_res == model_sr // 100` 时与上游一致跳过
        重采样，随后由 `_stage_align` 裁齐到固定消费窗。
        """
        state = self.state
        orig, new = formant_resample_freqs(state.formant_factor, state.model_sr)
        if orig == new:
            return infer
        need = int(state.return_length) * orig
        if infer.shape[0] < need:
            infer = F.pad(infer, (0, need - infer.shape[0]))
        elif infer.shape[0] > need:
            infer = infer[:need]
        return apply_formant_resample(
            infer, orig, new, state.resample_kernel, state.device,
        ).squeeze()

    def _stage_align(self, infer: torch.Tensor) -> torch.Tensor:
        """把合成（及重采样）后的音频裁/补到 SOLA 固定消费窗长度。

        `expected` 里的 sola_search 部分 SOLA 从不读取（它只用 block +
        sola_buffer），所以即使尾部补零，补的也落在这段死区里。
        """
        state = self.state
        expected = state.block_samples + state.sola_buffer_samples + state.sola_search_samples
        if infer.shape[0] > expected:
            infer = infer[:expected]
        elif infer.shape[0] < expected:
            infer = F.pad(infer, (0, expected - infer.shape[0]))
        return infer
