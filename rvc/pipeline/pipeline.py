"""实时语音转换管线 — stage_features / stage_f0 / stage_synthesis 三个推理阶段。

架构：
- 持有 EngineState（跨块持续状态：模型引用、缓冲区、合成器缓存等）
- 每块复用 InferenceContext（单块临时状态）
- extract_features（stage_features：HuBERT 特征提取；F0 原始提取也在本方法末尾启动）
  → postprocess_features（stage_f0：F0 同步/截断 + 后处理 + 特征上采样）
  → synthesize_audio（stage_synthesis）
- formant 因子存于 state.formant_factor；按上游 rtrvc.py 向上取整后的消费帧数
  写在 ctx.return_length2，输出侧按 upp_res = floor(factor * model_sr / 100)
  重采样（见 synthesis.formant_resample_freqs）

对外接口：__init__ / load() / extract_features() / postprocess_features() / synthesize_audio()
"""
import logging

import torch

from rvc.core.config import HUBERT_DEFAULT
from rvc.pipeline.state import EngineState
from rvc.pipeline.context import InferenceContext
from rvc.pipeline.cache import default_inference_cache
from rvc.pipeline.features import extract_hubert_features, upsample_features
from rvc.pipeline.pitch.extractor import postprocess_f0, create_f0_extractor
from rvc.pipeline.sessions import ModelSessions
from rvc.pipeline.synthesis import cached_long_tensor, infer_synth_audio, quantize_formant_frames
from rvc.core.constants import HUBERT_SAMPLE_RATE

logger = logging.getLogger(__name__)


class InferencePipeline:
    """实时语音转换管线 — stage_features / stage_f0 / stage_synthesis。

    用法:
        pipeline = InferencePipeline(device_config, pth_path, hubert="contentvec")
        pipeline.load()
        feats = pipeline.extract_features(config)
        pitch, pitchf, feats = pipeline.postprocess_features(feats)
        output = pipeline.synthesize_audio(feats, pitch, pitchf)
    """

    def __init__(self, device_config, pth_path, inference_cache=None, hubert: str = HUBERT_DEFAULT):
        """初始化推理管线。

        Args:
            device_config: 设备配置（仅 device）
            pth_path: 模型权重文件路径
            inference_cache: 推理缓存（默认使用全局缓存）
            hubert: HuBERT 模型变体（见 HUBERT_VARIANTS），缺省取 HUBERT_DEFAULT
        """
        # 创建跨块持续状态
        self.state = EngineState()
        self.state.device = device_config.device
        self.state.inference_cache = inference_cache or default_inference_cache

        self.pth_path = pth_path
        self.hubert_variant = hubert

        # 单块上下文（复用实例，每块 reset()）
        self.ctx = InferenceContext()

    # ── 便捷属性 ──

    @property
    def model_sr(self) -> int:
        return self.state.model_sr

    # ── 模型加载 ──

    def load(self) -> None:
        """加载模型（HuBERT + 合成器），通过 ModelSessions 缓存复用。"""
        sessions = ModelSessions(self.state.device, self.state.inference_cache)
        session = sessions.load(self.pth_path, hubert_variant=self.hubert_variant)
        self.state.hubert_model = session.hubert
        self.state.synthesizer = session.synthesizer
        self.state.model_sr = session.model_sr

    # ── stage_features / stage_f0：HuBERT 特征 + F0 原始提取 ──

    def extract_features(self) -> torch.Tensor:
        """stage_features：HuBERT 特征提取 + F0 原始提取。

        注意：ctx.reset() 由 inference_runner 在调用本方法前执行（runner 管理 ctx 生命周期），
        本方法不 reset ctx，只填充本阶段字段。

        formant 因子从 state.formant_factor 读，按上游 rtrvc.py 口径向上取整
        写入 ctx.return_length2（ceil(return_length * factor)）；输出侧再按
        upp_res = floor(factor * model_sr / 100) 重采样（见
        synthesis.formant_resample_freqs）。
        本方法不接受 config 参数——那会和 ctx.config 构成两个真相源。

        输入音频固定取自 state.input_wav_16k（16kHz 滚动缓冲区），它是本阶段
        唯一的数据来源；`skip_head` / `return_length` 由 setup 阶段算好写入
        state（init_processing），本方法只读——不作为参数每块重复回写。

        Returns:
            HuBERT 特征 (1, T, 768)，50fps
        """
        state = self.state
        ctx = self.ctx

        # 与上游 rtrvc.py 一致：return_length2 = ceil(return_length * factor)，
        # 基准是消费区 return_length；decoder 上下文由 infer 内部按同一比例换算。
        ctx.return_length2 = quantize_formant_frames(
            state.return_length, state.formant_factor)

        # 只提取 HuBERT 特征（50fps）。
        #
        # **不要改成「F0 先启动、再跑 HuBERT」**：那会让 F0 side stream 上的
        # CUDA Graph 与主流上的 HuBERT / 合成器图并发回放。同一张图要求同流同序
        # 回放，跨流并发属未定义行为（实测数十秒后回调卡在 F0 的 GPU→CPU 同步上，
        # 设备排不空 → GUI 冻结）。当前顺序保证侧流图不与主流图重叠。
        feats = self._stage_extract_hubert()

        # F0 提取（side stream）必须等主流上的 HuBERT 入队之后再启动（见上）。
        self._start_f0_parallel(ctx)

        return feats

    # ── stage_f0 后处理（F0 后处理 + 特征上采样） ──

    def postprocess_features(self, feats: torch.Tensor):
        """stage_f0：F0 同步/截断 + 后处理 + 特征上采样。

        先 upsample HuBERT 特征得到实际长度，再让 F0 对齐到这个长度（F0 的
        原始提取已在 extract_features 末尾于 side stream 上启动，这里只等它完成）。
        F0 后处理（音域映射 + 离散化）。

        Args:
            feats: HuBERT 特征 (1, T, 768)，50fps

        Returns:
            (pitch, pitchf, feats_up): 离散F0、连续F0、上采样后的特征
        """
        state = self.state
        ctx = self.ctx

        # 先 upsample HuBERT 特征，得到实际长度 actual_len
        # 然后 F0 对齐到 actual_len，确保两者长度完全一致
        feats = self._stage_upsample_features(feats)
        ctx.p_len = feats.shape[1]  # 用 upsample 后的实际长度作为 p_len

        # 同步 F0 side stream，截断到 p_len
        self._sync_f0_parallel(ctx)

        # F0 后处理（音域映射 + 离散化）
        pitch, pitchf = self._stage_postprocess_f0(ctx)

        return pitch, pitchf, feats

    # ── stage_synthesis：合成 ──

    def synthesize_audio(self, feats: torch.Tensor, pitch, pitchf) -> torch.Tensor:
        """stage_synthesis：合成器推理。

        formant 重采样由引擎层负责，这里只返回合成器原始输出。

        Args:
            feats: 上采样后的特征 (1, p_len, C)，100fps
            pitch: 离散 F0 (1, p_len)
            pitchf: 连续 F0 (1, p_len)

        Returns:
            合成音频张量（model_sr 采样率，未做 formant 后处理）
        """
        return self._stage_synthesize(self.ctx, feats, pitch, pitchf)

    # ── 内部阶段方法 ──

    def _stage_extract_hubert(self) -> torch.Tensor:
        """从 16k 滚动缓冲区提取 HuBERT 特征（50fps）。"""
        return extract_hubert_features(
            self.state.hubert_model,
            self.state.input_wav_16k,
            self.state.device,
        )

    def _start_f0_parallel(self, ctx: InferenceContext) -> None:
        """在 side stream 上启动 F0 原始提取（不截断，不后处理）。

        名字里的 "parallel" 指与后续 upsample/后处理/合成错开在另一条流上，
        **不是**与 HuBERT 并发（调用时机契约见 extract_features）。
        """
        state = self.state

        # 确保 F0 提取器存在（懒加载）
        method = ctx.config.f0.method
        if state.f0_extractor is None or state.f0_extractor_method != method:
            state.f0_extractor = create_f0_extractor(
                method, state.device, state.inference_cache, config=ctx.config,
            )
            state.f0_extractor_method = method

        # 确保 side stream 存在
        if state.f0_stream is None:
            state.f0_stream = torch.cuda.Stream(device=state.device)

        # 关键：side stream 必须等待主 stream 完成 input_wav_16k 的写入，
        # 否则 F0 可能读到半写入的缓冲区（数据竞争 → 偶发 NaN）。
        # 反向同步在 _sync_f0_parallel 中通过 wait_stream(f0_stream) 完成。
        state.f0_stream.wait_stream(torch.cuda.current_stream(state.device))

        # 在 side stream 上启动 F0 提取（原始值，未截断）；extract_raw 内部走
        # run_cuda_graph，在当前 stream（f0_stream）上 capture/replay。
        # 第二个返回值 confidence 在本链路不参与任何计算，故不接收。
        with torch.cuda.stream(state.f0_stream):
            f0_raw, _ = state.f0_extractor.extract_raw(
                state.input_wav_16k, HUBERT_SAMPLE_RATE,
            )
        # 存储原始（未截断）结果引用；实际 GPU 计算在 f0_stream 上异步执行
        ctx._f0_raw_untruncated = f0_raw

    def _sync_f0_parallel(self, ctx: InferenceContext) -> None:
        """同步 F0 side stream，截断到 p_len，存入 ctx.f0_raw。"""
        state = self.state

        # 等待 side stream 上的 F0 提取完成
        if state.f0_stream is not None:
            torch.cuda.current_stream(state.device).wait_stream(state.f0_stream)

        f0_raw = ctx._f0_raw_untruncated
        p_len = ctx.p_len

        # 对齐到 p_len 帧。两个提取器的返回都是**左对齐**的：下标 j 就是输入第
        # j 个 10ms 帧（FCPE 的尾窗已用前导零补回原坐标，见 extract_raw 的契约），
        # 特征帧 j 同样以缓冲起点为锚（HuBERT 卷积栈 padding=0，100fps 帧 j 从
        # 第 160j 个样本起）。所以缺的帧必须补在**尾部**：补在头部等于把 F0 整体
        # 往后推 (p_len - n) 帧，音高与内容错开 10~20ms，且随缓冲长度每块变。
        n = f0_raw.shape[0]
        if n >= p_len:
            f0 = f0_raw[:p_len]
        else:
            f0 = torch.nn.functional.pad(f0_raw, (0, p_len - n))

        ctx.f0_raw = f0[None, :]
        # 未截断的原始值是单块临时状态：留着会让 ctx 的「reset 清除一切」契约
        # 不成立，且它是一条跨块活着的 GPU 张量引用。
        ctx._f0_raw_untruncated = None

    def _stage_postprocess_f0(self, ctx: InferenceContext):
        """F0 后处理（音域映射 + 共振峰偏移 + 离散化）。

        formant 按上游 rtrvc.py：F0 提取用 `key - formant_shift` 等效为映射后
        除以 formant_factor；清音帧保持 0 不插值，离散化后连续 pitchf 再乘
        `return_length2 / return_length`。

        Returns:
            (pitch, pitchf): 离散 F0、连续 F0，各 (1, p_len)
        """
        state = self.state

        # 输入音高统计（音域映射之前，非零帧平均，用于 GUI 显示）。只统计当前
        # 消费窗 [skip_head, skip_head + return_length)，不能统计整条 5s 滚动
        # 缓冲：最旧端常驻的锚点/历史语音会让静音时音高仍停在旧均值。全程定形
        # GPU 算子（掩码乘法 + 求和），不做布尔索引 / .item()——那会输出数据
        # 依赖形状，每块强制同步 GPU 队列。
        f0_raw_flat = ctx.f0_raw.squeeze(0)
        start = int(state.skip_head)
        length = int(state.return_length)
        if length > 0 and 0 <= start < f0_raw_flat.numel():
            pitch_window = f0_raw_flat[start:min(start + length, f0_raw_flat.numel())]
        else:
            pitch_window = f0_raw_flat
        mask = pitch_window > 0
        state.last_input_pitch_gpu = ((pitch_window * mask).sum(), mask.sum())

        # confidence 刻意不传入：postprocess_f0 不消费它。
        # 音域映射五元组取块首快照（ctx.reset 已整体取好），不在这里活读
        # runtime_params.voice 的五个字段——那是跨线程撕裂的来源。
        pitch, pitchf = postprocess_f0(
            f0_raw_flat,
            state.device,
            ctx.pitch_map,
            formant_factor=state.formant_factor,
            pitchf_scale=ctx.return_length2 / state.return_length,
        )
        return pitch[None, :], pitchf[None, :]

    def _stage_upsample_features(self, feats: torch.Tensor) -> torch.Tensor:
        """特征上采样（50fps → 100fps，最近邻插值 + 末帧 padding）。"""
        return upsample_features(feats)

    def _stage_synthesize(
        self,
        ctx: InferenceContext,
        feats: torch.Tensor,
        pitch,
        pitchf,
    ) -> torch.Tensor:
        """合成器推理。

        formant 重采样由引擎层负责，这里只返回合成器原始输出。

        Args:
            feats: 上采样后的特征 (1, p_len, C)，100fps
            pitch: 离散 F0 (1, p_len)
            pitchf: 连续 F0 (1, p_len)

        Returns:
            合成音频张量（model_sr 采样率，未做 formant 后处理）
        """
        state = self.state

        p_len_t = cached_long_tensor(state.long_tensor_cache, ctx.p_len, state.device)
        sid = cached_long_tensor(state.long_tensor_cache, state.sid, state.device)

        inferred_audio = infer_synth_audio(
            state.synthesizer, feats, p_len_t,
            pitch, pitchf, sid,
            skip_head=state.skip_head,
            return_length=state.return_length,
            return_length2=ctx.return_length2,
            z_noise=state.noise_z,
            exc_noise=state.exc_noise,
            sine_phase0=state.sine_phase0,
            dec_context=(state.dec_context_left, state.dec_context_right),
        )
        return inferred_audio.squeeze(1).float().squeeze()

