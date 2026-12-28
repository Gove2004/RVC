"""F0 提取器抽象层 — 统一 RMVPE 和 FCPE 的接口。

后处理流程：原始 F0 → 音域映射（半音尺度）→ 共振峰偏移 → 离散化，
连续 pitchf 再按 formant 乘 `return_length2 / return_length`。

清音帧保持 0：连续 pitchf 的 0 让 `SineGen` 走噪声激励分支（`uv = f0 > 0`），
离散 bin 落 1。**不做清音插值**：上游在短尾窗里的 `np.interp` 放到本项目的
2.5s 滚动窗会把上一个音高平铺到整段悄悄话上，听感变成平调怪音。

训练侧提取走同一套后处理（无 formant 偏移），两侧口径只有一份。
"""
import contextlib
import gc
import logging
import sys
from abc import ABC, abstractmethod
from pathlib import Path

import torch

from rvc.core.constants import FCPE_TAIL_WINDOW_SEC, HUBERT_FRAME_SIZE
from rvc.core.errors import F0ExtractionError
from rvc.pipeline.pitch.fcpe_mel import FCPEMelExtractor
from rvc.pipeline.pitch.postprocess import (
    apply_pitch_map,
    normalize_f0_to_coarse,
)
from rvc.runtime.graph import clear_cuda_graph_cache, cuda_graph_enabled, run_cuda_graph
from rvc.runtime.paths import ASTRAF0_PATH, RMVPE_PATH

logger = logging.getLogger(__name__)


class _FilteredStream:
    def __init__(self, stream, blocked_prefixes, blocked_contains):
        self.stream = stream
        self.blocked_prefixes = blocked_prefixes
        self.blocked_contains = blocked_contains

    def write(self, text):
        if not text or not text.strip():
            return len(text)
        stripped = text.lstrip()
        if any(stripped.startswith(prefix) for prefix in self.blocked_prefixes):
            return len(text)
        if any(token in text for token in self.blocked_contains):
            return len(text)
        return self.stream.write(text)

    def flush(self):
        return self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


# torchfcpe.MelModule 在 |x|>1 时直接 print（不是 logger 调用，无法用 logging 拦截），
# 项目用 _FilteredStream 重定向 sys.stdout/sys.stderr：
#   - prefixes: 行首匹配 → 整行吞掉；
#   - contains: 行内任意位置匹配 → 整行吞掉。
_TORCHFCPE_OUT_PREFIXES = (
    "[INF0]", "[INFO]", "[WARN]",
    "[error with torchfcpe.mel_extractor.MelModule]",
    "min value is ", "max value is ",
)
_TORCHFCPE_OUT_CONTAINS = (
    "torchfcpe.mel_tools.nv_mel_extractor",
    "Librosa not found",
)


@contextlib.contextmanager
def _suppress_third_party_output(*prefixes, contains=()):
    out = _FilteredStream(sys.stdout, prefixes, contains) if sys.stdout else sys.stdout
    err = _FilteredStream(sys.stderr, prefixes, contains) if sys.stderr else sys.stderr
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        yield


def _suppress_torchfcpe_output():
    """包裹整个 FCPE 加载+提取阶段用的上下文，吞掉 MelModule 的 print 噪声。"""
    return _suppress_third_party_output(
        *_TORCHFCPE_OUT_PREFIXES, contains=_TORCHFCPE_OUT_CONTAINS,
    )


def postprocess_f0(
    f0,
    device,
    pitch_map,
    *,
    formant_factor: float = 1.0,
    pitchf_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """把提取器原始 F0 统一后处理为 (pitch_coarse, pitchf)。

    流程：音域映射 → 共振峰变调偏移 → 离散化；清音帧两路都保持「无音高」
    （pitchf=0、离散 bin=1，**不插值**）；连续 pitchf 再乘 `pitchf_scale`
    （上游 `pitchf *= return_length2 / return_length`）。

    Args:
        f0: 原始连续 F0（可能是 np.ndarray 或 tensor，Hz）
        device: 目标设备
        pitch_map: 音域映射五元组
            `(src_min, src_max, dst_min, dst_max, knee)`，knee 为拐点（Hz，主体线性段的最高音高）。
            **不接受 config 对象**：实时路径的 config 是 runtime_params 的活引用，
            逐字段读取会在 GUI 拖滑条时跨线程撕裂，而元组是一个逻辑整体——
            调用方必须整体取好再传进来（实时路径见 InferenceContext.reset）。
        formant_factor: 共振峰因子 `2^(formant/12)`；上游在 F0 提取时用
            `key - formant_shift`，即映射后的 F0 先除以该因子再离散化。
        pitchf_scale: 连续 pitchf 的缩放（上游 `return_length2 / return_length`），
            只作用于连续侧，离散 bin 保持未缩放值。

    Returns:
        (pitch_coarse, pitchf): 离散 pitch、连续 pitch
    """
    if not torch.is_tensor(f0):
        f0 = torch.from_numpy(f0)
    f0 = f0.float().to(device).squeeze()

    # 音域映射（半音尺度，始终生效）；低于 src_min 的正帧在这里钳制到 src_min，
    # 只有原始清音帧（f0 <= 0）保持 0
    f0 = apply_pitch_map(f0, *pitch_map)

    # 上游 key - formant_shift：共振峰抬起时先把目标音高按同半音数压低
    if formant_factor != 1.0:
        f0 = f0 / float(formant_factor)

    # 清音帧保持 0：SineGen 走噪声激励，离散 bin 落 1
    pitch = normalize_f0_to_coarse(f0)

    if pitchf_scale != 1.0:
        f0 = f0 * float(pitchf_scale)
    return pitch, f0


def _tail_window(total: int, sr: int) -> tuple[int, int]:
    """FCPE 尾部窗口的 (起始样本, 前导零帧数)。

    起点**必须落在 10ms 帧栅格上**：调用方按 `skip_frames` 个前导零把结果补回
    原始帧坐标，若窗口起点落在两个栅格点之间（`total - n_tail` 相对栅格差
    `total % HUBERT_FRAME_SIZE` 个样本，最多 9.9ms），补出来的坐标就整体偏了
    那点余量——F0 与内容错开不到一帧，却随缓冲长度每块变化。
    所以宁可多带不足一帧的尾巴，也要让起点 = `skip_frames × 帧长`。

    Returns:
        (起始样本下标, 前导零帧数)；整段可用时返回 (0, 0)
    """
    n_tail = (int(sr * FCPE_TAIL_WINDOW_SEC) // HUBERT_FRAME_SIZE) * HUBERT_FRAME_SIZE
    if n_tail <= 0 or total <= n_tail:
        return 0, 0
    skip_frames = (total - n_tail) // HUBERT_FRAME_SIZE
    return skip_frames * HUBERT_FRAME_SIZE, skip_frames


class F0Extractor(ABC):
    """F0 提取器抽象基类 — 统一接口。"""

    @abstractmethod
    def extract_raw(self, audio: torch.Tensor, sr: int) -> tuple[torch.Tensor, torch.Tensor]:
        """提取原始 F0 和 confidence，不做后处理（音域映射/滤波/离散化）。

        后处理统一由 postprocess_f0 完成（推理管线在 F0 提取之后单独调用），
        提取器本身只负责「原始值」这一层。

        Args:
            audio: 输入音频 (1D Tensor)
            sr: 采样率

        Returns:
            (f0_raw, confidence_raw): 原始连续 F0 (Hz)、原始置信度
        """
        pass

    @abstractmethod
    def clear_cuda_graph(self) -> None:
        """清除该提取器的 CUDA Graph 缓存（模型切换/重启时调用）。"""
        pass

    def release(self) -> None:
        """完全释放提取器：清除 CUDA Graph + 删除模型 + 回收显存。

        切换 F0 方法时调用，避免旧模型驻留显存。
        模板方法：clear_cuda_graph() → _release_model() → gc.collect() → empty_cache()。
        子类只需重写 _release_model() 删除自身模型属性。
        """
        self.clear_cuda_graph()
        self._release_model()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _release_model(self) -> None:
        """子类重写：删除自身模型属性。默认空实现。"""
        pass


class RMVPEExtractor(F0Extractor):
    """RMVPE F0 提取器"""

    def __init__(self, model_path: str, device: torch.device, config=None) -> None:
        from rvc.models.rmvpe import RMVPE
        mp = Path(model_path)
        if not mp.exists():
            raise F0ExtractionError(
                f"RMVPE 权重文件不存在: {mp}\n"
                f"请将 rmvpe.pt 放到 {RMVPE_PATH.parent}/ 下"
                f"（获取方式见 README.md「训练」一节的预训练权重说明）。"
            )
        logger.info("加载 RMVPE")
        self.model = RMVPE(mp, device=device)
        self.device = device
        self.config = config  # InferenceParams，含 rmvpe_threshold

    def extract_raw(self, audio: torch.Tensor, sr: int) -> tuple[torch.Tensor, torch.Tensor]:
        """只提取原始 F0 和 confidence，不做后处理。"""
        from rvc.core.config import InferenceParams
        params = self.config or InferenceParams()
        f0, conf = self.model.infer_from_audio_with_confidence(audio, thred=params.f0.rmvpe_threshold)
        return f0, conf

    def clear_cuda_graph(self) -> None:
        clear_cuda_graph_cache(self.model.mel_extractor)
        clear_cuda_graph_cache(self.model)

    def _release_model(self) -> None:
        self.model = None


class FCPEExtractor(F0Extractor):
    """FCPE F0 提取器"""

    def __init__(self, device: torch.device, config=None) -> None:
        from torchfcpe import spawn_bundled_infer_model
        logger.info("加载 FCPE")
        self.config = config  # InferenceParams，含 fcpe_confidence_threshold
        fcpe_logger = logging.getLogger("torchfcpe")
        saved_level = fcpe_logger.level
        fcpe_logger.setLevel(logging.ERROR)
        try:
            with _suppress_torchfcpe_output():
                self.model = spawn_bundled_infer_model(device)
        finally:
            fcpe_logger.setLevel(saved_level)

        # 手动解码（含 confidence）依赖 torchfcpe 的 `infer_model.model`；取不到时
        # 退回官方 `self.model.infer`（更慢，且没有 confidence）。
        self._has_model_core = hasattr(self.model, "model")
        if not self._has_model_core:
            logger.warning("torchfcpe 缺少 model 核心，FCPE 退回官方 infer（每块多一次设备同步）")
        # 仓库内复刻的 mel 前端（rvc/pipeline/pitch/fcpe_mel.py）：去掉 torchfcpe
        # MelModule 每块两次设备同步，且可被 CUDA Graph 捕获。取不到 mel_extractor
        # 时置 None，由 _mel() 退回原实现并告警一次。
        self._has_mel_frontend = (
            hasattr(self.model, "wav2mel") and hasattr(self.model.wav2mel, "mel_extractor")
        )
        self.mel = (
            FCPEMelExtractor(self.model.wav2mel).to(device).eval()
            if self._has_mel_frontend else None
        )
        self._mel_fallback_warned = False
        # 阈值作为常驻图输入张量：值变了原地 fill_（地址不变），拖滑条不重捕获
        self._threshold_value: float | None = None
        self._threshold_t = torch.zeros(1, dtype=torch.float32, device=device)
        # 局部窗口偏移表：图捕获与非图手动解码都要求它常驻设备，故不再与
        # 「CUDA Graph 是否可用」绑定（旧逻辑只在图可用时创建，导致非图路径
        # 一旦需要它就直接 AttributeError）。
        self.local_offsets = (
            torch.arange(9, device=device, dtype=torch.long).view(1, 1, 9)
            if self._has_model_core else None
        )
        self.device = device

    def _mel(self, wav_t: torch.Tensor, sr: int) -> torch.Tensor:
        """wav → mel 前端。

        采样率一致时走仓库内复刻（无设备同步）；否则退回 torchfcpe 原实现
        （每块含两次 GPU→CPU 同步，属降级路径）并告警一次。

        ⚠️ **刻意不做 CUDA Graph 捕获**：本调用发生在 F0 的 side stream 上，
        图化后它会与主流上的 HuBERT / 合成器图跨流并发回放（各持私有显存池，
        PyTorch 要求同流同序），实测约 30s 后音频回调卡在 GPU→CPU 同步上、
        设备排不空 → GUI 冻结。保住的是「去掉 MelModule 的设备同步」，不是图化。
        """
        if self.mel is not None and sr == self.mel.sample_rate:
            return self.mel(wav_t)
        if not self._mel_fallback_warned:
            logger.warning(
                "FCPE mel 前端退回 torchfcpe 原实现（%s）：该路径每块含两次设备同步",
                "复刻前端不可用（torchfcpe 布局变了）" if self.mel is None
                else f"sr={sr}，复刻 sample_rate={self.mel.sample_rate}",
            )
            self._mel_fallback_warned = True
        return self.model.wav2mel(wav_t, sr)

    def _threshold_tensor(self, value: float) -> torch.Tensor:
        """阈值 → 常驻图输入张量（值变时原地 fill_，地址不变即不重捕获）。"""
        if value != self._threshold_value:
            self._threshold_t.fill_(float(value))
            self._threshold_value = float(value)
        return self._threshold_t

    def extract_raw(self, audio: torch.Tensor, sr: int) -> tuple[torch.Tensor, torch.Tensor]:
        """只提取原始 F0 和 confidence，不做后处理。

        返回值的**帧坐标契约**：下标 j 对应输入音频第 j 个 10ms 帧（即样本 j*160），
        与传入的整段 audio 一致。用尾部窗口时靠前导零补回原坐标（见下），
        调用方（_sync_f0_parallel）因此不需要知道窗口的存在。
        """
        from rvc.core.config import InferenceParams
        params = self.config or InferenceParams()

        # F0 参考窗与 HuBERT 的上下文窗无关：F0 网络是局部感受野，清音帧恒为 0，
        # 而最终只有 p_len 末尾的 return_length 帧进合成器——前段 F0 永远用不上，
        # 算它纯属浪费。
        #
        # 窗口起点对齐到 10ms 帧栅格（见 _tail_window），结果左补 skip_frames 个零
        # **补回原始帧坐标**——这一步不能省：_sync_f0_parallel 按 `[:p_len]` 左对齐
        # 取样，若坐标没补回来，F0 会整体错位 skip_frames 帧。
        total = audio.shape[-1]
        start, skip_frames = _tail_window(total, sr)
        if start:
            audio = audio[start:]

        wav_t = audio.to(self.device).unsqueeze(0).float()

        # 输出抑制只包住「真的会 print 的两处」：redirect_stdout/stderr 改进程全局
        # 状态，每秒上百次替换再还原会吞掉其它线程的输出，交错误还原还会把
        # sys.stdout 永久留成 _FilteredStream。热路径本身一个 print 都没有。
        if cuda_graph_enabled(self.device) and self._has_model_core:
            if self._has_mel_frontend:
                mel = self._mel(wav_t, sr)  # 仓库内复刻，无 print
            else:
                with _suppress_torchfcpe_output():
                    mel = self._mel(wav_t, sr)  # 退回 torchfcpe MelModule（会刷屏）

            def graphable_infer(mel_input, thred_t):
                model = self.model.model
                latent = model(mel_input)
                batch, frames, _ = latent.shape
                cents = model.cent_table[None, None, :].expand(batch, frames, -1)
                confidence, max_index = torch.max(latent, dim=-1, keepdim=True)
                local_index = self.local_offsets + (max_index - 4)
                local_index = local_index.clamp(0, model.out_dims - 1)
                local_cents = torch.gather(cents, -1, local_index)
                local_latent = torch.gather(latent, -1, local_index)
                decoded = torch.sum(local_cents * local_latent, dim=-1, keepdim=True) / torch.sum(local_latent, dim=-1, keepdim=True)
                confidence_mask = torch.ones_like(confidence)
                confidence_mask.masked_fill_(confidence <= thred_t, float("-inf"))
                decoded = decoded * confidence_mask
                f0 = 10.0 * torch.pow(2.0, decoded / 1200.0)
                return f0, confidence.squeeze(-1)

            f0, conf = run_cuda_graph(
                self.model.model,
                "fcpe-core-local_argmax",
                graphable_infer, mel, self._threshold_tensor(params.f0.fcpe_confidence_threshold),
            )
        else:
            with _suppress_torchfcpe_output():
                f0 = self.model.infer(
                    wav_t, sr=sr, decoder_mode="local_argmax",
                    threshold=params.f0.fcpe_confidence_threshold,
                )
            conf = None
        f0_out = f0.squeeze() if f0.dim() > 1 else f0
        conf_out = conf.squeeze() if conf is not None and conf.dim() > 1 else conf
        if skip_frames:
            # 前导零补回原始输入帧坐标——调用方按 `[:p_len]` 左对齐取样，
            # 少了这一步 F0 会整体前移 skip_frames 帧（见 docstring 的帧坐标契约）。
            f0_out = torch.nn.functional.pad(f0_out, (skip_frames, 0))
            if conf_out is not None:
                conf_out = torch.nn.functional.pad(conf_out, (skip_frames, 0))
        return f0_out, conf_out

    def clear_cuda_graph(self) -> None:
        if self._has_model_core:
            clear_cuda_graph_cache(self.model.model)
        if self.mel is not None:
            clear_cuda_graph_cache(self.mel)

    def _release_model(self) -> None:
        self.model = None
        self.mel = None
        self.local_offsets = None


class AstraF0Extractor(F0Extractor):
    """AstraF0 F0 提取器（纯 PyTorch 模型，上游官方 0.1.0 权重）。

    清音帧保持 0：上游在提取器返回前会做 `np.interp` 补全清音段，本项目
    沿用 F0_PIPELINE_VERSION=7 的不插值口径，这里直接返回模型阈值筛选后的
    原始 F0（置信度 <= 阈值处为 0），不做任何插值。
    """

    def __init__(self, device: torch.device, config=None) -> None:
        from rvc.models.astraf0 import AstraF0

        mp = Path(ASTRAF0_PATH)
        if not mp.exists():
            raise F0ExtractionError(
                f"AstraF0 权重文件不存在: {mp}\n"
                f"请将 astraf0.pt 放到 {ASTRAF0_PATH.parent}/ 下"
                f"（获取方式见 README.md「推理」一节的权重说明）。"
            )
        logger.info("加载 AstraF0")
        self.device = device
        self.model = AstraF0(str(mp)).to(device).eval()
        self.config = config
        self._threshold_value: float | None = None
        self._threshold_t = torch.zeros(1, dtype=torch.float32, device=device)

    def _threshold_tensor(self, value: float) -> torch.Tensor:
        """阈值 → 常驻图输入张量（值变时原地 fill_，地址不变即不重捕获）。"""
        if value != self._threshold_value:
            self._threshold_t.fill_(float(value))
            self._threshold_value = float(value)
        return self._threshold_t

    def extract_raw(self, audio: torch.Tensor, sr: int) -> tuple[torch.Tensor, torch.Tensor]:
        """只提取原始 F0 和 confidence，不做后处理（清音帧保持 0，不插值）。

        AstraF0 是非局部感受野，截尾窗会改变尾部帧的 F0（实测 1.0s 尾窗与
        整段结果在消费区最大差数音分），且 CUDA Graph 下整段与尾窗回放耗时
        基本相同（约 0.4ms），故直接把整段 16k 缓冲作为输入，与 RMVPE 同口径。
        """
        from rvc.core.config import InferenceParams

        params = self.config or InferenceParams()
        if sr != 16000:
            import torchaudio
            audio = torchaudio.functional.resample(audio.float(), sr, 16000)

        wav = audio.to(self.device).reshape(1, -1).float()
        # 模型多返回一个居中尾帧（floor(samples/160)+1），丢掉它让每帧对应一个完整 hop
        frames = wav.shape[-1] // 160

        def graphable(audio_t, threshold_t):
            hz, conf = self.model(audio_t, sample_rate=16000, threshold=threshold_t)
            return hz[..., :frames], conf[..., :frames]

        threshold = self._threshold_tensor(params.f0.astraf0_confidence_threshold)
        if cuda_graph_enabled(self.device):
            f0, conf = run_cuda_graph(self.model, "astraf0", graphable, wav, threshold)
        else:
            f0, conf = graphable(wav, threshold)
        return f0.squeeze(), conf.squeeze()

    def clear_cuda_graph(self) -> None:
        clear_cuda_graph_cache(self.model)

    def _release_model(self) -> None:
        self.model = None
        self._threshold_t = None


def create_f0_extractor(method: str, device: torch.device, inference_cache, config=None) -> F0Extractor:
    """F0 提取器工厂函数 — 支持缓存。

    注意：不要在此处清除 CUDA Graph！本函数每次推理都会被调用，
    清除 CUDA Graph 会导致图被反复重建，推理卡顿。
    F0 提取器的图跨重启复用（与 pth 无关、标量已入 key）；生命周期
    清理各场景各有兜底（方法切换 release / 换模型 purge / 改参数签名重捕获）。
    """
    if method == "rmvpe":
        # 方法切换时释放 FCPE（仅在真正变化时执行，内部有 _active_f0_method 标记）
        inference_cache.switch_f0_method("rmvpe")
        cache_key = device
        cached = inference_cache.get_rmvpe(cache_key)
        if cached is None:
            cached = RMVPEExtractor(str(RMVPE_PATH), device, config=config)
            inference_cache.set_rmvpe(cache_key, cached)
        return cached
    elif method == "fcpe":
        # 方法切换时释放 RMVPE（仅在真正变化时执行）
        inference_cache.switch_f0_method("fcpe")
        cache_key = device
        cached = inference_cache.get_fcpe(cache_key)
        if cached is None:
            cached = FCPEExtractor(device, config=config)
            inference_cache.set_fcpe(cache_key, cached)
        return cached
    elif method == "astraf0":
        inference_cache.switch_f0_method("astraf0")
        cache_key = device
        cached = inference_cache.get_astraf0(cache_key)
        if cached is None:
            cached = AstraF0Extractor(device, config=config)
            inference_cache.set_astraf0(cache_key, cached)
        return cached
    else:
        raise F0ExtractionError(f"未知的 F0 提取方法: {method}")
