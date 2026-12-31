"""F0 提取器抽象层 — 统一 AstraF0 的接口。

后处理流程：原始 F0 → 音域映射（半音尺度）→ 共振峰偏移 → 离散化，
连续 pitchf 再按 formant 乘 `return_length2 / return_length`。

清音帧保持 0：连续 pitchf 的 0 让 `SineGen` 走噪声激励分支（`uv = f0 > 0`），
离散 bin 落 1。**不做清音插值**：上游在短尾窗里的 `np.interp` 放到本项目的
滚动窗会把上一个音高平铺到整段悄悄话上，听感变成平调怪音。

训练侧提取走同一套后处理（无 formant 偏移），两侧口径只有一份。
"""
import gc
import logging
from abc import ABC, abstractmethod
from pathlib import Path

import torch

from rvc.core.errors import F0ExtractionError
from rvc.pipeline.pitch.postprocess import (
    apply_pitch_map,
    normalize_f0_to_coarse,
)
from rvc.runtime.graph import clear_cuda_graph_cache, cuda_graph_enabled, run_cuda_graph
from rvc.runtime.paths import ASTRAF0_PATH

logger = logging.getLogger(__name__)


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


class AstraF0Extractor(F0Extractor):
    """AstraF0 F0 提取器（纯 PyTorch 模型，上游官方 0.1.0 权重）。

    清音帧保持 0：上游在提取器返回前会做 `np.interp` 补全清音段，本项目
    沿用 F0_PIPELINE_VERSION 的不插值口径，这里直接返回模型阈值筛选后的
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
        基本相同（约 0.4ms），故直接把整段 16k 缓冲作为输入。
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


def create_f0_extractor(device: torch.device, inference_cache, config=None) -> F0Extractor:
    """F0 提取器工厂函数 — 支持缓存。

    注意：不要在此处清除 CUDA Graph！本函数每次推理都会被调用，
    清除 CUDA Graph 会导致图被反复重建，推理卡顿。
    F0 提取器的图跨重启复用（与 pth 无关、标量已入 key）；生命周期
    清理各场景各有兜底（换模型 purge / 改参数签名重捕获）。
    """
    cache_key = device
    cached = inference_cache.get_astraf0(cache_key)
    if cached is None:
        cached = AstraF0Extractor(device, config=config)
        inference_cache.set_astraf0(cache_key, cached)
    return cached
