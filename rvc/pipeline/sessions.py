"""推理模型会话管理 — HuBERT / Synthesizer 的加载与缓存。

ModelSessions 是模型生命周期的唯一入口：查缓存 → 未命中调纯加载器 → 回填。
加载器（load_hubert / SynthesizerLoader）保持无状态，只负责把文件变成对象。

F0 提取器（RMVPE/FCPE）不在此层：它带阈值等运行时参数，由 pipeline 经
create_f0_extractor 创建/复用。
"""
import gc
import logging
import os
from dataclasses import dataclass

import torch

from rvc.core.config import HUBERT_DEFAULT
from rvc.core.errors import ModelLoadError
from rvc.models.hubert import load_hubert
from rvc.pipeline.cache import default_inference_cache
from rvc.pipeline.loader import SynthesizerLoader

logger = logging.getLogger(__name__)


@dataclass
class ModelSession:
    """一个模型文件的完整推理会话（HuBERT/Synthesizer 均为共享缓存实例）。"""
    hubert: object
    synthesizer: object
    model_sr: int


def _file_stamp(path: str) -> tuple[int, int] | None:
    """模型文件的身份戳（mtime_ns, size）；文件不存在时 None。

    缓存 key 必须含它：否则「同名 pth 被外部覆盖后重新加载」会命中旧权重，
    表现为"换了模型但声音没变"——没有任何报错，极难排查。
    """
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size)


class ModelSessions:
    """模型会话层 — 统一管理模型加载与缓存。"""

    def __init__(self, device: str, is_half: bool, inference_cache=None):
        """
        Args:
            device: 目标设备（如 "cuda:0"）
            is_half: 是否 FP16
            inference_cache: InferenceCache 实例（None 则用默认全局缓存）
        """
        self.device = device
        self.is_half = is_half
        self.inference_cache = inference_cache or default_inference_cache

    def _device_config(self) -> "_DeviceConfig":
        """供 load_hubert / SynthesizerLoader 使用的轻量设备配置适配器。"""
        return _DeviceConfig(self.device, self.is_half)

    def load(self, pth_path: str, hubert_variant: str = HUBERT_DEFAULT) -> ModelSession:
        """加载模型（HuBERT + Synthesizer），返回 ModelSession。

        两个模型都先查 InferenceCache：命中即复用（切换回旧模型秒开），未命中
        才加载并回填。命中时不做任何后处理——返回的就是上次那个已完成加载的
        对象，CUDA Graph 缓存仍然有效。图缓存挂在模型对象上、签名含
        shape/dtype/device 与 namespace，换模型天然不命中，无需在此 purge。
        """
        logger.info("加载 %s", os.path.basename(pth_path))
        reloaded = False
        try:
            # HuBERT 的 key 含变体：不同变体是不同权重的特征器
            hubert_key = (self.device, self.is_half, hubert_variant)
            hubert = self.inference_cache.get_hubert(hubert_key)
            if hubert is None:
                hubert = load_hubert(self._device_config(), variant=hubert_variant)
                self.inference_cache.set_hubert(hubert_key, hubert)
                reloaded = True
            else:
                logger.info("  · HuBERT（缓存, %s）", hubert_variant)

            # key 必须含设备与精度：权重按加载时的 dtype/device 落地；
            # 还要含文件的 (mtime, size)：同名文件被覆盖后要重新加载。
            syn_key = (self.device, self.is_half, pth_path, _file_stamp(pth_path))
            syn = self.inference_cache.get_synthesizer(syn_key)
            if syn is None:
                syn = SynthesizerLoader(self._device_config()).load(pth_path)
                self.inference_cache.set_synthesizer(syn_key, syn)
                reloaded = True
            else:
                logger.info("  · Synthesizer（缓存）")
        except Exception as e:
            raise ModelLoadError(f"模型加载失败 [{os.path.basename(pth_path)}]: {e}") from e

        if reloaded:
            syn.synthesizer.remove_weight_norm()
            # 换模型：回收 CPU 侧残留（ckpt 已 del，分配器可能未立即归还 OS）
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

        return ModelSession(
            hubert=hubert,
            synthesizer=syn.synthesizer,
            model_sr=syn.model_sr,
        )


class _DeviceConfig:
    """轻量级设备配置适配器，供 load_hubert / SynthesizerLoader 使用。"""
    def __init__(self, device: str, is_half: bool):
        self.device = device
        self.is_half = is_half
