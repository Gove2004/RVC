"""Synthesizer 模型加载器 — 纯权重加载（缓存由 ModelSessions 负责）。"""
import logging
from dataclasses import dataclass

import torch


logger = logging.getLogger(__name__)


@dataclass
class SynthesizerBundle:
    """加载结果的轻量载体（避免字典字符串键）。"""
    synthesizer: object
    model_sr: int


class SynthesizerLoader:
    """Synthesizer 加载器 — 纯加载（缓存由 ModelSessions 统一负责）。"""

    def __init__(self, config):
        self.device = config.device
        self.is_half = config.is_half

    def load(self, pth_path):
        """加载 Synthesizer（无缓存，每次都是一次真实加载）。"""
        return self._load_pytorch(pth_path)

    def _load_pytorch(self, pth_path):
        """加载标准 PyTorch Synthesizer。"""
        # 安全前提：用户自备或官方导出的 .pth，来源可信，故 weights_only=False
        ckpt = torch.load(pth_path, map_location="cpu", weights_only=False)
        if not ckpt.get("f0"):
            raise ValueError(f"{pth_path}: 只支持带 F0 的模型")
        model_sr = ckpt["config"][-1]

        from rvc.models.synthesizer import SynthesizerTrnMsNSFsid

        synthesizer = SynthesizerTrnMsNSFsid(*ckpt["config"])

        # enc_q（PosteriorEncoder）仅训练时使用，推理完全不调用：加载前删掉，
        # 省 ~30MB 显存。
        del synthesizer.enc_q

        # 上游/本仓库的权重都可能是 weight_g/weight_v 命名，torch 的
        # ParametrizationList 自带旧键名映射，能直接装进 parametrize 模块。
        # strict=True：除 enc_q 之外的任何键不匹配都是错模型/错架构。
        weights = {k: v for k, v in ckpt["weight"].items() if not k.startswith("enc_q.")}
        synthesizer.load_state_dict(weights, strict=True)
        del ckpt  # 释放 CPU 侧 checkpoint 副本（fp32 权重字典）
        synthesizer.eval().to(self.device)
        if self.is_half:
            synthesizer.half()

        return SynthesizerBundle(synthesizer, model_sr)
