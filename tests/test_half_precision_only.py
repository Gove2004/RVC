"""守卫：全项目半精度不变量。

用户裁定"全程整个项目只有半精度"。这条不变量此前只是**碰巧成立**（`is_half`
一路传下去恒为 True），于是留下两个真实后果：

1. `assets/hubert/*` 官方分发的权重是 fp32 的话，推理侧模型加载后立刻
   `.to(dtype=torch.float16)`——那份 fp32 的低位在加载第一瞬间就被丢掉，
   只白占一倍磁盘、`torch.load` 期间还多占一倍宿主内存。
2. 如果有人按"用 fp32 权重换精度"的思路排查音质，会得到完全无效的结果：
   实测 `is_half=False` 时参数 dtype 是 float32，但低 13 位全零占比 1.0000，
   就是 fp16 值零填充，不存在真实 fp32 精度。

所以精度开关整个删掉了（不是留着恒为 True 的形参）：推理侧没有 is_half
就没有 fp32 路径。本测试锁住两件事：
  - 推理层源码里不许再出现 is_half（想加回来必须先有 fp32 权重）
  - 已就位的 HuBERT 权重必须是 fp16（缺权重时跳过，不误报）
"""
import unittest
from pathlib import Path

import torch

from rvc.core.config import HUBERT_VARIANTS
from rvc.models.hubert import hubert_path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 推理侧（不含训练侧：训练在算力 < 7.0 的卡上会自动转 fp32）
_INFERENCE_DIRS = ("rvc/pipeline", "rvc/streaming")
_INFERENCE_FILES = ("rvc/runtime/device.py",)


class TestInferenceIsHalfOnly(unittest.TestCase):
    """推理侧不得存在精度开关。"""

    def test_no_half_flag_in_inference_layers(self):
        files = [p for d in _INFERENCE_DIRS for p in (_PROJECT_ROOT / d).rglob("*.py")]
        files += [_PROJECT_ROOT / f for f in _INFERENCE_FILES]
        offenders = sorted(str(p.relative_to(_PROJECT_ROOT)) for p in files
                           if "is_half" in p.read_text(encoding="utf-8"))
        self.assertEqual(
            offenders, [],
            "推理侧又出现了精度开关。要引入 fp32 推理，必须同时把权重也换成 fp32 存盘"
            "——fp16 权重按 fp32 跑只会白占显存，精度一点不增（见本文件说明）",
        )

    def test_engine_state_has_no_half_field(self):
        from rvc.pipeline.state import EngineState

        self.assertFalse(hasattr(EngineState(), "is_half"))


class TestHubertWeightsAreHalf(unittest.TestCase):
    """已就位的 HuBERT 权重必须是 fp16。"""

    def test_weights_are_half_when_present(self):
        checked = []
        for variant in HUBERT_VARIANTS:
            weight = Path(hubert_path(variant)) / "pytorch_model.bin"
            if not weight.exists():
                continue  # 未下载该变体，不算失败
            sd = torch.load(weight, map_location="cpu", weights_only=True)
            non_half = [k for k, v in sd.items()
                        if torch.is_tensor(v) and v.dtype != torch.float16]
            self.assertFalse(
                non_half,
                f"{variant} 权重有 {len(non_half)} 个非 fp16 张量（样例 {non_half[:3]}）。"
                f"全项目只有半精度，fp32 存盘只会在加载瞬间丢失低位、白占一倍磁盘。"
                f"加载后 .half() 再存盘即可转换",
            )
            checked.append(variant)
        if not checked:
            self.skipTest("本机未放置任何 HuBERT 权重")


if __name__ == "__main__":
    unittest.main()
