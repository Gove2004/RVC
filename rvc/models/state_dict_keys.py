"""权重键名归一化 — weight_norm 的两套命名互转。

同一组参数有两种键名：

- ``legacy``：``<layer>.weight_g``（模长）/ ``<layer>.weight_v``（方向）
- ``parametrized``：``<layer>.parametrizations.weight.original0`` / ``original1``

上游 RVC 导出的模型与官方预训练资产用 legacy，本项目模块统一用 parametrized。

**加载不需要改写**：``ParametrizationList._load_from_state_dict`` 自带键名映射，
``load_state_dict`` 能吃 ``weight_g``/``weight_v`` 并正确落到 ``original0/1``。
别因为 ``state_dict()`` 里看不到 ``weight_g`` 就以为权重没加载——那是键名比对，
不是加载结果。

**需要改写的是「两份字典互相比对」的场合**（那里没有 torch 的映射层）：

- ``merge_models``：按裸键名取交集来加权平均，不归一化就会把同一层当成两个键
- ``export_model``：落盘统一用 legacy 命名，与本仓库已有模型文件、上游工具一致

放 models 层是因为这是模型状态的命名约定：rvc.models(3) 可被 pipeline(4) 与
train(5) 依赖。
"""
from collections import OrderedDict

_LEGACY_SUFFIX_G = ".weight_g"
_LEGACY_SUFFIX_V = ".weight_v"
_PARAM_SUFFIX_G = ".parametrizations.weight.original0"
_PARAM_SUFFIX_V = ".parametrizations.weight.original1"


def to_parametrized(state: dict) -> dict:
    """legacy 键名改写为 parametrized；已是 parametrized 的原样返回。

    只用于「两份字典互相比对」（如 merge_models 取交集）；加载进模块不需要它。
    返回值可能与入参同一个对象（无改写时），调用方不要依赖「总是新字典」。
    """
    out = OrderedDict()
    rewritten = 0
    for key, value in state.items():
        if key.endswith(_LEGACY_SUFFIX_G):
            out[key[: -len("weight_g")] + "parametrizations.weight.original0"] = value
            rewritten += 1
        elif key.endswith(_LEGACY_SUFFIX_V):
            out[key[: -len("weight_v")] + "parametrizations.weight.original1"] = value
            rewritten += 1
        else:
            out[key] = value
    return out if rewritten else state


def to_legacy(state: dict) -> dict:
    """parametrized 键名改写为 legacy；已是 legacy 的原样返回。

    写出时用 legacy 命名，与本仓库已有的模型文件、上游工具一致，
    也让 merge_models 能跨来源比较同一层。
    """
    out = OrderedDict()
    rewritten = 0
    for key, value in state.items():
        if key.endswith(_PARAM_SUFFIX_G):
            out[key[: -len("parametrizations.weight.original0")] + "weight_g"] = value
            rewritten += 1
        elif key.endswith(_PARAM_SUFFIX_V):
            out[key[: -len("parametrizations.weight.original1")] + "weight_v"] = value
            rewritten += 1
        else:
            out[key] = value
    return out if rewritten else state


def weight_norm_style(state: dict) -> str:
    """判定字典用的是哪种命名，用于日志诊断。

    返回 ``"legacy"`` / ``"parametrized"`` / ``"mixed"`` / ``"none"``。
    """
    legacy = parametrized = 0
    for key in state:
        if key.endswith(_LEGACY_SUFFIX_G) or key.endswith(_LEGACY_SUFFIX_V):
            legacy += 1
        elif key.endswith(_PARAM_SUFFIX_G) or key.endswith(_PARAM_SUFFIX_V):
            parametrized += 1
    if legacy and parametrized:
        return "mixed"
    if legacy:
        return "legacy"
    if parametrized:
        return "parametrized"
    return "none"
