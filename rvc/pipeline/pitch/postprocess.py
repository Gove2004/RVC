"""F0 工具函数 — 音高提取/归一化的共享逻辑。

推理侧（GPU/torch）与训练侧（CPU/numpy）共用同一套常量与算法，
避免两处独立实现导致的口径漂移。

双后端策略：数学表达式只写一份，`clamp/where/nan_to_num/取整` 等
后端差异经 _Ops 注入（见 _TENSOR_OPS / _ARRAY_OPS）。不要在模块内部
按 `if xp is torch` 把算法复制两份——两边的更新迟早不同步，而本模块
存在的理由就是消灭这种漂移。
"""
import math
from types import ModuleType
from typing import Any

import numpy as np
import torch

from rvc.core.constants import PITCH_MAP_TAIL_ROOM_HZ
from rvc.dsp.hz_midi import hz_to_midi, midi_to_hz
from rvc.dsp.mel import F0_MEL_MAX, F0_MEL_MIN, hz_to_mel_htk


# 离散 pitch 范围：[1, 255]，0 保留为静音/UV
PITCH_BIN_MIN = 1
PITCH_BIN_MAX = 255
PITCH_BINS = PITCH_BIN_MAX - PITCH_BIN_MIN + 1  # 255

# 音域映射缓存上限（MIDI 常量缓存与 (参数,设备) tensor 缓存共用同一上限）
_PITCH_MAP_CACHE_LIMIT = 128

# 目标音域过窄时余量按这个比例收缩，避免主体段宽度变成 0 甚至负数
_PITCH_MAP_TAIL_ROOM_MAX_RATIO = 0.25

# 拐点（Hz）最多吃掉目标音域顶端的这个比例：再大 log2 就发散（余量趋近 dst_max）
_PITCH_MAP_KNEE_MAX_FRACTION = 0.9

# 音域映射预计算缓存：参数组合 → (src_min_m, src_max_m, dst_min_m, dst_max_m)
# 避免每次调用重复计算 4 次 hz_to_midi（参数在运行时很少变化）
# 无锁设计：GIL 保证单次 dict 读写原子；并发 check-then-set 最坏情况是两个线程
# 各创建一份相同结果，后者覆盖前者，无正确性问题，仅浪费一次计算。
_pitch_map_midi_cache: dict[tuple, tuple] = {}

# 参数组合+设备 → 4 个常量 tensor。torch.tensor(scalar, device=cuda) 是
# 同步 H2D 拷贝，实时路径每块调用 4 次纯属浪费——参数与设备在会话内不变。
# 同上无锁设计。
_pitch_map_tensor_cache: dict[tuple, tuple] = {}


class _Ops:
    """同一套逐元素算子的两种实现（torch / numpy）。

    只收数学上必须分流的算子：能两边同名的（log/log2/乘加）不包一层，
    免得把「后端注入」变成新的样板代码。
    """

    __slots__ = ("xp", "log", "clip", "where", "nan_to_num", "zeros_like",
                 "round_to_int")

    def __init__(self, xp: ModuleType, *, clip, where, nan_to_num, zeros_like,
                 round_to_int):
        self.xp = xp
        self.log = xp.log
        self.clip = clip
        self.where = where
        self.nan_to_num = nan_to_num
        self.zeros_like = zeros_like
        self.round_to_int = round_to_int


_TENSOR_OPS = _Ops(
    torch,
    # hi=None 表示只钳下界（apply_pitch_map 需要「下方兜底、上方不限」）
    clip=lambda t, lo, hi: torch.clamp(t, min=lo, max=hi),
    where=lambda cond, a, b: torch.where(cond, a, b),
    nan_to_num=lambda t: torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0),
    zeros_like=torch.zeros_like,
    # round 与 numpy rint 同为「四舍六入五取偶」，再取 long
    round_to_int=lambda t: torch.round(t).long(),
)

_ARRAY_OPS = _Ops(
    np,
    clip=lambda t, lo, hi: np.clip(t, lo, hi),
    where=lambda cond, a, b: np.where(cond, a, b),
    nan_to_num=lambda t: np.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0),
    zeros_like=lambda t: np.zeros_like(t),
    round_to_int=lambda t: np.rint(t).astype(np.int64),
)


def _ops_for(value: Any) -> _Ops:
    """按输入类型选后端（torch.Tensor → GPU 路径，其余按 numpy 数组处理）。"""
    return _TENSOR_OPS if torch.is_tensor(value) else _ARRAY_OPS


def _evict_oldest(cache: dict) -> None:
    """超上限丢最早插入的项；pop 带 default，容忍并发插入造成的字典变化。"""
    if len(cache) > _PITCH_MAP_CACHE_LIMIT:
        cache.pop(next(iter(cache)), None)


def _pitch_map_midi(key: tuple) -> tuple:
    """参数组合 → 4 个 MIDI 半音值（float，进程内缓存）。"""
    cached = _pitch_map_midi_cache.get(key)
    if cached is not None:
        return cached
    src_min, src_max, dst_min, dst_max = key
    value = (
        float(hz_to_midi(src_min)), float(hz_to_midi(src_max)),
        float(hz_to_midi(dst_min)), float(hz_to_midi(dst_max)),
    )
    _pitch_map_midi_cache[key] = value
    _evict_oldest(_pitch_map_midi_cache)
    return value


def _pitch_map_consts(key: tuple, ops: _Ops, f0: Any) -> tuple:
    """4 个 MIDI 常量：numpy 直接用 float，torch 用同设备 0 维张量。

    张量版本按 (参数, 设备) 缓存，避免每块 4 次同步 H2D 拷贝。
    """
    if ops.xp is np:
        return _pitch_map_midi(key)
    tensor_key = (*key, f0.device)
    cached = _pitch_map_tensor_cache.get(tensor_key)
    if cached is None:
        cached = tuple(
            torch.tensor(v, dtype=torch.float32, device=f0.device)
            for v in _pitch_map_midi(key)
        )
        _pitch_map_tensor_cache[tensor_key] = cached
        _evict_oldest(_pitch_map_tensor_cache)
    return cached


def knee_hz_to_semitones(knee_hz: float, dst_max: float) -> float:
    """拐点（Hz）→ 上尾余量（半音），以 dst_max 为基准换算。

    「顶端让出膝盖那么多赫兹」在 Hz 上是直观的（720 → 660 就是 60），但映射
    本身在半音尺度上做，所以要用 12·log2(dst_max / (dst_max - knee_hz)) 换成
    半音余量。同一个 knee_hz 在不同 dst_max 下让出的 Hz 数不变，这正是用户调的
    那个量。

    取 0 时返回 0（= 硬钳制分支），负值同 0；上限钳到 dst_max 的 90%，否则
    余量逼近 dst_max、对数发散。
    """
    knee_hz = max(float(knee_hz), 0.0)
    dst_max = max(float(dst_max), 1.0)
    room_hz = min(knee_hz, dst_max * _PITCH_MAP_KNEE_MAX_FRACTION)
    if room_hz <= 0.0:
        return 0.0
    return 12.0 * math.log2(dst_max / (dst_max - room_hz))


def apply_pitch_map(f0, src_min, src_max, dst_min, dst_max, knee=None):
    """半音尺度音域映射：主体线性缩放，上尾指数饱和。

    在 MIDI 半音尺度上做映射，而不是 Hz 尺度：Hz 尺度线性映射的压缩比随音高
    变化，旋律会变形。半音尺度下所有音程统一缩放为 k 倍，相对形状不变。

    三段的处理规则不同，原因是这三批帧的性质不同：

    - **`f0 < src_min`（低端越界）→ 0**，交给下游当 UV。这批帧几乎都不是真
      音高：RMVPE 在气声、清音边缘会报 40~54 Hz。转 0 是**归类**而不是兜底，
      钳制反而会把气声压成一个低频嗡鸣。
    - **`src_min ≤ f0 ≤ src_max` → 线性**，斜率
      `k = (dst_max_m - 余量 - dst_min_m) / (src_max_m - src_min_m)`。
    - **`f0 > src_max`（高端越界）→ 指数饱和**：
      `out_m = dst_max_m - A·exp(-k·(f0_m - src_max_m)/A)`，A 是上尾余量。
      在 `f0 = src_max` 处值与导数（= k）都连续，之后斜率单调衰减、渐进于
      `dst_max_m` 但永不达到。
    高端为什么不能清零、钳制或折八度：这三条都在某个维度上崩掉。清零把谐波
    换成噪声激励（`pitchf=0`），听感是整段嘶哑漏气；钳制让整段恒定在同一
    频率，听感是机械的单音；折八度是 12 半音的跳变，听感是跑调（清零与钳制
    恰好是 `knee` 取 0 时的退化解，此时上尾不再上升）。指数饱和保留的是
    「音还在往上走，但走不动了」——它对应真实演唱里「顶不上去」，是四者中
    唯一还在模型音域内的连续结果。

    **这个函数保证输出 ≤ dst_max**，对任意大的 f0 都成立。于是「输出音高超出
    模型能力」这条失效路径在代码层面被消除，不再依赖用户把参数设对。

    参数无效（下限不低于上限）直接 raise：静默原样返回等于悄悄关掉变调。

    Args:
        f0: 输入 F0（torch.Tensor 或 numpy.ndarray，单位 Hz），0=清音/UV
        src_min/src_max: 原声音域（Hz）
        dst_min/dst_max: 目标音域（Hz）
        knee: 上尾余量（Hz，即「主体顶端离 dst_max 还有多少赫兹」）。
            None 取 `PITCH_MAP_TAIL_ROOM_HZ`。它同时决定两件事：主体段顶端停在
            dst_max 以下多少，以及上尾需要多长的跨度才逼近 dst_max。取 0 = 上尾
            退化成硬钳制（越过 src_max 后音高不再上升），负数按 0 处理；目标音域
            过窄时按 25% 收缩，避免主体段宽度被吃成 0。Hz → 半音的换算见
            `knee_hz_to_semitones`。

    Returns:
        映射后的 F0，类型与输入一致，恒落在 `[dst_min, dst_max]`；
        清音帧与低端越界帧为 0
    """
    # 参数下限保护：避免 hz_to_midi(0) = -inf 导致 NaN
    _MIN_FREQ = 1.0
    src_min = max(float(src_min), _MIN_FREQ)
    src_max = max(float(src_max), _MIN_FREQ)
    dst_min = max(float(dst_min), _MIN_FREQ)
    dst_max = max(float(dst_max), _MIN_FREQ)
    knee_hz = PITCH_MAP_TAIL_ROOM_HZ if knee is None else float(knee)
    if src_min >= src_max or dst_min >= dst_max:
        raise ValueError(
            f"音域映射参数无效：src=({src_min}, {src_max}) dst=({dst_min}, {dst_max})，"
            f"下限必须小于上限"
        )

    key = (src_min, src_max, dst_min, dst_max)
    midi = _pitch_map_midi(key)
    # 守卫用 Python float：拿 0 维 CUDA 张量做 if 判断等于每块强同步一次
    if midi[1] - midi[0] < 1e-6:
        raise ValueError(f"原声音域过窄：{src_min}–{src_max} Hz")

    ops = _ops_for(f0)
    c_src_min, c_src_max, c_dst_min, c_dst_max = _pitch_map_consts(key, ops, f0)

    # 上尾余量：先把 Hz 换成半音（顶端正好让出 knee_hz），目标音域过窄时再按
    # 比例收缩，否则主体段宽度会被余量吃成 0 或负数
    src_min_m, src_max_m, dst_min_m, dst_max_m = midi
    tail_room = min(knee_hz_to_semitones(knee_hz, dst_max),
                    _PITCH_MAP_TAIL_ROOM_MAX_RATIO * (dst_max_m - dst_min_m))
    k = (dst_max_m - tail_room - dst_min_m) / (src_max_m - src_min_m)

    # 清音掩码在钳制前取：钳制把 0 抬到 1e-6，之后就找不到哪些是 UV 帧了
    uv_mask = f0 <= 0
    f0_m = hz_to_midi(ops.clip(f0, 1e-6, None), ops.xp)   # Hz → MIDI 半音

    ratio = (f0_m - c_src_min) / (c_src_max - c_src_min)   # 半音尺度线性映射
    out_m = c_dst_min + ratio * ((c_dst_max - tail_room) - c_dst_min)

    if tail_room <= 1e-6:
        # 拐点贴住 dst_max：上尾没有可用的渐近空间，退化为硬钳制。
        # 这是 knee=0 的定义行为，不是缺陷——只是线在 src_max 处折了个角。
        out_m = ops.xp.minimum(out_m, c_dst_max)
    else:
        # 上尾指数饱和。参数上界钳到 0：ratio ≤ 1 的帧本来会被 where 丢掉，但它们的
        # exp 参数在低端会变成正的大数（f0→0 时 (f0_m - src_max_m) 极负），不钳会
        # 溢出成 inf。钳到 0 后 exp ∈ (0, 1]，形状定形、无 inf、可进 CUDA Graph。
        tail_arg = ops.clip(-k * (f0_m - c_src_max) / tail_room, None, 0.0)
        tail_m = c_dst_max - tail_room * ops.xp.exp(tail_arg)
        out_m = ops.where(ratio > 1, tail_m, out_m)

    # 越界判定必须在 ratio 上做：算成 Hz 再比边界会因为浮点误差把边界帧判成越界。
    # 判据用「原声音域」而非「目标边界」——两者等价（映射是从 src 映到 dst），
    # 但前者不依赖映射后的数值，边界帧（ratio 恰为 0 或 1）不会误伤。
    below = ratio < 0
    out = midi_to_hz(out_m, ops.xp)   # MIDI → Hz
    # 原始 UV 帧 + NaN/inf 帧 + 低端越界帧 → 输出 0
    return ops.where(uv_mask | below, ops.zeros_like(out), ops.nan_to_num(out))


def _f0_to_mel(f0, xp):
    """将 F0(Hz) 转换为 Mel 频率（xp = numpy 或 torch）。"""
    return hz_to_mel_htk(f0, xp)


def median_filter_f0(f0, kernel=3):
    """因果一维中值滤波，去除 F0 孤立误判帧，减少气声和抖动。

    因果实现：只看当前和过去帧，不引入未来延迟。
    清音帧（f0=0）始终保持 0；浊音帧（f0>0）如果被滤波成 0
    （窗口中零值占多数，如浊音帧紧邻清音边界），恢复原值避免误清。

    推理与训练提取共用此函数（训练侧把 numpy 结果转成 tensor 调它），
    两侧口径因此只有一份。

    Args:
        f0: 连续 F0（1D torch.Tensor，Hz），0=清音/UV
        kernel: 中值滤波窗口大小（奇数，默认3）

    Returns:
        滤波后的 F0（形状/设备/类型不变）
    """
    # 调用链保证 1-D；别的形状是编程错误，直接报错而不是悄悄透传
    if not torch.is_tensor(f0) or f0.dim() != 1:
        raise TypeError(f"median_filter_f0 只接受 1-D torch.Tensor，得到 {type(f0).__name__}")
    # 比窗口还短的序列没有中值可言：原样返回（数学上等于不滤波）
    if f0.numel() < kernel or kernel < 3:
        return f0
    # 因果 padding：只在左边补 kernel-1 个首帧值（不看未来）
    f0_padded = torch.nn.functional.pad(
        f0.unsqueeze(0).unsqueeze(0), (kernel - 1, 0), mode="replicate"
    ).squeeze()
    windows = f0_padded.unfold(0, kernel, 1)
    median_vals = windows.median(dim=-1).values
    # 清音保持0；浊音被滤波成0时恢复原值
    return torch.where(f0 > 0, torch.where(median_vals > 0, median_vals, f0), f0)


def interpolate_unvoiced(f0):
    """把清音帧（f0 <= 0）用两侧最近浊音帧线性插值补上；两端常数外推。

    **只用于离散 bin**（见 `postprocess_f0`）：模型训练时连续 F0 是插值过的，
    所以它见过的 pitch bin 里没有 1（bin1 = f0<=0），插值后的 bin 才是分布内
    条件；而连续 pitchf 必须保留 0，它是 `SineGen` 的噪声激励开关。

    全清音输入原样返回（仍全 0）；浊音帧逐位不变。
    """
    ops = _ops_for(f0)
    if ops.xp is np:
        if f0.size == 0:
            return f0
        valid = f0 > 0
        if valid.all() or not valid.any():
            return f0
        out = f0.copy()
        idx = np.arange(f0.size)
        out[~valid] = np.interp(idx[~valid], idx[valid], f0[valid])
        return out
    # torch：全程定形算子（cummax/where），不做布尔索引——数据依赖形状会强制
    # 同步且无法进 CUDA Graph。
    n = f0.numel()
    if n == 0:
        return f0
    idx = torch.arange(n, device=f0.device)
    valid = f0 > 0
    minus = torch.full_like(idx, -1)
    # 最近左侧有效帧下标（-1 = 左侧没有有效帧）
    left = torch.cummax(torch.where(valid, idx, minus), 0).values
    # 最近右侧：在倒序帧上做「向前填充」再映射回原坐标（n = 右侧没有有效帧）
    filled_rev = torch.cummax(
        torch.where(torch.flip(valid, [0]), idx, minus), 0).values
    right = torch.flip((n - 1) - filled_rev, [0])
    lo, hi = left.clamp(min=0), right.clamp(max=n - 1)
    span = (right - left).to(f0.dtype).clamp(min=1)
    weight = (idx - left).to(f0.dtype) / span
    inner = f0[lo] * (1.0 - weight) + f0[hi] * weight
    # 两端没有邻帧时取另一侧的值（与 np.interp 的常数外推一致）
    filled = torch.where(left < 0, f0[hi], torch.where(right >= n, f0[lo], inner))
    return torch.where(valid, f0, filled)


def normalize_f0_to_coarse(f0):
    """将连续 F0(Hz) 归一化为离散 pitch 值 [1, 255]。

    自动适配 torch.Tensor（GPU）和 numpy.ndarray（CPU）输入。
    静音/UV（f0 <= 0）映射为 1。
    NaN/inf 输入视为清音，映射为 1，避免 CUDA device-side assert。

    Args:
        f0: 连续 F0 值（torch.Tensor 或 numpy.ndarray，单位 Hz）

    Returns:
        离散化的 pitch 值，范围 [1, 255]，类型与输入一致
    """
    ops = _ops_for(f0)
    f0_mel = _f0_to_mel(ops.nan_to_num(f0), ops.xp)
    scaled = (f0_mel - F0_MEL_MIN) * (PITCH_BINS - 1) / (F0_MEL_MAX - F0_MEL_MIN) + PITCH_BIN_MIN
    # 刻意不用布尔掩码索引（f0_mel[voiced] = ...）：布尔索引要先 nonzero()
    # 定输出形状，是数据依赖形状操作 —— 每块强制同步 GPU 队列，且无法被
    # CUDA Graph 捕获（cudaErrorStreamCaptureInvalidated）。where 全程形状
    # 静态，可进图、无同步。
    pitch = ops.where(f0_mel > 0, scaled, ops.zeros_like(scaled))
    return ops.round_to_int(ops.clip(pitch, PITCH_BIN_MIN, PITCH_BIN_MAX))
