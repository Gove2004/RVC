"""输出侧「信道痕迹」— 让重建结果带上真实录音与传输的不完美。

模型输出是干净的重建：没有任何房间、没有带宽限制、没有话筒的存在感。
听起来清楚但"不像真的在说话"。这一级在输出上补两类痕迹：

- **带宽**：线性相位低通，模拟一次有损编码/窄带链路砍掉高频毛刺。
- **房间**：直达 + 早期反射 + 短扩散尾，给声音一个容身的空间。

位置在 SOLA 之后、音量之前。**不能放在 SOLA 之前**：SOLA 用 sin² 窗把同一
段内容的两次渲染叠起来，凡是随时间随机的东西（噪声、衰落）在两侧不同步，
会在交叉淡化区互相抵消，听感是相位跳动。放在后面只经过一次。

两级都是 FIR，块间只靠一个定长历史拼接。FIR 是有限记忆的，所以拼接是
**精确**的，不是近似——不像一阶/二阶 IIR 那样需要"预热多少样本才收敛"。
旁路时历史也照常推进，所以任意时刻开关都不会在块首留下断口。

代价是线性相位 FIR 的群延迟（N-1)/2：默认 255 抽头 @48k ≈ 2.7 ms。房间那条
的直达在 IR[0]，不额外增加延迟。
"""
import numpy as np
import torch
import torch.nn.functional as F

from rvc.core.constants import BANDWIDTH_MAX_HZ

# 低通抽头数。线性相位 FIR 的过渡带宽约 3.3·sr/N：@48k、N=255 约 620 Hz，
# 7 kHz 截止到 7.6 kHz 完全衰减。群延迟 (N-1)/2 = 127 样本 ≈ 2.6 ms。
BANDWIDTH_TAPS = 255

# 房间 IR 时长（秒）。扩散尾的 RT60 最大 0.13 s，0.09 s 处已衰减到 -4.8
# （约 0.8%），截断后补一段淡出即可，听不出断口。比这更长的尾巴属于"大厅"，
# 不是"离话筒远一点"，而且 conv1d 成本随长度线性涨。
ROOM_IR_SECONDS = 0.09

# 反射符号固定（不随距离重算而变）：拖滑条时 IR 每次重建，若符号也重新抽，
# 相邻两档的频谱会互相抵消，听感是"哗啦"一下的金属声。
_REFLECTION_SIGNS = np.array([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0])


def lowpass_taps(n: int, cutoff_hz: float, sr: int) -> np.ndarray:
    """窗函数法设计线性相位低通（Kaiser β=6），直流增益归一化为 1。"""
    t = np.arange(n, dtype=np.float64) - (n - 1) / 2.0
    fc = float(cutoff_hz) / sr
    taps = 2.0 * fc * np.sinc(2.0 * fc * t) * np.kaiser(n, 6.0)
    return taps / taps.sum()


def _causal_onepole(x: np.ndarray, cutoff_hz: float, sr: int, taps: int = 96):
    """一阶低通（因果），用截断的指数核做卷积。

    不用频域置零幅度：那样是非因果的，会在 IR 起点之前拖出一段"预混响"，
    听感上声音提前到达。核长度 96 时 a^96 已远小于 1e-12（最慢的 1.8 kHz
    对应 a≈0.21）。
    """
    a = 1.0 - np.exp(-2.0 * np.pi * float(cutoff_hz) / sr)
    kernel = (1.0 - a) * a ** np.arange(taps, dtype=np.float64)
    return np.convolve(x, kernel)[:len(x)]


def room_ir(sr: int, distance: float) -> np.ndarray:
    """按「距离」合成一条房间冲激响应（直达 + 早期反射 + 扩散尾）。

    Args:
        sr: 采样率
        distance: 0 = 干声（只有直达），1 = 远场。0 时返回的还是完整长度的
            IR（只有 ir[0]=1），长度恒定才能让块间历史始终有效。

    Returns:
        长度恒为 round(sr*ROOM_IR_SECONDS) 的 1D float64
    """
    d = float(np.clip(distance, 0.0, 1.0))
    n = max(64, int(round(sr * ROOM_IR_SECONDS)))
    ir = np.zeros(n, dtype=np.float64)
    # 远场直达更弱：能量挪到反射与尾巴上，不是简单地把整体压小
    ir[0] = 1.0 - 0.22 * d
    if d <= 0.0:
        return ir

    # ── 早期反射：4→7 个抽头，延迟从 3ms 起按 1.5 倍几何拉开 ──
    # 真实房间里反射越来越密，几何分布比等间隔更像一间屋子（等间隔会听成
    # 一串离散回声）。
    count = 4 + int(round(3 * d))
    t0_ms = 3.0 + 8.0 * d
    for i in range(count):
        ms = t0_ms * (1.5 ** i)
        idx = int(round(sr * ms / 1000.0))
        if idx >= n:
            break
        gain = 10.0 ** ((-13.0 - 1.7 * i + 3.5 * d) / 20.0)
        ir[idx] += _REFLECTION_SIGNS[i] * gain

    # ── 扩散尾：指数衰减噪声，越远越长、越暗 ──
    rt60 = 0.055 + 0.075 * d
    t = np.arange(n, dtype=np.float64) / sr
    rng = np.random.default_rng(20261209)
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail *= 1.0 - np.exp(-t / 0.0015)  # 1.5ms 淡入：否则 IR 起点是个脉冲
    tail = _causal_onepole(tail, 3600.0 - 1600.0 * d, sr)
    tail /= np.sqrt(np.sum(tail ** 2)) + 1e-12
    ir += tail * (0.10 + 0.22 * d)

    # 截断处补淡出：IR 末端的随机尾巴突然归零会在长块里听成一次压缩
    fade = min(n, max(1, int(0.004 * sr)))
    ir[-fade:] *= np.linspace(1.0, 0.0, fade)
    return ir


class ChannelSim:
    """带宽 + 房间两级 FIR，跨块各带一个定长历史。

    `setup` 之后 `process` 才是热路径；参数变化只在**值真的变了**的时候
    重设计 IR（滑条步进 100 Hz / 0.02，拖一次最多几十次重设，每次 <1 ms）。
    """

    def __init__(self):
        self._sr = 0
        self._device = "cpu"
        self._bw_hz = None
        self._bw_ir = None
        self._bw_hist = None
        self._room_d = None
        self._room_ir = None
        self._room_hist = None

    def setup(self, sr: int, device: str = "cpu"):
        self._sr = int(sr)
        self._device = device
        self._bw_hz = None
        self._room_d = None
        self._bw_ir = None
        self._room_ir = None
        self._bw_hist = torch.zeros(BANDWIDTH_TAPS - 1, dtype=torch.float32, device=device)
        room_len = max(64, int(round(sr * ROOM_IR_SECONDS)))
        self._room_hist = torch.zeros(room_len - 1, dtype=torch.float32, device=device)

    def reset(self):
        """清空两条 FIR 的历史（warmup 之后调用）。"""
        if self._bw_hist is not None:
            self._bw_hist.zero_()
        if self._room_hist is not None:
            self._room_hist.zero_()

    def process(self, x: torch.Tensor, bandwidth_hz: float, room_distance: float) -> torch.Tensor:
        x = self._stage_bandwidth(x, bandwidth_hz)
        return self._stage_room(x, room_distance)

    # ── 两级 ───────────────────────────────────────────────────────────

    def _stage_bandwidth(self, x: torch.Tensor, hz: float) -> torch.Tensor:
        # 上限 = 旁路；nyquist 以下才是有意义的截止
        if hz >= BANDWIDTH_MAX_HZ or hz >= self._sr / 2:
            self._push(self._bw_hist, x)
            return x
        if self._bw_hz != hz:
            taps = lowpass_taps(BANDWIDTH_TAPS, hz, self._sr)
            self._bw_ir = torch.from_numpy(taps[::-1].copy().astype(np.float32)).to(self._device)
            self._bw_hz = hz
        return self._fir(x, self._bw_ir, self._bw_hist)

    def _stage_room(self, x: torch.Tensor, distance: float) -> torch.Tensor:
        d = float(np.clip(distance, 0.0, 1.0))
        if d <= 0.0:
            self._push(self._room_hist, x)
            return x
        # 量化到滑条步长：浮点噪声不该触发重设计（否则每块都重算一条 IR）
        d = round(d, 2)
        if self._room_d != d:
            ir = room_ir(self._sr, d)
            self._room_ir = torch.from_numpy(ir[::-1].copy().astype(np.float32)).to(self._device)
            self._room_d = d
        return self._fir(x, self._room_ir, self._room_hist)

    # ── FIR 与历史 ─────────────────────────────────────────────────────

    @staticmethod
    def _fir(x: torch.Tensor, ir: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        """valid 卷积：历史 + 本块，输出长度 = 块长。

        `conv1d` 算的是互相关 `out[j] = Σ_k buf[j+k]·ir[k]`，而我们要的是卷积
        `y[j] = Σ_k ir[k]·x[j-k]`。两者差一次翻转，所以传进来的 IR 是**已翻转**的
        （见两级各自的设计处），这里不再 flip——每块 flip 一次等于每次多分配
        一个与 IR 等长的临时张量。

        历史长度恰为 `ir.numel()-1`，于是 `out[j]` 正好对齐 `x[j]`：既没有额外
        偏移，块间也不会重复或漏掉样本。
        """
        buf = torch.cat((hist, x))
        y = F.conv1d(buf.view(1, 1, -1), ir.view(1, 1, -1)).view(-1)
        hist.copy_(buf[-hist.numel():] if hist.numel() else buf[:0])
        return y

    @staticmethod
    def _push(hist: torch.Tensor, x: torch.Tensor) -> None:
        """旁路时只推进历史：下次开启滤波时手上是真实内容，不是零。"""
        if not hist.numel():
            return
        if x.numel() >= hist.numel():
            hist.copy_(x[-hist.numel():])
        else:
            hist.copy_(torch.cat((hist, x))[-hist.numel():])
