"""合成器模型 — v2 变体（HuBERT 768 维特征 + NSF 谐波声码器）。

权重文件（`*.pth`）由 `rvc.pipeline.loader` 装配，本模块只描述网络结构。
"""
import logging
import math

import torch
from torch import Tensor, nn

from rvc.models.synthesizer_decoder import GeneratorNSF
from rvc.models.synthesizer_encoder import PosteriorEncoder, TextEncoder
from rvc.models.synthesizer_flow import ResidualCouplingBlock
from rvc.nn import vits_blocks

logger = logging.getLogger(__name__)

# checkpoint 的 sr 字段可能是字符串别名（"48k"）或整数（48000）
_SR_BY_KEY = {
    "32k": 32000,
    "40k": 40000,
    "48k": 48000,
}

# flow 侧比 decoder 多看的左侧上下文帧数：flow（WaveNet 感受野更长）必须从
# head - FLOW_CONTEXT_COMPENSATION_FRAMES 起算，dec_head 处切出的隐变量才与
# 整段推理一致。
#
# 数值 = flow 的**完整感受野**：4 个 ResidualCouplingLayer 串联，每个是 3 层
# kernel=5 / dilation=1 的 WaveNet（每层 ±2 帧）⇒ 每个 coupling ±6 帧，串联
# 累计 ±24 帧。取完整感受野而不是实测衰减到某阈值所需的帧数：感受野由结构
# 唯一决定，改结构必须重算；实测值则要随模型/权重重新标定，是一条易失效的依赖。
FLOW_CONTEXT_COMPENSATION_FRAMES = 24

# decoder 两侧必须补的上下文帧数。
#
# 为什么非补不可：`return_length` 窗口的第一帧就是要输出的那一帧（引擎取
# `infer[:block]`），而 conv_pre 用零填补左侧 → 每块输出的开头几帧都是在
# 「左边没有上下文」的条件下合成的，与整段推理的结果不一致；右端同理，
# 存给下一块做交叉淡化的尾巴也在右边缘。于是块边界两侧都是边缘合成产物，
# 淡化的只是两种误差的混合，听感是随块率起伏的颗粒/毛刺。
#
# 取值依据是「块内输出 vs 整段推理」的相对误差随上下文帧数的收敛（真实模型，
# 取远离两端的第 80~90 帧）：
#   ctx=0  → 38.3%    ctx=4 → 7.70%    ctx=6  → 0.41%
#   ctx=8  → 0.164%   ctx=10 → 0.125%  ctx≥12 → 不变（fp16 噪声底）
# 误差几乎全在输出**前 3 帧**（ctx=4 时逐帧 RMS 误差 24.7/3.7/4.8%，中段
# 0.1%），左侧远比右侧吃帧：左 8 右 4 → 0.48%，左 4 右 8 → 7.68%。所以要 8
# 而不是 4——取 4 只补掉了六成的边缘误差，剩下那截仍在每块开头。
#
# 代价是 decoder 多跑 2×8 帧（窗口 19→35 帧）。右侧帧数受消费窗之后的余量
# 限制（见 runner._init_deterministic_fields），不够时按实际可用量夹紧。
DECODER_CONTEXT_FRAMES = 8


def flow_lead_frames(skip_head: int, dec_context_left: int = 0) -> int:
    """flow 分支必须多看的左侧帧数（=`skip_head` 之前还要往前铺几帧）。

    上下文预算按 **decoder 窗的最左帧**算，不能按 `skip_head` 算：decoder 补了
    `left` 帧上下文之后，最左帧比 `skip_head` 早 `left` 帧，flow 在那几帧上同样
    需要完整感受野，否则补进来的左上下文**本身**就是边缘产物——补了等于没补。

    返回值同时是 z 场的起点（场第 0 帧对应的绝对帧号），所以 runner 生成
    `noise_z` 和 infer 切窗必须调同一个函数，否则场与 m_p 不同形。

    Args:
        skip_head: 输出窗起点（帧，相对缓冲起点）
        dec_context_left: decoder 左侧补的上下文帧数
    """
    return max(int(skip_head) - int(dec_context_left) - FLOW_CONTEXT_COMPENSATION_FRAMES, 0)


class _SynthesizerTrnMsBase(nn.Module):
    """v2 合成器基类：HuBERT 768 维特征 + NSF 谐波声码器。"""

    dec: "GeneratorNSF"
    flow: "ResidualCouplingBlock"
    enc_q: "PosteriorEncoder"

    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        spk_embed_dim: int,
        gin_channels: int,
        sr: int | str,
        phone_dim: int = 256,
    ) -> None:
        super(_SynthesizerTrnMsBase, self).__init__()
        if isinstance(sr, str):
            sr = _SR_BY_KEY[sr]
        self.spec_channels = spec_channels
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = float(p_dropout)
        self.resblock = resblock
        self.resblock_kernel_sizes = resblock_kernel_sizes
        self.resblock_dilation_sizes = resblock_dilation_sizes
        self.upsample_rates = upsample_rates
        self.upsample_initial_channel = upsample_initial_channel
        self.upsample_kernel_sizes = upsample_kernel_sizes
        self.segment_size = segment_size
        self.gin_channels = gin_channels
        self.spk_embed_dim = spk_embed_dim

        # 注册顺序即参数顺序，也就决定了 optimizer state 的下标对齐。上游 v2 在
        # 768 子类里 del 掉 enc_p 再重建，把编码器排到了末尾；这里按同样顺序注册
        # （dec, enc_q, flow, emb_g, enc_p），否则加载上游 checkpoint 时 Adam 的
        # 动量会整体错位装到别的层上——权重对得上，动量对不上。

        # Decoder：NSF 谐波声码器（激励源由 pitch 驱动）
        self.dec = GeneratorNSF(
            inter_channels,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            gin_channels=gin_channels,
            sr=sr,
        )

        # Posterior Encoder
        self.enc_q = PosteriorEncoder(
            spec_channels,
            inter_channels,
            hidden_channels,
            5,
            1,
            16,
            gin_channels=gin_channels,
        )

        # Flow
        self.flow = ResidualCouplingBlock(
            inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels
        )

        # Speaker Embedding
        self.emb_g = nn.Embedding(self.spk_embed_dim, gin_channels)

        # Text Encoder（v2 的 HuBERT 特征是 768 维，phone_dim 由子类指定）
        self.enc_p = TextEncoder(
            phone_dim,
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            float(p_dropout),
        )
        logger.debug("  · 配置: gin=%d, spk=%d", gin_channels, self.spk_embed_dim)

    def remove_weight_norm(self) -> None:
        self.dec.remove_weight_norm()
        flow = self.flow
        assert isinstance(flow, ResidualCouplingBlock)
        flow.remove_weight_norm()
        # enc_q 在加载时被删除（推理不用，省显存）
        if hasattr(self, "enc_q"):
            self.enc_q.remove_weight_norm()

    def forward(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        pitch: Tensor,
        pitchf: Tensor,
        y: Tensor,
        y_lengths: Tensor,
        ds: Tensor,
    ) -> tuple:
        """训练时前向传播。"""
        g = self.emb_g(ds).unsqueeze(-1)
        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
        z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
        z_p = self.flow(z, y_mask, g=g)
        z_slice, ids_slice = vits_blocks.rand_slice_segments(z, y_lengths, self.segment_size)
        pitchf = vits_blocks.slice_segments2(pitchf, ids_slice, self.segment_size)
        o = self.dec(z_slice, pitchf, g=g)
        return o, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

    def infer(
        self,
        phone: Tensor,
        phone_lengths: Tensor,
        pitch: Tensor,
        nsff0: Tensor,
        sid: Tensor,
        skip_head: int,
        return_length: int,
        return_length2: int | Tensor,
        z_noise: Tensor,
        exc_noise: Tensor,
        phase0: Tensor,
        dec_context: tuple[int, int] = (0, 0),
    ) -> tuple:
        """推理：从 skip_head 起合成 return_length 帧音频。

        f0 契约：nsff0 是 2D (B, L)——SineGen 内部 unsqueeze(-1) 成 3D。

        随机性全部由调用方提供，且必须是**内容位置**的函数：
        z_noise 与 m_p 同形（z_p 后验采样噪声），exc_noise 形状 (1, L·upp, 1)
        （激励噪声），phase0 是 (1,1,1) 的绝对相位（单位周）。同一段内容在任何
        块里因此得到相同渲染，交叉淡化才不会重影。

        dec_context=(left, right) 给 decoder 两侧补的上下文帧数（见
        DECODER_CONTEXT_FRAMES）：decoder 实际吃 left+return_length+right 帧，
        输出按同样的比例丢掉两侧，返回的仍是「return_length 帧对应的音频」。
        激励噪声与 phase0 必须按**补过上下文的**窗口准备（调用方负责）。
        """
        g = self.emb_g(sid).unsqueeze(-1)
        head = int(skip_head)
        length = int(return_length)
        left, right = (int(dec_context[0]), int(dec_context[1]))
        win = left + length + right
        # flow 的左侧上下文从窗口最左帧再往前算（见 flow_lead_frames）
        flow_head = flow_lead_frames(head, left)
        dec_head = head - flow_head

        m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths, flow_head)
        if z_noise.shape != m_p.shape:
            raise ValueError(
                f"z_noise 形状 {tuple(z_noise.shape)} 与 m_p {tuple(m_p.shape)} 不一致"
            )
        z_p = (m_p + torch.exp(logs_p) * z_noise * 0.66666) * x_mask
        z = self.flow(z_p, x_mask, g=g, reverse=True)

        # 两侧各补 left/right 帧：decoder 的卷积在这几帧上有完整上下文，输出
        # 的对应部分随后被丢掉。窗口越界是几何算错（调用方按 p_len 与 skip_head
        # 夹过），这里给出可读报错而不是让切片静默变短。
        z_lo, z_hi = dec_head - left, dec_head + length + right
        f_lo, f_hi = head - left, head + length + right
        if z_lo < 0 or z_hi > z.shape[-1] or f_lo < 0 or f_hi > nsff0.shape[-1]:
            raise ValueError(
                f"合成窗口越界：z[{z_lo}:{z_hi}]/{z.shape[-1]}、"
                f"f0[{f_lo}:{f_hi}]/{nsff0.shape[-1]}（left={left}, right={right}）"
            )
        z = z[:, :, z_lo:z_hi]
        x_mask = x_mask[:, :, z_lo:z_hi]
        nsff0 = nsff0[:, f_lo:f_hi]

        # formant：与上游一致，return_length2 = ceil(return_length * factor)
        # 是消费区帧数；带 decoder 上下文时整个合成窗按同一拉伸比 rl2/length
        # 换算总帧数（无上下文的退化解即 n_res = return_length2）。
        base_rl2 = int(return_length2)
        if base_rl2 == length:
            n_res = None
            scale = 1.0
        else:
            stretch = base_rl2 / length
            total = int(math.ceil(win * stretch))
            n_res = total
            scale = total / win

        o = self.dec(z, nsff0, g=g, n_res=n_res,
                     noise=exc_noise, phase0=phase0)
        if left or right:
            drop = int(round(left * scale))
            # 取整方向必须朝外：输出侧要 ceil(块长·rl2/win) 个样本才能压满一整块
            # （见 runner._stage_formant），length·scale 四舍五入向下就会短半帧，
            # 短的那截被当"输入不够"补零。多留的样本只是右侧上下文，输出侧截掉。
            produced = win if n_res is None else int(n_res)
            keep = min(int(math.ceil(length * scale)), produced - drop)
            o = o[:, :, drop * self.dec.upp:(drop + keep) * self.dec.upp]

        return o, x_mask, (z, z_p, m_p, logs_p)



class SynthesizerTrnMsNSFsid(_SynthesizerTrnMsBase):
    """v2 768 维 HuBERT + NSF（带 F0）"""

    def __init__(
        self,
        spec_channels: int,
        segment_size: int,
        inter_channels: int,
        hidden_channels: int,
        filter_channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        p_dropout: float,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        spk_embed_dim: int,
        gin_channels: int,
        sr: int | str,
    ) -> None:
        super().__init__(
            spec_channels,
            segment_size,
            inter_channels,
            hidden_channels,
            filter_channels,
            n_heads,
            n_layers,
            kernel_size,
            p_dropout,
            resblock,
            resblock_kernel_sizes,
            resblock_dilation_sizes,
            upsample_rates,
            upsample_initial_channel,
            upsample_kernel_sizes,
            spk_embed_dim,
            gin_channels,
            sr,
            phone_dim=768,
        )