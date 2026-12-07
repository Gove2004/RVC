"""NSF 谐波声码器 — 正弦激励源 + 噪声 + 上采样生成器。"""
import contextlib
import math
from typing import Optional

import numpy as np
import torch
from torch import nn, Tensor
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn import functional as F
from torch.nn.utils import parametrize, parametrizations

from rvc.nn import modules
from rvc.nn.vits_blocks import init_weights


class SineGen(torch.nn.Module):
    """按 F0 生成单谐波正弦激励（幅值 sine_amp）+ 清音噪声。

    f0: (B, L)，0 表示清音；输出 (B, L·upp, 1)。upp 是帧到样本的上采样率。
    """

    def __init__(
        self,
        samp_rate: int,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0,
    ) -> None:
        super(SineGen, self).__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def _f02uv(self, f0: Tensor) -> Tensor:
        return (f0 > self.voiced_threshold).to(f0.dtype)

    def _f02sine(self, f0: Tensor, upp: int, phase0: Tensor | None = None) -> Tensor:
        """f0 (B, L, 1) → 正弦 (B, L·upp, 1)。

        相位全程用 fp32 算，最后按输入 dtype 落地：逐样本相位在一帧内能到几个
        周期，fp16 的 ulp 在那里是 0.004 量级，实测正弦与 fp32 参考的 SNR 只有
        16–30dB（max|Δ| 达 0.27）。训练是 fp32，模型学到的是干净源，所以不能
        在图里用 fp16 攒相位。

        相位累加从本块 f0 的第 0 帧起算，等于把窗口起点当相位零点；phase0 是
        跨块累加的绝对相位（单位周），加上后同一内容时间的相位才恒定。
        """
        dtype = f0.dtype
        f0 = f0.float()
        a = torch.arange(1, upp + 1, dtype=f0.dtype, device=f0.device)
        rad = f0 / self.sampling_rate * a
        rad2 = torch.fmod(rad[:, :-1, -1:] + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0)
        rad += F.pad(rad_acc, (0, 0, 1, 0), mode="constant")
        rad = rad.reshape(f0.shape[0], -1, 1)
        if phase0 is not None:
            rad = rad + phase0.float()
        return torch.sin(2 * np.pi * rad).to(dtype)

    def forward(
        self,
        f0: Tensor,
        upp: int,
        noise: Tensor | None = None,
        phase0: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """sine_tensor, uv, noise = forward(f0, upp, noise, phase0)。

        noise：单位正态噪声场，形状须与 sine_waves 相同。传 None 时逐次随机
        （训练）；实时链路传按内容位置滚动的确定性场——不能在图内 randn_like，
        CUDA Graph 会把 curand 状态固化，回放恒得同一组数。
        """
        # 训练时不能进 inference_mode：输出要喂给可训练的 l_linear，inference
        # tensor 不能被 backward 保存（fp32 直接报错，fp16 被 autocast 掩盖）。
        ctx = (
            torch.inference_mode()
            if not torch.is_grad_enabled()
            else contextlib.nullcontext()
        )
        with ctx:
            f0 = f0.unsqueeze(-1)
            sine_waves = self._f02sine(f0, upp, phase0=phase0) * self.sine_amp
            uv = self._f02uv(f0)
            uv = F.interpolate(
                uv.transpose(2, 1), scale_factor=float(upp), mode="nearest"
            ).transpose(2, 1)
            noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
            if noise is None:
                noise_src = torch.randn_like(sine_waves)
            else:
                if noise.shape != sine_waves.shape:
                    raise ValueError(
                        f"SineGen: 激励噪声形状 {tuple(noise.shape)} 与 "
                        f"sine_waves {tuple(sine_waves.shape)} 不一致"
                    )
                noise_src = noise
            noise = noise_amp * noise_src
            sine_waves = sine_waves * uv + noise
        return sine_waves, uv, noise


class SourceModuleHnNSF(torch.nn.Module):
    """谐波源：多谐波正弦合成单一激励信号。"""

    def __init__(
        self,
        sampling_rate: int,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshod: float = 0,
    ) -> None:
        super(SourceModuleHnNSF, self).__init__()
        self.l_sin_gen = SineGen(sampling_rate, sine_amp, add_noise_std, voiced_threshod)
        # 本项目只用基频（无谐波叠加），l_linear 等价于一个可训练标量
        self.l_linear = torch.nn.Linear(1, 1)
        self.l_tanh = torch.nn.Tanh()

    def forward(
        self,
        x: Tensor,
        upp: int = 1,
        noise: Tensor | None = None,
        phase0: Tensor | None = None,
    ) -> tuple[Tensor, None, None]:
        sine_wavs, uv, _ = self.l_sin_gen(x, upp, noise=noise, phase0=phase0)
        sine_wavs = sine_wavs.to(dtype=self.l_linear.weight.dtype)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        return sine_merge, None, None


class GeneratorNSF(torch.nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int,
        sr: int,
    ) -> None:
        super(GeneratorNSF, self).__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        # zip 会按短序列静默截断：长度不等时上采样层数悄悄少一层，输出长度
        # 无声错误。模型由 config 列表装配，构造期 fail-fast。
        assert len(upsample_rates) == len(upsample_kernel_sizes), (
            f"upsample_rates({len(upsample_rates)}) 与 "
            f"upsample_kernel_sizes({len(upsample_kernel_sizes)}) 长度必须相等"
        )

        self.m_source = SourceModuleHnNSF(sampling_rate=sr)
        self.noise_convs = nn.ModuleList()
        self.conv_pre = Conv1d(
            initial_channel, upsample_initial_channel, 7, 1, padding=3
        )
        resblock_cls = modules.ResBlock1 if resblock == "1" else modules.ResBlock2

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            c_cur = upsample_initial_channel // (2 ** (i + 1))
            self.ups.append(
                parametrizations.weight_norm(
                    ConvTranspose1d(
                        upsample_initial_channel // (2**i),
                        upsample_initial_channel // (2 ** (i + 1)),
                        k,
                        u,
                        padding=(k - u) // 2,
                    )
                )
            )
            if i + 1 < len(upsample_rates):
                stride_f0 = math.prod(upsample_rates[i + 1 :])
                self.noise_convs.append(
                    Conv1d(
                        1,
                        c_cur,
                        kernel_size=stride_f0 * 2,
                        stride=stride_f0,
                        padding=stride_f0 // 2,
                    )
                )
            else:
                self.noise_convs.append(Conv1d(1, c_cur, kernel_size=1))

        self.resblocks = nn.ModuleList()
        for i in range(len(self.ups)):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for j, (k, d) in enumerate(
                zip(resblock_kernel_sizes, resblock_dilation_sizes)
            ):
                self.resblocks.append(resblock_cls(ch, k, d))

        self.conv_post = Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        self.ups.apply(init_weights)

        if gin_channels != 0:
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

        self.upp = math.prod(upsample_rates)
        self.lrelu_slope = modules.LRELU_SLOPE

    def forward(
        self,
        x: Tensor,
        f0: Tensor,
        g: Optional[Tensor] = None,
        n_res: int | Tensor | None = None,
        noise: Optional[Tensor] = None,
        phase0: Optional[Tensor] = None,
    ) -> Tensor:
        """f0 必须是 2D (B, L)：SineGen 内部 unsqueeze(-1) 成 3D。

        noise：激励噪声场，形状 (1, length·upp, 1)。长度对应**未拉伸**的
        return_length 帧——拉伸（n_res）发生在 SineGen 之后。
        """
        har_source, _, _ = self.m_source(f0, self.upp, noise=noise, phase0=phase0)
        har_source = har_source.transpose(1, 2)
        if n_res is not None:
            n = int(n_res) if isinstance(n_res, torch.Tensor) else n_res
            if n * self.upp != har_source.shape[-1]:
                har_source = F.interpolate(har_source, size=n * self.upp, mode="linear")
            if n != x.shape[-1]:
                x = F.interpolate(x, size=n, mode="linear")
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)
        for i, (ups, noise_convs) in enumerate(zip(self.ups, self.noise_convs)):
            x = F.leaky_relu(x, self.lrelu_slope)
            x = ups(x)
            x = x + noise_convs(har_source)
            xs: Optional[torch.Tensor] = None
            base = i * self.num_kernels
            for j in range(self.num_kernels):
                resblock = self.resblocks[base + j]
                if xs is None:
                    xs = resblock(x)
                else:
                    xs += resblock(x)
            assert isinstance(xs, torch.Tensor)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            if parametrize.is_parametrized(l, "weight"):
                parametrize.remove_parametrizations(l, "weight")
        for l in self.resblocks:
            assert isinstance(l, (modules.ResBlock1, modules.ResBlock2))
            l.remove_weight_norm()
