"""声码器 — Generator（通用）+ GeneratorNSF（带 F0 的谐波声码器）"""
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

class Generator(torch.nn.Module):
    def __init__(
        self,
        initial_channel: int,
        resblock: str,
        resblock_kernel_sizes: list[int],
        resblock_dilation_sizes: list[list[int]],
        upsample_rates: list[int],
        upsample_initial_channel: int,
        upsample_kernel_sizes: list[int],
        gin_channels: int = 0,
    ) -> None:
        super(Generator, self).__init__()
        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        # 长度必须相等：下面用 zip 构层，长度不等时 Python 按短序列静默截断，
        # 少建的上采样层不报错，却让 num_upsamples / noise_convs / resblocks
        # 三者错位，输出长度静默错误（实测砍掉一个 kernel 后 32 帧只出 6400
        # 样本而非 12800，无任何异常）。模型由 config 列表装配，应构造期 fail-fast。
        assert len(upsample_rates) == len(upsample_kernel_sizes), (
            f"upsample_rates({len(upsample_rates)}) 与 "
            f"upsample_kernel_sizes({len(upsample_kernel_sizes)}) 长度必须相等，"
            f"否则 zip 会静默截断导致上采样层数错误"
        )
        self.conv_pre = Conv1d(
            initial_channel, upsample_initial_channel, 7, 1, padding=3
        )
        resblock_cls = modules.ResBlock1 if resblock == "1" else modules.ResBlock2

        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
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

    def forward(
        self,
        x: Tensor,
        g: Optional[Tensor] = None,
        n_res: int | Tensor | None = None,
    ) -> Tensor:
        if n_res is not None:
            n = int(n_res) if isinstance(n_res, torch.Tensor) else n_res
            if n != x.shape[-1]:
                x = F.interpolate(x, size=n, mode="linear")
        x = self.conv_pre(x)
        if g is not None:
            x = x + self.cond(g)

        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, modules.LRELU_SLOPE)
            x = self.ups[i](x)
            xs: Optional[Tensor] = None
            for j in range(self.num_kernels):
                if xs is None:
                    xs = self.resblocks[i * self.num_kernels + j](x)
                else:
                    xs += self.resblocks[i * self.num_kernels + j](x)
            assert isinstance(xs, Tensor)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)

        return x

    def remove_weight_norm(self) -> None:
        # 基类 remove_weight_norm 无条件调用 self.dec.remove_weight_norm()，
        # 所以非 NSF 分支（非 F0 模型走的那条）必须实现本方法，否则 AttributeError。
        for l in self.ups:
            if parametrize.is_parametrized(l, "weight"):
                parametrize.remove_parametrizations(l, "weight")
        for l in self.resblocks:
            assert isinstance(l, (modules.ResBlock1, modules.ResBlock2))
            l.remove_weight_norm()

class SineGen(torch.nn.Module):
    """Definition of sine generator
    SineGen(samp_rate, harmonic_num = 0,
            sine_amp = 0.1, noise_std = 0.003,
            voiced_threshold = 0,
            flag_for_pulse=False)
    samp_rate: sampling rate in Hz
    harmonic_num: number of harmonic overtones (default 0)
    sine_amp: amplitude of sine-wavefrom (default 0.1)
    noise_std: std of Gaussian noise (default 0.003)
    voiced_thoreshold: F0 threshold for U/V classification (default 0)
    flag_for_pulse: this SinGen is used inside PulseGen (default False)
    Note: when flag_for_pulse is True, the first time step of a voiced
        segment is always sin(torch.pi) or cos(0)
    """

    def __init__(
        self,
        samp_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        noise_std: float = 0.003,
        voiced_threshold: float = 0,
        flag_for_pulse: bool = False,
    ) -> None:
        super(SineGen, self).__init__()
        self.sine_amp = sine_amp
        self.noise_std = noise_std
        self.harmonic_num = harmonic_num
        self.dim = self.harmonic_num + 1
        self.sampling_rate = samp_rate
        self.voiced_threshold = voiced_threshold

    def _f02uv(self, f0: Tensor) -> Tensor:
        return (f0 > self.voiced_threshold).to(f0.dtype)
    
    def _f02sine(self, f0: Tensor, upp: int, phase0: Tensor | None = None) -> Tensor:
        """ f0: (batchsize, length, dim)
            where dim indicates fundamental tone and overtones

        phase0：(1,1,1) 张量，单位「周」。SineGen 的相位累加从本块 f0 的第 0 帧起算
        （= 把窗口起点当相位零点），同一段内容在不同块里起始相位因此不同。传入跨块
        累加的绝对相位后，同一**绝对内容时间**的相位恒等 → 块间自然连续。
        """
        a = torch.arange(1, upp + 1, dtype=f0.dtype, device=f0.device)
        rad = f0 / self.sampling_rate * a
        rad2 = torch.fmod(rad[:, :-1, -1:].float() + 0.5, 1.0) - 0.5
        rad_acc = rad2.cumsum(dim=1).fmod(1.0).to(f0)
        rad += F.pad(rad_acc, (0, 0, 1, 0), mode='constant')
        rad = rad.reshape(f0.shape[0], -1, 1)
        if self.dim > 1:  # dim==1（仅基频）时 b≡1.0，rad*=b 是恒等，略去省一个捕获 kernel
            b = torch.arange(1, self.dim + 1, dtype=f0.dtype, device=f0.device).reshape(1, 1, -1)
            rad *= b
        rand_ini = torch.rand(1, 1, self.dim, device=f0.device)
        rand_ini[..., 0] = 0
        rad += rand_ini
        if phase0 is not None:
            rad = rad + phase0          # 绝对相位：跨块累加，内容 ↔ 相位绑定
        sines = torch.sin(2 * np.pi * rad)
        return sines
        
    def forward(self, f0: Tensor, upp: int, noise: Tensor | None = None,
                phase0: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """sine_tensor, uv, noise = forward(f0, upp, noise=None)
        input F0: tensor(batchsize=1, length, dim=1)
                  f0 for unvoiced steps should be 0
        output sine_tensor: tensor(batchsize=1, length, dim)
        output uv: tensor(batchsize=1, length, 1)

        noise：可选的**单位正态**噪声场，形状须与 sine_waves 相同。实时链路传入
        按内容位置滚动的确定性噪声场（见 runner._advance_noise_fields）：
        - 传 None（训练路径）时行为与原来完全一致（逐次 randn_like）；
        - 传张量时必须走"图输入"通道，不能在图内 randn_like —— CUDA Graph 会把
          curand 状态固化，回放永远得到同一组随机数，等价于一个静态噪声场。
        """
        # 训练时不能进 inference_mode：本模块的输出要喂给 SourceModuleHnNSF 里可训练的
        # l_linear，而 inference tensor 不能被 backward 保存——fp32 下直接抛
        # RuntimeError，fp16 下被 autocast 掩盖成静默断链。推理侧 is_grad_enabled()
        # 为假（调用方本身就在 inference_mode 里），行为与速度保持不变。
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
                # 形状必须是结构性一致；不符说明噪声场与几何脱节（预生成的
                # 长度公式错了），宁可当场炸掉也不要静默退回随机采样。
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
    """SourceModule for hn-nsf
    SourceModule(sampling_rate, harmonic_num=0, sine_amp=0.1,
                 add_noise_std=0.003, voiced_threshod=0)
    sampling_rate: sampling_rate in Hz
    harmonic_num: number of harmonic above F0 (default: 0)
    sine_amp: amplitude of sine source signal (default: 0.1)
    add_noise_std: std of additive Gaussian noise (default: 0.003)
        note that amplitude of noise in unvoiced is decided
        by sine_amp
    voiced_threshold: threhold to set U/V given F0 (default: 0)
    Sine_source, noise_source = SourceModuleHnNSF(F0_sampled)
    F0_sampled (batchsize, length, 1)
    Sine_source (batchsize, length, 1)
    noise_source (batchsize, length 1)
    uv (batchsize, length, 1)
    """

    def __init__(
        self,
        sampling_rate: int,
        harmonic_num: int = 0,
        sine_amp: float = 0.1,
        add_noise_std: float = 0.003,
        voiced_threshod: float = 0,
    ) -> None:
        super(SourceModuleHnNSF, self).__init__()

        self.sine_amp = sine_amp
        self.noise_std = add_noise_std
        # to produce sine waveforms
        self.l_sin_gen = SineGen(
            sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshod
        )

        # to merge source harmonics into a single excitation
        self.l_linear = torch.nn.Linear(harmonic_num + 1, 1)
        self.l_tanh = torch.nn.Tanh()

    def forward(self, x: Tensor, upp: int = 1, noise: Tensor | None = None,
                phase0: Tensor | None = None) -> tuple[Tensor, None, None]:
        sine_wavs, uv, _ = self.l_sin_gen(x, upp, noise=noise, phase0=phase0)
        sine_wavs = sine_wavs.to(dtype=self.l_linear.weight.dtype)
        sine_merge = self.l_tanh(self.l_linear(sine_wavs))
        return sine_merge, None, None  # noise, uv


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
        # 同 Generator：zip 静默截断会让上采样层数悄悄少一层（见该处注释）。
        assert len(upsample_rates) == len(upsample_kernel_sizes), (
            f"upsample_rates({len(upsample_rates)}) 与 "
            f"upsample_kernel_sizes({len(upsample_kernel_sizes)}) 长度必须相等，"
            f"否则 zip 会静默截断导致上采样层数错误"
        )

        self.m_source = SourceModuleHnNSF(
            sampling_rate=sr, harmonic_num=0
        )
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
        """f0 必须是 2D (B, L)：SineGen 内部 unsqueeze(-1) 成 3D (B, L, 1)，
        传 3D 输入会在 _f02sine 报 a(40) vs b(39)。

        noise：激励噪声场（单位正态，未拉伸域），形状 (1, length*upp, 1)。
        长度对应**未拉伸**的 return_length 帧——stretching（n_res）发生在
        SineGen 之后，所以它不随 formant 档位变化。
        """
        har_source, noi_source, uv = self.m_source(f0, self.upp, noise=noise, phase0=phase0)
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
            # 直接索引本层的 num_kernels 个 resblock（base + j）。不要遍历全部
            # num_upsamples × num_kernels 个再做 `j in l` 成员判断——那是 O(n²)
            # 的纯 Python 开销。Generator.forward 用的是同一套直接索引写法。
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
        x = torch.tanh(x)

        return x

    def remove_weight_norm(self) -> None:
        for l in self.ups:
            if parametrize.is_parametrized(l, "weight"):
                parametrize.remove_parametrizations(l, "weight")
        for l in self.resblocks:
            assert isinstance(l, (modules.ResBlock1, modules.ResBlock2))
            l.remove_weight_norm()
