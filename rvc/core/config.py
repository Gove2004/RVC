"""统一配置体系 — 训练/推理/GUI 共用一套 dataclass。

推理参数统一为 InferenceParams，按语义分组：
- voice: 音色相关（formant、音域映射）
- f0: 基频提取相关（方法、阈值）
- buffer: 缓冲区相关（block/crossfade/extra）
- audio: 音频设备相关（采样率、设备）
- channel: 输出信道（带宽、房间）
- 顶层: rms_mix、volume、model_path、hubert
"""
from dataclasses import dataclass, field

from rvc.core.constants import (
    BANDWIDTH_MAX_HZ,
    BANDWIDTH_MIN_HZ,
    DEFAULT_TRAIN_SR,
    FCPE_CONFIDENCE_THRESHOLD_INFER,
    PITCH_MAP_TOP_HZ,
    RMVPE_THRESHOLD_INFER,
)

# HuBERT 特征器变体清单（唯一事实源）。放在这里而不是 rvc.models.hubert，
# 是为了让 GUI 状态层/训练向导这类只需白名单的地方不必导入 torch。
HUBERT_VARIANTS = ("base", "chinese", "ktum")

# HuBERT 特征器默认变体。训练与推理必须用同一个（assets/hubert/{base,chinese,ktum}）：
# 不一致时音色发闷、咬字怪。改这里即全链路默认切换。
# 取 base：本项目在用的 .pth 全部派生自官方 v2 预训练（assets/pretrained/f0G40k.pth），
# 那套预训练用的是 base 特征器。
# ktum：KtUltraMorph 自训练的 HuBERT（已转 transformers），架构与 base 相同，
# 但训练数据与 k-means 标签不同，特征分布与 base 不兼容——跑 KTUM 系模型必须选 ktum。
HUBERT_DEFAULT = "base"

# 输出音量增益范围（唯一事实源：GUI 滑动条量程与热路径钳位都取这里）
VOLUME_MIN = 0.0
VOLUME_MAX = 2.5

# 性别因子（formant）量程，单位半音：GUI 滑条量程取这里（controller.formant_range）。
# formant 下次启动生效：实时启动按本量程全量预捕获合成器图（见
# engine._make_runner → runner.prewarm_formant），运行中修改由 GUI 停止转换
# （不自动重启），音频回调里没有任何切档抓图路径。
FORMANT_MIN = -2.5
FORMANT_MAX = 2.5


@dataclass
class VoiceParams:
    """音色参数 — 共振峰 + 音域映射。"""
    formant: float = 0.0
    # 音域映射（Hz，始终生效）
    pitch_map_src_min: float = 100.0
    pitch_map_src_max: float = 500.0
    pitch_map_dst_min: float = 200.0
    pitch_map_dst_max: float = 800.0
    # 拐点（Hz）：主体线性段的最高音高，绝对值。更高的帧走指数饱和、渐进于
    # dst_max 但永不达到，输出因此恒不越界。
    # 贴近 dst_max = 越过原声上限后音高基本不再上升（听感接近硬钳制）；压低则
    # 过渡平缓，但主体段可用宽度被挤压、整体音高被压低。目标音域过窄时余量按
    # 25% 收缩，避免主体段宽度被吃成 0。默认值与
    # `rvc.core.constants.PITCH_MAP_TOP_HZ` 同一个值。
    pitch_map_top_hz: float = PITCH_MAP_TOP_HZ


@dataclass
class F0Params:
    """基频提取参数 — 方法 + 清浊判定阈值。

    阈值默认值单源取自 rvc.core.constants（推理侧常量），本文件不写字面量。
    """
    method: str = "rmvpe"  # rmvpe / fcpe
    rmvpe_threshold: float = RMVPE_THRESHOLD_INFER
    fcpe_confidence_threshold: float = FCPE_CONFIDENCE_THRESHOLD_INFER


@dataclass
class BufferParams:
    """缓冲区参数 — 控制实时推理延迟和音质。"""
    block_time: float = 0.10      # 每块时长（秒）
    crossfade_time: float = 0.10  # 交叉淡化时长（秒；SOLA 上限 100ms）
    extra_time: float = 2.5        # 额外上下文（秒）


@dataclass
class ChannelParams:
    """输出信道参数 — 让输出带上真实录音/传输的痕迹。

    两项默认都是「关」：`bandwidth_hz` 取到上限即旁路、`room` 为 0 即干声，
    所以升级后听感与加这一级之前逐样本相同，要痕迹得自己拖。

    为什么只有这两个：试听下来噪声底、量化噪声、AGC 泵动、帧边界微闪这些
    「码率感」在这套输出上听不出真实感，只是变脏；真正拉开差距的是高频被砍
    （封闭感）和空间（声音有地方容身）。
    """
    # 带宽上限（Hz）。>= BANDWIDTH_MAX_HZ 即旁路。
    bandwidth_hz: float = BANDWIDTH_MAX_HZ
    # 房间距离：0 = 干声，1 = 远场（直达变弱、反射更多更晚、尾巴更长更暗）
    room: float = 0.0


@dataclass
class AudioParams:
    """音频设备参数 — 采样率模式 + 设备选择。"""
    sr_mode: str = "model"  # model / device
    hostapi: str = ""
    input_device: str = ""
    output_device: str = ""
    output2_device: str = ""
    enable_out2: bool = False
    # 推理所用 CUDA 设备编号（多卡机器选卡）。进程启动时经 RuntimeDeviceConfig
    # 生效一次；改动后需重启程序（模型与 CUDA Graph 已按旧设备捕获/驻留）。
    device_index: int = 0


# InferenceParams 的嵌套分组清单（序列化 / 参数拷贝共用一份）
PARAM_GROUPS = ("voice", "f0", "buffer", "audio", "channel")


@dataclass
class InferenceParams:
    """统一推理参数 — 同时承担持久化配置和运行时参数职责。

    滑动条直接绑定此对象的字段，valueChanged 时自动更新。
    字段访问使用分组路径：params.voice.formant、params.f0.method 等。
    """
    voice: VoiceParams = field(default_factory=VoiceParams)
    f0: F0Params = field(default_factory=F0Params)
    buffer: BufferParams = field(default_factory=BufferParams)
    audio: AudioParams = field(default_factory=AudioParams)
    channel: ChannelParams = field(default_factory=ChannelParams)
    rms_mix: float = 0.0
    volume: float = 1.0  # 输出音量增益（0.0-2.5，1.0=原始音量，纯标量乘法）
    model_path: str = ""
    hubert: str = HUBERT_DEFAULT

    def update_from(self, other: "InferenceParams") -> None:
        """原地复制另一个 InferenceParams 的所有字段（包括嵌套分组）。

        不替换对象引用，只修改字段值。这样所有持有此对象引用的地方
        （engine/runner/pipeline）都会自动看到更新后的值，无需同步。
        """
        # 嵌套分组：复制每个分组的所有字段
        for group_name in PARAM_GROUPS:
            src_group = getattr(other, group_name)
            dst_group = getattr(self, group_name)
            for field_name in src_group.__dataclass_fields__:
                setattr(dst_group, field_name, getattr(src_group, field_name))
        # 顶层字段（动态遍历 TOP_LEVEL_FIELDS，新增字段自动带上，杜绝手抄遗漏）
        for field_name in TOP_LEVEL_FIELDS:
            setattr(self, field_name, getattr(other, field_name))


# 顶层字段（非分组）唯一事实源：update_from 与序列化（gui.state.bindings）共用。
# 基于 InferenceParams 而非 OfflineParams——后者额外的 input_path/output_path 是
# 任务路径，不属于可拷贝/持久化的推理参数。新增顶层字段自动纳入，无需手抄。
TOP_LEVEL_FIELDS = tuple(
    f for f in InferenceParams.__dataclass_fields__ if f not in PARAM_GROUPS
)


@dataclass
class OfflineParams(InferenceParams):
    """离线推理任务配置 = 继承 InferenceParams 所有音频参数 + 路径信息。"""

    input_path: str = ""
    output_path: str = ""

    @classmethod
    def from_inference(cls, src: InferenceParams, *, input_path: str,
                       output_path: str, hubert: str | None = None) -> "OfflineParams":
        """从 GUI 收集的 InferenceParams 整体派生离线任务参数。

        必须经此构造，禁止逐字段手抄——手抄在新增参数时必然被遗漏
        （protect 漏传导致离线恒 0 的事故）。update_from 是唯一拷贝路径，
        以后给 InferenceParams 加任何字段，离线自动带上。
        """
        cfg = cls(input_path=input_path, output_path=output_path)
        cfg.update_from(src)
        if hubert is not None:
            cfg.hubert = hubert
        return cfg


@dataclass
class TrainConfig:
    """训练运行时配置——传给 Trainer 的超参数（epochs/batch_size/lr 等）。

    仅本 dataclass 覆盖的字段可在此调整；训练底参（c_mel/c_kl/lr_decay/
    seed/segment_size/betas/eps）不在 Python 里定义，唯一来源是
    assets/configs/<40k|48k>train_config.json（按采样率二选一）。
    """
    exp_dir: str
    sr: int = DEFAULT_TRAIN_SR
    epochs: int = 2000
    batch_size: int = 4
    save_every_epoch: int = 200
    learning_rate: float = 1e-4
    pretrain_g: str = ""
    pretrain_d: str = ""
    # 只控制**训练的 AMP autocast 与 GradScaler**（见 trainer 的 autocast/scaler 两处）。
    # 它**不**把模型权重转成 fp16：训练是「fp32 权重 + autocast」的 torch.amp 推荐用法。
    # 唯一会置 False 的场景是算力 < 7.0 的卡（Pascal，fp16 算力 1:64），推理侧没有这个开关。
    fp16_run: bool = True
    device: str = "cuda:0"
    keep_ckpts: int = 1
    keep_models: int = 0
