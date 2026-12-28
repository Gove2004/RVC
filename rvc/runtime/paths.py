"""运行时路径 — assets 资产路径统一管理。

所有 assets 下的路径只在本文件声明一次，各模块从这里取，禁止在脚本里硬编码。
路径一律基于项目根（PROJECT_ROOT）解析为绝对路径，与启动时 cwd 无关；
训练命令行向导（`python app.py --train`）clone 后结构一致，同样可用。
"""
import os
from pathlib import Path

from rvc.core.constants import DEFAULT_TRAIN_SR

# 项目根：rvc/runtime/paths.py → 向上两级
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ASSETS_ROOT = PROJECT_ROOT / "assets"

# ── 运行时配置（configs 随仓库跟踪，仅 save_state.json 忽略）──
CONFIG_ROOT = ASSETS_ROOT / "configs"
STATE_FILE = CONFIG_ROOT / "save_state.json"
# 训练命令行向导的「上次用过的参数」存档（个人偏好，git 忽略）：
# 没有它时用内置默认值；跑过一次后各项默认值即变成上次的答案。
TRAIN_CLI_DEFAULTS_FILE = CONFIG_ROOT / "train_cli_defaults.json"

# 训练采样率 → 配置文件（40k/48k）
TRAIN_CONFIG_FILES = {
    40000: CONFIG_ROOT / "40ktrain_config.json",
    48000: CONFIG_ROOT / "48ktrain_config.json",
}

# ── 权重资产（大文件，git 忽略，目录骨架保留）──
# HuBERT 特征器：assets/hubert/{contentvec,chinese,ktum}/ 各含三件套（config.json + preprocessor_config.json + pytorch_model.bin）
HUBERT_ROOT = ASSETS_ROOT / "hubert"
# F0 提取
RMVPE_PATH = ASSETS_ROOT / "rmvpe" / "rmvpe.pt"
ASTRAF0_PATH = ASSETS_ROOT / "astraf0" / "astraf0.pt"
# 预训练 G/D 底模：f0G/f0D{sr}k.pth
PRETRAINED_ROOT = ASSETS_ROOT / "pretrained"
# 训练导出的可用模型
MODELS_DIR = ASSETS_ROOT / "models"
# 上下文锚点音频（设备页锚点文件对话框默认起始目录）
ANCHORS_DIR = ASSETS_ROOT / "anchors"
# 项目内的日志目录：训练命令行向导在「实验名确定前」的引导日志落在这里
# （之后 reattach 到 <实验目录>/train_cli.log）。产物根目录缺省为项目根时，
# 实验目录即本目录/<实验名>。基于项目根、与启动 cwd 无关。
TRAIN_LOGS_ROOT = PROJECT_ROOT / "logs"

# ── ffmpeg（Windows 专用二进制，git 忽略）──
FFMPEG_EXE = ASSETS_ROOT / "ffmpeg" / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")

# ── 程序资源（png 随仓库跟踪）──
RESOURCES_DIR = ASSETS_ROOT / "resources"
ICON_IDLE_PATH = RESOURCES_DIR / "icon_idle.png"           # 红：停止输出
ICON_ACTIVE_PATH = RESOURCES_DIR / "icon_active.png"       # 绿：变声输出中
ICON_PASS_THROUGH_PATH = RESOURCES_DIR / "icon_passthrough.png"  # 蓝：原声直通中


def parse_sr(sr: str | int) -> int:
    """把 '40k'/'48000' 等统一成 Hz 整数。

    采样率解析的唯一入口：训练/推理各处都走这里，避免重复实现。
    """
    s = str(sr).strip().lower()
    if s.endswith("k"):
        return int(float(s[:-1]) * 1000)
    return int(float(s))


def train_config_path(sr: str | int | None = None) -> Path:
    """按采样率返回训练配置路径。

    显式给 sr 时**必须**命中对应配置：40k 请求落到 48k 文件会让 hop_length/betas
    等底参整体错配（频谱与波形错位，收敛劣化且无告警），故缺失直接 raise。
    sr 缺省（未指定）时取默认 48k 配置。
    """
    if sr is not None:
        parsed = parse_sr(sr)
        path = TRAIN_CONFIG_FILES.get(parsed)
        if path is None:
            raise FileNotFoundError(f"不支持的训练采样率: {parsed}（仅支持 40k/48k）")
        if not path.exists():
            raise FileNotFoundError(f"找不到训练配置: {path}")
        return path
    path = TRAIN_CONFIG_FILES[DEFAULT_TRAIN_SR]
    if not path.exists():
        raise FileNotFoundError(f"找不到训练配置: {path}")
    return path
