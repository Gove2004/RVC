"""训练命令行向导主流程。

用法:
    python app.py --train [数据集目录]
    python -m rvc.train.cli [数据集目录]

Windows 与 Linux 同一套流程：环境体检 → 素材检查 → 参数向导 → 预处理 →
F0 → HuBERT 特征 → 训练 → 汇总。逐步跳过已完成的阶段（manifest 指纹 / 特征完整性）。
"""
import os
import sys
import warnings

from rvc.core.config import HUBERT_DEFAULT
from rvc.runtime.paths import PROJECT_ROOT, TRAIN_LOGS_ROOT

from rvc.train.cli import (
    EXIT_ENV,
    EXIT_OK,
    EXIT_RUNTIME,
    LOG_NAME,
    Cancelled,
    EnvFatal,
)
from rvc.train.cli.envcheck import (
    _probe_assets,
    _probe_ffmpeg,
    _probe_gpu,
    _probe_packages,
    _probe_platform,
)
from rvc.train.cli.logger import TrainLogger
from rvc.train.cli.prompts import human_size, ask_yes
from rvc.train.cli.steps import (
    STOP,
    _features_ready,
    _install_signal_handlers,
    _variant_matches,
    step_f0,
    step_feature,
    step_preprocess,
    step_train,
)
from rvc.train.cli.wizard import print_summary, run_wizard


def _collect_environment(log: TrainLogger):
    """第 1、2 步：环境检查与预训练模型检查；依赖缺失返回 None。"""
    log.section("第 1 步 / 环境检查")
    _probe_platform(log)
    if _probe_packages(log):
        return None
    device, fp16, vram_gb = _probe_gpu(log)
    ffmpeg_exe = _probe_ffmpeg(log)
    log.log(f"最终设备    : device={device}  fp16={fp16}")
    log.section("第 2 步 / 预训练模型检查")
    _probe_assets(log)
    return device, fp16, vram_gb, ffmpeg_exe


def _run_training_steps(log: TrainLogger, cfg: dict, reason: str) -> None:
    """按预处理 → 特征 → 训练顺序执行各阶段（STOP 置位后跳过后续阶段）。"""
    exp_dir = cfg["exp_dir"]
    _install_signal_handlers(log)
    exp_dir.mkdir(parents=True, exist_ok=True)

    if reason:
        log.log(f"需要重新预处理：{reason}")
        step_preprocess(log, cfg)
    else:
        log.log(f"切片与素材一致，跳过预处理（要重建请删 {exp_dir / 'manifest.json'}）")

    if not STOP.requested:
        hubert = cfg.get("hubert", HUBERT_DEFAULT)
        if _features_ready(exp_dir, hubert):
            log.log("F0 与 HuBERT 特征已完整，跳过提取")
        else:
            # 特征目录存在但变体不符（或无记录）→ 整目录删除重提。
            # 不删的话 extract 会跳过已存在文件，新旧特征静默混用。
            # （_features_ready 为 False 的原因无从区分，故这里再判一次变体）
            feat_dir = exp_dir / "3_feature768"
            if feat_dir.is_dir() and not _variant_matches(exp_dir, hubert):
                import shutil

                shutil.rmtree(feat_dir)
                log.log(f"3_feature768 由其他特征器提取（或无记录），与本次选择的 {hubert} 不符 → 已删除，将重新提取", "WARN")
            step_f0(log, cfg)
            if not STOP.requested:
                step_feature(log, cfg)

    if not STOP.requested:
        step_train(log, cfg)


def _log_artifacts(log: TrainLogger, cfg: dict, exp_dir) -> None:
    """打印总耗时、导出模型与日志路径。"""
    log.section("全部完成")
    log.log(f"总耗时      : {log.elapsed()}")
    models = sorted(cfg["model_dir"].glob("*.pth")) if cfg["model_dir"].is_dir() else []
    if models:
        log.log(f"导出模型目录: {cfg['model_dir']}")
        for path in models:
            log.log(f"  · {path.name}  {human_size(path.stat().st_size)}")
    log.log(f"checkpoint  : {exp_dir / '4_checkpoints'}")
    log.log(f"训练日志    : {exp_dir / 'train.log'}")
    log.log(f"向导日志    : {log.log_file}")


def main(argv: list[str] | None = None) -> int:
    """argv: 传给向导的参数（第一个非选项参数视为数据集路径）。

    None 时取 sys.argv[1:]（`python -m rvc.train.cli` 路径）。
    """
    args = list(sys.argv[1:] if argv is None else argv)

    # 项目内存在以 cwd 为基准的相对引用，入口统一基准目录（进程级副作用，CLI 入口可接受）
    os.chdir(PROJECT_ROOT)

    # fp16 的 GradScaler 在预热期会跳过 optimizer.step()（初始 scale 65536 对 fp16
    # 上限 65504 没有余量，逐 batch 折半直到梯度装得下），而 torch 只在真正 step 过
    # 之后才置 optimizer._opt_called，于是首个 scheduler.step() 会报一次「先于
    # optimizer.step」。这是动态标定的正常现象，不是用法错误，只在脚本侧静音
    warnings.filterwarnings("ignore", message=r".*lr_scheduler\.step\(\).*")
    argv_dir = next((arg for arg in args if not arg.startswith("-")), "")

    log = TrainLogger()
    try:
        log.attach(TRAIN_LOGS_ROOT / LOG_NAME)
        log.section("RVC 训练向导")

        env = _collect_environment(log)
        if env is None:
            return EXIT_ENV
        device, fp16, vram_gb, ffmpeg_exe = env
        cfg = run_wizard(log, device, fp16, vram_gb, argv_dir, ffmpeg_exe=ffmpeg_exe)

        # 预处理指纹核对放在「配置确认」之前：重新预处理会连同 checkpoint 一起清掉，
        # 若等到确认完才发现要重跑，摘要里的「从 epoch N 续训」就是假的
        from rvc.train.preprocess import manifest_diff_reason

        exp_dir = cfg["exp_dir"]
        reason = manifest_diff_reason(exp_dir, cfg["input_dir"], cfg["sr_hz"], cfg["per"])
        if reason and cfg["ckpt_epoch"]:
            log.log(f"预处理需要重跑（{reason}）→ 已有 checkpoint（epoch {cfg['ckpt_epoch']}）"
                    "会被一并清除，将从第 1 轮重新训练", "WARN")
            cfg["ckpt_epoch"] = 0
        print_summary(log, cfg)

        if not ask_yes("开始训练？（训练中 Ctrl+C = 本轮跑完保存后退出）", default=True):
            log.log("已取消，未开始训练", "WARN")
            return EXIT_OK

        _run_training_steps(log, cfg, reason)
        _log_artifacts(log, cfg, exp_dir)
        return EXIT_OK

    except Cancelled:
        log.log("已取消", "WARN")
        return EXIT_OK
    except EnvFatal as exc:
        for line in str(exc).splitlines():
            log.log(line, "ERROR")
        log.log("环境检查未通过，已中止（不会开始训练）", "ERROR")
        return EXIT_ENV
    except KeyboardInterrupt:
        log.log("已中断", "WARN")
        return EXIT_RUNTIME
    except Exception as exc:
        log.log(f"运行出错: {type(exc).__name__}: {exc}", "ERROR")
        import traceback

        for line in traceback.format_exc().splitlines():
            log.log(line, "ERROR")
        log.log("常见问题：显存不足（OOM）请调小 batch size；素材格式问题请确认 ffmpeg 已装", "ERROR")
        return EXIT_RUNTIME
    finally:
        log.close()
