# 训练模块契约

运行方式（向导入口、11 项参数、存档、产物根目录、Ctrl+C 语义）见根
[README](../README.md)；存档文件规矩见 [parameters.md](parameters.md)。
本文只记**改训练代码前必须知道的契约**。

## 流程与续跑

- 向导流程：环境体检 → 预处理（切片/滤波）→ F0/特征提取 → 训练 → 导出。
  按指纹/产物完整性跳过已完成阶段（切片指纹一致跳预处理，F0/特征齐全跳提取，
  检测到 checkpoint 自动续训）。**重新预处理会连同旧 checkpoint 一起清除**，
  在「配置确认」之前明确告警。
- 续跑判据 = 文件存在即跳过 ⇒ **所有中间产物必须原子写**。`atomic_write` 对
  `os.replace` 的 `PermissionError` 退避重试 5 次（`.pth`/`.pt` 常被杀软/索引器短暂
  占用），ENOSPC/EROFS 必须立刻抛；独占 tmp 防多 worker 并发写崩溃。
  锁在 `tests/test_atomic.py`。
- 特征器变体接线闭合：`step_feature` 写 `3_feature768/.variant` 标记，特征目录变体
  不匹配时**整目录重提并 WARN**，不会静默混用旧特征。变体必须与模型训练时一致，
  配错**不报错只是变差**（三变体同为 768 维）。
- checkpoint 目录名是 `4_checkpoints`，取路径一律 `checkpoints_dir()`，别手拼字符串。
- 音频扫描扩展名单源 `rvc/core/constants.py:AUDIO_EXTS`；项目不依赖
  libsndfile/soundfile，所有素材（含 wav）统一 ffmpeg 解码，体检因此无条件要求
  可用 ffmpeg，不存在「原生格式免 ffmpeg」放行分支。

## 数值契约（都被单测锁死，别再"修"）

- **GradScaler 初始倍率低置**：torch 默认 65536 对 fp16 上限 65504 没有余量，本模型
  梯度量级下前若干 batch 恒溢出、step 全被跳过——第一个 epoch 等于白跑。现默认
  `TRAIN_GRAD_SCALER_INIT_SCALE_DEFAULT = 2**8`（`RVC_TRAIN_INIT_SCALE` 可覆盖，
  `grad_scaler_init_scale()` 保证 ≥1），增长到稳态后倍率与默认初值出发一致 ⇒
  **不改变稳态数值行为，只省掉折半预热**。锁在 `TestGradScalerInitScale`。
- **`Detected call of lr_scheduler.step() before optimizer.step()` 警告 ≠ 顺序写错**：
  触发条件是"该优化器一次真 step 都没执行过"（`_opt_called` 只在未跳过时置位）。
  调用顺序本来就是 optimizer 在前、scheduler 在 epoch 末，勿动。
- **`last_epoch = start_epoch - 2` 是对的，别当 off-by-one 改**：构造时走 `_initial_step`，
  它原样保留优化器里的 lr，只有 `step()` 才乘 gamma，续训因此不会多衰减一次。
  锁在 `TestLrScheduleAcrossResume`。
- **上游 checkpoint 续训的三个前提**（每个错了都不报错，只是走偏）：
  1. 权重键名是 legacy `weight_g/weight_v`：torch 的 parametrization 自带映射，
     `strict=True` 直接装得上，不许改成 `strict=False` 掩盖缺失键；
  2. epoch 只认文件里的 `iteration`（`recorded_epoch()`）：上游文件名是
     global_step（`G_1560.pth` 里是 epoch 20），`if_latest` 模式固定写
     `G_2333333.pth`。按文件名排序会让续训永远停在那份外来文件上（每轮重跑同一
     epoch），向导也会把「总轮次必须大于已训轮次」顶到几百万轮；
  3. 参数注册顺序就是 optimizer state 的下标顺序：上游 768 子类 `del self.enc_p`
     再重建，编码器排到最后。本仓库按 `dec, enc_q, flow, emb_g, enc_p` 注册，
     顺序改错不会让权重装载失败，只会让 Adam 动量整体错位。
  总轮次 ≤ 已训轮次时 `setup()` 直接 raise（`ensure_epochs_left`），否则只会在
  `train()` 末尾看到「训练在首个 epoch 前已停止」。
- **`4_checkpoints` 里只认真正的训练 checkpoint**：文件里没有 `optimizer` 状态时
  `load_checkpoint` 直接 raise，不会把动量清零、lr 从头算地"接着训"（官方底模
  `f0G40k.pth`、导出模型都属于这类，它们只有权重）。从底模开始训走「预训练底模」
  选项。以上锁在 `tests/test_train_resume.py`。
- **GradScaler 状态进 checkpoint**：save/load 都带可选 `scaler` 参数；`setup()` 里
  scaler 必须在恢复逻辑**之前**创建；旧格式缺 `scaler` 键走默认值不 KeyError。
  锁在 `TestGradScalerStateSurvivesResume`。测往返必须用 `enabled=True` 的 scaler
  （禁用态 `state_dict()` 恒空，拿它测等于什么都没测）。
- **离散 pitch bin 划分与上游逐值一致**：上游用 mel 公式版 `f0_mel_min/max`（不是
  网传硬编码 1127/1998 常数），钳制、UV 落 1 也都等价；对照测试用独立重写的上游公式
  跑 1200 频点逐值比对（`tests/test_pitch_map.py::TestCoarseF0MatchesUpstream`）。
  bin 错位不会明显跑调，只会让 `enc_p` 收到训练时没见过的条件 ⇒ 咬字/音色发闷、
  极难归因。
- **F0 后处理两侧同规则：清音帧不插值，两个产物取自同一条轨道**。
  训练侧 `train/extract_f0.py` 与推理侧 `postprocess_f0` 走同一条链路：
  - `2b-f0nsf`（连续，喂 `SineGen`）：清音帧保持 0，`SineGen` 据此切到噪声激励；
  - `2a_f0`（离散，喂 `enc_p`）：同一轨道离散化，清音帧落 bin 1；
  - 推理侧 formant 非零时按上游把映射后 F0 除以 `factor`（等价
    `key - formant_shift`），并让连续 pitchf 乘 `return_length2 / return_length`；
    `return_length2 = ceil(return_length * factor)` 并在模型率域按 `upp_res`
    重采样（链路细节见 [realtime-pipeline.md](realtime-pipeline.md)）。
  上游 `np.interp` 清音插值在 2.5s 滚动窗下会把上一音高平铺到整段悄悄话，
  本项目**刻意不做**（历史测量见 [measurements.md](measurements.md)）。
  改口径必须同步 `F0_PIPELINE_VERSION`（当前 7），旧 npy 会整体重算。
- **训练侧 mel/损失口径必须与上游逐字一致**：`train/mel_processing.py` 的 STFT
  epsilon 用 `2e-7`、log 下限 `2e-6`（上游常数），mel 基用 **librosa 默认的 Slaney
  刻度**（`mel_filter_bank(htk=False)`）；生成音频的 mel 在 **关闭 autocast** 下
  用 fp32 算完再落 half（上游 `y_hat_mel` 就是这么算的，fp16 matmul 会多一层舍入）。
  这三处都只影响损失，不影响推理——但微调上游模型时损失口径错了，等于换了目标函数。
  注意与 RMVPE 刻意不同：RMVPE 官方权重按 `htk=True`（HTK 刻度）训练，别"顺手统一"。
- **模型配置与上游导出一致**：`build_model_config(40000, …)` 产出的 18 项列表与
  `assets/models/*.pth` 的 `config` 逐项相等（已对照验证），改配置字段会直接改变
  权重结构、使旧模型不可加载。
- **固定噪声场 `state.noise_z`**：形状不符当场报错（契约见
  [realtime-pipeline.md](realtime-pipeline.md)），锁在 `tests/test_noise_z_shape.py`。
- **`SineGen.forward` 用 `not torch.is_grad_enabled()` 而非无条件 `inference_mode()`**：
  否则 fp32 直接抛、fp16 被 autocast 掩盖成静默断链。锁在 `TestSineGenStaysTrainable`。
- **weight_norm 两套键名**：加载侧有 `ParametrizationList` 兼容层，旧键直接认，
  **别手写键名改写、更别拿键名比对判断"权重没加载"**（判权重落地要比**值**或看
  `missing_keys`/`unexpected_keys`）。需要改写的是**两份字典互比**的场合：
  `merge_models` 先 `to_parametrized()`、输出 `to_legacy()`；`export_model` 统一用
  legacy 命名落盘。
- **推理侧没有精度开关**：`is_half` 已从整条推理链路删除（`EngineState`/会话/加载器/
  特征/合成/runner 都不再收它），模型加载即 `.half()`。训练侧 `fp16_run` 是另一回事：
  指「这次训练是否启用混合精度」，合成器权重本来 fp32。合成器构造函数只接受架构参数，
  不吸收精度开关。
- **训练侧 fp32 回退不是死代码**：`rvc/train/cli/envcheck.py` 在算力 < 7.0
  （P40/1080Ti）时把 `use_fp16` 置 False，对 fp32 合成器权重提供真实 fp32 精度，
  **别删**。同一开关也下发给 RMVPE/HuBERT 特征提取器——那里是为**速度**（Pascal 的
  fp16 算力只有 1:64，fp32 更快），不是精度：fp16 权重升 fp32 不增精度，见
  [assets.md](assets.md)。

## 平台与进程

- worker > 0 必须显式 `multiprocessing_context="spawn"`（Linux 默认 fork 会让 worker
  继承半初始化 CUDA 上下文；**这个坑 Windows 上永远看不出来**）。锁在
  `test_workers_always_use_spawn`，`RVC_TRAIN_WORKERS=0` 分支有字典全等断言。
- DataLoader 选项统一出自 `trainer.py::training_dataloader_options`：
  `RVC_TRAIN_WORKERS`（默认见 `constants.py`）、`RVC_TRAIN_CACHE_MB`（进程总预算按
  worker 均分，0 关缓存）、`RVC_TRAIN_PREFETCH`；`persistent_workers` + `cleanup()`
  显式关 worker（否则 Windows 进程被 worker 持有）。
- 所有子进程 spawn 带 `CREATE_NO_WINDOW` + `stdin=DEVNULL`（否则 GUI 拉训练闪黑框）；
  两个入口的 `if __name__ == "__main__"` 守卫是 Windows spawn 必需，别删。
- Linux 无需改动的几处：`CREATE_NO_WINDOW` 非 Windows 恒 0；ffmpeg 第三级查找有意仅
  Windows（见 [conventions.md](conventions.md)）；内存探测有 `os.sysconf` 分支；
  设备枚举跨平台。GUI `recycle_file` 非 Windows 抛 `NotImplementedError`
  （不在训练范围）。
- 数据集 `NamedTuple` 钉页、分桶尾批、三级缓存的设计理由见
  [architecture.md](architecture.md)。

## 训练是 GPU-bound，数据管道参数不是杠杆

真实 `Trainer.setup()` 实测（玩具数据集口径，换机器/模型先重测）：取数占单步的
**远低于 1%**。据此：

- 调 `num_workers` / `prefetch_factor` / 样本缓存对速度收益甚微；速度杠杆在
  batch / 精度 / segment 长度 / 模型本身（都影响训练质量，不属于"优化"）。
- worker 数真正影响的是**内存**（Windows 上每个 spawn worker 重新 import 全部模块，
  数百 MB）。`workers=0` 已验证可正常训练。**默认值不动**：测量用的是玩具数据集，
  按它调默认属于过拟合；要省内存自己设 `RVC_TRAIN_WORKERS`。

## 协作口径（用户裁定）

- **训练在哪跑 = 每轮现场问**：本机显存小（2026-11 记录为 8GB、batch 上限 4，
  换机器先现场确认），云端慢但解放本机。
- 素材按**截取**用（"不需要全部用上，分别截取就行"）。
- 试听交付 = 走**生产离线链路** + 用户存档参数渲染指定文件到桌面，**不是 loss 数字**。
- **端到端验证脚本没有存档**：验训练按本节口径重建最小链路（合成素材 → 预处理 →
  F0 → 特征 → filelist → 2 epoch → 导出 → 续训）。单测覆盖不到"必崩缺陷"那一层
  （见 [testing.md](testing.md)）。