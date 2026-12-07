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
  占用），ENOSPC/EROFS 必须立刻抛；独占 tmp 防多 worker 并发写崩溃（5ba2b39）。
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
- **`last_epoch = start_epoch - 2` 是对的，别当 off-by-one 改**：`ExponentialLR` 在
  `last_epoch >= 0` 走 closed-form 重算而非累乘，续训不会多衰减一次。
  锁在 `TestLrScheduleAcrossResume`。
- **GradScaler 状态进 checkpoint**：save/load 都带可选 `scaler` 参数；`setup()` 里
  scaler 必须在恢复逻辑**之前**创建；旧格式缺 `scaler` 键走默认值不 KeyError。
  锁在 `TestGradScalerStateSurvivesResume`。测往返必须用 `enabled=True` 的 scaler
  （禁用态 `state_dict()` 恒空，拿它测等于什么都没测）。
- **离散 pitch bin 划分与上游逐值一致**：上游用 mel 公式版 `f0_mel_min/max`（不是
  网传硬编码 1127/1998 常数），钳制、UV 落 1 也都等价；对照测试用独立重写的上游公式
  跑 1200 频点逐值比对（`tests/test_pitch_map.py::TestCoarseF0MatchesUpstream`）。
  bin 错位不会明显跑调，只会让 `enc_p` 收到训练时没见过的条件 ⇒ 咬字/音色发闷、
  极难归因。
- **两侧 F0 后处理不对称（现存事实，改前必须一起动）**：训练侧
  `train/extract_f0.py` 只做 `normalize_f0_to_coarse(raw_f0)`，**不施加音域映射、
  也不做中值滤波**；推理侧走 `pipeline/pitch/extractor.py:postprocess_f0`
  （音域映射 → 因果中值滤波 → 离散化）。其中音域映射是推理侧的用户功能（有意），
  中值滤波是推理侧独有的估计器平滑。两者产出的取值仍在训练见过的值域内（中值取自
  相邻观测），所以不是分布外输入，但这属于**估计器后处理只在单侧生效**的口径不一致：
  将来若判定中值滤波是估计器的一部分，必须同时加进训练侧提取并给已提取目录做版本
  标记（否则旧 F0 产物会被静默复用，形成新旧混训）。
- **固定噪声场 `state.noise_z`**：形状不匹配静默退回 `randn_like`（契约见
  [realtime-pipeline.md](realtime-pipeline.md)），锁在 `tests/test_noise_z_shape.py`。
- **`SineGen.forward` 用 `not torch.is_grad_enabled()` 而非无条件 `inference_mode()`**：
  否则 fp32 直接抛、fp16 被 autocast 掩盖成静默断链。锁在 `TestSineGenStaysTrainable`。
- **weight_norm 两套键名**：加载侧有 `ParametrizationList` 兼容层，旧键直接认，
  **别手写键名改写、更别拿键名比对判断"权重没加载"**（曾据此误判"解码器全是随机
  初始化"并写进文档——判权重落地要比**值**或看 `missing_keys`/`unexpected_keys`，
  输出类结论要 A/B 音频兜底）。需要改写的是**两份字典互比**的场合：`merge_models`
  先 `to_parametrized()`、输出 `to_legacy()`；`export_model` 统一旧版命名。
- **`is_half` 语义两侧不同**：推理侧 `runtime/device.py` 硬编码 True（真的 `.half()`）；
  训练侧 `fp16_run` 指「这次训练是否启用混合精度」，合成器权重本来 fp32。
  训练器**不传 is_half**（合成器基类 `**kwargs` 会吸收它），别照抄推理侧
  「传 is_half + 构造后显式 .half()」的成对契约。
- **训练侧 fp32 回退不是死代码**：`rvc/train/cli/envcheck.py` 在算力 < 7.0
  （P40/1080Ti）时把 `use_fp16` 置 False，对 fp32 合成器权重提供真实 fp32 精度，
  **别删**。HuBERT 权重 fp16 存盘的判据见 [assets.md](assets.md)。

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