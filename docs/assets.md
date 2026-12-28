# 素材、权重与本地资源位置

找素材/权重/探针脚本时读本文。**存在性是易变快照**：下面带日期的核对只是历史参考，
需要时按「复核命令」现场重查，别拿旧结论当现状。存档参数值不进文档
（规矩见 [parameters.md](parameters.md)）。

## git 跟踪 vs 本地未跟踪

- `tools/` 只剩 `tools/pitch_map_demo.html`（音域映射演示页，git 跟踪）。实验脚本、
  探针结果、缓存与训练产物均已清除；需要时按下文的测量口径重写，别指望本地还有存档。
- 历史探针脚本（`probe_pitch.py` 等）已清理、**现在不存在**，需要时按
  [measurements.md](measurements.md) 的探针判据与测量口径重写。

## 权重布局与存盘精度

- HuBERT 三变体权重：`assets/hubert/{contentvec,chinese,ktum}/`。`available_hubert_variants()`
  返回 `('contentvec','chinese','ktum')`。变体白名单单源 `rvc.core.config.HUBERT_VARIANTS`，
  缺省变体 `HUBERT_DEFAULT = "contentvec"`。`contentvec` 由 `lengyue233/content-vec-best`
  转成项目 fp16 存盘格式，与旧的 `base` 权重逐张量相同；旧 `base` 目录与默认名已移除。
- **v2 特征取 `last_hidden_state`（第 12 层）**（`rvc/pipeline/features.py`），
  `final_proj` 不参与 v2 路径（上游 v1 用第 9 层 + final_proj）；层选择是上游设计。
- 合成器模型：`assets/models/` 根目录放常用导出（`songyue40k.pth` 等），
  `assets/models/{songyue,ktum,mix}/` 按来源分组。**现役用哪个以
  `assets/configs/save_state.json` 为准，文档不存值。**
- 上下文锚点 WAV：`assets/anchors/`（设备页锚点文件对话框默认起始目录，常量
  `rvc.runtime.paths.ANCHORS_DIR`；目录内大文件按 assets 规则 git 忽略）。
- AstraF0 权重：`assets/astraf0/astraf0.pt`（常量 `rvc.runtime.paths.ASTRAF0_PATH`，git 忽略）。
  代码在 `rvc/models/astraf0/`（MIT 许可，来自上游 `infer/astraf0/` 官方 0.1.0 wheel）。
  仅推理侧选择 `f0.method=astraf0` 时需要；训练侧固定 RMVPE。官方 0.1.0 权重约 4.2MB：
  `https://raw.githubusercontent.com/KdaiP/AstraF0/f1b4d62dc9e71cae825133b83aad1dfa58d81478/astraf0/astraf0.pt`
  （直连慢时可用 jsDelivr 镜像：
  `https://cdn.jsdelivr.net/gh/KdaiP/AstraF0@f1b4d62dc9e71cae825133b83aad1dfa58d81478/astraf0/astraf0.pt`）。
- **HuBERT 权重三变体都是 fp16 存盘**（原 `base` 与 `contentvec` 权重逐张量相同，
  已只保留 `contentvec`）。推理侧没有精度开关（`is_half` 已删除），
  模型加载后一律 `.half()`，所以 **fp32 存盘只是假的精度**：加载瞬间降下来，
  白占一倍磁盘和 `torch.load` 期间宿主内存。`chinese` 的 fp16 权重经张量级与
  端到端特征级两道逐位相等复核（与原 fp32 存盘等价）。
  - 判据：**任何"用 fp32 权重换精度"的想法在项目里都无效**——fp16 权重按 fp32 跑，
    读回的 dtype 虽是 float32，低 13 位全零占比 1.0000（fp16 值零填充），
    不存在真实 fp32 精度。
  - HuBERT 纯 torch 复刻 `rvc/models/hubert_replica.py`（模块命名对齐 transformers 故
    权重直装）：三变体 × fp16/fp32 与 transformers 逐位等价（max|Δ|=0），图捕获 replay
    一致。由此消除 `from transformers import HubertModel` 导入开销（2026-11-26 实测：
    约 160MB USS、数秒热启乃至 70s 冷启，连带 sklearn/torch._dynamo；
    `load_model` 热启 6.67s→2.69s。换机器需重测）。
    transformers 仍装在 venv 但推理/训练路径已不导入。锁在 `test_hubert_replica.py`、
    `test_half_precision_only.py`。
- **与训练侧 fp32 回退的关系**：`rvc/train/cli/envcheck.py` 在算力 < 7.0（P40/1080Ti）
  时把 `use_fp16` 置 False。**不要因为这个就删掉它**——合成器权重本来就是 fp32，
  `fp16_run=False` 对它确实提供真实 fp32 精度，那条路径不是死代码。本机
  （RTX 5060 Laptop，算力 12.0，2026-12 记录）恒走 fp16，不受影响；换机器现场确认算力。

## 外部素材存在性（2026-12-07 复核，仅供参考）

| 路径 | 状态 | 用途 |
|---|---|---|
| `E:\Download\audio\凤凰.wav` | 存在 | 素材（作探针前先现场实测其 F0 分布，确认落在当前模型可用音域内） |
| `E:\Download\audio\111.wav` | 存在 | A/B 素材（峰值 1.098，归一化口径见 [measurements.md](measurements.md)） |
| `E:\Download\audio\aaa.wav` | 存在 | 素材 |
| `E:\Download\audio\ah_sweep_step1.wav` | **已不存在** | 扫频素材，重做频响类测量要另找 |
| `E:\Download\环境音素材` | 存在 | 环境音（文件数现场 `ls` 取，不写死） |
| `E:\Download\ktum\KtUltraMorph.exe` | **已不存在** | 只用于训练 ktum HuBERT；权重已训练好入库（`assets/hubert/ktum/`，180MB），功能不受影响；重新训练该变体时才需找回 |

探针素材的选择与有效性判据见 [measurements.md](measurements.md)：先实测素材 F0 分布
确认在当前模型可用音域内，音域越界与发声方式两类案例分开测；具体素材位置以现场查找为准。

### 复核命令（需要时现场跑，别信上表旧状态）

```bash
git ls-files tools/                      # 跟踪的 tools 文件
for f in "/e/Download/audio/凤凰.wav" "/e/Download/audio/ah_sweep_step1.wav"; do
  [ -e "$f" ] && echo "EXIST $f" || echo "GONE $f"; done
ls assets/models/ assets/models/songyue/  # 权重布局
ls assets/astraf0/                        # AstraF0 权重本地放置位置
```

## 存档文件位置（值不进文档）

- `assets/configs/save_state.json`（顶层恒 `{gui}`）、`assets/configs/train_cli_defaults.json`
  （向导预填源），都在 gitignore。路径单源 `rvc.runtime.paths.STATE_FILE` /
  `TRAIN_CLI_DEFAULTS_FILE`。结构与规矩见 [parameters.md](parameters.md)、
  [training.md](training.md)。需要实际值时直接读文件。