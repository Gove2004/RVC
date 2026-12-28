# 架构与分层规则

## 八层单向依赖（硬约束）

数字 = `tests/test_layering.py` 的 `RANKS`，依赖只准指向**严格更小**的 rank；
同一 rank 内的包是**兄弟**（互不依赖，也不许互相依赖）：

```
rank 6   gui/                          # 推理 GUI（gui 内部子包互引不受 RANKS 约束）
rank 5   rvc/streaming   rvc/train     # 引擎门面 / 训练管线（cli/ 并入 rvc.train）
rank 4   rvc/pipeline                  # 推理管线
rank 3   rvc/models                    # 网络模型（HuBERT / 合成器 / RMVPE / AstraF0）
rank 2   rvc/dsp   rvc/nn   rvc/io     # 纯信号处理 / 通用网络组件 / 音频 IO
rank 1   rvc/runtime                   # 设备 / CUDA Graph / 路径 / 通用 LRU
rank 0   rvc/core                      # 配置 / 常量 / 异常（最底层，无内部依赖）
```

- `rvc/` 不依赖 `gui/`，可作为库独立使用。
- **rank 2 三个包并列**：`dsp`（纯信号处理）、`nn`（通用网络组件）、`io`（音频 IO）
  互不依赖。`rvc/models` 同时依赖 `dsp` 与 `nn`——两者都在它下面，不是上下级关系。
- `rvc/train/cli/` 在守卫里按二级目录粒度并入 `rvc.train`（rank 5，`RANKS` 无独立条目）：
  它直取 `rvc.core` / `rvc.io` / `rvc.runtime` 均为合法向下依赖，与 `gui/` 互不依赖。
- **新包必须登记进 `RANKS`**，否则守卫测试失败。
- 守卫机制与已知盲区见 [testing.md](testing.md)。

## 分层推论（踩过）

- **参数 dataclass 只能活在 `rvc/core/config.py`**：`rvc.core` 不得 import `rvc.dsp`，
  所以 DSP 需要参数时反向 `from rvc.core.config import XxxParams`。这也正是参数能被
  `PARAM_GROUPS` 序列化/拷贝自动带上的唯一位置（机制见 [parameters.md](parameters.md)）。
- **view 层独占 widget**（window / lifecycle / tabs）；controller 层零 widget，
  只经窄协议通信（见 [gui.md](gui.md)）。
- **GUI 启动路径不 import torch**：`import gui.view.window` 不拉 torch，窗口秒开；
  别往 gui/controller 的模块顶层加会 import torch 的东西（cache/graph/engine 一律惰性）。
  torch、上次模型与推理图由后台线程预热/预暖，完成前禁用变声档（见
  [realtime-pipeline.md](realtime-pipeline.md)）。

## 目录职责

| 目录 | 职责 |
|---|---|
| `rvc/core/` | `config.py`（InferenceParams/OfflineParams/TrainConfig 等 dataclass）、`constants.py`（采样率、F0 阈值、训练预处理默认值等跨层常量，单源）、`errors.py` |
| `rvc/runtime/` | `device.py`（设备管理：CUDA 必需、无 CPU 回退）、`graph.py`（CUDA Graph 捕获/重放、图签名、LRU）、`lru.py`（通用 LRU，淘汰回交调用方回收）、`paths.py`（路径单源） |
| `rvc/dsp/` | `sola.py`（SOLA 时长对齐拼接）、`rms.py`（RMS 音量混合）、`mel.py`（mel 频谱，numpy）、`hz_midi.py`（Hz↔MIDI，torch/numpy 双后端）——纯函数、无 IO 与模型依赖 |
| `rvc/io/` | `audio_file.py`（ffmpeg 解码加载，`ffmpeg_exe` 显式传参；`locate_ffmpeg` 查找链单源）、`wav_file.py`（WAV 读写/元信息）、`devices.py`（音频设备查询）、`atomic.py`（原子写 + 坏 JSON 备份回退，全仓单源） |
| `rvc/models/` | `synthesizer.py`（v2 合成器：HuBERT 768 + NSF）、`synthesizer_{encoder,decoder,flow}.py`、`hubert.py`（特征器加载入口）、`hubert_replica.py`（纯 torch HuBERT 复刻，不依赖 transformers）、`rmvpe/`、`astraf0/`（AstraF0 纯 torch 推理，MIT 许可，权重从外部加载） |
| `rvc/nn/` | `attentions.py`/`modules.py`/`discriminator.py`（原版拷贝）、`vits_blocks.py`（VITS 通用数值块） |
| `rvc/pipeline/` | `pipeline.py`（管线主体）、`state.py`（引擎状态，含两类按内容滚动的确定性噪声场）、`context.py`、`features.py`（HuBERT 特征）、`synthesis.py`（合成器调用/formant 重采样）、`sessions.py`、`cache.py`、`loader.py` |
| `rvc/pipeline/pitch/` | `extractor.py`（F0 提取器抽象层，RMVPE/FCPE/AstraF0）、`postprocess.py`（音域映射/归一化；torch 与 numpy 共用**一份**数学实现，后端差异经 `_Ops` 注入） |
| `rvc/streaming/` | `engine.py`（`VoiceEngine` 门面，实时/离线共用）、`runner.py`（推理循环五阶段）、`stream.py`（音频流）、`output.py`（主输出 + 副输出块队列 `Out2Queue`）、`effects.py`（RMS 响度混合 / SOLA）、`passthrough.py`（原声直通，不经模型）、`offline.py`（离线读/pad 切块/写，纯步骤可单测）、`buffers.py`（缓冲几何单源）、`anchor.py`（上下文锚点 WAV 提取：稳定 16k 片段，时长 0.5–2.5s 可选、默认 2.0s） |
| `rvc/train/` | `trainer.py`、`preprocess.py`、`extract_f0.py`/`extract_feature.py`、`checkpoint.py`、`losses.py`、`dataset.py`（三级缓存 + 分桶采样 + collate）、`mel_processing.py`、`atomic_save.py` |
| `rvc/train/cli/` | `run.py`（编排）、`envcheck.py`（体检）、`wizard.py`、`defaults.py`（存档）、`steps.py`、`logger.py`、`prompts.py` |
| `gui/` | `view/`（window.py 装配、lifecycle.py 生命周期、host_impl.py 契约实现、tabs/ 五页签：设备/音色/参数/工具/详情）、`controller/`（引擎/设备目录/离线转换/模型工具/回收站）、`state/`（参数绑定）、`configs/`、`styles/` |
| `tests/` | stdlib unittest，见 [testing.md](testing.md) |
| `tools/` | 离线调试小工具，不参与构建、不被任何代码 import；跟踪状态见 [assets.md](assets.md) |

## 关键设计契约（跨模块）

- **CUDA Graph：张量走参数、标量走闭包**——捕获/回放要求张量地址静态；标量
  （`skip_head` 等）若作为参数传入会用外部变量地址而非静态地址，导致声音沙哑/失真。
  闭包标量必须进 `graph_key`（详见 [realtime-pipeline.md](realtime-pipeline.md)）。
- **`default_inference_cache` 保持全局单例**：实时/离线共用一份图缓存是有意设计，
  改成实例归属会失去跨管线复用。
- **模型缓存的回收点在「淘汰」，不在「加载」**：命中缓存拿到的就是上次那个对象，
  它的图仍然有效；在加载侧 purge 等于每次切回旧模型都重捕获。`LRUCache.set` 把被
  淘汰值回报调用方，由 `InferenceCache` 显式回收（模型清图、提取器 `release()`）。
  缓存 key 含 `(device, pth_path, (mtime_ns, size))`：同名 pth 被覆盖后
  必须重新加载，否则「换了模型但声音没变」是无声故障。
- **`load_model` 刻意不清 F0 提取器的 CUDA Graph**：F0 提取器与 pth 无关，图跨重启
  复用安全；换 F0 方法走 `switch_f0_method→release` 自清，换模型走淘汰侧回收，
  几何/形状变化经签名重捕获（阈值走图输入张量，不触发重捕获）。
- **训练数据集用 `NamedTuple` 而非 dataclass**：DataLoader 的 `pin_memory=True` 只对
  namedtuple 逐元素重建并钉页（torch 内部按 `_fields` 识别）；dataclass 被原样返回，
  钉页**静默失效**，`non_blocking` 拷贝语义随之漂移。
- **训练分桶采样不丢桶尾**：语料量不是 `batch_size` 整数倍时，按
  `range(0, len - len % bs, bs)` 切会把桶尾样本每轮静默跳过；正确做法是各桶尾部合并成
  尾批，`__len__` 与批次数严格相等（`ceil(total/bs)`）。
- **样本读盘三级缓存**：ffmpeg 解码 → `wav.npy`；STFT → `.spec.pt`；每轮重复读取 →
  进程内按字节预算的样本 LRU（总预算按 worker 均分，`RVC_TRAIN_CACHE_MB=0` 关闭）。
- **魔法数具名化但值一律不变**（`>128`/`>=64`/预热 10）：提升可读性不改数值行为；
  `crossfade_time` 是 dataclass 字段默认值而非算法常数，故不具名化。