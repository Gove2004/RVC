# RVC — 实时变声工具

基于 RVC (Retrieval-based Voice Conversion) 重写的实时变声工具，支持实时推理、离线转换与模型训练。
推理走 GUI，训练走命令行向导；核心引擎 `rvc/` 无 GUI 依赖，可独立作库使用。

- **实时变声**：麦克风输入实时转换输出，延迟实时显示（含驱动层补偿，换输出设备需重新标定）。
  运行中修改需重启生效的参数（设备/驱动/采样率/模型/特征器/共振/缓冲）或启动离线转换/监听时，
  自动暂停实时而不弹窗，新值下次点「变声」生效；热生效参数（音域映射/F0 阈值/rms_mix/f0.method）继续实时生效。
- **F0 三后端**：RMVPE（默认，更准）、FCPE（更快）与 AstraF0（上游统一算法，非局部感受野）可切换——音质 vs 延迟的取舍。
- **上下文锚点**：设备页可选一段 WAV 与时长（0.5/1.0/1.5/2.0/2.5 秒，默认 2.0 秒），启动时提取稳定片段常驻 16k 窗最旧端，
  缓解连续重复语音把窗口填满后的 HuBERT 特征退化；只改上下文，不改推理/重采样/SOLA 链路。
- **快速启动**：惰性导入，窗口秒开；torch、上次模型与推理图由后台线程预热/预暖，
  完成前「变声」按钮禁用（显示「载入」）、底部状态行同步显示「引擎预热中...」，
  预热完成后才回到「就绪」，点击即可秒开。
- **CUDA Graph 加速**：HuBERT / F0 / 合成器全链路图捕获，开流前静音预热完成。
- **离线推理**：音频文件流式转换，复用实时全链路，显存封顶不随音频变长。
- **模型训练**：命令行向导（环境体检 → 预处理 → F0/特征提取 → 训练 → 导出），支持 40k/48k、断点续训、按指纹跳过已完成阶段，Windows / Linux 同一套流程。
- **模型工具**：工具页的模型融合（A+B 按比例合并）与详情页的权重信息查看。
- **音域映射**：半音尺度线性映射；低于 `src_min` 的正帧钳制到 `src_min`（输出
  `dst_min`），高端越界帧走上尾指数饱和——输出恒不越界，高端不会钳成单音，也不会
  折八度跑调。
- **双输出**：主输出 + 可选副输出（虚拟音频设备）；系统托盘（关闭窗口最小化，变声不中断）。

> 详细契约、实测方法与数据、素材/权重位置全部在 **[docs/](docs/README.md)**。
> 本 README 只是仓库入口；改代码前请先读 docs 对应文件。

## 项目结构

| 路径 | 内容 |
|---|---|
| `rvc/` | 核心引擎（无 GUI 依赖）：实时流处理、模型与推理、IO、DSP、训练 |
| `gui/` | PySide6 推理界面：视图装配、控制器、参数绑定与状态展示 |
| `tests/` | stdlib unittest 测试与静态质量门守卫 |
| `docs/` | 契约、实测方法与维护知识库，入口见 [docs/README.md](docs/README.md) |
| `assets/` | 模型权重、上下文锚点、预训练底模与运行配置（本地资源说明见 [docs/assets.md](docs/assets.md)） |

## 系统要求

- **推理 GUI**：Windows 10/11（回收站 Shell API 与 WASAPI 虚拟声卡用法限定；托盘是纯 Qt）。
- **训练向导**：Windows / Linux 通用。
- **NVIDIA GPU**（CUDA）：推理端无 GPU 时启动即报中文错误，**无 CPU 回退**（刻意行为）。
- **Python 3.13**（开发验证环境 3.13.7 + torch 2.11.0+cu128；仓库不强制解释器版本，更低版本未经实测）。
- **ffmpeg**：定位链 `RVC_FFMPEG` → 系统 PATH → 项目内 `assets/ffmpeg/ffmpeg.exe`（第三级仅 Windows）。

## 安装

```bash
git clone <repo-url>
cd RVC
python -m venv .venv
# torch 必须先按 CUDA 12.8 索引装：PyPI 默认 wheel 是 CPU 版（详见 requirements.txt 顶部）
.venv\Scripts\pip.exe install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\pip.exe install -r requirements.txt
# 校验：应输出 12.8，若为 None 说明装成了 CPU 版
.venv\Scripts\python.exe -c "import torch; print(torch.version.cuda)"
```

训练所需预训练权重（放 `assets/` 对应目录）：

- `assets/rmvpe/rmvpe.pt` — RMVPE F0 提取器（训练侧固定使用；推理侧可选）
- `assets/astraf0/astraf0.pt` — AstraF0 F0 提取器（推理侧选用 AstraF0 档时需要；官方 0.1.0 权重下载地址见 [docs/assets.md](docs/assets.md)）
- `assets/hubert/{contentvec,chinese,ktum}/` — HuBERT 特征器（装哪个用哪个；体检要求至少一个变体完整）
- `assets/pretrained/f0G48k.pth` / `f0D48k.pth` — 预训练底模（可选，加速收敛）

权重位置、存盘精度与本地未跟踪资源见 [docs/assets.md](docs/assets.md)。

## 运行

```bash
.venv\Scripts\python.exe app.py --infer        # 推理 GUI
```

或使用启动脚本：`start-infer.bat`（推理）、`start-train.bat`（Windows 训练）、`start-train.sh`（Linux/macOS 训练）。

实时链路数据流、缓冲几何恒等式、热路径硬约束与 CUDA Graph 契约见
[docs/realtime-pipeline.md](docs/realtime-pipeline.md)；GUI 交互契约见 [docs/gui.md](docs/gui.md)；
参数体系与持久化见 [docs/parameters.md](docs/parameters.md)。

## 训练

```bash
.venv\Scripts\python.exe app.py --train            # Windows，数据集路径可作第一个参数
.venv\Scripts\python.exe app.py --train D:\my_dataset
./start-train.sh                                   # Linux / macOS
# 等价于: python -m rvc.train.cli [数据集目录]
```

交互式向导依次询问参数（回车 = 默认值），自动跳过已完成阶段、检测到 checkpoint 则续训。
本次答案写进 `assets/configs/train_cli_defaults.json` 作为下次默认（删掉即恢复内置默认）。
产物根目录按平台自适应（云实例 `/root/autodl-tmp`，否则项目根；`RVC_OUT_ROOT` 可覆盖）；
实验目录 `<根>/logs/<实验名>`，导出模型 `<根>/models/<实验名>`。训练中 Ctrl+C = 本轮跑完保存后退出。

训练数值契约、平台/进程约束、存档变体规矩与 GPU-bound 结论见 [docs/training.md](docs/training.md)。

## 测试

```bash
.venv\Scripts\python.exe -m unittest discover -s tests
# 单文件 / 单例
.venv\Scripts\python.exe -m unittest tests.test_xxx
.venv\Scripts\python.exe -m unittest tests.test_xxx.TestClass.test_method
```

stdlib unittest（不用 pytest），无需 GPU；本地存在 `assets/astraf0/astraf0.pt` 时
`test_astraf0.py` 会额外跑真实模型用例（缺失自动跳过）。覆盖纯函数与数值契约、WAV/ffmpeg
元信息解析、设备直通校验、训练向导流程，以及八层依赖与未绑定全局名等静态质量门。
用例总数不写死，现场取：
`.venv/Scripts/python.exe -c "import unittest; print(unittest.defaultTestLoader.discover('tests').countTestCases())"`。
质量门守卫、契约测试索引、覆盖边界与环境性失败签名见 [docs/testing.md](docs/testing.md)。

## 文档入口

**[docs/README.md](docs/README.md)** 是面向 AI 的唯一长期知识库总目录与阅读顺序。按需查：

| 文件 | 内容 |
|---|---|
| [conventions.md](docs/conventions.md) | 开发约定、git 安全、协作偏好、环境命令、本机坑 |
| [architecture.md](docs/architecture.md) | 八层单向依赖、目录职责、跨模块契约 |
| [realtime-pipeline.md](docs/realtime-pipeline.md) | 实时数据流、缓冲几何、热路径约束、CUDA Graph 契约 |
| [parameters.md](docs/parameters.md) | 参数分组、持久化、热生效 vs 重启生效 |
| [gui.md](docs/gui.md) | GUI 结构、三档状态机、错误路径、Qt 坑 |
| [training.md](docs/training.md) | 训练数值契约、平台/进程、GPU-bound |
| [testing.md](docs/testing.md) | 测试运行、质量门守卫、契约测试索引、覆盖边界 |
| [measurements.md](docs/measurements.md) | 测量口径、探针判据与陷阱、历史性能基线 |
| [assets.md](docs/assets.md) | 素材/权重位置、fp16 存盘、存在性复核 |