# 开发约定与常见坑

## 注释与文档写作规范

**不写历史叙事。** 后来者没见过"旧实现/曾经/早期/当年/此前/现已改成"，写了只会让人
困惑。要保留的是「为什么现在这样」和「别改成什么，否则会怎样」。唯一例外：时间顺序
（"同步之前"、"过去帧"）与运行时对象（"旧流"、"旧模型实例"）。项目内不留计划项编号
（`A2`/`A6`/`D4` 这类）——外部无人能解码。注释用中文。文档的契约与事实段会随行为
演进过期，**改行为时记得同步**（维护规矩见 [docs/README.md](README.md)）。

## git 与工作区安全（血泪经验，务必遵守）

本仓库多次发生 **git 操作导致 gitignore 的大文件从磁盘消失**（`assets/` 下模型、
ffmpeg 全丢过三次）。

- **禁止** `git add -A`（曾把用户自建未跟踪的 `tools/` 扫进提交）。提交只 add 指定路径。
- **禁止** `git mv`，移动文件用文件系统移动。
- 恢复 tracked 文件用 `git show HEAD:<path> > <path>`（纯读 object、不碰 index、不触发
  工作区重建）。父目录整个消失时先 `mkdir`，重定向不会建目录。
- 每次动工作区后必须跑完整性核对：
  `git ls-files | ForEach-Object { if (-not (Test-Path -LiteralPath $_)) { "MISSING $_" } }`
- push 报 `schannel: failed to receive handshake` = 代理不通，不是仓库/凭据问题。
  用户机器 Clash 端口会变（7897 / 56375 都出现过通与不通），先探测再单条命令
  `-c http.proxy=...` 覆盖，**不动全局 config**。
- **不主动 push**，等用户明确说。
- 大段删除用 python 按字节 `split(b'\n')` 切片后 `wb` 写回（本仓 Python 源是 LF）；
  改代码一律用 Edit 工具，脚本补丁只用于机械批量替换且改后必须语法校验。
- 删函数时 Edit 的 old/new 弄反会把函数复制一份——删后必须 grep 验证
  "零残留 + 无重复定义"。

## 协作偏好（用户裁定）

- 不要"调参数"式建议（用户已试遍参数组合，要的是定位并修代码）。
- 小改动不做截图/实机验证，编译过 + 说清改了什么即可；**别把验证本身做成项目**。
- 说 review 就是只读检查 + 报告，别顺手改代码。
- 清理类需求 = 删死代码与死资源，不是趁机重构；删完报告清单。

## 环境与命令

- venv 解释器：`.venv/Scripts/python.exe`（系统 Python 没装依赖，别用它跑测试/脚本）。
  **版本快照不写死**，需要时现场查：
  `./.venv/Scripts/python.exe -c "import torch, PySide6, numpy; print(torch.__version__, PySide6.__version__, numpy.__version__)"`
- torch 必须单独按 CUDA 索引安装（PyPI 默认 wheel 是 CPU 版）：
  `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`
  （以 `requirements.txt` 顶部说明为准）。**别把 `--index-url` 塞进 requirements.txt**
  ——会替换整个索引。装后校验 `torch.version.cuda` 非 None。
- transformers 仍装在 venv，但**推理/训练路径已不导入**——HuBERT 用纯 torch 复刻
  `rvc/models/hubert_replica.py`（等价性证据与权重精度见 [assets.md](assets.md)）。
- 临时脚本必须设 `$env:PYTHONPATH='E:\Projects\Python\RVC'`，否则 `import rvc` 失败。
- 测试命令与口径见 [testing.md](testing.md)。
- 真实模型冒烟素材与现役配置：以 `assets/configs/save_state.json` 为准（文档不存值），
  素材位置见 [assets.md](assets.md)。
- ffmpeg 查找链（单源 `rvc/io/audio_file.py:locate_ffmpeg`）：环境变量 `RVC_FFMPEG` →
  系统 PATH → 项目内 `assets/ffmpeg/ffmpeg.exe`（第三级**有意仅 Windows**，
  Linux 走 `RVC_FFMPEG`/PATH）。ffmpeg 路径统一经 `cfg["ffmpeg"]` 下发各训练步骤，
  不在各模块各自查找。

## 命名约定（术语词表）

- **work_sr** = 流实际跑的采样率（设备率或模型率之一）；**model_sr** = 模型原生采样率。
  缓冲区/重采样器按 `work_sr` 命名，**禁用 `48k` 字样**（device 模式下是谎言）。
- **主输出 = `main_*`，副输出 = `out2_*`**（与 `audio.output2_device` / `enable_out2`
  同词表）。
- 时长参数统一 `block_time` / `crossfade_time` / `extra_time`（与 `BufferParams` 同名）。
- 音频缓冲量字段统一 `_samples` 后缀。
- 缓冲几何与数值恒等式见 [realtime-pipeline.md](realtime-pipeline.md)。

## 本机环境坑

- 控制台中文在 pwsh 里会乱码：跑脚本前设
  `$env:PYTHONIOENCODING='utf-8'; [Console]::OutputEncoding=[Text.Encoding]::UTF8`。
- `load_audio(path, None)` 会让 ffmpeg 报 `Expected number for ar but found: None`，
  探针必须显式传目标采样率。
- 探针用相对路径 + 非仓库根 workdir 会写出嵌套目录，输出目录一律绝对路径或从仓库根运行。
- 递归 grep 整个仓库会因 `.venv` 挂住，用 grep 工具并限定路径。
- 单测大面积 error 可能是 `%TEMP%` 不可写的环境签名，见 [testing.md](testing.md)。

### 沙箱 ACL / 完整性级别（历史环境：DSH 沙箱，当前已不再使用，仅历史参考）

以下条目记录于 DSH 沙箱环境时期；当前环境已不再使用 DSH。若再遇到类似的
「权限看似正常却写不进」症状，可按此思路排查，但先确认环境是否同类。

- 工作区 ACL 曾缺 `WRITE_OWNER`，导致 DSH 沙箱无法 provision、**所有 pwsh 命令失败**
  而读工具正常。修复脚本见 `diagnose-windows-sandbox-acl` skill，备份在
  `E:\Projects\Python\dsh-acl-recovery\`。
- **工作区内「某个子目录写不进去」多半是完整性级别（integrity level）而不是 ACL**：
  沙箱进程跑在 **Low** 完整性，能写同级或更低的对象，写更高的一律拒绝（错误只是笼统的
  「访问被拒绝」，ACL 看上去完全正常）。DSH provision 只给**工作区根**打
  `Mandatory Label\Low Mandatory Level:(OI)(CI)(NW)`，新建子目录会继承，但**此前已存在
  的子目录不会**——`temp/` 就这样被漏掉过，表现为该目录下建目录/写文件全失败，而根目录
  与新建目录都正常。判据：`icacls <dir>` 看有没有 `Mandatory Label` 行；修法
  `icacls <dir> /setintegritylevel "(OI)(CI)LOW"`。**该命令沙箱内必然失败**
  （改标记属 write-up），必须提权跑一次。