# 实时管线与数据流

## 链路总览（五阶段闭环）

```
麦克风 → AudioStream(固定块回调) → Runner.process_block
  ├─ stage_preprocess   work 缓冲滚动 + work_sr→16k 重采样（只写当前块）
  ├─ stage_features     HuBERT 全窗特征（50fps）；F0 原始提取在 side stream 异步启动
  ├─ stage_f0           F0 同步/截断 + 音域映射/formant 偏移/离散化 + 特征 ×2 上采样(100fps)
  ├─ stage_synthesis    合成器推理（确定性噪声场）→ formant（模型率域）→ 模型率→work_sr 重采样 → 长度对齐
  └─ stage_output       RMS 响度混合 → SOLA 拼接 → 硬钳位 → 硬件输出（主 + 可选副）
```

- 每回调周期 = `block_time`，每块预算即块长。滑条量程定义在
  `gui/view/tabs/params_tab.py`（当前 block 0.01–0.20s、extra 0.10–5.0s、
  crossfade 0.01–0.10s；以代码为准）。
- 离线转换（`rvc/streaming/offline.py`）复用同一条实时链路逐块喂入：**显存**封顶不随
  音频变长；输出块累积在内存，内存占用与时长成正比。离线裁剪
  `rendered[pad+delay : pad+delay+len(wav)]`，`delay = crossfade+search`（边界验证见
  [measurements.md](measurements.md)）。
- 原声直通走 `passthrough.py`，不经模型（三档状态机见 [gui.md](gui.md)）。

## 缓冲几何与数值恒等式（改几何时必自检）

单源：`rvc/streaming/buffers.py:buffer_geometry`。`zc = work_sr // 100`；
`skip_head = extra_samples // zc`；
`return_length = (block_samples + sola_buffer_samples + sola_search_samples) // zc`；
消费区 = `feats[:, skip_head : skip_head + return_length]`。
16k 缓冲窗 = extra + crossfade + sola_search + block；work 缓冲 = crossfade +
sola_search + block，**不含 extra 段**（无消费者；去掉后每块少搬 95.8%）。
work 缓冲比合成窗（`return_length × zc`）长出的那一段**必须**等于 `crossfade -
sola_buffer`：RMS 参考取缓冲前 n 个样本，而消费窗末端比缓冲末端早 `C - need` 帧，
这个差恒等于 `(crossfade - sola_buffer)/zc`。取少了参考整体后移（默认 50ms、
block 20ms / crossfade 200ms 时 180ms），取多了前移，都是可听的包络错位。
16k 缓冲尾巴与 work 等长，多出的 `crossfade - sola_buffer` 同时是消费窗右侧余量，
`dec_context_right` 取自它。

decoder 两侧补的上下文帧数见 `DECODER_CONTEXT_FRAMES`（8）。取值依据是「块内输出
vs 整段推理」的相对误差收敛（真实模型，取远离两端的第 80~90 帧）：ctx=0 → 38.3%，
4 → 7.70%，6 → 0.41%，8 → 0.164%，10 → 0.125%，再大不再改善（fp16 噪声底）。
误差几乎全在输出**前 3 帧**（ctx=4 时逐帧 RMS 误差 24.7/3.7/4.8%，中段 0.1%），
且左侧远比右侧吃帧——左 8 右 4 是 0.48%，左 4 右 8 是 7.68%。左侧由 extra 提供的
`skip_head` 帧供给，右侧只能取 `crossfade - sola_buffer`（默认 5 帧）；要更多就得
加长 16k 缓冲，而消费窗会因此离「现在」更远，是拿延迟换的取舍。

**两条恒等式 + 一条不等式**（2026-11-23 实测，2026-12-07 全网格复核）。
示例几何 sr=40000 / block=0.05 / crossfade=0.10 / extra=2.5：
zc=400、block=2000、crossfade=4000、sola_buffer=2000、search=400、extra=100000、
skip_head=250、return_length=11：

1. `return_length × zc == block + sola_buffer + search`（11×400 = 4400）——恒等式。
   合成器输出样本数**恰好**等于 SOLA 需要的 `block+buffer+search`，多一帧少一帧都会
   让 `apply_sola` 的长度断言失败（该断言是**紧的**）。
2. `skip_head × zc == extra_samples`（250×400 = 100000）——恒等式。
3. `p_len = 2 × (HuBERT 帧数 + 1)`，且 **`p_len >= skip_head + return_length`**——
   是**不等式**，不是恒等式。实测 320 组参数（sr 32k~96k × block 0.02~0.2 ×
   crossfade 0.02~0.2 × extra 0.3~2.5）：`p_len - 需求` ∈ {0, 1, 10, 11}，从不为负。
   两个来源：
   - HuBERT 帧数 × 20ms 与缓冲长度不整除时差 0~1 帧（`p_len` 是
     `2×(T+1)`，`T` 按卷积栈算）；
   - crossfade > block 时 16k 缓冲按**原始 crossfade** 预留、合成窗按
     `sola_buffer = min(crossfade, block, 100ms)` 算，于是缓冲比消费区多出
     `(crossfade - sola_buffer)/zc` 帧——多出的部分只作右侧上下文，代价是链路延迟变大。
   **这帧数就是离线裁剪 `delay = crossfade + search` 的来源**：右侧上下文
   `(crossfade - sola_buffer) + sola_buffer + search`。所以「16k 缓冲按哪个时长预留」
   与「`offline.py` 的裁剪量」必须同进同退——把 16k 缓冲省成按 sola_buffer 预留，
   实时延迟真的会少一截，而裁剪量不变就整体前移。裁剪量用 `test_streaming_offline.py::
   TestCropMatchesBufferGeometry` 钉住（延迟由几何推导 + 脉冲逐样本对齐，两侧任一边
   单独改都会真失败）。
   消费区必须落在 `p_len` 内（`_init_deterministic_fields` 有断言），多出的帧是
   合法上下文，不要试图"对齐掉"。

另两条不变量：

- `sola_buffer = min(crossfade, block, 10*zc)`（单源 `rvc/streaming/buffers.py`
  的 `buffer_geometry`）：
  `10*zc` 只决定参数能调多长；**`block` 是硬上限**——`apply_sola` 原地改
  `infer[:sola_buffer]`，而存给下一块的尾巴是 `infer[block : block+sola_buffer]`，
  两者一重叠，被淡化过的采样就当作"干净尾巴"存下来，下一块再乘一次窗，
  `fade_in + fade_out = 1` 不再成立。实测（block=50ms、S=100ms）：尾巴污染
  max|Δ|=0.156；常量信号第二块输出塌到 0.5；幅度阶跃（1.0→0.5）后电平要多花
  一整块才落到位（S≤block 时当块就到位）。S≤block 时尾巴逐位等于原始输入。
- **`(block + sola_buffer + search)` 恒为 zc 的整数倍**（实测 1680 组参数组合全部整除，
  覆盖 sr 32k~96k × block 0.02~0.5s × crossfade 0.02~1.0s × extra 0.5~5s）。
  `return_length` 用 `//` 整除安全，不会静默截断；改 `buffer_geometry` 新增不按 zc
  对齐的项时这条会破，务必重扫。

帧率：HuBERT 50fps，**帧跳 = 320 个 16k 样本 = 20ms**；合成器 100fps，
**每帧 = zc 样本**（@40000 即 400 样本 = 10ms）。`upsample_features` 的
`repeat_interleave(2)` 与 `F.interpolate(nearest, ×2)` 逐位一致；末帧 padding 使
`p_len = 2×(feats_T+1)`。

## 热路径硬约束（音频回调线程）

**禁止**：无界分配、强制 GPU 同步、阻塞等待、在主线程 `wait()` 线程。

### 跨线程契约（GUI 线程写 ↔ 回调线程读）

- **块首快照组 = 1 个 float 标量**：`runtime_params` 的 `rms_mix`，在
  `rvc/streaming/runner.py` 的 `process_block` 开头一次性快照（它在块尾才被消费）。CPython
  单次属性/`dict` 赋值是原子的，读到旧值或新值都安全——**"无锁"成立的前提是"只读单个
  标量"**。实测 2 秒高频并发读写零撕裂。
- `voice.formant` **会话内固定**：启动时 runner 从配置取入 `state.formant_factor`
  （`runner.py` 的 `init_processing`），改值由 GUI 停流、下次启动生效，回调不读它。
- **跨字段一致性不保证**：写两个字段（如 pitch_map 的 src_min/src_max）不是原子的，
  读者可能拿到"新 min + 旧 max"。**pitch_map 五元组因此纳入块首快照**：
  `InferenceContext.reset` 一次取完 5 个字段（含上尾拐点）并校验 `src_min < src_max` /
  `dst_min < dst_max`，非法（撞上撕裂，或存档被手改成倒置区间）时沿用**上一块**的
  一致快照；`postprocess_f0` 只收这个五元组，不再碰 config（它是 runtime_params 的
  活引用）。对照：非法五元组会让 `apply_pitch_map` raise，连续三块即停流——
  这是"沿用上一次一致态"而非"静默关掉变调"的理由。
  代价是撕裂可能持续到 GUI 写完，那一块用的是上一份参数；但它至少是一个真实存在过的
  整体，而不是"新下限 + 旧上限"这种从未配置过的组合。
  **新增"回调线程要读的成组运行时参数"必须先做块首快照或加锁。**
- 新增"回调线程要读的运行时参数"时，**加进 `process_block` 开头的快照组**，
  不要在消费点就地读。
- `postprocess.py` 的两个模块级缓存（`_pitch_map_midi_cache` / `_pitch_map_tensor_cache`）
  **无锁**且论证成立：值是纯函数，并发 check-then-set 最坏各算一份、后者覆盖，无正确性
  问题（实测 8 线程 × 200 次并发全一致）。**没有淘汰机制**，但键空间受滑条步进限制
  （四个滑条步进 10Hz、值域 10~1000），实测 40000 次调用只产生 128 条 ≈ 88KB——
  **别为此加 LRU**。

### CUDA Graph 契约

- 图签名 = key + 张量 shape/stride/dtype/device（`rvc/runtime/graph.py`）。
  **闭包里的 Python 标量必须进 `graph_key`**（如 `return_length2`），否则错误命中
  旧图（输出长度错误、爆音）。能改成**图输入张量**的标量就别进 key：进 key 意味着
  每换一个值就重捕获一次（~1s，发生在音频回调里就是一次断音）。
- **F0 阈值走图输入张量**（`extractor.py` / `rmvpe/model.py`）：拒绝/接受阈值读自
  常驻的 1 元素张量，值变了原地 `fill_`（地址不变 → 图复用），拖滑条**不重捕获**。
  key 里因此不再带阈值（`rmvpe-decode`、`fcpe-core-local_argmax`、`astraf0`）。
- 捕获期间**禁止数据依赖形状操作**：布尔掩码索引、`.item()`、`if tensor` 都会让捕获失败。
- **F0 side stream 的图回放不能与主流图回放并发**（各持私有显存池，PyTorch 要求
  同流同序）；F0 与 HuBERT 真并发实测挂死（见 pipeline.py 注释）。FCPE 的 mel 前端
  因此**刻意 eager**、不进图。
- 同步点位置有讲究：`.item()` 放在同步 D2H 之后（队列已排空），GUI 侧一律读缓存。
- **formant 图策略**：`formant_factor` 经 `return_length2` 决定
  合成器图形状，一个整数帧数就是一张图，各持一份私有显存池。启动时
  `runner.prewarm_formant` 按量程（±2.5 半音）**全量程预捕获**，运行中只回放、
  无任何抓图路径；改 formant 由 GUI 在滑条提交（松开）时停止转换，**不自动重启**，
  新值下次启动生效。图挂在共享缓存的模型上，同模型同几何的再次启动直接回放复用。
  单张捕获约 1s（2026-11-23 基线）、档位数随几何变化的实测代价见
  [measurements.md](measurements.md) formant 图捕获成本节；
  **别做"后台线程异步补捕获"**（`_GraphCache.run` 在 `cache.lock` 内捕获、
  `_CapturedCall.replay` 全程持 `entry.lock`，后台捕获与音频回放串行化，卡顿只是
  换个地方发生）。
- **后台预暖推理图**：预热线程在 `preload_last_model` 后调
  `VoiceEngine.prewarm_runner`，用当前配置 anticipated 几何造临时 runner 捕获
  HuBERT/F0/合成器图（不挂 `_runner`、不开流）。首次点击「变声」时 `setup` 命中同几何
  签名（`_runner_sig`）即把 warmup 退化为 2 次 replay，点击重活实测 2.55s→0.11s
  （2026-11-26，预暖几何命中路径；换机器需重测）。
  互斥：`_setup_lock` 串行 setup、预暖与离线的 runner 构建（三方都经 `_make_runner`
  重写同一份 `pipeline.state`），预暖另持 `_offline_lock`（非阻塞，离线在跑则跳过）。
  几何不匹配只是签名不命中、setup 照常现场捕获，无回归。预暖参数由 view 层
  在主线程解析（`_collect_prewarm_args`）。
  **启动门禁**：后台预热（含模型预加载与图预捕获）结束前 GUI 禁用「变声」档
  （按钮显示「载入」）且底部状态行显示「引擎预热中...」；
  线程结束（成功或失败）经 `warmup_finished` 解除，成功时点击即命中预暖签名
  秒开，失败时点击走原报错/重试路径。
- **离线转换的锁与报错口径**（`process_file`）：拿 `_offline_lock` 非阻塞，失败时按
  `_prewarm_active` 区分「后台预暖持锁」与「真有转换在跑」——预暖在窗口刚开时可能持锁
  数十秒，报「已有离线转换正在进行」就是误报。`update_from` + `_make_runner`
  这一段再取 `_setup_lock`（非阻塞，锁序与预暖一致：先 offline 后 setup），避免与
  setup 并发写共享 state；setup 持锁到开流完成，等它会卡住调用方。契约仍是
  「实时运行中不得调 `process_file`」——这条靠 GUI 守卫，不在引擎里判。
- `reset_buffers()` 把 work 与 16k 双缓冲清零（warmup/预捕获后调用，避免静音污染）；
  未配置锚点时窗口从头全零 ⇒ 静音前导（HuBERT 全窗注意力，窗口内历史内容参与当前帧
  特征计算，见下文 HuBERT 条目）；配置锚点时清零后立刻把锚点写回 16k 窗最旧端前缀。

### 上下文锚点（可选，`rvc/streaming/anchor.py`）

连续重复输入（如反复说同一句话）在 16k 窗被填满后，HuBERT 全窗注意力只看到高度重复的
token，容易退化；处理方式是在 16k 缓冲最旧端常驻一段固定的非重复语音前缀：

- 来源：设备页选择的 WAV（`InferenceParams.anchor_path`，空 = 不启用；运行中修改由 GUI
  自动暂停实时，下次启动生效）。
- 提取：16k 单声道、去直流 → 10ms 帧能量判静音（阈值 = `max(p95 × 0.05, 1e-4)`）→
  时长由配置 `anchor_duration` 决定（可选 0.5/1.0/1.5/2.0/2.5s，默认 2.0s）；
  只在首尾活动区间内滑窗，取所选时长内活动帧占比 ≥80% 且帧能量变异系数最小的片段；
  不足所选时长时补零；保守归一化（目标 RMS 0.03、峰值上限 0.5）；首尾 5ms 淡入淡出。
- 注入：只写 `input_wav_16k` 最旧端前缀，每块 `_stage_preprocess` 写完当前块尾部后由
  `_pin_anchor_prefix()` 写回固定锚点（`reset_buffers()` 清零后同样恢复），实时历史仍占
  其余区域。**work 缓冲不碰**——它只有尾部、不含 extra 上下文，RMS 参考/重采样/SOLA/
  infer 链路完全不变；16k 长度与 CUDA Graph 形状也不变。
- 边界：锚点样本数上限 = `(skip_head - dec_context_left) × HUBERT_FRAME_SIZE`，保证只占
  合成窗（含 decoder 左侧上下文）之前的纯上下文区；`extra_time` 过短时按上限截短或禁用。
  RMVPE 与 AstraF0 输入整段 16k 缓冲，会看到锚点（非局部感受野，锚点作为最旧端上下文参与）；
  FCPE 只看尾部 0.6s，不受锚点影响。
- 契约锁：`test_anchor.py::TestAnchorExtraction`、`test_streaming_buffers.py::TestAnchorPinning`。

### DSP 阶段契约

- 新增 DSP 阶段必须提供 `setup(sr, block_samples, device)` / `reset()` / `process()`
  三件套，且 `setup` 在 `warmup()` 前、`reset()` 在 `warmup()` 后（预热静音会污染
  滤波器尾部状态）。
- **16k 重采样只写当前块、不写修正帧**：写修正帧会每块改写上一块尾部
  10ms，HuBERT 历史逐块漂移。守卫测试：
  `test_16k_write_only_touches_current_block`。
  代价（实测，2026-12-07，48k→16k、block 50ms）：与「整段一次性重采样」相比，
  最优偏移**恒为 0 样本**、中段**逐位相同**，只有每块**最后约 8 个样本**因缺少右侧
  上下文被截断卷积污染（max|Δ| ≈ 1e-2，信号 RMS 0.28）。这是任何无前瞻的因果
  流式重采样器都有的边界项，且这些样本只作未来上下文（消费帧在窗口前部），
  不要为它改成"回写修正帧"。
- **确定性场必须随内容滚动**（`state.noise_z` / `exc_noise` / `sine_phase0`，
  `runner._advance_noise_fields` + `_advance_sine_phase`）：两类噪声（z_p 后验噪声、
  NSF 激励噪声）与谐波源相位都是**内容的函数**——同一绝对内容位置在任何块里必须
  拿到同一个值。缓冲每块左移 `adv` 帧，所以每块要把噪声场左移同量、尾部补新噪声
  （乒乓缓冲，热路径零分配），相位则累加被跨过的那几帧的周期数。
  **只生成一次然后逐块复用等于每块重抽噪声**：内容与 ε 脱钩，交接处两份渲染的
  幅度谱不同，100ms 交叉淡化就是在混合两个不同信号（重影/梳状）。相位同理：
  `SineGen` 的相位累加从本块 f0 的第 0 帧起算（= 把窗口起点当相位零点），不累加
  绝对相位就会让同一段内容在相邻块里带不同起始相位。
  - 步长按内容算：z 场 `adv` 帧；激励场 `adv·upp` 样本（SineGen 收的是**未拉伸**
    的合成窗帧，stretching 发生在它之后，故帧数不随 formant 档位变）；
    相位增量 = `Σf0·upp/sr`（周）取模 1，f0 取后处理后的 pitchf。
  - 三者都是**图输入张量**，全部必填：形状不符当场 raise，没有静默退回随机采样。
    激励噪声尤其不能留给图内的 `randn_like`：curand 状态会被固化进图，回放永远
    得到同一组数。
  - z 场长度 = `m_p` 的长度 = `p_len - max(skip_head - FLOW_CONTEXT_COMPENSATION_FRAMES, 0)`。
    激励场形状 `(1, return_length·upp, 1)`，样本轴在 **dim=1**（`SineGen` 的
    `(B, T, dim)` 布局）。
  - `reset_buffers()` 会把两类噪声场重新随机、相位归零（预热/预捕获跑过多轮，
    场已被推进）。
  - 契约锁在 `tests/test_noise_field_roll.py`（滚动语义/步长/乒乓/轴）与
    `tests/test_noise_z_shape.py`（形状推导）。`upp = prod(upsample_rates)`。
- **F0 后处理产出两个量，取自同一条轨道**（映射 → formant 偏移 → 离散化 → pitchf 缩放），
  **清音帧不插值**。
  - 连续 `pitchf`（喂 `SineGen`）：清音帧是 0，`SineGen` 据此走噪声激励分支
    （`noise_amp = uv·0.003 + (1-uv)·0.1/3`）；formant 非零时再按上游乘
    `return_length2 / return_length`。
  - 离散 `pitch`（喂 `enc_p`）：同一轨道离散化，清音帧落 bin 1（bin1 = f0<=0）。
  - **不做清音插值**：上游 realtime 的 `np.interp` 只作用于约 150–320ms 的
    短尾窗；本项目滚动窗（`extra_time` 量程 0.1–5.0s，见 `params_tab.py`）远长于它，
    照搬会把上一个音高平铺到整段悄悄话上，
    让 `SineGen` 切到正弦激励，听感变成平调怪音（历史测量见
    [measurements.md](measurements.md)）。AstraF0 也遵循同一口径：模型按阈值把
    置信度不足的帧置 0 后直接返回，适配层不调用上游的 `interpolate_f0`。
  训练侧提取落盘的正是这两个量，规则一致（`F0_PIPELINE_VERSION` 管重算）。
- **音域映射对两端越界的处理不对称**（`apply_pitch_map`）：映射是半音尺度的，
  `ratio ∈ [0,1]` 恰好等价于 `f0 ∈ [src_min, src_max]`，所以"撞目标边界"与
  "原声越界"是同一批帧。
  - **低端正帧（`0 < f0 < src_min`）钳制到 `src_min`**：输入侧按 `src_min` 参与
    映射，输出落在 `dst_min`；只有原始清音帧（`f0 <= 0`）仍输出 0、走噪声激励。
  - **高端（`f0 > src_max`）指数饱和**：`out = dst_max - A·exp(-k·(f0-src_max)/A)`，
    A 是上尾余量（半音）= `midi(dst_max) - midi(拐点)`，拐点即主体段的最高
    音高（默认 `PITCH_MAP_TOP_HZ` = 660Hz，绝对值），在 `src_max` 处值与斜率
    都连续；拐点取到 `dst_max` 时 A 为 0，退化成硬钳制。三条替代路各自崩在一个维度上：清零把谐波换成噪声激励
    （整段嘶哑，实测比正常段低 9dB，是气声不是静音）；钳制让整段恒定在一个频率
    （机械单音）；折八度是 12 半音跳变（跑调）。
  - 因此**主体段的顶端就是拐点本身**，`dst_max` 是渐近线而非顶点。
    代价是主体音高停在上限下方（拐点默认取 `PITCH_MAP_TOP_HZ`，`dst_max` 默认值
    见 `rvc/core/config.py`，两者差值就是上尾余量），换来的是输出恒不越界——
    "给模型喂超限音高"这条失效路径在代码层面被消除，不再依赖用户把参数设对。
  - 推论：`src_min/src_max` 是"有效区间"，设窄了高端会被压进饱和段（音高顶住），
    低端正帧会被钳到 `dst_min`（不转清音）。
- **formant 计算与上游 `rtrvc.py` 一致**：
  - `factor = 2^(formant/12)`；
  - `return_length2 = ceil(return_length * factor)`（基准是消费区
    `return_length`；带 decoder 上下文时 `Synthesizer.infer` 按同一拉伸比换算
    整窗总帧数）；
  - F0 提取按 `key - formant_shift` 等效为映射后 F0 除以 `factor`，离散化后
    连续 `pitchf` 再乘 `return_length2 / return_length`（清音帧仍保持 0）；
  - 输出侧先取前 `return_length * upp_res` 个样本，再按
    `upp_res = floor(factor * model_sr / 100)` → `model_sr // 100` 在模型采样率域
    重采样，之后才做模型率→work_sr 重采样。
  预捕获量程用同一个 `quantize_formant_frames` 枚举
  （`buffers.formant_frame_range`），少一档就会在回调线程现场捕获。
- **正弦源的相位必须在 fp32 里算**（`SineGen._f02sine`）：f0 是 fp16，但逐样本
  相位在一帧内能到几个周期，fp16 的 ulp 在那里是 0.004 量级——直接把整个算式
  放 fp16，实测与 fp32 参考的 SNR 只有 16–30dB（428Hz 时 max|Δ|=0.27）。训练是
  fp32，模型学到的源是干净的，推理侧算完再落回输入 dtype。
- **formant 的 pitchf 补偿与上游一致**：连续 `pitchf` 会乘
  `return_length2 / return_length`，离散 bin 保持 `key - formant_shift` 压低后的值；
  两者与模型率域 `upp_res` 重采样一起构成上游的共振峰搬移链路（见上）。
- 合成器成本已是裁剪后的：`SynthesizerTrnMsNSFsid.infer` 自己按
  `skip_head`/`return_length` 切尾，真正进网络的只有几十帧。
  `FLOW_CONTEXT_COMPENSATION_FRAMES` 是 flow 分支相对 decoder 必须多看的上下文帧数，
  动它会让 `dec_head` 处隐变量与整段推理不一致。
- **F0 每块重提取，窗口按算法分两类**：RMVPE 与 AstraF0 走整段缓冲区取前 p_len 帧；
  FCPE 只算尾部 0.6s 窗口（`FCPE_TAIL_WINDOW_SEC`，前段 F0 永远用不上）。三者返回的
  F0 都**左对齐**：下标 j 就是输入第 j 个 10ms 帧（FCPE 的尾窗起点落在帧栅格上，再用
  前导零补回原坐标，见 `_tail_window`），而特征帧 j 同样以缓冲起点为锚（HuBERT
  卷积栈 padding=0，100fps 帧 j 从第 160j 个样本起）。所以 `_sync_f0_parallel`
  在帧数不足 p_len 时把零补在**尾部**——补在头部等于把 F0 整体往后推几帧，音高与
  内容错开 10~20ms，且这个偏移随缓冲长度每块变。RMVPE 与 AstraF0 感受野大且非因果，
  截尾窗会改变被消费帧的 F0 值（不等价）；FCPE 能截尾是逐帧验证过的，不能套到
  其它算法。AstraF0 实测（2026-12-28，见 [measurements.md](measurements.md)）：
  1.0s 尾窗与整段在消费区最大差 3.60 音分，整段图回放仅约 1.6ms，故不截窗。
- HuBERT 输入 N 帧 → 输出 **N−1 帧**（不是 N）。HuBERT 为纯 torch 复刻
  （`hubert_replica.py`），注意力**全窗非因果**：窗口内任何历史内容（含静音）都参与
  当前帧特征计算；卷积栈感受野仅 ~44ms（kernel/stride 推算 700 样本 @16k），跨秒级
  的历史影响只能来自注意力。窗口内容对音质的影响须用当前模型实测归因。
- SOLA：sin² 交叉淡化窗（`fade_in + fade_out == 1` 精确成立）；互相关方向
  `F.conv1d`（`argmax` 即最相似起点）；NCC 归一化要除 `√BUF`；`dot/|seg|` ≡
  `|buf|·cos(θ)`（不改变 argmax）。RMS 参考取前部 `[:n]` 对齐转换块——这条依赖
  「work 缓冲比合成窗长 `crossfade - sola_buffer`」的不变量（`buffer_geometry` 里
  用 crossfade 求和，**不是** sola_buffer），改几何时一起看。包络窗的左端接真实
  历史（`RmsMixEffect._history`），增益是连续流的函数、与块切法无关。
  offset 在 `[0, search]` 内逐块自由取值（对齐相位），所以内容时序精度是
  **~±半周期**、不累积（实测脉冲串：中位 104ms、σ=2.4ms，见
  [measurements.md](measurements.md)）——别为了"更准的时间"去缩小搜索窗。
  **别去优化 SOLA 的算术**（剖析表里它"贵"是同步气泡，见
  [measurements.md](measurements.md)）。
- **输出写入是整块同步的**：主流用 `sd.Stream(blocksize=block_samples)`，PortAudio
  每次回调恒定给一整块，所以 `write_main_output` 直接把 `block_samples` 写进
  `outdata`（同步 D2H + pinned 中转），不需要待写队列。块长若与设备实际帧数不符，
  numpy 赋值会当场抛形状错 → 回调静音并累加错误计数（会显示在 GUI）。
  **副输出是另一条流**（`sd.OutputStream`，独立节拍），才需要 `Out2Queue` 解耦：
  容量 10，满则丢最旧，取块时块长不足补静音。