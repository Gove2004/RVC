# GUI 结构与交互契约

## 分层与协议

- **view 层独占 widget**（`window.py` 装配 / `lifecycle.py` 生命周期 / `tabs/` 六页签：
  设备/音色/参数/离线/融合/详情）；controller 层零 widget。
- controller 经窄协议消费宿主（`gui/view/contracts.py`，Protocol 显式声明、运行期零使用）：
  `InferWindowHost`（生命周期混入与参数绑定）、`OfflineViewHost`（离线转换）、
  `DeviceViewHost`（设备目录）。接口隔离：离线/设备协议不继承推理协议，controller
  永远看不到控件——widget 知识只存在于 view 层。控件缺失应立刻 AttributeError 暴露，
  不静默跳过。`gui/view/host_impl.py` 是契约的控件实现。
- View 层运行时不 import rvc（只 `TYPE_CHECKING`），取数一律经 Controller
  （如 `snapshot()` 遥测快照）。分层守卫见 [testing.md](testing.md)。
- **GUI 启动不拉 torch**（惰性导入，见 [architecture.md](architecture.md)）；
  torch/模型/推理图由后台线程预热预暖（见 [realtime-pipeline.md](realtime-pipeline.md)）。

## 三档状态机与错误路径

- 底部三档 = **原声(蓝) / 停止(红) / 变声(绿)**，分段 toggle 单选，托盘三色图标一致。
  停机直通恒启用，无勾选框。
- **加载中（变声段显示「载入」）只禁用变声段**：原声与停止仍可点。点原声 =
  放弃这次加载（线程照常跑完、由 finished 回收，不误起引擎）并立即开直通——
  加载可能要几秒，用户想「先让我出声」是正当操作，不能锁死成只能干等。
- **出错严禁回落原声**（露馅），一律停止档。`start_passthrough` 全项目唯一调用点 =
  用户点原声档。任何新错误路径都必须落到停止档。
- **无 GPU 直接中文报错，无 CPU 回退**：`rvc/runtime/device.py` 在
  `torch.cuda.is_available()` 为 False 时抛中文错误提示，刻意行为。
- 关闭窗口最小化到托盘（变声不中断），托盘可开始/停止。
- 延迟显示含「驱动层补偿」：PortAudio 拿不到虚拟声卡/系统混音器那段，只能按实测校准
  （`engine._DRIVER_LATENCY_COMPENSATION_MS`）。换输出设备该数不成立，别当固定常数。

## 运行中改参数的交互契约

- **缓冲三参数滑条拖动即自动停止转换**（几何变化使图签名全变）；不自动重启。
- **formant 滑条提交（松开）时停止转换，不自动重启**（b02c2d9）；`_applied_formant`
  记录已生效值，提交时比对，值未变不停流。新值下次启动生效（全量程预捕获，见
  [realtime-pipeline.md](realtime-pipeline.md)）。
- 离线转换与实时启动互斥：`is_engine_loading()` 覆盖后台加载中（此时 is_running 仍
  False）；离线三态 UI（转换中/取消中/复位）由 view 层机械操作，controller 只消费语义。
- 遥测 tooltip 有变更缓存（内容不变不重写，避免每 tick 重绘）。

## 模型工具队列

模型工具（合并/检视）是**入队 + 队列泵**：正在跑就排队、调用立刻返回，由 `finished`
拉起下一项；**只有退出路径允许 `wait()`**（否则进程挂死）。GUI 侧不留长时主线程等待。

## 页签版式（改动前先读）

**所有表单页签共用一套三列行版式：标签 | 控件 | 值**（`gui/view/widgets/grid.py`）。
`form_grid(页容器)` 建列，`add_row(g, r, 标签, 控件, 值)` 加行，不要手写列 stretch：

- 标签列**定宽四个汉字**（`row_label`，不足用全角空格补齐）。按文字宽取会让标签列
  随最长的标签变宽，其余行的控件左边界跟着偏；定宽之后设备/音色/融合/离线四页的
  控件列 x 都是 62（实测）。**参数页例外**：首行没有文字标签，放的是 90px 的算法
  下拉框，控件列从 104 起——那是它自己的标题占位，与别页不同属正常。
- 控件列吃掉全部富余宽度，各页签的滑条因此拿到同样的行程。
- 尾部列恒定 80px（`VALUE_WIDTH`，与 `create_slider_row` 的值标签同宽）。有数值的
  行放数值标签，有按钮的行放按钮（刷新/开始），右边缘逐像素对齐，切页签不跳动。
- **一行两个对等控件、且这行没有数值时**（麦克风+采样率、主+副输出、A/B），用
  `add_row(..., span=2)` 让 `pair(...)` 吃掉控件列 + 尾部列——尾部列反正没有值，
  留着就是一条空白。别把第二个控件单独放尾部列：跨列 span 的 stretch 分配不精确，
  1:1 会变成 1:0.3。
- **例外是「路径按钮 + 特征器」**：特征器不是对等控件，它占尾部列，右边缘与四行
  数值标签对齐；路径按钮占控件列，左边界与滑条对齐。
- **参数页首行的算法下拉框宽度贴合文字**（`AdjustToContents`），不撑满标签列——
  撑满会像输入框，还会把下面四行滑条的左边界一起推右。

| 页签 | 行 |
|---|---|
| 设备 | 推理显卡[+刷新] / 音频驱动[+刷新] / 输入设备[麦克风+采样率]（跨尾部） / 输出设备[主+副]（跨尾部） / 输出音量[滑条+值] |
| 音色 | 模型路径[路径按钮][特征器]（特征器占尾部列） / 原声音域 / 模型音域 / 拐点 / 性别因子（后四行都是滑条+值） |
| 参数 | [算法下拉][阈值滑条]值（下拉框占标签列、宽度贴合文字） / 块时长 / 上下文 / 淡化 / 响度因子 |
| 离线 | 文件[输入文件+输出文件]（无尾部列：两个选择器要分掉全部宽度） / 开始·监听·删除 / 提示文本（含进度百分比） |
| 融合 | 模型[A+B]（跨尾部） / 融合比例 / 输出[名称+开始] / 提示文本 |
| 详情 | 无行：整页一个可点击文本视图 |

- **采样率下拉框直接写清是哪一档**：「模型采样率：40000」/「设备采样率：48000」，
  启动前是「模型采样率：—」。文案由 lifecycle 在引擎起来后回写，`userData` 始终是
  `model`/`device`，所以文案怎么改都不影响存档。该行给采样率 1:1.5 的比例（它比
  麦克风那格需要更多字数）。
- **两个刷新按钮互不相干**：显卡刷新重新探测 CUDA 设备（只读查询，运行中也可用），
  音频驱动刷新走 PortAudio 全量重扫（运行中禁止，见 `_reload_dev`）。
- **离线页没有进度条**：进度是提示文本末尾的百分比。状态文案与百分比由 controller
  分别更新，view 侧各自缓存再合成（`_refresh_offline_text`），不能谁后到谁覆盖。
- **离线输出路径可改**：选输入时自动填一条派生路径（同目录 `<原名>_converted.wav`），
  手动改过之后不再被输入变化冲掉；controller 侧「选过的优先、空着才派生」。
- **详情页整页即输入器**：点任意位置弹文件框，选中即解析并原地显示（可滚动、可复制），
  再点即重选。没有按钮，也没有行标签。
- **拐点滑条量程跟着模型音域**：`RangeSlider.rangeChanged` → `DoubleSlider.set_range`，
  拐点不可能越出 `[dst_min, dst_max]`；音域收窄时当前值被 Qt 钳回新上限，并触发一次
  绑定写回。

## 窗口尺寸

初始 `resize(300, 300)`，可拖到 **约 280×190**：三列版式的地板由
「标签 48 + 滑条 100 + 尾部 80 + 间距」决定，再小放不下可用行程。
三个地方决定这个地板，调窄要想清楚代价：

- `RangeSlider.setMinimumWidth(100)`——180 会让整窗顶到 480 以上。
- `elide_contents()`：下拉框水平策略为 `Ignored` + `setMinimumWidth(56)`，
  否则两个设备下拉框并排就等于给窗口设了 900px 下限（设备名一长就顶死）。
- `PathPickerButton` 同样是水平 `Ignored`：路径文本长度不参与窗口最小宽。

## 构造与验证限制

- **不要用 `QT_QPA_PLATFORM=offscreen` 验证 MainWindow 构造**：PortAudio 初始化会
  挂死（SIGTERM 零输出）。启动类验证靠用户实机；其余用 `MainWindow.__new__` 桩
  （测试即如此，见 [testing.md](testing.md)）。

## Qt / sounddevice 坑（都踩过）

- `QPixmap` 需先建 `QGuiApplication`，否则 Qt 静默 abort（exit 127 无输出）。
- `build_*_tab` 返回的顶层 widget 不保留引用会被 GC，`findChildren` 返回空。
- radio/控件包容器入 grid 必须钉垂直 Fixed，否则富余高度被该行独吞。
- grid 无列 stretch 时富余宽度分给外边距（内容居中），左右边缘会莫名其妙很大。
- tab 构建期引用的 `win` 属性必须在 `_build_ui` 前就绪。
- `sd.default.device` 读回是 `sounddevice._InputOutputPair`（不继承 list），
  `== [1,6]` 是身份比较恒 False，必须 `list(x) == [1,6]`；赋 None 读回会展开成具体
  设备索引。
- `DoubleSlider.valueChanged` 发射内部编码整数值，槽里必须读 `slider.value()` 换算。