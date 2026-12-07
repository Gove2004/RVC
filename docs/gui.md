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