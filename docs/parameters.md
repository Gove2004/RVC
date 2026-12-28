# 参数体系与持久化

## 参数结构（单源 `rvc/core/config.py`）

- `InferenceParams` = 四个分组 dataclass（`voice` / `f0` / `buffer` / `audio`，
  登记在 `PARAM_GROUPS`）+ 顶层字段（`rms_mix` / `model_path` / `hubert` / `anchor_path`，
  `TOP_LEVEL_FIELDS` 动态推导）。实时与离线共用；`OfflineParams.from_inference`
  全字段拷贝 + input/output 路径。
- **`PARAM_GROUPS` 驱动的四处自动机**：`update_from`（`rvc/core/config.py`）、
  `params_from_dict`、`params_to_dict`、GUI `BINDINGS`（三者均在
  `gui/state/bindings.py`）都遍历 `__dataclass_fields__`。新增分组登记进
  `PARAM_GROUPS` 即自动获得持久化与热读；**property 不是 field**，"单滑条 + 四个内部
  系数"用 property 折算即可，不污染存档。
- 全字段不变量由 `tests/test_config_roundtrip.py` 动态遍历守卫（防"protect 漏传"类
  事故复发）：新增字段漏拷贝/漏序列化会立刻失败。
- 跨层默认值单源在 `rvc/core/constants.py`（F0 阈值训练/推理有意不同：RMVPE 训练侧
  低于推理侧，FCPE / AstraF0 推理阈值各自独立；训练预处理默认值等）。**具体默认值以代码为准，
  文档不复制。**
- 参数 dataclass 只能活在 `rvc/core/config.py`（分层推论，见
  [architecture.md](architecture.md)）。

## GUI 绑定（`gui/state/bindings.py`）

- `BINDINGS` 表：(参数路径, 控件名, 类型)；`apply_params` 按表序回填、`collect_params`
  归结控件值。**表内顺序有约束**：`audio.hostapi` 必须先于 input/output 回填
  （hostapi 的 currentTextChanged 触发按驱动重扫重填，顺序颠倒会让设备回填全部落空、
  静默回落首项）。锁在 `TestBindingsOrdering`。
- F0 阈值单源 helper（`f0_active_threshold` / `f0_store_threshold` /
  `f0_threshold_label` / `f0_threshold_tooltip`）：四处消费点（apply/collect/window
  信号与方法切换）共用，只写活动方法的阈值字段，行为锁在 `TestF0ThresholdHelpers`。
  阈值滑条与算法下拉框同排（没有独立的行标签），算法名因此落在滑条 tooltip 上。
- 拐点（`pitch_map_top_hz`）是**主体线性段的最高音高，绝对值**（不是「离上限
  差多少」）：填 660 就是 660Hz，改 `pitch_map_dst_max` 不会带着它走。默认值单源
  `rvc.core.constants.PITCH_MAP_TOP_HZ`；`pitch_map_dst_max` 默认值见
  `rvc/core/config.py`，滑条量程跟着模型音域走（`RangeSlider.rangeChanged` →
  `DoubleSlider.set_range`），所以拐点不可能设到上限之外。高于拐点的帧走上尾
  指数饱和、渐进于 `dst_max`，拐点越贴近上限过渡越陡（贴到上限退化为硬钳制）。
- `enable_out2` 是**派生属性不持久化**：从 `output2_device` 派生（空/「不使用」→
  False，真实设备名 → True）。

## 热生效 vs 重启生效

| 参数 | 生效方式 |
|---|---|
| pitch_map 五元组（src/dst 上下限 + 拐点）/ F0 阈值 / rms_mix | 热生效（rms_mix 块首快照、pitch_map 回调活读见 [realtime-pipeline.md](realtime-pipeline.md) 跨线程契约；F0 阈值活读与图键行为见其 CUDA Graph 契约节） |
| `f0.method`（`rmvpe` / `fcpe` / `astraf0`） | 热切换：GUI 只写 `runtime_params.f0.method`；每块推理经 `create_f0_extractor` 按当前方法取提取器，方法变化时释放旧方法模型（`switch_f0_method→release`），新模型首次加载发生在推理路径上，切换后首块可能顿一下 |
| formant | 滑条提交（松开）即自动停止转换，**不自动重启**，下次启动生效；启动时全量程预捕获图 |
| buffer 三参数（block/crossfade/extra） | 拖动即自动停止转换（几何变了图签名全变），下次启动生效 |
| 设备 / GPU / 采样率模式 / 模型路径 / 特征器 | 重启实时生效；运行中修改自动暂停实时（不弹窗），下次点「变声」应用新值 |
| 上下文锚点 WAV（`anchor_path`） | 重启生效：启动/离线转换时提取稳定片段常驻 16k 窗最旧端；运行中修改自动暂停实时，下次启动应用；空路径 = 不启用；文件对话框默认起始目录为 `assets/anchors/`（与模型目录对称） |
| 上下文锚点时长（`anchor_duration`） | 重启生效：设备页「锚点」行尾部下拉，可选 0.5/1.0/1.5/2.0/2.5s，默认 2.0s；非法存档值回落 2.0s；若 `extra_time` 太短则由 runner 自动截短；修改自动暂停实时，下次启动应用 |

## 持久化规矩

- **一切"当前实际用什么"以 `assets/configs/save_state.json` 为准，文档不存值**。
  需要用户实际路径/参数时直接读文件。
- `save_state.json` 顶层**恒为 `{gui}`**：`lifecycle._save_gui_config` 保存时重建整份
  dict、只写 `gui`，旧架构遗留的 `models`/`train` 死块主动丢弃。
  **别再去里面找 `train.hubert`。**
- 训练向导存档 `assets/configs/train_cli_defaults.json`（「上次答案」预填源）：
  删掉即恢复内置默认；命令行传入的数据集路径始终优先；越界/类型不符/本机不存在的
  目录一律丢弃回退默认（`_sanitize`）。特征器变体合法性以
  `rvc.core.config.HUBERT_VARIANTS` 为白名单（向导/体检/存档清洗三处共用）。
- **存档变体与 `HUBERT_DEFAULT` 不一致是正常状态、不是坏档**：存档记的是「上次真的
  选了什么」，`HUBERT_DEFAULT` 只描述没有存档时的内置默认。用户有意选的变体
  **别当配置错误去"修"**。真正要防的只有：换机器/改默认后存档旧变体与本次想用的
  不一致，而向导回车会静默沿用它（三变体同为 768 维，**不报错只是音色发闷/咬字怪**）
  ——那时手工改存档。
- 两个存档文件都在 gitignore 里；路径单源 `rvc.runtime.paths.STATE_FILE` /
  `TRAIN_CLI_DEFAULTS_FILE`。
- **已移除参数的残留键兼容**：`params_from_dict` 只按当前 dataclass 字段取值，多余键
  天然忽略、再序列化时丢弃（如已移除的 `airflow`）。守卫测试：
  `test_from_dict_ignores_removed_airflow_key`。新增/移除字段无需写迁移代码。