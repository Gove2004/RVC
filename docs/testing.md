# 测试体系与质量门

## 运行方式

- 命令：`.venv/Scripts/python.exe -m unittest discover -s tests`
- **stdlib unittest，不用 pytest，不写 conftest**。全部用例无需 GPU、无需模型权重。
- 用例总数**不写死**，现场取：
  `.venv/Scripts/python.exe -c "import unittest; print(unittest.defaultTestLoader.discover('tests').countTestCases())"`
  （全量耗时大头是真实 checkpoint 用例 `test_state_dict_keys`、
  `test_train_pipeline_contracts`，纯函数契约部分秒级）。
- 单文件：`.venv/Scripts/python.exe -m unittest tests.test_xxx`；单例：`... tests.test_xxx.TestClass.test_method`。

## 静态质量门守卫（import 期无症状的缺陷靠它们撞见）

- **分层守卫** `tests/test_layering.py`：AST 静态检查八层单向依赖（规则本体见
  [architecture.md](architecture.md)），含变异验证（故意加一条反向依赖必须被抓）。
  **已知盲区**：`gui/state/bindings.py` 模块级 `import rvc.core.config` 是传递依赖，AST 看不到。
- **未绑定全局名守卫** `tests/test_no_undefined_names.py`：用 `symtable` 检查
  「函数体引用了模块中未绑定的全局名」。这类缺陷 import 阶段无症状、只在调用时抛
  NameError。已踩两次：`rvc/train/cli/defaults.py` 漏 `load_json_or_default` import
  （向导预填必崩）、`gui/configs/config.py` 漏 `import json`（`save_config` 必崩且被
  `_tray_quit` 的 try/except 吞掉 → 用户设置静默全丢）。当前基线 0 处。
- 新包必须登记进 `test_layering.py` 的 `RANKS`，否则分层守卫覆盖不到。

## 契约测试索引（改对应代码前先看锁在哪）

| 契约 | 测试 |  owning 文档 |
|---|---|---|
| 16k 重采样只写当前块 | `test_streaming_buffers.py::test_16k_write_only_touches_current_block` | [realtime-pipeline.md](realtime-pipeline.md) |
| 移除键存档兼容（airflow） | `test_config_roundtrip.py::test_from_dict_ignores_removed_airflow_key` | [parameters.md](parameters.md) |
| 原子写 + 退避重试 | `test_atomic.py` | [training.md](training.md) |
| 离散 pitch bin 对齐上游 | `test_pitch_map.py::TestCoarseF0MatchesUpstream`（1200 频点逐值） | [training.md](training.md) |
| mel 刻度两套口径各自对齐 | `test_pipeline_units.py::TestMelScaleBranches`（与 librosa HTK / 默认逐值） | [training.md](training.md) |
| 固定噪声场形状 | `test_noise_z_shape.py` | [realtime-pipeline.md](realtime-pipeline.md) |
| 噪声场随内容滚动（z/激励/相位） | `test_noise_field_roll.py` | [realtime-pipeline.md](realtime-pipeline.md) |
| 只接受带 F0 的模型 | `test_state_dict_keys.py::TestOnlyF0ModelsAccepted` | [architecture.md](architecture.md) |
| 音域映射无效参数必须报错 | `test_pitch_map.py::TestPitchMap::test_invalid_params_raise` | [realtime-pipeline.md](realtime-pipeline.md) |
| 低端越界转清音、高端越界饱和不超限 | `test_pitch_map.py::TestPitchMap` 的 `test_below_src_min_becomes_unvoiced` / `test_output_never_exceeds_dst_max` / `test_above_src_max_saturates_monotonically` | [realtime-pipeline.md](realtime-pipeline.md) |
| 中值滤波不清掉清音帧、不看未来 | `test_pitch_map.py::TestMedianFilterF0` | [realtime-pipeline.md](realtime-pipeline.md) |
| F0 两个输出共用插值轨道 | `test_pitch_map.py::TestPostprocessTwoOutputs`、`TestInterpolateUnvoiced` | [realtime-pipeline.md](realtime-pipeline.md) |
| formant 取整/预捕获覆盖 | `test_pipeline_units.py::TestFormantPrewarmCoverage`、`test_streaming_buffers.py` | [realtime-pipeline.md](realtime-pipeline.md) |
| 消费窗不超出特征帧数 | `test_streaming_buffers.py::TestWindowFitsInFeatureFrames` | [realtime-pipeline.md](realtime-pipeline.md) |
| 加载中可切原声 | `test_gui_smoke.py::TestModeToggleLoadingState`、`TestPassthroughDuringLoading` | [gui.md](gui.md) |
| 状态栏优先级与回落 | `test_status_line.py::TestStatusLinePriority` | [gui.md](gui.md) |
| 工具页不再有页内提示行 | `test_gui_smoke.py::TestToolsTab::test_page_has_no_status_row` | [gui.md](gui.md) |
| GradScaler 初始倍率 | `test_train_pipeline_contracts.py::TestGradScalerInitScale` | [training.md](training.md) |
| 续训 lr 不多衰减 | `test_train_pipeline_contracts.py::TestLrScheduleAcrossResume` | [training.md](training.md) |
| scaler 状态进 checkpoint | `test_train_pipeline_contracts.py::TestGradScalerStateSurvivesResume` | [training.md](training.md) |
| 上游 checkpoint 续训 | `test_train_resume.py`（键名 / iteration / 参数注册顺序） | [training.md](training.md) |
| SineGen 可训练 | `test_train_pipeline_contracts.py::TestSineGenStaysTrainable` | [training.md](training.md) |
| 正弦相位 fp32 精度 | `test_train_pipeline_contracts.py::TestSineGenPhasePrecision` | [realtime-pipeline.md](realtime-pipeline.md) |
| F0 阈值走图输入张量 | `test_train_pipeline_contracts.py::TestThresholdAsGraphInput` | [realtime-pipeline.md](realtime-pipeline.md) |
| worker 恒 spawn | `test_train_dataset.py::test_workers_always_use_spawn` | [training.md](training.md) |
| RMVPE 解码对齐上游 | `test_rmvpe_decode.py`（独立重写的 numpy 实现比对） | [measurements.md](measurements.md) |
| HuBERT 复刻逐位等价 | `test_hubert_replica.py` | [assets.md](assets.md) |
| 变体白名单/接线 | `test_hubert_variant.py` | [training.md](training.md) |
| 推理侧无精度开关 | `test_half_precision_only.py`（源码里不许再出现 is_half） | [assets.md](assets.md) |
| 后台预暖签名命中 | `test_engine_prewarm.py` | [realtime-pipeline.md](realtime-pipeline.md) |
| 离线裁剪量 = 缓冲几何隐含延迟 | `test_streaming_offline.py::TestCropMatchesBufferGeometry`（几何推导延迟 + 脉冲对齐，改 16k 缓冲预留口径会真失败） | [realtime-pipeline.md](realtime-pipeline.md) |
| 离线转换 / 预暖 / setup 互斥与报错口径 | `test_streaming_offline.py::TestProcessFileNotReentrant` | [realtime-pipeline.md](realtime-pipeline.md) |
| SOLA/效果链边界 | `test_sola_effects.py` | [measurements.md](measurements.md) |
| 图缓存签名/回收 | `test_runtime_graph_cache.py` | [realtime-pipeline.md](realtime-pipeline.md) |

（测试名以文件实际为准；上表是导航，不是 exhaustive 清单。）

## 覆盖边界（单测撞不到的层）

- 用例覆盖纯函数契约、数值契约、静态守卫、存档往返、缓冲几何。
- **覆盖不到「必崩缺陷」那一层**：真实模型端到端、GUI 实机启动、训练全链路。
  端到端验证脚本没有存档，验训练按 [training.md](training.md) 协作口径重建最小链路
  （合成素材 → 预处理 → F0 → 特征 → filelist → 2 epoch → 导出 → 续训）。
- GUI 离屏构造有限制（`QGuiApplication`/`QApplication` 未建时部分控件不可用），
  启动类验证靠用户实机，其余用 `MainWindow.__new__` 桩。

## 环境性失败签名（别当代码回归）

- **大面积 error 且集中在 atomic/config/checkpoint 类** ⇒ 多半是 `tempfile` 落到
  不可写的 `%TEMP%`：`tests/` 全走 `tempfile`，该目录不可写时所有用临时目录的用例
  一起炸，被测代码一行没动。**先查 `%TEMP%` 可写性**，绕开验证：把 `TEMP`/`TMP`
  指到可写目录再跑。详见 [conventions.md](conventions.md)。
- 递归 grep 整个仓库会因 `.venv` 挂住，用 Grep 工具并限定路径。