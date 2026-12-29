"""管线单元契约 — 三处「静默算错」的回归锁定。

- engine.load_model 快路径必须同时比对 pth 与 hubert 变体（否则工具页选了 contentvec
  却沿用 chinese 特征器，音色发闷且无告警）
- 模型缓存 key 必须含文件身份（同名 pth 覆盖后要重新加载）
- formant 重采样核缓存的键必须含两侧频率（upp_res 可在不同 sr 下撞出同值）
- normalize_f0_to_coarse 的 torch 分支必须与 numpy 分支逐值等价，且不使用
  布尔掩码索引（数据依赖形状 → 每块强制同步 + 无法进 CUDA Graph）
"""
import math
import os
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from rvc.pipeline.pitch.postprocess import normalize_f0_to_coarse
from rvc.pipeline.synthesis import apply_formant_resample
from rvc.streaming.engine import VoiceEngine


def _bare_engine(pipeline, pth):
    """绕过 __init__（它会构造 RuntimeDeviceConfig，需要真 CUDA）。"""
    engine = VoiceEngine.__new__(VoiceEngine)
    engine.pipeline = pipeline
    engine.pth_path = pth
    engine.inference_cache = None
    engine._cfg = mock.Mock()
    engine._load_lock = threading.Lock()
    return engine


class TestLoadModelFastPath(unittest.TestCase):
    def test_same_pth_and_variant_hits_fast_path(self):
        pipeline = mock.Mock(model_sr=40000, hubert_variant="chinese")
        engine = _bare_engine(pipeline, "m.pth")
        with mock.patch("rvc.pipeline.pipeline.InferencePipeline") as ctor:
            self.assertEqual(engine.load_model("m.pth", hubert="chinese"), 40000)
            ctor.assert_not_called()

    def test_same_pth_different_variant_reloads(self):
        """实时页用 chinese 加载后，工具页切 contentvec 必须真的重新加载。"""
        pipeline = mock.Mock(model_sr=40000, hubert_variant="chinese")
        engine = _bare_engine(pipeline, "m.pth")
        with mock.patch("rvc.pipeline.pipeline.InferencePipeline") as ctor, \
                mock.patch("torch.cuda.empty_cache"), mock.patch("gc.collect"):
            ctor.return_value.model_sr = 40000
            engine.load_model("m.pth", hubert="contentvec")
            ctor.assert_called_once()
            self.assertEqual(ctor.call_args.kwargs["hubert"], "contentvec")

    def test_force_reloads_same_pth(self):
        pipeline = mock.Mock(model_sr=40000, hubert_variant="chinese")
        engine = _bare_engine(pipeline, "m.pth")
        with mock.patch("rvc.pipeline.pipeline.InferencePipeline") as ctor, \
                mock.patch("torch.cuda.empty_cache"), mock.patch("gc.collect"):
            ctor.return_value.model_sr = 40000
            engine.load_model("m.pth", force=True, hubert="chinese")
            ctor.assert_called_once()


class TestFormantResampleKernelCache(unittest.TestCase):
    def test_kernel_is_keyed_by_the_frequency_pair(self):
        """缓存键就是那对频率，不存在"同一个 orig 在不同 sr 下复用错核"。"""
        kernels = {}
        audio = torch.zeros(1, 4000)
        apply_formant_resample(audio, 21, 19, kernels, "cpu")
        apply_formant_resample(audio, 25, 19, kernels, "cpu")
        self.assertEqual(set(kernels), {(21, 19), (25, 19)})
        self.assertIsNot(kernels[(21, 19)], kernels[(25, 19)])

    def test_identity_when_frequencies_match(self):
        kernels = {}
        audio = torch.arange(8, dtype=torch.float32)
        out = apply_formant_resample(audio, 31, 31, kernels, "cpu")
        self.assertIs(out, audio)
        self.assertEqual(kernels, {})


class _FakeSynth:
    def __init__(self):
        self.removed = 0

    def remove_weight_norm(self):
        self.removed += 1


class _FakeBundle:
    def __init__(self):
        self.synthesizer = _FakeSynth()
        self.model_sr = 40000


class _FakeEntry:
    def __init__(self):
        self.lock = threading.RLock()


class _FakeGraphCache:
    """假图缓存（真 _GraphCache 需要 CUDA 才能捕获）。"""

    def __init__(self):
        self.lock = threading.RLock()
        self.entries = {("ns",): _FakeEntry()}


def _patched_load():
    """加载器替换为假实现的 patcher 列表（真加载需要权重）。"""
    return [
        mock.patch("rvc.pipeline.sessions.load_hubert"),
        mock.patch("rvc.pipeline.sessions.SynthesizerLoader"),
        mock.patch("rvc.pipeline.sessions.torch.cuda.is_available", return_value=False),
        mock.patch("rvc.pipeline.sessions.gc.collect"),
    ]


class TestModelSessionsCache(unittest.TestCase):
    """会话层缓存：命中要「零后处理 + 保留图缓存」，否则 LRU 等于白做。"""

    def setUp(self):
        from rvc.pipeline.cache import InferenceCache
        from rvc.pipeline.sessions import ModelSessions

        self.sessions = ModelSessions("cpu", InferenceCache())
        self._patchers = _patched_load()
        started = [p.start() for p in self._patchers]
        self.addCleanup(lambda: [p.stop() for p in self._patchers])
        self.hubert, self.loader = started[0], started[1]
        self.hubert.return_value = object()
        self.loader.return_value.load.return_value = _FakeBundle()

    def test_same_pth_loads_once_and_skips_post_processing(self):
        first = self.sessions.load("a.pth")
        second = self.sessions.load("a.pth")

        self.assertIs(first.synthesizer, second.synthesizer)
        self.assertEqual(self.loader.return_value.load.call_count, 1)
        self.assertEqual(self.hubert.call_count, 1)
        # reloaded=False → 不重复 remove_weight_norm
        self.assertEqual(first.synthesizer.removed, 1)

    def test_cache_hit_keeps_captured_graphs(self):
        first = self.sessions.load("a.pth")
        sentinel = _FakeGraphCache()
        first.synthesizer._rvc_cuda_graph_cache = sentinel

        second = self.sessions.load("a.pth")

        self.assertIs(getattr(second.synthesizer, "_rvc_cuda_graph_cache", None),
                      sentinel,
                      "切回已缓存模型时图缓存必须存活，不能被无条件 purge")

    def test_hubert_variant_change_reloads_only_hubert(self):
        self.sessions.load("a.pth", hubert_variant="chinese")
        sentinel = _FakeGraphCache()
        self.loader.return_value.load.return_value.synthesizer._rvc_cuda_graph_cache = sentinel

        self.sessions.load("a.pth", hubert_variant="contentvec")

        self.assertEqual(self.hubert.call_count, 2)
        self.assertEqual(self.loader.return_value.load.call_count, 1)
        self.assertIs(getattr(self.loader.return_value.load.return_value.synthesizer,
                              "_rvc_cuda_graph_cache", None), sentinel,
                      "只换 hubert 变体时合成器仍复用同一对象，图缓存同样不该被拆")


class TestModelFileIdentity(unittest.TestCase):
    """同名 pth 被覆盖后必须重新加载（缓存 key 含 mtime/size）。

    否则「换了模型但声音没变」是无声故障：LRU 命中旧权重，日志一切正常。
    """

    def setUp(self):
        import tempfile

        from rvc.pipeline.cache import InferenceCache
        from rvc.pipeline.sessions import ModelSessions

        self.sessions = ModelSessions("cpu", InferenceCache())
        self._patchers = _patched_load()
        started = [p.start() for p in self._patchers]
        self.addCleanup(lambda: [p.stop() for p in self._patchers])
        started[0].return_value = object()
        self.loader = started[1]
        self.loader.return_value.load.side_effect = lambda _p: _FakeBundle()
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.path = str(Path(self.tmp) / "m.pth")
        Path(self.path).write_bytes(b"v1")

    def test_overwrite_triggers_reload(self):
        first = self.sessions.load(self.path)
        self.sessions.load(self.path)
        self.assertEqual(self.loader.return_value.load.call_count, 1,
                         "同一文件重复加载应命中缓存")

        Path(self.path).write_bytes(b"v2-different")
        os.utime(self.path, ns=(1, 1))          # 确保 mtime 变化可观测
        second = self.sessions.load(self.path)

        self.assertEqual(self.loader.return_value.load.call_count, 2,
                         "文件被覆盖后必须重新加载，不能命中旧权重")
        self.assertIsNot(first.synthesizer, second.synthesizer)

    def test_missing_file_does_not_crash_key(self):
        """文件不存在时 stamp=None，键仍可构造（错误留给加载器抛）。"""
        self.sessions.load(str(Path(self.tmp) / "nope.pth"))
        self.assertEqual(self.loader.return_value.load.call_count, 1)


class TestInferenceCacheEviction(unittest.TestCase):
    def test_evicted_bundle_loses_graph_cache(self):
        from rvc.pipeline.cache import InferenceCache

        cache = InferenceCache()
        bundles = [_FakeBundle() for _ in range(3)]   # synthesizer 槽位只留 2 个
        with mock.patch("rvc.runtime.graph.gc.collect"), \
                mock.patch("rvc.runtime.graph.torch.cuda.is_available", return_value=False):
            for index, bundle in enumerate(bundles):
                bundle.synthesizer._rvc_cuda_graph_cache = _FakeGraphCache()
                cache.set_synthesizer(("cpu", True, f"{index}.pth"), bundle)

        self.assertIsNone(cache.get_synthesizer(("cpu", True, "0.pth")))
        self.assertFalse(hasattr(bundles[0].synthesizer, "_rvc_cuda_graph_cache"),
                         "被淘汰的模型必须显式回收图缓存，不能留给 GC")
        self.assertTrue(hasattr(bundles[2].synthesizer, "_rvc_cuda_graph_cache"))


class TestNormalizeF0ToCoarse(unittest.TestCase):
    def _f0(self):
        rng = np.random.default_rng(7)
        return np.concatenate([
            np.zeros(16, dtype=np.float32),
            rng.uniform(40, 900, 200).astype(np.float32),
            np.array([0.0, np.nan, np.inf, -5.0], dtype=np.float32),
        ])

    def test_torch_matches_numpy_branch(self):
        f0 = self._f0()
        expected = normalize_f0_to_coarse(f0)
        got = normalize_f0_to_coarse(torch.from_numpy(f0)).numpy()
        self.assertTrue(np.array_equal(expected, got))

    def test_unvoiced_maps_to_one_and_range_clamped(self):
        out = normalize_f0_to_coarse(torch.from_numpy(self._f0())).numpy()
        self.assertEqual(out[:3].tolist(), [1, 1, 1])
        self.assertGreaterEqual(int(out.min()), 1)
        self.assertLessEqual(int(out.max()), 255)

    def test_no_boolean_mask_indexing(self):
        """布尔掩码索引会引入数据依赖形状，这里是「不许写」的硬约束。"""
        import inspect

        from rvc.pipeline.pitch import postprocess

        src = inspect.getsource(postprocess.normalize_f0_to_coarse)
        # 去掉注释行再检查（注释里为了解释禁令会提到 [voiced] 的写法）
        code = "\n".join(
            line for line in src.splitlines() if not line.lstrip().startswith("#")
        )
        torch_branch = code.split("else:", 1)[0]
        self.assertNotIn("[voiced]", torch_branch.replace(" ", ""))


class TestPitchMapBackends(unittest.TestCase):
    """音域映射双后端收敛成一份实现后，两条路径必须仍然等价。"""

    def _f0(self):
        rng = np.random.default_rng(11)
        return np.concatenate([
            np.zeros(5, dtype=np.float32),          # 清音帧
            rng.uniform(50, 900, 120).astype(np.float32),
        ])

    def test_torch_matches_numpy(self):
        from rvc.pipeline.pitch.postprocess import apply_pitch_map

        f0 = self._f0()
        expected = apply_pitch_map(f0, 60, 720, 160, 720)
        got = apply_pitch_map(torch.from_numpy(f0), 60, 720, 160, 720).numpy()
        np.testing.assert_allclose(got, expected, rtol=1e-5)

    def test_out_of_range_ends_handled_differently(self):
        """低端正帧钳到 dst_min，高端越界饱和，原始清音保持 0。"""
        from rvc.pipeline.pitch.postprocess import apply_pitch_map

        f0 = self._f0()
        out = apply_pitch_map(f0, 60, 720, 160, 720)
        self.assertTrue(np.all(out[:5] == 0), "清音帧必须保持 0，不能被映射成有声")
        below = (f0 > 0) & (f0 < 60)
        self.assertTrue(np.allclose(out[below], 160.0, atol=1e-3),
                        "低端正帧必须钳到 dst_min（src_min 的映射值）")
        above = f0 > 720
        self.assertTrue(np.all(out[above] > 0), "高端越界不许转清音——会变成嘶哑气声")
        self.assertTrue(np.all(out[above] <= 720.0 + 1e-3), "高端越界必须停在 dst_max 以内")
        in_range = (f0 >= 60) & (f0 <= 720)
        self.assertGreaterEqual(float(out[in_range].min()), 160.0 - 1e-3)
        self.assertLessEqual(float(out.max()), 720.0 + 1e-3)

    def test_invalid_range_raises(self):
        from rvc.pipeline.pitch.postprocess import apply_pitch_map

        f0 = torch.linspace(100, 200, 8)
        with self.assertRaises(ValueError):
            apply_pitch_map(f0, 720, 60, 160, 720)
        with self.assertRaises(ValueError):
            apply_pitch_map(f0, 60, 720, 720, 160)

    def test_constants_cached_per_device(self):
        from rvc.pipeline.pitch import postprocess

        postprocess._pitch_map_tensor_cache.clear()
        f0 = torch.linspace(100, 200, 8)
        postprocess.apply_pitch_map(f0, 60, 720, 160, 720)
        postprocess.apply_pitch_map(f0, 60, 720, 160, 720)
        self.assertEqual(len(postprocess._pitch_map_tensor_cache), 1,
                         "同参数同设备只该有一份常量张量")


class TestFormantRestartSemantics(unittest.TestCase):
    """性别因子（formant）下次启动生效，运行中只回放已捕获的图。

    formant 经 return_length2 决定合成器输出形状，每换一个整数帧数就是另一张图；
    全量程档位由 prewarm_formant 在流启动前预捕获（实测每档 0.19~0.30s），
    运行中没有任何切档抓图路径——改值由 GUI 停止转换，下次启动生效。

    配置（runtime_params）与运行态（state）之间没有隐式同步：改配置不会
    悄悄改运行态，新值只在下一次 init_processing（启动）时被读取。
    """

    def _runner(self, formant: float = 0.0):
        from types import SimpleNamespace

        from rvc.core.config import InferenceParams
        from rvc.pipeline.context import InferenceContext
        from rvc.pipeline.state import EngineState
        from rvc.streaming.runner import InferenceRunner

        params = InferenceParams()
        params.voice.formant = formant
        pipeline = mock.Mock()
        pipeline.state = EngineState(device="cpu")
        # 确定性场预生成需要真实形状来源：给最小可用的假模型
        pipeline.state.synthesizer = SimpleNamespace(
            inter_channels=8, dec=SimpleNamespace(upp=4))
        pipeline.state.hubert_model = SimpleNamespace(config=SimpleNamespace(
            conv_kernel=[10, 3, 3, 3, 3, 2, 2], conv_stride=[5, 2, 2, 2, 2, 2, 2]))
        pipeline.ctx = InferenceContext()
        runner = InferenceRunner(pipeline, params)
        runner.init_processing(40000, 0.25, 0.05, 0.05, 1, 40000)
        return runner, params

    def test_formant_factor_initialized_from_config(self):
        runner, _ = self._runner(1.5)
        self.assertAlmostEqual(runner.state.formant_factor, 2 ** (1.5 / 12), places=6)

    def test_config_change_alone_does_not_touch_state(self):
        """拖滑块只写 runtime_params；运行态要等下次启动（init_processing）才取新值。"""
        runner, params = self._runner(1.5)
        before = runner.state.formant_factor
        params.voice.formant = -2.5
        self.assertEqual(runner.state.formant_factor, before)

    def test_stage_formant_uses_upstream_resample_freqs(self):
        """上游公式：upp_res=floor(factor*sr/100)，在模型采样率域重采样。"""
        from rvc.pipeline.synthesis import formant_resample_freqs, quantize_formant_frames

        runner, _ = self._runner(2.5)
        state = runner.state
        state.formant_factor = 2 ** (2.5 / 12)
        rl2 = quantize_formant_frames(state.return_length, state.formant_factor)
        self.assertNotEqual(rl2, state.return_length,
                            "2.5 半音必须真的换档，否则测不到拉伸")
        runner.ctx.return_length2 = rl2
        orig, new = formant_resample_freqs(state.formant_factor, state.model_sr)
        need = state.return_length * orig
        out = runner._stage_formant(torch.ones(need))
        self.assertEqual(out.shape[0], state.return_length * new,
                         "模型率域重采样后应回到 return_length * (sr // 100) 样本")

    def test_stage_formant_is_identity_when_neutral(self):
        runner, _ = self._runner(0.0)
        state = runner.state
        state.formant_factor = 1.0
        runner.ctx.return_length2 = state.return_length
        expected = state.return_length * (state.model_sr // 100)
        infer = torch.zeros(expected)
        self.assertIs(runner._stage_formant(infer), infer)


class TestFormantMatchesUpstream(unittest.TestCase):
    """formant 后处理按上游 rtrvc.py：F0 提取偏移 key-formant，pitchf 再乘
    return_length2 / return_length。"""

    def _outputs(self, formant_factor: float):
        from rvc.core.config import InferenceParams
        from rvc.pipeline.context import InferenceContext
        from rvc.pipeline.pipeline import InferencePipeline
        from rvc.pipeline.state import EngineState
        from rvc.pipeline.synthesis import quantize_formant_frames

        pipe = InferencePipeline.__new__(InferencePipeline)
        pipe.state = EngineState(device="cpu")
        pipe.state.return_length = 31
        pipe.state.formant_factor = formant_factor
        pipe.ctx = InferenceContext()
        pipe.ctx.reset(InferenceParams())
        pipe.ctx.return_length2 = quantize_formant_frames(31, formant_factor)
        pipe.ctx.f0_raw = torch.full((1, 16), 200.0)
        pitch, pitchf = pipe._stage_postprocess_f0(pipe.ctx)
        return pitch, pitchf

    def test_pitchf_is_scaled_by_return_length2_ratio(self):
        base_pitch, base_pitchf = self._outputs(1.0)
        factor = 2 ** (2.0 / 12)
        pitch, pitchf = self._outputs(factor)
        from rvc.pipeline.synthesis import quantize_formant_frames
        rl2 = quantize_formant_frames(31, factor)
        expected = base_pitchf * (rl2 / (31 * factor))
        torch.testing.assert_close(pitchf, expected)
        self.assertLess(int(pitch[0, 0]), int(base_pitch[0, 0]),
                        "离散 bins 应体现 key - formant_shift 的压低")


class TestNoLiveFormantPath(unittest.TestCase):
    """运行中切档抓图路径已整体移除：engine/runner 都不再暴露 formant 实时写入点。

    formant 改为下次启动生效后，任何「运行中改 state.formant_factor」的通路
    都可能让音频回调撞上未捕获的图（一次 ~1s 断音）。这里把「没有这条路」
    钉成契约，防止实时下发接口被顺手加回来。
    """

    def test_engine_has_no_live_setter(self):
        engine = _bare_engine(mock.Mock(), "x.pth")
        self.assertFalse(hasattr(engine, "set_formant"))

    def test_runner_has_no_live_setter(self):
        from rvc.streaming.runner import InferenceRunner
        self.assertFalse(hasattr(InferenceRunner, "set_formant_factor"))


class TestRunnerPrewarmWiring(unittest.TestCase):
    """只有实时的 runner 需要预捕获 formant 图；离线一次转换只用一个档位。"""

    def _make(self, **kwargs):
        engine = _bare_engine(mock.Mock(model_sr=40000), "x.pth")
        engine.runtime_params = mock.Mock()
        engine.runtime_params.voice.formant = 1.5
        with mock.patch("rvc.streaming.engine.InferenceRunner") as ctor, \
                mock.patch("torch.cuda.is_available", return_value=False):
            engine._make_runner(40000, 1, 0.25, 0.05, 2.5, 40000, **kwargs)
            return ctor.return_value

    def test_realtime_prewarms_full_range(self):
        from rvc.core.config import FORMANT_MAX, FORMANT_MIN
        runner = self._make(reset_buffers=True, prewarm_formant=True)
        runner.warmup.assert_called_once()
        # 全量程预捕获：formant 下次启动才生效，运行中只回放，每一档都得备好。
        runner.prewarm_formant.assert_called_once_with(FORMANT_MIN, FORMANT_MAX)

    def test_offline_skips_prewarm(self):
        runner = self._make(reset_buffers=False)
        self.assertFalse(runner.prewarm_formant.called)


class TestFormantPrewarmCoverage(unittest.TestCase):
    """预捕获必须覆盖滑条上的每一个位置，否则拖动时仍会在回调线程补捕获。"""

    def test_formant_frames_use_upstream_ceil(self):
        """上游 return_length2 = ceil(return_length * factor)。"""
        from rvc.pipeline.synthesis import quantize_formant_frames
        for rl in (11, 16, 31, 47):
            self.assertEqual(quantize_formant_frames(rl, 1.0), rl)
            factor = 2.0 ** (2.5 / 12.0)
            self.assertEqual(quantize_formant_frames(rl, factor),
                             math.ceil(rl * factor))

    def test_resample_freqs_match_upstream_formula(self):
        """上游 upp_res = floor(factor * sr // 100)，new = sr // 100。"""
        from rvc.pipeline.synthesis import formant_resample_freqs
        for sr in (40000, 48000):
            for semitone in (-2.5, -1.0, 0.0, 1.1, 2.5):
                factor = 2.0 ** (semitone / 12.0)
                upp_res, new = formant_resample_freqs(factor, sr)
                self.assertEqual(upp_res, int(math.floor(factor * sr // 100)))
                self.assertEqual(new, sr // 100)
            self.assertEqual(*formant_resample_freqs(1.0, sr))

    def test_every_slider_position_hits_a_prewarmed_slot(self):
        from rvc.core.config import FORMANT_MAX, FORMANT_MIN
        from rvc.pipeline.synthesis import quantize_formant_frames

        return_length = 31
        steps = 101  # 滑条 -2.5..2.5，步长 0.05
        positions = [FORMANT_MIN + i * (FORMANT_MAX - FORMANT_MIN) / (steps - 1)
                     for i in range(steps)]
        needed = {quantize_formant_frames(return_length, 2 ** (f / 12)) for f in positions}
        lo = quantize_formant_frames(return_length, 2 ** (FORMANT_MIN / 12))
        hi = quantize_formant_frames(return_length, 2 ** (FORMANT_MAX / 12))
        self.assertLessEqual(needed, set(range(lo, hi + 1)),
                             "预捕获的量程必须盖住滑条能取到的全部档位")
        self.assertGreater(len(needed), 1, "量程两端不该落在同一张图上")


class TestInputPitchTelemetry(unittest.TestCase):
    """音高遥测必须是「读缓存」，不能由 GUI 触发 GPU 同步。

    每读一次 `.item()` 就是一次队列排空；GUI 想刷多快就得付出多少同步代价。
    数值改由音频线程在写完主输出（队列已排空）时取回成 float，GUI 只读它。
    """

    def test_reads_cached_float(self):
        engine = _bare_engine(mock.Mock(), "x.pth")
        engine._runner = mock.Mock()
        engine._runner.state.input_pitch_hz = 123.4
        self.assertEqual(engine.input_pitch, 123.4)

    def test_no_runner_returns_zero(self):
        engine = _bare_engine(mock.Mock(), "x.pth")
        engine._runner = None
        self.assertEqual(engine.input_pitch, 0.0)

    def test_uses_only_current_consumption_window(self):
        """遥测音高只看当前消费窗，锚点/历史语音不能把静音显示成固定音高。"""
        from rvc.core.config import InferenceParams
        from rvc.pipeline.context import InferenceContext
        from rvc.pipeline.pipeline import InferencePipeline
        from rvc.pipeline.state import EngineState

        pipe = InferencePipeline.__new__(InferencePipeline)
        pipe.state = EngineState(device="cpu")
        pipe.state.skip_head = 500
        pipe.state.return_length = 11
        pipe.state.formant_factor = 1.0
        pipe.ctx = InferenceContext()
        pipe.ctx.reset(InferenceParams())
        pipe.ctx.return_length2 = 11

        f0_raw = torch.zeros(1, 516)
        f0_raw[0, :200] = 112.0  # 最旧端锚点
        f0_raw[0, 500:511] = 220.0  # 当前消费窗
        pipe.ctx.f0_raw = f0_raw
        pipe._stage_postprocess_f0(pipe.ctx)
        pitch_sum, pitch_count = pipe.state.last_input_pitch_gpu
        self.assertEqual(int(pitch_count), 11)
        self.assertAlmostEqual(float(pitch_sum / pitch_count), 220.0, places=3)

        # 静音：只有锚点非零，消费窗全 0 → 应报无音高
        f0_raw[0, 500:511] = 0.0
        pipe.ctx.f0_raw = f0_raw
        pipe._stage_postprocess_f0(pipe.ctx)
        _, pitch_count = pipe.state.last_input_pitch_gpu
        self.assertEqual(int(pitch_count), 0)


class TestMelScaleBranches(unittest.TestCase):
    """mel 刻度：htk=True 与 htk=False **不等价**，各自对齐自己的调用方。

    - `htk=True` = HTK 刻度，RMVPE 官方权重按 `librosa.filters.mel(..., htk=True)` 训练；
    - `htk=False` = Slaney 刻度（1kHz 以下线性），上游训练侧 `mel_processing.py`
      用的是 librosa **默认**口径。

    所以两个调用点取不同刻度是有意的：训练侧对齐上游损失口径，推理侧对齐 RMVPE
    权重。别"顺手统一"——统一任意一边都会让对应那一边失真。
    """

    def test_htk_true_matches_librosa(self):
        """htk=True 必须与 librosa 一致（RMVPE 官方权重按此训练）。"""
        try:
            import librosa
        except ImportError:
            self.skipTest("librosa 未安装")
        from rvc.dsp.mel import mel_filter_bank

        sr, n_fft, n_mels = 16000, 1024, 128
        ours = mel_filter_bank(sr=sr, n_fft=n_fft, n_mels=n_mels,
                               fmin=30.0, fmax=8000.0, htk=True)
        lib = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels,
                                  fmin=30.0, fmax=8000.0, htk=True)
        np.testing.assert_allclose(ours, lib, atol=1e-6,
                                   err_msg="htk=True 与 librosa 不再一致")

    def test_slaney_matches_librosa_default(self):
        """htk=False 必须与 librosa 默认（Slaney）一致——训练侧损失口径依赖它。"""
        try:
            import librosa
        except ImportError:
            self.skipTest("librosa 未安装")
        from rvc.dsp.mel import mel_filter_bank

        for sr, n_fft, n_mels, fmin, fmax in (
            (40000, 2048, 125, 0.0, None),
            (48000, 2048, 128, 0.0, None),
            (16000, 1024, 128, 30.0, 8000.0),
        ):
            with self.subTest(sr=sr, n_mels=n_mels):
                ours = mel_filter_bank(sr=sr, n_fft=n_fft, n_mels=n_mels,
                                       fmin=fmin, fmax=fmax, htk=False)
                lib = librosa.filters.mel(sr=sr, n_fft=n_fft, n_mels=n_mels,
                                          fmin=fmin, fmax=fmax)
                np.testing.assert_allclose(
                    ours, lib, atol=1e-6, rtol=0,
                    err_msg="htk=False 与 librosa 默认（Slaney）不一致")

    def test_two_branches_are_not_interchangeable(self):
        """两个刻度必须真的不同；若哪天相等了，说明 Slaney 实现被改回了 HTK。"""
        from rvc.dsp.mel import mel_filter_bank

        kw = dict(sr=16000, n_fft=1024, n_mels=128, fmin=30.0, fmax=8000.0)
        a = mel_filter_bank(**kw, htk=True)
        b = mel_filter_bank(**kw, htk=False)
        self.assertGreater(float(np.abs(a - b).max()), 1e-3,
                           "两个刻度变成同一个了：训练侧损失口径会与上游不一致")

    def test_unsupported_norm_raises(self):
        from rvc.dsp.mel import mel_filter_bank

        with self.assertRaises(ValueError):
            mel_filter_bank(sr=16000, n_fft=1024, n_mels=128, norm="none")


if __name__ == "__main__":
    unittest.main()
