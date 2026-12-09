"""rvc.pipeline.pitch.postprocess — 音域映射与中值滤波的核心语义。

关键契约（用户裁定，勿动）：
- 半音尺度映射，主体段按常数斜率 k 缩放（k<1 时压缩——刻意的变声效果）
- **低端**越界（f0 < src_min）转 0：那批帧多是气声被 RMVPE 报成的低频伪影，
  钳制会把它们压成一个低频嗡鸣
- **高端**越界（f0 > src_max）指数饱和到 dst_max，不清零也不钳制：清零让谐波
  变成噪声激励（整段嘶哑），钳制让整段恒定在一个频率（机械单音），折八度是
  12 半音跳变（跑调）。饱和保留「音还在往上走但走不动了」，且恒不越过
  dst_max，所以永远不会给模型喂超限音高
- 清音帧（0）全程保持 0：`SineGen` 靠它切噪声激励，清音插值会让擦音变正弦
"""
import math
import unittest

import torch

from rvc.dsp.hz_midi import hz_to_midi, midi_to_hz
from rvc.pipeline.pitch.postprocess import (
    PITCH_MAP_TAIL_ROOM_HZ,
    apply_pitch_map,
    interpolate_unvoiced,
    knee_hz_to_semitones,
    median_filter_f0,
)


def _tail_top(dst_max, knee_hz=PITCH_MAP_TAIL_ROOM_HZ):
    """主体段顶端（src_max 的映射值）——dst_max 往下让出 knee_hz。"""
    return float(midi_to_hz(
        hz_to_midi(torch.tensor(dst_max)) - knee_hz_to_semitones(knee_hz, dst_max)))


class TestPitchMap(unittest.TestCase):
    def test_output_never_exceeds_dst_max(self):
        """任意大的 f0 都不能映射到 dst_max 以上——这是「模型超限」的唯一防线。"""
        f0 = torch.tensor([700.0, 1200.0, 2400.0, 8000.0, 20000.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        self.assertTrue(bool((out <= 720.0 + 1e-2).all()),
                        f"映射结果越过 dst_max：{out.tolist()}")

    def test_above_src_max_saturates_monotonically(self):
        """高端越界：不清零、不恒定，逐帧严格递增且趋近 dst_max。

        恒定（钳制）会让整段高音变成同一个音；清零会让它变成气声——两者都
        能被「值都相等」或「值等于 0」检测出来。
        """
        f0 = torch.tensor([640.0, 700.0, 800.0, 1000.0, 1400.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        self.assertTrue(bool((out > 0).all()), "高端越界不许转清音")
        self.assertTrue(bool((out[1:] > out[:-1]).all()), "高端越界必须保持单调上升")
        # 饱和段总共只有「上尾余量」那么宽（约 60Hz），能爬掉四成以上就说明
        # 它还在动；恒定值（钳制）会在这里差 0
        tail_room_hz = 720.0 - _tail_top(720.0)
        self.assertGreater(float(out[-1]) - float(out[0]), 0.4 * tail_room_hz,
                           "饱和段几乎不动，等于钳制")

    def test_tail_is_continuous_with_body(self):
        """src_max 处值与斜率连续：一帧之差不能跳变（跳变 = 咔哒声）。"""
        f0 = torch.tensor([640.0, 640.5])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        step_semitones = math.log2(float(out[1]) / float(out[0])) * 12
        self.assertLess(step_semitones, 0.05,
                        "边界处斜率不连续，高音起止会有一声咔")

    def test_interval_scaled_by_constant_slope(self):
        # 设计行为：半音尺度线性映射，音程按常数斜率 k 缩放（k<1 时压缩——
        # 用户明确裁定保留该效果，勿以修 bug 名义改动）
        f0 = torch.tensor([200.0, 400.0])  # 相距 12 半音
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        dist_in = 12.0
        dist_out = math.log2(float(out[1]) / float(out[0])) * 12
        k = ((float(hz_to_midi(torch.tensor(720.0)))
              - knee_hz_to_semitones(PITCH_MAP_TAIL_ROOM_HZ, 720.0))
             - float(hz_to_midi(torch.tensor(120.0)))) / (
            float(hz_to_midi(torch.tensor(640.0))) - float(hz_to_midi(torch.tensor(40.0))))
        self.assertAlmostEqual(dist_out, dist_in * k, places=3)

    def test_below_src_min_becomes_unvoiced(self):
        """低于 src_min 的帧转 0，不再钳到 dst_min。"""
        f0 = torch.tensor([10.0, 20.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        for v in out:
            self.assertEqual(float(v), 0.0)

    def test_boundaries_themselves_stay_voiced(self):
        """恰在 src_min / src_max 上的帧必须是浊音，不能被判成越界。

        判据故意用 ratio 而不是「映射后的 Hz 比边界」：后者受浮点误差影响，
        边界帧会时而被判越界，表现为长音起止处的随机断音。
        """
        f0 = torch.tensor([40.0, 640.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        self.assertAlmostEqual(float(out[0]), 120.0, places=3)
        self.assertAlmostEqual(float(out[1]), _tail_top(720.0), places=2)

    def test_numpy_and_torch_match(self):
        """两个后端逐值一致——推理走 torch、离线/训练走 numpy，口径只能有一份。"""
        import numpy as np

        values = [0.0, 30.0, 40.0, 300.0, 640.0, 700.0, 900.0, 2000.0]
        # 两条分支都要对：拐点 > 0 走指数饱和，拐点 0 走硬钳制
        for knee in (PITCH_MAP_TAIL_ROOM_HZ, 0.0, 120.0):
            with self.subTest(knee=knee):
                args = (40.0, 640.0, 120.0, 720.0, knee)
                got_t = apply_pitch_map(torch.tensor(values), *args).numpy()
                got_n = np.asarray(apply_pitch_map(np.array(values, dtype=np.float32), *args))
                np.testing.assert_allclose(got_t, got_n, rtol=1e-5, atol=1e-4)

    def test_narrow_dst_shrinks_tail_room(self):
        """目标音域很窄时余量按比例收缩，主体段宽度不能被吃成 0 或负数。"""
        f0 = torch.tensor([40.0, 640.0, 2000.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 130.0)
        self.assertTrue(bool((out > 0).all()))
        self.assertTrue(bool((out <= 130.0 + 1e-2).all()))
        self.assertGreater(float(out[1]), float(out[0]),
                           "余量没收缩，主体段被压成零宽度")

    def test_fry_registers_become_unvoiced(self):
        """气泡音段（30~60Hz，低于 src_min）转清音，而不是全落到 dst_min。

        这类帧多是气声被 RMVPE 报成的低频伪影，本来就是清音。
        """
        fry = torch.tensor([30.0, 40.0, 50.0, 60.0])
        out = apply_pitch_map(fry, 80.0, 640.0, 180.0, 800.0)
        for v in out:
            self.assertEqual(float(v), 0.0)

    def test_uv_frames_stay_zero(self):
        f0 = torch.tensor([0.0, 200.0, 0.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 720.0)
        self.assertEqual(float(out[0]), 0.0)
        self.assertEqual(float(out[2]), 0.0)

    def test_invalid_params_raise(self):
        f0 = torch.tensor([200.0])
        with self.assertRaises(ValueError):
            apply_pitch_map(f0, 640.0, 40.0, 120.0, 720.0)  # src 倒置


class TestPitchMapKnee(unittest.TestCase):
    """拐点（上尾余量，单位 Hz）可调：默认值复现常量行为，0 退化成硬钳制。

    这个旋钮同时改两件事——主体段顶端停在 dst_max 以下多少、上尾要多长跨度
    才逼近 dst_max——所以两个量必须一起验证，只测其中一个会让「拐点调了但
    斜率没跟着变」这种半拉子实现通过。

    单位是 Hz 而不是半音：用户调的是「顶端还留多少赫兹」，所以 60 在 720 上
    必须正好让到 660，且在别的 dst_max 下让出的 Hz 数不变（换算基准是 dst_max）。
    """

    CFG = (40.0, 640.0, 120.0, 720.0)

    def test_default_knee_equals_module_constant(self):
        """不传 knee 与传常量值必须逐位一致（GUI 缺省不改变既有行为）。"""
        f0 = torch.tensor([40.0, 300.0, 640.0, 900.0, 2000.0])
        default = apply_pitch_map(f0, *self.CFG)
        explicit = apply_pitch_map(f0, *self.CFG, PITCH_MAP_TAIL_ROOM_HZ)
        self.assertTrue(torch.equal(default, explicit))

    def test_body_top_is_dst_max_minus_knee_hz(self):
        """拐点按 Hz 生效：60Hz 在 720 上让到 660，40Hz 在 600 上让到 560。"""
        for dst_max, knee_hz in ((720.0, 60.0), (600.0, 40.0), (900.0, 100.0)):
            with self.subTest(dst_max=dst_max, knee_hz=knee_hz):
                out = apply_pitch_map(
                    torch.tensor([640.0]), 40.0, 640.0, 120.0, dst_max, knee_hz)
                self.assertAlmostEqual(float(out[0]), dst_max - knee_hz, delta=0.5)

    def test_zero_knee_clamps_above_src_max(self):
        """拐点 0 = 硬钳制：越过 src_max 后音高不再上升，但仍是浊音。"""
        f0 = torch.tensor([640.0, 700.0, 900.0, 2000.0])
        out = apply_pitch_map(f0, *self.CFG, 0.0)
        self.assertTrue(bool((out > 0).all()), "拐点 0 不许把高端越界转成清音")
        self.assertTrue(bool((out <= 720.0 + 1e-2).all()))
        self.assertAlmostEqual(float(out[0]), 720.0, places=2)
        for v in out[1:]:
            self.assertAlmostEqual(float(v), 720.0, places=2)

    def test_larger_knee_lowers_body_top(self):
        """拐点越大，主体顶端越低（让出的缓冲更宽），且仍严格单调、不越界。"""
        f0 = torch.tensor([640.0])
        tops = [float(apply_pitch_map(f0, *self.CFG, k)[0])
                for k in (0.0, 30.0, 60.0, 120.0)]
        self.assertEqual(tops, sorted(tops, reverse=True), f"顶端没随拐点下降：{tops}")
        self.assertGreater(tops[0], tops[-1])
        for top in tops:
            self.assertLessEqual(top, 720.0 + 1e-2)

    def test_knee_beyond_dst_max_stays_finite(self):
        """拐点设得比 dst_max 还大：先钳到 dst_max 的 90%，再被「余量不超过目标
        音域 25%」兜住——结果是有限值，不是 inf/NaN，也不会退到 dst_min 附近。"""
        out = apply_pitch_map(torch.tensor([640.0, 2000.0]), *self.CFG, 5000.0)
        self.assertTrue(bool(torch.isfinite(out).all()))
        self.assertTrue(bool((out > 0).all()))
        self.assertTrue(bool((out <= 720.0 + 1e-2).all()))
        self.assertGreater(float(out[0]), 400.0, "余量没被 25% 上限兜住")

    def test_negative_knee_behaves_like_zero(self):
        f0 = torch.tensor([640.0, 2000.0])
        self.assertTrue(torch.equal(apply_pitch_map(f0, *self.CFG, -30.0),
                                    apply_pitch_map(f0, *self.CFG, 0.0)))

    def test_knee_is_capped_on_narrow_dst(self):
        """目标音域过窄时不按传入值让位，否则主体段会被压成负斜率。"""
        f0 = torch.tensor([40.0, 640.0, 2000.0])
        out = apply_pitch_map(f0, 40.0, 640.0, 120.0, 130.0, 50.0)
        self.assertTrue(bool((out > 0).all()))
        self.assertTrue(bool((out[1] > out[0])),
                        "余量没被收缩，主体段斜率变成 0 或负数")
        self.assertTrue(bool((out <= 130.0 + 1e-2).all()))


class TestMedianFilterF0(unittest.TestCase):
    """因果中值滤波：只动孤立误判帧，清音帧恒为 0。

    `SineGen` 靠 f0==0 切到噪声激励（清音/擦音），所以滤波**不能**把 0 填成
    有声——否则每个擦音都会带一条正弦。训练侧提取也调用同一函数。
    """

    def test_uv_frames_stay_zero(self):
        raw = torch.tensor([0.0, 0.0, 200.0, 0.0, 300.0, 0.0])
        got = median_filter_f0(raw)
        self.assertTrue(bool((got[raw <= 0] == 0).all()),
                        "清音帧被滤波填成有声了——擦音会变正弦")

    def test_isolated_spike_is_removed(self):
        raw = torch.tensor([200.0, 200.0, 900.0, 200.0, 200.0])
        got = median_filter_f0(raw)
        self.assertEqual(float(got[2]), 200.0, "孤立误判帧必须被中值滤掉")

    def test_sustained_pitch_is_untouched(self):
        raw = torch.full((8,), 220.0)
        self.assertTrue(torch.equal(median_filter_f0(raw), raw))

    def test_causal_no_future_lookahead(self):
        """输出第 i 帧只能依赖 <= i 的输入：改未来帧不该影响过去。"""
        base = torch.tensor([200.0, 220.0, 240.0, 260.0])
        perturbed = torch.tensor([200.0, 220.0, 240.0, 900.0])
        self.assertTrue(torch.equal(median_filter_f0(base)[:3],
                                    median_filter_f0(perturbed)[:3]))

    def test_short_sequence_is_noop(self):
        raw = torch.tensor([200.0, 0.0])
        self.assertTrue(torch.equal(median_filter_f0(raw), raw))

    def test_rejects_non_1d(self):
        with self.assertRaises(TypeError):
            median_filter_f0(torch.zeros(2, 2))


class TestInterpolateUnvoiced(unittest.TestCase):
    """清音帧插值 —— 只服务离散 bin（连续 pitchf 仍保留 0）。

    与上游 `f0[uv] = np.interp(...)` 逐值等价：内部线性插值、两端常数外推。
    """

    RAW = [0.0, 0.0, 200.0, 0.0, 0.0, 300.0, 0.0]

    def test_matches_upstream_np_interp(self):
        import numpy as np

        raw = np.array(self.RAW, dtype=np.float32)
        idx = np.arange(raw.size)
        uv = raw == 0
        expect = raw.copy()
        expect[uv] = np.interp(idx[uv], idx[~uv], raw[~uv])
        np.testing.assert_allclose(interpolate_unvoiced(raw), expect, rtol=0)
        got = interpolate_unvoiced(torch.from_numpy(raw)).numpy()
        np.testing.assert_allclose(got, expect, rtol=0, atol=1e-5)

    def test_voiced_frames_untouched(self):
        raw = torch.tensor(self.RAW)
        got = interpolate_unvoiced(raw)
        self.assertTrue(torch.equal(got[2], raw[2]))
        self.assertTrue(torch.equal(got[5], raw[5]))

    def test_edges_extrapolate_constant(self):
        got = interpolate_unvoiced(torch.tensor([0.0, 0.0, 200.0, 250.0, 0.0]))
        self.assertEqual(float(got[0]), 200.0)
        self.assertEqual(float(got[4]), 250.0)

    def test_all_voiced_is_identity(self):
        raw = torch.tensor([100.0, 200.0, 300.0])
        self.assertTrue(torch.equal(interpolate_unvoiced(raw), raw))

    def test_all_unvoiced_stays_zero(self):
        raw = torch.zeros(4)
        self.assertTrue(torch.equal(interpolate_unvoiced(raw), raw))

    def test_single_voiced_fills_everything(self):
        got = interpolate_unvoiced(torch.tensor([0.0, 0.0, 220.0, 0.0]))
        self.assertTrue(torch.equal(got, torch.full((4,), 220.0)))


class TestPostprocessTwoOutputs(unittest.TestCase):
    """后处理两条规则：pitchf 保留清音 0，离散 bin 用插值后的音高。"""

    def test_pitchf_keeps_zero_but_bins_get_interpolated(self):
        from rvc.pipeline.pitch.extractor import postprocess_f0

        f0 = torch.tensor([0.0, 0.0, 220.0, 0.0], dtype=torch.float32)
        # 五元组而非 config：实时路径整体快照后传入，避免逐字段活读撕裂
        pitch, pitchf = postprocess_f0(f0, "cpu", (100.0, 500.0, 200.0, 800.0, 1.5))
        self.assertEqual(float(pitchf[0]), 0.0)
        self.assertEqual(float(pitchf[3]), 0.0)
        self.assertGreater(float(pitchf[2]), 0.0)
        # bin 不能用 1（训练时插值过，bin1 = f0<=0 从未出现）
        self.assertGreater(int(pitch[0]), 1)
        self.assertGreater(int(pitch[3]), 1)
        self.assertEqual(int(pitch[0]), int(pitch[2]), "清音帧的 bin 应等于邻帧插值结果")


class TestPitchMapSnapshot(unittest.TestCase):
    """音域映射五元组必须**整体**取：GUI 逐字段写，回调逐字段读会撕裂。

    `apply_pitch_map` 对倒置区间是 raise（不是静默失效），所以撕裂成
    「新下限 + 旧上限」会把一次跨线程写升级成三块错误计数 → 停流。
    """

    def _reset(self, ctx, **fields):
        from rvc.core.config import InferenceParams
        cfg = InferenceParams()
        for name, value in fields.items():
            setattr(cfg.voice, name, value)
        ctx.reset(cfg)
        return cfg

    def test_snapshot_taken_whole(self):
        from rvc.pipeline.context import InferenceContext
        ctx = InferenceContext()
        self._reset(ctx, pitch_map_src_min=120.0, pitch_map_src_max=480.0)
        self.assertEqual(ctx.pitch_map, (120.0, 480.0, 200.0, 800.0, 60.0))

    def test_inverted_keeps_previous_snapshot(self):
        """撕裂成 src_min > src_max 时沿用上一块的一致态。"""
        from rvc.pipeline.context import InferenceContext
        ctx = InferenceContext()
        self._reset(ctx, pitch_map_src_min=120.0)
        good = ctx.pitch_map
        # 模拟「新下限已写、新上限还没写」
        self._reset(ctx, pitch_map_src_min=900.0, pitch_map_src_max=500.0)
        self.assertEqual(ctx.pitch_map, good,
                         "非法五元组不许覆盖上一块快照——它会直接让 apply_pitch_map raise")

    def test_recovers_once_write_completes(self):
        """撕裂结束后立刻跟上，不是永久沿用旧值。"""
        from rvc.pipeline.context import InferenceContext
        ctx = InferenceContext()
        self._reset(ctx)
        self._reset(ctx, pitch_map_src_min=900.0, pitch_map_src_max=500.0)   # 撕裂态
        self._reset(ctx, pitch_map_src_min=150.0, pitch_map_src_max=900.0)   # 写完
        self.assertEqual(ctx.pitch_map, (150.0, 900.0, 200.0, 800.0, 60.0))


class TestCoarseF0MatchesUpstream(unittest.TestCase):
    """离散 pitch 的 bin 划分必须与上游 RVC 逐值一致。

    背景：`f0_mel_min/max` 的取值很容易被"凭记忆"误判成上游硬编码的 112.0/1975.0
    （网上流传的说法），从而被当成 bug 去"修正"。实际上游源码
    （`train/dataset/extract_f0.py` 与 `infer/rtrvc.py::get_f0_post`）写的是：

        f0_min, f0_max = 50.0, 1100.0
        f0_mel_min = 1127 * log(1 + f0_min / 700)
        f0_mel_max = 1127 * log(1 + f0_max / 700)
        f0_mel = 1127 * log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (f0_mel_max - f0_mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = round(f0_mel)

    与本项目的 normalize_f0_to_coarse 等价。本类把上游公式独立重写一份做对照，
    一旦有人"修正"常量就会失败。注意模型是从上游 f0G40k.pth 微调的，
    bin 划分错位不会让音高明显跑调（输出音高由连续 nsff0 决定），
    只会让 enc_p 收到训练时没见过的音高条件 —— 表现为咬字/音色发闷，
    非常难归因，所以必须用测试钉死。
    """

    F0_MIN = 50.0
    F0_MAX = 1100.0

    @classmethod
    def _upstream_reference(cls, f0):
        """逐字照抄上游公式的独立实现（numpy）。"""
        import numpy as np

        f0 = np.asarray(f0, dtype=np.float64).copy()
        mel_min = 1127 * math.log(1 + cls.F0_MIN / 700)
        mel_max = 1127 * math.log(1 + cls.F0_MAX / 700)
        f0_mel = 1127 * np.log(1 + f0 / 700)
        mask = f0_mel > 0
        f0_mel[mask] = (f0_mel[mask] - mel_min) * 254 / (mel_max - mel_min) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        return np.rint(f0_mel).astype(np.int64)

    def test_mel_bounds_use_f0_formula(self):
        """常量必须是公式算出来的，不能是 112.0/1975.0。"""
        from rvc.dsp.mel import F0_MEL_MAX, F0_MEL_MIN

        self.assertAlmostEqual(F0_MEL_MIN, 1127 * math.log(1 + 50.0 / 700), places=9)
        self.assertAlmostEqual(F0_MEL_MAX, 1127 * math.log(1 + 1100.0 / 700), places=9)
        self.assertNotAlmostEqual(F0_MEL_MIN, 112.0, places=1)
        self.assertNotAlmostEqual(F0_MEL_MAX, 1975.0, places=1)

    def test_bins_match_upstream_across_range(self):
        """50~1100Hz 全量程逐值对照上游。"""
        import numpy as np

        from rvc.pipeline.pitch.postprocess import normalize_f0_to_coarse

        f0 = np.linspace(1.0, 1200.0, 1200)
        mine = normalize_f0_to_coarse(f0.astype(np.float32))
        ref = self._upstream_reference(f0)
        np.testing.assert_array_equal(
            np.asarray(mine), ref,
            err_msg="离散 pitch 与上游不一致：bin 划分被改动了")

    def test_uv_maps_to_one(self):
        """清音帧（f0=0）上游给 1，本项目 where(...,0)+clip(下限1) 也应是 1。"""
        import numpy as np

        from rvc.pipeline.pitch.postprocess import normalize_f0_to_coarse

        out = normalize_f0_to_coarse(np.array([0.0, 0.0], dtype=np.float32))
        self.assertEqual(list(np.asarray(out)), [1, 1])


if __name__ == "__main__":
    unittest.main()
