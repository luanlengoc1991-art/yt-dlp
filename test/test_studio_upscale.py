import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'gui') not in sys.path:
    sys.path.insert(0, str(ROOT / 'gui'))

import inpaint  # noqa: E402
import upscale_worker as uw  # noqa: E402


class TestUpscaleGeometryAndSchedule(unittest.TestCase):
    def test_compute_target_dims_preserves_aspect_ratio_and_even_pixels(self):
        # Portrait 9:16 (TikTok / Reels)
        self.assertEqual(uw.compute_target_dims(1080, 1920, '2k'), (1440, 2560))
        self.assertEqual(uw.compute_target_dims(1080, 1920, '4k'), (2160, 3840))
        # Landscape 16:9 (YouTube / Facebook)
        self.assertEqual(uw.compute_target_dims(1920, 1080, '2k'), (2560, 1440))
        self.assertEqual(uw.compute_target_dims(1920, 1080, '4k'), (3840, 2160))
        # Square 1:1
        self.assertEqual(uw.compute_target_dims(1080, 1080, '2k'), (1440, 1440))
        self.assertEqual(uw.compute_target_dims(1080, 1080, '4k'), (2160, 2160))
        # Odd source resolution -> always even output dimensions, <0.2% aspect error
        w2, h2 = uw.compute_target_dims(719, 1279, '2k')
        self.assertEqual(w2 % 2, 0)
        self.assertEqual(h2 % 2, 0)
        self.assertAlmostEqual(w2 / h2, 719 / 1279, delta=0.003)

    def test_plan_fps_doubles_30fps_and_interpolates_24fps_while_keeping_60fps(self):
        # 30 fps -> exact 2x (60/1), preserves all keyframes
        plan_30 = uw.plan_output_fps(30.0, '30/1', target_fps=60)
        self.assertTrue(plan_30['interpolate'])
        self.assertEqual(plan_30['mode'], 'double')
        self.assertAlmostEqual(plan_30['out_fps'], 60.0)
        self.assertEqual(plan_30['out_fps_rational'], '60/1')

        # 29.97 fps (30000/1001) -> exact 2x (60000/1001 = 59.94 fps) for zero A/V drift
        plan_2997 = uw.plan_output_fps(30000 / 1001, '30000/1001', target_fps=60)
        self.assertTrue(plan_2997['interpolate'])
        self.assertEqual(plan_2997['mode'], 'double')
        self.assertEqual(plan_2997['out_fps_rational'], '60000/1001')

        # 24 fps -> arbitrary timestep schedule to 60/1
        plan_24 = uw.plan_output_fps(24.0, '24/1', target_fps=60)
        self.assertTrue(plan_24['interpolate'])
        self.assertEqual(plan_24['mode'], 'resample')
        self.assertAlmostEqual(plan_24['out_fps'], 60.0)

        # Already 60 fps -> keep native 60 fps without RIFE overhead
        plan_60 = uw.plan_output_fps(60.0, '60/1', target_fps=60)
        self.assertFalse(plan_60['interpolate'])
        self.assertEqual(plan_60['mode'], 'keep')
        self.assertEqual(plan_60['out_fps_rational'], '60/1')

    def test_scene_cut_guard_detects_hard_cut_and_passes_smooth_motion(self):
        f_dark = torch.full((1, 3, 128, 128), 0.10)
        f_slightly_shifted = torch.full((1, 3, 128, 128), 0.13)
        f_bright_cut = torch.full((1, 3, 128, 128), 0.85)
        self.assertFalse(uw.is_scene_cut(f_dark, f_slightly_shifted))
        self.assertTrue(uw.is_scene_cut(f_dark, f_bright_cut))

    def test_choose_sr_weights_uses_4x_for_720p_to_4k_and_2x_for_1080p_to_4k(self):
        # 720p -> 4K is 3.0x (> 2.15x) -> must use 4x RealESR-v3 supersampling
        self.assertEqual(uw.choose_sr_weights(1280, 720, 3840, 2160)[0], 'realesr-general-x4v3.pth')
        # 720p -> 2K is 2.0x -> 2xNomosUni
        self.assertEqual(uw.choose_sr_weights(1280, 720, 2560, 1440)[0], '2xNomosUni_compact_multijpg.pth')
        # 1080p -> 4K is 2.0x -> 2xNomosUni
        self.assertEqual(uw.choose_sr_weights(1920, 1080, 3840, 2160)[0], '2xNomosUni_compact_multijpg.pth')

    def test_detect_pulldown_removes_24_in_30_duplicates_and_keeps_intentional_holds(self):
        import numpy as np
        # Simulate 50 frames of 24fps-in-30fps pulldown (every 5th diff < 0.1), a scene cut at 24, then more pulldown
        diffs = np.full(49, 1.4, dtype=np.float32)
        for k in range(1, 50, 5):
            if k - 1 < len(diffs):
                diffs[k - 1] = 0.05
        diffs[24] = 48.0  # hard scene cut between frame 24 and 25

        plan = uw.detect_pulldown_and_true_times(diffs, in_fps=30.0)
        self.assertGreaterEqual(plan['dropped_dups'], 8)
        self.assertEqual(plan['scene_cuts'], 1)
        # Inside shot 0, true_times intervals should be uniform ~1/24s (~0.0417s), no 0ms freezes
        shot0_times = [t for t, s in zip(plan['true_times'], plan['shot_ids'], strict=False) if s == 0]
        dt0 = np.diff(shot0_times)
        self.assertTrue(all(0.034 <= d <= 0.050 for d in dt0), f'Irregular intervals: {dt0}')

        # Clean native 30fps without duplicates -> 0 dropped frames
        clean_diffs = np.full(40, 1.5, dtype=np.float32)
        clean_plan = uw.detect_pulldown_and_true_times(clean_diffs, in_fps=30.0)
        self.assertEqual(clean_plan['dropped_dups'], 0)
        self.assertEqual(len(clean_plan['keep_indices']), 41)

        # Intentional 6-frame static pause -> NOT dropped as isolated pulldown
        pause_diffs = np.full(40, 1.5, dtype=np.float32)
        pause_diffs[10:16] = 0.02
        pause_plan = uw.detect_pulldown_and_true_times(pause_diffs, in_fps=30.0)
        self.assertEqual(pause_plan['dropped_dups'], 0)

    def test_smooth_occlusion_merge_is_continuous_across_midpoint_without_step_jump(self):
        # Disoccluded teeth (w0=0.85) vs lip (w1=0.20) must transition smoothly across t=0.49 -> 0.51 (no 24fps step snap!)
        w0 = torch.full((1, 3, 16, 16), 0.85)
        w1 = torch.full((1, 3, 16, 16), 0.20)
        logit = torch.zeros((1, 1, 16, 16))
        m_49 = uw.anti_ghost_merge(w0, w1, logit, timestep=0.49).mean().item()
        m_51 = uw.anti_ghost_merge(w0, w1, logit, timestep=0.51).mean().item()
        self.assertLess(abs(m_49 - m_51), 0.02, f'Discontinuous jump across t=0.5: {m_49} vs {m_51}')
        # Monotonic progression from t=0.2 -> t=0.5 -> t=0.8
        m_20 = uw.anti_ghost_merge(w0, w1, logit, timestep=0.20).mean().item()
        m_80 = uw.anti_ghost_merge(w0, w1, logit, timestep=0.80).mean().item()
        self.assertGreater(m_20, m_49)
        self.assertGreater(m_51, m_80)

        # Temporal micro-stabilizer smooths tiny flicker (<0.03) but preserves fast lip movement (>0.20)
        curr = torch.full((1, 3, 8, 8), 0.50)
        prv_flicker = torch.full((1, 3, 8, 8), 0.51)
        nxt_flicker = torch.full((1, 3, 8, 8), 0.51)
        stab = uw.temporal_stabilize_keyframe(prv_flicker, curr, nxt_flicker)
        self.assertGreater(stab.mean().item(), 0.501)
        fast_lip = torch.full((1, 3, 8, 8), 0.85)
        stab_fast = uw.temporal_stabilize_keyframe(fast_lip, curr, fast_lip)
        self.assertAlmostEqual(stab_fast.mean().item(), 0.50, places=5)


class TestUpscaleNeuralAndFidelity(unittest.TestCase):
    def test_srvgg_tiled_matches_full_inference_and_fidelity_blend_locks_structure(self):
        torch.manual_seed(42)
        model = uw.SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=16, num_conv=4, upscale=2).eval()
        x = torch.rand(1, 3, 96, 80)
        with torch.inference_mode():
            y_full = model(x)
            y_tiled = uw.infer_srvgg_tiled(model, x, tile=48, overlap=12)
        self.assertEqual(tuple(y_full.shape), (1, 3, 192, 160))
        self.assertEqual(tuple(y_tiled.shape), (1, 3, 192, 160))
        max_diff = (y_full - y_tiled).abs().max().item()
        self.assertLess(max_diff, 1e-4)

        # Fidelity guard: even if SR shifts global brightness/color by +0.20, low-frequency structure stays locked
        base = torch.full((1, 3, 64, 64), 0.40)
        drifted_sr = torch.full((1, 3, 64, 64), 0.60)
        locked = uw.fidelity_blend(drifted_sr, base, out_h=64, out_w=64)
        # Global drift (+0.20) must be suppressed by >=60%
        self.assertLess((locked - base).abs().mean().item(), 0.08)

    def test_build_upscale_output_path_avoids_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'Clip Vinhomes [123].mp4'
            src.write_bytes(b'00')
            out1 = inpaint.build_upscale_output_path(src, '4k', fps_tag='60fps')
            self.assertEqual(out1.name, 'Clip Vinhomes [123] [4K 60fps].mp4')
            out1.write_bytes(b'11')
            out2 = inpaint.build_upscale_output_path(src, '4k', fps_tag='60fps')
            self.assertEqual(out2.name, 'Clip Vinhomes [123] [4K 60fps 2].mp4')


if __name__ == '__main__':
    unittest.main()
