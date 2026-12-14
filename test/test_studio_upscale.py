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

    def test_fast_drone_pan_is_not_misclassified_as_scene_cut(self):
        import numpy as np
        # Continuous fast drone pan across sunlit architecture: high per-frame pixel diff (30..36), low color EMD (~1.1)
        diffs = np.full(30, 32.5, dtype=np.float32)
        emds = np.full(30, 1.1, dtype=np.float32)
        # Single true hard cut at index 14 -> new scene
        diffs[14] = 76.0
        emds[14] = 52.0
        plan = uw.detect_pulldown_and_true_times(diffs, in_fps=24.0, emd_diffs=emds)
        self.assertEqual(plan['scene_cuts'], 1)

        # Live GPU is_scene_cut: high-contrast vertical stripes shifted by half period -> pixel L1 ~0.35 (>0.22),
        # but color distribution is identical (pure spatial pan, NOT a scene cut!)
        x = torch.arange(128, dtype=torch.float32).view(1, 1, 1, 128).expand(1, 3, 128, 128)
        pan0 = (0.5 + 0.42 * torch.sin(x * 0.25)).clamp(0.0, 1.0)
        pan1 = (0.5 + 0.42 * torch.sin((x - 10.0) * 0.25)).clamp(0.0, 1.0)
        self.assertGreater((pan0 - pan1).abs().mean().item(), 0.25)
        self.assertFalse(uw.is_scene_cut(pan0, pan1))

    def test_speed_ramp_and_multi_duplicate_slowmo_reconstructs_smooth_cadence(self):
        import numpy as np
        # Shot with:
        # - 2x slow-mo (1-frame dup: 0.05, 18.0, 0.05, 18.0)
        # - 3x slow-mo (2-frame consecutive dups: 0.04, 0.05, 18.0, 0.04, 0.04, 18.0)
        # - Fast clean 24fps run (15.0 x 12)
        # - 10-frame intentional static end-card hold (0.01 x 10)
        seq = (
            [0.05, 18.0, 0.05, 18.0, 0.05, 18.0]
            + [0.04, 0.05, 18.0, 0.04, 0.04, 18.0]
            + [15.0] * 12
            + [0.01] * 10
        )
        diffs = np.array(seq, dtype=np.float32)
        plan = uw.detect_pulldown_and_true_times(diffs, in_fps=24.0)
        # 3 single dups + 4 double-run dups = 7 artificial repeats dropped; 10-frame static hold kept intact!
        self.assertEqual(plan['dropped_dups'], 7)
        # Clean tail static frames must remain at ~1/24s (~0.0417s) spacing without global stretching
        tail_dt = np.diff(plan['true_times'][-8:])
        self.assertTrue(all(0.038 <= d <= 0.046 for d in tail_dt), f'Distorted static tail: {tail_dt}')

    def test_aligned_linear_temporal_blend_prevents_12hz_mask_step_judder(self):
        # Aligned background/water shimmer (|w0 - w1| = 0.018): even when RIFE raw logit snaps +3.5 vs -3.5,
        # blend must stay linear ~(1 - t) instead of snapping 0.97 -> 0.03!
        w0 = torch.full((1, 3, 16, 16), 0.500)
        w1 = torch.full((1, 3, 16, 16), 0.518)
        m_t40 = uw.anti_ghost_merge(w0, w1, torch.full((1, 1, 16, 16), 3.5), timestep=0.4).mean().item()
        m_t80 = uw.anti_ghost_merge(w0, w1, torch.full((1, 1, 16, 16), -3.5), timestep=0.8).mean().item()
        # Ideal linear values: 0.500 + 0.4*0.018 = 0.5072, 0.500 + 0.8*0.018 = 0.5144
        self.assertAlmostEqual(m_t40, 0.5072, delta=0.0020)
        self.assertAlmostEqual(m_t80, 0.5144, delta=0.0020)

        # True occlusion (|w0 - w1| = 0.60, e.g. lip/pillar edge): sharp RIFE logit (+3.5) still dominates (>= 0.95 w0)
        occ0 = torch.full((1, 3, 16, 16), 0.80)
        occ1 = torch.full((1, 3, 16, 16), 0.20)
        m_occ = uw.anti_ghost_merge(occ0, occ1, torch.full((1, 1, 16, 16), 3.5), timestep=0.4).mean().item()
        self.assertGreater(m_occ, 0.77)

    def test_arc_length_retiming_allocates_wider_interval_to_dropped_frame_double_jumps(self):
        import numpy as np
        # Freeze-then-double-jump cadence (30fps -> 24fps NLE conversion: 4.5, 4.5, 9.0, 0.02, 4.5, 9.0, 0.02...)
        pattern = [4.5, 4.5, 9.0, 0.02, 4.5, 9.0, 0.02] * 4
        diffs = np.array(pattern, dtype=np.float32)
        plan = uw.detect_pulldown_and_true_times(diffs, in_fps=24.0)
        self.assertEqual(plan['dropped_dups'], 8)
        kept = plan['keep_indices']
        times = plan['true_times']
        # Check intervals corresponding to 9.0 double-jumps vs 4.5 single-steps
        double_dts = []
        single_dts = []
        for j in range(2, len(kept) - 2):
            step_m = float(diffs[kept[j]:kept[j + 1]].sum())
            dt = times[j + 1] - times[j]
            if step_m > 7.5:
                double_dts.append(dt)
            elif 3.5 <= step_m <= 5.5:
                single_dts.append(dt)
        self.assertGreater(float(np.mean(double_dts)), float(np.mean(single_dts)) * 1.35)

    def test_smart_universal_h264_aq_encoder_4k60_and_zalo_slim_transcode(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'Demo [99].mp4'
            p.write_bytes(b'00')
            slim_out = inpaint.build_upscale_output_path(p, 'slim', fps_tag='')
            self.assertEqual(slim_out.name, 'Demo [99] [Nén nhẹ].mp4')

            enc = uw.pick_h264_encoder('ffmpeg', preset='4k')
            # Must default to universal H.264 (avc1) Smart AQ so Zalo PC / Windows / iOS / Android play 100% natively
            self.assertIn(enc[1], ('h264_nvenc', 'h264_qsv', 'h264_amf', 'h264_videotoolbox', 'libx264'))

            import json
            import subprocess

            # Verify 4K 60fps (3840x2160 @ 60fps) encodes cleanly with the chosen H.264 Smart AQ encoder (Level 5.2)
            clip_4k60 = Path(tmp) / 'test_4k60.mp4'
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error',
                '-f', 'lavfi', '-i', 'color=c=navy:s=3840x2160:r=60:d=0.25',
                *enc, '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-y', str(clip_4k60),
            ], check=True)
            meta_4k = uw.probe_video('ffprobe', str(clip_4k60))
            self.assertEqual((meta_4k['width'], meta_4k['height']), (3840, 2160))
            self.assertEqual(meta_4k['video_codec'], 'h264')

            # Generate a 1.5s bloated 18 Mbps 720p30 test clip and verify 1-tap slim shrinks >40% keeping dims & H.264+AAC-LC
            bloated = Path(tmp) / 'bloated.mp4'
            slimmed = Path(tmp) / 'slimmed.mp4'
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error',
                '-f', 'lavfi', '-i', 'testsrc2=size=1280x720:rate=30:duration=1.5',
                '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.5',
                '-c:v', 'libx264', '-b:v', '18M', '-minrate', '18M', '-maxrate', '18M', '-bufsize', '18M', '-preset', 'ultrafast',
                '-c:a', 'aac', '-b:a', '128k', '-pix_fmt', 'yuv420p', '-y', str(bloated),
            ], check=True)
            res = uw.compress_video_smart(str(bloated), str(slimmed), force_slim=True)
            self.assertTrue(res['ok'])
            self.assertTrue(slimmed.is_file())
            self.assertLess(slimmed.stat().st_size, bloated.stat().st_size * 0.60)
            meta = uw.probe_video('ffprobe', str(slimmed))
            self.assertEqual((meta['width'], meta['height']), (1280, 720))
            self.assertEqual(meta['video_codec'], 'h264')
            self.assertTrue(meta['has_audio'])

            # Low-bitrate non-H.264 / Opus / bogus-metadata download (like Facebook AV1 / YouTube VP9 MKV)
            # MUST NOT be skipped by auto-slim (force_slim=False): it must transcode to H.264 + AAC-LC + clean metadata!
            incompat_mkv = Path(tmp) / 'fb_av1_like.mkv'
            zalo_mp4 = Path(tmp) / 'fb_zalo_ready.mp4'
            subprocess.run([
                'ffmpeg', '-hide_banner', '-loglevel', 'error',
                '-f', 'lavfi', '-i', 'testsrc2=size=1280x720:rate=25:duration=1.0',
                '-f', 'lavfi', '-i', 'sine=frequency=440:duration=1.0',
                '-c:v', 'mpeg4', '-b:v', '800k',
                '-c:a', 'libopus', '-b:a', '64k',
                '-metadata', 'date=10586',
                '-metadata', 'title=' + ('🌊✨' * 200),
                '-y', str(incompat_mkv),
            ], check=True)
            res_auto = inpaint.slim_video_direct(incompat_mkv, zalo_mp4, force_slim=False)
            self.assertTrue(res_auto['ok'])
            self.assertFalse(res_auto['skipped'], 'Incompatible non-H.264/Opus stream must be transcoded for Zalo')
            # Must NOT bloat low-bitrate social videos by 4-6x when transcoding to H.264 for compatibility
            self.assertLess(zalo_mp4.stat().st_size, incompat_mkv.stat().st_size * 1.55)
            probe_raw = subprocess.check_output([
                'ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(zalo_mp4),
            ])
            pinfo = json.loads(probe_raw.decode('utf-8'))
            v_st = next(s for s in pinfo['streams'] if s['codec_type'] == 'video')
            a_st = next(s for s in pinfo['streams'] if s['codec_type'] == 'audio')
            self.assertEqual(v_st['codec_name'], 'h264')
            self.assertEqual(a_st['codec_name'], 'aac')
            self.assertEqual(a_st.get('profile'), 'LC')
            self.assertNotIn('date', (pinfo.get('format') or {}).get('tags') or {})

            # Second pass with force_slim=False on already-clean, low-bitrate H.264+AAC-LC MP4 must smart-skip in 0s!
            res_skip = inpaint.slim_video_direct(zalo_mp4, Path(tmp) / 'skip2.mp4', force_slim=False)
            self.assertTrue(res_skip['skipped'])
            res_skip_uw = uw.compress_video_smart(str(slimmed), str(Path(tmp) / 'skip.mp4'), force_slim=False)
            self.assertTrue(res_skip_uw['skipped'])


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

            lib_dir = Path(tmp) / 'library'
            lib_dir.mkdir()
            out_ext = inpaint.build_upscale_output_path(src, '2k', fps_tag='60fps', output_dir=lib_dir)
            self.assertEqual(out_ext.parent.resolve(), lib_dir.resolve())
            self.assertEqual(out_ext.name, 'Clip Vinhomes [123] [2K 60fps].mp4')


class TestProfilesMultiFormatAndLocalUpload(unittest.TestCase):
    def test_profiles_lock_exact_human_formula_and_provide_general_standard_formula(self):
        human = uw.get_upscale_profile('human')
        self.assertEqual(human['name'], 'human')
        # Exact locked 1.8.3 golden parameters for natural human face/lips/teeth
        self.assertAlmostEqual(human['dni_weight'], 0.78)
        self.assertAlmostEqual(human['fidelity_strength'], 0.86)
        self.assertAlmostEqual(human['low_drift_suppress'], 0.80)
        self.assertAlmostEqual(human['micro_edge_boost'], 0.08)
        self.assertAlmostEqual(human['hf_clamp'], 0.15)
        self.assertAlmostEqual(human['stab_thresh'], 0.030)
        self.assertAlmostEqual(human['stab_weight'], 0.16)
        self.assertEqual(tuple(human['rife_scales']), (4.0, 2.0, 1.0, 1.0, 1.0))
        self.assertTrue(human['rife_ensemble'])
        self.assertAlmostEqual(human['cont_prior_gain'], 0.75)

        general = uw.get_upscale_profile('general')
        self.assertEqual(general['name'], 'general')
        self.assertGreater(general['dni_weight'], human['dni_weight'])
        self.assertGreater(general['fidelity_strength'], human['fidelity_strength'])

        # General profile recovers slightly crisper high-frequency detail than human while still clamping global drift
        torch.manual_seed(7)
        base = torch.full((1, 3, 64, 64), 0.45)
        fine_tex = (torch.rand(1, 3, 64, 64) - 0.5) * 0.14
        sr_tex = (base + fine_tex).clamp(0.0, 1.0)
        out_human = uw.fidelity_blend(sr_tex, base, 64, 64, profile='human')
        out_general = uw.fidelity_blend(sr_tex, base, 64, 64, profile='general')
        self.assertGreater((out_general - base).abs().mean().item(), (out_human - base).abs().mean().item())

        drifted = torch.full((1, 3, 64, 64), 0.65)
        locked_general = uw.fidelity_blend(drifted, base, 64, 64, profile='general')
        self.assertLess((locked_general - base).abs().mean().item(), 0.08)

    def test_auto_profile_resolution_selects_human_or_general(self):
        import numpy as np
        from unittest import mock

        # Explicit choices bypass face detection
        self.assertEqual(uw.resolve_profile_choice('human', sample_frames=[]), 'human')
        self.assertEqual(uw.resolve_profile_choice('general', sample_frames=[]), 'general')

        # Uniform non-face scenery frame -> resolves 'auto' to 'general'
        sky = np.zeros((180, 320, 3), dtype=np.uint8)
        sky[:, :, 2] = 180
        self.assertEqual(uw.resolve_profile_choice('auto', sample_frames=[sky]), 'general')

        # When neural face detector reports high-confidence face (>= 0.80) -> resolves 'auto' to 'human'
        with mock.patch.object(uw, 'detect_max_face_confidence', return_value=0.92):
            self.assertEqual(uw.resolve_profile_choice('auto', sample_frames=[sky]), 'human')

    def test_multi_aspect_vfr_and_audio_codec_compatibility(self):
        # Diverse social media aspect ratios: TikTok 576x1024, FB 4:5 (1080x1350), 3:4 (1080x1440), 21:9 (1920x800)
        self.assertEqual(uw.compute_target_dims(576, 1024, '4k'), (2160, 3840))
        self.assertEqual(uw.compute_target_dims(1080, 1350, '4k'), (2160, 2700))
        self.assertEqual(uw.compute_target_dims(1080, 1440, '4k'), (2160, 2880))
        self.assertEqual(uw.compute_target_dims(1920, 800, '4k'), (3840, 1600))

        # WebM '0/0' avg_frame_rate falls back cleanly to r_frame_rate '24/1'
        fps_w, rat_w, vfr_w = uw.normalize_stream_fps('0/0', '24/1')
        self.assertAlmostEqual(fps_w, 24.0)
        self.assertEqual(rat_w, '24/1')
        self.assertFalse(vfr_w)

        # VFR phone/Facebook video with timebase r_frame_rate '90000/1' and avg '29850/1000' -> VFR flagged & capped
        fps_v, rat_v, vfr_v = uw.normalize_stream_fps('29850/1000', '90000/1')
        self.assertAlmostEqual(fps_v, 29.85, places=2)
        self.assertTrue(vfr_v)
        self.assertNotIn('90000', rat_v)

        # Audio codec muxing into MP4: lossless copy for AAC/MP3, safe AAC transcode for Opus/Vorbis/PCM
        self.assertEqual(uw.choose_audio_encode_args('aac'), ['-c:a', 'copy'])
        self.assertEqual(uw.choose_audio_encode_args('mp3'), ['-c:a', 'copy'])
        self.assertEqual(uw.choose_audio_encode_args('opus'), ['-c:a', 'aac', '-b:a', '192k'])
        self.assertEqual(uw.choose_audio_encode_args('pcm_s16le'), ['-c:a', 'aac', '-b:a', '192k'])

    def test_upload_and_local_upscale_http_endpoints(self):
        import json
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer
        from unittest import mock

        import server as studio_server

        self.assertIn('/api/pick-videos', studio_server.LOCAL_ONLY)
        self.assertIn('/api/upscale/local', studio_server.LOCAL_ONLY)

        with tempfile.TemporaryDirectory() as tmp:
            dl_dir = Path(tmp) / 'studio_lib'
            dl_dir.mkdir()
            ext_dir = Path(tmp) / 'desktop'
            ext_dir.mkdir()
            local_vid = ext_dir / 'My Local Clip.mov'
            local_vid.write_bytes(b'fake-mov-bytes-12345')
            bad_txt = ext_dir / 'notes.txt'
            bad_txt.write_text('not a video', encoding='utf-8')

            srv = ThreadingHTTPServer(('127.0.0.1', 0), studio_server.Handler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            calls = []

            def _fake_start(video_path, preset='4k', target_fps=60, thumbnail=None, profile='auto', output_dir=None):
                calls.append({
                    'video_path': Path(video_path),
                    'preset': preset,
                    'target_fps': target_fps,
                    'profile': profile,
                    'output_dir': Path(output_dir) if output_dir else None,
                })
                return {
                    'id': f'job{len(calls)}',
                    'title': Path(video_path).name,
                    'mode': 'upscale',
                    'status': 'processing',
                    'percent': 1,
                    'created': 1.0,
                    'updated': 1.0,
                }

            try:
                with (
                    mock.patch.object(studio_server, 'download_folder', return_value=str(dl_dir)),
                    mock.patch.object(studio_server, 'start_upscale_job', side_effect=_fake_start),
                ):
                    # 1. Binary streaming upload from browser / drag-drop
                    payload = b'\x00\x00\x00\x18ftypmp42-uploaded-video-stream'
                    up_url = (
                        f'http://127.0.0.1:{port}/api/upscale/upload'
                        '?name=Video%20Tu%20May.mp4&preset=2k&profile=general&target_fps=60'
                    )
                    req_up = urllib.request.Request(
                        up_url, data=payload, method='POST',
                        headers={'X-Studio': '1', 'Content-Type': 'application/octet-stream'},
                    )
                    with urllib.request.urlopen(req_up, timeout=5) as resp:
                        res_up = json.loads(resp.read().decode('utf-8'))
                    self.assertEqual(res_up['id'], 'job1')
                    self.assertEqual(len(calls), 1)
                    self.assertTrue(calls[0]['video_path'].is_file())
                    self.assertEqual(calls[0]['video_path'].read_bytes(), payload)
                    self.assertEqual(calls[0]['preset'], '2k')
                    self.assertEqual(calls[0]['profile'], 'general')
                    self.assertEqual(calls[0]['output_dir'].resolve(), dl_dir.resolve())

                    # 2. Direct zero-copy local path upscale
                    loc_body = json.dumps({
                        'paths': [str(local_vid)],
                        'preset': '4k',
                        'profile': 'human',
                        'target_fps': 60,
                    }).encode('utf-8')
                    req_loc = urllib.request.Request(
                        f'http://127.0.0.1:{port}/api/upscale/local',
                        data=loc_body, method='POST',
                        headers={'X-Studio': '1', 'Content-Type': 'application/json'},
                    )
                    with urllib.request.urlopen(req_loc, timeout=5) as resp2:
                        res_loc = json.loads(resp2.read().decode('utf-8'))
                    self.assertEqual(len(res_loc), 1)
                    self.assertEqual(calls[1]['video_path'].resolve(), local_vid.resolve())
                    self.assertEqual(calls[1]['preset'], '4k')
                    self.assertEqual(calls[1]['profile'], 'human')
                    self.assertEqual(calls[1]['output_dir'].resolve(), dl_dir.resolve())

                    # 3. Non-video file rejected with 400
                    bad_body = json.dumps({'paths': [str(bad_txt)], 'preset': '4k'}).encode('utf-8')
                    req_bad = urllib.request.Request(
                        f'http://127.0.0.1:{port}/api/upscale/local',
                        data=bad_body, method='POST',
                        headers={'X-Studio': '1', 'Content-Type': 'application/json'},
                    )
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req_bad, timeout=5)
                    self.assertEqual(ctx.exception.code, 400)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == '__main__':
    unittest.main()
