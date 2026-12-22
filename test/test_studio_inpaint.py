#!/usr/bin/env python3
"""TDD test suite for yt-dlp Studio AI Watermark Removal (Stroke-Mask + ROI ProPainter)."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
GUI_DIR = ROOT_DIR / 'gui'
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

import inpaint as studio_inpaint
import propainter_worker as worker
import server as studio_server


class TestStrokeMaskAndRoiMath(unittest.TestCase):
    def _make_shoreline_sea_crop(self, h=180, w=360):
        """Reproduces the exact color profile of the Vinhomes Can Gio drone Reel:
        upper-left warm orange shoreline [94, 55, 44], lower-right dark navy sea [19, 17, 21].
        """
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        diag = np.clip((yy / h) * 0.65 + (xx / w) * 0.35, 0.0, 1.0)
        shore = np.array([94.0, 55.0, 44.0], dtype=np.float32)
        sea = np.array([19.0, 17.0, 21.0], dtype=np.float32)
        bg = shore[None, None, :] * (1.0 - diag[:, :, None]) + sea[None, None, :] * diag[:, :, None]
        return np.clip(bg, 0, 255).astype(np.uint8)

    def test_stroke_mask_detects_faint_white_signature_and_skips_clean_frame(self):
        clean_bg = self._make_shoreline_sea_crop()

        # 1. Clean frame (when blinking logo fades out) must produce 0 masked pixels
        empty_mask = worker.extract_stroke_mask(clean_bg, mode='stroke', sensitivity=0.5, dilate_px=3)
        self.assertEqual(empty_mask.shape, clean_bg.shape[:2])
        self.assertEqual(empty_mask.dtype, np.uint8)
        self.assertEqual(int(empty_mask.max()), 0, 'Clean background without watermark must yield empty mask')

        # 2. Frame with semi-transparent white cursive stroke + faint anti-aliased fringe
        watermarked = clean_bg.copy().astype(np.float32)
        stroke_core = np.zeros(clean_bg.shape[:2], dtype=bool)
        # Main cursive line (alpha=0.55 -> gray ~145 over dark sea)
        stroke_core[78:82, 60:290] = True
        # Small spaced serif letters below ("VINHOMES CAN GIO", alpha=0.35 -> gray ~95)
        for x0 in range(85, 265, 16):
            stroke_core[108:117, x0:x0 + 6] = True

        watermarked[78:82, 60:290] = watermarked[78:82, 60:290] * 0.45 + 245.0 * 0.55
        # Faint 1px anti-aliased border (alpha=0.14) connected to main stroke
        watermarked[77, 60:290] = watermarked[77, 60:290] * 0.86 + 240.0 * 0.14
        watermarked[82, 60:290] = watermarked[82, 60:290] * 0.86 + 240.0 * 0.14
        for x0 in range(85, 265, 16):
            watermarked[108:117, x0:x0 + 6] = watermarked[108:117, x0:x0 + 6] * 0.65 + 235.0 * 0.35

        wm_u8 = np.clip(watermarked, 0, 255).astype(np.uint8)
        mask = worker.extract_stroke_mask(wm_u8, mode='stroke', sensitivity=0.5, dilate_px=3)

        # Every core stroke pixel and faint fringe must be covered
        core_recall = float((mask[stroke_core] > 0).mean())
        self.assertGreaterEqual(core_recall, 0.99, f'Expected >=99% recall on strokes, got {core_recall:.3f}')
        self.assertTrue(np.all(mask[77, 70:280] > 0), 'Anti-aliased upper fringe must be covered')

        # Most background pixels inside the box must remain unmasked (<30% coverage)
        area_ratio = float((mask > 0).mean())
        self.assertLess(area_ratio, 0.30, f'Stroke mask too broad ({area_ratio:.2%}); would blur clean background')

    def test_stroke_mask_ignores_broad_shoreline_ridge_at_box_border(self):
        # Full ROI has warm brown shoreline band at top extending 10px into top of selection box
        roi = np.full((220, 400, 3), [19, 17, 21], dtype=np.uint8)
        # Broad 30px shoreline band y=30..60 (only 10px enters box y=50..160!)
        roi[30:60, 80:300] = np.array([115, 88, 76], dtype=np.uint8)
        # Thin 3px white signature stroke at y=110
        roi[110:113, 90:310] = np.array([210, 210, 212], dtype=np.uint8)

        group = {
            'roi': (0, 0, 400, 220),
            't_start': 0.0,
            't_end': 10.0,
            'boxes': [{
                'px_box': (50, 50, 350, 160),
                'roi': (0, 0, 400, 220),
                't_start': 0.0,
                't_end': 10.0,
                'mode': 'stroke',
                'sensitivity': 0.55,
                'dilate_px': 3,
            }],
        }
        gmask = worker.build_group_frame_mask(roi, group, timestamp=2.0)
        # White stroke at y=111 must be masked
        self.assertTrue(np.all(gmask[111, 100:300] > 0))
        # Broad shoreline band inside box (y=52..62) must NOT be falsely masked as text
        shoreline_fp = float((gmask[52:62, 80:320] > 0).mean())
        self.assertEqual(shoreline_fp, 0.0, f'Broad shoreline ridge falsely masked ({shoreline_fp:.2%})')

    def test_separable_grey_opening_matches_2d_exact(self):
        from scipy import ndimage
        rng = np.random.default_rng(2026)
        for shape in ((73, 129), (180, 360), (19, 19)):
            arr = rng.uniform(0, 255, size=shape).astype(np.float32)
            ref_open = ndimage.grey_opening(arr, size=(15, 15), mode='nearest')
            fast_open = worker._fast_grey_opening_2d(arr, 15)
            np.testing.assert_allclose(fast_open, ref_open, rtol=0, atol=1e-6)
            ref_close = ndimage.grey_closing(arr, size=(15, 15), mode='nearest')
            fast_close = worker._fast_grey_closing_2d(arr, 15)
            np.testing.assert_allclose(fast_close, ref_close, rtol=0, atol=1e-6)

    def test_temporal_segments_cover_all_frames_with_overlap(self):
        segs = worker._plan_temporal_segments(total_frames=410, max_seg=180, overlap=16)
        self.assertEqual(segs[0][0], 0)
        self.assertEqual(segs[-1][1], 410)
        for idx in range(len(segs) - 1):
            self.assertEqual(segs[idx][1] - segs[idx + 1][0], 16)
            self.assertLessEqual(segs[idx][1] - segs[idx][0], 180)

    def test_temporal_consensus_rejects_moving_bright_objects_and_keeps_static_logo(self):
        # 20 frames of 160x320 ROI where a bright white warehouse roof moves across the frame
        # while a thin static white signature stays fixed at y=90..93, x=80..240
        frames = []
        for t in range(20):
            f = np.full((160, 320, 3), [35, 28, 25], dtype=np.uint8)
            # Moving bright white roof (40x36) panning 10px per frame
            rx = (t * 11) % 260
            f[55:95, rx:rx + 40] = np.array([225, 225, 230], dtype=np.uint8)
            # Static thin signature at y=110..113, x=80..240 (visible on frames 0..15, blinked off on 16..19)
            if t < 16:
                f[110:113, 80:240] = np.array([235, 235, 238], dtype=np.uint8)
            frames.append(f)

        group = {
            'roi': (0, 0, 320, 160),
            't_start': 0.0,
            't_end': 10.0,
            'boxes': [{
                'px_box': (40, 40, 280, 140),
                'roi': (0, 0, 320, 160),
                't_start': 0.0,
                't_end': 10.0,
                'mode': 'stroke',
                'sensitivity': 0.55,
                'dilate_px': 3,
            }],
        }
        masks = worker.build_temporal_group_masks(frames, group, clip_offset=0.0, fps=30.0)
        self.assertEqual(len(masks), 20)
        # Frame 5: static signature at y=111 must be 100% masked
        self.assertTrue(np.all(masks[5][111, 90:230] > 0))
        # Frame 5: moving white warehouse roof at y=60..85 (away from y=110 signature) must NOT be masked!
        roof_fp = float((masks[5][60:85, :] > 0).mean())
        self.assertEqual(roof_fp, 0.0, f'Moving bright warehouse roof was falsely masked ({roof_fp:.2%})')
        # Frame 18 (blinking logo faded out): mask must be completely empty even though bright roof is still present!
        self.assertEqual(int(masks[18].max()), 0, 'Blinked-off frame should have empty mask despite moving bright roof')

    def _drone_logo_masks(self, alpha):
        """Masks for a fixed white watermark (per-pixel opacity `alpha`) over flycam ground that slides
        under it every frame, with the user's box at (80, 80)-(320, 150)."""
        from scipy import ndimage
        rng = np.random.default_rng(7)
        tex = ndimage.gaussian_filter(rng.uniform(0, 1, (200, 1400)), 1.6)
        tex = (tex - tex.min()) / (tex.max() - tex.min())
        tex = np.clip((tex - 0.5) * 2.2 + 0.5, 0, 1) * 170.0 + 15.0
        frames = []
        for t in range(40):
            bg = tex[:, t * 23:t * 23 + 400]
            lum = bg * (1.0 - alpha) + 245.0 * alpha
            frames.append(np.repeat(np.clip(lum, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2))
        group = {
            'roi': (0, 0, 400, 200),
            't_start': 0.0,
            't_end': 10.0,
            'boxes': [{
                'px_box': (80, 80, 320, 150),
                'roi': (0, 0, 400, 200),
                't_start': 0.0,
                't_end': 10.0,
                'mode': 'stroke',
                'sensitivity': 0.55,
                'dilate_px': 3,
            }],
        }
        return worker.build_temporal_group_masks(frames, group, clip_offset=0.0, fps=30.0)

    @staticmethod
    def _text_strokes():
        strokes = np.zeros((200, 400))
        for x0 in range(110, 290, 22):
            strokes[118:140, x0:x0 + 3] = 1.0
        strokes[128:131, 110:290] = 1.0
        return strokes

    def test_static_logo_over_drone_footage_masks_faint_thin_parts(self):
        # The word is solid white, but the small bird above it is thin and semi-transparent, so its
        # pixels follow the moving ground and vary a lot over time. Before the fix those parts never
        # became seeds and stayed on screen after removal ("Bay cùng em" clip, Dec 2026).
        from scipy import ndimage
        bird_lines = np.zeros((200, 400))
        bird_lines[96:98, 230:290] = 1.0
        bird_lines[92:100, 258:260] = 1.0
        alpha = np.maximum(ndimage.gaussian_filter(self._text_strokes(), 0.7),
                           0.55 * ndimage.gaussian_filter(bird_lines, 0.5))
        word = alpha >= 0.6
        bird = bird_lines > 0
        masks = self._drone_logo_masks(alpha)
        for idx in (3, 20, 37):
            m = masks[idx] > 0
            self.assertTrue(np.all(m[word]), f'frame {idx}: word not fully masked')
            self.assertGreaterEqual(float(m[bird].mean()), 0.98, f'frame {idx}: faint bird left on screen')
            far = np.ones_like(m)
            far[70:160, 60:340] = False
            self.assertLess(float(m[far].mean()), 0.01, f'frame {idx}: moving ground masked away from the logo')

    def test_static_text_keeps_vietnamese_diacritics(self):
        # Accents are small marks apart from their letter, and a tilde can sit on top of a
        # circumflex ("ễ"). They were dropped as noise and stayed on screen ("Đá Nguyễn Realtor").
        from scipy import ndimage
        marks = np.zeros((200, 400))
        marks[113:115, 110:113] = 1.0  # acute over the first letter
        marks[113:115, 176:179] = 1.0  # circumflex
        marks[108:110, 175:180] = 1.0  # tilde above the circumflex
        alpha = np.maximum(ndimage.gaussian_filter(self._text_strokes(), 0.7), ndimage.gaussian_filter(marks, 0.5))
        masks = self._drone_logo_masks(alpha)
        for idx in (3, 20, 37):
            m = masks[idx] > 0
            for name, ys, xs in (('acute', slice(113, 115), slice(110, 113)),
                                 ('circumflex', slice(113, 115), slice(176, 179)),
                                 ('tilde', slice(108, 110), slice(175, 180))):
                self.assertTrue(np.all(m[ys, xs]), f'frame {idx}: {name} left on screen')

    def test_box_mode_masks_entire_selection(self):
        crop = np.zeros((64, 96, 3), dtype=np.uint8)
        mask = worker.extract_stroke_mask(crop, mode='box')
        self.assertTrue(np.all(mask == 255))

    def test_roi_bounds_are_divisible_by_8_and_clamped(self):
        for fw, fh in ((720, 1280), (1080, 1920), (467, 218)):
            for box in (
                {'x': 0.30, 'y': 0.70, 'w': 0.42, 'h': 0.10},
                {'x': 0.0, 'y': 0.0, 'w': 0.15, 'h': 0.08},
                {'x': 0.88, 'y': 0.91, 'w': 0.12, 'h': 0.09},
            ):
                rx0, ry0, rx1, ry1 = worker.compute_roi_bounds(box, fw, fh)
                rw, rh = rx1 - rx0, ry1 - ry0
                self.assertGreaterEqual(rx0, 0)
                self.assertGreaterEqual(ry0, 0)
                self.assertLessEqual(rx1, fw)
                self.assertLessEqual(ry1, fh)
                self.assertEqual(rw % 8, 0, f'ROI width {rw} not divisible by 8 for frame {fw}x{fh}')
                self.assertEqual(rh % 8, 0, f'ROI height {rh} not divisible by 8 for frame {fw}x{fh}')
                # Inner selection box must stay enclosed inside ROI
                bx0 = round(box['x'] * fw)
                by0 = round(box['y'] * fh)
                bx1 = min(fw, round((box['x'] + box['w']) * fw))
                by1 = min(fh, round((box['y'] + box['h']) * fh))
                self.assertLessEqual(rx0, bx0)
                self.assertLessEqual(ry0, by0)
                self.assertGreaterEqual(rx1, min(fw - (fw % 8), bx1))
                self.assertGreaterEqual(ry1, min(fh - (fh % 8), by1))

    def test_group_boxes_separates_distant_rois_and_merges_overlapping(self):
        boxes = [
            # Lower-center signature across full clip
            {'x': 0.28, 'y': 0.70, 'w': 0.44, 'h': 0.10, 't_start': 0.0, 't_end': None, 'mode': 'stroke'},
            # Slightly overlapping underline adjustment at same place
            {'x': 0.32, 'y': 0.74, 'w': 0.38, 'h': 0.08, 't_start': 0.0, 't_end': None, 'mode': 'stroke'},
            # Distant upper-left TikTok badge only at 18.5s..22.0s
            {'x': 0.03, 'y': 0.08, 'w': 0.28, 'h': 0.07, 't_start': 18.5, 't_end': 22.0, 'mode': 'stroke'},
        ]
        groups = worker.group_boxes(boxes, frame_w=720, frame_h=1280, duration=43.0)
        self.assertEqual(len(groups), 2, 'Overlapping lower boxes should merge; upper-left badge must stay separate')
        counts = sorted(len(g['boxes']) for g in groups)
        self.assertEqual(counts, [1, 2])

    def test_blend_roi_preserves_100_percent_exact_pixels_outside_mask(self):
        rng = np.random.default_rng(42)
        orig = rng.integers(0, 256, size=(320, 240, 3), dtype=np.uint8)
        roi_bounds = (40, 80, 200, 176)  # 160x96
        rx0, ry0, rx1, ry1 = roi_bounds
        pred_roi = np.full((ry1 - ry0, rx1 - rx0, 3), 12, dtype=np.uint8)
        mask_roi = np.zeros((ry1 - ry0, rx1 - rx0), dtype=np.uint8)
        mask_roi[40:46, 30:120] = 255  # Thin horizontal stroke inside ROI

        composited = worker.blend_roi_into_frame(orig, pred_roi, mask_roi, roi_bounds, feather_sigma=1.0)

        # Outside ROI: 100% bit-identical
        self.assertTrue(np.array_equal(composited[:ry0], orig[:ry0]))
        self.assertTrue(np.array_equal(composited[ry1:], orig[ry1:]))
        self.assertTrue(np.array_equal(composited[:, :rx0], orig[:, :rx0]))
        self.assertTrue(np.array_equal(composited[:, rx1:], orig[:, rx1:]))

        # Inside ROI far from the stroke (e.g. top 30 rows of ROI): 100% bit-identical!
        self.assertTrue(np.array_equal(composited[ry0:ry0 + 30, rx0:rx1], orig[ry0:ry0 + 30, rx0:rx1]))

        # Directly on the masked stroke center: replaced by pred_roi
        self.assertTrue(np.all(composited[ry0 + 43, rx0 + 40:rx0 + 110] == 12))


class TestStudioInpaintIntegration(unittest.TestCase):
    def test_build_output_path_avoids_overwriting_existing_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'Hoang hon Nha hat Song Xanh [2256396005305554].mp4'
            src.write_bytes(b'video')
            out1 = studio_inpaint.build_output_path(src)
            self.assertEqual(out1.name, 'Hoang hon Nha hat Song Xanh [2256396005305554] [clean].mp4')
            out1.write_bytes(b'clean1')
            out2 = studio_inpaint.build_output_path(src)
            self.assertEqual(out2.name, 'Hoang hon Nha hat Song Xanh [2256396005305554] [clean 2].mp4')

    def test_resolve_target_blocks_path_traversal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'downloads'
            root.mkdir()
            secret = Path(tmp) / 'outside.mp4'
            secret.write_bytes(b'secret')
            self.assertIsNone(studio_inpaint.resolve_video_target(root, '../outside.mp4'))
            inside = root / 'clip.mp4'
            inside.write_bytes(b'ok')
            self.assertEqual(studio_inpaint.resolve_video_target(root, 'clip.mp4'), inside.resolve())

    def test_inpaint_status_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(studio_inpaint, 'AI_DIR', Path(tmp) / 'ai-inpaint'):
                studio_inpaint.invalidate_runtime_cache()
                st = studio_inpaint.get_engine_status()
                self.assertIn('ready', st)
                self.assertIn('weights_ready', st)
                self.assertIn('device', st)
                self.assertIn('installing', st)
                # Server must expose inpaint module cleanly
                self.assertTrue(hasattr(studio_server, 'inpaint'))

    def test_http_cached_image_returns_etag_and_304(self):
        import threading
        import urllib.error
        import urllib.request
        from http.server import ThreadingHTTPServer

        with tempfile.TemporaryDirectory() as tmp:
            thumb = Path(tmp) / 'sample.png'
            thumb.write_bytes(b'\x89PNG\r\n\x1a\nfake-png-payload')
            srv = ThreadingHTTPServer(('127.0.0.1', 0), studio_server.Handler)
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                with (
                    mock.patch.object(studio_server.Handler, 'resolve_inpaint_source', return_value=thumb),
                    mock.patch.object(studio_inpaint, 'extract_frame_cached', return_value=thumb),
                ):
                    url = f'http://127.0.0.1:{port}/api/inpaint/frame?path=v.mp4&t=1.0'
                    with urllib.request.urlopen(url, timeout=5) as r1:
                        etag = r1.headers.get('ETag')
                        cc = r1.headers.get('Cache-Control')
                        body = r1.read()
                    self.assertEqual(body, thumb.read_bytes())
                    self.assertTrue(etag)
                    self.assertIn('max-age=3600', cc)

                    req2 = urllib.request.Request(url, headers={'If-None-Match': etag})
                    with self.assertRaises(urllib.error.HTTPError) as ctx:
                        urllib.request.urlopen(req2, timeout=5)
                    self.assertEqual(ctx.exception.code, 304)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_probe_video_handles_vietnamese_and_fullwidth_quote_filename(self):
        import shutil
        import subprocess
        ffmpeg_bin = shutil.which('ffmpeg')
        ffprobe_bin = shutil.which('ffprobe')
        if not ffmpeg_bin or not ffprobe_bin:
            self.skipTest('ffmpeg/ffprobe not installed')
        with tempfile.TemporaryDirectory() as tmp:
            # 'ờ' in 'người' encodes to UTF-8 E1 BB 9D; byte 0x9D crashes Windows cp1252 subprocess text=True
            tricky_mp4 = Path(tmp) / 'The Kross đã lên đèn, thiếu một người ＂bay cùng em＂ [7715430950766759186].mp4'
            subprocess.run(
                [
                    ffmpeg_bin, '-hide_banner', '-loglevel', 'error',
                    '-f', 'lavfi', '-i', 'color=c=black:s=320x240:d=0.2',
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-y', str(tricky_mp4),
                ],
                check=True,
            )
            meta = worker.probe_video(ffprobe_bin, str(tricky_mp4))
            self.assertEqual(meta['width'], 320)
            self.assertEqual(meta['height'], 240)

    def test_sanitize_video_stem_and_zalo_short_filenames(self):
        import unicodedata
        import manager as studio_manager

        fb_raw = (
            '1K views · 13 reactions ｜ QUẬN NHẤT MỚI – NƠI NHỊP ĐẬP PHỒN HOA '
            'CHẠM SÓNG ĐẠI DƯƠNG 🌊✨ Nếu mỗi đô thị đều có một trái tim không ngủ '
            '#VinhTien #QuanNhatMoi'
        )
        clean = studio_manager.sanitize_video_stem(fb_raw, max_chars=48)
        self.assertLessEqual(len(clean), 48)
        self.assertEqual(unicodedata.normalize('NFC', clean), clean)
        self.assertFalse(clean.lower().startswith('1k'))
        self.assertNotIn('reactions', clean.lower())
        self.assertNotIn('🌊', clean)
        self.assertNotIn('✨', clean)
        self.assertNotIn('｜', clean)
        self.assertNotIn('#', clean)
        self.assertTrue(all(ord(c) <= 0xFFFF for c in clean))
        self.assertIsNone(studio_manager.INVALID_NAME.search(clean))
        self.assertTrue(clean.startswith('QUẬN NHẤT MỚI'))
        # Must truncate on word boundary, never half-word like 'ĐẠI D' or 'một tr'
        self.assertIn(clean.split()[-1], ('PHỒN', 'HOA', 'CHẠM', 'SÓNG', 'ĐẠI', 'DƯƠNG'))

        # Vietnamese engagement & multiple counters + NFD normalization
        vn_nfd = unicodedata.normalize(
            'NFD',
            '15,2K lượt xem · 149 cảm xúc · 32 bình luận | 🎬 BẠN ĐANG ĐIỀU KHIỂN AI, HAY CHẠY THEO AI？',
        )
        clean_vn = studio_manager.sanitize_video_stem(vn_nfd, max_chars=48)
        self.assertTrue(clean_vn.startswith('BẠN ĐANG ĐIỀU KHIỂN AI'))
        self.assertEqual(unicodedata.normalize('NFC', clean_vn), clean_vn)
        self.assertLessEqual(len(clean_vn), 48)

        # Long Facebook downloaded file passed into upscale / inpaint must produce short Zalo-safe output path (<= 70 chars)
        with tempfile.TemporaryDirectory() as tmp:
            long_src = Path(tmp) / (
                '1K views · 13 reactions ｜ QUẬN NHẤT MỚI – NƠI NHỊP ĐẬP PHỒN HOA '
                'CHẠM SÓNG ĐẠI DƯƠNG 🌊✨ Nếu mỗi đô thị đều có một tr [1607020458126912].mp4'
            )
            long_src.write_bytes(b'00')
            up_out = studio_inpaint.build_upscale_output_path(long_src, '2k', fps_tag='60fps')
            clean_out = studio_inpaint.build_output_path(long_src)
            self.assertLessEqual(len(up_out.name), 70)
            self.assertLessEqual(len(clean_out.name), 70)
            self.assertNotIn('🌊', up_out.name)
            self.assertNotIn('1K views', up_out.name)
            self.assertTrue(up_out.name.endswith(' [2K 60fps].mp4'))
            self.assertTrue(clean_out.name.endswith(' [clean].mp4'))

            # Post-download job filename normalizer renames downloaded long files to crisp Zalo-safe names
            dl_file = Path(tmp) / '1K views · 13 reactions ｜ QUẬN NHẤT MỚI 🌊✨ [1607020458126912].mp4'
            dl_file.write_bytes(b'video-bytes')
            job = {
                'id': 'job1',
                'title': fb_raw,
                'filepath': str(dl_file),
                '_files': {'1607020458126912': str(dl_file)},
                '_titles': {'1607020458126912': fb_raw},
            }
            studio_server.normalize_downloaded_job_files(job)
            new_fp = Path(job['filepath'])
            self.assertTrue(new_fp.is_file())
            self.assertFalse(dl_file.exists())
            self.assertLessEqual(len(new_fp.name), 56)
            self.assertNotIn('🌊', new_fp.name)
            self.assertNotIn('1K views', new_fp.name)
            self.assertTrue(new_fp.name.startswith('QUẬN NHẤT MỚI'))

    def test_repasted_link_gets_its_files_back_from_the_archive(self):
        # Pasting a link again: yt-dlp skips it (already in the archive), so the item finished with
        # no file and lost its "Xóa logo AI" / upscale buttons.
        with tempfile.TemporaryDirectory() as tmp:
            arch = Path(tmp) / 'a.txt'
            video = Path(tmp) / 'Metro.mp4'
            video.write_bytes(b'v')
            opts = {'download_archive': str(arch)}

            # Downloaded with this version: the file is remembered and reattached.
            arch.write_text('youtube abc\n', encoding='utf-8')
            studio_server._remember_archive_files(opts, {'_files': {'abc': str(video)}})
            job = {}
            self.assertFalse(studio_server._reuse_archived_files(opts, job))
            self.assertEqual(job['_files'], {'abc': str(video)})
            self.assertEqual(job['filepath'], str(video))

            # The user deleted the file: drop it from the archive so it downloads again.
            video.unlink()
            job = {}
            self.assertTrue(studio_server._reuse_archived_files(opts, job))
            self.assertEqual(arch.read_text(encoding='utf-8'), '')
            self.assertNotIn('_files', job)

            # A single video downloaded by an older version (file unknown): download it again.
            Path(str(arch) + '.files.json').unlink()
            arch.write_text('youtube old\n', encoding='utf-8')
            self.assertTrue(studio_server._reuse_archived_files(opts, {}))
            self.assertEqual(arch.read_text(encoding='utf-8'), '')

            # A playlist from an older version: keep it, never download the whole list again.
            arch.write_text('youtube p1\nyoutube p2\n', encoding='utf-8')
            self.assertFalse(studio_server._reuse_archived_files(opts, {}))
            self.assertEqual(arch.read_text(encoding='utf-8'), 'youtube p1\nyoutube p2\n')


if __name__ == '__main__':
    unittest.main()
