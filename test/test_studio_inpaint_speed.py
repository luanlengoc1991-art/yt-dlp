#!/usr/bin/env python3
"""TDD test suite cho luồng Xóa logo AI (ProPainter) tốc độ cao v1.9.7:
- Tách Mask hình thái học bằng Tensor GPU khớp >=98% IoU với SciPy CPU.
- Nhận diện trọn vẹn chữ tiêu đề 3D nét dày (>35px) kèm bóng đổ 3D gắn liền trên nền chuyển động (không bị rỗng ruột chữ).
- Kích hoạt nhân FlashAttention (scaled_dot_product_attention) cho SparseWindowAttention khớp sai số số học.
- Tự thu gọn Tight-ROI + đưa về độ phân giải gốc chuẩn ProPainter + nội suy nhịp thông minh cho video 60fps dài.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GUI_DIR = ROOT / 'gui'
for _p in (str(ROOT), str(GUI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inpaint as studio_inpaint  # noqa: E402
import propainter_worker as pw  # noqa: E402


class TestFastGpuInpaintAnd3DLogoMask(unittest.TestCase):
    def test_1_gpu_batch_stroke_mask_matches_scipy_cpu_exact(self):
        """extract_stroke_masks_batch phải tồn tại và khớp >=98% IoU với extract_stroke_mask chuẩn."""
        self.assertTrue(hasattr(pw, 'extract_stroke_masks_batch'))
        rng = np.random.default_rng(123)
        base = rng.integers(70, 78, size=(6, 160, 240, 3), dtype=np.uint8)
        # Vẽ chữ trắng mảnh ở 4 khung đầu, 2 khung cuối nền sạch chỉ có nhiễu cảm biến nhẹ ±4
        for i in range(4):
            base[i, 60:64, 50:190] = 240
            base[i, 50:90, 118:122] = 235

        batch_masks = pw.extract_stroke_masks_batch(base, sensitivity=0.55, dilate_px=3)
        self.assertEqual(batch_masks.shape, (6, 160, 240))
        self.assertEqual(batch_masks.dtype, np.uint8)
        for i in range(4):
            ref = pw.extract_stroke_mask(base[i], mode='stroke', sensitivity=0.55, dilate_px=3)
            inter = int(((batch_masks[i] > 0) & (ref > 0)).sum())
            union = max(1, int(((batch_masks[i] > 0) | (ref > 0)).sum()))
            self.assertGreaterEqual(inter / union, 0.98, f'Frame {i} IoU quá thấp: {inter / union}')
        self.assertEqual(int(batch_masks[4].sum()), 0)
        self.assertEqual(int(batch_masks[5].sum()), 0)

    def test_2_thick_3d_extruded_static_banner_has_no_hollow_interior_or_shadow_leak(self):
        """Logo tiêu đề 3D nét dày 40px + viền bóng 3D nâu sẫm đứng yên trên mặt đường di chuyển
        phải được phủ kín 100% cả ruột chữ lẫn viền bóng 3D (không để lọt pixel màu chữ vào ProPainter)."""
        n, rh, rw = 28, 220, 320
        frames = []
        for idx in range(n):
            # Mặt đường + vạch trắng di chuyển dọc theo flycam
            road = np.full((rh, rw, 3), 78, dtype=np.uint8)
            stripe_y = (idx * 17) % rh
            road[stripe_y:min(rh, stripe_y + 24), 140:152] = 215
            # Khối chữ 3D dày 42px (vàng cam tươi) + viền bóng 3D nâu đen dày 7px bên dưới
            road[86 + 7:128 + 7, 60 + 5:260 + 5] = np.array([38, 16, 4], dtype=np.uint8)   # bóng 3D tối
            road[86:128, 60:260] = np.array([250, 185, 20], dtype=np.uint8)                # mặt chữ 3D dày 42px
            frames.append(road)

        group = {
            'roi': (0, 0, rw, rh),
            't_start': 0.0,
            't_end': 10.0,
            'boxes': [{
                'px_box': (40, 65, 280, 155),
                'roi': (0, 0, rw, rh),
                't_start': 0.0,
                't_end': 10.0,
                'mode': 'stroke',
                'sensitivity': 0.55,
                'dilate_px': 3,
            }],
        }
        masks = pw.build_temporal_group_masks(frames, group, clip_offset=0.0, fps=30.0)
        self.assertEqual(len(masks), n)
        m_mid = masks[n // 2] > 0
        # Tâm ruột chữ dày 42px (y=107, x=160) VÀ viền bóng 3D (y=132, x=160) bắt buộc phải nằm trong Mask!
        interior_coverage = float(m_mid[90:124, 70:250].mean())
        shadow_coverage = float(m_mid[128:134, 70:250].mean())
        outside_road_leak = float(m_mid[10:50, 10:300].mean())
        self.assertGreaterEqual(interior_coverage, 0.99, f'Ruột chữ 3D dày bị rỗng: {interior_coverage}')
        self.assertGreaterEqual(shadow_coverage, 0.95, f'Viền bóng 3D bị lọt ngoài mask: {shadow_coverage}')
        self.assertEqual(outside_road_leak, 0.0, 'Không được lan mask ra mặt đường sạch bên ngoài')

    def test_3_propainter_sdpa_flash_attention_patch_matches_reference_math(self):
        """Bản vá FlashAttention (scaled_dot_product_attention) cho SparseWindowAttention phải khớp kết quả gốc."""
        self.assertTrue(hasattr(pw, 'patch_propainter_fast_attention'))
        p_dir, _ = studio_inpaint.propainter_paths()
        if not (p_dir / 'model' / 'modules' / 'sparse_transformer.py').is_file():
            self.skipTest('ProPainter source not installed on this runner')
        if str(p_dir) not in sys.path:
            sys.path.insert(0, str(p_dir))
        from model.modules.sparse_transformer import SparseWindowAttention

        torch.manual_seed(7)
        swa = SparseWindowAttention(dim=128, n_head=4, window_size=(5, 9), pool_size=(4, 4)).eval()
        x = torch.randn(1, 7, 10, 18, 128)
        mask = (torch.rand(1, 5, 10, 18, 1) > 0.5).float()
        t_ind = torch.tensor([0, 2, 4, 6])
        with torch.no_grad():
            orig_forward = SparseWindowAttention.forward
            y_ref = orig_forward(swa, x, mask, t_ind)
            pw.patch_propainter_fast_attention(p_dir)
            y_fast = swa(x, mask, t_ind)
        max_err = float((y_ref - y_fast).abs().max().item())
        self.assertLess(max_err, 1e-4, f'SDPA sai khác so với attention gốc: {max_err}')

    def test_4_accelerated_roi_plan_tightens_bbox_scales_huge_roi_and_interpolates_60fps(self):
        """plan_accelerated_inpaint phải thu gọn ROI theo vùng mask thật, hạ cỡ vùng quá lớn về chuẩn ProPainter,
        và chọn nhịp keyframe thông minh cho video 60fps dài."""
        self.assertTrue(hasattr(pw, 'plan_accelerated_inpaint'))
        masks = [np.zeros((496, 760), dtype=np.uint8) for _ in range(240)]
        for m in masks:
            m[80:380, 120:640] = 255  # chữ thực tế chỉ chiếm 520x300 nằm giữa khung 760x496

        plan = pw.plan_accelerated_inpaint(masks, fps=60.0)
        tx0, ty0, tx1, ty1 = plan['tight_box']
        self.assertLess(tx1 - tx0, 760)
        self.assertLess(ty1 - ty0, 496)
        self.assertEqual((tx1 - tx0) % 8, 0)
        self.assertEqual((ty1 - ty0) % 8, 0)
        ww, wh = plan['work_size']
        self.assertLessEqual(ww * wh, 170_000, 'Kích thước làm việc ProPainter phải nằm trong ngưỡng tối ưu VRAM')
        self.assertEqual(ww % 8, 0)
        self.assertEqual(wh % 8, 0)
        self.assertIn(plan['temporal_stride'], (2, 3))

    def test_5_auto_expands_clipped_letter_and_connected_black_wingtips_without_bush_leak(self):
        """Khi người dùng kéo khung hơi hẹp cắt mất chữ 'S' ở mép phải (+24px ngoài px_box) và logo có chóp cánh đen
        dài 30px gắn liền thân trắng, Mask phải tự mở biên bắt trọn cả chữ 'S' lẫn chóp cánh đen 100%."""
        n, rh, rw = 24, 240, 380
        frames = []
        for idx in range(n):
            road = np.full((rh, rw, 3), 82, dtype=np.uint8)
            sy = (idx * 19) % rh
            road[sy:min(rh, sy + 20), 170:182] = 220
            # Thân chim trắng ở x=120..160, y=62..74 + chóp cánh đen dài 28px vươn sang trái x=92..120, y=62..70
            road[62:74, 120:160] = np.array([245, 245, 248], dtype=np.uint8)
            road[62:70, 92:120] = np.array([10, 10, 12], dtype=np.uint8)
            # Dòng chữ vàng kéo dài tới x=326 (vượt quá mép phải px_box x=302 tới 24px!)
            road[100:132, 95:326] = np.array([250, 190, 22], dtype=np.uint8)
            frames.append(road)

        group = {
            'roi': (0, 0, rw, rh),
            't_start': 0.0,
            't_end': 10.0,
            'boxes': [{
                # Người dùng kéo hẹp mép phải ở x=302 (cắt mất 24px chữ 'S' ở 302..326)
                'px_box': (85, 50, 302, 160),
                'roi': (0, 0, rw, rh),
                't_start': 0.0,
                't_end': 10.0,
                'mode': 'stroke',
                'sensitivity': 0.55,
                'dilate_px': 4,
            }],
        }
        masks = pw.build_temporal_group_masks(frames, group, clip_offset=0.0, fps=30.0)
        m_mid = masks[n // 2] > 0
        clipped_s_cov = float(m_mid[102:130, 303:325].mean())
        black_wingtip_cov = float(m_mid[63:69, 94:118].mean())
        self.assertGreaterEqual(clipped_s_cov, 0.98, f'Phần chữ bị cắt mép phải px_box chưa được tự mở biên: {clipped_s_cov}')
        self.assertGreaterEqual(black_wingtip_cov, 0.95, f'Chóp cánh đen 28px gắn liền logo chưa được phủ kín: {black_wingtip_cov}')

    def test_6_perspective_structure_and_grain_reconstruction_eliminates_blur_and_preserves_lines(self):
        """reconstruct_realistic_1080p_sequence_gpu phải khôi phục sắc nét vạch kẻ đường chéo phối cảnh xuyên qua vùng
        CNN bị mờ bệt, tái tạo hạt vi mô mặt nhựa khớp vùng sạch xung quanh, và không sinh vệt viền 1px."""
        self.assertTrue(hasattr(pw, 'reconstruct_realistic_1080p_sequence_gpu'))
        rng = np.random.default_rng(2026)
        h, w = 280, 320
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

        # Mặt đường nhựa xám có hạt cảm biến thật (std ~ 2.6) + vạch kẻ trắng chéo (slope dx/dy = -0.22)
        grain = rng.normal(0.0, 2.6, size=(h, w, 1)).astype(np.float32)
        clean_gt = np.clip(74.0 + grain + np.array([0.0, 1.0, 6.0], dtype=np.float32), 0, 255)
        line_x = 185.0 - 0.22 * (yy - 40.0)
        on_line = np.abs(xx - line_x) <= 3.2
        clean_gt[on_line] = np.clip(224.0 + grain[on_line, 0:1], 0, 255)
        clean_u8 = clean_gt.round().astype(np.uint8)

        # Vùng mask tĩnh lớn (y=80..205, x=70..250) có dự đoán CNN bị mờ bệt (vạch trắng bị nhòe còn xám mờ, mất sạch hạt)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[80:205, 70:250] = 255
        orig_with_logo = clean_u8.copy()
        orig_with_logo[90:195, 80:240] = np.array([248, 185, 25], dtype=np.uint8)

        blurry_pred = clean_u8.copy()
        blurry_pred[80:205, 70:250] = np.array([76, 77, 82], dtype=np.uint8)

        ff = torch.zeros((2, 2, h, w), dtype=torch.float32)
        fb = torch.zeros((2, 2, h, w), dtype=torch.float32)
        out_seq, _, _ = pw.reconstruct_realistic_1080p_sequence_gpu(
            [orig_with_logo] * 3,
            [blurry_pred] * 3,
            [mask] * 3,
            ff,
            fb,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        )
        rec_mid = out_seq[1].astype(np.float32)

        # 1) Tâm vạch kẻ trắng chéo ở ngay giữa vùng mask (y=142) phải được nối liền sắc nét (độ sáng >= 185)
        mid_y = 142
        mid_lx = round(185.0 - 0.22 * (mid_y - 40.0))
        line_lum = float(rec_mid[mid_y, mid_lx].mean())
        road_lum = float(rec_mid[mid_y, mid_lx - 24].mean())
        self.assertGreaterEqual(line_lum, 185.0, f'Vạch kẻ chéo giữa vùng xóa vẫn bị đứt/mờ: {line_lum}')
        self.assertGreaterEqual(line_lum - road_lum, 90.0, f'Độ tương phản vạch kẻ quá thấp: {line_lum - road_lum}')

        # 2) Vùng mặt nhựa đường phẳng trong mask (x=90..135, y=105..180) phải có vân hạt tự nhiên (không phẳng lì std=0 như nhựa giả)
        asphalt_patch = rec_mid[105:180, 90:135, 1]
        hf = asphalt_patch[1:, :] - asphalt_patch[:-1, :]
        hf_std = float(hf.std())
        self.assertGreaterEqual(hf_std, 1.0, f'Vùng xóa bị bệt mờ thiếu vân hạt tự nhiên (hf_std={hf_std:.3f})')
        self.assertLessEqual(hf_std, 8.0, f'Vân hạt quá gắt hoặc nhiễu lưới (hf_std={hf_std:.3f})')
        self.assertLess(float(np.abs(hf).max()), 18.0, 'Xuất hiện vệt cắt 1px bất thường trên nền nhựa phẳng')

    def test_7_temporal_clean_plate_donor_warp_recovers_true_moving_road_features(self):
        """Khi camera bay dọc mặt đường (dy = +12 px/khung) qua dưới logo đứng yên, các chi tiết vạch đứt đoạn
        xuất hiện ở khung trước/sau phải được kéo trực tiếp từ pixel thật 1080p vào tâm vùng xóa."""
        self.assertTrue(hasattr(pw, 'reconstruct_realistic_1080p_sequence_gpu'))
        n, h, w = 15, 240, 240
        dy_step = 12
        gt_frames = []
        orig_frames = []
        blur_preds = []
        masks = []

        mask = np.zeros((h, w), dtype=np.uint8)
        mask[84:156, 60:180] = 255  # hộp mask cao 72px ở giữa

        for t in range(n):
            road = np.full((h, w, 3), 72, dtype=np.uint8)
            # Vạch đứt đoạn ngắn cao 26px (không xuyên suốt từ trên xuống dưới ở khung t=7, chỉ lộ rõ ở t=1..3 và t=11..13!)
            dash_y0 = 18 + t * dy_step
            dash_y1 = dash_y0 + 26
            ry0, ry1 = max(0, dash_y0), min(h, dash_y1)
            if ry1 > ry0:
                road[ry0:ry1, 114:126] = 228
            gt_frames.append(road)

            wm = road.copy()
            wm[88:152, 66:174] = np.array([245, 90, 30], dtype=np.uint8)
            orig_frames.append(wm)

            bp = road.copy()
            # Giả lập đầu ra CNN bị mờ: ở khung t=7 (dash nằm trọn trong y=102..128 bên trong mask 84..156), CNN chỉ đoán màu xám mờ 85
            bp[84:156, 60:180] = 76
            blur_preds.append(bp)
            masks.append(mask)

        # Lưu ý quy ước flow_warp của ProPainter:
        # ff[t] đặt trên khung t trỏ tới vị trí tương ứng ở khung t+1 (+12px theo trục y)
        # fb[t] đặt trên khung t+1 trỏ lùi về vị trí tương ứng ở khung t (-12px theo trục y)
        ff = torch.zeros((n - 1, 2, h, w), dtype=torch.float32)
        fb = torch.zeros((n - 1, 2, h, w), dtype=torch.float32)
        ff[:, 1] = float(dy_step)
        fb[:, 1] = float(-dy_step)

        out_seq, _, _ = pw.reconstruct_realistic_1080p_sequence_gpu(
            orig_frames,
            blur_preds,
            masks,
            ff,
            fb,
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'),
        )
        # Tại khung t=7, vạch đứt đoạn nằm trọn ở y=102..128, x=114..126 (100% bên trong mask!)
        dash_rec = float(out_seq[7][106:124, 116:124].mean())
        self.assertGreaterEqual(dash_rec, 195.0, f'Không kéo được vạch đứt đoạn thật 1080p từ khung trước/sau: {dash_rec}')

    def test_8_static_3d_mask_captures_wingtip_antialiased_fringe_without_bridging_row_gap(self):
        """Mask 3D tĩnh phải bắt trọn cả diềm anti-alias mờ ở chóp cánh đen chim hải âu (không sót viền 1px)
        nhưng tuyệt đối không gộp mảng qua khe mặt đường sạch rộng 34px giữa biểu tượng trên và dòng chữ dưới."""
        n, rh, rw = 24, 260, 340
        frames = []
        for idx in range(n):
            road = np.full((rh, rw, 3), 80, dtype=np.uint8)
            sy = (idx * 17) % rh
            road[sy:min(rh, sy + 18), 160:170] = 215
            # Chim trắng trên (y=54..68, x=130..185) + cánh đen (x=96..130) + viền mờ anti-alias 2px ở chóp cánh (RGB=56 trên nền 80)
            road[54:68, 130:185] = 242
            road[55:65, 96:130] = 14
            road[55:65, 94:96] = 56
            # Khe mặt đường sạch hoàn toàn ở y=69..112 (rộng 43px!)
            # Dòng chữ 3D lớn bên dưới (y=113..155, x=75..265)
            road[113:155, 75:265] = np.array([248, 188, 24], dtype=np.uint8)
            frames.append(road)

        group = {
            'roi': (0, 0, rw, rh),
            't_start': 0.0,
            't_end': 10.0,
            'boxes': [{
                'px_box': (65, 42, 275, 175),
                'roi': (0, 0, rw, rh),
                't_start': 0.0,
                't_end': 10.0,
                'mode': 'stroke',
                'sensitivity': 0.55,
                'dilate_px': 3,
            }],
        }
        masks = pw.build_temporal_group_masks(frames, group, clip_offset=0.0, fps=30.0)
        m_mid = masks[n // 2] > 0
        self.assertTrue(np.all(m_mid[57:63, 94:96]), 'Diềm anti-alias 2px ở chóp cánh đen chưa được phủ kín')
        clean_gap_leak = float(m_mid[84:96, 100:220].mean())
        self.assertEqual(clean_gap_leak, 0.0, f'Khe đường sạch giữa chim và chữ bị gộp mảng oan: {clean_gap_leak}')


if __name__ == '__main__':
    unittest.main()
