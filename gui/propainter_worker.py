#!/usr/bin/env python3
"""Worker tách Mask nét chữ + xóa logo bằng ROI ProPainter (GPU CUDA / Apple MPS / CPU).

File này có thể được import để kiểm thử các hàm xử lý ảnh thuần túy (NumPy/SciPy),
hoặc được gọi thành tiến trình con từ gui/inpaint.py bằng Python của AI Engine.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
BELOW_NORMAL_PRIORITY = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0x00004000) if os.name == 'nt' else 0
_MODEL_CACHE: dict = {}
_ENC_CACHE: dict[str, list[str]] = {}


def emit(stage: str, percent: float | None = None, **extra):
    payload = {'stage': stage, **extra}
    if percent is not None:
        payload['percent'] = round(float(percent), 1)
    try:
        print('STUDIO_PROGRESS:' + json.dumps(payload, ensure_ascii=False), flush=True)
    except UnicodeEncodeError:
        print('STUDIO_PROGRESS:' + json.dumps(payload, ensure_ascii=True), flush=True)


def _disk_kernel(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= (r * r)


def _fast_grey_opening_2d(arr: np.ndarray, k: int) -> np.ndarray:
    """Mở hình thái 2D tách chiều O(W*H*k) — khớp 100% với grey_opening 2D O(W*H*k^2), nhanh hơn ~9x."""
    er = ndimage.minimum_filter1d(arr, size=k, axis=0, mode='nearest')
    er = ndimage.minimum_filter1d(er, size=k, axis=1, mode='nearest')
    di = ndimage.maximum_filter1d(er, size=k, axis=0, mode='nearest')
    return ndimage.maximum_filter1d(di, size=k, axis=1, mode='nearest')


def _fast_grey_closing_2d(arr: np.ndarray, k: int) -> np.ndarray:
    di = ndimage.maximum_filter1d(arr, size=k, axis=0, mode='nearest')
    di = ndimage.maximum_filter1d(di, size=k, axis=1, mode='nearest')
    er = ndimage.minimum_filter1d(di, size=k, axis=0, mode='nearest')
    return ndimage.minimum_filter1d(er, size=k, axis=1, mode='nearest')


def extract_stroke_mask(
    rgb_crop: np.ndarray,
    mode: str = 'stroke',
    sensitivity: float = 0.5,
    dilate_px: int = 4,
) -> np.ndarray:
    """Tách mask vùng chữ ký / logo (uint8 0 hoặc 255, shape HxW).

    - mode='box': xóa toàn bộ khung chọn.
    - mode='stroke': dùng Morphological Multi-Channel Top-Hat + Hysteresis để bám sát
      sợi nét chữ trắng/màu và viền nén H.264, giữ nguyên nền sạch giữa các nét chữ,
      đồng thời trả về mask rỗng (0) ở những khung hình chữ chớp tắt.
    """
    h, w = rgb_crop.shape[:2]
    if h == 0 or w == 0:
        return np.zeros((h, w), dtype=np.uint8)
    if mode == 'box':
        return np.full((h, w), 255, dtype=np.uint8)

    sens = float(np.clip(sensitivity, 0.0, 1.0))
    img = rgb_crop.astype(np.float32)

    # Kích thước nhân mở hình thái khớp bề dày nét chữ (9..19 px), bỏ qua dải nền rộng
    k = max(9, min(19, (min(h, w) // 8) | 1))
    if k % 2 == 0:
        k += 1

    opened = np.stack([
        _fast_grey_opening_2d(img[:, :, c], k)
        for c in range(3)
    ], axis=2)
    pos = np.maximum(0.0, img - opened)

    # Nét chữ trắng/sáng nâng cả 3 kênh (min_pos, lum_pos); logo màu neon cực mạnh nâng max_pos
    min_pos = np.min(pos, axis=2)
    lum_pos = 0.2126 * pos[:, :, 0] + 0.7152 * pos[:, :, 1] + 0.0722 * pos[:, :, 2]
    max_pos = np.max(pos, axis=2)
    score = np.maximum(np.maximum(min_pos * 1.32, lum_pos * 0.88), max_pos * 0.45)

    # Ngưỡng trễ (Hysteresis): hạt giống nét chính (high_th) lan ra đuôi nét mờ anti-alias (low_th)
    high_th = 28.0 - 20.0 * sens   # sens=0.5 -> 18.0
    low_th = max(5.5, high_th * 0.45)

    seeds = score >= high_th
    if not np.any(seeds):
        return np.zeros((h, w), dtype=np.uint8)

    grow_mask = score >= low_th
    # Nếu nền bao quanh là nền trời / nền sáng (median độ sáng > 78), cho phép lan từ viền chữ sáng
    # vào đúng viền đen / đĩa tròn đen sát cạnh (max RGB < 34) như huy hiệu TikTok, không chạm vào nền trời!
    bg_lum = 0.299 * opened[:, :, 0] + 0.587 * opened[:, :, 1] + 0.114 * opened[:, :, 2]
    if float(np.median(bg_lum)) > 78.0:
        near_black_badge = (np.max(img, axis=2) < 34.0) & (bg_lum < 60.0)
        grow_mask = grow_mask | near_black_badge

    core = ndimage.binary_propagation(seeds, mask=grow_mask)

    # Loại bỏ hạt nhiễu đơn lẻ < 3 pixel trước khi nở viền
    labeled, n_comp = ndimage.label(core)
    if n_comp > 0:
        sizes = np.bincount(labeled.ravel())
        keep = sizes >= 3
        keep[0] = False
        core = keep[labeled]
        if not np.any(core):
            return np.zeros((h, w), dtype=np.uint8)

    mask = ndimage.binary_closing(core, structure=np.ones((3, 3), dtype=bool))
    if dilate_px and dilate_px > 0:
        mask = ndimage.binary_dilation(mask, structure=_disk_kernel(int(dilate_px)))
    return (mask.astype(np.uint8) * 255)


def _box_to_pixels(box: dict, frame_w: int, frame_h: int) -> tuple[int, int, int, int]:
    x, y, w, h = float(box['x']), float(box['y']), float(box['w']), float(box['h'])
    if max(x, y, w, h) <= 1.0001:
        bx0 = round(x * frame_w)
        by0 = round(y * frame_h)
        bx1 = round((x + w) * frame_w)
        by1 = round((y + h) * frame_h)
    else:
        bx0, by0 = round(x), round(y)
        bx1, by1 = round(x + w), round(y + h)
    bx0 = max(0, min(frame_w - 2, bx0))
    by0 = max(0, min(frame_h - 2, by0))
    bx1 = max(bx0 + 2, min(frame_w, bx1))
    by1 = max(by0 + 2, min(frame_h, by1))
    return bx0, by0, bx1, by1


def _align_interval_8(start: int, end: int, limit: int, min_size: int = 64) -> tuple[int, int]:
    max_aligned = limit - (limit % 8)
    if max_aligned <= 0:
        return 0, limit
    target = max(min(min_size, max_aligned), end - start)
    target = min(max_aligned, ((target + 7) // 8) * 8)
    center = (start + end) // 2
    s = max(0, min(limit - target, center - target // 2))
    e = s + target
    # Đảm bảo bao trọn [start, min(end, limit)] khi có thể
    if s > start:
        s = start
        e = min(limit, s + target)
        if (e - s) % 8 != 0:
            s = max(0, e - target)
    if e < end and end <= limit:
        e = min(limit, max(e, end))
        target = min(max_aligned, ((e - s + 7) // 8) * 8)
        s = max(0, e - target)
        e = s + target
    return s, e


def compute_roi_bounds(
    box: dict,
    frame_w: int,
    frame_h: int,
    min_pad: int = 48,
) -> tuple[int, int, int, int]:
    """Tính khung ROI có đệm ngữ cảnh xung quanh logo và chia hết cho 8 (không cần resize)."""
    bx0, by0, bx1, by1 = _box_to_pixels(box, frame_w, frame_h)
    bw, bh = bx1 - bx0, by1 - by0
    pad_x = min(80, max(min_pad, bw // 6))
    pad_y = min(72, max(min_pad, bh // 3))
    rx0 = max(0, bx0 - pad_x)
    ry0 = max(0, by0 - pad_y)
    rx1 = min(frame_w, bx1 + pad_x)
    ry1 = min(frame_h, by1 + pad_y)
    rx0, rx1 = _align_interval_8(rx0, rx1, frame_w, min_size=64)
    ry0, ry1 = _align_interval_8(ry0, ry1, frame_h, min_size=64)
    return rx0, ry0, rx1, ry1


def _rects_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def group_boxes(
    boxes: list[dict],
    frame_w: int,
    frame_h: int,
    duration: float,
) -> list[dict]:
    """Gom các hộp chọn có ROI giao nhau & trùng thời gian thành nhóm ROI độc lập."""
    items = []
    max_dur = max(0.1, float(duration or 3600.0))
    for raw in boxes:
        bx0, by0, bx1, by1 = _box_to_pixels(raw, frame_w, frame_h)
        roi = compute_roi_bounds(raw, frame_w, frame_h)
        t0 = max(0.0, float(raw.get('t_start') or 0.0))
        t_end_raw = raw.get('t_end')
        t1 = max_dur if t_end_raw in (None, '', 0) else min(max_dur, max(t0 + 0.05, float(t_end_raw)))
        items.append({
            'px_box': (bx0, by0, bx1, by1),
            'roi': roi,
            't_start': t0,
            't_end': t1,
            'mode': raw.get('mode') or 'stroke',
            'sensitivity': float(raw.get('sensitivity', 0.5)),
            'dilate_px': int(raw.get('dilate_px', 3)),
        })

    groups: list[dict] = []
    for it in items:
        merged = False
        for g in groups:
            time_overlap = not (it['t_end'] < g['t_start'] or g['t_end'] < it['t_start'])
            if time_overlap and _rects_overlap(it['roi'], g['roi']):
                ux0 = min(g['roi'][0], it['roi'][0])
                uy0 = min(g['roi'][1], it['roi'][1])
                ux1 = max(g['roi'][2], it['roi'][2])
                uy1 = max(g['roi'][3], it['roi'][3])
                ux0, ux1 = _align_interval_8(ux0, ux1, frame_w, min_size=64)
                uy0, uy1 = _align_interval_8(uy0, uy1, frame_h, min_size=64)
                g['roi'] = (ux0, uy0, ux1, uy1)
                g['t_start'] = min(g['t_start'], it['t_start'])
                g['t_end'] = max(g['t_end'], it['t_end'])
                g['boxes'].append(it)
                merged = True
                break
        if not merged:
            groups.append({
                'roi': it['roi'],
                't_start': it['t_start'],
                't_end': it['t_end'],
                'boxes': [it],
            })
    return groups


def build_group_frame_mask(
    roi_frame: np.ndarray,
    group: dict,
    timestamp: float,
) -> np.ndarray:
    """Tạo mask tổng hợp (HxW uint8) cho 1 khung ROI tại thời điểm timestamp."""
    rx0, ry0, rx1, ry1 = group['roi']
    rh, rw = ry1 - ry0, rx1 - rx0
    combined = np.zeros((rh, rw), dtype=np.uint8)
    for b in group['boxes']:
        if timestamp + 1e-3 < b['t_start'] or timestamp - 1e-3 > b['t_end']:
            continue
        bx0, by0, bx1, by1 = b['px_box']
        lx0 = max(0, bx0 - rx0)
        ly0 = max(0, by0 - ry0)
        lx1 = min(rw, bx1 - rx0)
        ly1 = min(rh, by1 - ry0)
        if lx1 <= lx0 or ly1 <= ly0:
            continue
        if b['mode'] == 'box':
            combined[ly0:ly1, lx0:lx1] = 255
            continue
        # Lấy thêm viền ngữ cảnh bên ngoài khung chọn để grey_opening không tạo bóng giả ở mép cắt
        ctx = 24
        cx0, cy0 = max(0, lx0 - ctx), max(0, ly0 - ctx)
        cx1, cy1 = min(rw, lx1 + ctx), min(rh, ly1 + ctx)
        ctx_patch = roi_frame[cy0:cy1, cx0:cx1]
        ctx_mask = extract_stroke_mask(
            ctx_patch, mode=b['mode'], sensitivity=b['sensitivity'], dilate_px=b['dilate_px'],
        )
        sub_mask = ctx_mask[ly0 - cy0:ly1 - cy0, lx0 - cx0:lx1 - cx0]
        combined[ly0:ly1, lx0:lx1] = np.maximum(combined[ly0:ly1, lx0:lx1], sub_mask)
    return combined


def build_temporal_group_masks(
    roi_frames: list[np.ndarray],
    group: dict,
    clip_offset: float,
    fps: float,
    ref_samples: list[tuple[float, np.ndarray]] | None = None,
) -> list[np.ndarray]:
    """Tạo chuỗi Mask kết hợp đồng thuận thời gian (Temporal Consensus Stroke Template).

    Logo/chữ ký đứng cố định sẽ lặp lại cùng tọa độ (y, x) trên nhiều khung hình,
    trong khi mái tôn trắng, cần cẩu sáng đèn hay xe cộ di chuyển theo flycam chỉ đi ngang
    qua (y, x) trong vài khung ngắn -> bị loại bỏ hoàn toàn khỏi Mask, giữ 100% độ nét công trình.
    """
    n = len(roi_frames)
    if n == 0:
        return []
    rx0, ry0, rx1, ry1 = group['roi']
    rh, rw = ry1 - ry0, rx1 - rx0
    combined_list = [np.zeros((rh, rw), dtype=np.uint8) for _ in range(n)]

    for b in group['boxes']:
        bx0, by0, bx1, by1 = b['px_box']
        lx0, ly0 = max(0, bx0 - rx0), max(0, by0 - ry0)
        lx1, ly1 = min(rw, bx1 - rx0), min(rh, by1 - ry0)
        if lx1 <= lx0 or ly1 <= ly0:
            continue

        active_idx = [
            idx for idx in range(n)
            if b['t_start'] - 1e-3 <= (clip_offset + idx / fps) <= b['t_end'] + 1e-3
        ]
        if not active_idx:
            continue

        if b['mode'] == 'box':
            for idx in active_idx:
                combined_list[idx][ly0:ly1, lx0:lx1] = 255
            continue

        ctx = 24
        cx0, cy0 = max(0, lx0 - ctx), max(0, ly0 - ctx)
        cx1, cy1 = min(rw, lx1 + ctx), min(rh, ly1 + ctx)
        per_frame: dict[int, np.ndarray] = {}
        acc_hits = np.zeros((ly1 - ly0, lx1 - lx0), dtype=np.int32)

        for idx in active_idx:
            ctx_core = extract_stroke_mask(
                roi_frames[idx][cy0:cy1, cx0:cx1],
                mode='stroke', sensitivity=b['sensitivity'], dilate_px=0,
            )
            sub_core = ctx_core[ly0 - cy0:ly1 - cy0, lx0 - cx0:lx1 - cx0]
            per_frame[idx] = sub_core
            if not ref_samples:
                acc_hits += (sub_core > 0)

        sample_count = len(active_idx)
        if ref_samples:
            valid_refs = [
                rf for ts, rf in ref_samples
                if b['t_start'] - 1e-3 <= ts <= b['t_end'] + 1e-3
            ]
            if len(valid_refs) >= 8:
                acc_hits.fill(0)
                for rf in valid_refs:
                    rc = extract_stroke_mask(
                        rf[cy0:cy1, cx0:cx1],
                        mode='stroke', sensitivity=b['sensitivity'], dilate_px=0,
                    )
                    acc_hits += (rc[ly0 - cy0:ly1 - cy0, lx0 - cx0:lx1 - cx0] > 0)
                sample_count = len(valid_refs)
            else:
                for sub_core in per_frame.values():
                    acc_hits += (sub_core > 0)

        dil_struct = _disk_kernel(max(1, int(b['dilate_px']))) if b['dilate_px'] > 0 else None

        if sample_count >= 8 and np.any(acc_hits > 0):
            freq = acc_hits.astype(np.float32) / float(sample_count)
            nz = freq[freq > 0]
            peak_freq = float(np.percentile(nz, 96)) if nz.size else 0.0
            if peak_freq >= 0.35:
                core_tpl = freq >= max(0.38, peak_freq * 0.68)
                tpl_lbl, n_tpl = ndimage.label(core_tpl)
                if n_tpl > 0:
                    tsizes = np.bincount(tpl_lbl.ravel())
                    tkeep = tsizes >= 14
                    tkeep[0] = False
                    core_tpl = tkeep[tpl_lbl]
                allowed_zone = ndimage.binary_dilation(core_tpl, structure=_disk_kernel(2))
                tpl_area = max(1, int(core_tpl.sum()))
                for idx in active_idx:
                    gated = (per_frame[idx] > 0) & allowed_zone
                    if int((gated & core_tpl).sum()) < max(10, int(tpl_area * 0.05)):
                        continue
                    if dil_struct is not None:
                        gated = ndimage.binary_dilation(gated, structure=dil_struct)
                    combined_list[idx][ly0:ly1, lx0:lx1] = np.maximum(
                        combined_list[idx][ly0:ly1, lx0:lx1], gated.astype(np.uint8) * 255,
                    )
                continue

        for idx in active_idx:
            m_cur = per_frame[idx] > 0
            if dil_struct is not None and np.any(m_cur):
                m_cur = ndimage.binary_dilation(m_cur, structure=dil_struct)
            combined_list[idx][ly0:ly1, lx0:lx1] = np.maximum(
                combined_list[idx][ly0:ly1, lx0:lx1], m_cur.astype(np.uint8) * 255,
            )

    return combined_list


def blend_roi_into_frame(
    orig_frame: np.ndarray,
    pred_roi: np.ndarray,
    mask_roi: np.ndarray,
    roi_bounds: tuple[int, int, int, int],
    feather_sigma: float = 1.2,
) -> np.ndarray:
    """Ghép vùng đã khâu AI về khung gốc, bảo toàn chính xác 100% pixel bên ngoài nét chữ."""
    if not np.any(mask_roi):
        return orig_frame
    rx0, ry0, rx1, ry1 = roi_bounds
    out = orig_frame.copy()
    mask_bool = mask_roi > 0
    if feather_sigma > 0:
        support = ndimage.binary_dilation(mask_bool, iterations=2)
        soft = ndimage.gaussian_filter(mask_bool.astype(np.float32), sigma=feather_sigma)
        alpha = np.where(support, np.clip(soft * 1.25, 0.0, 1.0), 0.0)
        alpha = np.where(mask_bool, 1.0, alpha)[:, :, None]
    else:
        alpha = mask_bool.astype(np.float32)[:, :, None]

    orig_patch = out[ry0:ry1, rx0:rx1].astype(np.float32)
    blended = pred_roi.astype(np.float32) * alpha + orig_patch * (1.0 - alpha)
    out[ry0:ry1, rx0:rx1] = np.where(
        alpha > 0.0, np.clip(np.rint(blended), 0, 255).astype(np.uint8), out[ry0:ry1, rx0:rx1],
    )
    return out


# ---------------------------------------------------------------- ProPainter GPU Inference
def _select_device(device_str: str = 'auto'):
    import torch
    if device_str and device_str != 'auto':
        return torch.device(device_str)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _load_propainter_models(propainter_dir: Path, weights_dir: Path, device):
    import torch
    key = (str(propainter_dir), str(weights_dir), str(device))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if str(propainter_dir) not in sys.path:
        sys.path.insert(0, str(propainter_dir))

    # Tương thích PyTorch 2.6+ (mặc định weights_only=True) khi đọc checkpoint gốc của ProPainter
    orig_load = torch.load

    def _compat_load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return orig_load(*args, **kwargs)

    torch.load = _compat_load
    try:
        from model.modules.flow_comp_raft import RAFT_bi
        from model.propainter import InpaintGenerator
        from model.recurrent_flow_completion import RecurrentFlowCompleteNet

        fix_raft = RAFT_bi(str(weights_dir / 'raft-things.pth'), device)
        fix_flow = RecurrentFlowCompleteNet(str(weights_dir / 'recurrent_flow_completion.pth'))
        for p in fix_flow.parameters():
            p.requires_grad = False
        fix_flow.to(device).eval()

        model = InpaintGenerator(model_path=str(weights_dir / 'ProPainter.pth')).to(device).eval()
    finally:
        torch.load = orig_load

    bundle = (fix_raft, fix_flow, model)
    _MODEL_CACHE[key] = bundle
    return bundle


def _get_ref_index(mid_id: int, neighbor_ids: list[int], length: int, ref_stride: int = 10, ref_num: int = -1) -> list[int]:
    ref_index = []
    if ref_num == -1:
        for i in range(0, length, ref_stride):
            if i not in neighbor_ids:
                ref_index.append(i)
    else:
        start_idx = max(0, mid_id - ref_stride * (ref_num // 2))
        end_idx = min(length, mid_id + ref_stride * (ref_num // 2))
        for i in range(start_idx, end_idx, ref_stride):
            if i not in neighbor_ids:
                if len(ref_index) > ref_num:
                    break
                ref_index.append(i)
    return ref_index


def _plan_temporal_segments(total_frames: int, max_seg: int = 180, overlap: int = 16) -> list[tuple[int, int]]:
    if total_frames <= max_seg:
        return [(0, total_frames)]
    segs: list[tuple[int, int]] = []
    s = 0
    while s < total_frames:
        e = min(total_frames, s + max_seg)
        if total_frames - e > 0 and total_frames - e < overlap + 4:
            e = total_frames
        segs.append((s, e))
        if e >= total_frames:
            break
        s = e - overlap
    return segs


def _inpaint_single_segment(
    roi_frames: list[np.ndarray],
    roi_masks: list[np.ndarray],
    propainter_dir: Path,
    weights_dir: Path,
    device_str: str = 'auto',
    fp16: bool = True,
    raft_iter: int = 12,
    neighbor_length: int = 10,
    ref_stride: int = 10,
    subvideo_length: int = 80,
    progress_cb=None,
) -> list[np.ndarray]:
    """Chạy đầy đủ pipeline RAFT Optical Flow + Flow Completion + ProPainter Sparse Transformer trên chuỗi ROI."""
    import torch

    n = len(roi_frames)
    if n == 0 or not any(np.any(m) for m in roi_masks):
        return list(roi_frames)

    # ProPainter cần tối thiểu 3 khung để nội suy luồng chuyển động 2 chiều
    padded_count = 0
    if n < 3:
        padded_count = 3 - n
        roi_frames = list(roi_frames) + [roi_frames[-1]] * padded_count
        roi_masks = list(roi_masks) + [roi_masks[-1]] * padded_count
        n = len(roi_frames)

    device = _select_device(device_str)
    use_half = bool(fp16 and device.type == 'cuda')
    fix_raft, fix_flow_orig, model_orig = _load_propainter_models(propainter_dir, weights_dir, device)

    h, w = roi_frames[0].shape[:2]
    # Đưa chuỗi khung [1, T, 3, H, W] sang [-1, 1] float32 cho RAFT
    frames_np = np.stack(roi_frames, axis=0)  # (T, H, W, 3) uint8
    frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0).unsqueeze(0).to(device)

    masks_bin = [(m > 0).astype(np.uint8) for m in roi_masks]
    flow_masks_np = np.stack([
        ndimage.binary_dilation(m, iterations=5).astype(np.float32) for m in masks_bin
    ], axis=0)
    masks_np = np.stack([m.astype(np.float32) for m in masks_bin], axis=0)

    flow_masks_t = torch.from_numpy(flow_masks_np)[:, None, :, :].unsqueeze(0).to(device)
    masks_t = torch.from_numpy(masks_np)[:, None, :, :].unsqueeze(0).to(device)

    def _clear_vram():
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    with torch.no_grad():
        if progress_cb:
            progress_cb('ProPainter: đang tính luồng chuyển động Optical Flow (RAFT)', 0.10)

        short_clip_len = 12 if w <= 640 else 8 if w <= 720 else 4
        if n > short_clip_len:
            flows_f_list, flows_b_list = [], []
            for f in range(0, n, short_clip_len):
                end_f = min(n, f + short_clip_len)
                clip = frames_t[:, f:end_f] if f == 0 else frames_t[:, f - 1:end_f]
                ff, fb = fix_raft(clip, iters=raft_iter)
                flows_f_list.append(ff)
                flows_b_list.append(fb)
            gt_flows_bi = (torch.cat(flows_f_list, dim=1), torch.cat(flows_b_list, dim=1))
        else:
            gt_flows_bi = fix_raft(frames_t, iters=raft_iter)
        _clear_vram()

        if use_half:
            frames_work = frames_t.half()
            flow_masks_work = flow_masks_t.half()
            masks_work = masks_t.half()
            gt_flows_bi = (gt_flows_bi[0].half(), gt_flows_bi[1].half())
            fix_flow = fix_flow_orig.half()
            model = model_orig.half()
        else:
            frames_work = frames_t
            flow_masks_work = flow_masks_t
            masks_work = masks_t
            fix_flow = fix_flow_orig.float()
            model = model_orig.float()

        if progress_cb:
            progress_cb('ProPainter: đang khôi phục chuyển động vùng bị logo che', 0.30)

        flow_len = gt_flows_bi[0].size(1)
        if flow_len > subvideo_length:
            pred_f, pred_b = [], []
            pad_len = 5
            for f in range(0, flow_len, subvideo_length):
                s_f = max(0, f - pad_len)
                e_f = min(flow_len, f + subvideo_length + pad_len)
                pad_s = max(0, f) - s_f
                pad_e = e_f - min(flow_len, f + subvideo_length)
                sub_bi, _ = fix_flow.forward_bidirect_flow(
                    (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                    flow_masks_work[:, s_f:e_f + 1],
                )
                sub_bi = fix_flow.combine_flow(
                    (gt_flows_bi[0][:, s_f:e_f], gt_flows_bi[1][:, s_f:e_f]),
                    sub_bi,
                    flow_masks_work[:, s_f:e_f + 1],
                )
                pred_f.append(sub_bi[0][:, pad_s:e_f - s_f - pad_e])
                pred_b.append(sub_bi[1][:, pad_s:e_f - s_f - pad_e])
            pred_flows_bi = (torch.cat(pred_f, dim=1), torch.cat(pred_b, dim=1))
        else:
            pred_flows_bi, _ = fix_flow.forward_bidirect_flow(gt_flows_bi, flow_masks_work)
            pred_flows_bi = fix_flow.combine_flow(gt_flows_bi, pred_flows_bi, flow_masks_work)
        _clear_vram()

        if progress_cb:
            progress_cb('ProPainter: đang lan truyền điểm ảnh thật từ các khung lân cận', 0.45)

        masked_frames = frames_work * (1 - masks_work)
        sub_prop = min(100, subvideo_length)
        if n > sub_prop:
            upd_frames_list, upd_masks_list = [], []
            pad_len = 10
            for f in range(0, n, sub_prop):
                s_f = max(0, f - pad_len)
                e_f = min(n, f + sub_prop + pad_len)
                pad_s = max(0, f) - s_f
                pad_e = e_f - min(n, f + sub_prop)
                b_sz, t_sz, _, _, _ = masks_work[:, s_f:e_f].size()
                sub_flows = (pred_flows_bi[0][:, s_f:e_f - 1], pred_flows_bi[1][:, s_f:e_f - 1])
                prop_imgs, upd_local = model.img_propagation(
                    masked_frames[:, s_f:e_f], sub_flows, masks_work[:, s_f:e_f], 'nearest',
                )
                upd_f = frames_work[:, s_f:e_f] * (1 - masks_work[:, s_f:e_f]) + prop_imgs.view(b_sz, t_sz, 3, h, w) * masks_work[:, s_f:e_f]
                upd_m = upd_local.view(b_sz, t_sz, 1, h, w)
                upd_frames_list.append(upd_f[:, pad_s:e_f - s_f - pad_e])
                upd_masks_list.append(upd_m[:, pad_s:e_f - s_f - pad_e])
            updated_frames = torch.cat(upd_frames_list, dim=1)
            updated_masks = torch.cat(upd_masks_list, dim=1)
        else:
            b_sz, t_sz, _, _, _ = masks_work.size()
            prop_imgs, upd_local = model.img_propagation(masked_frames, pred_flows_bi, masks_work, 'nearest')
            updated_frames = frames_work * (1 - masks_work) + prop_imgs.view(b_sz, t_sz, 3, h, w) * masks_work
            updated_masks = upd_local.view(b_sz, t_sz, 1, h, w)
        _clear_vram()

        comp_frames: list[np.ndarray | None] = [None] * n
        neighbor_stride = max(1, neighbor_length // 2)
        ref_num = (subvideo_length // ref_stride) if n > subvideo_length else -1
        steps = list(range(0, n, neighbor_stride))

        for step_idx, f in enumerate(steps):
            neighbor_ids = list(range(max(0, f - neighbor_stride), min(n, f + neighbor_stride + 1)))
            # Tối ưu tốc độ: nếu toàn bộ cửa sổ này chữ ký đang tắt (mask == 0), bỏ qua Transformer
            if not any(np.any(masks_bin[idx]) for idx in neighbor_ids):
                for idx in neighbor_ids:
                    if comp_frames[idx] is None:
                        comp_frames[idx] = roi_frames[idx]
                continue

            ref_ids = _get_ref_index(f, neighbor_ids, n, ref_stride, ref_num)
            sel_imgs = updated_frames[:, neighbor_ids + ref_ids]
            sel_masks = masks_work[:, neighbor_ids + ref_ids]
            sel_upd_masks = updated_masks[:, neighbor_ids + ref_ids]
            sel_flows = (
                pred_flows_bi[0][:, neighbor_ids[:-1]],
                pred_flows_bi[1][:, neighbor_ids[:-1]],
            )

            l_t = len(neighbor_ids)
            pred_img = model(sel_imgs, sel_flows, sel_masks, sel_upd_masks, l_t)
            pred_img = pred_img.view(-1, 3, h, w)
            pred_np = ((pred_img.float() + 1.0) * 127.5).clamp_(0, 255).cpu().permute(0, 2, 3, 1).numpy()

            for i, idx in enumerate(neighbor_ids):
                bmask = masks_bin[idx][:, :, None]
                cur = pred_np[i] * bmask + roi_frames[idx].astype(np.float32) * (1 - bmask)
                if comp_frames[idx] is None:
                    comp_frames[idx] = cur
                else:
                    comp_frames[idx] = comp_frames[idx] * 0.5 + cur * 0.5

            if progress_cb and (step_idx % 2 == 0 or step_idx == len(steps) - 1):
                progress_cb(
                    'ProPainter: đang khâu chi tiết nền bằng Sparse Transformer AI',
                    0.48 + 0.48 * ((step_idx + 1) / max(1, len(steps))),
                )

        _clear_vram()

    out_list = [
        np.clip(np.rint(cf), 0, 255).astype(np.uint8) if cf is not None else roi_frames[i]
        for i, cf in enumerate(comp_frames)
    ]
    return out_list[:-padded_count] if padded_count else out_list


def inpaint_roi_sequence_propainter(
    roi_frames: list[np.ndarray],
    roi_masks: list[np.ndarray],
    propainter_dir: Path,
    weights_dir: Path,
    device_str: str = 'auto',
    fp16: bool = True,
    raft_iter: int = 12,
    neighbor_length: int = 10,
    ref_stride: int = 10,
    subvideo_length: int = 80,
    max_segment: int = 180,
    segment_overlap: int = 16,
    progress_cb=None,
) -> list[np.ndarray]:
    """Chia video dài thành các đoạn chồng lấp (giữ đỉnh VRAM < 2 GB, bỏ qua ngay đoạn không có logo)."""
    n = len(roi_frames)
    if n == 0 or not any(np.any(m) for m in roi_masks):
        return list(roi_frames)

    segs = _plan_temporal_segments(n, max_seg=max_segment, overlap=segment_overlap)
    if len(segs) == 1:
        return _inpaint_single_segment(
            roi_frames, roi_masks, propainter_dir, weights_dir,
            device_str=device_str, fp16=fp16, raft_iter=raft_iter,
            neighbor_length=neighbor_length, ref_stride=ref_stride,
            subvideo_length=subvideo_length, progress_cb=progress_cb,
        )

    acc: list[np.ndarray | None] = [None] * n
    n_segs = len(segs)
    for s_idx, (s, e) in enumerate(segs):
        sub_f = roi_frames[s:e]
        sub_m = roi_masks[s:e]
        if not any(np.any(m) for m in sub_m):
            for local_i, g_i in enumerate(range(s, e)):
                if acc[g_i] is None:
                    acc[g_i] = sub_f[local_i].astype(np.float32)
            if progress_cb:
                progress_cb(f'ProPainter: đoạn {s_idx + 1}/{n_segs} không có logo (giữ nguyên gốc)', (s_idx + 1) / n_segs)
            continue

        def _seg_prog(msg: str, frac: float, _si=s_idx):
            if progress_cb:
                progress_cb(f'{msg} (đoạn {_si + 1}/{n_segs})', (_si + frac) / n_segs)

        out_sub = _inpaint_single_segment(
            sub_f, sub_m, propainter_dir, weights_dir,
            device_str=device_str, fp16=fp16, raft_iter=raft_iter,
            neighbor_length=neighbor_length, ref_stride=ref_stride,
            subvideo_length=subvideo_length, progress_cb=_seg_prog,
        )
        prev_end = segs[s_idx - 1][1] if s_idx > 0 else s
        ov_len = max(0, prev_end - s)
        for local_i, g_i in enumerate(range(s, e)):
            cur_f = out_sub[local_i].astype(np.float32)
            if acc[g_i] is None or local_i >= ov_len or ov_len == 0:
                acc[g_i] = cur_f
            else:
                w_new = (local_i + 1) / (ov_len + 1)
                acc[g_i] = acc[g_i] * (1.0 - w_new) + cur_f * w_new  # type: ignore[operator]

    return [
        np.clip(np.rint(a), 0, 255).astype(np.uint8) if a is not None else roi_frames[i]
        for i, a in enumerate(acc)
    ]


# ---------------------------------------------------------------- FFmpeg Streaming Video Pipeline
def probe_video(ffprobe_bin: str, video_path: str) -> dict:
    cmd = [
        ffprobe_bin, '-v', 'error', '-print_format', 'json',
        '-show_format', '-show_streams', video_path,
    ]
    r = subprocess.run(cmd, capture_output=True, check=True, creationflags=NO_WINDOW)
    raw = (r.stdout or b'').decode('utf-8', 'replace')
    info = json.loads(raw)
    vstream = next((s for s in info.get('streams') or [] if s.get('codec_type') == 'video'), None)
    if not vstream:
        raise RuntimeError('Không tìm thấy luồng hình ảnh trong video')
    astream = next((s for s in info.get('streams') or [] if s.get('codec_type') == 'audio'), None)
    w = int(vstream['width'])
    h = int(vstream['height'])
    rate_str = vstream.get('avg_frame_rate') or vstream.get('r_frame_rate') or '30/1'
    if '/' in rate_str:
        num, den = rate_str.split('/', 1)
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(rate_str or 30.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
        rate_str = '30/1'
    dur = float(vstream.get('duration') or (info.get('format') or {}).get('duration') or 0.0)
    return {
        'width': w,
        'height': h,
        'fps': fps,
        'fps_rational': rate_str,
        'duration': dur,
        'has_audio': bool(astream),
    }


def pick_h264_encoder(ffmpeg_bin: str) -> list[str]:
    if ffmpeg_bin in _ENC_CACHE:
        return list(_ENC_CACHE[ffmpeg_bin])
    candidates = [
        ['-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', '21', '-b:v', '0'],
        ['-c:v', 'h264_qsv', '-preset', 'faster', '-global_quality', '21'],
        ['-c:v', 'h264_amf', '-quality', 'balanced', '-rc', 'cqp', '-qp_i', '21', '-qp_p', '21'],
        ['-c:v', 'h264_videotoolbox', '-q:v', '65'],
    ]
    for enc in candidates:
        cmd = [
            ffmpeg_bin, '-hide_banner', '-loglevel', 'error',
            '-f', 'lavfi', '-i', 'color=c=black:s=256x256:d=0.05',
            '-frames:v', '1', *enc, '-pix_fmt', 'yuv420p', '-f', 'null', '-',
        ]
        try:
            if subprocess.run(cmd, capture_output=True, timeout=5, creationflags=NO_WINDOW).returncode == 0:
                _ENC_CACHE[ffmpeg_bin] = enc
                return list(enc)
        except (OSError, subprocess.TimeoutExpired):
            continue
    # Không cache libx264 để lần kế tiếp tự quay lại GPU ngay khi GPU hết đầy
    return ['-c:v', 'libx264', '-crf', '17', '-preset', 'fast']


def _sample_global_roi_frames(
    ffmpeg_bin: str,
    video_path: str,
    roi: tuple[int, int, int, int],
    t_start: float,
    t_end: float,
    target_samples: int = 28,
) -> list[tuple[float, np.ndarray]]:
    rx0, ry0, rx1, ry1 = roi
    rw, rh = rx1 - rx0, ry1 - ry0
    span = max(1.0, t_end - t_start)
    sample_fps = max(0.4, min(4.0, target_samples / span))
    cmd = [
        ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-hwaccel', 'auto',
        '-ss', f'{t_start:.3f}', '-t', f'{span:.3f}', '-i', video_path,
        '-vf', f'fps={sample_fps:.4f},crop={rw}:{rh}:{rx0}:{ry0}',
        '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-',
    ]
    frame_bytes = rw * rh * 3
    out: list[tuple[float, np.ndarray]] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    idx = 0
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            ts = t_start + (idx + 0.5) / sample_fps
            out.append((ts, np.frombuffer(buf, dtype=np.uint8).reshape((rh, rw, 3)).copy()))
            idx += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        proc.wait()
    return out


def _decode_roi_frames(
    ffmpeg_bin: str,
    video_path: str,
    roi: tuple[int, int, int, int],
    start_sec: float | None = None,
    duration_sec: float | None = None,
) -> list[np.ndarray]:
    rx0, ry0, rx1, ry1 = roi
    rw, rh = rx1 - rx0, ry1 - ry0
    trim = []
    if start_sec is not None and start_sec > 0:
        trim += ['-ss', f'{start_sec:.3f}']
    if duration_sec is not None and duration_sec > 0:
        trim += ['-t', f'{duration_sec:.3f}']
    cmd = [
        ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-hwaccel', 'auto',
        *trim, '-i', video_path,
        '-vf', f'crop={rw}:{rh}:{rx0}:{ry0}',
        '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-',
    ]
    frame_bytes = rw * rh * 3
    frames = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=NO_WINDOW)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            frames.append(np.frombuffer(buf, dtype=np.uint8).reshape((rh, rw, 3)).copy())
    finally:
        proc.stdout.close()  # type: ignore[union-attr]
        proc.wait()
    return frames


def process_video_propainter(
    video_path: str,
    output_path: str,
    boxes: list[dict],
    propainter_dir: Path,
    weights_dir: Path,
    ffmpeg_bin: str = 'ffmpeg',
    ffprobe_bin: str = 'ffprobe',
    start_sec: float | None = None,
    duration_sec: float | None = None,
    device_str: str = 'auto',
    fp16: bool = True,
) -> dict:
    t_begin = time.perf_counter()
    meta = probe_video(ffprobe_bin, video_path)
    fw, fh, fps = meta['width'], meta['height'], meta['fps']
    clip_offset = max(0.0, float(start_sec or 0.0))
    total_dur = float(duration_sec) if duration_sec else max(0.1, meta['duration'] - clip_offset)

    full_groups = group_boxes(boxes, fw, fh, duration=max(meta['duration'], clip_offset + total_dur + 5.0))
    groups = group_boxes(boxes, fw, fh, duration=clip_offset + total_dur + 5.0)
    if not groups:
        raise ValueError('Chưa chọn vùng logo cần xóa')

    emit('Đang phân tích vùng chọn & tách khung ROI', 3)
    group_results = []
    total_groups = len(groups)
    is_short_preview = bool(duration_sec and meta['duration'] > total_dur + 4.0)

    for g_idx, g in enumerate(groups):
        base_pct = 5.0 + (75.0 * g_idx / total_groups)
        span_pct = 75.0 / total_groups

        roi_frames = _decode_roi_frames(ffmpeg_bin, video_path, g['roi'], start_sec=start_sec, duration_sec=duration_sec)
        if not roi_frames:
            raise RuntimeError('Không đọc được khung hình từ video')

        emit(f'Đang tách Mask bám sát nét chữ & lọc đồng thuận thời gian (vùng {g_idx + 1}/{total_groups})', base_pct + span_pct * 0.06)
        ref_samples = None
        if is_short_preview and g_idx < len(full_groups):
            fg = full_groups[g_idx]
            ref_samples = _sample_global_roi_frames(
                ffmpeg_bin, video_path, g['roi'],
                t_start=fg['t_start'], t_end=min(meta['duration'], fg['t_end']),
            )
        roi_masks = build_temporal_group_masks(roi_frames, g, clip_offset, fps, ref_samples=ref_samples)
        active_frames = sum(1 for m in roi_masks if np.any(m))

        def _on_prog(msg: str, frac: float, _b=base_pct, _s=span_pct):
            emit(msg, _b + _s * (0.08 + 0.90 * frac))

        import torch
        try:
            pred_rois = inpaint_roi_sequence_propainter(
                roi_frames, roi_masks,
                propainter_dir=propainter_dir,
                weights_dir=weights_dir,
                device_str=device_str,
                fp16=fp16,
                progress_cb=_on_prog,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            try:
                emit('GPU VRAM đang gần đầy — hạ cỡ lô ProPainter trên GPU…', base_pct + span_pct * 0.12)
                pred_rois = inpaint_roi_sequence_propainter(
                    roi_frames, roi_masks,
                    propainter_dir=propainter_dir,
                    weights_dir=weights_dir,
                    device_str=device_str,
                    fp16=True,
                    subvideo_length=24,
                    neighbor_length=6,
                    progress_cb=_on_prog,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                emit('GPU đã đầy 100% VRAM — tạm chuyển sang CPU hoàn tất vùng xóa logo…', base_pct + span_pct * 0.15)
                pred_rois = inpaint_roi_sequence_propainter(
                    roi_frames, roi_masks,
                    propainter_dir=propainter_dir,
                    weights_dir=weights_dir,
                    device_str='cpu',
                    fp16=False,
                    subvideo_length=32,
                    progress_cb=_on_prog,
                )
        group_results.append({
            'roi': g['roi'],
            'pred': pred_rois,
            'masks': roi_masks,
            'active_frames': active_frames,
        })

    emit('Đang ghép vùng sạch vào khung gốc & xuất MP4 (giữ âm thanh gốc)', 84)
    trim = []
    if start_sec is not None and start_sec > 0:
        trim += ['-ss', f'{start_sec:.3f}']
    if duration_sec is not None and duration_sec > 0:
        trim += ['-t', f'{duration_sec:.3f}']

    def _run_blend_export(chosen_enc_flags: list[str], low_prio: bool = False) -> tuple[int, bytes, int]:
        dec_cmd = [
            ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-hwaccel', 'auto',
            *trim, '-i', video_path,
            '-pix_fmt', 'rgb24', '-f', 'rawvideo', '-',
        ]
        enc_cmd = [
            ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', f'{fw}x{fh}', '-r', meta['fps_rational'], '-i', '-',
            *([*trim, '-i', video_path] if meta['has_audio'] else []),
            '-map_metadata', '-1',
            *chosen_enc_flags, '-pix_fmt', 'yuv420p',
            *audio_args,
            '-movflags', '+faststart',
            out_tmp,
        ]
        flags = NO_WINDOW | (BELOW_NORMAL_PRIORITY if low_prio else 0)
        dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=flags)
        cur_idx = 0
        try:
            assert dec.stdout is not None and enc.stdin is not None
            while True:
                buf = dec.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape((fh, fw, 3)).copy()
                for gr in group_results:
                    if cur_idx < len(gr['pred']) and np.any(gr['masks'][cur_idx]):
                        frame = blend_roi_into_frame(frame, gr['pred'][cur_idx], gr['masks'][cur_idx], gr['roi'])
                try:
                    enc.stdin.write(frame.tobytes())
                except BrokenPipeError:
                    break
                cur_idx += 1
                if cur_idx % 30 == 0:
                    emit('Đang ghép vùng sạch vào khung gốc & xuất MP4', min(99.0, 84.0 + 15.0 * cur_idx / n_expected))
        finally:
            if dec.stdout:
                dec.stdout.close()
            if enc.stdin:
                enc.stdin.close()
            dec.wait()
            _, e_bytes = enc.communicate()
        return enc.returncode, e_bytes or b'', cur_idx

    enc_flags = pick_h264_encoder(ffmpeg_bin)
    audio_args: list[str] = []
    if meta['has_audio']:
        audio_args = [
            '-map', '0:v:0', '-map', '1:a:0?',
            '-c:a', 'aac', '-profile:a', 'aac_low', '-b:a', '160k', '-ar', '48000',
            '-shortest',
        ]
    out_tmp = str(Path(output_path).with_suffix('.part.mp4'))
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    frame_bytes = fw * fh * 3
    n_expected = max(1, len(group_results[0]['pred']))

    enc_rc, enc_err, idx = _run_blend_export(enc_flags, low_prio=(enc_flags[1] == 'libx264'))
    if (enc_rc != 0 or not os.path.isfile(out_tmp)) and enc_flags[1] != 'libx264':
        _ENC_CACHE.pop(ffmpeg_bin, None)
        Path(out_tmp).unlink(missing_ok=True)
        emit('GPU NVENC đang đầy phiên mã hóa — tạm xuất MP4 bằng CPU…', 85.0)
        enc_rc, enc_err, idx = _run_blend_export(['-c:v', 'libx264', '-crf', '17', '-preset', 'fast'], low_prio=True)

    if enc_rc != 0 or not os.path.isfile(out_tmp):
        err_txt = (enc_err or b'').decode('utf-8', 'replace').strip()
        raise RuntimeError(f'Lỗi xuất video MP4: {err_txt[:300]}')

    os.replace(out_tmp, output_path)
    elapsed_ms = round((time.perf_counter() - t_begin) * 1000.0, 1)
    result = {
        'ok': True,
        'output': output_path,
        'frames': idx,
        'width': fw,
        'height': fh,
        'fps': round(fps, 3),
        'elapsed_ms': elapsed_ms,
        'rois': [
            {'roi': gr['roi'], 'active_frames': gr['active_frames']}
            for gr in group_results
        ],
    }
    emit('Hoàn tất xóa logo bằng ProPainter AI', 100.0, result=result)
    return result


def build_mask_preview_overlay(
    frame_png_path: str,
    boxes: list[dict],
    timestamp: float,
    video_path: str | None = None,
    ffmpeg_bin: str = 'ffmpeg',
) -> dict:
    """Tạo ảnh PNG RGBA trong suốt phủ màu xanh ngọc lên đúng nét chữ được tách để hiện trên UI."""
    img = np.array(Image.open(frame_png_path).convert('RGB'))
    fh, fw = img.shape[:2]
    groups = group_boxes(boxes, fw, fh, duration=max(3600.0, timestamp + 10.0))
    full_mask = np.zeros((fh, fw), dtype=np.uint8)
    for g in groups:
        rx0, ry0, rx1, ry1 = g['roi']
        roi_crop = img[ry0:ry1, rx0:rx1]
        if video_path and os.path.isfile(video_path):
            t_end = min(120.0, g['t_end']) if g['t_end'] < 3000.0 else 60.0
            refs = _sample_global_roi_frames(ffmpeg_bin, video_path, g['roi'], g['t_start'], max(g['t_start'] + 2.0, t_end), 18)
            gmask = build_temporal_group_masks([roi_crop], g, timestamp, 30.0, ref_samples=refs)[0]
        else:
            gmask = build_group_frame_mask(roi_crop, g, timestamp)
        full_mask[ry0:ry1, rx0:rx1] = np.maximum(full_mask[ry0:ry1, rx0:rx1], gmask)

    rgba = np.zeros((fh, fw, 4), dtype=np.uint8)
    hit = full_mask > 0
    # Tô xanh ngọc neon (#2fea74) bán trong suốt đúng vào sợi nét chữ sẽ được ProPainter khâu
    rgba[hit] = np.array([47, 234, 116, 185], dtype=np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode='RGBA').save(buf, format='PNG', optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode('ascii')
    masked_px = int(hit.sum())
    return {
        'mask_data_url': f'data:image/png;base64,{b64}',
        'masked_pixels': masked_px,
        'width': fw,
        'height': fh,
    }


def main():
    for _s in ('stdout', 'stderr'):
        _stream = getattr(sys, _s, None)
        if _stream is not None and hasattr(_stream, 'reconfigure'):
            _stream.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['probe-env', 'preview-mask', 'run-video'])
    ap.add_argument('--spec', help='Đường dẫn file JSON tham số')
    args = ap.parse_args()

    if args.mode == 'probe-env':
        import torch
        import torchvision  # noqa: F401
        import einops  # noqa: F401
        dev = 'cuda' if torch.cuda.is_available() else (
            'mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu'
        )
        gpu = torch.cuda.get_device_name(0) if dev == 'cuda' else ('Apple Silicon GPU' if dev == 'mps' else 'CPU')
        print(json.dumps({'ok': True, 'device': dev, 'gpu_name': gpu, 'torch': torch.__version__}))
        return

    spec = json.loads(Path(args.spec).read_text(encoding='utf-8'))
    if args.mode == 'preview-mask':
        ff = spec.get('ffmpeg') or shutil.which('ffmpeg') or 'ffmpeg'
        res = build_mask_preview_overlay(
            spec['frame_path'], spec['boxes'], float(spec.get('timestamp') or 0.0),
            video_path=spec.get('video_path'), ffmpeg_bin=ff,
        )
        Path(spec['out_json']).write_text(json.dumps(res, ensure_ascii=False), encoding='utf-8')
        return

    if args.mode == 'run-video':
        ffmpeg_bin = spec.get('ffmpeg') or shutil.which('ffmpeg') or 'ffmpeg'
        ffprobe_bin = spec.get('ffprobe') or shutil.which('ffprobe') or 'ffprobe'
        process_video_propainter(
            video_path=spec['video_path'],
            output_path=spec['output_path'],
            boxes=spec['boxes'],
            propainter_dir=Path(spec['propainter_dir']),
            weights_dir=Path(spec['weights_dir']),
            ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
            start_sec=spec.get('start_sec'),
            duration_sec=spec.get('duration_sec'),
            device_str=spec.get('device') or 'auto',
            fp16=bool(spec.get('fp16', True)),
        )


if __name__ == '__main__':
    main()
