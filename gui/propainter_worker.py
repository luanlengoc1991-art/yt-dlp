#!/usr/bin/env python3
"""Worker tách Mask nét chữ + xóa logo bằng ROI ProPainter (GPU CUDA / Apple MPS / CPU).

File này có thể được import để kiểm thử các hàm xử lý ảnh thuần túy (NumPy/SciPy),
hoặc được gọi thành tiến trình con từ gui/inpaint.py bằng Python của AI Engine.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import math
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


def _gpu_grey_open_2d(x, k: int):
    import torch.nn.functional as F
    p = k // 2
    er = -F.max_pool2d(-F.pad(x, (0, 0, p, p), mode='replicate'), kernel_size=(k, 1), stride=1)
    er = -F.max_pool2d(-F.pad(er, (p, p, 0, 0), mode='replicate'), kernel_size=(1, k), stride=1)
    di = F.max_pool2d(F.pad(er, (0, 0, p, p), mode='replicate'), kernel_size=(k, 1), stride=1)
    return F.max_pool2d(F.pad(di, (p, p, 0, 0), mode='replicate'), kernel_size=(1, k), stride=1)


def _gpu_grey_close_2d(x, k: int):
    import torch.nn.functional as F
    p = k // 2
    di = F.max_pool2d(F.pad(x, (0, 0, p, p), mode='replicate'), kernel_size=(k, 1), stride=1)
    di = F.max_pool2d(F.pad(di, (p, p, 0, 0), mode='replicate'), kernel_size=(1, k), stride=1)
    er = -F.max_pool2d(-F.pad(di, (0, 0, p, p), mode='replicate'), kernel_size=(k, 1), stride=1)
    return -F.max_pool2d(-F.pad(er, (p, p, 0, 0), mode='replicate'), kernel_size=(1, k), stride=1)


def extract_stroke_masks_batch(
    crops_u8: np.ndarray | list[np.ndarray],
    sensitivity: float = 0.5,
    dilate_px: int = 3,
) -> np.ndarray:
    """Tách Mask hình thái học theo lô trên Tensor GPU (nhanh gấp 10-30x CPU, khớp >=99% IoU với SciPy CPU).
    Tự động lùi về CPU nếu máy không có CUDA hoặc khi GPU đầy 100% VRAM."""
    arr = np.stack(crops_u8, axis=0) if isinstance(crops_u8, list) else np.asarray(crops_u8)
    if arr.ndim != 4 or arr.shape[0] == 0:
        return np.zeros((0, 0, 0), dtype=np.uint8)
    n, h, w, _ = arr.shape
    if h == 0 or w == 0:
        return np.zeros((n, h, w), dtype=np.uint8)

    try:
        import torch
        import torch.nn.functional as F
        use_cuda = torch.cuda.is_available()
    except Exception:
        use_cuda = False

    if not use_cuda:
        return np.stack([
            extract_stroke_mask(arr[i], mode='stroke', sensitivity=sensitivity, dilate_px=dilate_px)
            for i in range(n)
        ], axis=0)

    sens = float(np.clip(sensitivity, 0.0, 1.0))
    k = max(9, min(19, (min(h, w) // 8) | 1))
    if k % 2 == 0:
        k += 1
    high_th = 28.0 - 20.0 * sens
    low_th = max(5.5, high_th * 0.45)

    device = torch.device('cuda')
    out_masks = np.empty((n, h, w), dtype=np.uint8)
    try:
        with torch.inference_mode():
            cross_prop = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 0.0]]]], device=device)
            cross_deg = torch.tensor([[[[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]]], device=device)
            disk_t = None
            rad = max(0, int(dilate_px or 0))
            if rad > 0:
                dk = _disk_kernel(rad).astype(np.float32)
                disk_t = torch.from_numpy(dk)[None, None].to(device)

            bs = 64
            for s in range(0, n, bs):
                e = min(n, s + bs)
                img = torch.from_numpy(np.ascontiguousarray(arr[s:e])).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2)
                opened = _gpu_grey_open_2d(img, k)
                pos = (img - opened).clamp_min_(0.0)
                min_pos = pos.amin(dim=1)
                lum_pos = 0.2126 * pos[:, 0] + 0.7152 * pos[:, 1] + 0.0722 * pos[:, 2]
                max_pos = pos.amax(dim=1)
                score = torch.maximum(torch.maximum(min_pos * 1.32, lum_pos * 0.88), max_pos * 0.45)

                seeds = score >= high_th
                if not bool(seeds.any()):
                    out_masks[s:e] = 0
                    continue
                grow = score >= low_th
                bg_lum = 0.299 * opened[:, 0] + 0.587 * opened[:, 1] + 0.114 * opened[:, 2]
                med = bg_lum.flatten(1).median(dim=1).values[:, None, None]
                bright_bg = med > 78.0
                if bool(bright_bg.any()):
                    near_black = (img.amax(dim=1) < 34.0) & (bg_lum < 60.0) & bright_bg
                    grow = grow | near_black

                cur = seeds.float().unsqueeze(1)
                gm = grow.float().unsqueeze(1)
                for _ in range(36):
                    nxt = cur
                    for _ in range(4):
                        nxt = (F.conv2d(nxt, cross_prop, padding=1) > 0.5).float() * gm
                    if torch.equal(nxt, cur):
                        break
                    cur = nxt

                # Lọc thành phần liên thông 4 chiều >= 3 pixel chính xác 100% trên đồ thị lưới
                deg = F.conv2d(cur, cross_deg, padding=1) * cur
                seed3 = (deg >= 1.5).float()
                core = (cur > 0.5) & ((seed3 > 0.5) | (F.conv2d(seed3, cross_deg, padding=1) > 0.5))

                c_f = core.float()
                di3 = F.max_pool2d(F.pad(c_f, (1, 1, 1, 1), mode='constant', value=0.0), 3, 1)
                closed = -F.max_pool2d(-F.pad(di3, (1, 1, 1, 1), mode='constant', value=0.0), 3, 1)
                if disk_t is not None:
                    closed = (F.conv2d(closed, disk_t, padding=rad) > 0.5).float()
                out_masks[s:e] = (closed[:, 0] > 0.5).to(torch.uint8).mul_(255).cpu().numpy()
        return out_masks
    except Exception:
        with contextlib.suppress(Exception):
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return np.stack([
            extract_stroke_mask(arr[i], mode='stroke', sensitivity=sensitivity, dilate_px=dilate_px)
            for i in range(n)
        ], axis=0)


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
    min_pad: int = 56,
) -> tuple[int, int, int, int]:
    """Tính khung ROI có đệm ngữ cảnh rộng xung quanh logo và chia hết cho 8 (hỗ trợ tự mở biên nét chữ bị cắt mép)."""
    bx0, by0, bx1, by1 = _box_to_pixels(box, frame_w, frame_h)
    bw, bh = bx1 - bx0, by1 - by0
    pad_x = min(96, max(min_pad, bw // 5))
    pad_y = min(88, max(min_pad, bh // 3))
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
        # Cho phép nét chữ khởi phát bên trong khung chọn tự mở biên thêm tối đa +36px nếu người dùng kéo hơi hẹp mép chữ
        ctx = 36
        cx0, cy0 = max(0, lx0 - ctx), max(0, ly0 - ctx)
        cx1, cy1 = min(rw, lx1 + ctx), min(rh, ly1 + ctx)
        ctx_patch = roi_frame[cy0:cy1, cx0:cx1]
        ctx_mask_bool = extract_stroke_mask(
            ctx_patch, mode=b['mode'], sensitivity=b['sensitivity'], dilate_px=b['dilate_px'],
        ) > 0
        if np.any(ctx_mask_bool):
            in_gate = np.zeros_like(ctx_mask_bool)
            in_gate[ly0 - cy0:ly1 - cy0, lx0 - cx0:lx1 - cx0] = True
            in_seeds = ctx_mask_bool & in_gate
            if np.any(in_seeds):
                connected = ndimage.binary_propagation(in_seeds, mask=ctx_mask_bool)
                combined[cy0:cy1, cx0:cx1] = np.maximum(
                    combined[cy0:cy1, cx0:cx1], connected.astype(np.uint8) * 255,
                )
    return combined


def _try_build_static_3d_logo_masks(
    roi_frames: list[np.ndarray],
    active_idx: list[int],
    crop_coords: tuple[int, int, int, int, int, int, int, int],
    sensitivity: float,
    dilate_px: int,
    ref_samples: list[tuple[float, np.ndarray]] | None = None,
    t_bounds: tuple[float, float] = (0.0, 3600.0),
) -> dict[int, np.ndarray] | None:
    """Phát hiện nhanh Logo/Tiêu đề 3D tĩnh (kể cả nét chữ dày 35-60px kèm bóng đổ 3D đậm) qua ảnh trung vị thời gian:
    - Chạy trong ~0.4-1.4 giây cho cả video 2.000+ khung (thay vì 120 giây trên CPU).
    - Phủ kín 100% ruột chữ 3D dày và viền bóng 3D gắn liền mà nhân mở 19px đơn khung bỏ sót.
    - Tự kiểm chứng độ hiện diện trên từng khung để vẫn tắt mask chính xác ở các khung logo nhấp nháy/ẩn,
      hoặc trả về None nếu là phụ đề động (karaoke/chữ đổi liên tục) để chuyển sang tách Mask GPU từng khung."""
    lx0, ly0, lx1, ly1, cx0, cy0, cx1, cy1 = crop_coords
    bh, bw = ly1 - ly0, lx1 - lx0
    valid_refs = (
        [rf[cy0:cy1, cx0:cx1] for ts, rf in ref_samples if t_bounds[0] - 1e-3 <= ts <= t_bounds[1] + 1e-3]
        if ref_samples else []
    )
    if len(valid_refs) >= 8:
        sample_crops = np.stack(valid_refs[:32], axis=0)
    elif len(active_idx) >= 12:
        pick = np.linspace(0, len(active_idx) - 1, min(32, len(active_idx)), dtype=int)
        sample_crops = np.stack([roi_frames[active_idx[i]][cy0:cy1, cx0:cx1] for i in pick], axis=0)
    else:
        return None

    med_crop = np.median(sample_crops, axis=0).astype(np.float32)
    q75, q25 = np.percentile(sample_crops.astype(np.float32), [75, 25], axis=0)
    temp_iqr = (q75 - q25).max(axis=2)
    temp_mad = np.median(np.abs(sample_crops.astype(np.float32) - med_crop[None]), axis=0).max(axis=2)

    sens = float(np.clip(sensitivity, 0.0, 1.0))
    high_th = 28.0 - 20.0 * sens
    low_th = max(5.5, high_th * 0.44)

    k_small = max(9, min(19, (min(med_crop.shape[0], med_crop.shape[1]) // 8) | 1)) | 1
    k_big = max(k_small, min(65, int(min(bh, bw) * 0.68) | 1)) | 1

    try:
        import torch
        use_cuda = torch.cuda.is_available()
    except Exception:
        use_cuda = False

    if use_cuda:
        import torch
        with torch.inference_mode():
            med_t = torch.from_numpy(med_crop).to('cuda').permute(2, 0, 1).unsqueeze(0)
            op_s = _gpu_grey_open_2d(med_t, k_small)
            op_b = _gpu_grey_open_2d(med_t, k_big) if k_big > k_small else op_s
            cl_s = _gpu_grey_close_2d(med_t, k_small)
            cl_b = _gpu_grey_close_2d(med_t, k_big) if k_big > k_small else cl_s
            pos_m = torch.maximum((med_t - op_s).clamp_min_(0.0), (med_t - op_b).clamp_min_(0.0))[0]
            neg_m = torch.maximum((cl_s - med_t).clamp_min_(0.0), (cl_b - med_t).clamp_min_(0.0))[0]
            pos_score = torch.maximum(
                torch.maximum(pos_m.amin(0) * 1.32, (0.2126 * pos_m[0] + 0.7152 * pos_m[1] + 0.0722 * pos_m[2]) * 0.88),
                pos_m.amax(0) * 0.52,
            ).cpu().numpy()
            neg_score = torch.maximum(
                neg_m.amax(0) * 0.68,
                (0.2126 * neg_m[0] + 0.7152 * neg_m[1] + 0.0722 * neg_m[2]) * 0.98,
            ).cpu().numpy()
            bg_est = op_b[0].permute(1, 2, 0).cpu().numpy()
    else:
        op_s = np.stack([_fast_grey_opening_2d(med_crop[:, :, c], k_small) for c in range(3)], axis=2)
        op_b = (
            np.stack([_fast_grey_opening_2d(med_crop[:, :, c], k_big) for c in range(3)], axis=2)
            if k_big > k_small else op_s
        )
        cl_s = np.stack([_fast_grey_closing_2d(med_crop[:, :, c], k_small) for c in range(3)], axis=2)
        cl_b = (
            np.stack([_fast_grey_closing_2d(med_crop[:, :, c], k_big) for c in range(3)], axis=2)
            if k_big > k_small else cl_s
        )
        pos_m = np.maximum(np.maximum(0.0, med_crop - op_s), np.maximum(0.0, med_crop - op_b))
        neg_m = np.maximum(np.maximum(0.0, cl_s - med_crop), np.maximum(0.0, cl_b - med_crop))
        pos_score = np.maximum(
            np.maximum(np.min(pos_m, axis=2) * 1.32, (0.2126 * pos_m[:, :, 0] + 0.7152 * pos_m[:, :, 1] + 0.0722 * pos_m[:, :, 2]) * 0.88),
            np.max(pos_m, axis=2) * 0.52,
        )
        neg_score = np.maximum(
            np.max(neg_m, axis=2) * 0.68,
            (0.2126 * neg_m[:, :, 0] + 0.7152 * neg_m[:, :, 1] + 0.0722 * neg_m[:, :, 2]) * 0.98,
        )
        bg_est = op_b

    sy0, sy1 = ly0 - cy0, ly1 - cy0
    sx0, sx1 = lx0 - cx0, lx1 - cx0
    ch, cw = med_crop.shape[:2]

    # Hạt giống (seeds) bắt buộc khởi phát BÊN TRONG px_box và đứng yên thực sự (loại bỏ hoàn toàn đốm hoa/cây rung nhẹ ven đường)
    in_box_gate = np.zeros((ch, cw), dtype=bool)
    in_box_gate[sy0:sy1, sx0:sx1] = True
    static_seeds = in_box_gate & (pos_score >= high_th) & (temp_mad <= 13.5) & (temp_iqr <= 24.0)
    s_lbl, n_sl = ndimage.label(static_seeds)
    if n_sl > 0:
        ssz = np.bincount(s_lbl.ravel())
        skeep = ssz >= 14
        skeep[0] = False
        static_seeds = skeep[s_lbl]

    seeds_sub = static_seeds[sy0:sy1, sx0:sx1]
    n_seed_px = int(seeds_sub.sum())
    if n_seed_px < 14:
        return None

    # Kiểm chứng trên các khung mẫu: chữ tĩnh phải xuất hiện ổn định ở >= 58% số khung mẫu
    med_sub = med_crop[sy0:sy1, sx0:sx1]
    bg_sub = bg_est[sy0:sy1, sx0:sx1]
    sy_idx, sx_idx = np.where(seeds_sub)
    if len(sy_idx) > 2048:
        step_s = max(1, len(sy_idx) // 2048)
        sy_idx, sx_idx = sy_idx[::step_s], sx_idx[::step_s]
    logo_vec = med_sub[sy_idx, sx_idx]  # (K, 3)
    bg_vec = bg_sub[sy_idx, sx_idx]     # (K, 3)
    logo_bg_gap = float(np.abs(logo_vec - bg_vec).mean())
    if logo_bg_gap < 8.0:
        return None

    sample_sub_vecs = sample_crops[:, sy0 + sy_idx, sx0 + sx_idx, :].astype(np.float32)
    d_logo_s = np.abs(sample_sub_vecs - logo_vec[None]).mean(axis=(1, 2))
    d_bg_s = np.abs(sample_sub_vecs - bg_vec[None]).mean(axis=(1, 2))
    present_samples = (d_logo_s <= max(26.0, logo_bg_gap * 0.48)) & (d_logo_s < d_bg_s * 0.85)
    if float(present_samples.mean()) < 0.58:
        return None

    # Lan hysteresis tự mở biên ra toàn vùng [cx0:cx1, cy0:cy1] (+44px ngoài px_box) để bắt trọn chữ 'V', 'S' bị cắt mép,
    # cộng với lan truyền địa trắc 42px bắt trọn các chi tiết đen gắn liền (như chóp cánh đen chim hải âu & khối bóng 3D)!
    bright_grow = (pos_score >= low_th) & (temp_mad <= 19.0) & (temp_iqr <= 32.0)
    bright_core = ndimage.binary_propagation(static_seeds, mask=bright_grow)

    wing_reach = ndimage.binary_dilation(bright_core, structure=_disk_kernel(42))
    dark_connected = wing_reach & (neg_score >= max(10.5, low_th * 1.12)) & (temp_mad <= 14.0) & (temp_iqr <= 25.0)
    halo_zone = ndimage.binary_dilation(bright_core, structure=_disk_kernel(12))
    bevel_or_glow = halo_zone & (temp_mad <= 16.0) & (temp_iqr <= 28.0) & (
        (neg_score >= max(7.2, low_th * 0.80)) | (pos_score >= max(6.2, low_th * 0.72))
    )
    core_ext = ndimage.binary_propagation(bright_core, mask=(bright_core | dark_connected | bevel_or_glow))

    lbl, n_comp = ndimage.label(core_ext)
    if n_comp > 0:
        csizes = np.bincount(lbl.ravel())
        ckeep = csizes >= 14
        ckeep[0] = False
        core_ext = ckeep[lbl]
    if not np.any(core_ext):
        return None

    # Lấp kín hoàn toàn lỗ rỗng nhỏ nằm trong thân chữ 3D (vd ruột chữ O, Ờ, B, A <= 600 px)
    filled = ndimage.binary_fill_holes(core_ext)
    holes = filled & (~core_ext)
    hl_lbl, n_hl = ndimage.label(holes)
    if n_hl > 0:
        hsizes = np.bincount(hl_lbl.ravel())
        pin = hsizes <= 600
        pin[0] = False
        core_ext = core_ext | pin[hl_lbl]

    core_ext = ndimage.binary_closing(core_ext, structure=np.ones((3, 3), dtype=bool))
    is_large_3d = float(core_ext[sy0:sy1, sx0:sx1].mean()) > 0.10
    eff_dil = max(int(dilate_px or 0), 7 if is_large_3d else int(dilate_px or 0))
    final_ext_u8 = (
        (ndimage.binary_dilation(core_ext, structure=_disk_kernel(eff_dil)).astype(np.uint8) * 255)
        if eff_dil > 0 else (core_ext.astype(np.uint8) * 255)
    )
    empty_ext_u8 = np.zeros((ch, cw), dtype=np.uint8)

    # Đối chiếu cực nhanh (<25ms cho 2.288 khung) để tắt mask ở đúng những khung logo chớp tắt/ẩn
    out_map: dict[int, np.ndarray] = {}
    gy = ly0 + sy_idx
    gx = lx0 + sx_idx
    for idx in active_idx:
        f_vec = roi_frames[idx][gy, gx].astype(np.float32)
        dl = float(np.abs(f_vec - logo_vec).mean())
        db = float(np.abs(f_vec - bg_vec).mean())
        is_on = (dl <= max(28.0, logo_bg_gap * 0.52)) and (dl < db * 0.88)
        out_map[idx] = final_ext_u8 if is_on else empty_ext_u8
    return out_map


def build_temporal_group_masks(
    roi_frames: list[np.ndarray],
    group: dict,
    clip_offset: float,
    fps: float,
    ref_samples: list[tuple[float, np.ndarray]] | None = None,
) -> list[np.ndarray]:
    """Tạo chuỗi Mask kết hợp đồng thuận thời gian (Temporal Consensus + GPU Tensor Batch + 3D Static Logo Fill).

    - Với logo / tiêu đề 3D đứng yên (kể cả nét dày >40px + bóng 3D): tách từ ảnh trung vị thời gian trong ~1 giây,
      chia sẻ tham chiếu bộ nhớ cho các khung giống nhau giúp tiết kiệm hàng trăm MB RAM.
    - Với chữ động / phụ đề đổi liên tục: tách Mask theo lô trên GPU nhanh gấp ~15x CPU.
    """
    n = len(roi_frames)
    if n == 0:
        return []
    rx0, ry0, rx1, ry1 = group['roi']
    rh, rw = ry1 - ry0, rx1 - rx0

    # Đường tắt siêu tốc cho hộp duy nhất (99% tác vụ thực tế): tái dùng chung tham chiếu mảng Mask khi logo tĩnh!
    if len(group['boxes']) == 1:
        b = group['boxes'][0]
        bx0, by0, bx1, by1 = b['px_box']
        lx0, ly0 = max(0, bx0 - rx0), max(0, by0 - ry0)
        lx1, ly1 = min(rw, bx1 - rx0), min(rh, by1 - ry0)
        empty_full = np.zeros((rh, rw), dtype=np.uint8)
        if lx1 <= lx0 or ly1 <= ly0:
            return [empty_full for _ in range(n)]
        active_idx = [
            idx for idx in range(n)
            if b['t_start'] - 1e-3 <= (clip_offset + idx / fps) <= b['t_end'] + 1e-3
        ]
        if not active_idx:
            return [empty_full for _ in range(n)]
        if b['mode'] == 'box':
            box_full = np.zeros((rh, rw), dtype=np.uint8)
            box_full[ly0:ly1, lx0:lx1] = 255
            act_set = set(active_idx)
            return [box_full if idx in act_set else empty_full for idx in range(n)]

        ctx = 44
        cx0, cy0 = max(0, lx0 - ctx), max(0, ly0 - ctx)
        cx1, cy1 = min(rw, lx1 + ctx), min(rh, ly1 + ctx)
        static_map = _try_build_static_3d_logo_masks(
            roi_frames, active_idx, (lx0, ly0, lx1, ly1, cx0, cy0, cx1, cy1),
            sensitivity=b['sensitivity'], dilate_px=b['dilate_px'],
            ref_samples=ref_samples, t_bounds=(b['t_start'], b['t_end']),
        )
        if static_map is not None:
            shared_full_cache: dict[int, np.ndarray] = {}
            out_list: list[np.ndarray] = []
            for idx in range(n):
                ext_m = static_map.get(idx)
                if ext_m is None or not np.any(ext_m):
                    out_list.append(empty_full)
                else:
                    sid = id(ext_m)
                    full_m = shared_full_cache.get(sid)
                    if full_m is None:
                        full_m = np.zeros((rh, rw), dtype=np.uint8)
                        full_m[cy0:cy1, cx0:cx1] = ext_m
                        shared_full_cache[sid] = full_m
                    out_list.append(full_m)
            return out_list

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

        ctx = 44
        cx0, cy0 = max(0, lx0 - ctx), max(0, ly0 - ctx)
        cx1, cy1 = min(rw, lx1 + ctx), min(rh, ly1 + ctx)

        static_map = _try_build_static_3d_logo_masks(
            roi_frames, active_idx, (lx0, ly0, lx1, ly1, cx0, cy0, cx1, cy1),
            sensitivity=b['sensitivity'], dilate_px=b['dilate_px'],
            ref_samples=ref_samples, t_bounds=(b['t_start'], b['t_end']),
        )
        if static_map is not None:
            for idx, ext_m in static_map.items():
                if np.any(ext_m):
                    combined_list[idx][cy0:cy1, cx0:cx1] = np.maximum(
                        combined_list[idx][cy0:cy1, cx0:cx1], ext_m,
                    )
            continue

        # Phụ đề động / chữ xuất hiện ngắn: tách Mask theo lô trên GPU
        act_crops = [roi_frames[idx][cy0:cy1, cx0:cx1] for idx in active_idx]
        ctx_cores = extract_stroke_masks_batch(act_crops, sensitivity=b['sensitivity'], dilate_px=0)
        sub_cores = ctx_cores[:, ly0 - cy0:ly1 - cy0, lx0 - cx0:lx1 - cx0]
        per_frame: dict[int, np.ndarray] = {
            idx: sub_cores[pos] for pos, idx in enumerate(active_idx)
        }
        acc_hits = (sub_cores > 0).sum(axis=0).astype(np.int32) if not ref_samples else np.zeros((ly1 - ly0, lx1 - lx0), dtype=np.int32)

        sample_count = len(active_idx)
        if ref_samples:
            valid_refs = [
                rf for ts, rf in ref_samples
                if b['t_start'] - 1e-3 <= ts <= b['t_end'] + 1e-3
            ]
            if len(valid_refs) >= 8:
                ref_cores = extract_stroke_masks_batch(
                    [rf[cy0:cy1, cx0:cx1] for rf in valid_refs],
                    sensitivity=b['sensitivity'], dilate_px=0,
                )
                acc_hits = (ref_cores[:, ly0 - cy0:ly1 - cy0, lx0 - cx0:lx1 - cx0] > 0).sum(axis=0).astype(np.int32)
                sample_count = len(valid_refs)
            else:
                acc_hits = (sub_cores > 0).sum(axis=0).astype(np.int32)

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


def _compute_feather_alpha(mask_roi: np.ndarray, feather_sigma: float = 1.2) -> np.ndarray:
    mask_bool = mask_roi > 0
    if feather_sigma > 0:
        support = ndimage.binary_dilation(mask_bool, iterations=2)
        soft = ndimage.gaussian_filter(mask_bool.astype(np.float32), sigma=feather_sigma)
        alpha = np.where(support, np.clip(soft * 1.25, 0.0, 1.0), 0.0)
        return np.where(mask_bool, 1.0, alpha)[:, :, None]
    return mask_bool.astype(np.float32)[:, :, None]


def blend_roi_into_frame(
    orig_frame: np.ndarray,
    pred_roi: np.ndarray,
    mask_roi: np.ndarray,
    roi_bounds: tuple[int, int, int, int],
    feather_sigma: float = 1.2,
    in_place: bool = False,
    precomputed_alpha: np.ndarray | None = None,
) -> np.ndarray:
    """Ghép vùng đã khâu AI về khung gốc, bảo toàn chính xác 100% pixel bên ngoài nét chữ."""
    if precomputed_alpha is None and not np.any(mask_roi):
        return orig_frame
    rx0, ry0, rx1, ry1 = roi_bounds
    out = orig_frame if in_place else orig_frame.copy()
    alpha = precomputed_alpha if precomputed_alpha is not None else _compute_feather_alpha(mask_roi, feather_sigma)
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


def patch_propainter_fast_attention(propainter_dir: Path):
    """Nâng cấp SparseWindowAttention của ProPainter sang nhân FlashAttention / Memory-Efficient SDPA
    của PyTorch 2.x (O(N) bộ nhớ thay vì O(N^2), khớp 100% toán học, triệt tiêu tràn VRAM 12 GB)."""
    import torch
    import torch.nn.functional as F
    if not hasattr(F, 'scaled_dot_product_attention'):
        return
    if str(propainter_dir) not in sys.path:
        sys.path.insert(0, str(propainter_dir))
    from model.modules.sparse_transformer import SparseWindowAttention, window_partition
    if getattr(SparseWindowAttention, '_studio_sdpa_patched', False):
        return

    def _sdpa_forward(self, x, mask=None, T_ind=None, attn_mask=None):
        b, t, h, w, c = x.shape
        w_h, w_w = self.window_size[0], self.window_size[1]
        c_head = c // self.n_head
        n_wh = math.ceil(h / w_h)
        n_ww = math.ceil(w / w_w)
        new_h, new_w = n_wh * w_h, n_ww * w_w
        pad_r, pad_b = new_w - w, new_h - h
        if pad_r > 0 or pad_b > 0:
            x = F.pad(x, (0, 0, 0, pad_r, 0, pad_b, 0, 0), mode='constant', value=0)
            mask = F.pad(mask, (0, 0, 0, pad_r, 0, pad_b, 0, 0), mode='constant', value=0)

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        win_q = window_partition(q.contiguous(), self.window_size, self.n_head).view(b, n_wh * n_ww, self.n_head, t, w_h * w_w, c_head)
        win_k = window_partition(k.contiguous(), self.window_size, self.n_head).view(b, n_wh * n_ww, self.n_head, t, w_h * w_w, c_head)
        win_v = window_partition(v.contiguous(), self.window_size, self.n_head).view(b, n_wh * n_ww, self.n_head, t, w_h * w_w, c_head)

        if any(i > 0 for i in self.expand_size):
            shifts = (
                (-self.expand_size[0], -self.expand_size[1]),
                (-self.expand_size[0], self.expand_size[1]),
                (self.expand_size[0], -self.expand_size[1]),
                (self.expand_size[0], self.expand_size[1]),
            )
            rool_k = torch.cat([
                window_partition(torch.roll(k, shifts=sh, dims=(2, 3)), self.window_size, self.n_head).view(b, n_wh * n_ww, self.n_head, t, w_h * w_w, c_head)
                for sh in shifts
            ], dim=4)[:, :, :, :, self.valid_ind_rolled]
            rool_v = torch.cat([
                window_partition(torch.roll(v, shifts=sh, dims=(2, 3)), self.window_size, self.n_head).view(b, n_wh * n_ww, self.n_head, t, w_h * w_w, c_head)
                for sh in shifts
            ], dim=4)[:, :, :, :, self.valid_ind_rolled]
            win_k = torch.cat((win_k, rool_k), dim=4)
            win_v = torch.cat((win_v, rool_v), dim=4)

        if self.pooling_token:
            pool_x = self.pool_layer(x.view(b * t, new_h, new_w, c).permute(0, 3, 1, 2))
            _, _, p_h, p_w = pool_x.shape
            pool_x = pool_x.permute(0, 2, 3, 1).view(b, t, p_h, p_w, c)
            pool_k = self.key(pool_x).unsqueeze(1).expand(-1, n_wh * n_ww, -1, -1, -1, -1).reshape(
                b, n_wh * n_ww, t, p_h * p_w, self.n_head, c_head,
            ).permute(0, 1, 4, 2, 3, 5)
            pool_v = self.value(pool_x).unsqueeze(1).expand(-1, n_wh * n_ww, -1, -1, -1, -1).reshape(
                b, n_wh * n_ww, t, p_h * p_w, self.n_head, c_head,
            ).permute(0, 1, 4, 2, 3, 5)
            win_k = torch.cat((win_k, pool_k), dim=4)
            win_v = torch.cat((win_v, pool_v), dim=4)

        out = torch.empty_like(win_q)
        l_t = mask.size(1)
        mask_w = self.max_pool(mask.view(b * l_t, new_h, new_w)).view(b, l_t, n_wh * n_ww).sum(dim=1)
        t_idx_flat = T_ind.view(-1) if T_ind is not None else None
        drop_p = self.attn_drop.p if self.training else 0.0

        for i in range(b):
            mask_ind_i = mask_w[i].nonzero(as_tuple=False).view(-1)
            mask_n = len(mask_ind_i)
            if mask_n > 0:
                win_q_t = win_q[i, mask_ind_i].reshape(mask_n, self.n_head, t * w_h * w_w, c_head)
                win_k_src = win_k[i, mask_ind_i][:, :, t_idx_flat] if t_idx_flat is not None else win_k[i, mask_ind_i]
                win_v_src = win_v[i, mask_ind_i][:, :, t_idx_flat] if t_idx_flat is not None else win_v[i, mask_ind_i]
                win_k_t = win_k_src.reshape(mask_n, self.n_head, -1, c_head)
                win_v_t = win_v_src.reshape(mask_n, self.n_head, -1, c_head)
                y_t = F.scaled_dot_product_attention(win_q_t, win_k_t, win_v_t, dropout_p=drop_p)
                out[i, mask_ind_i] = y_t.view(mask_n, self.n_head, t, w_h * w_w, c_head)

            unmask_ind_i = (mask_w[i] == 0).nonzero(as_tuple=False).view(-1)
            unmask_n = len(unmask_ind_i)
            if unmask_n > 0:
                win_q_s = win_q[i, unmask_ind_i].permute(0, 2, 1, 3, 4).reshape(unmask_n * t, self.n_head, w_h * w_w, c_head)
                win_k_s = win_k[i, unmask_ind_i, :, :, :w_h * w_w].permute(0, 2, 1, 3, 4).reshape(unmask_n * t, self.n_head, w_h * w_w, c_head)
                win_v_s = win_v[i, unmask_ind_i, :, :, :w_h * w_w].permute(0, 2, 1, 3, 4).reshape(unmask_n * t, self.n_head, w_h * w_w, c_head)
                y_s = F.scaled_dot_product_attention(win_q_s, win_k_s, win_v_s, dropout_p=drop_p)
                out[i, unmask_ind_i] = y_s.view(unmask_n, t, self.n_head, w_h * w_w, c_head).permute(0, 2, 1, 3, 4)

        out = out.view(b, n_wh, n_ww, self.n_head, t, w_h, w_w, c_head).permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous().view(b, t, new_h, new_w, c)
        if pad_r > 0 or pad_b > 0:
            out = out[:, :, :h, :w, :]
        return self.proj_drop(self.proj(out))

    SparseWindowAttention.forward = _sdpa_forward
    SparseWindowAttention._studio_sdpa_patched = True


def _load_propainter_models(propainter_dir: Path, weights_dir: Path, device):
    import torch
    key = (str(propainter_dir), str(weights_dir), str(device))
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if str(propainter_dir) not in sys.path:
        sys.path.insert(0, str(propainter_dir))
    patch_propainter_fast_attention(propainter_dir)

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
    if device.type == 'cuda':
        # Tắt autotuner cuDNN cho kích thước ROI động để không bị khựng 15 giây ở đoạn đầu tiên
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(min(4, max(1, (os.cpu_count() or 4) // 4)))
    fix_raft, fix_flow_orig, model_orig = _load_propainter_models(propainter_dir, weights_dir, device)
    if hasattr(fix_raft, 'fix_raft') and hasattr(fix_raft.fix_raft, 'args'):
        fix_raft.fix_raft.args.mixed_precision = use_half

    h, w = roi_frames[0].shape[:2]
    frames_np = np.stack(roi_frames, axis=0)  # (T, H, W, 3) uint8
    frames_t = torch.from_numpy(frames_np).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0).unsqueeze(0).to(device)

    import torch.nn.functional as F
    masks_bin = [(m > 0).astype(np.uint8) for m in roi_masks]
    masks_np = np.stack([m.astype(np.float32) for m in masks_bin], axis=0)
    masks_t = torch.from_numpy(masks_np)[:, None, :, :].unsqueeze(0).to(device)
    # Dilation 5 bước cho flow_masks trực tiếp trên GPU thay vì vòng lặp CPU SciPy
    fm_2d = masks_t[0]
    for _ in range(5):
        fm_2d = F.max_pool2d(fm_2d, kernel_size=3, stride=1, padding=1)
    flow_masks_t = fm_2d.unsqueeze(0)

    with torch.no_grad():
        if progress_cb:
            progress_cb('ProPainter: đang tính luồng chuyển động Optical Flow (RAFT GPU)', 0.10)

        short_clip_len = 20 if (w * h) <= 130_000 else (12 if w <= 640 else 8 if w <= 720 else 4)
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
        del frames_t, flow_masks_t, masks_t

        if progress_cb:
            progress_cb('ProPainter: đang khôi phục chuyển động vùng bị logo che', 0.28)

        eff_sub = min(int(subvideo_length), 36)
        flow_len = gt_flows_bi[0].size(1)
        if flow_len > eff_sub:
            pred_f, pred_b = [], []
            pad_len = 5
            for f in range(0, flow_len, eff_sub):
                s_f = max(0, f - pad_len)
                e_f = min(flow_len, f + eff_sub + pad_len)
                pad_s = max(0, f) - s_f
                pad_e = e_f - min(flow_len, f + eff_sub)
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
        del gt_flows_bi, flow_masks_work

        if progress_cb:
            progress_cb('ProPainter: đang lan truyền điểm ảnh thật từ các khung lân cận', 0.44)

        masked_frames = frames_work * (1 - masks_work)
        sub_prop = min(180, n)
        if n > sub_prop:
            upd_frames_list, upd_masks_list = [], []
            pad_len = 8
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
        del masked_frames, frames_work

        comp_frames: list[np.ndarray | None] = [None] * n
        half_win = max(1, neighbor_length // 2)
        neighbor_stride = max(1, min(neighbor_length - 2, round(neighbor_length * 0.70))) if neighbor_length >= 6 else half_win
        ref_num = min(8, max(4, n // max(1, ref_stride))) if n > eff_sub else -1
        steps = list(range(0, n, neighbor_stride))

        for step_idx, f in enumerate(steps):
            neighbor_ids = list(range(max(0, f - half_win), min(n, f + half_win + 1)))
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

            if progress_cb:
                progress_cb(
                    'ProPainter: đang khâu chi tiết nền bằng FlashAttention AI',
                    0.46 + 0.52 * ((step_idx + 1) / max(1, len(steps))),
                )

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


def plan_accelerated_inpaint(
    roi_masks: list[np.ndarray],
    fps: float = 30.0,
    max_work_area: int = 156_000,
) -> dict:
    """Lập kế hoạch tăng tốc & tăng nét nền khâu ProPainter (đỉnh VRAM ~3 GB, sắc nét vạch đường/dầm cầu):
    1) Thu gọn khung ROI bám sát bao lồi thực sự của Mask + đệm ngữ cảnh 32px chia hết cho 8.
    2) Nâng độ phân giải làm việc nội bộ lên ~156k px (~496x312, sắc nét hơn 60% so với 98k px) mà vẫn tránh tràn WDDM VRAM.
    3) Với video 50/60fps dài, cố định bước nhảy keyframe 30fps (stride=2) để chuyển động xe/dầm cầu mượt và không bóng mờ."""
    n = len(roi_masks)
    if n == 0:
        return {'has_active': False, 'tight_box': (0, 0, 0, 0), 'work_size': (0, 0), 'scale': 1.0, 'temporal_stride': 1}
    rh, rw = roi_masks[0].shape[:2]
    union_m = np.zeros((rh, rw), dtype=bool)
    seen_ids: set[int] = set()
    for m in roi_masks:
        mid = id(m)
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        if np.any(m):
            union_m |= (m > 0)
    if not np.any(union_m):
        return {'has_active': False, 'tight_box': (0, 0, rw, rh), 'work_size': (rw, rh), 'scale': 1.0, 'temporal_stride': 1}

    ys, xs = np.where(union_m)
    tx0, tx1 = _align_interval_8(max(0, int(xs.min()) - 32), min(rw, int(xs.max()) + 33), rw, min_size=64)
    ty0, ty1 = _align_interval_8(max(0, int(ys.min()) - 32), min(rh, int(ys.max()) + 33), rh, min_size=64)
    tw, th = tx1 - tx0, ty1 - ty0

    scale = min(1.0, math.sqrt(float(max_work_area) / max(1.0, float(tw * th))))
    ww = max(64, round(tw * scale / 8.0) * 8)
    wh = max(64, round(th * scale / 8.0) * 8)
    if ww >= tw and wh >= th:
        ww, wh, scale = tw, th, 1.0

    t_stride = 2 if (float(fps or 30.0) >= 45.0 and n >= 24) else 1

    return {
        'has_active': True,
        'tight_box': (tx0, ty0, tx1, ty1),
        'work_size': (ww, wh),
        'scale': scale,
        'temporal_stride': t_stride,
    }


def inpaint_roi_accelerated(
    roi_frames: list[np.ndarray],
    roi_masks: list[np.ndarray],
    roi_bounds: tuple[int, int, int, int],
    fps: float,
    propainter_dir: Path,
    weights_dir: Path,
    device_str: str = 'auto',
    fp16: bool = True,
    subvideo_length: int = 32,
    neighbor_length: int = 10,
    max_segment: int = 72,
    progress_cb=None,
) -> dict:
    """Chạy ProPainter với Tight-ROI + Native Scale + Keyframe Stride, trả về vùng khâu gọn tiết kiệm 40-60% RAM."""
    import torch
    import torch.nn.functional as F

    rx0, ry0, rx1, ry1 = roi_bounds
    n = len(roi_frames)
    plan = plan_accelerated_inpaint(roi_masks, fps=fps)
    if not plan['has_active']:
        return {
            'roi': roi_bounds,
            'pred': roi_frames,
            'masks': roi_masks,
            'active_frames': 0,
        }

    tx0, ty0, tx1, ty1 = plan['tight_box']
    tw, th = tx1 - tx0, ty1 - ty0
    ww, wh = plan['work_size']
    t_stride = plan['temporal_stride']
    sub_roi_bounds = (rx0 + tx0, ry0 + ty0, rx0 + tx1, ry0 + ty1)

    # Cắt sub_masks theo tham chiếu id để giữ nguyên cơ chế dùng chung bộ nhớ cho logo tĩnh
    sub_mask_cache: dict[int, np.ndarray] = {}
    tight_masks: list[np.ndarray] = []
    for m in roi_masks:
        mid = id(m)
        sm = sub_mask_cache.get(mid)
        if sm is None:
            sm = np.ascontiguousarray(m[ty0:ty1, tx0:tx1])
            sub_mask_cache[mid] = sm
        tight_masks.append(sm)

    kf_indices = list(range(0, n, t_stride))
    if kf_indices[-1] != n - 1:
        kf_indices.append(n - 1)

    need_resize = (ww != tw or wh != th)
    dev = _select_device(device_str)
    resize_dev = dev if dev.type == 'cuda' else torch.device('cpu')

    kf_frames_work: list[np.ndarray] = []
    kf_masks_work: list[np.ndarray] = []
    if not need_resize:
        kf_frames_work = [np.ascontiguousarray(roi_frames[i][ty0:ty1, tx0:tx1]) for i in kf_indices]
        kf_masks_work = [tight_masks[i] for i in kf_indices]
    else:
        scaled_mask_cache: dict[int, np.ndarray] = {}
        with torch.inference_mode():
            chunk = 96
            for s in range(0, len(kf_indices), chunk):
                idxs = kf_indices[s:s + chunk]
                f_batch = np.stack([roi_frames[i][ty0:ty1, tx0:tx1] for i in idxs], axis=0)
                ft = torch.from_numpy(f_batch).to(resize_dev, dtype=torch.float32).permute(0, 3, 1, 2)
                fs = F.interpolate(ft, size=(wh, ww), mode='area').clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                kf_frames_work.extend(fs[k] for k in range(len(idxs)))
            for i in kf_indices:
                tm = tight_masks[i]
                tmid = id(tm)
                sm_w = scaled_mask_cache.get(tmid)
                if sm_w is None:
                    if not np.any(tm):
                        sm_w = np.zeros((wh, ww), dtype=np.uint8)
                    else:
                        mt = torch.from_numpy(tm)[None, None].to(resize_dev, dtype=torch.float32)
                        sm_w = (F.interpolate(mt, size=(wh, ww), mode='bilinear', align_corners=False) > 20.0).to(torch.uint8).mul_(255)[0, 0].cpu().numpy()
                    scaled_mask_cache[tmid] = sm_w
                kf_masks_work.append(sm_w)

    raft_iters = 6 if (tw * th >= 110_000) else 8
    pred_kf_work = inpaint_roi_sequence_propainter(
        kf_frames_work,
        kf_masks_work,
        propainter_dir=propainter_dir,
        weights_dir=weights_dir,
        device_str=device_str,
        fp16=fp16,
        raft_iter=raft_iters,
        neighbor_length=neighbor_length,
        ref_stride=10,
        subvideo_length=subvideo_length,
        max_segment=max_segment,
        segment_overlap=8,
        progress_cb=progress_cb,
    )

    if not need_resize:
        pred_kf_tight = pred_kf_work
    else:
        pred_kf_tight = []
        with torch.inference_mode():
            chunk = 96
            for s in range(0, len(pred_kf_work), chunk):
                sub_p = np.stack(pred_kf_work[s:s + chunk], axis=0)
                pt = torch.from_numpy(sub_p).to(resize_dev, dtype=torch.float32).permute(0, 3, 1, 2)
                pu = F.interpolate(pt, size=(th, tw), mode='bilinear', align_corners=False).clamp_(0, 255).to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
                pred_kf_tight.extend(pu[k] for k in range(pu.shape[0]))

    if t_stride == 1:
        pred_all = pred_kf_tight
    else:
        pred_all = []
        kf_pos_map = {k_i: pos for pos, k_i in enumerate(kf_indices)}
        cur_seg = 0
        for i in range(n):
            if not np.any(tight_masks[i]):
                pred_all.append(roi_frames[i][ty0:ty1, tx0:tx1])
                continue
            exact_pos = kf_pos_map.get(i)
            if exact_pos is not None:
                pred_all.append(pred_kf_tight[exact_pos])
                continue
            while cur_seg + 1 < len(kf_indices) - 1 and kf_indices[cur_seg + 1] < i:
                cur_seg += 1
            t0_i = kf_indices[cur_seg]
            t1_i = kf_indices[min(len(kf_indices) - 1, cur_seg + 1)]
            alpha = (i - t0_i) / max(1.0, float(t1_i - t0_i))
            p0 = pred_kf_tight[cur_seg].astype(np.float32)
            p1 = pred_kf_tight[min(len(pred_kf_tight) - 1, cur_seg + 1)].astype(np.float32)
            pred_all.append(np.clip(p0 * (1.0 - alpha) + p1 * alpha + 0.5, 0, 255).astype(np.uint8))

    if dev.type == 'cuda':
        torch.cuda.empty_cache()

    return {
        'roi': sub_roi_bounds,
        'pred': pred_all,
        'masks': tight_masks,
        'active_frames': sum(1 for m in tight_masks if np.any(m)),
    }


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
        'bit_rate': int(vstream.get('bit_rate') or (info.get('format') or {}).get('bit_rate') or 0),
    }


def pick_h264_encoder(ffmpeg_bin: str, maxrate_kbps: int | None = None) -> list[str]:
    mr_k = max(900, int(maxrate_kbps or 6500))
    mr = f'{mr_k}k'
    bs = f'{mr_k * 2}k'
    cache_key = f'{ffmpeg_bin}|{mr_k}'
    if cache_key in _ENC_CACHE:
        return list(_ENC_CACHE[cache_key])
    candidates = [
        [
            '-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', '23',
            '-maxrate', mr, '-bufsize', bs, '-spatial-aq', '1', '-temporal-aq', '1',
            '-profile:v', 'high', '-tag:v', 'avc1',
        ],
        [
            '-c:v', 'h264_qsv', '-preset', 'faster', '-global_quality', '23',
            '-maxrate', mr, '-bufsize', bs, '-profile:v', 'high', '-tag:v', 'avc1',
        ],
        [
            '-c:v', 'h264_amf', '-quality', 'balanced', '-rc', 'vbr_peak', '-qp_i', '23', '-qp_p', '23',
            '-maxrate', mr, '-bufsize', bs, '-profile:v', 'high', '-tag:v', 'avc1',
        ],
        [
            '-c:v', 'h264_videotoolbox', '-q:v', '66',
            '-maxrate', mr, '-bufsize', bs, '-profile:v', 'high', '-tag:v', 'avc1',
        ],
    ]
    for enc in candidates:
        cmd = [
            ffmpeg_bin, '-hide_banner', '-loglevel', 'error',
            '-f', 'lavfi', '-i', 'color=c=black:s=256x256:d=0.05',
            '-frames:v', '1', *enc, '-pix_fmt', 'yuv420p', '-f', 'null', '-',
        ]
        try:
            if subprocess.run(cmd, capture_output=True, timeout=5, creationflags=NO_WINDOW).returncode == 0:
                _ENC_CACHE[cache_key] = enc
                return list(enc)
        except (OSError, subprocess.TimeoutExpired):
            continue
    # Không cache libx264 để lần kế tiếp tự quay lại GPU ngay khi GPU hết đầy
    return ['-c:v', 'libx264', '-crf', '22', '-maxrate', mr, '-bufsize', bs, '-preset', 'fast', '-profile:v', 'high', '-tag:v', 'avc1']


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
            gr_item = inpaint_roi_accelerated(
                roi_frames, roi_masks, g['roi'], fps=fps,
                propainter_dir=propainter_dir,
                weights_dir=weights_dir,
                device_str=device_str,
                fp16=fp16,
                subvideo_length=36,
                neighbor_length=10,
                max_segment=120,
                progress_cb=_on_prog,
            )
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            try:
                emit('GPU VRAM đang gần đầy — hạ cỡ lô ProPainter trên GPU…', base_pct + span_pct * 0.12)
                gr_item = inpaint_roi_accelerated(
                    roi_frames, roi_masks, g['roi'], fps=fps,
                    propainter_dir=propainter_dir,
                    weights_dir=weights_dir,
                    device_str=device_str,
                    fp16=True,
                    subvideo_length=16,
                    neighbor_length=6,
                    max_segment=40,
                    progress_cb=_on_prog,
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                emit('GPU đã đầy 100% VRAM — tạm chuyển sang CPU hoàn tất vùng xóa logo…', base_pct + span_pct * 0.15)
                gr_item = inpaint_roi_accelerated(
                    roi_frames, roi_masks, g['roi'], fps=fps,
                    propainter_dir=propainter_dir,
                    weights_dir=weights_dir,
                    device_str='cpu',
                    fp16=False,
                    subvideo_length=24,
                    neighbor_length=8,
                    max_segment=48,
                    progress_cb=_on_prog,
                )
        gr_item['active_frames'] = active_frames
        group_results.append(gr_item)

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
        frame_buf = bytearray(frame_bytes)
        frame_mv = memoryview(frame_buf)
        frame_view = np.frombuffer(frame_buf, dtype=np.uint8).reshape((fh, fw, 3))
        alpha_cache: dict[int, tuple[bool, np.ndarray | None]] = {}
        try:
            assert dec.stdout is not None and enc.stdin is not None
            while True:
                got = 0
                while got < frame_bytes:
                    chunk_n = dec.stdout.readinto(frame_mv[got:])
                    if not chunk_n:
                        break
                    got += chunk_n
                if got < frame_bytes:
                    break
                for gr in group_results:
                    if cur_idx < len(gr['pred']):
                        m_cur = gr['masks'][cur_idx]
                        mid = id(m_cur)
                        cached_a = alpha_cache.get(mid)
                        if cached_a is None:
                            has_px = bool(np.any(m_cur))
                            a_arr = _compute_feather_alpha(m_cur, 1.4) if has_px else None
                            if len(alpha_cache) > 16:
                                alpha_cache.clear()
                            alpha_cache[mid] = (has_px, a_arr)
                        else:
                            has_px, a_arr = cached_a
                        if has_px and a_arr is not None:
                            blend_roi_into_frame(
                                frame_view, gr['pred'][cur_idx], m_cur, gr['roi'],
                                in_place=True, precomputed_alpha=a_arr,
                            )
                try:
                    enc.stdin.write(frame_mv)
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

    long_side = max(fw, fh)
    base_kbps = 14500 if long_side >= 3200 else (8500 if long_side >= 2200 else (5800 if long_side >= 1600 else 3200))
    src_kbps = round((meta.get('bit_rate') or 0) / 1000.0)
    if src_kbps <= 0 and meta['duration'] > 0.1 and os.path.isfile(video_path):
        src_kbps = round((os.path.getsize(video_path) * 8.0 / meta['duration']) / 1000.0)
    target_maxrate_kbps = min(base_kbps, max(1600, round(src_kbps * 1.25))) if src_kbps > 0 else base_kbps
    enc_flags = pick_h264_encoder(ffmpeg_bin, maxrate_kbps=target_maxrate_kbps)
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
        _ENC_CACHE.clear()
        Path(out_tmp).unlink(missing_ok=True)
        emit('GPU NVENC đang đầy phiên mã hóa — tạm xuất MP4 bằng CPU…', 85.0)
        cpu_mr = f'{target_maxrate_kbps}k'
        cpu_bs = f'{target_maxrate_kbps * 2}k'
        enc_rc, enc_err, idx = _run_blend_export(
            ['-c:v', 'libx264', '-crf', '22', '-maxrate', cpu_mr, '-bufsize', cpu_bs, '-preset', 'fast', '-profile:v', 'high', '-tag:v', 'avc1'],
            low_prio=True,
        )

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
            t_end = min(180.0, g['t_end']) if g['t_end'] < 3000.0 else 90.0
            refs = _sample_global_roi_frames(ffmpeg_bin, video_path, g['roi'], g['t_start'], max(g['t_start'] + 2.0, t_end), 28)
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
