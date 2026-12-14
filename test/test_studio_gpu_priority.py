#!/usr/bin/env python3
"""TDD test suite cho cơ chế Render 100% GPU-First & Chỉ lùi về CPU khi GPU đầy (Full VRAM / Max NVENC Sessions) của yt-dlp Studio."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
GUI_DIR = ROOT / 'gui'
for _p in (str(ROOT), str(GUI_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import inpaint as studio_inpaint  # noqa: E402
import propainter_worker as pw  # noqa: E402
import upscale_worker as uw  # noqa: E402


class TestGpuFirstAndFullGpuFallback(unittest.TestCase):
    def setUp(self):
        studio_inpaint._SLIM_ENC_CACHE.clear()
        uw._ENC_CACHE.clear()
        pw._ENC_CACHE.clear()

    def test_1_encoder_picker_never_poisons_cache_with_cpu_when_gpu_temporarily_full(self):
        """Khi GPU tạm đầy phiên NVENC (lượt 1 fail), lượt 1 dùng libx264 (CPU) nhưng KHÔNG được đóng băng cache CPU;
        ngay khi GPU rảnh ở lượt 2 phải tự quay lại h264_nvenc!"""
        state = {'gpu_full': True}

        def fake_run(cmd, *args, **kwargs):
            if 'h264_nvenc' in cmd:
                rc = 1 if state['gpu_full'] else 0
                err = b'OpenEncodeSessionEx failed: out of memory (10)' if rc else b''
                return subprocess.CompletedProcess(cmd, rc, b'', err)
            if any(x in cmd for x in ('h264_qsv', 'h264_amf', 'h264_videotoolbox')):
                return subprocess.CompletedProcess(cmd, 1, b'', b'unsupported')
            return subprocess.CompletedProcess(cmd, 0, b'', b'')

        with mock.patch.object(studio_inpaint.subprocess, 'run', side_effect=fake_run):
            enc_when_full = studio_inpaint._pick_stdlib_h264_encoder('ffmpeg', 4800, cq=24)
            self.assertEqual(enc_when_full[1], 'libx264', 'Khi GPU đầy 100% phải lùi an toàn sang libx264')

            # GPU vừa giải phóng VRAM/session -> lượt kế tiếp PHẢI tự động lấy lại h264_nvenc!
            state['gpu_full'] = False
            enc_when_free = studio_inpaint._pick_stdlib_h264_encoder('ffmpeg', 4800, cq=24)
            self.assertEqual(enc_when_free[1], 'h264_nvenc', 'Không được kẹt vĩnh viễn ở CPU sau khi GPU hết đầy!')

        state['gpu_full'] = True
        with mock.patch.object(uw.subprocess, 'run', side_effect=fake_run):
            u_full = uw.pick_h264_encoder('ffmpeg', preset='4k')
            self.assertEqual(u_full[1], 'libx264')
            state['gpu_full'] = False
            u_free = uw.pick_h264_encoder('ffmpeg', preset='4k')
            self.assertEqual(u_free[1], 'h264_nvenc')

    def test_2_encoder_picker_supports_intel_qsv_and_amd_amf_before_cpu(self):
        """Máy có GPU Intel (h264_qsv) hoặc AMD (h264_amf) phải dùng GPU phần cứng trước khi lùi về libx264 CPU."""
        def fake_amd_only(cmd, *args, **kwargs):
            rc = 0 if 'h264_amf' in cmd else 1
            return subprocess.CompletedProcess(cmd, rc, b'', b'')

        with mock.patch.object(studio_inpaint.subprocess, 'run', side_effect=fake_amd_only):
            enc = studio_inpaint._pick_stdlib_h264_encoder('ffmpeg', 4800, cq=24)
            self.assertEqual(enc[1], 'h264_amf')

        with mock.patch.object(uw.subprocess, 'run', side_effect=fake_amd_only):
            enc_u = uw.pick_h264_encoder('ffmpeg', preset='2k')
            self.assertEqual(enc_u[1], 'h264_amf')

    def test_3_gpu_hwaccel_decode_args_built_for_nvenc_and_falls_back_on_gpu_full(self):
        """Luồng Giải mã + Mã hóa phải gắn -hwaccel cuda -hwaccel_output_format cuda (Zero-Copy GPU) khi kích thước chẵn
        và tự lùi về GPU hybrid -> CPU libx264 khi GPU báo đầy VRAM/phiên!"""
        self.assertTrue(
            hasattr(studio_inpaint, 'build_gpu_transcode_attempts'),
            'inpaint.py phải có build_gpu_transcode_attempts cho cơ chế Full-GPU Zero-Copy -> Hybrid GPU -> CPU Fallback',
        )
        attempts = studio_inpaint.build_gpu_transcode_attempts(
            ffmpeg_bin='ffmpeg',
            video_path=Path('in.webm'),
            tmp_out=Path('out.mp4'),
            enc_opts=['-c:v', 'h264_nvenc', '-preset', 'p7'],
            cpu_enc_opts=['-c:v', 'libx264', '-crf', '24', '-preset', 'faster'],
            audio_args=['-c:a', 'aac'],
            has_audio=True,
            even_dims=True,
        )
        self.assertGreaterEqual(len(attempts), 3)
        # Lượt 1: 100% Zero-Copy GPU (NVDEC cuda -> NVENC cuda, không qua CPU!)
        cmd0 = attempts[0]['cmd']
        self.assertIn('-hwaccel', cmd0)
        self.assertIn('cuda', cmd0)
        self.assertIn('-hwaccel_output_format', cmd0)
        self.assertIn('h264_nvenc', cmd0)
        # Lượt cuối: chỉ khi cả GPU Zero-Copy lẫn GPU Hybrid đều báo đầy VRAM/session thì lùi sang CPU libx264
        cmd_last = attempts[-1]['cmd']
        self.assertIn('libx264', cmd_last)
        self.assertEqual(attempts[-1]['mode'], 'cpu_fallback')

    def test_4_gpu_rgb_to_yuv420p_bt709_eliminates_cpu_swscale_and_matches_color(self):
        """Chuyển hệ màu RGB -> BT.709 YUV420p ngay trên Tensor GPU phải khớp chuẩn màu BT.709 (sai số <= 2 mức uint8)
        và giảm đúng 50% băng thông ống dẫn (W*H*1.5 bytes thay vì W*H*3 bytes)."""
        self.assertTrue(
            hasattr(uw, 'tensor_rgb_to_yuv420p_bytes'),
            'upscale_worker phải có tensor_rgb_to_yuv420p_bytes để bỏ hoàn toàn CPU swscale 4K60',
        )
        h, w = 64, 96
        # Màu trắng tinh [1, 1, 1] -> Y=235, U=128, V=128; Đen [0, 0, 0] -> Y=16, U=128, V=128
        white = torch.ones((1, 3, h, w), dtype=torch.float32)
        raw_w = uw.tensor_rgb_to_yuv420p_bytes(white)
        self.assertEqual(len(raw_w), (h * w * 3) // 2)
        arr_w = np.frombuffer(raw_w, dtype=np.uint8)
        y_plane = arr_w[:h * w]
        u_plane = arr_w[h * w:h * w + (h // 2) * (w // 2)]
        v_plane = arr_w[h * w + (h // 2) * (w // 2):]
        self.assertTrue(np.all(np.abs(y_plane.astype(int) - 235) <= 1))
        self.assertTrue(np.all(np.abs(u_plane.astype(int) - 128) <= 1))
        self.assertTrue(np.all(np.abs(v_plane.astype(int) - 128) <= 1))

        black = torch.zeros((1, 3, h, w), dtype=torch.float32)
        arr_b = np.frombuffer(uw.tensor_rgb_to_yuv420p_bytes(black), dtype=np.uint8)
        self.assertTrue(np.all(np.abs(arr_b[:h * w].astype(int) - 16) <= 1))

    def test_5_discover_ai_python_prefers_cuda_enabled_torch_over_cpu_only_venv(self):
        """Nếu trên máy có 1 venv cài nhầm PyTorch CPU-only và 1 venv có PyTorch CUDA (torch_cuda.dll),
        discover_ai_python bắt buộc phải ưu tiên chọn bản có CUDA GPU!"""
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            cpu_sp = base / 'venv_cpu' / 'Lib' / 'site-packages'
            gpu_sp = base / 'venv_gpu' / 'Lib' / 'site-packages'
            for sp in (cpu_sp, gpu_sp):
                for pkg in studio_inpaint.REQUIRED_PKGS:
                    (sp / pkg).mkdir(parents=True, exist_ok=True)
            # Chỉ venv_gpu có thư viện nhân CUDA
            (gpu_sp / 'torch' / 'lib').mkdir(parents=True, exist_ok=True)
            (gpu_sp / 'torch' / 'lib' / 'torch_cuda.dll').write_bytes(b'cuda')

            cpu_py = base / 'venv_cpu' / 'Scripts' / 'python.exe'
            gpu_py = base / 'venv_gpu' / 'Scripts' / 'python.exe'
            for py in (cpu_py, gpu_py):
                py.parent.mkdir(parents=True, exist_ok=True)
                py.write_bytes(b'MZ')

            self.assertTrue(hasattr(studio_inpaint, '_venv_has_cuda_torch'))
            self.assertFalse(studio_inpaint._venv_has_cuda_torch(cpu_py))
            self.assertTrue(studio_inpaint._venv_has_cuda_torch(gpu_py))

    def test_6_infer_srvgg_falls_back_to_cpu_only_when_gpu_vram_completely_full(self):
        """Khi nâng nét AI trên GPU: nếu VRAM đầy ở batch lớn -> hạ xuống tile nhỏ vẫn trên GPU;
        chỉ khi ngay cả tile nhỏ nhất trên GPU vẫn OutOfMemoryError (GPU 100% full) mới tự chuyển sang CPU hoàn tất!"""
        self.assertTrue(
            hasattr(uw, 'run_sr_with_gpu_full_fallback'),
            'upscale_worker phải có run_sr_with_gpu_full_fallback: ưu tiên GPU -> hạ tile GPU -> đầy hẳn mới sang CPU',
        )

        class AlwaysOomOnCudaModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(3, 3, 1)
                self.current_dev = 'cuda'

            def to(self, *args, **kwargs):
                dev = args[0] if args else kwargs.get('device')
                if dev is not None:
                    self.current_dev = str(dev)
                return self

            def forward(self, x):
                if 'cuda' in self.current_dev:
                    raise torch.cuda.OutOfMemoryError('CUDA out of memory: GPU 100% full')
                return torch.nn.functional.interpolate(x.float(), scale_factor=2, mode='nearest')

        mdl = AlwaysOomOnCudaModel()
        lr = torch.zeros((1, 3, 32, 32), dtype=torch.float32)
        sr_out, used_dev, used_tiling = uw.run_sr_with_gpu_full_fallback(
            mdl, lr, device=torch.device('cpu'), use_tiling=False, force_simulated_cuda=True,
        )
        self.assertEqual(tuple(sr_out.shape), (1, 3, 64, 64))
        self.assertEqual(used_dev.type, 'cpu')
        self.assertTrue(used_tiling)


if __name__ == '__main__':
    unittest.main()
