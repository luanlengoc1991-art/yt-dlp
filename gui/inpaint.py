"""Quản lý AI Engine (Stroke-Mask + ROI ProPainter) xóa logo/watermark cho yt-dlp Studio.

Module này chỉ dùng thư viện chuẩn của Python để gói gọn trong bản đóng gói .exe / .app nhẹ,
và điều phối tiến trình worker GPU (gui/propainter_worker.py).
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request
import uuid
import zipfile
from pathlib import Path

import manager

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
BELOW_NORMAL_PRIORITY = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0x00004000) if os.name == 'nt' else 0

if sys.platform == 'darwin':
    APP_DATA_DIR = Path.home() / 'Library' / 'Application Support' / 'yt-dlp-studio'
else:
    APP_DATA_DIR = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'yt-dlp-studio'

AI_DIR = APP_DATA_DIR / 'ai-inpaint'
CACHE_DIR = APP_DATA_DIR / 'cache' / 'inpaint'

PROPAINTER_ZIP_URL = 'https://github.com/sczhou/ProPainter/archive/refs/heads/main.zip'
WEIGHTS_BASE_URL = 'https://github.com/sczhou/ProPainter/releases/download/v0.1.0'
WEIGHT_FILES = (
    ('raft-things.pth', 21_000_000),
    ('recurrent_flow_completion.pth', 76_000_000),
    ('ProPainter.pth', 150_000_000),
)
UPSCALE_WEIGHT_FILES = (
    (
        '2xNomosUni_compact_multijpg.pth',
        1_220_000,
        ('https://github.com/Phhofm/models/releases/download/2xNomosUni_compact_multijpg/2xNomosUni_compact_multijpg.pth',),
    ),
    (
        'realesr-general-x4v3.pth',
        4_885_000,
        ('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth',),
    ),
    (
        'realesr-general-wdn-x4v3.pth',
        4_885_000,
        ('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-wdn-x4v3.pth',),
    ),
    (
        'rife426.pth',
        24_620_531,
        (
            'https://github.com/Fannovel16/ComfyUI-Frame-Interpolation/releases/download/models/rife426.pth',
        ),
    ),
)
FACE_DETECT_WEIGHT_FILES = (
    ('pnet.pt', 25_000, 'https://raw.githubusercontent.com/timesler/facenet-pytorch/master/data/pnet.pt'),
    ('rnet.pt', 350_000, 'https://raw.githubusercontent.com/timesler/facenet-pytorch/master/data/rnet.pt'),
    ('onet.pt', 1_400_000, 'https://raw.githubusercontent.com/timesler/facenet-pytorch/master/data/onet.pt'),
)
REQUIRED_PKGS = ('torch', 'torchvision', 'einops', 'scipy', 'PIL', 'numpy')

_install_lock = threading.Lock()
_gpu_upscale_lock = threading.Lock()
_engine_state = {
    'installing': False,
    'progress': 0,
    'stage': '',
    'error': None,
}
_runtime_cache: dict = {'checked_at': 0.0, 'info': None}


def worker_script_path() -> Path:
    if getattr(sys, 'frozen', False):
        base = Path(sys._MEIPASS) / 'gui'
    else:
        base = Path(__file__).resolve().parent
    return base / 'propainter_worker.py'


def upscale_worker_script_path() -> Path:
    if getattr(sys, 'frozen', False):
        base = Path(sys._MEIPASS) / 'gui'
    else:
        base = Path(__file__).resolve().parent
    return base / 'upscale_worker.py'


def invalidate_runtime_cache():
    _runtime_cache['checked_at'] = 0.0
    _runtime_cache['info'] = None


def resolve_video_target(download_root: str | Path, rel_path: str) -> Path | None:
    target = manager.resolve_in(str(download_root), rel_path)
    if not target or not target.is_file():
        return None
    if target.suffix.lower() not in manager.VIDEO_EXTS:
        return None
    return target


def build_output_path(video_path: str | Path) -> Path:
    src = Path(video_path)
    base_stem = src.stem
    if base_stem.endswith(' [clean]'):
        base_stem = base_stem[:-8]
    if manager.needs_stem_cleanup(base_stem, max_chars=52):
        base_stem = manager.sanitize_video_stem(base_stem, max_chars=46)
    cand = src.with_name(f'{base_stem} [clean].mp4')
    if not cand.exists():
        return cand
    n = 2
    while True:
        cand = src.with_name(f'{base_stem} [clean {n}].mp4')
        if not cand.exists():
            return cand
        n += 1


def build_upscale_output_path(
    video_path: str | Path,
    preset: str = '4k',
    fps_tag: str = '60fps',
    output_dir: str | Path | None = None,
) -> Path:
    src = Path(video_path)
    dest_dir = Path(output_dir) if output_dir else src.parent
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_stem = src.stem
    for suffix in (' [2K 60fps]', ' [4K 60fps]', ' [2K]', ' [4K]', ' [Nén nhẹ]'):
        if base_stem.endswith(suffix):
            base_stem = base_stem[:-len(suffix)]
            break
    if manager.needs_stem_cleanup(base_stem, max_chars=52):
        base_stem = manager.sanitize_video_stem(base_stem, max_chars=46)
    p_low = str(preset or '4k').lower().strip()
    if p_low in ('slim', 'compress'):
        tag = 'Nén nhẹ'
    else:
        tag = f'{p_low.upper()} {fps_tag}'.strip()
    cand = dest_dir / f'{base_stem} [{tag}].mp4'
    if not cand.exists():
        return cand
    n = 2
    while True:
        cand = dest_dir / f'{base_stem} [{tag} {n}].mp4'
        if not cand.exists():
            return cand
        n += 1


def _venv_site_packages(py_exe: Path) -> list[Path]:
    if os.name == 'nt':
        root = py_exe.parent.parent
        return [root / 'Lib' / 'site-packages']
    root = py_exe.parent.parent / 'lib'
    return list(root.glob('python*/site-packages')) if root.is_dir() else []


def _quick_has_ai_packages(py_exe: Path) -> bool:
    if not py_exe.is_file():
        return False
    sites = _venv_site_packages(py_exe)
    if not sites:
        return False
    for pkg in REQUIRED_PKGS:
        found = any((sp / pkg).exists() or any(sp.glob(f'{pkg}*.dist-info')) for sp in sites)
        if not found:
            return False
    return True


def _detect_gpu_label() -> tuple[str, str]:
    if sys.platform == 'darwin' and platform.machine().lower() in ('arm64', 'aarch64'):
        return 'mps', 'Apple Silicon GPU (MPS)'
    nvsmi = shutil.which('nvidia-smi')
    if nvsmi:
        with contextlib.suppress(Exception):
            r = subprocess.run(
                [nvsmi, '--query-gpu=name', '--format=csv,noheader'],
                capture_output=True, text=True, encoding='utf-8', errors='replace',
                timeout=3, creationflags=NO_WINDOW,
            )
            if r.returncode == 0 and r.stdout.strip():
                return 'cuda', r.stdout.strip().splitlines()[0].strip()
    return 'cpu', 'CPU'


def _candidate_pythons(ai_dir: Path) -> list[Path]:
    cands: list[Path] = []
    env_py = os.environ.get('YTDLP_STUDIO_AI_PYTHON')
    if env_py:
        cands.append(Path(env_py))
    if os.name == 'nt':
        cands.append(ai_dir / 'venv' / 'Scripts' / 'python.exe')
        # Chỉ tái dùng môi trường AI sẵn có trên máy khi dùng thư mục AI_DIR mặc định của ứng dụng
        if ai_dir == AI_DIR:
            for root in (
                Path(r'D:\CLAUDE CURSO LUAN\ComfyUI\venv\Scripts\python.exe'),
                Path(r'C:\CLAUDE CURSO LUAN\ComfyUI\venv\Scripts\python.exe'),
                Path.home() / 'ComfyUI' / 'venv' / 'Scripts' / 'python.exe',
            ):
                cands.append(root)
    else:
        cands.append(ai_dir / 'venv' / 'bin' / 'python3')
        cands.append(ai_dir / 'venv' / 'bin' / 'python')
        if ai_dir == AI_DIR:
            cands.append(Path.home() / 'ComfyUI' / 'venv' / 'bin' / 'python3')
    if not getattr(sys, 'frozen', False) and ai_dir == AI_DIR:
        cands.append(Path(sys.executable))
    return cands


def _venv_has_cuda_torch(py_exe: Path) -> bool:
    """Kiểm tra nhanh môi trường Python có bản PyTorch biên dịch kèm nhân CUDA GPU hay chỉ là bản CPU-only."""
    for sp in _venv_site_packages(py_exe):
        lib_dir = sp / 'torch' / 'lib'
        if lib_dir.is_dir():
            for cuda_lib in ('torch_cuda.dll', 'libtorch_cuda.so', 'torch_cuda_cpp.dll'):
                if (lib_dir / cuda_lib).is_file():
                    return True
    return False


def discover_ai_python(ai_dir: Path | None = None) -> dict | None:
    target_dir = ai_dir or AI_DIR
    now = time.monotonic()
    if target_dir == AI_DIR and _runtime_cache['info'] is not None and (now - _runtime_cache['checked_at'] < 30.0):
        return _runtime_cache['info']

    dev, gpu_name = _detect_gpu_label()
    cands = [c for c in _candidate_pythons(target_dir) if _quick_has_ai_packages(c)]
    found_info = None
    if dev == 'cuda':
        for cand in cands:
            if _venv_has_cuda_torch(cand):
                found_info = {
                    'python': str(cand),
                    'device': 'cuda',
                    'gpu_name': gpu_name,
                }
                break
    if found_info is None and cands:
        eff_dev = dev if dev == 'mps' else 'cpu'
        eff_name = gpu_name if eff_dev == 'mps' else 'CPU'
        found_info = {
            'python': str(cands[0]),
            'device': eff_dev,
            'gpu_name': eff_name,
        }

    if target_dir == AI_DIR:
        _runtime_cache['checked_at'] = now
        _runtime_cache['info'] = found_info
    return found_info


def propainter_paths(ai_dir: Path | None = None) -> tuple[Path, Path]:
    base = ai_dir or AI_DIR
    return base / 'ProPainter', base / 'weights'


def weights_ready(ai_dir: Path | None = None) -> bool:
    p_dir, w_dir = propainter_paths(ai_dir)
    if not (p_dir / 'model' / 'propainter.py').is_file():
        return False
    return all((w_dir / name).is_file() and (w_dir / name).stat().st_size > 1_000_000 for name, _ in WEIGHT_FILES)


def get_engine_status() -> dict:
    rt = discover_ai_python(AI_DIR)
    w_ok = weights_ready(AI_DIR)
    dev, gpu_name = (rt['device'], rt['gpu_name']) if rt else _detect_gpu_label()
    return {
        'ready': bool(rt and w_ok),
        'python_ready': bool(rt),
        'weights_ready': w_ok,
        'device': dev,
        'gpu_name': gpu_name,
        'installing': _engine_state['installing'],
        'progress': _engine_state['progress'],
        'stage': _engine_state['stage'],
        'error': _engine_state['error'],
    }


def _download_with_progress(url: str, dst: Path, on_bytes=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + '.part')
    req = urllib.request.Request(url, headers={'User-Agent': 'yt-dlp-studio-inpaint/1.0'})
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, 'wb') as out:
        total = int(resp.headers.get('Content-Length') or 0)
        done = 0
        while chunk := resp.read(1 << 16):
            out.write(chunk)
            done += len(chunk)
            if on_bytes:
                on_bytes(done, total)
    os.replace(tmp, dst)


def _ensure_uv_binary(ai_dir: Path) -> str:
    existing = shutil.which('uv')
    if existing:
        return existing
    bin_dir = ai_dir / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    if os.name == 'nt':
        uv_exe = bin_dir / 'uv.exe'
        if uv_exe.is_file():
            return str(uv_exe)
        zpath = bin_dir / 'uv.zip'
        _download_with_progress(
            'https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip',
            zpath,
        )
        with zipfile.ZipFile(zpath) as zf:
            for member in zf.namelist():
                if member.endswith('uv.exe'):
                    uv_exe.write_bytes(zf.read(member))
                    break
        zpath.unlink(missing_ok=True)
        return str(uv_exe)

    uv_exe = bin_dir / 'uv'
    if uv_exe.is_file():
        return str(uv_exe)
    arch = 'aarch64-apple-darwin' if platform.machine().lower() in ('arm64', 'aarch64') else 'x86_64-apple-darwin'
    tpath = bin_dir / 'uv.tar.gz'
    _download_with_progress(f'https://github.com/astral-sh/uv/releases/latest/download/uv-{arch}.tar.gz', tpath)
    with tarfile.open(tpath, 'r:gz') as tf:
        for m in tf.getmembers():
            if m.name.endswith('/uv') or m.name == 'uv':
                fobj = tf.extractfile(m)
                if fobj:
                    uv_exe.write_bytes(fobj.read())
                    os.chmod(uv_exe, 0o755)
                    break
    tpath.unlink(missing_ok=True)
    return str(uv_exe)


def _patch_propainter_no_cv2(p_dir: Path):
    """Gỡ import cứng frame_utils (cv2) trong RAFT/utils/__init__.py để chạy thuần PyTorch + SciPy + PIL."""
    raft_init = p_dir / 'RAFT' / 'utils' / '__init__.py'
    if raft_init.is_file():
        raft_init.write_text(
            'from .flow_viz import flow_to_image\n'
            'try:\n'
            '    from .frame_utils import writeFlow\n'
            'except Exception:\n'
            '    writeFlow = None\n',
            encoding='utf-8',
        )


def _ensure_python_runtime_unlocked(_report) -> dict:
    AI_DIR.mkdir(parents=True, exist_ok=True)
    rt = discover_ai_python(AI_DIR)
    if not rt:
        _report('Đang khởi tạo môi trường AI Python (lần đầu sử dụng)…', 5)
        uv_bin = _ensure_uv_binary(AI_DIR)
        venv_dir = AI_DIR / 'venv'
        subprocess.run(
            [uv_bin, 'venv', '--python', '3.12', str(venv_dir)],
            check=True, capture_output=True, creationflags=NO_WINDOW,
        )
        py_exe = venv_dir / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python3')
        dev, _ = _detect_gpu_label()
        _report('Đang tải thư viện PyTorch GPU cho AI Engine…', 15)
        torch_cmd = [uv_bin, 'pip', 'install', '--python', str(py_exe), 'torch', 'torchvision']
        if os.name == 'nt' and dev == 'cuda':
            torch_cmd += ['--index-url', 'https://download.pytorch.org/whl/cu128']
        subprocess.run(torch_cmd, check=True, capture_output=True, creationflags=NO_WINDOW)
        _report('Đang cài đặt thư viện xử lý hình thái học (SciPy, Einops, Pillow)…', 40)
        subprocess.run(
            [uv_bin, 'pip', 'install', '--python', str(py_exe), 'einops', 'scipy', 'numpy', 'pillow'],
            check=True, capture_output=True, creationflags=NO_WINDOW,
        )
        invalidate_runtime_cache()
        rt = discover_ai_python(AI_DIR)
        if not rt:
            raise RuntimeError('Không khởi tạo được môi trường AI Python')
    return rt


def ensure_ai_engine(progress_cb=None) -> dict:
    """Đảm bảo cả Python AI runtime lẫn bộ trọng số ProPainter đã sẵn sàng."""
    def _report(stage: str, pct: float):
        _engine_state.update(installing=True, stage=stage, progress=round(pct, 1), error=None)
        if progress_cb:
            progress_cb(stage, pct)

    with _install_lock:
        try:
            rt = _ensure_python_runtime_unlocked(_report)

            p_dir, w_dir = propainter_paths(AI_DIR)
            if not (p_dir / 'model' / 'propainter.py').is_file():
                _report('Đang tải mã nguồn mô hình ProPainter…', 48)
                zpath = AI_DIR / 'propainter-src.zip'
                _download_with_progress(PROPAINTER_ZIP_URL, zpath)
                stage = AI_DIR / 'propainter-stage'
                shutil.rmtree(stage, ignore_errors=True)
                with zipfile.ZipFile(zpath) as zf:
                    zf.extractall(stage)
                zpath.unlink(missing_ok=True)
                inner = next(stage.glob('ProPainter*'), None)
                if not inner:
                    raise RuntimeError('Gói mã nguồn ProPainter không hợp lệ')
                shutil.rmtree(p_dir, ignore_errors=True)
                shutil.move(str(inner), str(p_dir))
                shutil.rmtree(stage, ignore_errors=True)
            _patch_propainter_no_cv2(p_dir)

            w_dir.mkdir(parents=True, exist_ok=True)
            total_w = sum(sz for _, sz in WEIGHT_FILES)
            done_prev = 0
            for name, approx_sz in WEIGHT_FILES:
                target_w = w_dir / name
                if target_w.is_file() and target_w.stat().st_size > 1_000_000:
                    done_prev += approx_sz
                    continue

                last_pct = [-1.0]

                def _on_b(done: int, total: int, _prev=done_prev, _nm=name, _lp=last_pct):
                    frac = min(1.0, (_prev + done) / max(1, total_w))
                    pct_now = 52 + 46 * frac
                    if pct_now - _lp[0] >= 0.5:
                        _lp[0] = pct_now
                        _report(f'Đang tải model AI {_nm} ({done // (1024 * 1024)} MB)…', pct_now)

                _download_with_progress(f'{WEIGHTS_BASE_URL}/{name}', target_w, on_bytes=_on_b)
                done_prev += approx_sz

            _engine_state.update(installing=False, progress=100, stage='Sẵn sàng', error=None)
            return rt
        except Exception as e:
            _engine_state.update(installing=False, error=str(e)[:400])
            raise


# ---------------------------------------------------------------- Frame & Mask Preview (có Cache)
def extract_frame_cached(video_path: Path, timestamp: float) -> Path:
    ffmpeg_bin = shutil.which('ffmpeg')
    if not ffmpeg_bin:
        raise RuntimeError('Chưa có ffmpeg để trích khung hình')
    st = video_path.stat()
    t_val = max(0.0, round(float(timestamp or 0.0), 2))
    key = hashlib.sha1(f'{video_path}|{st.st_size}|{st.st_mtime}|{t_val:.2f}'.encode()).hexdigest()
    out = CACHE_DIR / 'frames' / f'{key}.png'
    if out.is_file() and out.stat().st_size > 0:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.part.png')
    cmd = [
        ffmpeg_bin, '-hide_banner', '-loglevel', 'error',
        '-ss', f'{t_val:.2f}', '-i', str(video_path),
        '-frames:v', '1', '-y', str(tmp),
    ]
    subprocess.run(cmd, timeout=25, check=False, capture_output=True, creationflags=NO_WINDOW)
    if (not tmp.is_file() or tmp.stat().st_size == 0) and t_val > 0:
        cmd_zero = [
            ffmpeg_bin, '-hide_banner', '-loglevel', 'error',
            '-i', str(video_path), '-frames:v', '1', '-y', str(tmp),
        ]
        subprocess.run(cmd_zero, timeout=25, check=False, capture_output=True, creationflags=NO_WINDOW)
    if not tmp.is_file() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError('Không trích xuất được khung hình xem trước')
    os.replace(tmp, out)
    return out


def generate_mask_preview(video_path: Path, timestamp: float, boxes: list[dict]) -> dict:
    if not boxes:
        return {'mask_data_url': '', 'masked_pixels': 0}
    rt = discover_ai_python(AI_DIR)
    if not rt:
        rt = ensure_ai_engine()
    frame_png = extract_frame_cached(video_path, timestamp)
    boxes_norm = json.dumps(boxes, sort_keys=True)
    cache_key = hashlib.sha1(f'v198|{frame_png}|{timestamp:.2f}|{boxes_norm}'.encode()).hexdigest()
    cache_json = CACHE_DIR / 'masks' / f'{cache_key}.json'
    if cache_json.is_file():
        with contextlib.suppress(Exception):
            return json.loads(cache_json.read_text(encoding='utf-8'))

    cache_json.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        spec_file = Path(tmp) / 'spec.json'
        out_file = Path(tmp) / 'out.json'
        spec_file.write_text(json.dumps({
            'frame_path': str(frame_png),
            'video_path': str(video_path),
            'ffmpeg': shutil.which('ffmpeg') or 'ffmpeg',
            'timestamp': float(timestamp or 0.0),
            'boxes': boxes,
            'out_json': str(out_file),
        }, ensure_ascii=False), encoding='utf-8')
        cmd = [rt['python'], str(worker_script_path()), '--mode', 'preview-mask', '--spec', str(spec_file)]
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1')
        r = subprocess.run(
            cmd, capture_output=True, text=True, encoding='utf-8', errors='replace',
            env=env, timeout=60, creationflags=NO_WINDOW,
        )
        if r.returncode != 0 or not out_file.is_file():
            err = (r.stderr or r.stdout or 'Lỗi tạo Mask preview').strip()
            raise RuntimeError(err[-400:])
        data = json.loads(out_file.read_text(encoding='utf-8'))
        with contextlib.suppress(OSError):
            cache_json.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
        return data


# ---------------------------------------------------------------- Chạy Job Xóa Logo AI
def _kill_proc_tree(proc: subprocess.Popen | None):
    if not proc or proc.poll() is not None:
        return
    if os.name == 'nt':
        with contextlib.suppress(Exception):
            subprocess.run(
                ['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                capture_output=True, timeout=5, creationflags=NO_WINDOW,
            )
    with contextlib.suppress(Exception):
        proc.terminate()


def run_inpaint_job(
    job: dict,
    video_path: Path,
    boxes: list[dict],
    update_job_fn,
    preview_start: float | None = None,
    preview_duration: float | None = None,
):
    """Chạy tiến trình xóa logo ProPainter, cập nhật tiến độ trực tiếp vào hệ thống job của Studio."""
    proc = None
    try:
        if _gpu_upscale_lock.locked():
            update_job_fn(job, status='processing', stage='Đang chờ lượt GPU…')

        with _gpu_upscale_lock:
            if job.get('cancel'):
                update_job_fn(job, status='cancelled', stage=None)
                return
            update_job_fn(job, status='processing', percent=1, stage='Đang kiểm tra AI Engine (ProPainter)…')
            rt = ensure_ai_engine(
                progress_cb=lambda stg, pct: update_job_fn(job, status='processing', stage=stg, percent=min(20, pct * 0.2)),
            )
            p_dir, w_dir = propainter_paths(AI_DIR)
            is_preview = bool(preview_duration and preview_duration > 0)
            if is_preview:
                CACHE_DIR.mkdir(parents=True, exist_ok=True)
                out_path = CACHE_DIR / 'previews' / f'preview_{job["id"]}.mp4'
                out_path.parent.mkdir(parents=True, exist_ok=True)
            else:
                out_path = build_output_path(video_path)

            with tempfile.TemporaryDirectory() as tmp:
                spec_path = Path(tmp) / 'run_spec.json'
                spec_path.write_text(json.dumps({
                    'video_path': str(video_path),
                    'output_path': str(out_path),
                    'boxes': boxes,
                    'propainter_dir': str(p_dir),
                    'weights_dir': str(w_dir),
                    'ffmpeg': shutil.which('ffmpeg') or 'ffmpeg',
                    'ffprobe': shutil.which('ffprobe') or 'ffprobe',
                    'start_sec': preview_start if is_preview else None,
                    'duration_sec': preview_duration if is_preview else None,
                    'device': 'auto',
                    'fp16': True,
                }, ensure_ascii=False), encoding='utf-8')

                cmd = [rt['python'], str(worker_script_path()), '--mode', 'run-video', '--spec', str(spec_path)]
                env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace', env=env, creationflags=NO_WINDOW,
                )
                tail_lines: list[str] = []
                result_meta = None
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if job.get('cancel'):
                        _kill_proc_tree(proc)
                        update_job_fn(job, status='cancelled', stage=None)
                        return
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith('STUDIO_PROGRESS:'):
                        with contextlib.suppress(ValueError):
                            ev = json.loads(line.removeprefix('STUDIO_PROGRESS:'))
                            fields = {'status': 'processing'}
                            if ev.get('stage'):
                                fields['stage'] = ev['stage']
                            if ev.get('percent') is not None:
                                fields['percent'] = ev['percent']
                            if ev.get('result'):
                                result_meta = ev['result']
                            update_job_fn(job, **fields)
                    else:
                        tail_lines.append(line)
                        if len(tail_lines) > 25:
                            tail_lines.pop(0)
                proc.wait()

        if job.get('cancel'):
            update_job_fn(job, status='cancelled', stage=None)
            return
        if proc.returncode != 0 or not out_path.is_file():
            err_msg = '\n'.join(tail_lines[-6:]) or 'ProPainter kết thúc với lỗi không xác định'
            update_job_fn(job, status='error', error=err_msg[:500], stage=None)
            return

        done_fields = {
            'status': 'done',
            'percent': 100,
            'stage': None,
            'filepath': str(out_path),
            'inpaint_result': result_meta,
            'is_preview': is_preview,
        }
        if not is_preview:
            job.setdefault('_files', {})[uuid.uuid4().hex[:8]] = str(out_path)
        else:
            done_fields['preview_file'] = out_path.name
        update_job_fn(job, **done_fields)
    except Exception as e:
        _kill_proc_tree(proc)
        update_job_fn(job, status='cancelled' if job.get('cancel') else 'error', error=str(e)[:500], stage=None)


# ---------------------------------------------------------------- Nâng Nét AI 2K/4K + Mượt 60fps (RIFE v4.9)
def upscale_weights_dir(ai_dir: Path | None = None) -> Path:
    return (ai_dir or AI_DIR) / 'weights_upscale'


def ensure_upscale_engine(progress_cb=None) -> tuple[dict, Path]:
    """Đảm bảo Python AI runtime và bộ trọng số nhẹ (~32 MB: 2xNomosUni + RealESR-v3 + RIFE v4.9) đã sẵn sàng."""
    def _report(stage: str, pct: float):
        _engine_state.update(installing=True, stage=stage, progress=round(pct, 1), error=None)
        if progress_cb:
            progress_cb(stage, pct)

    with _install_lock:
        try:
            rt = _ensure_python_runtime_unlocked(_report)
            w_dir = upscale_weights_dir(AI_DIR)
            w_dir.mkdir(parents=True, exist_ok=True)
            total_w = sum(sz for _, sz, _ in UPSCALE_WEIGHT_FILES)
            done_prev = 0
            for name, approx_sz, urls in UPSCALE_WEIGHT_FILES:
                target_w = w_dir / name
                if target_w.is_file() and target_w.stat().st_size > 200_000:
                    done_prev += approx_sz
                    continue

                last_pct = [-1.0]

                def _on_b(done: int, total: int, _prev=done_prev, _nm=name, _lp=last_pct):
                    frac = min(1.0, (_prev + done) / max(1, total_w))
                    pct_now = 45 + 53 * frac
                    if pct_now - _lp[0] >= 0.5:
                        _lp[0] = pct_now
                        _report(f'Đang tải model nâng nét {_nm} ({done // (1024 * 1024)} MB)…', pct_now)

                last_err = None
                for url in urls:
                    try:
                        _download_with_progress(url, target_w, on_bytes=_on_b)
                        last_err = None
                        break
                    except Exception as err:
                        last_err = err
                if last_err is not None:
                    raise RuntimeError(f'Không tải được model {name}: {last_err}')
                done_prev += approx_sz

            # Bộ trọng số nhận diện khuôn mặt MTCNN (<2 MB) giúp tự động khóa công thức Người vs Video thường
            for f_name, f_min_sz, f_url in FACE_DETECT_WEIGHT_FILES:
                f_dst = w_dir / f_name
                if not (f_dst.is_file() and f_dst.stat().st_size >= f_min_sz):
                    with contextlib.suppress(Exception):
                        _download_with_progress(f_url, f_dst)

            _engine_state.update(installing=False, progress=100, stage='Sẵn sàng', error=None)
            return rt, w_dir
        except Exception as e:
            _engine_state.update(installing=False, error=str(e)[:400])
            raise


def run_upscale_job(
    job: dict,
    video_path: Path,
    preset: str,
    update_job_fn,
    target_fps: int = 60,
    profile: str = 'auto',
    output_dir: Path | None = None,
    finalize_done: bool = True,
) -> Path | None:
    """Chạy tiến trình GPU nâng nét 2K/4K + nội suy mượt 60fps, tuần tự qua khóa GPU để không bao giờ tràn VRAM."""
    proc = None
    try:
        p_raw = str(preset or '4k').lower().strip()
        is_slim = p_raw in ('slim', 'compress')
        preset_norm = 'slim' if is_slim else ('2k' if p_raw == '2k' else '4k')
        prof_norm = str(profile or 'auto').lower().strip()
        if prof_norm not in ('auto', 'human', 'general'):
            prof_norm = 'auto'
        fps_tag = '' if is_slim else (f'{int(target_fps)}fps' if target_fps and target_fps > 0 else '')

        if _gpu_upscale_lock.locked():
            update_job_fn(job, status='processing', stage='Đang chờ lượt GPU…')

        with _gpu_upscale_lock:
            if job.get('cancel'):
                update_job_fn(job, status='cancelled', stage=None)
                return None

            if is_slim:
                out_path = build_upscale_output_path(video_path, 'slim', fps_tag='', output_dir=output_dir)
                update_job_fn(job, status='processing', percent=2, stage='Đang nén nhẹ GPU Smart H.264 AQ (giữ nét & FPS gốc)…')
                res_slim = slim_video_direct(
                    video_path,
                    out_path,
                    force_slim=True,
                    progress_cb=lambda stg, pct: update_job_fn(job, status='processing', stage=stg, percent=pct),
                    cancel_check=lambda: bool(job.get('cancel')),
                )
                if res_slim.get('cancelled') or job.get('cancel'):
                    update_job_fn(job, status='cancelled', stage=None)
                    return None
                if not res_slim.get('ok') or not out_path.is_file():
                    update_job_fn(job, status='error', error='Không nén nhẹ được video bằng FFmpeg Smart H.264', stage=None)
                    return None
                job.setdefault('_files', {})[uuid.uuid4().hex[:8]] = str(out_path)
                if finalize_done:
                    update_job_fn(
                        job, status='done', percent=100, stage=None,
                        filepath=str(out_path), folder=str(out_path.parent), upscale_result=res_slim,
                    )
                else:
                    update_job_fn(job, filepath=str(out_path), upscale_result=res_slim)
                return out_path

            update_job_fn(job, status='processing', percent=1, stage=f'Đang kiểm tra AI Engine ({preset_norm.upper()} · {fps_tag})…')
            rt, w_dir = ensure_upscale_engine(
                progress_cb=lambda stg, pct: update_job_fn(job, status='processing', stage=stg, percent=min(15, pct * 0.15)),
            )
            py_bin = rt['python']
            out_path = build_upscale_output_path(video_path, preset_norm, fps_tag=fps_tag, output_dir=output_dir)

            with tempfile.TemporaryDirectory() as tmp:
                spec_path = Path(tmp) / 'upscale_spec.json'
                spec_path.write_text(json.dumps({
                    'video_path': str(video_path),
                    'output_path': str(out_path),
                    'weights_dir': str(w_dir),
                    'ffmpeg': shutil.which('ffmpeg') or 'ffmpeg',
                    'ffprobe': shutil.which('ffprobe') or 'ffprobe',
                    'preset': preset_norm,
                    'profile': prof_norm,
                    'target_fps': 0 if is_slim else int(target_fps),
                    'device': 'auto',
                    'fp16': True,
                }, ensure_ascii=False), encoding='utf-8')

                cmd = [py_bin, str(upscale_worker_script_path()), '--spec', str(spec_path)]
                env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONUNBUFFERED='1')
                proc = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding='utf-8', errors='replace', env=env, creationflags=NO_WINDOW,
                )
                tail_lines: list[str] = []
                result_meta = None
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if job.get('cancel'):
                        proc.terminate()
                        update_job_fn(job, status='cancelled', stage=None)
                        return None
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith('STUDIO_PROGRESS:'):
                        with contextlib.suppress(ValueError):
                            ev = json.loads(line.removeprefix('STUDIO_PROGRESS:'))
                            fields = {'status': 'processing'}
                            if ev.get('stage'):
                                fields['stage'] = ev['stage']
                            if ev.get('percent') is not None:
                                fields['percent'] = ev['percent']
                            if ev.get('result'):
                                result_meta = ev['result']
                            update_job_fn(job, **fields)
                    else:
                        tail_lines.append(line)
                        if len(tail_lines) > 25:
                            tail_lines.pop(0)
                proc.wait()

        if job.get('cancel'):
            update_job_fn(job, status='cancelled', stage=None)
            return None
        if proc.returncode != 0 or not out_path.is_file():
            err_msg = '\n'.join(tail_lines[-6:]) or 'Tiến trình nâng nét 2K/4K kết thúc với lỗi không xác định'
            update_job_fn(job, status='error', error=err_msg[:500], stage=None)
            return None

        job.setdefault('_files', {})[uuid.uuid4().hex[:8]] = str(out_path)
        if finalize_done:
            update_job_fn(
                job,
                status='done',
                percent=100,
                stage=None,
                filepath=str(out_path),
                folder=str(out_path.parent),
                upscale_result=result_meta,
            )
        else:
            update_job_fn(job, filepath=str(out_path), upscale_result=result_meta)
        return out_path
    except Exception as e:
        _kill_proc_tree(proc)
        update_job_fn(job, status='cancelled' if job.get('cancel') else 'error', error=str(e)[:500], stage=None)
        return None


_SLIM_ENC_CACHE: dict[str, list[str]] = {}


def _stdlib_cpu_h264_encoder(maxrate_kbps: int, cq: int = 24) -> list[str]:
    mr = f'{max(500, int(maxrate_kbps))}k'
    bs = f'{max(1000, int(maxrate_kbps) * 2)}k'
    cq_s = str(int(cq))
    return [
        '-c:v', 'libx264', '-crf', cq_s, '-maxrate', mr, '-bufsize', bs,
        '-preset', 'faster', '-profile:v', 'high', '-tag:v', 'avc1',
    ]


def _pick_stdlib_h264_encoder(ffmpeg_bin: str, maxrate_kbps: int, cq: int = 24) -> list[str]:
    mr = f'{max(500, int(maxrate_kbps))}k'
    bs = f'{max(1000, int(maxrate_kbps) * 2)}k'
    cq_s = str(int(cq))
    key = f'h264_aq_v4|{ffmpeg_bin}|{cq_s}|{mr}'
    if key in _SLIM_ENC_CACHE:
        return list(_SLIM_ENC_CACHE[key])
    candidates = [
        [
            '-c:v', 'h264_nvenc', '-preset', 'p7', '-tune', 'hq', '-multipass', 'fullres',
            '-rc', 'vbr', '-cq', cq_s, '-maxrate', mr, '-bufsize', bs,
            '-spatial-aq', '1', '-temporal-aq', '1', '-rc-lookahead', '32',
            '-bf', '2', '-g', '120', '-profile:v', 'high', '-tag:v', 'avc1',
        ],
        [
            '-c:v', 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', cq_s,
            '-maxrate', mr, '-bufsize', bs, '-spatial-aq', '1',
            '-bf', '2', '-g', '120', '-profile:v', 'high', '-tag:v', 'avc1',
        ],
        [
            '-c:v', 'h264_qsv', '-preset', 'veryslow', '-global_quality', cq_s,
            '-maxrate', mr, '-bufsize', bs, '-profile:v', 'high', '-tag:v', 'avc1',
        ],
        [
            '-c:v', 'h264_amf', '-quality', 'quality', '-rc', 'vbr_peak',
            '-qp_i', cq_s, '-qp_p', cq_s, '-maxrate', mr, '-bufsize', bs,
            '-profile:v', 'high', '-tag:v', 'avc1',
        ],
        [
            '-c:v', 'h264_videotoolbox', '-q:v', '66',
            '-maxrate', mr, '-bufsize', bs, '-profile:v', 'high', '-tag:v', 'avc1',
        ],
    ]
    for enc in candidates:
        r = subprocess.run(
            [
                ffmpeg_bin, '-hide_banner', '-loglevel', 'error',
                '-f', 'lavfi', '-i', 'color=c=black:s=256x256:r=30:d=0.3',
                '-frames:v', '8', *enc, '-pix_fmt', 'yuv420p', '-f', 'null', '-',
            ],
            capture_output=True, creationflags=NO_WINDOW,
        )
        if r.returncode == 0:
            _SLIM_ENC_CACHE[key] = enc
            return list(enc)
    # Tuyệt đối KHÔNG cache cứng libx264 vào _SLIM_ENC_CACHE: nếu GPU chỉ đang tạm đầy VRAM/phiên NVENC,
    # lượt kế tiếp khi GPU rảnh sẽ lập tức quay lại chạy 100% bằng GPU!
    return _stdlib_cpu_h264_encoder(maxrate_kbps, cq=cq)


_pick_stdlib_hevc_encoder = _pick_stdlib_h264_encoder


def build_gpu_transcode_attempts(
    ffmpeg_bin: str,
    video_path: Path,
    tmp_out: Path,
    enc_opts: list[str],
    cpu_enc_opts: list[str],
    audio_args: list[str],
    has_audio: bool,
    even_dims: bool = True,
    is_high_bitdepth: bool = False,
) -> list[dict]:
    """Xây dựng chuỗi thử nghiệm Render 100% GPU-First -> Chỉ khi GPU đầy mới lùi sang CPU:
    1) Zero-Copy GPU (NVDEC cuda -> NVENC cuda thẳng trong VRAM, giảm ~91% CPU giải mã 4K AV1/VP9/HEVC).
    2) Hybrid GPU (-hwaccel cuda/auto + bộ mã hóa phần cứng NVENC / QSV / AMF / VideoToolbox).
    3) CPU Fallback (libx264 chạy ở BELOW_NORMAL_PRIORITY_CLASS) — CHỈ kích hoạt khi GPU thật sự đầy 100%."""
    map_args = ['-map', '0:v:0', *(['-map', '0:a:0?'] if has_audio else []), '-map_metadata', '-1']
    vf_args = [] if even_dims else ['-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2']
    enc_name = enc_opts[1] if len(enc_opts) > 1 else 'libx264'

    if enc_opts == ['-c:v', 'copy']:
        return [{
            'mode': 'stream_copy',
            'encoder': 'copy',
            'low_priority': False,
            'cmd': [
                ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-nostats', '-progress', 'pipe:1',
                '-i', str(video_path), *map_args, *enc_opts, *audio_args,
                '-movflags', '+faststart', '-y', str(tmp_out),
            ],
        }]

    attempts: list[dict] = []
    if enc_name == 'h264_nvenc':
        if even_dims and not is_high_bitdepth:
            attempts.append({
                'mode': 'gpu_zero_copy',
                'encoder': 'h264_nvenc',
                'low_priority': False,
                'cmd': [
                    ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-nostats', '-progress', 'pipe:1',
                    '-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
                    '-i', str(video_path), *map_args, *enc_opts, *audio_args,
                    '-movflags', '+faststart', '-y', str(tmp_out),
                ],
            })
        attempts.append({
            'mode': 'gpu_hybrid',
            'encoder': 'h264_nvenc',
            'low_priority': False,
            'cmd': [
                ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-nostats', '-progress', 'pipe:1',
                '-hwaccel', 'cuda',
                '-i', str(video_path), *map_args, *vf_args, *enc_opts, '-pix_fmt', 'yuv420p', *audio_args,
                '-movflags', '+faststart', '-y', str(tmp_out),
            ],
        })
    elif enc_name != 'libx264':
        attempts.append({
            'mode': 'gpu_hybrid',
            'encoder': enc_name,
            'low_priority': False,
            'cmd': [
                ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-nostats', '-progress', 'pipe:1',
                '-hwaccel', 'auto',
                '-i', str(video_path), *map_args, *vf_args, *enc_opts, '-pix_fmt', 'yuv420p', *audio_args,
                '-movflags', '+faststart', '-y', str(tmp_out),
            ],
        })

    attempts.append({
        'mode': 'cpu_fallback',
        'encoder': 'libx264',
        'low_priority': True,
        'cmd': [
            ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-nostats', '-progress', 'pipe:1',
            '-i', str(video_path), *map_args, *vf_args, *cpu_enc_opts, '-pix_fmt', 'yuv420p', *audio_args,
            '-movflags', '+faststart', '-y', str(tmp_out),
        ],
    })
    return attempts


def slim_video_direct(
    video_path: Path,
    output_path: Path,
    force_slim: bool = False,
    progress_cb=None,
    cancel_check=None,
) -> dict:
    """Nén nhẹ & chuẩn hoá MP4 tương thích 100% Zalo / Windows / iPhone / Android bằng Smart H.264 Multipass AQ (avc1 + AAC-LC + faststart):
    - Tự chuyển các luồng AV1 / VP9 / HEVC / MKV / HE-AAC 24kHz / Opus sang H.264 avc1 + AAC-LC 48kHz sạch metadata.
    - Giảm ~50%+ dung lượng cho luồng bitrate phình nặng; tự bỏ qua 0s nếu file đã là H.264 + AAC-LC nhẹ chuẩn."""
    ffmpeg_bin = shutil.which('ffmpeg') or 'ffmpeg'
    ffprobe_bin = shutil.which('ffprobe') or 'ffprobe'
    orig_bytes = video_path.stat().st_size
    r = subprocess.run(
        [ffprobe_bin, '-v', 'error', '-print_format', 'json', '-show_format', '-show_streams', str(video_path)],
        capture_output=True, check=True, creationflags=NO_WINDOW,
    )
    info = json.loads((r.stdout or b'').decode('utf-8', 'replace'))
    streams = info.get('streams') or []
    v_streams = [s for s in streams if s.get('codec_type') == 'video']
    vs = v_streams[0] if v_streams else None
    if not vs:
        return {'ok': True, 'skipped': True, 'orig_bytes': orig_bytes, 'out_bytes': orig_bytes}
    ast = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    w = int(vs.get('width') or 1920)
    h = int(vs.get('height') or 1080)
    dur = max(0.05, float(vs.get('duration') or (info.get('format') or {}).get('duration') or 0.0))
    fps_str = str(vs.get('avg_frame_rate') or vs.get('r_frame_rate') or '30/1')
    fps = 30.0
    if '/' in fps_str:
        n_s, d_s = fps_str.split('/', 1)
        with contextlib.suppress(ValueError):
            if float(d_s) > 0:
                fps = float(n_s) / float(d_s)

    vcodec = (vs.get('codec_name') or '').lower()
    pix_fmt = (vs.get('pix_fmt') or '').lower()
    acodec = (ast.get('codec_name') or '').lower() if ast else ''
    aprofile = (ast.get('profile') or '').upper() if ast else ''
    asr = int(ast.get('sample_rate') or 0) if ast else 0

    is_clean_h264 = (
        vcodec == 'h264'
        and pix_fmt == 'yuv420p'
        and video_path.suffix.lower() == '.mp4'
        and len(v_streams) == 1
    )
    is_clean_aac = (
        not ast
        or (acodec == 'aac' and 'HE-AAC' not in aprofile and asr in (44100, 48000))
    )
    needs_compat_fix = not (is_clean_h264 and is_clean_aac)

    long_side = max(w, h)
    base_mbps = (
        14.0 if long_side >= 3200
        else 8.2 if long_side >= 2200
        else 4.8 if long_side >= 1600
        else 2.6 if long_side >= 1000
        else 1.5
    )
    if 48.0 <= fps <= 125.0:
        base_mbps *= 1.15

    actual_bps = int(vs.get('bit_rate') or (info.get('format') or {}).get('bit_rate') or 0)
    if actual_bps <= 0 and dur > 0.1:
        actual_bps = round(orig_bytes * 8.0 / dur)
    actual_mbps = actual_bps / 1_000_000.0

    if not force_slim and not needs_compat_fix and 0 < actual_mbps <= base_mbps * 1.15:
        return {'ok': True, 'skipped': True, 'orig_bytes': orig_bytes, 'out_bytes': orig_bytes, 'saved_pct': 0.0}

    if force_slim and actual_mbps > 0:
        cap_mbps = max(0.70, min(base_mbps, actual_mbps * 0.58))
    elif needs_compat_fix and actual_mbps > 0:
        # Giữ dung lượng tương đương bản AV1/VP9/HEVC gốc (không làm phình MB khi chuyển sang H.264 cho Zalo)
        cap_mbps = min(base_mbps, max(0.85, actual_mbps * 1.12))
    else:
        cap_mbps = base_mbps
    cq_val = 26 if cap_mbps < base_mbps * 0.65 else (25 if cap_mbps < base_mbps * 0.90 else 24)

    if not ast:
        audio_args = ['-an']
    elif is_clean_aac:
        audio_args = ['-c:a', 'copy']
    else:
        audio_args = ['-c:a', 'aac', '-profile:a', 'aac_low', '-b:a', '128k', '-ar', '48000']

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_path.with_name(f'.{output_path.stem}.{os.getpid()}.slim.mp4')
    tmp_out.unlink(missing_ok=True)

    # Nếu luồng hình ảnh đã là H.264 yuv420p sạch và bitrate đã nhẹ, chỉ cần đổi âm thanh HE-AAC/Opus -> AAC-LC (-c:v copy, 0.2s, 0% phình MB!)
    maxrate_kbps = round(cap_mbps * 1000)
    if is_clean_h264 and needs_compat_fix and not force_slim and 0 < actual_mbps <= base_mbps * 1.15:
        enc_opts = ['-c:v', 'copy']
    else:
        enc_opts = _pick_stdlib_h264_encoder(ffmpeg_bin, maxrate_kbps, cq=cq_val)
    cpu_enc_opts = _stdlib_cpu_h264_encoder(maxrate_kbps, cq=cq_val)
    attempts = build_gpu_transcode_attempts(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        tmp_out=tmp_out,
        enc_opts=enc_opts,
        cpu_enc_opts=cpu_enc_opts,
        audio_args=audio_args,
        has_audio=bool(ast),
        even_dims=(w % 2 == 0 and h % 2 == 0),
        is_high_bitdepth=('10' in pix_fmt or '12' in pix_fmt),
    )

    rc = 1
    used_encoder = enc_opts[1]
    for att_idx, att in enumerate(attempts):
        tmp_out.unlink(missing_ok=True)
        used_encoder = att['encoder']
        flags = NO_WINDOW | (BELOW_NORMAL_PRIORITY if att['low_priority'] else 0)
        if att['mode'] == 'cpu_fallback' and att_idx > 0:
            _SLIM_ENC_CACHE.clear()
            if progress_cb:
                progress_cb('GPU đang đầy 100% VRAM/phiên — tạm chuyển sang CPU cho lượt này…', 2.5)
        with subprocess.Popen(
            att['cmd'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace', creationflags=flags,
        ) as proc:
            last_t = 0.0
            assert proc.stdout is not None
            for line in proc.stdout:
                if cancel_check and cancel_check():
                    proc.terminate()
                    tmp_out.unlink(missing_ok=True)
                    return {'ok': False, 'cancelled': True}
                if progress_cb and line.startswith('out_time_us='):
                    with contextlib.suppress(ValueError):
                        us = int(line.split('=', 1)[1].strip())
                        now = time.monotonic()
                        if dur > 0 and now - last_t >= 0.25:
                            last_t = now
                            pct = min(99.0, max(2.0, (us / 1_000_000.0) / dur * 96.0 + 2.0))
                            lbl = 'GPU Zero-Copy' if att['mode'] == 'gpu_zero_copy' else used_encoder
                            progress_cb(f'Đang chuẩn hoá & nén nhẹ MP4 chuẩn Zalo ({lbl})…', pct)
            rc = proc.wait(timeout=240)
        if rc == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
            break

    if rc != 0 or not tmp_out.is_file() or tmp_out.stat().st_size == 0:
        tmp_out.unlink(missing_ok=True)
        return {'ok': False, 'skipped': True}

    new_bytes = tmp_out.stat().st_size
    if not force_slim and not needs_compat_fix and new_bytes > orig_bytes * 0.92:
        tmp_out.unlink(missing_ok=True)
        return {'ok': True, 'skipped': True, 'orig_bytes': orig_bytes, 'out_bytes': orig_bytes, 'saved_pct': 0.0}
    if force_slim and not needs_compat_fix and new_bytes >= orig_bytes and output_path.resolve() != video_path.resolve():
        shutil.copy2(video_path, tmp_out)
        new_bytes = tmp_out.stat().st_size

    os.replace(tmp_out, output_path)
    saved_pct = round(max(0.0, (1.0 - new_bytes / max(1, orig_bytes)) * 100.0), 1)
    return {
        'ok': True,
        'skipped': False,
        'output': str(output_path),
        'orig_bytes': orig_bytes,
        'out_bytes': new_bytes,
        'saved_pct': saved_pct,
        'encoder': used_encoder,
    }
