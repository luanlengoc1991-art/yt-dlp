"""yt-dlp Studio: giao diện web chạy cục bộ cho yt-dlp.

Chạy: python gui/server.py  (mở http://127.0.0.1:8765 trong trình duyệt)
"""
import contextlib
import gzip
import hashlib
import hmac
import html
import json
import mimetypes
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_CA_ENV_KEYS = ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE')


def clean_spawn_env(**extra):
    """Tạo môi trường sạch cho tiến trình mới, loại bỏ đường dẫn CA _MEI tạm đã xoá của tiến trình cũ."""
    env = dict(os.environ)
    for k in _CA_ENV_KEYS:
        v = env.get(k) or ''
        if '_MEI' in v or (v and not os.path.isfile(v)):
            env.pop(k, None)
    env.update(extra)
    return env


if (getattr(sys, 'frozen', False) and '--after-update' in sys.argv
        and os.environ.get('YTDLP_STUDIO_CLEAN') != '1'):
    # Bản cũ (<= 1.2.0) khởi động lại mà không reset môi trường PyInstaller, nên tiến trình này
    # đang dùng chung thư mục tạm của bản cũ (sẽ bị xoá khi bản cũ thoát). Chạy lại một bản sạch.
    # YTDLP_STUDIO_CLEAN đánh dấu bản đã sạch (PyInstaller tự xoá biến PYINSTALLER_RESET_ENVIRONMENT).
    _spawn_kw = (
        {'creationflags': subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == 'nt' else {'start_new_session': True}
    )
    subprocess.Popen([sys.executable, *sys.argv[1:]], close_fds=True,
                     env=clean_spawn_env(PYINSTALLER_RESET_ENVIRONMENT='1', YTDLP_STUDIO_CLEAN='1'),
                     **_spawn_kw)
    sys.exit(0)

if sys.platform == 'darwin':
    for _p in ('/opt/homebrew/bin', '/usr/local/bin'):
        if os.path.isdir(_p) and _p not in os.environ.get('PATH', '').split(os.pathsep):
            os.environ['PATH'] = _p + os.pathsep + os.environ.get('PATH', '')
    APP_DATA_DIR = Path.home() / 'Library' / 'Application Support' / 'yt-dlp-studio'
    DEFAULT_FOLDER = str(Path.home() / 'Downloads' / 'yt-dlp')
else:
    APP_DATA_DIR = Path(os.environ.get('LOCALAPPDATA') or Path.home()) / 'yt-dlp-studio'
    # Máy nào có ổ D thì lưu ở D, không thì vào thư mục Downloads của người dùng
    DEFAULT_FOLDER = r'D:\Downloads\yt-dlp' if os.path.isdir('D:\\') else str(Path.home() / 'Downloads' / 'yt-dlp')


def configure_ca_bundle(source_ca=None):
    """Sao chép cacert.pem ra thư mục cố định ngoài _MEI và ghi đè cả 3 biến SSL/CURL trước khi nạp yt_dlp."""
    for k in _CA_ENV_KEYS:
        v = os.environ.get(k) or ''
        if '_MEI' in v or (v and not os.path.isfile(v)):
            os.environ.pop(k, None)
    src = source_ca
    if not src:
        with contextlib.suppress(Exception):
            import certifi
            src = certifi.where()
    if not src or not os.path.isfile(src):
        return None
    ca_target = Path(src)
    with contextlib.suppress(OSError):
        persist_dir = APP_DATA_DIR
        if os.name == 'nt':
            try:
                str(persist_dir).encode('ascii')
            except UnicodeEncodeError:
                persist_dir = Path(os.environ.get('PROGRAMDATA') or r'C:\Users\Public') / 'yt-dlp-studio'
        persist_dir.mkdir(parents=True, exist_ok=True)
        persist_ca = persist_dir / 'cacert.pem'
        src_size = os.path.getsize(src)
        if not persist_ca.is_file() or persist_ca.stat().st_size != src_size:
            tmp_ca = persist_dir / f'cacert.{os.getpid()}.tmp'
            shutil.copyfile(src, tmp_ca)
            os.replace(tmp_ca, persist_ca)
        ca_target = persist_ca
    resolved = str(ca_target)
    for k in _CA_ENV_KEYS:
        os.environ[k] = resolved
    return resolved


configure_ca_bundle()

if getattr(sys, 'frozen', False):
    BASE_DIR = Path(sys._MEIPASS) / 'gui'
else:
    BASE_DIR = Path(__file__).resolve().parent
    sys.path.insert(0, str(BASE_DIR.parent))
    sys.path.insert(0, str(BASE_DIR))

import yt_dlp  # noqa: E402
from yt_dlp.utils import DownloadCancelled  # noqa: E402
from yt_dlp.version import __version__ as YTDLP_VERSION  # noqa: E402

import inpaint  # noqa: E402
import manager  # noqa: E402
from studio_version import FALLBACK_UPDATE_URL, STUDIO_VERSION, UPDATE_URL  # noqa: E402

BOOT_TIME = time.monotonic()
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
PORT = int(os.environ.get('YTDLP_STUDIO_PORT') or 8765)  # đổi cổng chỉ để chạy thử
# Bộ công cụ đi kèm (ffmpeg, ffprobe, deno): máy nào chưa có thì app tự tải về một lần
TOOLS_DIR = APP_DATA_DIR / 'tools'
TOOLS_URL = 'https://github.com/luanlengoc1991-art/yt-dlp/releases/download/studio-tools-v1/studio-tools-win64.zip'
TOOLS_SHA256 = '400d1c1b538b8f0d9d3ff096bcd0022b59e53b10e22d98cecaee6db4f79cf8a7'
TOOLS_SIZE = 120366298
MAC_TOOLS_BASE = 'https://github.com/luanlengoc1991-art/yt-dlp/releases/download/studio-tools-v1'
_FF_NAME = 'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'


def _mac_bin_usable(bin_path, arg='-version'):
    if not bin_path.is_file():
        return False
    if sys.platform != 'darwin':
        return True
    try:
        return subprocess.run(
            [str(bin_path), arg],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
        ).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


for _td in (
    Path(sys.executable).resolve().parent.parent / 'Resources' / 'tools',
    Path(getattr(sys, '_MEIPASS', BASE_DIR.parent)) / 'tools',
    TOOLS_DIR,
):
    if _mac_bin_usable(_td / _FF_NAME) and str(_td) not in os.environ.get('PATH', '').split(os.pathsep):
        os.environ['PATH'] = str(_td) + os.pathsep + os.environ.get('PATH', '')


def patch_vimeo_extractor():
    """Vimeo chặn API web khi chưa đăng nhập; tự chuyển sang trình phát nhúng player.vimeo.com."""
    with contextlib.suppress(Exception):
        from yt_dlp.extractor.vimeo import VimeoIE
        from yt_dlp.utils import ExtractorError, merge_dicts, parse_iso8601

        orig_extract_api = VimeoIE._extract_from_api

        def _extract_from_api_fallback(self, video_id, unlisted_hash=None):
            try:
                return orig_extract_api(self, video_id, unlisted_hash)
            except ExtractorError as err:
                if 'only works when logged-in' not in str(err):
                    raise
                ref = f'https://vimeo.com/{video_id}/{unlisted_hash}' if unlisted_hash else f'https://vimeo.com/{video_id}'
                oembed = self._download_json(
                    'https://vimeo.com/api/oembed.json', video_id,
                    note='Downloading Vimeo oEmbed metadata', fatal=False,
                    query={'url': ref}, impersonate=True) or {}
                iframe_html = html.unescape(oembed.get('html') or '')
                m = re.search(r'https://player\.vimeo\.com/video/\d+(?:\?[^"\'\s<>]+)?', iframe_html)
                if m:
                    player_url = m.group(0)
                elif unlisted_hash:
                    player_url = f'https://player.vimeo.com/video/{video_id}?h={unlisted_hash}'
                else:
                    player_url = f'https://player.vimeo.com/video/{video_id}'
                headers = merge_dicts(self.get_param('http_headers') or {}, {'Referer': 'https://vimeo.com/'})
                res = self._download_webpage_handle(
                    player_url, video_id, 'Downloading Vimeo player webpage',
                    headers=headers, impersonate=True, fatal=False)
                if not res:
                    raise
                webpage, urlh = res
                config = self._search_json(r'\b(?:playerC|c)onfig\s*=', webpage, 'info section', video_id, default=None)
                if not config:
                    config = self._search_json(
                        r'<script[^>]+id=["\']player-config["\'][^>]*>', webpage,
                        'player config', video_id, default=None)
                if not config:
                    m_h = re.search(r'https://player\.vimeo\.com/video/\d+\?h=[\da-f]+', webpage)
                    if m_h and m_h.group(0) != player_url:
                        res2 = self._download_webpage_handle(
                            m_h.group(0), video_id, 'Downloading Vimeo player webpage (hash)',
                            headers=headers, impersonate=True, fatal=False)
                        if res2:
                            webpage, urlh = res2
                            config = self._search_json(
                                r'\b(?:playerC|c)onfig\s*=', webpage, 'info section', video_id, default=None)
                if not config:
                    raise
                if config.get('view') == 4:
                    config = self._verify_player_video_password(urlh.url, video_id, headers)
                info = self._parse_config(config, video_id)
                if not info.get('description') and oembed.get('description'):
                    info['description'] = oembed['description']
                if not info.get('uploader') and oembed.get('author_name'):
                    info['uploader'] = oembed['author_name']
                if not info.get('uploader_url') and oembed.get('author_url'):
                    info['uploader_url'] = oembed['author_url']
                if not info.get('timestamp') and oembed.get('upload_date'):
                    info['timestamp'] = parse_iso8601(oembed['upload_date'], ' ')
                info['webpage_url'] = ref
                return info

        VimeoIE._extract_from_api = _extract_from_api_fallback


patch_vimeo_extractor()


def detect_tools():
    global HAS_FFMPEG, JS_RUNTIMES
    ff = shutil.which('ffmpeg')
    fp = shutil.which('ffprobe')
    HAS_FFMPEG = bool(ff and fp and _mac_bin_usable(Path(ff)) and _mac_bin_usable(Path(fp)))
    runtimes = {}
    for name in ('deno', 'node', 'bun'):
        rt = shutil.which(name)
        if rt and _mac_bin_usable(Path(rt), '--version'):
            runtimes[name] = {}
    JS_RUNTIMES = runtimes or {'deno': {}}


HAS_FFMPEG = False
JS_RUNTIMES = {'deno': {}}
detect_tools()
_deno_bin = shutil.which('deno')
tools = {
    'status': 'ready' if HAS_FFMPEG and _deno_bin and _mac_bin_usable(Path(_deno_bin), '--version') else 'idle',
    'progress': 0,
    'error': None,
}
tools_ready = threading.Event()
if tools['status'] == 'ready':
    tools_ready.set()


def ensure_macos_tools():
    """Tải ffmpeg + ffprobe + deno cho macOS (Apple Silicon / Intel) lần đầu mở app."""
    import zipfile
    is_arm = platform.machine().lower() in ('arm64', 'aarch64')
    zip_name = 'studio-tools-macos-arm64.zip' if is_arm else 'studio-tools-macos-x64.zip'
    ff_arch = 'darwin-arm64' if is_arm else 'darwin-x64'
    deno_arch = 'aarch64-apple-darwin' if is_arm else 'x86_64-apple-darwin'
    for attempt in range(3):
        tmp = TOOLS_DIR.with_name('tools-macos.zip')
        staging = TOOLS_DIR.with_name('tools-new')
        try:
            tools.update(status='downloading', progress=5, error=None)
            TOOLS_DIR.parent.mkdir(parents=True, exist_ok=True)
            shutil.rmtree(staging, ignore_errors=True)
            staging.mkdir(parents=True, exist_ok=True)
            try:
                req = urllib.request.Request(
                    f'{MAC_TOOLS_BASE}/{zip_name}',
                    headers={'User-Agent': f'yt-dlp-studio/{STUDIO_VERSION}'})
                with urllib.request.urlopen(req, timeout=90) as resp, open(tmp, 'wb') as out:
                    total = int(resp.headers.get('Content-Length') or 65_000_000)
                    done = 0
                    while chunk := resp.read(1 << 16):
                        out.write(chunk)
                        done += len(chunk)
                        tools['progress'] = min(95, max(5, done * 95 // max(1, total)))
                with zipfile.ZipFile(tmp) as zf:
                    zf.extractall(staging)
                tmp.unlink(missing_ok=True)
            except Exception:
                tmp.unlink(missing_ok=True)
                for idx, name in enumerate(('ffmpeg', 'ffprobe')):
                    url = f'https://github.com/eugeneware/ffmpeg-static/releases/latest/download/{name}-{ff_arch}.gz'
                    req = urllib.request.Request(url, headers={'User-Agent': f'yt-dlp-studio/{STUDIO_VERSION}'})
                    with urllib.request.urlopen(req, timeout=90) as r, gzip.GzipFile(fileobj=r) as gz, open(staging / name, 'wb') as out:
                        shutil.copyfileobj(gz, out)
                    tools['progress'] = 35 * (idx + 1)
                durl = f'https://github.com/denoland/deno/releases/latest/download/deno-{deno_arch}.zip'
                req = urllib.request.Request(durl, headers={'User-Agent': f'yt-dlp-studio/{STUDIO_VERSION}'})
                with urllib.request.urlopen(req, timeout=90) as r, open(tmp, 'wb') as out:
                    shutil.copyfileobj(r, out)
                with zipfile.ZipFile(tmp) as zf:
                    zf.extract('deno', staging)
                tmp.unlink(missing_ok=True)
                tools['progress'] = 95
            for b in ('ffmpeg', 'ffprobe', 'deno'):
                bp = staging / b
                if bp.is_file():
                    os.chmod(bp, 0o755)
            with contextlib.suppress(OSError):
                subprocess.run(['xattr', '-cr', str(staging)], capture_output=True, timeout=10)
            shutil.rmtree(TOOLS_DIR, ignore_errors=True)
            staging.rename(TOOLS_DIR)
            if str(TOOLS_DIR) not in os.environ.get('PATH', '').split(os.pathsep):
                os.environ['PATH'] = str(TOOLS_DIR) + os.pathsep + os.environ.get('PATH', '')
            detect_tools()
            tools.update(status='ready', progress=100, error=None)
            break
        except Exception as e:
            tools.update(status='error', error=str(e))
            tmp.unlink(missing_ok=True)
            shutil.rmtree(staging, ignore_errors=True)
            time.sleep(5 * (attempt + 1))
    tools_ready.set()


def ensure_tools():
    """Tải ffmpeg + deno về TOOLS_DIR nếu máy chưa có, kiểm sha256 rồi giải nén."""
    if tools_ready.is_set():
        return
    if sys.platform == 'darwin':
        ensure_macos_tools()
        return
    if sys.platform != 'win32':
        tools['status'] = 'ready'
        tools_ready.set()
        return
    import zipfile
    tmp = TOOLS_DIR.with_name('tools-download.zip')
    for attempt in range(3):
        try:
            tools.update(status='downloading', progress=0, error=None)
            TOOLS_DIR.parent.mkdir(parents=True, exist_ok=True)
            req = urllib.request.Request(TOOLS_URL, headers={'User-Agent': f'yt-dlp-studio/{STUDIO_VERSION}'})
            digest = hashlib.sha256()
            done = 0
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, 'wb') as out:
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    tools['progress'] = min(99, done * 100 // TOOLS_SIZE)
            if digest.hexdigest() != TOOLS_SHA256:
                raise ValueError('File tải về bị lỗi (sai sha256)')
            staging = TOOLS_DIR.with_name('tools-new')
            shutil.rmtree(staging, ignore_errors=True)
            with zipfile.ZipFile(tmp) as zf:
                zf.extractall(staging)
            shutil.rmtree(TOOLS_DIR, ignore_errors=True)
            staging.rename(TOOLS_DIR)
            tmp.unlink(missing_ok=True)
            if str(TOOLS_DIR) not in os.environ.get('PATH', '').split(os.pathsep):
                os.environ['PATH'] = str(TOOLS_DIR) + os.pathsep + os.environ.get('PATH', '')
            detect_tools()
            tools.update(status='ready', progress=100)
            break
        except Exception as e:
            tools.update(status='error', error=str(e))
            tmp.unlink(missing_ok=True)
            time.sleep(5 * (attempt + 1))
    tools_ready.set()


QUALITIES = {'best', '2160', '1440', '1080', '720', '480', '360'}
AUDIO_FORMATS = {'mp3', 'm4a', 'best'}
COOKIE_BROWSERS = {'chrome', 'edge', 'firefox', 'brave', 'opera', 'vivaldi', 'safari'}

# ---------------------------------------------------------------- Cấu hình truy cập từ xa
# studio-config.json nằm cạnh file exe (Windows) hoặc Application Support (macOS).
if sys.platform == 'darwin' and getattr(sys, 'frozen', False):
    CONFIG_PATH = APP_DATA_DIR / 'studio-config.json'
else:
    CONFIG_PATH = (Path(sys.executable).parent if getattr(sys, 'frozen', False) else BASE_DIR.parent) / 'studio-config.json'
THUMB_DIR = CONFIG_PATH.parent / 'cache' / 'thumbs'


def load_config():
    try:
        return json.loads(CONFIG_PATH.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def save_config(cfg):
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')


def hash_password(password, salt):
    return hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), 200_000).hex()


def set_password(password):
    cfg = load_config()
    cfg['salt'] = os.urandom(16).hex()
    cfg['password_hash'] = hash_password(password, cfg['salt'])
    cfg['secret'] = os.urandom(32).hex()  # đổi mật khẩu = đăng xuất mọi thiết bị
    save_config(cfg)


config = load_config()
REMOTE_HOST = (config.get('remote_hostname') or '').lower()
AUTH_COOKIE = 'studio_auth'
# Những thao tác chỉ làm được ngay trên máy tính, không làm được qua web
LOCAL_ONLY = {'/api/open', '/api/library/reveal', '/api/settings', '/api/settings/password',
              '/api/settings/autostart', '/api/quit', '/api/update/restart', '/api/pick-folder',
              '/api/pick-videos', '/api/upscale/local'}
MAX_CONCURRENT_LIMIT = 50  # số video tải cùng lúc tối đa
MAX_LINKS = 500  # số link tối đa mỗi lần dán
login_failures = []


def auth_token():
    return hmac.new(bytes.fromhex(config['secret']), b'studio-auth', 'sha256').hexdigest()


jobs = {}
jobs_lock = threading.Lock()
# Số cửa sổ giao diện đang mở (đếm qua kết nối /api/alive)
clients = {'count': 0, 'seen': False}


class QuietLogger:
    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        pass

    def error(self, msg):
        pass


class JobLogger(QuietLogger):
    """Im lặng như QuietLogger nhưng ghi lại lỗi từng mục để báo rõ khi playlist có mục hỏng."""

    def __init__(self, job):
        self.job = job

    def error(self, msg):
        msg = str(msg).replace('\x1b[0;31m', '').replace('\x1b[0m', '').removeprefix('ERROR: ').strip()
        with jobs_lock:
            errs = self.job.setdefault('_errors', [])
            if len(errs) < 200:
                errs.append(msg[:300])


if os.name == 'nt':
    # Windows: antivirus / Explorer tạo thumbnail / trình phát đang mở file sẽ khoá file vài trăm ms
    # ngay sau khi ffmpeg ghi xong → os.replace(.temp.mp4 → .mp4) báo [WinError 5] Access is denied
    # hoặc [WinError 32]. Thử lại có giãn cách thay vì làm hỏng cả lượt tải.
    _os_replace_orig = os.replace

    def _os_replace_retry(src, dst, *args, **kwargs):
        delay = 0.2
        for attempt in range(8):
            try:
                return _os_replace_orig(src, dst, *args, **kwargs)
            except PermissionError as e:
                if attempt == 7 or getattr(e, 'winerror', None) not in (5, 32, 33):
                    raise
                time.sleep(delay)
                delay = min(delay * 1.7, 2.0)
        return None

    os.replace = _os_replace_retry


def pick_thumbnail(info):
    if info.get('thumbnail'):
        return info['thumbnail']
    thumbs = [t for t in info.get('thumbnails') or [] if t.get('url')]
    return thumbs[-1]['url'] if thumbs else None


def summarize_info(info):
    if info.get('_type') == 'playlist' or 'entries' in info:
        entries = []
        for e in info.get('entries') or []:
            if not e:
                continue
            entries.append({
                'title': e.get('title') or e.get('id'),
                'duration': e.get('duration'),
                'thumbnail': pick_thumbnail(e),
            })
        return {
            'kind': 'playlist',
            'title': info.get('title') or 'Playlist',
            'uploader': info.get('uploader') or info.get('channel'),
            'thumbnail': pick_thumbnail(info) or next((e['thumbnail'] for e in entries if e['thumbnail']), None),
            'count': info.get('playlist_count') or len(entries),
            'entries': entries[:200],
            'extractor': info.get('extractor_key'),
        }

    heights = set()
    audio_size = 0
    sizes = {}
    for f in info.get('formats') or []:
        size = f.get('filesize') or f.get('filesize_approx') or 0
        if f.get('vcodec') not in (None, 'none') and f.get('height'):
            heights.add(f['height'])
            sizes[f['height']] = max(sizes.get(f['height'], 0), size)
        elif f.get('acodec') not in (None, 'none') and f.get('vcodec') in (None, 'none'):
            audio_size = max(audio_size, size)
    return {
        'kind': 'video',
        'title': info.get('title'),
        'uploader': info.get('uploader') or info.get('channel'),
        'thumbnail': pick_thumbnail(info),
        'duration': info.get('duration'),
        'view_count': info.get('view_count'),
        'upload_date': info.get('upload_date'),
        'extractor': info.get('extractor_key'),
        'is_live': info.get('is_live'),
        'heights': sorted(heights, reverse=True),
        'sizes': {str(h): s for h, s in sizes.items()},
        'audio_size': audio_size,
        'subtitles': sorted((info.get('subtitles') or {}).keys())[:40],
    }


def extract(url, cookies_browser=None):
    if not tools_ready.is_set() and tools.get('status') in ('idle', 'downloading'):
        tools_ready.wait(timeout=90)
    opts = {
        'quiet': True,
        'no_warnings': True,
        'logger': QuietLogger(),
        'extract_flat': 'in_playlist',
        'js_runtimes': JS_RUNTIMES,
        'skip_download': True,
    }
    if cookies_browser in COOKIE_BROWSERS:
        opts['cookiesfrombrowser'] = (cookies_browser,)
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False)
    return summarize_info(ydl.sanitize_info(info))


def build_opts(job, options):
    mode = options.get('mode', 'video')
    quality = str(options.get('quality', 'best'))
    if quality not in QUALITIES:
        quality = 'best'
    audio_format = options.get('audio_format', 'mp3')
    if audio_format not in AUDIO_FORMATS:
        audio_format = 'mp3'
    folder = options.get('folder') or download_folder()
    os.makedirs(folder, exist_ok=True)

    postprocessors = []
    opts = {
        'quiet': True,
        'no_warnings': True,
        'logger': QuietLogger(),
        'paths': {'home': folder},
        'outtmpl': '%(title).72B [%(id).16B].%(ext)s',
        'noplaylist': not options.get('playlist', True),
        'windowsfilenames': True,
        'progress_hooks': [lambda d: on_progress(job, d)],
        'postprocessor_hooks': [lambda d: on_postprocess(job, d)],
        'concurrent_fragment_downloads': 4,
        'js_runtimes': JS_RUNTIMES,
        # Giữ ngày sửa file = lúc tải về (mặc định yt-dlp đặt theo ngày đăng video)
        'updatetime': False,
    }
    if options.get('playlist', True):
        # Video trong playlist được gom vào thư mục mang tên playlist, có số thứ tự.
        # Dấu "/" phải nằm NGOÀI trường thay thế: nằm trong thì windowsfilenames đổi thành "⧸"
        # → không tạo được thư mục, ra tên file kiểu "kelssie3⧸008 - ..." (lỗi WinError 5 khi đổi tên).
        # Video lẻ (không có playlist_title) rơi về "." = thư mục tải gốc.
        opts['outtmpl'] = '%(playlist_title&{:.48s}|.)s/%(playlist_index&{:03d} - |)s%(title).64B [%(id)s].%(ext)s'
        items = (options.get('playlist_items') or '').strip()
        if items:
            opts['playlist_items'] = items
        # Một mục lỗi (video bị chặn/xoá, mạng chập chờn) không được làm hỏng cả playlist hàng trăm video;
        # nghỉ ngắn giữa các video để TikTok/Facebook không chặn IP vì tải dồn dập.
        opts['ignoreerrors'] = 'only_download'
        # Bấm "Thử lại" chỉ tải các mục còn thiếu (file đã đổi tên gọn nên yt-dlp không tự nhận ra)
        arch_dir = CONFIG_PATH.parent / 'cache' / 'archives'
        with contextlib.suppress(OSError):
            arch_dir.mkdir(parents=True, exist_ok=True)
            key = hashlib.sha1(f'{job.get("url")}|{folder}|{mode}'.encode()).hexdigest()[:16]
            opts['download_archive'] = str(arch_dir / f'{key}.txt')
        opts['sleep_interval'] = 1
        opts['max_sleep_interval'] = 3
    # Tự thử lại khi mạng chập chờn / máy chủ trả trang chống bot tạm thời
    opts['retries'] = 10
    opts['fragment_retries'] = 10
    opts['extractor_retries'] = 3
    opts['socket_timeout'] = 30
    opts['logger'] = JobLogger(job)

    if mode == 'audio':
        if audio_format == 'm4a':
            opts['format'] = 'ba[ext=m4a]/ba/b'
        else:
            opts['format'] = 'ba/b'
        if HAS_FFMPEG and audio_format in ('mp3', 'm4a'):
            postprocessors.append({
                'key': 'FFmpegExtractAudio',
                'preferredcodec': audio_format,
                'preferredquality': '0' if audio_format == 'mp3' else None,
            })
    else:
        limit = '' if quality == 'best' else f'[height<={quality}]'
        if HAS_FFMPEG:
            opts['format'] = f'bv*{limit}+ba/b{limit}/bv*+ba/b'
            opts['merge_output_format'] = 'mp4/mkv'
            # Ưu tiên giữ độ phân giải & FPS cao nhất, kế đến H.264 + AAC để mở ngay 100% trên Zalo/Windows/iPhone;
            # nếu nền tảng chỉ có AV1/VP9 cho 1080p/2K/4K, bước auto-slim ngay sau tải sẽ tự chuyển sang Smart H.264 AQ nhẹ.
            opts['format_sort'] = ['res', 'fps', 'vcodec:h264', 'acodec:aac']
        else:
            opts['format'] = f'b{limit}/b'

    if options.get('subtitles'):
        opts['writesubtitles'] = True
        opts['subtitleslangs'] = ['vi.*', 'en.*']
        if HAS_FFMPEG and mode != 'audio':
            postprocessors.append({'key': 'FFmpegEmbedSubtitle', 'already_have_subtitle': False})

    if options.get('metadata') and HAS_FFMPEG:
        postprocessors.append({'key': 'FFmpegMetadata', 'add_metadata': True, 'add_chapters': True})
        if options.get('thumbnail'):
            opts['writethumbnail'] = True
            postprocessors.append({'key': 'FFmpegThumbnailsConvertor', 'format': 'jpg', 'when': 'before_dl'})
            postprocessors.append({'key': 'EmbedThumbnail', 'already_have_thumbnail': False})

    browser = options.get('cookies_browser')
    if browser in COOKIE_BROWSERS:
        opts['cookiesfrombrowser'] = (browser,)

    opts['postprocessors'] = postprocessors
    return opts, folder


def update_job(job, **fields):
    with jobs_lock:
        job.update(fields)
        job['updated'] = time.time()


def on_progress(job, d):
    if job['cancel']:
        raise DownloadCancelled('Đã huỷ')
    info = d.get('info_dict') or {}
    fields = {
        'current_title': info.get('title') or job.get('current_title'),
        'playlist_index': info.get('playlist_index'),
        'playlist_count': info.get('n_entries') or info.get('playlist_count'),
    }
    if not job.get('thumbnail'):
        fields['thumbnail'] = pick_thumbnail(info)
    if not job.get('title') or job['title'] == job['url']:
        fields['title'] = info.get('playlist_title') or info.get('title') or job['title']
    if d['status'] == 'downloading':
        total = d.get('total_bytes') or d.get('total_bytes_estimate') or 0
        done = d.get('downloaded_bytes') or 0
        if total:
            percent = done / total * 100
        elif d.get('fragment_count'):
            percent = (d.get('fragment_index') or 0) / d['fragment_count'] * 100
        else:
            percent = None
        fields.update(status='downloading', percent=percent, speed=d.get('speed'),
                      eta=d.get('eta'), downloaded=done, total=total)
    elif d['status'] == 'finished':
        fn = d.get('filename')
        if fn and os.path.isfile(fn) and Path(fn).suffix.lower() in (manager.VIDEO_EXTS | manager.AUDIO_EXTS):
            key = info.get('id') or fn
            with jobs_lock:
                job.setdefault('_files', {}).setdefault(key, fn)
                if info.get('title'):
                    job.setdefault('_titles', {})[key] = info['title']
            if not job.get('filepath'):
                fields['filepath'] = fn
        fields.update(status='processing', percent=100, speed=None, eta=None)
    update_job(job, **fields)


def on_postprocess(job, d):
    if d['status'] == 'started':
        names = {
            'Merger': 'Đang ghép video + âm thanh',
            'FFmpegMerger': 'Đang ghép video + âm thanh',
            'FFmpegExtractAudio': 'Đang chuyển sang âm thanh',
            'FFmpegEmbedSubtitle': 'Đang nhúng phụ đề',
            'FFmpegMetadata': 'Đang ghi thông tin',
            'EmbedThumbnail': 'Đang nhúng ảnh bìa',
        }
        update_job(job, status='processing', stage=names.get(d.get('postprocessor'), 'Đang xử lý'))
    elif d['status'] == 'finished':
        info = d.get('info_dict') or {}
        path = info.get('filepath')
        if path:
            key = info.get('id') or path
            # Mỗi video giữ đường dẫn cuối cùng (sau khi ghép/chuyển đổi) để "Lưu về thiết bị"
            with jobs_lock:
                job.setdefault('_files', {})[key] = path
                if info.get('title'):
                    job.setdefault('_titles', {})[key] = info['title']
            update_job(job, filepath=path)


def download_folder():
    return config.get('download_folder') or DEFAULT_FOLDER


def max_concurrent():
    try:
        return max(1, min(MAX_CONCURRENT_LIMIT, int(config.get('max_concurrent') or 2)))
    except (TypeError, ValueError):
        return 2


# Hàng chờ: chỉ cho tối đa max_concurrent() video tải cùng lúc, các video khác chờ lượt
queue_cond = threading.Condition()
running = {'count': 0}


def wait_for_slot(job):
    with queue_cond:
        while running['count'] >= max_concurrent():
            if job['cancel']:
                return False
            queue_cond.wait(1)
        running['count'] += 1
        return True


def release_slot():
    with queue_cond:
        running['count'] -= 1
        queue_cond.notify_all()


def run_job(job, options):
    if not tools_ready.is_set():
        update_job(job, status='starting')
        tools_ready.wait(timeout=1800)
    if not wait_for_slot(job):
        update_job(job, status='cancelled')
        return
    auto_up = str((options or {}).get('auto_upscale') or '').lower().strip()
    want_auto_up = auto_up in ('2k', '4k', 'slim') and (options or {}).get('mode', 'video') != 'audio'
    want_auto_slim = (
        not want_auto_up
        and HAS_FFMPEG
        and (options or {}).get('mode', 'video') != 'audio'
        and bool((options or {}).get('auto_slim', True))
    )
    dl_ok = False
    try:
        dl_ok = _run_job(job, options, defer_done=(want_auto_up or want_auto_slim))
    finally:
        release_slot()
    if dl_ok and want_auto_up:
        _run_auto_upscale_after_download(job, options, auto_up)
    elif dl_ok and want_auto_slim:
        _run_auto_slim_after_download(job)


def normalize_downloaded_job_files(job):
    """Đổi tên mọi file vừa tải xong thành tên ngắn gọn, không emoji/fullwidth, không thống kê view/reaction,
    để gửi Zalo / Messenger / mở trên Windows & điện thoại không bao giờ lỗi đường dẫn."""
    with jobs_lock:
        file_map = dict(job.get('_files') or {})
        title_map = dict(job.get('_titles') or {})
        cur_fp = job.get('filepath')
        job_title = job.get('title')
    entries = list(file_map.items()) if file_map else ([(None, cur_fp)] if cur_fp else [])
    if not entries:
        return

    single = len(entries) == 1
    last_clean_title = None
    for key, fp in entries:
        if not fp or not os.path.isfile(fp):
            continue
        src = Path(fp)
        ext = src.suffix.lower()
        m_idx = re.match(r'^(\d{2,4}\s*-\s*)', src.stem)
        idx_prefix = m_idx.group(1) if m_idx else ''
        raw_title = (
            title_map.get(key)
            or (job.get('current_title') if single else None)
            or (job_title if single and job_title and job_title != job.get('url') else None)
            or src.stem[len(idx_prefix):]
        )
        clean_body = manager.sanitize_video_stem(raw_title, max_chars=48)
        clean_stem = f'{idx_prefix}{clean_body}'
        dst = src.with_name(f'{clean_stem}{ext}')
        if dst.resolve() != src.resolve():
            n = 2
            while dst.exists() and dst.resolve() != src.resolve():
                dst = src.with_name(f'{clean_stem} ({n}){ext}')
                n += 1
            with contextlib.suppress(OSError):
                os.replace(src, dst)
                src = dst
        new_str = str(src)
        with jobs_lock:
            if key is not None and '_files' in job:
                job['_files'][key] = new_str
            if job.get('filepath') == fp or single:
                job['filepath'] = new_str
        last_clean_title = clean_body

    if single and last_clean_title:
        update_job(job, title=last_clean_title)


def _archive_files_path(opts):
    arch = opts.get('download_archive')
    return Path(arch + '.files.json') if arch else None


def _remember_archive_files(opts, job):
    """Ghi lại file cuối cùng của từng video đã tải, để lần sau dán lại link (bị archive bỏ qua) vẫn tìm ra file."""
    fp = _archive_files_path(opts)
    if not fp:
        return
    with jobs_lock:
        files = dict(job.get('_files') or {})
    if not files:
        return
    try:
        known = json.loads(fp.read_text(encoding='utf-8')) if fp.exists() else {}
    except (OSError, ValueError):
        known = {}
    known.update({str(k): v for k, v in files.items()})
    with contextlib.suppress(OSError):
        fp.write_text(json.dumps(known, ensure_ascii=False), encoding='utf-8')


def _reuse_archived_files(opts, job):
    """yt-dlp bỏ qua video đã có trong archive nên mục hiện "Hoàn tất" mà không có file (mất nút Xóa logo AI, nâng nét...).
    File còn trên máy thì gắn lại vào mục; video nào không tìm ra file thì xoá khỏi archive để tải lại.
    Trả True nếu có video cần tải lại."""
    arch = opts.get('download_archive')
    if not arch or not os.path.isfile(arch):
        return False
    fp = _archive_files_path(opts)
    try:
        known = json.loads(fp.read_text(encoding='utf-8')) if fp and fp.exists() else {}
    except (OSError, ValueError):
        known = {}
    try:
        lines = Path(arch).read_text(encoding='utf-8').splitlines()
    except OSError:
        return False
    lines = [line for line in lines if line.strip()]
    keep, alive, dropped = [], {}, False
    for line in lines:
        vid = line.split(' ', 1)[1].strip() if ' ' in line else line.strip()
        path = known.get(vid)
        if path and os.path.isfile(path):
            keep.append(line)
            alive[vid] = path
        elif path or len(lines) == 1:
            # File đã bị xoá, hoặc video đơn tải từ bản cũ chưa ghi lại file: tải lại.
            dropped = True
        else:
            # Playlist tải từ bản cũ: không biết file nằm đâu, giữ nguyên để không tải lại cả danh sách.
            keep.append(line)
    if alive:
        with jobs_lock:
            job['_files'] = dict(alive)
            if not job.get('filepath'):
                job['filepath'] = next(iter(alive.values()))
    if dropped:
        with contextlib.suppress(OSError):
            Path(arch).write_text(''.join(l + '\n' for l in keep), encoding='utf-8')
    return dropped


def _run_job(job, options, defer_done=False):
    try:
        opts, folder = build_opts(job, options)
        update_job(job, folder=folder, status='starting')
        with yt_dlp.YoutubeDL(opts) as ydl:
            code = ydl.download([job['url']])
        with jobs_lock:
            nothing = not job.get('_files') and not job.get('_errors')
        if not code and nothing and not job['cancel'] and _reuse_archived_files(opts, job):
            with yt_dlp.YoutubeDL(opts) as ydl:
                code = ydl.download([job['url']])
        if job['cancel']:
            update_job(job, status='cancelled', speed=None, eta=None)
            return False
        with jobs_lock:
            errs = list(job.get('_errors') or [])
            n_ok = len(job.get('_files') or {})
        if code:
            normalize_downloaded_job_files(job)
            first = errs[0] if errs else 'không rõ nguyên nhân'
            if n_ok:
                msg = f'Đã tải {n_ok} mục, {len(errs) or "một số"} mục lỗi (bỏ qua). Lỗi đầu: {first}'
            else:
                msg = f'Không tải được mục nào. Lỗi: {first}'
            update_job(job, status='error', error=msg[:500], speed=None, eta=None)
            return False
        normalize_downloaded_job_files(job)
        _remember_archive_files(opts, job)
        if not defer_done:
            update_job(job, status='done', percent=100, speed=None, eta=None, stage=None)
        return True
    except DownloadCancelled:
        update_job(job, status='cancelled', speed=None, eta=None)
        return False
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace('\x1b[0;31m', '').replace('\x1b[0m', '')
        msg = msg.removeprefix('ERROR: ')
        update_job(job, status='cancelled' if job['cancel'] else 'error', error=msg[:500], speed=None, eta=None)
        return False


def _run_auto_upscale_after_download(job, options, preset_norm: str):
    """Tự động chạy GPU nâng nét 2K/4K · 60fps ngay sau khi tải xong video TikTok/Facebook/YouTube."""
    prof = str((options or {}).get('upscale_profile') or 'auto').lower().strip()
    if prof not in ('auto', 'human', 'general'):
        prof = 'auto'
    with jobs_lock:
        raw_paths = list((job.get('_files') or {}).values())
        if not raw_paths and job.get('filepath'):
            raw_paths = [job['filepath']]
    vid_paths = []
    seen_p = set()
    for p in raw_paths:
        if p and os.path.isfile(p) and Path(p).suffix.lower() in manager.VIDEO_EXTS:
            rp = str(Path(p).resolve())
            if rp not in seen_p:
                seen_p.add(rp)
                vid_paths.append(Path(rp))
    if not vid_paths:
        update_job(job, status='done', percent=100, speed=None, eta=None, stage=None)
        return

    update_job(job, quality=f'{preset_norm.upper()} 60', status='processing', percent=1,
               stage=f'Đã tải xong · chuẩn bị nâng nét {preset_norm.upper()} · 60fps…')
    for idx, vp in enumerate(vid_paths, 1):
        if job.get('cancel'):
            update_job(job, status='cancelled', stage=None)
            return
        if len(vid_paths) > 1:
            update_job(job, current_title=f'[{idx}/{len(vid_paths)}] {vp.name}')
        out_p = inpaint.run_upscale_job(
            job, vp, preset_norm, update_job,
            target_fps=0 if preset_norm == 'slim' else 60, profile=prof, output_dir=None, finalize_done=False,
        )
        if out_p is None:
            return
    update_job(job, status='done', percent=100, speed=None, eta=None, stage=None)


def _run_auto_slim_after_download(job):
    """Tự động nén nhẹ H.265 Smart AQ (hvc1) ngay tại chỗ cho các video tải về có bitrate phình nặng,
    bỏ qua tức thì (0s) nếu nền tảng đã trả luồng AV1/H.265 siêu nhẹ sẵn."""
    with jobs_lock:
        file_map = dict(job.get('_files') or {})
        raw_paths = list(file_map.values())
        if not raw_paths and job.get('filepath'):
            raw_paths = [job['filepath']]
    vid_entries: list[tuple[str | None, Path]] = []
    seen_p = set()
    for k, p in (list(file_map.items()) or [(None, rp) for rp in raw_paths]):
        if p and os.path.isfile(p) and Path(p).suffix.lower() in manager.VIDEO_EXTS:
            rp = str(Path(p).resolve())
            if rp not in seen_p:
                seen_p.add(rp)
                vid_entries.append((k, Path(rp)))
    if not vid_entries:
        update_job(job, status='done', percent=100, speed=None, eta=None, stage=None)
        return

    for k, vp in vid_entries:
        if job.get('cancel'):
            update_job(job, status='cancelled', stage=None)
            return
        dst_mp4 = vp.with_suffix('.mp4')
        with contextlib.suppress(Exception):
            res = inpaint.slim_video_direct(
                vp, dst_mp4, force_slim=False,
                progress_cb=lambda stg, pct: update_job(job, status='processing', stage=stg, percent=pct),
                cancel_check=lambda: bool(job.get('cancel')),
            )
            if res.get('cancelled') or job.get('cancel'):
                update_job(job, status='cancelled', stage=None)
                return
            if res.get('ok') and not res.get('skipped') and dst_mp4.is_file():
                if dst_mp4.resolve() != vp.resolve():
                    vp.unlink(missing_ok=True)
                with jobs_lock:
                    if k is not None and '_files' in job:
                        job['_files'][k] = str(dst_mp4)
                update_job(job, filepath=str(dst_mp4))
    update_job(job, status='done', percent=100, speed=None, eta=None, stage=None)


def start_job(url, options, preview=None):
    job = {
        'id': uuid.uuid4().hex[:10],
        'url': url,
        'title': (preview or {}).get('title') or url,
        'thumbnail': (preview or {}).get('thumbnail'),
        'mode': options.get('mode', 'video'),
        'quality': options.get('quality'),
        'audio_format': options.get('audio_format'),
        'status': 'queued',
        'percent': 0,
        'cancel': False,
        'created': time.time(),
        'updated': time.time(),
        'options': options,
    }
    with jobs_lock:
        jobs[job['id']] = job
    threading.Thread(target=run_job, args=(job, options), daemon=True).start()
    return job


def start_inpaint_job(video_path: Path, boxes: list[dict], preview_start=None, preview_duration=None):
    is_prev = bool(preview_duration and preview_duration > 0)
    prefix = '⚡ Xem thử xóa logo (3s): ' if is_prev else '✨ Xóa logo AI: '
    job = {
        'id': uuid.uuid4().hex[:10],
        'url': str(video_path),
        'source_file': str(video_path),
        'title': prefix + video_path.name,
        'thumbnail': None,
        'mode': 'inpaint',
        'quality': 'AI',
        'status': 'processing',
        'stage': 'Đang khởi động ProPainter AI…',
        'percent': 1,
        'cancel': False,
        'folder': None if is_prev else str(video_path.parent),
        'is_preview': is_prev,
        'created': time.time(),
        'updated': time.time(),
        'options': {'boxes': boxes},
    }
    with jobs_lock:
        jobs[job['id']] = job
    threading.Thread(
        target=inpaint.run_inpaint_job,
        args=(job, video_path, boxes, update_job, preview_start, preview_duration),
        daemon=True,
    ).start()
    return job


def _norm_upscale_preset(raw: str | None) -> str:
    v = str(raw or '4k').lower().strip()
    if v in ('slim', 'compress'):
        return 'slim'
    if v == '2k':
        return '2k'
    return '4k'


def start_upscale_job(
    video_path: Path,
    preset: str = '4k',
    target_fps: int = 60,
    thumbnail: str | None = None,
    profile: str = 'auto',
    output_dir: Path | None = None,
):
    preset_norm = _norm_upscale_preset(preset)
    is_slim = preset_norm == 'slim'
    prof_norm = str(profile or 'auto').lower().strip()
    if prof_norm not in ('auto', 'human', 'general'):
        prof_norm = 'auto'
    prof_tag = '' if is_slim else (' · Khóa Người' if prof_norm == 'human' else ' · Video thường' if prof_norm == 'general' else '')
    fps_val = 0 if is_slim else int(target_fps or 60)
    badge = 'H.265 NHẸ' if is_slim else (f'{preset_norm.upper()} {fps_val}' if fps_val > 0 else f'AI {preset_norm.upper()}')
    dest_folder = Path(output_dir) if output_dir else video_path.parent
    thumb = thumbnail
    if not thumb:
        with contextlib.suppress(Exception):
            rel = os.path.relpath(str(video_path), download_folder()).replace('\\', '/')
            if not rel.startswith('..'):
                thumb = f'/api/library/thumb?path={urllib.parse.quote(rel)}&v={int(video_path.stat().st_mtime)}'
    title_txt = (
        f'⚡ Nén nhẹ H.265 (Giữ nét gốc): {video_path.name}'
        if is_slim
        else f'✨ Nâng nét {preset_norm.upper()} · {fps_val}fps{prof_tag}: {video_path.name}'
    )
    stage_txt = (
        'Đang nén nhẹ H.265 Smart AQ (giữ nguyên nét & FPS gốc)…'
        if is_slim
        else f'Đang khởi động GPU nâng nét {preset_norm.upper()} · {fps_val}fps…'
    )
    job = {
        'id': uuid.uuid4().hex[:10],
        'url': str(video_path),
        'source_file': str(video_path),
        'title': title_txt,
        'thumbnail': thumb,
        'mode': 'upscale',
        'quality': badge,
        'status': 'processing',
        'stage': stage_txt,
        'percent': 1,
        'cancel': False,
        'folder': str(dest_folder),
        'is_preview': False,
        'created': time.time(),
        'updated': time.time(),
        'options': {
            'preset': preset_norm,
            'target_fps': fps_val,
            'profile': prof_norm,
            'output_dir': str(output_dir) if output_dir else '',
        },
    }
    with jobs_lock:
        jobs[job['id']] = job
    threading.Thread(
        target=inpaint.run_upscale_job,
        args=(job, video_path, preset_norm, update_job, fps_val, prof_norm, output_dir),
        daemon=True,
    ).start()
    return job


def public_job(job):
    data = {k: v for k, v in job.items() if k != 'cancel' and not k.startswith('_')}
    paths = list((job.get('_files') or {}).values())
    data['file_names'] = [os.path.basename(p) for p in paths]
    data['file_paths'] = paths
    return data


def prune_deleted_jobs():
    """Bỏ khỏi danh sách tải những mục đã xong mà file đã bị xoá (trong app hoặc bằng Explorer)."""
    with jobs_lock:
        for jid, job in list(jobs.items()):
            files = job.get('_files')
            if job['status'] != 'done' or not files:
                continue
            alive = {k: p for k, p in files.items() if os.path.exists(p)}
            if not alive:
                del jobs[jid]
            elif len(alive) != len(files):
                job['_files'] = alive
                job['filepath'] = next(reversed(alive.values()))


def reveal_path(target):
    norm = os.path.normpath(target)
    if sys.platform == 'darwin':
        subprocess.Popen(['open', '-R', norm] if os.path.isfile(norm) else ['open', norm])
    elif os.name == 'nt':
        if os.path.isfile(norm):
            subprocess.Popen(['explorer', '/select,', norm])
        else:
            os.startfile(norm)
    else:
        subprocess.Popen(['xdg-open', norm if os.path.isdir(norm) else os.path.dirname(norm)])


class Handler(BaseHTTPRequestHandler):
    server_version = 'yt-dlp-studio'

    def log_message(self, fmt, *args):
        pass

    def send_json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get('Content-Length') or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode('utf-8'))

    def host(self):
        return (self.headers.get('Host') or '').split(':')[0].lower()

    def is_remote(self):
        # Đi qua Cloudflare thì luôn có Cf-Ray, kể cả khi Host bị đổi thành localhost
        return (self.host() not in ('127.0.0.1', 'localhost')
                or 'Cf-Ray' in self.headers or 'Cf-Connecting-Ip' in self.headers)

    def host_ok(self):
        return self.host() in ('127.0.0.1', 'localhost') or bool(REMOTE_HOST and self.host() == REMOTE_HOST)

    def authed(self):
        if not self.is_remote():
            return True
        if not config.get('password_hash') or not config.get('secret'):
            return False
        cookie = SimpleCookie(self.headers.get('Cookie') or '').get(AUTH_COOKIE)
        return bool(cookie) and hmac.compare_digest(cookie.value, auth_token())

    def send_page(self, name):
        body = (BASE_DIR / name).read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, query):
        qs = urllib.parse.parse_qs(query)
        with jobs_lock:
            job = jobs.get((qs.get('id') or [''])[0])
            files = list((job or {}).get('_files', {}).values())
        try:
            fp = files[int((qs.get('n') or ['0'])[0])]
        except (ValueError, IndexError):
            return self.send_error(404)
        self.send_media(fp, attachment=True)

    def send_media(self, fp, attachment=False, content_type=None):
        """Gửi file, hỗ trợ Range để trình duyệt tua được video."""
        if not fp or not os.path.isfile(fp):
            return self.send_error(404)
        size = os.path.getsize(fp)
        start, end, status = 0, size - 1, 200
        m = re.fullmatch(r'bytes=(\d*)-(\d*)', (self.headers.get('Range') or '').strip())
        if m and (m[1] or m[2]):
            if m[1]:
                start, end = int(m[1]), int(m[2]) if m[2] else size - 1
            else:
                start = max(0, size - int(m[2]))
            end = min(end, size - 1)
            if start > end:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{size}')
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            status = 206
        is_cached_img = content_type in ('image/jpeg', 'image/png')
        etag = None
        if is_cached_img:
            st = os.stat(fp)
            etag = f'"{size:x}-{int(st.st_mtime_ns):x}"'
            if status == 200 and self.headers.get('If-None-Match') == etag:
                self.send_response(304)
                self.send_header('ETag', etag)
                self.send_header('Cache-Control', 'private, max-age=3600')
                self.end_headers()
                return
        self.send_response(status)
        if attachment:
            self.send_header('Content-Type', 'application/octet-stream')
            name = urllib.parse.quote(os.path.basename(fp))
            self.send_header('Content-Disposition', f"attachment; filename*=UTF-8''{name}")
        else:
            self.send_header('Content-Type', content_type or mimetypes.guess_type(fp)[0] or 'application/octet-stream')
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(end - start + 1))
        if status == 206:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        if etag:
            self.send_header('ETag', etag)
        self.send_header('Cache-Control', 'private, max-age=3600' if is_cached_img else 'no-store')
        self.end_headers()
        if self.command == 'HEAD':
            return
        try:
            with open(fp, 'rb') as f:
                f.seek(start)
                remaining = end - start + 1
                while remaining > 0:
                    chunk = f.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except OSError:
            pass  # người dùng huỷ tải / tua sang chỗ khác

    def library_path(self, query):
        rel = (urllib.parse.parse_qs(query).get('path') or [''])[0]
        target = manager.resolve_in(download_folder(), rel)
        return target if target and target.is_file() else None

    def resolve_inpaint_source(self, rel_path='', job_id=''):
        if rel_path:
            target = inpaint.resolve_video_target(download_folder(), rel_path)
            if target:
                return target
        if job_id:
            with jobs_lock:
                job = jobs.get(job_id)
                files = list((job or {}).get('_files', {}).values())
                fp = files[-1] if files else (job or {}).get('filepath')
            if fp and os.path.isfile(fp) and Path(fp).suffix.lower() in manager.VIDEO_EXTS:
                return Path(fp).resolve()
        return None

    def manage(self, path, data):
        """Thao tác của Thư viện và Cài đặt."""
        root = download_folder()

        def targets():
            out = []
            for rel in data.get('paths') or [data.get('path')]:
                t = manager.resolve_in(root, rel or '')
                if not t or not t.is_file():
                    raise FileNotFoundError(rel)
                out.append(t)
            return out

        try:
            if path == '/api/library/delete':
                files = targets()
                if not manager.send_to_recycle_bin(files):
                    return self.send_json({'error': 'Không xoá được (file đang mở?)'}, 409)
                return self.send_json({'ok': True, 'deleted': len(files)})

            if path == '/api/library/rename':
                new = manager.rename(targets()[0], data.get('name'))
                return self.send_json({'ok': True, 'path': new.relative_to(Path(root).resolve()).as_posix()})

            if path == '/api/library/reveal':
                reveal_path(str(targets()[0]))
                return self.send_json({'ok': True})

            if path == '/api/library/cleanup':
                files = manager.leftovers(root)
                ok = manager.send_to_recycle_bin(files)
                shutil.rmtree(THUMB_DIR, ignore_errors=True)
                shutil.rmtree(inpaint.CACHE_DIR, ignore_errors=True)
                return self.send_json({'ok': ok, 'deleted': len(files) if ok else 0})

            if path == '/api/settings':
                cfg = load_config()
                if 'download_folder' in data:
                    folder = os.path.expanduser(str(data['download_folder'] or '').strip())
                    if not folder or not os.path.isabs(folder):
                        ex = '~/Downloads/yt-dlp' if sys.platform == 'darwin' else 'D:\\Downloads\\yt-dlp'
                        return self.send_json({'error': f'Hãy nhập đường dẫn đầy đủ, ví dụ {ex}'}, 400)
                    if reason := manager.unsafe_folder(folder):
                        return self.send_json({'error': reason}, 400)
                    os.makedirs(folder, exist_ok=True)
                    cfg['download_folder'] = folder
                if 'max_concurrent' in data:
                    cfg['max_concurrent'] = max(1, min(MAX_CONCURRENT_LIMIT, int(data['max_concurrent'])))
                save_config(cfg)
                config.clear()
                config.update(cfg)
                with queue_cond:
                    queue_cond.notify_all()
                return self.send_json({'ok': True})

            if path == '/api/settings/password':
                password = str(data.get('password') or '')
                if len(password) < 8:
                    return self.send_json({'error': 'Mật khẩu cần ít nhất 8 ký tự'}, 400)
                set_password(password)
                config.clear()
                config.update(load_config())
                return self.send_json({'ok': True})

            if path == '/api/pick-folder':
                return self.send_json({'folder': manager.pick_folder(data.get('initial') or root)})

            if path == '/api/settings/autostart':
                if not manager.autostart_supported():
                    return self.send_json({'error': 'Chỉ dùng được với bản exe'}, 400)
                manager.set_autostart(bool(data.get('enabled')))
                return self.send_json({'ok': True, 'enabled': manager.autostart_enabled()})

            if path == '/api/quit':
                self.send_json({'ok': True})
                stop_tunnel()
                threading.Timer(0.4, lambda: os._exit(0)).start()
                return None
        except FileNotFoundError:
            return self.send_json({'error': 'Không tìm thấy file (có thể đã bị xoá hoặc đổi tên)'}, 404)
        except (ValueError, OSError) as e:
            return self.send_json({'error': str(e)}, 400)
        return self.send_error(404)

    def login(self, data):
        if not config.get('password_hash'):
            return self.send_json({'error': 'Chưa đặt mật khẩu cho truy cập từ xa'}, 403)
        now = time.time()
        with jobs_lock:
            login_failures[:] = [t for t in login_failures if now - t < 300]
            if len(login_failures) >= 5:
                return self.send_json({'error': 'Sai quá nhiều lần, thử lại sau 5 phút'}, 429)
        given = hash_password(str(data.get('password') or ''), config['salt'])
        if not hmac.compare_digest(given, config['password_hash']):
            with jobs_lock:
                login_failures.append(now)
            time.sleep(1)
            return self.send_json({'error': 'Sai mật khẩu'}, 401)
        body = b'{"ok": true}'
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Set-Cookie',
                         f'{AUTH_COOKIE}={auth_token()}; Max-Age=2592000; Path=/; HttpOnly; Secure; SameSite=Strict')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if not self.host_ok():
            return self.send_error(403)
        path, _, query = self.path.partition('?')
        if not self.authed():
            if path in ('/', '/index.html'):
                return self.send_page('login.html')
            return self.send_json({'error': 'Cần đăng nhập'}, 401)
        if path in ('/', '/index.html'):
            self.send_page('index.html')
        elif path == '/api/file':
            self.send_file(query)
        elif path == '/api/library':
            root = download_folder()
            files = manager.list_files(root)
            self.send_json({'folder': root, 'files': files, 'disk': manager.disk_info(root),
                            'total_size': sum(f['size'] for f in files)})
        elif path == '/api/library/stream':
            self.send_media(self.library_path(query))
        elif path == '/api/library/download':
            self.send_media(self.library_path(query), attachment=True)
        elif path == '/api/library/thumb':
            fp = self.library_path(query)
            thumb = manager.thumbnail(fp, THUMB_DIR) if fp else None
            if not thumb:
                return self.send_error(404)
            self.send_media(str(thumb), content_type='image/jpeg')
        elif path == '/api/inpaint/status':
            self.send_json(inpaint.get_engine_status())
        elif path == '/api/inpaint/source':
            qs = urllib.parse.parse_qs(query)
            fp = self.resolve_inpaint_source((qs.get('path') or [''])[0], (qs.get('job_id') or [''])[0])
            self.send_media(str(fp) if fp else None)
        elif path == '/api/inpaint/preview-video':
            qs = urllib.parse.parse_qs(query)
            name = (qs.get('file') or [''])[0]
            target = manager.resolve_in(inpaint.CACHE_DIR / 'previews', name)
            self.send_media(str(target) if target and target.is_file() else None, content_type='video/mp4')
        elif path == '/api/inpaint/frame':
            qs = urllib.parse.parse_qs(query)
            fp = self.resolve_inpaint_source((qs.get('path') or [''])[0], (qs.get('job_id') or [''])[0])
            if not fp:
                return self.send_error(404)
            try:
                t_sec = float((qs.get('t') or ['0'])[0])
                png = inpaint.extract_frame_cached(fp, t_sec)
                self.send_media(str(png), content_type='image/png')
            except Exception as e:
                self.send_json({'error': str(e)[:300]}, 422)
        elif path == '/api/settings':
            root = download_folder()
            self.send_json({
                'download_folder': root,
                'max_concurrent': max_concurrent(),
                'max_concurrent_limit': MAX_CONCURRENT_LIMIT,
                'folder_warning': manager.unsafe_folder(root),
                'disk': manager.disk_info(root),
                'leftovers': len(manager.leftovers(root)),
                'autostart': manager.autostart_enabled() if manager.autostart_supported() else None,
                'remote_host': REMOTE_HOST or None,
                'tunnel_configured': tunnel_enabled(),
                'tunnel_running': bool(tunnel['proc'] and tunnel['proc'].poll() is None),
                'has_password': bool(config.get('password_hash')),
                'studio_version': STUDIO_VERSION,
                'ytdlp_version': YTDLP_VERSION,
                'ffmpeg': HAS_FFMPEG,
                'tools': tools,
                'app_path': sys.executable if getattr(sys, 'frozen', False) else None,
                'platform': sys.platform,
                'is_remote': self.is_remote(),
            })
        elif path == '/api/config':
            self.send_json({
                'version': YTDLP_VERSION,
                'ffmpeg': HAS_FFMPEG,
                'tools': tools,
                'default_folder': download_folder(),
                'studio_version': STUDIO_VERSION,
                'platform': sys.platform,
                'remote': self.is_remote(),
            })
        elif path == '/api/update':
            with jobs_lock:
                self.send_json({**update, 'current': STUDIO_VERSION})
        elif path == '/api/alive':
            # Kết nối giữ mở suốt thời gian cửa sổ còn mở; đứt kết nối = cửa sổ đã đóng
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            with jobs_lock:
                clients['count'] += 1
                clients['seen'] = True
            try:
                while True:
                    self.wfile.write(b': ping\n\n')
                    self.wfile.flush()
                    time.sleep(3)
            except OSError:
                pass
            finally:
                with jobs_lock:
                    clients['count'] -= 1
        elif path == '/api/jobs':
            prune_deleted_jobs()
            with jobs_lock:
                data = sorted((public_job(j) for j in jobs.values()), key=lambda j: j['created'], reverse=True)
            self.send_json(data)
        else:
            self.send_error(404)

    def handle_upscale_upload(self, query):
        """Nhận luồng file video tải thẳng từ máy lên (streaming ra ổ cứng, không tốn RAM) và khởi chạy nâng nét GPU."""
        if not self.authed():
            return self.send_json({'error': 'Cần đăng nhập'}, 401)
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0:
            return self.send_json({'error': 'File video rỗng'}, 400)
        qs = urllib.parse.parse_qs(query)
        raw_name = os.path.basename((qs.get('name') or ['video.mp4'])[0]).strip()
        clean_name = manager.INVALID_NAME.sub('_', raw_name).strip('. ') or 'video.mp4'
        ext = Path(clean_name).suffix.lower()
        if not ext:
            clean_name += '.mp4'
            ext = '.mp4'
        if ext not in manager.VIDEO_EXTS:
            return self.send_json({'error': f'Định dạng {ext} không phải là file video được hỗ trợ'}, 400)

        preset = _norm_upscale_preset((qs.get('preset') or ['4k'])[0])
        profile = str((qs.get('profile') or ['auto'])[0]).lower().strip()
        if profile not in ('auto', 'human', 'general'):
            profile = 'auto'
        try:
            target_fps = int((qs.get('target_fps') or ['60'])[0] or 60)
        except ValueError:
            target_fps = 60

        lib_root = Path(download_folder())
        up_dir = lib_root / 'Uploads'
        up_dir.mkdir(parents=True, exist_ok=True)
        raw_stem = Path(clean_name).stem
        stem = (
            manager.sanitize_video_stem(raw_stem, max_chars=48)
            if manager.needs_stem_cleanup(raw_stem, max_chars=52)
            else raw_stem
        )
        dst = up_dir / f'{stem}{ext}'
        idx = 2
        while dst.exists():
            dst = up_dir / f'{stem} ({idx}){ext}'
            idx += 1
        tmp_dst = up_dir / f'.{dst.name}.{uuid.uuid4().hex[:6]}.part'
        try:
            remaining = length
            with open(tmp_dst, 'wb') as out:
                while remaining > 0:
                    chunk = self.rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        break
                    out.write(chunk)
                    remaining -= len(chunk)
            if remaining > 0 or not tmp_dst.is_file() or tmp_dst.stat().st_size == 0:
                tmp_dst.unlink(missing_ok=True)
                return self.send_json({'error': 'Tải video lên bị gián đoạn'}, 400)
            os.replace(tmp_dst, dst)
        except OSError as e:
            tmp_dst.unlink(missing_ok=True)
            return self.send_json({'error': f'Không lưu được video tải lên: {e}'}, 500)

        job = start_upscale_job(
            dst, preset=preset, target_fps=target_fps,
            profile=profile, output_dir=lib_root,
        )
        return self.send_json(public_job(job))

    def do_POST(self):
        # Chặn request từ trang web khác: bắt buộc header riêng (trình duyệt sẽ preflight và bị từ chối)
        if not self.host_ok() or self.headers.get('X-Studio') != '1':
            return self.send_error(403)
        path, _, query = self.path.partition('?')
        if path == '/api/upscale/upload':
            return self.handle_upscale_upload(query)
        try:
            data = self.read_json()
        except ValueError:
            return self.send_json({'error': 'Dữ liệu không hợp lệ'}, 400)

        if path == '/api/login':
            return self.login(data)
        if path == '/api/logout':
            self.send_response(200)
            self.send_header('Set-Cookie', f'{AUTH_COOKIE}=; Max-Age=0; Path=/; HttpOnly; Secure; SameSite=Strict')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        if not self.authed():
            return self.send_json({'error': 'Cần đăng nhập'}, 401)
        remote = self.is_remote()
        if remote:
            # Từ xa không được chọn thư mục tuỳ ý trên máy hay mở Explorer
            (data.get('options') or {}).pop('folder', None)
            if path in LOCAL_ONLY:
                return self.send_json({'error': 'Chỉ làm được trên chính máy tính'}, 403)

        if path.startswith(('/api/library/', '/api/settings')) or path in ('/api/quit', '/api/pick-folder'):
            return self.manage(path, data)

        if path == '/api/pick-videos':
            return self.send_json({'paths': manager.pick_videos(data.get('initial') or download_folder())})

        if path == '/api/info':
            url = (data.get('url') or '').strip()
            if not url:
                return self.send_json({'error': 'Chưa nhập link'}, 400)
            try:
                self.send_json(extract(url, data.get('cookies_browser')))
            except Exception as e:
                msg = str(e).replace('\x1b[0;31m', '').replace('\x1b[0m', '').removeprefix('ERROR: ')
                self.send_json({'error': msg[:600]}, 422)

        elif path == '/api/download':
            urls = [u.strip() for u in data.get('urls') or [] if u and u.strip()]
            if not urls:
                return self.send_json({'error': 'Chưa nhập link'}, 400)
            options = data.get('options') or {}
            preview = data.get('preview') if len(urls) == 1 else None
            created = [public_job(start_job(u, options, preview)) for u in urls[:MAX_LINKS]]
            self.send_json(created)

        elif path == '/api/cancel':
            with jobs_lock:
                job = jobs.get(data.get('id'))
                if job:
                    job['cancel'] = True
            self.send_json({'ok': bool(job)})

        elif path == '/api/retry':
            with jobs_lock:
                old = jobs.get(data.get('id'))
            if not old:
                return self.send_json({'error': 'Không tìm thấy'}, 404)
            if old.get('mode') == 'inpaint':
                src = Path(old.get('source_file') or '')
                if not src.is_file():
                    return self.send_json({'error': 'File video gốc không còn tồn tại'}, 404)
                j = start_inpaint_job(src, old.get('options', {}).get('boxes') or [])
                return self.send_json(public_job(j))
            if old.get('mode') == 'upscale':
                src = Path(old.get('source_file') or '')
                if not src.is_file():
                    return self.send_json({'error': 'File video gốc không còn tồn tại'}, 404)
                opts = old.get('options') or {}
                out_d = Path(opts['output_dir']) if opts.get('output_dir') else None
                j = start_upscale_job(
                    src,
                    preset=opts.get('preset') or '4k',
                    target_fps=int(opts.get('target_fps') or 60),
                    thumbnail=old.get('thumbnail'),
                    profile=opts.get('profile') or 'auto',
                    output_dir=out_d,
                )
                return self.send_json(public_job(j))
            self.send_json(public_job(start_job(old['url'], old['options'], {'title': old['title'], 'thumbnail': old.get('thumbnail')})))

        elif path == '/api/inpaint/setup':
            threading.Thread(target=inpaint.ensure_ai_engine, daemon=True).start()
            self.send_json({'ok': True})

        elif path == '/api/inpaint/mask-preview':
            fp = self.resolve_inpaint_source(data.get('path') or '', data.get('job_id') or '')
            if not fp:
                return self.send_json({'error': 'Không tìm thấy file video'}, 404)
            try:
                res = inpaint.generate_mask_preview(fp, float(data.get('timestamp') or 0.0), data.get('boxes') or [])
                self.send_json(res)
            except Exception as e:
                self.send_json({'error': str(e)[:400]}, 422)

        elif path == '/api/inpaint/start':
            fp = self.resolve_inpaint_source(data.get('path') or '', data.get('job_id') or '')
            if not fp:
                return self.send_json({'error': 'Không tìm thấy file video'}, 404)
            boxes = data.get('boxes') or []
            if not boxes:
                return self.send_json({'error': 'Hãy kéo chuột khoanh ít nhất 1 vùng logo trên khung video'}, 400)
            p_start = data.get('preview_start')
            p_dur = data.get('preview_duration')
            job = start_inpaint_job(
                fp, boxes,
                preview_start=float(p_start) if p_start is not None else None,
                preview_duration=float(p_dur) if p_dur is not None else None,
            )
            self.send_json(public_job(job))

        elif path == '/api/upscale/start':
            src_job_id = data.get('job_id') or ''
            fp = self.resolve_inpaint_source(data.get('path') or '', src_job_id)
            if not fp:
                return self.send_json({'error': 'Không tìm thấy file video để xử lý'}, 404)
            preset = _norm_upscale_preset(data.get('preset'))
            profile = str(data.get('profile') or 'auto').lower().strip()
            target_fps = 0 if preset == 'slim' else int(data.get('target_fps') or 60)
            src_thumb = None
            if src_job_id:
                with jobs_lock:
                    src_job = jobs.get(src_job_id)
                    if src_job:
                        src_thumb = src_job.get('thumbnail')
            job = start_upscale_job(fp, preset=preset, target_fps=target_fps, thumbnail=src_thumb, profile=profile)
            self.send_json(public_job(job))

        elif path == '/api/upscale/local':
            raw_paths = [str(p).strip() for p in (data.get('paths') or []) if p and str(p).strip()]
            if not raw_paths:
                return self.send_json({'error': 'Chưa chọn file video nào từ máy'}, 400)
            valid_files: list[Path] = []
            for rp in raw_paths[:100]:
                cand = Path(rp)
                if not cand.is_file():
                    return self.send_json({'error': f'Không tìm thấy file: {rp}'}, 404)
                if cand.suffix.lower() not in manager.VIDEO_EXTS:
                    return self.send_json({'error': f'File không phải định dạng video hợp lệ: {cand.name}'}, 400)
                valid_files.append(cand.resolve())
            preset = _norm_upscale_preset(data.get('preset'))
            profile = str(data.get('profile') or 'auto').lower().strip()
            target_fps = 0 if preset == 'slim' else int(data.get('target_fps') or 60)
            save_to_lib = bool(data.get('save_to_library', True))
            lib_root = Path(download_folder()).resolve()
            created = []
            for vf in valid_files:
                in_lib = (vf.parent == lib_root or lib_root in vf.parents)
                out_dir = (None if in_lib else lib_root) if save_to_lib else None
                created.append(public_job(start_upscale_job(
                    vf, preset=preset, target_fps=target_fps,
                    profile=profile, output_dir=out_dir,
                )))
            self.send_json(created)

        elif path == '/api/update/check':
            apply_now = bool(data.get('apply')) and not remote
            threading.Thread(target=check_update, args=(apply_now,), daemon=True).start()
            self.send_json({'ok': True})

        elif path == '/api/update/restart':
            if update['status'] != 'ready':
                return self.send_json({'error': 'Chưa có bản cập nhật sẵn sàng'}, 409)
            if has_active_jobs() and not data.get('force'):
                return self.send_json({'error': 'Đang có video tải dở, hãy chờ tải xong'}, 409)
            self.send_json({'ok': True})
            restart_into_new_version()

        elif path == '/api/clear':
            with jobs_lock:
                for jid in [k for k, j in jobs.items() if j['status'] in ('done', 'error', 'cancelled')]:
                    del jobs[jid]
            self.send_json({'ok': True})

        elif path == '/api/open':
            with jobs_lock:
                job = jobs.get(data.get('id'))
            target = None
            if job:
                fp = job.get('filepath')
                target = fp if fp and os.path.exists(fp) else job.get('folder')
            elif data.get('folder') and os.path.isdir(data['folder']):
                target = data['folder']
            if not target or not os.path.exists(target):
                return self.send_json({'error': 'Thư mục chưa tồn tại (chưa tải gì vào đây)'}, 404)
            reveal_path(target)
            self.send_json({'ok': True})

        else:
            self.send_error(404)


# ---------------------------------------------------------------- Tự cập nhật
# Bản mới được tải ngầm, kiểm tra SHA-256 rồi thay vào chỗ file exe đang chạy
# (Windows cho đổi tên exe đang chạy). Lần mở sau, hoặc khi bấm "Cập nhật ngay", sẽ chạy bản mới.
update = {'status': 'idle', 'latest': None, 'notes': '', 'error': None, 'progress': 0, 'checked_at': None}
update_lock = threading.Lock()


def parse_version(v):
    return tuple(int(x) for x in re.findall(r'\d+', str(v))[:3])


def set_update(**fields):
    with jobs_lock:
        update.update(fields)


def fetch_manifest():
    urls = [f'{UPDATE_URL}?t={int(time.time())}']
    if UPDATE_URL != FALLBACK_UPDATE_URL:
        urls.append(f'{FALLBACK_UPDATE_URL}?t={int(time.time())}')
    hdrs = {
        'User-Agent': f'yt-dlp-studio/{STUDIO_VERSION}',
        'Cache-Control': 'no-cache, no-store',
        'Pragma': 'no-cache',
    }
    for i, u in enumerate(urls):
        try:
            req = urllib.request.Request(u, headers=hdrs)
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.load(r)
        except Exception:
            if i == len(urls) - 1:
                raise
    raise RuntimeError('Không tải được thông tin phiên bản')


VERSIONED_NAME = re.compile(r'yt-dlp-studio-\d+(?:\.\d+)+\.exe', re.IGNORECASE)
update_target = {'path': None}


def mac_app_bundle():
    if sys.platform != 'darwin' or not getattr(sys, 'frozen', False):
        return None
    return next((p for p in Path(sys.executable).resolve().parents if p.suffix == '.app'), None)


def cleanup_old_binaries(folder):
    with contextlib.suppress(OSError):
        for f in Path(folder).glob('yt-dlp-studio*.old*.exe'):
            with contextlib.suppress(OSError):
                f.unlink()


def check_update(apply_now=False):
    if not update_lock.acquire(blocking=False):
        return
    try:
        if update['status'] == 'ready':
            if apply_now and not has_active_jobs():
                threading.Timer(0.3, restart_into_new_version).start()
            return
        set_update(status='checking', error=None)
        manifest = fetch_manifest()
        latest = manifest['version']
        if parse_version(latest) <= parse_version(STUDIO_VERSION):
            set_update(status='latest', latest=latest, checked_at=int(time.time()))
            return
        set_update(status='available', latest=latest, notes=manifest.get('notes', ''))
        if not getattr(sys, 'frozen', False):
            # Chạy từ mã nguồn git: tự kéo nhánh studio mới nhất nếu thư mục sạch
            repo_dir = BASE_DIR.parent
            if (repo_dir / '.git').exists():
                flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                r1 = subprocess.run(
                    ['git', 'fetch', 'origin', 'studio'], cwd=repo_dir,
                    capture_output=True, timeout=30, creationflags=flags)
                if r1.returncode == 0:
                    r2 = subprocess.run(
                        ['git', 'merge', '--ff-only', 'FETCH_HEAD'], cwd=repo_dir,
                        capture_output=True, timeout=30, creationflags=flags)
                    if r2.returncode == 0:
                        set_update(status='ready', progress=100, checked_at=int(time.time()))
                        if apply_now and not has_active_jobs():
                            threading.Timer(0.3, restart_into_new_version).start()
                        return
            return

        if sys.platform == 'darwin':
            is_arm = platform.machine().lower() in ('arm64', 'aarch64')
            pkg = manifest.get('macos' if is_arm else 'macos_intel') or manifest.get('macos')
            if not pkg or not pkg.get('url') or parse_version(pkg.get('version') or latest) <= parse_version(STUDIO_VERSION):
                set_update(status='latest', latest=latest, checked_at=int(time.time()))
                return
            bundle = mac_app_bundle()
            if not bundle:
                raise RuntimeError('Không xác định được gói ứng dụng macOS hiện tại')
            dest_bundle = bundle
            if not os.access(bundle.parent, os.W_OK):
                # Mở thẳng từ ổ .dmg chỉ đọc: tự cài bản mới vào /Applications (hoặc ~/Applications)
                apps_dir = (
                    Path('/Applications')
                    if os.access('/Applications', os.W_OK)
                    else (Path.home() / 'Applications')
                )
                apps_dir.mkdir(parents=True, exist_ok=True)
                dest_bundle = apps_dir / 'yt-dlp Studio.app'
            APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
            tmp_zip = APP_DATA_DIR / f'update-{os.getpid()}.zip'
            stage = APP_DATA_DIR / f'update-stage-{os.getpid()}'
            shutil.rmtree(stage, ignore_errors=True)
            set_update(status='downloading', progress=0)
            req = urllib.request.Request(pkg['url'], headers={'User-Agent': f'yt-dlp-studio/{STUDIO_VERSION}'})
            digest = hashlib.sha256()
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp_zip, 'wb') as out:
                total = int(r.headers.get('Content-Length') or pkg.get('size') or 0)
                done = 0
                while chunk := r.read(1 << 16):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if total:
                        set_update(progress=done / total * 100)
            if pkg.get('sha256') and digest.hexdigest().lower() != pkg['sha256'].lower():
                tmp_zip.unlink(missing_ok=True)
                raise ValueError('File cập nhật bị lỗi (sai mã kiểm tra), sẽ thử lại sau')
            stage.mkdir(parents=True, exist_ok=True)
            subprocess.run(['ditto', '-x', '-k', str(tmp_zip), str(stage)], check=True, timeout=60)
            tmp_zip.unlink(missing_ok=True)
            new_bundle = next(stage.glob('*.app'), None)
            if not new_bundle:
                shutil.rmtree(stage, ignore_errors=True)
                raise RuntimeError('Gói cập nhật macOS không hợp lệ')
            with contextlib.suppress(OSError):
                subprocess.run(['xattr', '-cr', str(new_bundle)], capture_output=True, timeout=15)
                subprocess.run(
                    ['codesign', '--force', '--deep', '--sign', '-', str(new_bundle)],
                    capture_output=True, timeout=30)
            if dest_bundle == bundle:
                old_bundle = bundle.with_name(bundle.name + '.old')
                shutil.rmtree(old_bundle, ignore_errors=True)
                bundle.rename(old_bundle)
                shutil.move(str(new_bundle), str(bundle))
                shutil.rmtree(old_bundle, ignore_errors=True)
            else:
                shutil.rmtree(dest_bundle, ignore_errors=True)
                shutil.move(str(new_bundle), str(dest_bundle))
            shutil.rmtree(stage, ignore_errors=True)
            update_target['path'] = str(dest_bundle / 'Contents' / 'MacOS' / Path(sys.executable).name)
            set_update(status='ready', progress=100, checked_at=int(time.time()))
            if apply_now and not has_active_jobs():
                threading.Timer(0.3, restart_into_new_version).start()
            return

        exe = Path(sys.executable)
        cleanup_old_binaries(exe.parent)
        new = exe.with_name(f'yt-dlp-studio.{os.getpid()}.new.exe')
        old = exe.with_name('yt-dlp-studio.old.exe')
        with contextlib.suppress(OSError):
            old.unlink(missing_ok=True)
        if old.exists():
            old = exe.with_name(f'yt-dlp-studio.old.{os.getpid()}.{int(time.time())}.exe')
        # File tải về có tên kèm phiên bản (yt-dlp-studio-1.4.9.exe) thì đổi tên theo bản mới cho đúng
        target = exe.with_name(f'yt-dlp-studio-{latest}.exe') if VERSIONED_NAME.fullmatch(exe.name) else exe
        set_update(status='downloading', progress=0)
        req = urllib.request.Request(manifest['url'], headers={'User-Agent': f'yt-dlp-studio/{STUDIO_VERSION}'})
        digest = hashlib.sha256()
        with urllib.request.urlopen(req, timeout=90) as r, open(new, 'wb') as out:
            total = int(r.headers.get('Content-Length') or manifest.get('size') or 0)
            done = 0
            while chunk := r.read(1 << 16):
                out.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total:
                    set_update(progress=done / total * 100)
        if digest.hexdigest().lower() != manifest['sha256'].lower():
            new.unlink(missing_ok=True)
            raise ValueError('File cập nhật bị lỗi (sai mã kiểm tra), sẽ thử lại sau')
        os.replace(exe, old)
        os.replace(new, target)
        update_target['path'] = str(target)
        set_update(status='ready', progress=100, checked_at=int(time.time()))
        if apply_now and not has_active_jobs():
            threading.Timer(0.3, restart_into_new_version).start()
    except Exception as e:
        set_update(status='error', error=str(e)[:300])
    finally:
        update_lock.release()


def _cleanup_after_boot(exe_dir, bundle):
    for delay in (2, 5, 15):
        time.sleep(delay)
        if bundle:
            shutil.rmtree(bundle.with_name(bundle.name + '.old'), ignore_errors=True)
        else:
            cleanup_old_binaries(exe_dir)


def update_loop():
    if getattr(sys, 'frozen', False):
        exe_dir = Path(sys.executable).parent
        # Bật khởi động cùng Windows mà file đã đổi tên theo phiên bản: trỏ lại đúng file mới
        with contextlib.suppress(OSError):
            if manager.autostart_supported() and manager.autostart_points_elsewhere():
                manager.set_autostart(True)
        bundle = mac_app_bundle()
        # Dọn file .old ở luồng phụ để không làm trễ 22 giây lần kiểm tra cập nhật đầu tiên lúc mở app!
        threading.Thread(target=_cleanup_after_boot, args=(exe_dir, bundle), daemon=True).start()
        time.sleep(1.2)
    else:
        time.sleep(1.5)
    while True:
        check_update(apply_now=False)
        if update['status'] == 'ready':
            # Bắt buộc đồng bộ lên bản mới: rảnh thì khởi động lại ngay, đang tải video thì chờ xong (tối đa 30 phút)
            deadline = time.monotonic() + 30 * 60
            while has_active_jobs() and time.monotonic() < deadline:
                time.sleep(5)
            restart_into_new_version()
            return
        # Kiểm tra liên tục 45 giây/lần (lỗi mạng thử lại sau 20 giây) để mọi máy tự lên bản mới tức thì
        time.sleep(20 if update['status'] == 'error' else 45)


def has_active_jobs():
    with jobs_lock:
        return any(j.get('status') not in ('done', 'error', 'cancelled') for j in jobs.values())


_restart_lock = threading.Lock()
_restart_started = threading.Event()


def restart_into_new_version():
    with _restart_lock:
        if _restart_started.is_set():
            return
        _restart_started.set()
    keep = [a for a in sys.argv[1:] if a in ('--background', '--no-browser')]
    spawn_kw = (
        {'creationflags': subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == 'nt' else {'start_new_session': True}
    )
    if getattr(sys, 'frozen', False):
        # PYINSTALLER_RESET_ENVIRONMENT: bản mới tự giải nén riêng, không dùng thư mục tạm của bản này
        exe = update_target['path'] or sys.executable
        cmd = [exe, '--after-update', *keep]
    else:
        cmd = [sys.executable, str(Path(__file__).resolve()), '--after-update', *keep]
    subprocess.Popen(cmd, close_fds=True,
                     env=clean_spawn_env(PYINSTALLER_RESET_ENVIRONMENT='1', YTDLP_STUDIO_CLEAN='1'),
                     **spawn_kw)
    stop_tunnel()
    threading.Timer(0.5, lambda: os._exit(0)).start()


# ---------------------------------------------------------------- Cloudflare Tunnel
tunnel = {'proc': None, 'stop': False}


def tunnel_enabled():
    t = config.get('tunnel') or {}
    return bool(t.get('cloudflared') and os.path.isfile(t['cloudflared']) and t.get('credentials'))


def start_tunnel(port):
    """Giữ cloudflared chạy suốt thời gian app chạy; tự bật lại nếu nó bị tắt."""
    t = config['tunnel']
    args = [t['cloudflared'], 'tunnel', '--no-autoupdate', '--credentials-file', t['credentials'],
            'run', '--url', f'http://127.0.0.1:{port}', t['name']]

    def loop():
        while not tunnel['stop']:
            tunnel['proc'] = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                              creationflags=NO_WINDOW)
            tunnel['proc'].wait()
            time.sleep(10)

    threading.Thread(target=loop, daemon=True).start()


def stop_tunnel():
    tunnel['stop'] = True
    if tunnel['proc'] and tunnel['proc'].poll() is None:
        tunnel['proc'].terminate()


def studio_info(port):
    """Trả về (True, studio_version) nếu cổng đang chạy yt-dlp Studio, ngược lại (False, None)."""
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/api/config', timeout=1.5) as r:
            if not r.headers.get('Server', '').startswith('yt-dlp-studio'):
                return False, None
            data = json.load(r)
            return True, str(data.get('studio_version') or '')
    except Exception:
        return False, None


def shutdown_older_instance(port):
    """Tắt tiến trình nền cũ hơn đang giữ cổng để bản mới vừa cập nhật lên thay thế."""
    try:
        req = urllib.request.Request(
            f'http://127.0.0.1:{port}/api/quit', data=b'{}', method='POST',
            headers={'Content-Type': 'application/json', 'X-Studio': '1'})
        with urllib.request.urlopen(req, timeout=2):
            pass
    except Exception:
        return False
    for _ in range(30):
        time.sleep(0.2)
        if port_free(port):
            return True
    return False


def port_free(port):
    """Cổng còn trống không (thử giữ cổng, trả lời ngay).
    Không dùng connect_ex: trên Windows nối vào cổng trống mất ~2 giây mới bị từ chối."""
    with socket.socket() as s:
        try:
            if os.name == 'nt':
                s.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind(('127.0.0.1', port))
        except OSError:
            return False
    return True


def find_port(start=PORT):
    for port in range(start, start + 20):
        if port_free(port):
            return port, False
        ok, running_ver = studio_info(port)
        if ok:
            if running_ver and parse_version(running_ver) < parse_version(STUDIO_VERSION):
                if shutdown_older_instance(port):
                    return port, False
            return port, True
    raise RuntimeError('Không còn cổng trống')


def find_browser():
    if sys.platform == 'darwin':
        candidates = [
            '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
            '/Applications/Brave Browser.app/Contents/MacOS/Brave Browser',
            '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge',
        ]
        return next((p for p in candidates if os.path.isfile(p)), None)
    candidates = [
        os.path.expandvars(r'%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe'),
        os.path.expandvars(r'%ProgramFiles%\Microsoft\Edge\Application\msedge.exe'),
        os.path.expandvars(r'%ProgramFiles%\Google\Chrome\Application\chrome.exe'),
        os.path.expandvars(r'%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe'),
        os.path.expandvars(r'%LocalAppData%\Google\Chrome\Application\chrome.exe'),
        os.path.expandvars(r'%ProgramFiles%\BraveSoftware\Brave-Browser\Application\brave.exe'),
    ]
    return next((p for p in candidates if os.path.isfile(p)), None)


def maximize_window(title_part, timeout=15.0):
    """Phóng to cửa sổ có tiêu đề chứa title_part (Windows). Trình duyệt đang mở sẵn thì bỏ qua cờ
    --start-maximized và nhớ cỡ cũ, nên tìm cửa sổ vừa mở rồi phóng to bằng Windows API. Không thấy thì thôi."""
    if os.name != 'nt':
        return False
    import ctypes
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    found = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def each(hwnd, _):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if title_part in buf.value:
                    found.append(hwnd)
        return True

    end = time.time() + timeout
    while time.time() < end:
        found.clear()
        user32.EnumWindows(proc(each), 0)
        if found:
            for hwnd in found:
                user32.ShowWindow(hwnd, 3)  # SW_MAXIMIZE
            return True
        time.sleep(0.25)
    return False


def dark_titlebar(title):
    """Thanh tiêu đề tối cho cửa sổ có đúng tiêu đề này (DWMWA_USE_IMMERSIVE_DARK_MODE). Lỗi thì bỏ qua."""
    if os.name != 'nt':
        return
    with contextlib.suppress(Exception):
        import ctypes
        from ctypes import wintypes
        hwnd = ctypes.windll.user32.FindWindowW(None, title)
        if hwnd:
            on = ctypes.c_int(1)
            for attr in (20, 19):  # 20: Windows 11 / 10 20H1+, 19: bản Windows 10 cũ hơn
                if ctypes.windll.dwmapi.DwmSetWindowAttribute(
                        wintypes.HWND(hwnd), attr, ctypes.byref(on), ctypes.sizeof(on)) == 0:
                    break


def focus_existing_window(title_prefix='yt-dlp Studio'):
    """Nếu trên màn hình hiện tại đã có cửa sổ yt-dlp Studio đang mở/thu nhỏ thì đưa lên tiền cảnh."""
    if os.name != 'nt':
        return False
    with contextlib.suppress(Exception):
        import ctypes
        from ctypes import wintypes
        user32 = ctypes.windll.user32
        targets = []
        cb_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def _each(hwnd, _):
            if user32.IsWindowVisible(hwnd):
                n = user32.GetWindowTextLengthW(hwnd)
                if n:
                    buf = ctypes.create_unicode_buffer(n + 1)
                    user32.GetWindowTextW(hwnd, buf, n + 1)
                    if buf.value.startswith(title_prefix):
                        targets.append(hwnd)
            return True

        user32.EnumWindows(cb_type(_each), 0)
        if targets:
            hwnd = targets[0]
            user32.ShowWindow(hwnd, 9 if user32.IsIconic(hwnd) else 5)  # SW_RESTORE / SW_SHOW
            user32.SetForegroundWindow(hwnd)
            return True
    return False


def is_webview_dir_locked(webview_dir):
    """Kiểm tra EBWebView/lockfile có đang bị tiến trình msedgewebview2 khác giữ độc quyền hay không."""
    lockfile = Path(webview_dir) / 'EBWebView' / 'lockfile'
    if not lockfile.is_file():
        return False
    if os.name != 'nt':
        return False
    with contextlib.suppress(Exception):
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = k32.CreateFileW(str(lockfile), 0x80000000 | 0x40000000, 0, None, 3, 0, None)
        if handle in (-1, 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF, None):
            return True
        k32.CloseHandle(handle)
    return False


def pick_webview_storage_dir(app_data_dir, force_isolated=False):
    """Chọn thư mục dữ liệu WebView2 không bị khóa (tránh lỗi HRESULT 0x800700AA) và dọn thư mục tạm cũ."""
    root = Path(app_data_dir)
    with contextlib.suppress(OSError):
        for stale in root.glob('webview-*'):
            if stale.is_dir() and not is_webview_dir_locked(stale):
                shutil.rmtree(stale, ignore_errors=True)
    primary = root / 'webview'
    if force_isolated or is_webview_dir_locked(primary):
        return root / f'webview-{os.getpid()}', True
    return primary, False


def native_window(url, isolated_storage=False, monitor_port=None, monitor_interval=2.5):
    """Cửa sổ riêng của app (WebView2 trên Windows, WKWebView/Cocoa trên macOS), mở phóng to; chặn tới khi người dùng đóng cửa sổ.
    Không có pywebview / WebView hoặc WebView2 báo lỗi khởi tạo thì trả False để mở bằng trình duyệt."""
    try:
        import logging
        import webview
    except Exception as e:
        print('Không nạp được pywebview, dùng trình duyệt:', e)
        return False
    webview_dir, is_temp = pick_webview_storage_dir(APP_DATA_DIR, force_isolated=isolated_storage)
    init_failed = [False]
    stop_monitor = threading.Event()
    pw_logger = logging.getLogger('pywebview')
    win_ref = [None]

    class _InitFailTrap(logging.Handler):
        def emit(self, record):
            if 'WebView2 initialization failed' in record.getMessage():
                init_failed[0] = True
                w = win_ref[0]
                if w is not None:
                    with contextlib.suppress(Exception):
                        w.destroy()

    def _watch_backend():
        misses = 0
        need_misses = 1 if monitor_interval < 0.1 else 2
        while not stop_monitor.wait(monitor_interval):
            ok, ver = studio_info(monitor_port)
            if ok and (not ver or ver == STUDIO_VERSION):
                misses = 0
                continue
            misses += 1
            if misses >= need_misses:
                w = win_ref[0]
                if w is not None:
                    with contextlib.suppress(Exception):
                        w.destroy()
                return

    trap = _InitFailTrap()
    pw_logger.addHandler(trap)
    try:
        webview_dir.mkdir(parents=True, exist_ok=True)
        title = f'yt-dlp Studio {STUDIO_VERSION}'
        win = webview.create_window(title, url, width=1440, height=940, min_size=(960, 640),
                                    maximized=True, background_color='#0d1210', text_select=True)
        win_ref[0] = win
        if monitor_port is not None:
            win.events.shown += lambda: threading.Thread(target=_watch_backend, daemon=True).start()
        start_kw = {'private_mode': False, 'storage_path': str(webview_dir)}
        if os.name == 'nt':
            icon = None
            base = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent.parent))
            for cand in (base / 'devscripts' / 'logo.ico', base / 'logo.ico'):
                if cand.is_file():
                    icon = str(cand)
                    break
            win.events.shown += lambda: threading.Thread(target=dark_titlebar, args=(title,), daemon=True).start()
            start_kw['icon'] = icon
            start_kw['gui'] = 'edgechromium'
        webview.start(**start_kw)
        return not init_failed[0]
    except Exception as e:
        import traceback
        print('Không mở được cửa sổ riêng, dùng trình duyệt:', e)
        traceback.print_exc()
        return False
    finally:
        stop_monitor.set()
        pw_logger.removeHandler(trap)
        if is_temp:
            with contextlib.suppress(OSError):
                shutil.rmtree(webview_dir, ignore_errors=True)


def handle_already_running(url, port=PORT, no_window=False, after_update=False):
    """Xử lý khi đã có tiến trình cùng phiên bản giữ cổng: ưu tiên đưa cửa sổ sẵn có lên trước,
    chặn tuyệt đối việc nhân đôi cửa sổ phụ sau tự cập nhật (--after-update)."""
    if no_window:
        return
    tries = 12 if after_update else 2
    for i in range(tries):
        if focus_existing_window():
            return
        if i + 1 < tries:
            time.sleep(0.25)
    if after_update:
        return
    # Dùng lại hồ sơ WebView2 chính (đã ấm) khi không bị khóa: hồ sơ tạm mới mất ~15 giây mới hiện cửa sổ.
    # pick_webview_storage_dir tự chuyển sang thư mục tạm nếu hồ sơ chính đang bị cửa sổ khác giữ.
    if not native_window(url, isolated_storage=False, monitor_port=port):
        open_window(url)


def open_window(url):
    """Mở giao diện thành cửa sổ ứng dụng riêng (Windows) hoặc mở thẳng trình duyệt lên tiền cảnh (macOS)."""
    if sys.platform == 'darwin':
        subprocess.Popen(['open', url])
        return
    browser = find_browser()
    if browser:
        subprocess.Popen([browser, f'--app={url}', '--start-maximized', '--new-window'])
        if os.name == 'nt':
            threading.Thread(target=maximize_window, args=('yt-dlp Studio',), daemon=False).start()
    else:
        webbrowser.open(url)


def watchdog(after_update=False):
    """Tự tắt khi cửa sổ đã đóng và không còn video nào đang tải."""
    idle_since = None
    while True:
        time.sleep(2)
        with jobs_lock:
            seen = clients['seen']
            busy = clients['count'] > 0 or any(
                j['status'] in ('queued', 'starting', 'downloading', 'processing') for j in jobs.values())
        if not seen and after_update and time.monotonic() - BOOT_TIME > 90:
            seen = True
        if busy or not seen:
            idle_since = None
        elif idle_since is None:
            idle_since = time.time()
        elif time.time() - idle_since > 8:
            os._exit(0)


def main():
    # Đảm bảo thư mục dữ liệu tồn tại ngay khi khởi động; bản đóng gói không có console ghi log vào startup.log để dễ chẩn đoán.
    log_stream = None
    with contextlib.suppress(OSError):
        APP_DATA_DIR.mkdir(parents=True, exist_ok=True)
        if sys.stdout is None or sys.stderr is None:
            log_path = APP_DATA_DIR / 'startup.log'
            mode = 'w' if (log_path.is_file() and log_path.stat().st_size > 262144) else 'a'
            log_stream = open(log_path, mode, encoding='utf-8', buffering=1)
    for name in ('stdout', 'stderr'):
        if getattr(sys, name) is None:
            setattr(sys, name, log_stream or open(os.devnull, 'w', encoding='utf-8'))
        else:
            # App khác bật nền với stdout là NUL / ống: Windows dùng cp1252, in chữ "đ" làm sập app.
            with contextlib.suppress(Exception):
                getattr(sys, name).reconfigure(encoding='utf-8', errors='replace')

    if '--smoke-test' in sys.argv:
        if not (BASE_DIR / 'index.html').is_file() or not (BASE_DIR / 'login.html').is_file():
            raise RuntimeError(f'Missing GUI HTML in {BASE_DIR}')
        if not inpaint.worker_script_path().is_file():
            raise RuntimeError(f'Missing ProPainter worker script in {BASE_DIR}')
        if not inpaint.upscale_worker_script_path().is_file():
            raise RuntimeError(f'Missing Upscale worker script in {BASE_DIR}')
        import Cryptodome  # noqa: F401
        import brotli  # noqa: F401
        import certifi as _cf
        import curl_cffi  # noqa: F401
        import mutagen  # noqa: F401
        import websockets  # noqa: F401
        import webview  # noqa: F401
        import yt_dlp_ejs  # noqa: F401
        if not os.path.isfile(_cf.where()):
            raise RuntimeError('Missing certifi CA bundle')
        if sys.platform == 'darwin':
            import AppKit  # noqa: F401
            import Foundation  # noqa: F401
            import WebKit  # noqa: F401
            import objc  # noqa: F401
            import webview.platforms.cocoa  # noqa: F401
            for req_bin in ('ffmpeg', 'ffprobe', 'deno'):
                found = shutil.which(req_bin)
                if not found or not _mac_bin_usable(Path(found), '--version' if req_bin == 'deno' else '-version'):
                    raise RuntimeError(f'Missing or unusable bundled macOS tool: {req_bin} ({found})')
        print(f'yt-dlp-studio {STUDIO_VERSION} ({YTDLP_VERSION}) OK on {sys.platform}/{platform.machine()}')
        return

    if '--set-password' in sys.argv:
        # yt-dlp-studio.exe --set-password "mật khẩu mới"
        set_password(sys.argv[sys.argv.index('--set-password') + 1])
        return

    after_update = '--after-update' in sys.argv
    if after_update:
        # Chờ bản cũ nhả cổng trước khi mở máy chủ mới
        for _ in range(50):
            if port_free(PORT):
                break
            time.sleep(0.2)

    port, already = find_port()
    url = f'http://127.0.0.1:{port}'
    # --background: chạy nền khi khởi động Windows, không mở cửa sổ
    no_window = '--no-browser' in sys.argv or '--background' in sys.argv
    if already:
        handle_already_running(url, port=port, no_window=no_window, after_update=after_update)
        return
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    print(f'yt-dlp Studio {STUDIO_VERSION} đang chạy tại {url}')
    threading.Thread(target=update_loop, daemon=True).start()
    threading.Thread(target=ensure_tools, daemon=True).start()
    if tunnel_enabled():
        # Có tunnel: chạy liên tục để truy cập được từ xa, không tự tắt khi đóng cửa sổ
        start_tunnel(port)
    elif not no_window:
        threading.Thread(target=watchdog, args=(after_update,), daemon=True).start()
    if no_window:
        with contextlib.suppress(KeyboardInterrupt):
            server.serve_forever()
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # Cửa sổ riêng: đóng cửa sổ mà không còn việc nền / tunnel thì thoát ngay để nhả khóa WebView2 & cổng 8765.
    if native_window(url):
        if not tunnel_enabled() and not has_active_jobs():
            os._exit(0)
        with jobs_lock:
            clients['seen'] = True
        while True:
            time.sleep(3600)
    if not after_update:
        open_window(url)
    with contextlib.suppress(KeyboardInterrupt):
        while True:
            time.sleep(3600)


if __name__ == '__main__':
    main()
