"""Quản lý file đã tải và các thiết lập hệ thống của yt-dlp Studio."""
import contextlib
import ctypes
import fnmatch
import hashlib
import mimetypes
import os
import plistlib
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

if sys.platform == 'win32':
    from ctypes import wintypes

NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
VIDEO_EXTS = {'.mp4', '.mkv', '.webm', '.mov', '.avi', '.flv', '.m4v', '.ts'}
AUDIO_EXTS = {'.mp3', '.m4a', '.opus', '.ogg', '.wav', '.flac', '.aac', '.weba'}
LEFTOVER_PATTERNS = ('*.part', '*.part-Frag*', '*.ytdl', '*.temp.*')
MAX_FILES = 3000
MAX_DEPTH = 3
# Thư mục hệ thống không bao giờ quét (Thùng rác, dữ liệu hệ thống…)
SKIP_DIRS = {
    '$recycle.bin', 'system volume information', 'windows', 'program files',
    'program files (x86)', 'programdata', 'appdata', 'node_modules',
    'library', 'system', 'applications', 'volumes',
}


def _skip_dir(name):
    return name.startswith(('.', '$')) or name.lower() in SKIP_DIRS


def unsafe_folder(path):
    """Lý do không nên dùng path làm thư mục lưu (cả ổ đĩa, thư mục Windows…), hoặc None."""
    p = Path(path)
    resolved = p.resolve()
    if p.anchor and resolved == Path(p.anchor).resolve():
        ex = str(Path.home() / 'Downloads' / 'yt-dlp') if sys.platform == 'darwin' else f'{p.anchor}Downloads\\yt-dlp'
        return (f'Không nên lưu thẳng vào cả ổ {p.anchor}: thư viện sẽ quét và hiện mọi video, nhạc trên ổ (dễ xoá nhầm). '
                f'Hãy chọn hoặc tạo một thư mục riêng, ví dụ {ex}')
    if sys.platform == 'darwin':
        if resolved == Path.home().resolve():
            ex = Path.home() / 'Downloads' / 'yt-dlp'
            return f'Không nên lưu thẳng vào thư mục người dùng: hãy chọn thư mục riêng, ví dụ {ex}'
        if {x.lower() for x in resolved.parts[1:2]} & {'system', 'library', 'applications', 'usr', 'bin', 'sbin', 'private'}:
            return 'Không thể lưu vào thư mục hệ thống của macOS'
        return None
    parts = {x.lower() for x in p.parts[1:2]}
    if parts & {'windows', 'program files', 'program files (x86)', 'programdata'}:
        return 'Không thể lưu vào thư mục hệ thống của Windows'
    return None


mimetypes.add_type('video/x-matroska', '.mkv')
mimetypes.add_type('audio/ogg', '.opus')
mimetypes.add_type('audio/mp4', '.m4a')


# ---------------------------------------------------------------- Đường dẫn an toàn
def resolve_in(root, rel):
    """Trả về đường dẫn tuyệt đối của rel nằm TRONG root, hoặc None nếu thoát ra ngoài."""
    if not rel or '\0' in rel:
        return None
    root_path = Path(root).resolve()
    target = (root_path / rel).resolve()
    if target != root_path and root_path not in target.parents:
        return None
    return target


# ---------------------------------------------------------------- Danh sách file
def list_files(root):
    root_path = Path(root)
    files = []
    if not root_path.is_dir():
        return files
    for dirpath, dirnames, filenames in os.walk(root_path):
        depth = len(Path(dirpath).relative_to(root_path).parts)
        dirnames[:] = [d for d in dirnames if not _skip_dir(d)] if depth < MAX_DEPTH else []
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            kind = 'video' if ext in VIDEO_EXTS else 'audio' if ext in AUDIO_EXTS else None
            if not kind or '.temp.' in name or name.endswith('.part'):
                continue
            full = Path(dirpath) / name
            try:
                st = full.stat()
            except OSError:
                continue
            files.append({
                'path': full.relative_to(root_path).as_posix(),
                'name': name,
                'folder': Path(dirpath).relative_to(root_path).as_posix() if depth else '',
                'kind': kind,
                'ext': ext[1:],
                'size': st.st_size,
                'mtime': st.st_mtime,
                # macOS: st_birthtime, Windows: st_ctime = lúc file được tạo trên máy = lúc tải về
                'added': getattr(st, 'st_birthtime', st.st_ctime),
                'full_path': str(full),
                'dir_path': str(full.parent),
                'playable': ext in ('.mp4', '.webm', '.m4v', '.mp3', '.m4a', '.opus', '.ogg', '.wav', '.flac', '.aac'),
            })
            if len(files) >= MAX_FILES:
                return files
    return files


def disk_info(root):
    try:
        check = str(root)
        while check and not os.path.exists(check):
            parent = os.path.dirname(check)
            if parent == check:
                break
            check = parent
        anchor = Path(root).anchor or str(root)
        usage = shutil.disk_usage(check if check and os.path.exists(check) else '.')
        drive = 'Macintosh HD' if sys.platform == 'darwin' and anchor == '/' else anchor
        return {'total': usage.total, 'free': usage.free, 'drive': drive}
    except OSError:
        return {}


def leftovers(root):
    root_path = Path(root)
    if not root_path.is_dir():
        return []
    found = []
    # Chỉ quét như Thư viện (tối đa 3 cấp, bỏ thư mục hệ thống) để không bao giờ bị treo
    for dirpath, dirnames, filenames in os.walk(root_path):
        depth = len(Path(dirpath).relative_to(root_path).parts)
        dirnames[:] = [d for d in dirnames if not _skip_dir(d)] if depth < MAX_DEPTH else []
        for name in filenames:
            if any(fnmatch.fnmatch(name, pat) for pat in LEFTOVER_PATTERNS):
                found.append(Path(dirpath) / name)
    return sorted(found)


# ---------------------------------------------------------------- Ảnh thu nhỏ
def thumbnail(file_path, cache_dir):
    """Tạo (hoặc lấy từ cache) ảnh JPG thu nhỏ bằng ffmpeg. Trả về đường dẫn ảnh hoặc None."""
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        return None
    st = file_path.stat()
    key = hashlib.sha1(f'{file_path}|{st.st_size}|{st.st_mtime}'.encode()).hexdigest()
    out = Path(cache_dir) / f'{key}.jpg'
    if out.exists():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    is_audio = file_path.suffix.lower() in AUDIO_EXTS
    # Video: lấy khung hình ở giây thứ 3; âm thanh: lấy ảnh bìa đã nhúng (nếu có)
    seek = [] if is_audio else ['-ss', '3']
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', *seek, '-i', str(file_path),
           '-map', '0:v:0', '-frames:v', '1', '-vf', 'scale=480:-2', '-q:v', '4', '-y', str(out)]
    try:
        subprocess.run(cmd, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=NO_WINDOW)
        if not out.exists() and seek:  # video ngắn hơn 3 giây
            cmd.remove('-ss')
            cmd.remove('3')
            subprocess.run(cmd, timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out if out.exists() else None


# ---------------------------------------------------------------- Xoá vào Thùng rác
if sys.platform == 'win32':
    class _SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ('hwnd', wintypes.HWND), ('wFunc', wintypes.UINT), ('pFrom', wintypes.LPCWSTR),
            ('pTo', wintypes.LPCWSTR), ('fFlags', ctypes.c_uint16), ('fAnyOperationsAborted', wintypes.BOOL),
            ('hNameMappings', ctypes.c_void_p), ('lpszProgressTitle', wintypes.LPCWSTR),
        ]


def send_to_recycle_bin(paths):
    """Đưa file vào Thùng rác (khôi phục được). Trả về True nếu thành công."""
    if not paths:
        return True
    if sys.platform == 'win32':
        FO_DELETE, FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 3, 0x4, 0x10, 0x40, 0x400
        op = _SHFILEOPSTRUCTW(
            wFunc=FO_DELETE,
            pFrom='\0'.join(str(p) for p in paths) + '\0',  # danh sách kết thúc bằng 2 ký tự null
            fFlags=FOF_SILENT | FOF_NOCONFIRMATION | FOF_ALLOWUNDO | FOF_NOERRORUI,
        )
        return ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op)) == 0 and not op.fAnyOperationsAborted
    if sys.platform == 'darwin':
        with contextlib.suppress(Exception):
            from Foundation import NSURL, NSFileManager
            fm = NSFileManager.defaultManager()
            if all(fm.trashItemAtURL_resultingItemURL_error_(NSURL.fileURLWithPath_(str(p)), None, None)[0] for p in paths):
                return True
        trash_dir = Path.home() / '.Trash'
        try:
            trash_dir.mkdir(parents=True, exist_ok=True)
            for p in paths:
                src = Path(p)
                dst = trash_dir / src.name
                if dst.exists():
                    dst = trash_dir / f'{src.stem} {int(time.time())}{src.suffix}'
                shutil.move(str(src), str(dst))
            return True
        except OSError:
            return False
    return False


# ---------------------------------------------------------------- Đổi tên & Chuẩn hoá tên file ngắn gọn (chuẩn Zalo / Windows / macOS)
INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_SOCIAL_METRIC_PREFIX = re.compile(
    r'^\s*(?:[\d.,]+\s*[KMBTkmbt]?\s*'
    r'(?:views?|lượt\s*xem|reactions?|cảm\s*xúc|likes?|lượt\s*thích|'
    r'comments?|bình\s*luận|shares?|lượt\s*chia\s*sẻ|plays?)\s*'
    r'(?:[·•|｜\-–—/:：,]+\s*)?)+',
    re.IGNORECASE,
)
_TRAILING_ID_TAG = re.compile(r'(?:\s*\[[A-Za-z0-9_-]{5,32}\])+\s*$')
_HASHTAG_TOKEN = re.compile(r'(?:^|\s)#[\w\d_]+', re.UNICODE)
_MULTI_DASH = re.compile(r'(?:\s*-\s*){2,}')


def needs_stem_cleanup(stem: str, max_chars: int = 52) -> bool:
    """Kiểm tra tên file có quá dài, chứa emoji 4-byte, ký tự fullwidth, hoặc tiền tố view/reaction MXH hay không."""
    s = str(stem or '').strip()
    if not s or len(s) > max_chars:
        return True
    if unicodedata.normalize('NFC', s) != s:
        return True
    if INVALID_NAME.search(s) or _SOCIAL_METRIC_PREFIX.match(s):
        return True
    for ch in s:
        cp = ord(ch)
        if cp > 0xFFFF or (0xFF00 <= cp <= 0xFFEF):
            return True
        cat = unicodedata.category(ch)
        if cat.startswith(('So', 'Cs', 'Cf', 'Cc')):
            return True
    return False


def sanitize_video_stem(raw_title: str, max_chars: int = 48, fallback: str = 'Video') -> str:
    """Làm sạch tiêu đề MXH thành tên file ngắn gọn, chuẩn NFC, không emoji/fullwidth, không cắt cụt giữa từ:
    đảm bảo gửi/tải qua Zalo, Messenger, Windows Explorer, iPhone, Android không bao giờ lỗi đường dẫn."""
    text = unicodedata.normalize('NFKC', str(raw_title or ''))
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\r', ' ').replace('\n', ' ').replace('\t', ' ').strip()
    text = _TRAILING_ID_TAG.sub('', text).strip()

    for _ in range(3):
        nxt = _SOCIAL_METRIC_PREFIX.sub('', text).lstrip(' ·•|｜-–—/:：,!?.')
        if nxt == text:
            break
        text = nxt

    no_tags = _HASHTAG_TOKEN.sub(' ', text).strip()
    if any(ch.isalnum() for ch in no_tags):
        text = no_tags
    else:
        text = text.replace('#', ' ')

    for sep in ('–', '—', '−', '|', '·', '•'):
        text = text.replace(sep, ' - ')

    out_chars: list[str] = []
    for ch in text:
        if ord(ch) > 0xFFFF:
            out_chars.append(' ')
            continue
        cat = unicodedata.category(ch)
        if cat.startswith('L') or cat == 'Nd' or ch in ' -_,.%()':
            out_chars.append(ch)
        else:
            out_chars.append(' ')

    cleaned = ''.join(out_chars)
    cleaned = _MULTI_DASH.sub(' - ', cleaned)
    cleaned = ' '.join(cleaned.split()).strip(' .-_,' )

    limit = max(16, int(max_chars))
    if len(cleaned) > limit:
        window = cleaned[:limit + 1]
        min_cut = max(12, limit // 2)
        cut = max(window.rfind(' '), window.rfind('_'), window.rfind('-'))
        if cut >= min_cut:
            cleaned = window[:cut]
        else:
            cleaned = cleaned[:limit]
        cleaned = cleaned.rstrip(' -_,.;:(')

    cleaned = unicodedata.normalize('NFC', cleaned).strip(' .-_')
    return cleaned or fallback


def rename(file_path, new_name):
    new_name = INVALID_NAME.sub('', (new_name or '').strip()).rstrip('. ')
    if not new_name:
        raise ValueError('Tên mới không hợp lệ')
    if not new_name.lower().endswith(file_path.suffix.lower()):
        new_name += file_path.suffix
    target = file_path.with_name(new_name)
    if target.exists():
        raise ValueError('Đã có file trùng tên')
    file_path.rename(target)
    return target


# ---------------------------------------------------------------- Hộp chọn thư mục
def pick_folder(initial=''):
    """Mở hộp chọn thư mục của Windows / macOS (nổi trên cùng). Trả về đường dẫn, hoặc '' nếu bấm Huỷ."""
    if sys.platform == 'darwin':
        script = 'POSIX path of (choose folder with prompt "Chọn thư mục lưu video"'
        if initial and os.path.isdir(str(initial)):
            esc = str(initial).replace('\\', '\\\\').replace('"', '\\"')
            script += f' default location (POSIX file "{esc}")'
        script += ')'
        try:
            r = subprocess.run(['osascript', '-e', script], capture_output=True, timeout=900)
        except (OSError, subprocess.TimeoutExpired):
            return ''
        if r.returncode != 0:
            return ''
        out = r.stdout.decode('utf-8', 'replace').strip()
        return out.rstrip('/') if out != '/' else out
    if sys.platform != 'win32':
        return ''
    initial = str(initial or '').replace('\'', '\'\'')
    script = '; '.join([
        'Add-Type -AssemblyName System.Windows.Forms',
        '[Console]::OutputEncoding = [Text.Encoding]::UTF8',
        '$d = New-Object System.Windows.Forms.FolderBrowserDialog',
        '$d.Description = \'Chọn thư mục lưu video\'',
        '$d.ShowNewFolderButton = $true',
        f'if (Test-Path -LiteralPath \'{initial}\') {{ $d.SelectedPath = \'{initial}\' }}',
        '$owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true; ShowInTaskbar = $false}',
        'if ($d.ShowDialog($owner) -eq \'OK\') { $d.SelectedPath }',
    ])
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-STA', '-Command', script], capture_output=True,
                           timeout=900, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return ''
    return r.stdout.decode('utf-8', 'replace').strip()


def pick_videos(initial=''):
    """Mở hộp chọn 1 hoặc nhiều file video trên Windows / macOS. Trả về danh sách đường dẫn tuyệt đối."""
    if sys.platform == 'darwin':
        loc = ''
        if initial and os.path.isdir(str(initial)):
            esc = str(initial).replace('\\', '\\\\').replace('"', '\\"')
            loc = f' default location (POSIX file "{esc}")'
        script = (
            'set theFiles to (choose file of type {"public.movie", "mp4", "mov", "mkv", "webm", "avi", "m4v"}'
            f' with prompt "Chọn video từ máy để nâng nét AI 2K/4K"{loc} with multiple selections allowed)\n'
            'set outList to {}\n'
            'repeat with f in theFiles\n'
            '  set end of outList to POSIX path of f\n'
            'end repeat\n'
            'set AppleScript\'s text item delimiters to linefeed\n'
            'return outList as text'
        )
        try:
            r = subprocess.run(['osascript', '-e', script], capture_output=True, timeout=900)
        except (OSError, subprocess.TimeoutExpired):
            return []
        if r.returncode != 0:
            return []
        raw = r.stdout.decode('utf-8', 'replace').splitlines()
        return [p.strip() for p in raw if p.strip() and os.path.isfile(p.strip())]

    if sys.platform != 'win32':
        return []
    init_escaped = str(initial or '').replace('\'', '\'\'')
    script = '; '.join([
        'Add-Type -AssemblyName System.Windows.Forms',
        '[Console]::OutputEncoding = [Text.Encoding]::UTF8',
        '$d = New-Object System.Windows.Forms.OpenFileDialog',
        '$d.Title = \'Chọn video từ máy để nâng nét AI 2K/4K · 60fps\'',
        '$d.Multiselect = $true',
        '$d.Filter = \'Video (*.mp4;*.mov;*.mkv;*.webm;*.avi;*.m4v;*.ts;*.flv)|*.mp4;*.mov;*.mkv;*.webm;*.avi;*.m4v;*.ts;*.flv|Tất cả file (*.*)|*.*\'',
        f'if (Test-Path -LiteralPath \'{init_escaped}\') {{ $d.InitialDirectory = \'{init_escaped}\' }}',
        '$owner = New-Object System.Windows.Forms.Form -Property @{TopMost = $true; ShowInTaskbar = $false}',
        'if ($d.ShowDialog($owner) -eq \'OK\') { $d.FileNames | ForEach-Object { Write-Output $_ } }',
    ])
    try:
        r = subprocess.run(['powershell', '-NoProfile', '-STA', '-Command', script], capture_output=True,
                           timeout=900, creationflags=NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        return []
    raw = r.stdout.decode('utf-8', 'replace').splitlines()
    return [p.strip() for p in raw if p.strip() and os.path.isfile(p.strip())]


# ---------------------------------------------------------------- Khởi động cùng máy (Windows / macOS)
RUN_KEY = r'Software\Microsoft\Windows\CurrentVersion\Run'
RUN_NAME = 'yt-dlp Studio'
MAC_PLIST = Path.home() / 'Library' / 'LaunchAgents' / 'asia.luangroup.ytdlp-studio.plist'


def autostart_supported():
    return getattr(sys, 'frozen', False) and sys.platform in ('win32', 'darwin')


def autostart_enabled():
    if sys.platform == 'darwin':
        try:
            data = plistlib.loads(MAC_PLIST.read_bytes())
            args = data.get('ProgramArguments') or []
            return bool(args) and args[0] == sys.executable
        except Exception:
            return False
    if sys.platform != 'win32':
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            value, _ = winreg.QueryValueEx(key, RUN_NAME)
            return os.path.normcase(sys.executable) in os.path.normcase(value)
    except OSError:
        return False


def autostart_points_elsewhere():
    """Mục khởi động cùng máy trỏ tới file cũ cùng thư mục, đã mất vì bị đổi tên khi cập nhật."""
    if sys.platform == 'darwin':
        try:
            data = plistlib.loads(MAC_PLIST.read_bytes())
            prog = (data.get('ProgramArguments') or [''])[0]
            return bool(prog) and prog != sys.executable and not os.path.exists(prog)
        except Exception:
            return False
    if sys.platform != 'win32':
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            value, _ = winreg.QueryValueEx(key, RUN_NAME)
    except OSError:
        return False
    path = value.split('"')[1] if value.startswith('"') and value.count('"') >= 2 else value.split(' ')[0]
    if os.path.normcase(path) == os.path.normcase(sys.executable) or os.path.exists(path):
        return False
    return os.path.normcase(os.path.dirname(path)) == os.path.normcase(os.path.dirname(sys.executable))


def set_autostart(enabled):
    if sys.platform == 'darwin':
        if enabled:
            MAC_PLIST.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                'Label': 'asia.luangroup.ytdlp-studio',
                'ProgramArguments': [sys.executable, '--background'],
                'RunAtLoad': True,
            }
            MAC_PLIST.write_bytes(plistlib.dumps(payload))
        else:
            with contextlib.suppress(FileNotFoundError):
                MAC_PLIST.unlink()
        return
    if sys.platform != 'win32':
        return
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, RUN_NAME, 0, winreg.REG_SZ, f'"{sys.executable}" --background')
        else:
            with contextlib.suppress(FileNotFoundError):
                winreg.DeleteValue(key, RUN_NAME)
