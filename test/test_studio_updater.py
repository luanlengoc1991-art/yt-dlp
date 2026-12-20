#!/usr/bin/env python3

import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parent.parent
GUI_DIR = ROOT_DIR / 'gui'
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))

import server as studio_server


class _FakeHTTPResponse(io.BytesIO):
    def __init__(self, payload: bytes, headers: dict | None = None):
        super().__init__(payload)
        self.headers = headers or {'Content-Length': str(len(payload))}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class TestStudioUpdater(unittest.TestCase):
    def setUp(self):
        self._orig_update = dict(studio_server.update)
        self._orig_target = dict(studio_server.update_target)
        studio_server.update.update(
            status='idle', latest=None, notes='', progress=0, error=None, checked_at=0,
        )
        studio_server.update_target['path'] = None

    def tearDown(self):
        studio_server.update.clear()
        studio_server.update.update(self._orig_update)
        studio_server.update_target.clear()
        studio_server.update_target.update(self._orig_target)

    def test_fetch_manifest_uses_no_cache_and_fallback(self):
        seen_requests = []

        def fake_urlopen(req, timeout=15):
            seen_requests.append(req)
            if len(seen_requests) == 1:
                raise OSError('primary edge offline')
            body = json.dumps({'version': '9.9.9'}).encode('utf-8')
            return _FakeHTTPResponse(body)

        with mock.patch.object(studio_server.urllib.request, 'urlopen', side_effect=fake_urlopen):
            data = studio_server.fetch_manifest()

        self.assertEqual(data['version'], '9.9.9')
        self.assertEqual(len(seen_requests), 2)
        first_headers = {k.lower(): v for k, v in seen_requests[0].header_items()}
        self.assertIn('no-store', first_headers.get('cache-control', ''))
        self.assertEqual(first_headers.get('pragma'), 'no-cache')
        self.assertIn('t=', seen_requests[0].full_url)

    def test_windows_frozen_update_renames_versioned_exe_and_restarts(self):
        payload = b'MZ-NEW-STUDIO-BINARY'
        sha = hashlib.sha256(payload).hexdigest()
        manifest = {
            'version': '9.9.9',
            'notes': 'Instant sync test',
            'url': 'https://ytdlp.luangroup.asia/yt-dlp-studio.exe',
            'sha256': sha,
            'size': len(payload),
        }

        with tempfile.TemporaryDirectory() as tmp:
            old_exe = Path(tmp) / 'yt-dlp-studio-1.6.3.exe'
            old_exe.write_bytes(b'MZ-OLD')
            timers = []

            class FakeTimer:
                def __init__(self, delay, fn):
                    self.delay = delay
                    self.fn = fn
                    timers.append(self)

                def start(self):
                    pass

            with (
                mock.patch.object(studio_server, 'fetch_manifest', return_value=manifest),
                mock.patch.object(
                    studio_server.urllib.request, 'urlopen',
                    side_effect=lambda req, timeout=90: _FakeHTTPResponse(payload),
                ),
                mock.patch.object(studio_server.sys, 'frozen', True, create=True),
                mock.patch.object(studio_server.sys, 'platform', 'win32'),
                mock.patch.object(studio_server.sys, 'executable', str(old_exe)),
                mock.patch.object(studio_server, 'has_active_jobs', return_value=False),
                mock.patch.object(studio_server.threading, 'Timer', FakeTimer),
            ):
                studio_server.check_update(apply_now=True)

            expected_new = Path(tmp) / 'yt-dlp-studio-9.9.9.exe'
            self.assertEqual(studio_server.update['status'], 'ready')
            self.assertEqual(studio_server.update_target['path'], str(expected_new))
            self.assertTrue(expected_new.is_file())
            self.assertEqual(expected_new.read_bytes(), payload)
            self.assertEqual(len(timers), 1)
            self.assertIs(timers[0].fn, studio_server.restart_into_new_version)

    def test_windows_frozen_update_rejects_bad_sha256(self):
        payload = b'CORRUPTED-BINARY'
        manifest = {
            'version': '9.9.9',
            'url': 'https://ytdlp.luangroup.asia/yt-dlp-studio.exe',
            'sha256': '0' * 64,
            'size': len(payload),
        }

        with tempfile.TemporaryDirectory() as tmp:
            old_exe = Path(tmp) / 'yt-dlp-studio-1.6.3.exe'
            old_exe.write_bytes(b'MZ-SAFE')

            with (
                mock.patch.object(studio_server, 'fetch_manifest', return_value=manifest),
                mock.patch.object(
                    studio_server.urllib.request, 'urlopen',
                    side_effect=lambda req, timeout=90: _FakeHTTPResponse(payload),
                ),
                mock.patch.object(studio_server.sys, 'frozen', True, create=True),
                mock.patch.object(studio_server.sys, 'platform', 'win32'),
                mock.patch.object(studio_server.sys, 'executable', str(old_exe)),
            ):
                studio_server.check_update(apply_now=True)

            self.assertEqual(studio_server.update['status'], 'error')
            self.assertEqual(old_exe.read_bytes(), b'MZ-SAFE')

    def test_macos_readonly_dmg_installs_into_applications(self):
        payload = b'PK-MAC-ZIP'
        sha = hashlib.sha256(payload).hexdigest()
        manifest = {
            'version': '9.9.9',
            'macos': {
                'url': 'https://ytdlp.luangroup.asia/yt-dlp-studio-macos.zip',
                'sha256': sha,
                'size': len(payload),
            },
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp)
            dmg_bundle = tmp_root / 'Volumes' / 'yt-dlp Studio' / 'yt-dlp Studio.app'
            dmg_exe = dmg_bundle / 'Contents' / 'MacOS' / 'yt-dlp-studio'
            dmg_exe.parent.mkdir(parents=True, exist_ok=True)
            dmg_exe.write_bytes(b'OLD-MAC')
            fake_home = tmp_root / 'home'
            fake_app_data = tmp_root / 'appdata'

            def fake_access(path, mode):
                p_str = str(path)
                if 'Volumes' in p_str or p_str in ('/Applications', '\\Applications'):
                    return False
                return os.path.exists(path)

            def fake_run(cmd, *args, **kwargs):
                if cmd[0] == 'ditto':
                    stage_dir = Path(cmd[-1])
                    staged_bin = stage_dir / 'yt-dlp Studio.app' / 'Contents' / 'MacOS' / 'yt-dlp-studio'
                    staged_bin.parent.mkdir(parents=True, exist_ok=True)
                    staged_bin.write_bytes(b'NEW-MAC')
                return subprocess.CompletedProcess(cmd, 0)

            import subprocess
            with (
                mock.patch.object(studio_server, 'fetch_manifest', return_value=manifest),
                mock.patch.object(
                    studio_server.urllib.request, 'urlopen',
                    side_effect=lambda req, timeout=120: _FakeHTTPResponse(payload),
                ),
                mock.patch.object(studio_server.sys, 'frozen', True, create=True),
                mock.patch.object(studio_server.sys, 'platform', 'darwin'),
                mock.patch.object(studio_server.platform, 'machine', return_value='arm64'),
                mock.patch.object(studio_server.sys, 'executable', str(dmg_exe)),
                mock.patch.object(studio_server, 'mac_app_bundle', return_value=dmg_bundle),
                mock.patch.object(studio_server, 'APP_DATA_DIR', fake_app_data),
                mock.patch.object(studio_server.Path, 'home', return_value=fake_home),
                mock.patch.object(studio_server.os, 'access', side_effect=fake_access),
                mock.patch.object(studio_server.subprocess, 'run', side_effect=fake_run),
                mock.patch.object(studio_server, 'has_active_jobs', return_value=True),
            ):
                studio_server.check_update(apply_now=True)

            installed_bin = (
                fake_home / 'Applications' / 'yt-dlp Studio.app' / 'Contents' / 'MacOS' / 'yt-dlp-studio'
            )
            self.assertEqual(studio_server.update['status'], 'ready')
            self.assertTrue(installed_bin.is_file())
            self.assertEqual(installed_bin.read_bytes(), b'NEW-MAC')
            self.assertEqual(studio_server.update_target['path'], str(installed_bin))

    def test_configure_ca_bundle_overwrites_stale_mei_cert_paths(self):
        dead_ca = r'C:\Users\ADMIN\AppData\Local\Temp\_MEI338002\certifi\cacert.pem'
        with tempfile.TemporaryDirectory() as tmp:
            fake_app_data = Path(tmp) / 'yt-dlp-studio'
            fake_src_ca = Path(tmp) / 'bundled_cacert.pem'
            fake_src_ca.write_bytes(b'-----BEGIN CERTIFICATE-----\nFAKE\n-----END CERTIFICATE-----\n')
            env_patch = {
                'SSL_CERT_FILE': dead_ca,
                'REQUESTS_CA_BUNDLE': dead_ca,
                'CURL_CA_BUNDLE': dead_ca,
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(studio_server, 'APP_DATA_DIR', fake_app_data),
            ):
                resolved = studio_server.configure_ca_bundle(source_ca=str(fake_src_ca))
                self.assertTrue(os.path.isfile(resolved))
                self.assertNotIn('_MEI', resolved)
                for key in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE'):
                    self.assertEqual(os.environ.get(key), resolved)

                spawn_env = studio_server.clean_spawn_env()
                for key in ('SSL_CERT_FILE', 'REQUESTS_CA_BUNDLE', 'CURL_CA_BUNDLE'):
                    self.assertNotIn('_MEI', spawn_env.get(key, ''))

    def test_pick_webview_storage_dir_isolates_when_locked_and_cleans_stale(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_app_data = Path(tmp) / 'yt-dlp-studio'
            primary = fake_app_data / 'webview'
            lockfile = primary / 'EBWebView' / 'lockfile'
            lockfile.parent.mkdir(parents=True, exist_ok=True)
            lockfile.write_bytes(b'')

            stale = fake_app_data / 'webview-999999'
            (stale / 'EBWebView').mkdir(parents=True, exist_ok=True)
            (stale / 'EBWebView' / 'lockfile').write_bytes(b'')

            chosen, is_temp = studio_server.pick_webview_storage_dir(fake_app_data, force_isolated=False)
            self.assertEqual(chosen, primary)
            self.assertFalse(is_temp)
            self.assertFalse(stale.exists())

            chosen_iso, is_temp_iso = studio_server.pick_webview_storage_dir(fake_app_data, force_isolated=True)
            self.assertNotEqual(chosen_iso, primary)
            self.assertTrue(is_temp_iso)

            if os.name == 'nt':
                import ctypes
                from ctypes import wintypes
                k32 = ctypes.windll.kernel32
                k32.CreateFileW.restype = wintypes.HANDLE
                k32.CloseHandle.argtypes = [wintypes.HANDLE]
                handle = k32.CreateFileW(str(lockfile), 0x80000000 | 0x40000000, 0, None, 3, 0, None)
                self.assertNotIn(handle, (-1, 0xFFFFFFFFFFFFFFFF, None))
                try:
                    self.assertTrue(studio_server.is_webview_dir_locked(primary))
                    chosen_locked, is_temp_locked = studio_server.pick_webview_storage_dir(
                        fake_app_data, force_isolated=False,
                    )
                    self.assertNotEqual(chosen_locked, primary)
                    self.assertTrue(is_temp_locked)
                finally:
                    k32.CloseHandle(handle)

    def test_native_window_falls_back_when_webview2_logs_init_failure(self):
        import logging
        import types

        with tempfile.TemporaryDirectory() as tmp:
            fake_app_data = Path(tmp) / 'yt-dlp-studio'
            destroyed = []

            class _FakeEvents:
                def __init__(self):
                    self.shown = []

                def __iadd__(self, cb):
                    self.shown.append(cb)
                    return self

            class _FakeWin:
                def __init__(self):
                    self.events = types.SimpleNamespace(shown=_FakeEvents())

                def destroy(self):
                    destroyed.append(True)

            fake_win = _FakeWin()

            def fake_start(**kwargs):
                logging.getLogger('pywebview').error(
                    'WebView2 initialization failed with exception:\n (0x800700AA): The requested resource is in use.',
                )

            fake_webview = types.SimpleNamespace(
                create_window=lambda *a, **kw: fake_win,
                start=fake_start,
            )
            with (
                mock.patch.object(studio_server, 'APP_DATA_DIR', fake_app_data),
                mock.patch.dict(studio_server.sys.modules, {'webview': fake_webview}),
            ):
                ok = studio_server.native_window('http://127.0.0.1:8765', isolated_storage=True)
                self.assertFalse(ok)
                self.assertTrue(destroyed)

    def test_restart_into_new_version_is_single_flight(self):
        popen_calls = []
        timers = []

        class FakeTimer:
            def __init__(self, delay, fn):
                timers.append((delay, fn))

            def start(self):
                pass

        if hasattr(studio_server, '_restart_started'):
            studio_server._restart_started.clear()
        try:
            with (
                mock.patch.object(studio_server.subprocess, 'Popen', side_effect=lambda *a, **kw: popen_calls.append(a[0])),
                mock.patch.object(studio_server, 'stop_tunnel'),
                mock.patch.object(studio_server.threading, 'Timer', FakeTimer),
            ):
                studio_server.restart_into_new_version()
                studio_server.restart_into_new_version()
        finally:
            if hasattr(studio_server, '_restart_started'):
                studio_server._restart_started.clear()

        self.assertEqual(len(popen_calls), 1)

    def test_handle_already_running_after_update_never_opens_duplicate_window(self):
        native_calls = []
        open_calls = []
        focus_attempts = []

        def fake_focus():
            focus_attempts.append(1)
            return len(focus_attempts) >= 2

        with (
            mock.patch.object(studio_server, 'focus_existing_window', side_effect=fake_focus),
            mock.patch.object(studio_server, 'native_window', side_effect=lambda *a, **kw: native_calls.append((a, kw)) or True),
            mock.patch.object(studio_server, 'open_window', side_effect=lambda *a, **kw: open_calls.append(a)),
            mock.patch.object(studio_server.time, 'sleep'),
        ):
            studio_server.handle_already_running('http://127.0.0.1:8765', no_window=False, after_update=True)

        self.assertEqual(native_calls, [])
        self.assertEqual(open_calls, [])
        self.assertGreaterEqual(len(focus_attempts), 2)

    def test_secondary_native_window_destroys_itself_when_backend_dies(self):
        import types

        with tempfile.TemporaryDirectory() as tmp:
            fake_app_data = Path(tmp) / 'yt-dlp-studio'
            destroyed = []

            class _FakeEvents:
                def __init__(self):
                    self.shown = []

                def __iadd__(self, cb):
                    self.shown.append(cb)
                    return self

            class _FakeWin:
                def __init__(self):
                    self.events = types.SimpleNamespace(shown=_FakeEvents())

                def destroy(self):
                    destroyed.append(True)

            fake_win = _FakeWin()

            def fake_start(**kwargs):
                for cb in list(fake_win.events.shown.shown):
                    cb()
                for _ in range(30):
                    if destroyed:
                        break
                    import time as _t
                    _t.sleep(0.02)

            fake_webview = types.SimpleNamespace(
                create_window=lambda *a, **kw: fake_win,
                start=fake_start,
            )
            with (
                mock.patch.object(studio_server, 'APP_DATA_DIR', fake_app_data),
                mock.patch.dict(studio_server.sys.modules, {'webview': fake_webview}),
                mock.patch.object(studio_server, 'studio_info', return_value=(False, None)),
            ):
                studio_server.native_window(
                    'http://127.0.0.1:8765',
                    isolated_storage=True,
                    monitor_port=8765,
                    monitor_interval=0.01,
                )
            self.assertTrue(destroyed)


    def test_port_free_answers_fast_and_sees_listener(self):
        import socket
        import time as _t
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            listener.listen()
            busy = listener.getsockname()[1]
            self.assertFalse(studio_server.port_free(busy))
        start = _t.perf_counter()
        self.assertTrue(studio_server.port_free(busy))
        self.assertLess(_t.perf_counter() - start, 0.5)

    def test_second_launch_reuses_warm_webview_profile(self):
        native_calls = []
        with (
            mock.patch.object(studio_server, 'focus_existing_window', return_value=False),
            mock.patch.object(studio_server, 'native_window', side_effect=lambda *a, **kw: native_calls.append(kw) or True),
            mock.patch.object(studio_server, 'open_window'),
            mock.patch.object(studio_server.time, 'sleep'),
        ):
            studio_server.handle_already_running('http://127.0.0.1:8765', no_window=False, after_update=False)
        self.assertEqual(len(native_calls), 1)
        self.assertFalse(native_calls[0]['isolated_storage'])


if __name__ == '__main__':
    unittest.main()
