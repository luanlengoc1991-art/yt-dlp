// Worker phan phoi & dong bo tuc thi yt-dlp Studio (https://ytdlp.luangroup.asia):
//  - Bo dem SWR 15 giay (isolate + caches.default) cho /latest.json: phan hoi < 40ms, luon lam moi nen tuc thi khi GitHub ra ban moi.
//  - MacBook (.dmg / .zip > 100 MB): chuyen huong 302 tuc thi (< 15ms) thang sang CDN GitHub Release theo tag bat bien studio-v<version>
//    de ho tro day du HTTP 206 Range + ETag (tu resume khi Wi-Fi chap chon, khong bao gio ket 0/118 MB tren Chrome macOS).
//  - Windows (.exe ~24 MB): ho tro HEAD + Range/206 + ETag va giu ten file kem phien ban yt-dlp-studio-<version>.exe.
const REPO_RELEASES = 'https://github.com/luanlengoc1991-art/yt-dlp/releases';
const LATEST_DOWNLOAD = `${REPO_RELEASES}/latest/download`;
const MANIFEST_CACHE_URL = 'https://ytdlp.luangroup.asia/__edge_cache/latest-manifest-v2';
const WEB_STATUS_PROBE_URL = 'https://ytdlp.luangroup.asia/api/config';
const FRESH_TTL_MS = 15_000;

let memManifest = { at: 0, text: '', data: null };
let memWebStatus = { at: 0, online: false };

const MAC_INSTALL_SH = `#!/bin/bash
set -euo pipefail

echo ""
echo "======================================================"
echo "  Cai dat & Mo khoa tu dong yt-dlp Studio (MacBook)"
echo "======================================================"

APP_DEST="/Applications/yt-dlp Studio.app"
if [ ! -w "/Applications" ]; then
  APP_DEST="$HOME/Applications/yt-dlp Studio.app"
  mkdir -p "$HOME/Applications"
fi

ver_of() {
  if [ -f "$1/Contents/Info.plist" ]; then
    /usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$1/Contents/Info.plist" 2>/dev/null || true
  fi
}

arch_ok() {
  local bin="$1/Contents/MacOS/yt-dlp Studio"
  [ -f "$bin" ] || return 1
  local host_arch="$(uname -m)"
  local bin_archs="$(lipo -archs "$bin" 2>/dev/null || true)"
  echo " $bin_archs " | grep -q " $host_arch "
}

LATEST_VER="$(curl -fsSL --max-time 10 "https://ytdlp.luangroup.asia/latest.json?t=$(date +%s)" 2>/dev/null | grep -o '"version"[[:space:]]*:[[:space:]]*"[^"]*"' | head -n1 | cut -d'"' -f4 || true)"

LOCAL_SRC=""
for v in "/Volumes/yt-dlp Studio"*; do
  if [ -d "$v/yt-dlp Studio.app" ]; then
    LOCAL_SRC="$v/yt-dlp Studio.app"
    break
  fi
done
if [ -z "$LOCAL_SRC" ] && [ -d "$HOME/Downloads/yt-dlp Studio.app" ]; then
  LOCAL_SRC="$HOME/Downloads/yt-dlp Studio.app"
fi

INSTALLED_VER="$(ver_of "$APP_DEST")"
LOCAL_VER=""
if [ -n "$LOCAL_SRC" ]; then
  LOCAL_VER="$(ver_of "$LOCAL_SRC")"
fi

pkill -f "yt-dlp Studio.app/Contents/MacOS" 2>/dev/null || true

if [ -d "$APP_DEST" ] && arch_ok "$APP_DEST" && { [ -z "$LATEST_VER" ] || [ "$INSTALLED_VER" = "$LATEST_VER" ]; }; then
  echo "-> Da co phien ban moi nhat (\${INSTALLED_VER:-hien tai}) trong Applications, dang mo khoa Gatekeeper..."
elif [ -n "$LOCAL_SRC" ] && arch_ok "$LOCAL_SRC" && { [ -z "$LATEST_VER" ] || [ "$LOCAL_VER" = "$LATEST_VER" ]; }; then
  echo "-> Phat hien ban yt-dlp Studio \${LOCAL_VER:+(v$LOCAL_VER)} da tai san dung chip, dang cai vao Applications..."
  rm -rf "$APP_DEST"
  ditto "$LOCAL_SRC" "$APP_DEST"
else
  ARCH="$(uname -m)"
  BASE_DL="${LATEST_DOWNLOAD}"
  if [ -n "$LATEST_VER" ]; then
    BASE_DL="${REPO_RELEASES}/download/studio-v\${LATEST_VER}"
  fi
  if [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
    ZIP_NAME="yt-dlp-studio-macos.zip"
    ZIP_URL="\${BASE_DL}/\${ZIP_NAME}"
    echo "-> Nhan dien Mac chip Apple Silicon ($ARCH) - dang tai ban native M1-M6 \${LATEST_VER:+(v$LATEST_VER)}..."
  else
    ZIP_NAME="yt-dlp-studio-macos-intel.zip"
    ZIP_URL="\${BASE_DL}/\${ZIP_NAME}"
    echo "-> Nhan dien Mac chip Intel ($ARCH) - dang tai ban native Intel \${LATEST_VER:+(v$LATEST_VER)}..."
  fi
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  curl -fL --retry 3 --retry-delay 2 --progress-bar "$ZIP_URL" -o "$TMP_DIR/studio.zip" || \\
    curl -fL --retry 3 --retry-delay 2 --progress-bar "https://ytdlp.luangroup.asia/\${ZIP_NAME}" -o "$TMP_DIR/studio.zip"
  ditto -x -k "$TMP_DIR/studio.zip" "$TMP_DIR/out"
  rm -rf "$APP_DEST"
  mv "$TMP_DIR/out/yt-dlp Studio.app" "$APP_DEST"
fi

echo "-> Dang chuan bi thu muc du lieu & ky lai chuan Apple Silicon..."
mkdir -p "$HOME/Library/Application Support/yt-dlp-studio/webview"
xattr -cr "$APP_DEST" 2>/dev/null || true
find "$APP_DEST" -type f \\( -name "*.so" -o -name "*.dylib" \\) 2>/dev/null | while IFS= read -r f; do
  codesign --force --sign - "$f" >/dev/null 2>&1 || true
done
find "$APP_DEST/Contents/Resources/tools" -type f -maxdepth 1 2>/dev/null | while IFS= read -r f; do
  chmod +x "$f" 2>/dev/null || true
  codesign --force --sign - "$f" >/dev/null 2>&1 || true
done
codesign --force --deep --sign - "$APP_DEST" >/dev/null 2>&1 || true

for v in "/Volumes/yt-dlp Studio"*; do
  if [ -d "$v" ]; then
    hdiutil detach "$v" -quiet 2>/dev/null || true
  fi
done

echo "-> Hoan tat! Dang mo yt-dlp Studio \${LATEST_VER:+(v$LATEST_VER)}..."
open "$APP_DEST"
READY=0
for _i in 1 2 3 4 5 6 7 8 9 10; do
  if curl -fsS --max-time 1 "http://127.0.0.1:8765/api/config" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
done
if [ "$READY" = "1" ]; then
  echo "-> ✓ yt-dlp Studio dang chay thanh cong!"
else
  echo "-> Cua so goc chua len, dang khoi chay che do tuong thich va mo trinh duyet..."
  LOG_FILE="$HOME/Library/Application Support/yt-dlp-studio/startup.log"
  pkill -f "yt-dlp Studio.app/Contents/MacOS" 2>/dev/null || true
  nohup "$APP_DEST/Contents/MacOS/yt-dlp Studio" --no-browser >"$LOG_FILE" 2>&1 </dev/null &
  for _j in 1 2 3 4 5 6 7 8 9 10; do
    if curl -fsS --max-time 1 "http://127.0.0.1:8765/api/config" >/dev/null 2>&1; then
      READY=1
      break
    fi
    sleep 0.5
  done
  if [ "$READY" = "1" ]; then
    open "http://127.0.0.1:8765" >/dev/null 2>&1 || true
    echo "-> ✓ Da mo yt-dlp Studio tren trinh duyet (http://127.0.0.1:8765)!"
  else
    echo "-> ! Khong khoi chay duoc app. Chi tiet loi ($LOG_FILE):"
    tail -n 20 "$LOG_FILE" 2>/dev/null || true
  fi
fi
echo "======================================================"
echo "  Xong! Tu nay chi can mo yt-dlp Studio trong Applications."
echo "======================================================"
`;

async function fetchUpstreamManifest() {
  const r = await fetch(`${LATEST_DOWNLOAD}/latest.json?cb=${Math.floor(Date.now() / 10000)}`, {
    headers: { 'User-Agent': 'ytdlp-studio-edge/2.0', 'Cache-Control': 'no-cache' },
    cf: { cacheTtl: 10, cacheEverything: true },
  });
  if (!r.ok) return null;
  const text = await r.text();
  let data = null;
  try { data = JSON.parse(text); } catch { return null; }
  if (!data || !data.version) return null;
  const now = Date.now();
  memManifest = { at: now, text, data };
  try {
    const cache = caches.default;
    await cache.put(MANIFEST_CACHE_URL, new Response(text, {
      headers: {
        'Content-Type': 'application/json; charset=utf-8',
        'Cache-Control': 'public, max-age=300',
        'X-Cached-At': String(now),
      },
    }));
  } catch { /* ignore cache put failure */ }
  return memManifest;
}

async function getManifest(ctx, forceFresh = false) {
  const now = Date.now();
  if (!forceFresh && memManifest.data && (now - memManifest.at) < FRESH_TTL_MS) {
    return memManifest;
  }
  if (!forceFresh && memManifest.data) {
    ctx?.waitUntil?.(fetchUpstreamManifest().catch(() => {}));
    return memManifest;
  }
  if (!forceFresh) {
    try {
      const hit = await caches.default.match(MANIFEST_CACHE_URL);
      if (hit) {
        const cachedAt = Number(hit.headers.get('X-Cached-At') || 0);
        const text = await hit.text();
        const data = JSON.parse(text);
        memManifest = { at: cachedAt || now, text, data };
        if ((now - cachedAt) >= FRESH_TTL_MS) {
          ctx?.waitUntil?.(fetchUpstreamManifest().catch(() => {}));
        }
        return memManifest;
      }
    } catch { /* fallback to direct upstream */ }
  }
  return (await fetchUpstreamManifest()) || (memManifest.data ? memManifest : null);
}

async function probeWebTunnel() {
  let online = false;
  try {
    const r = await fetch(WEB_STATUS_PROBE_URL, {
      method: 'GET',
      headers: { 'User-Agent': 'ytdlp-studio-edge-probe/1.0' },
      signal: AbortSignal.timeout(2500),
    });
    online = r.status >= 200 && r.status < 500;
  } catch {
    online = false;
  }
  memWebStatus = { at: Date.now(), online };
  return memWebStatus;
}

async function getWebStatus(ctx) {
  const now = Date.now();
  if (memWebStatus.at && (now - memWebStatus.at) < FRESH_TTL_MS) {
    return memWebStatus;
  }
  if (memWebStatus.at) {
    ctx?.waitUntil?.(probeWebTunnel().catch(() => {}));
    return memWebStatus;
  }
  return probeWebTunnel();
}

async function redirectReleaseAsset(ctx, assetName) {
  const m = await getManifest(ctx, false);
  const d = m?.data;
  const explicitMap = {
    'yt-dlp-studio-macos.dmg': d?.macos?.dmg_url,
    'yt-dlp-studio-macos.zip': d?.macos?.zip_url || d?.macos?.url,
    'yt-dlp-studio-macos-intel.dmg': d?.macos_intel?.dmg_url,
    'yt-dlp-studio-macos-intel.zip': d?.macos_intel?.zip_url || d?.macos_intel?.url,
  };
  const version = d?.version ? String(d.version).replace(/[^0-9.]/g, '') : '';
  const targetUrl = explicitMap[assetName]
    || (version ? `${REPO_RELEASES}/download/studio-v${version}/${assetName}` : `${LATEST_DOWNLOAD}/${assetName}`);
  return new Response(null, {
    status: 302,
    headers: {
      Location: targetUrl,
      'Cache-Control': 'no-store, no-cache, must-revalidate',
      'X-Studio-Version': version || 'latest',
    },
  });
}

async function streamReleaseAsset(request, ctx, assetName, downloadPrefix, ext, contentType) {
  const url = new URL(request.url);
  if (url.searchParams.get('direct') === '1') {
    return redirectReleaseAsset(ctx, assetName);
  }
  const m = await getManifest(ctx, false);
  const version = m?.data?.version ? String(m.data.version).replace(/[^0-9.]/g, '') : '';
  const targetUrl = version
    ? `${REPO_RELEASES}/download/studio-v${version}/${assetName}`
    : `${LATEST_DOWNLOAD}/${assetName}`;

  const upstreamHeaders = {};
  const range = request.headers.get('Range');
  const ifRange = request.headers.get('If-Range');
  if (range) upstreamHeaders.Range = range;
  if (ifRange) upstreamHeaders['If-Range'] = ifRange;

  const isHead = request.method === 'HEAD';
  const r = await fetch(targetUrl, {
    method: isHead ? 'HEAD' : 'GET',
    headers: upstreamHeaders,
    cf: version ? { cacheTtl: 86400, cacheEverything: true } : { cacheTtl: 30, cacheEverything: true },
  });
  if (!r.ok && r.status !== 206) return Response.redirect(targetUrl, 302);
  const name = version ? `${downloadPrefix}-${version}.${ext}` : `${downloadPrefix}.${ext}`;
  const headers = {
    'Content-Type': contentType,
    'Content-Disposition': `attachment; filename="${name}"`,
    'Cache-Control': 'private, no-cache',
    'Accept-Ranges': r.headers.get('Accept-Ranges') || 'bytes',
    'X-Studio-Version': version || 'latest',
  };
  for (const h of ['Content-Length', 'Content-Range', 'ETag', 'Last-Modified']) {
    const val = r.headers.get(h);
    if (val) headers[h] = val;
  }
  return new Response(isHead ? null : r.body, { status: r.status, headers });
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const { pathname } = url;
    if (pathname === '/latest.json') {
      const force = url.searchParams.get('fresh') === '1';
      const m = await getManifest(ctx, force);
      if (!m?.text) return new Response('Khong lay duoc thong tin phien ban', { status: 502 });
      return new Response(request.method === 'HEAD' ? null : m.text, {
        headers: {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'no-store, no-cache, must-revalidate',
          'Access-Control-Allow-Origin': '*',
          'X-Studio-Version': String(m.data?.version || ''),
        },
      });
    }
    if (pathname === '/tai-app/web-status') {
      const st = await getWebStatus(ctx);
      return new Response(request.method === 'HEAD' ? null : JSON.stringify({ online: st.online }), {
        headers: {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'no-store, no-cache, must-revalidate',
        },
      });
    }
    if (pathname === '/mac' || pathname === '/mac.sh' || pathname === '/tai-app/install.sh') {
      const body = MAC_INSTALL_SH.replace(/\r\n/g, '\n');
      return new Response(request.method === 'HEAD' ? null : body, {
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'Cache-Control': 'no-store, must-revalidate',
        },
      });
    }
    if (pathname === '/yt-dlp-studio.exe' || pathname === '/tai-app/win') {
      return streamReleaseAsset(request, ctx, 'yt-dlp-studio.exe', 'yt-dlp-studio', 'exe', 'application/vnd.microsoft.portable-executable');
    }
    if (pathname === '/yt-dlp-studio-macos.dmg' || pathname === '/tai-app/mac') {
      return redirectReleaseAsset(ctx, 'yt-dlp-studio-macos.dmg');
    }
    if (pathname === '/yt-dlp-studio-macos-intel.dmg' || pathname === '/tai-app/mac-intel') {
      return redirectReleaseAsset(ctx, 'yt-dlp-studio-macos-intel.dmg');
    }
    if (pathname === '/yt-dlp-studio-macos.zip') {
      return redirectReleaseAsset(ctx, 'yt-dlp-studio-macos.zip');
    }
    if (pathname === '/yt-dlp-studio-macos-intel.zip') {
      return redirectReleaseAsset(ctx, 'yt-dlp-studio-macos-intel.zip');
    }
    if (env?.ASSETS) {
      return env.ASSETS.fetch(request);
    }
    return new Response('Not found', { status: 404 });
  },
};
