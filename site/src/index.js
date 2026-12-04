// Worker phan phoi & dong bo tuc thi yt-dlp Studio (https://ytdlp.luangroup.asia):
//  - Bo dem SWR 15 giay (isolate + caches.default) cho /latest.json: phan hoi < 40ms, luon lam moi nen tuc thi khi GitHub ra ban moi.
//  - Moi duong dan tai app (/yt-dlp-studio.exe, /tai-app/win, /yt-dlp-studio-macos.dmg, /mac) lay TRUC TIEP tu the phien ban
//    bat bien studio-v<version> (0 giay lech phien ban, khong bao gio tra nham file cu duoi ten moi).
const REPO_RELEASES = 'https://github.com/luanlengoc1991-art/yt-dlp/releases';
const LATEST_DOWNLOAD = `${REPO_RELEASES}/latest/download`;
const MANIFEST_CACHE_URL = 'https://ytdlp.luangroup.asia/__edge_cache/latest-manifest-v2';
const FRESH_TTL_MS = 15_000;

let memManifest = { at: 0, text: '', data: null };

const MAC_INSTALL_SH = `#!/bin/bash
set -euo pipefail

echo ""
echo "======================================================"
echo "  Cai dat & Dong bo ban moi nhat yt-dlp Studio (MacBook)"
echo "======================================================"

APP_DEST="/Applications/yt-dlp Studio.app"
if [ ! -w "/Applications" ]; then
  APP_DEST="$HOME/Applications/yt-dlp Studio.app"
  mkdir -p "$HOME/Applications"
fi

LATEST_VER="$(curl -fsSL "https://ytdlp.luangroup.asia/latest.json?t=$(date +%s)" 2>/dev/null | grep -o '"version"[[:space:]]*:[[:space:]]*"[^"]*"' | head -n1 | cut -d'"' -f4 || true)"

DMG_APP=""
for v in "/Volumes/yt-dlp Studio"*; do
  if [ -d "$v/yt-dlp Studio.app" ]; then
    DMG_APP="$v/yt-dlp Studio.app"
    break
  fi
done

INSTALLED_VER=""
if [ -f "$APP_DEST/Contents/Info.plist" ]; then
  INSTALLED_VER="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP_DEST/Contents/Info.plist" 2>/dev/null || true)"
fi

if [ -n "$DMG_APP" ] && [ -z "$LATEST_VER" ]; then
  echo "-> Phat hien file .dmg dang mo, dang chep vao Applications..."
  rm -rf "$APP_DEST"
  ditto "$DMG_APP" "$APP_DEST"
elif [ -d "$APP_DEST" ] && [ -n "$LATEST_VER" ] && [ "$INSTALLED_VER" = "$LATEST_VER" ]; then
  echo "-> Da o phien ban moi nhat ($INSTALLED_VER), dang mo khoa Gatekeeper..."
else
  ARCH="$(uname -m)"
  BASE_DL="${LATEST_DOWNLOAD}"
  if [ -n "$LATEST_VER" ]; then
    BASE_DL="${REPO_RELEASES}/download/studio-v\${LATEST_VER}"
  fi
  if [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
    ZIP_URL="\${BASE_DL}/yt-dlp-studio-macos.zip"
    echo "-> Nhan dien Mac chip Apple Silicon ($ARCH) - dang tai ban moi nhat M1-M6 \${LATEST_VER:+(v$LATEST_VER)}..."
  else
    ZIP_URL="\${BASE_DL}/yt-dlp-studio-macos-intel.zip"
    echo "-> Nhan dien Mac chip Intel ($ARCH) - dang tai ban moi nhat Intel \${LATEST_VER:+(v$LATEST_VER)}..."
  fi
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "$TMP_DIR"' EXIT
  curl -fL --progress-bar "$ZIP_URL" -o "$TMP_DIR/studio.zip"
  ditto -x -k "$TMP_DIR/studio.zip" "$TMP_DIR/out"
  rm -rf "$APP_DEST"
  mv "$TMP_DIR/out/yt-dlp Studio.app" "$APP_DEST"
fi

echo "-> Dang go chan bao mat macOS (Gatekeeper)..."
xattr -cr "$APP_DEST" 2>/dev/null || true
codesign --force --deep --sign - "$APP_DEST" >/dev/null 2>&1 || true

for v in "/Volumes/yt-dlp Studio"*; do
  if [ -d "$v" ]; then
    hdiutil detach "$v" -quiet 2>/dev/null || true
  fi
done

echo "-> Hoan tat! Dang mo yt-dlp Studio \${LATEST_VER:+(v$LATEST_VER)}..."
open "$APP_DEST"
echo "======================================================"
echo "  Xong! App se luon tu dong dong bo phien ban moi nhat."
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

async function streamReleaseAsset(ctx, assetName, downloadPrefix, ext, contentType) {
  const m = await getManifest(ctx, false);
  const version = m?.data?.version ? String(m.data.version).replace(/[^0-9.]/g, '') : '';
  // Dung URL tag bat bien studio-v<version> de tranh 100% loi cache GitHub /latest/download tra nham file cu!
  const targetUrl = version
    ? `${REPO_RELEASES}/download/studio-v${version}/${assetName}`
    : `${LATEST_DOWNLOAD}/${assetName}`;

  const r = await fetch(targetUrl, {
    cf: version ? { cacheTtl: 86400, cacheEverything: true } : { cacheTtl: 30, cacheEverything: true },
  });
  if (!r.ok) return Response.redirect(`${LATEST_DOWNLOAD}/${assetName}`, 302);
  const name = version ? `${downloadPrefix}-${version}.${ext}` : `${downloadPrefix}.${ext}`;
  const headers = {
    'Content-Type': contentType,
    'Content-Disposition': `attachment; filename="${name}"`,
    'Cache-Control': 'no-store, must-revalidate',
    'X-Studio-Version': version || 'latest',
  };
  const len = r.headers.get('Content-Length');
  if (len) headers['Content-Length'] = len;
  return new Response(r.body, { status: r.status, headers });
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
      return streamReleaseAsset(ctx, 'yt-dlp-studio.exe', 'yt-dlp-studio', 'exe', 'application/vnd.microsoft.portable-executable');
    }
    if (pathname === '/yt-dlp-studio-macos.dmg' || pathname === '/tai-app/mac') {
      return streamReleaseAsset(ctx, 'yt-dlp-studio-macos.dmg', 'yt-dlp-studio-macos', 'dmg', 'application/x-apple-diskimage');
    }
    if (pathname === '/yt-dlp-studio-macos-intel.dmg' || pathname === '/tai-app/mac-intel') {
      return streamReleaseAsset(ctx, 'yt-dlp-studio-macos-intel.dmg', 'yt-dlp-studio-macos-intel', 'dmg', 'application/x-apple-diskimage');
    }
    if (env?.ASSETS) {
      return env.ASSETS.fetch(request);
    }
    return new Response('Not found', { status: 404 });
  },
};
