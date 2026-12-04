// latest.json, file .exe (Windows), .dmg (MacBook) va trinh cai 1 cham /mac lay tu GitHub Release moi nhat,
// nen moi lan push thay doi app len nhanh studio la cac may tu cap nhat, khong can deploy lai Worker.
const RELEASE = 'https://github.com/luanlengoc1991-art/yt-dlp/releases/latest/download';

const MAC_INSTALL_SH = `#!/bin/bash
set -euo pipefail

echo ""
echo "======================================================"
echo "  Cai dat & Mo khoa yt-dlp Studio cho MacBook"
echo "======================================================"

APP_DEST="/Applications/yt-dlp Studio.app"
if [ ! -w "/Applications" ]; then
  APP_DEST="$HOME/Applications/yt-dlp Studio.app"
  mkdir -p "$HOME/Applications"
fi

LATEST_VER="$(curl -fsSL https://ytdlp.luangroup.asia/latest.json 2>/dev/null | grep -o '"version"[[:space:]]*:[[:space:]]*"[^"]*"' | head -n1 | cut -d'"' -f4 || true)"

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

if [ -n "$DMG_APP" ]; then
  echo "-> Phat hien file .dmg dang mo, dang chep vao Applications..."
  rm -rf "$APP_DEST"
  ditto "$DMG_APP" "$APP_DEST"
elif [ -d "$APP_DEST" ] && { [ -z "$LATEST_VER" ] || [ "$INSTALLED_VER" = "$LATEST_VER" ]; }; then
  echo "-> Da co yt-dlp Studio ($INSTALLED_VER) trong Applications, dang mo khoa Gatekeeper..."
else
  ARCH="$(uname -m)"
  if [ "$ARCH" = "arm64" ] || [ "$ARCH" = "aarch64" ]; then
    ZIP_URL="${RELEASE}/yt-dlp-studio-macos.zip"
    echo "-> Nhan dien Mac chip Apple Silicon ($ARCH) - dang tai ban M1-M6 \${LATEST_VER:+(v$LATEST_VER)}..."
  else
    ZIP_URL="${RELEASE}/yt-dlp-studio-macos-intel.zip"
    echo "-> Nhan dien Mac chip Intel ($ARCH) - dang tai ban Intel \${LATEST_VER:+(v$LATEST_VER)}..."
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

echo "-> Hoan tat! Dang mo yt-dlp Studio..."
open "$APP_DEST"
echo "======================================================"
echo "  Xong! Tu lan sau ban chi can mo yt-dlp Studio tu Applications."
echo "======================================================"
`;

async function latestVersion() {
  try {
    const m = await fetch(`${RELEASE}/latest.json`, { cf: { cacheTtl: 60, cacheEverything: true } });
    if (m.ok) return String((await m.json()).version || '').replace(/[^0-9.]/g, '');
  } catch (e) { /* van tai duoc, chi khong co so phien ban trong ten */ }
  return '';
}

async function streamReleaseAsset(assetName, downloadPrefix, ext, contentType) {
  const version = await latestVersion();
  const r = await fetch(`${RELEASE}/${assetName}`, { cf: { cacheTtl: 300, cacheEverything: true } });
  if (!r.ok) return Response.redirect(`${RELEASE}/${assetName}`, 302);
  const name = version ? `${downloadPrefix}-${version}.${ext}` : `${downloadPrefix}.${ext}`;
  const headers = {
    'Content-Type': contentType,
    'Content-Disposition': `attachment; filename="${name}"`,
    'Cache-Control': 'no-store',
  };
  const len = r.headers.get('Content-Length');
  if (len) headers['Content-Length'] = len;
  return new Response(r.body, { headers });
}

export default {
  async fetch(request) {
    const { pathname } = new URL(request.url);
    if (pathname === '/latest.json') {
      const r = await fetch(`${RELEASE}/latest.json`, { cf: { cacheTtl: 60, cacheEverything: true } });
      if (!r.ok) return new Response('Khong lay duoc thong tin phien ban', { status: 502 });
      return new Response(r.body, {
        headers: {
          'Content-Type': 'application/json; charset=utf-8',
          'Cache-Control': 'no-store',
          'Access-Control-Allow-Origin': '*',
        },
      });
    }
    if (pathname === '/mac' || pathname === '/mac.sh' || pathname === '/tai-app/install.sh') {
      return new Response(MAC_INSTALL_SH.replace(/\r\n/g, '\n'), {
        headers: {
          'Content-Type': 'text/plain; charset=utf-8',
          'Cache-Control': 'no-store',
        },
      });
    }
    if (pathname === '/yt-dlp-studio.exe' || pathname === '/tai-app/win') {
      return streamReleaseAsset('yt-dlp-studio.exe', 'yt-dlp-studio', 'exe', 'application/vnd.microsoft.portable-executable');
    }
    if (pathname === '/yt-dlp-studio-macos.dmg' || pathname === '/tai-app/mac') {
      return streamReleaseAsset('yt-dlp-studio-macos.dmg', 'yt-dlp-studio-macos', 'dmg', 'application/x-apple-diskimage');
    }
    if (pathname === '/yt-dlp-studio-macos-intel.dmg' || pathname === '/tai-app/mac-intel') {
      return streamReleaseAsset('yt-dlp-studio-macos-intel.dmg', 'yt-dlp-studio-macos-intel', 'dmg', 'application/x-apple-diskimage');
    }
    return new Response('Not found', { status: 404 });
  },
};
