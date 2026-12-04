// latest.json, file .exe (Windows) va .dmg (MacBook) lay tu GitHub Release moi nhat (do .github/workflows/studio-release.yml tao),
// nen moi lan push thay doi app len nhanh studio la cac may tu cap nhat, khong can deploy lai Worker.
const RELEASE = 'https://github.com/luanlengoc1991-art/yt-dlp/releases/latest/download';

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
