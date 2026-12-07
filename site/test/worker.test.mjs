import assert from 'node:assert/strict';
import test from 'node:test';

function createCachesMock() {
  const store = new Map();
  return {
    store,
    default: {
      async match(url) {
        const res = store.get(String(url));
        return res ? res.clone() : undefined;
      },
      async put(url, response) {
        store.set(String(url), response.clone());
      },
    },
  };
}

test('Worker /latest.json caches at edge with SWR, Mac redirects directly to CDN, Win supports Range', async () => {
  const cachesMock = createCachesMock();
  globalThis.caches = cachesMock;

  let currentVersion = '1.6.4';
  let tunnelStatus = 200;
  const upstreamCalls = [];
  globalThis.fetch = async (url, init) => {
    upstreamCalls.push({ url: String(url), init });
    if (String(url).includes('/api/config')) {
      return new Response('{}', { status: tunnelStatus });
    }
    if (String(url).includes('/latest.json')) {
      return new Response(JSON.stringify({
        version: currentVersion,
        url: 'https://ytdlp.luangroup.asia/yt-dlp-studio.exe',
        sha256: 'abc123',
      }), { status: 200 });
    }
    if (init?.headers?.Range === 'bytes=0-3') {
      return new Response('BIN_', {
        status: 206,
        headers: {
          'Content-Length': '4',
          'Content-Range': 'bytes 0-3/11',
          'Accept-Ranges': 'bytes',
          ETag: '"v165"',
        },
      });
    }
    return new Response(init?.method === 'HEAD' ? null : 'BIN_PAYLOAD', {
      status: 200,
      headers: {
        'Content-Length': '11',
        'Accept-Ranges': 'bytes',
        ETag: '"v165"',
      },
    });
  };

  // Dynamic import with cache-busting query so memManifest starts clean
  const mod = await import(`../src/index.js?t=${Date.now()}`);
  const worker = mod.default;
  const waitPromises = [];
  const ctx = { waitUntil: (p) => waitPromises.push(p) };

  // 1) Cold GET /latest.json
  const r1 = await worker.fetch(new Request('https://ytdlp.luangroup.asia/latest.json'), {}, ctx);
  assert.equal(r1.status, 200);
  assert.equal(r1.headers.get('Cache-Control'), 'no-store, no-cache, must-revalidate');
  assert.equal(r1.headers.get('X-Studio-Version'), '1.6.4');
  const j1 = await r1.json();
  assert.equal(j1.version, '1.6.4');
  assert.equal(upstreamCalls.length, 1);

  // 2) Warm GET /latest.json hits isolate SWR cache with 0 extra upstream fetches
  const t0 = performance.now();
  const r2 = await worker.fetch(new Request('https://ytdlp.luangroup.asia/latest.json?t=999'), {}, ctx);
  const elapsedMs = performance.now() - t0;
  assert.equal(r2.status, 200);
  assert.ok(elapsedMs < 20, `Expected <20ms from SWR memory cache, got ${elapsedMs}ms`);
  assert.equal(upstreamCalls.length, 1);

  // 3) HEAD /latest.json returns empty body with headers intact
  const rHead = await worker.fetch(new Request('https://ytdlp.luangroup.asia/latest.json', { method: 'HEAD' }), {}, ctx);
  assert.equal(rHead.status, 200);
  assert.equal(await rHead.text(), '');
  assert.equal(rHead.headers.get('X-Studio-Version'), '1.6.4');

  // 4) ?fresh=1 bypasses cache immediately when new release is published
  currentVersion = '1.6.5';
  const rFresh = await worker.fetch(new Request('https://ytdlp.luangroup.asia/latest.json?fresh=1'), {}, ctx);
  assert.equal((await rFresh.json()).version, '1.6.5');

  // 5) Windows .exe endpoint streams from immutable studio-v<version> tag AND supports Range/ETag resume
  upstreamCalls.length = 0;
  const rExe = await worker.fetch(new Request('https://ytdlp.luangroup.asia/yt-dlp-studio.exe'), {}, ctx);
  assert.equal(rExe.status, 200);
  assert.equal(rExe.headers.get('Content-Disposition'), 'attachment; filename="yt-dlp-studio-1.6.5.exe"');
  assert.equal(rExe.headers.get('Accept-Ranges'), 'bytes');
  assert.equal(rExe.headers.get('ETag'), '"v165"');
  assert.equal(rExe.headers.get('X-Studio-Version'), '1.6.5');
  assert.equal(await rExe.text(), 'BIN_PAYLOAD');
  assert.equal(
    upstreamCalls[0].url,
    'https://github.com/luanlengoc1991-art/yt-dlp/releases/download/studio-v1.6.5/yt-dlp-studio.exe',
  );

  const rRange = await worker.fetch(
    new Request('https://ytdlp.luangroup.asia/yt-dlp-studio.exe', { headers: { Range: 'bytes=0-3' } }),
    {},
    ctx,
  );
  assert.equal(rRange.status, 206);
  assert.equal(rRange.headers.get('Content-Range'), 'bytes 0-3/11');
  assert.equal(await rRange.text(), 'BIN_');

  // 6) macOS DMG & ZIP endpoints redirect 302 directly to GitHub Release CDN (0 Worker body buffering, full CDN resume)
  upstreamCalls.length = 0;
  const rMac = await worker.fetch(new Request('https://ytdlp.luangroup.asia/yt-dlp-studio-macos.dmg'), {}, ctx);
  assert.equal(rMac.status, 302);
  assert.equal(rMac.headers.get('X-Studio-Version'), '1.6.5');
  assert.equal(
    rMac.headers.get('Location'),
    'https://github.com/luanlengoc1991-art/yt-dlp/releases/download/studio-v1.6.5/yt-dlp-studio-macos.dmg',
  );
  assert.equal(upstreamCalls.length, 0);

  const rMacIntel = await worker.fetch(new Request('https://ytdlp.luangroup.asia/tai-app/mac-intel'), {}, ctx);
  assert.equal(rMacIntel.status, 302);
  assert.equal(
    rMacIntel.headers.get('Location'),
    'https://github.com/luanlengoc1991-art/yt-dlp/releases/download/studio-v1.6.5/yt-dlp-studio-macos-intel.dmg',
  );

  // 7) /mac bash installer reuses already-downloaded DMG/app and pulls versioned studio-v${LATEST_VER} release
  const rSh = await worker.fetch(new Request('https://ytdlp.luangroup.asia/mac'), {}, ctx);
  assert.equal(rSh.status, 200);
  const shText = await rSh.text();
  assert.match(shText, /studio-v\$\{LATEST_VER\}/);
  assert.match(shText, /LOCAL_VER="\$\(ver_of "\$LOCAL_SRC"\)"/);
  assert.match(shText, /--retry 3/);

  // 8) /tai-app/web-status reports live tunnel availability with SWR
  const rWeb = await worker.fetch(new Request('https://ytdlp.luangroup.asia/tai-app/web-status'), {}, ctx);
  assert.equal(rWeb.status, 200);
  assert.deepEqual(await rWeb.json(), { online: true });

  // 9) /tai-app delegates to env.ASSETS.fetch
  let assetFetched = false;
  const env = {
    ASSETS: {
      async fetch(req) {
        assetFetched = req.url.endsWith('/tai-app');
        return new Response('<html>tai-app</html>', { status: 200 });
      },
    },
  };
  const rPage = await worker.fetch(new Request('https://ytdlp.luangroup.asia/tai-app'), env, ctx);
  assert.equal(rPage.status, 200);
  assert.equal(assetFetched, true);
  await Promise.all(waitPromises);
});
