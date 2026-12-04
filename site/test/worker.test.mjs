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

test('Worker /latest.json caches at edge with SWR and serves fresh no-store headers', async () => {
  const cachesMock = createCachesMock();
  globalThis.caches = cachesMock;

  let currentVersion = '1.6.4';
  const upstreamCalls = [];
  globalThis.fetch = async (url, init) => {
    upstreamCalls.push({ url: String(url), init });
    if (String(url).includes('/latest.json')) {
      return new Response(JSON.stringify({
        version: currentVersion,
        url: 'https://ytdlp.luangroup.asia/yt-dlp-studio.exe',
        sha256: 'abc123',
      }), { status: 200 });
    }
    return new Response('BIN_PAYLOAD', {
      status: 200,
      headers: { 'Content-Length': '11' },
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

  // 5) Binary endpoints MUST fetch from immutable studio-v<version> tag (zero version skew)
  upstreamCalls.length = 0;
  const rExe = await worker.fetch(new Request('https://ytdlp.luangroup.asia/yt-dlp-studio.exe'), {}, ctx);
  assert.equal(rExe.status, 200);
  assert.equal(rExe.headers.get('Content-Disposition'), 'attachment; filename="yt-dlp-studio-1.6.5.exe"');
  assert.equal(rExe.headers.get('X-Studio-Version'), '1.6.5');
  assert.equal(await rExe.text(), 'BIN_PAYLOAD');
  assert.equal(
    upstreamCalls[0].url,
    'https://github.com/luanlengoc1991-art/yt-dlp/releases/download/studio-v1.6.5/yt-dlp-studio.exe',
  );

  // 6) macOS DMG endpoints (/tai-app/mac and /tai-app/mac-intel) also pin studio-v<version>
  upstreamCalls.length = 0;
  const rMac = await worker.fetch(new Request('https://ytdlp.luangroup.asia/tai-app/mac'), {}, ctx);
  assert.equal(rMac.headers.get('Content-Disposition'), 'attachment; filename="yt-dlp-studio-macos-1.6.5.dmg"');
  assert.equal(
    upstreamCalls[0].url,
    'https://github.com/luanlengoc1991-art/yt-dlp/releases/download/studio-v1.6.5/yt-dlp-studio-macos.dmg',
  );

  // 7) /mac bash installer pulls versioned studio-v${LATEST_VER} release
  const rSh = await worker.fetch(new Request('https://ytdlp.luangroup.asia/mac'), {}, ctx);
  assert.equal(rSh.status, 200);
  const shText = await rSh.text();
  assert.match(shText, /studio-v\$\{LATEST_VER\}/);
  assert.match(shText, /latest\.json\?t=\$\(date \+%s\)/);

  // 8) /tai-app delegates to env.ASSETS.fetch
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
