// オフライン用。同じ出どころの GET は、キャッシュにあればそれを返し、無ければ取ってきてキャッシュに入れる。
const APP = 'app-1796166481', BIG = 'big-08a2daad2589';
const SMALL = ['./', 'index.html', 'app.js', 'pipeline.js', 'store.js', 'zip.js', 'feedback.js', 'config.json', 'manifest.webmanifest', 'icon-180.png', 'icon-512.png',
  'ort/ort.webgpu.min.mjs', 'ort/ort-wasm-simd-threaded.asyncify.mjs'];
const isBig = (url) => /(\.wasm|\.onnx\.\d+)$/.test(new URL(url).pathname);
// スレッドを使う wasm に要るヘッダ(cross-origin isolation)を、ヘッダを付けられない配信元でも付ける
const iso = (res) => {
  if (!res || res.status === 0) return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin'); h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
};

self.addEventListener('install', (e) => {
  e.waitUntil(caches.open(APP).then((c) => c.addAll(SMALL.map((u) => new Request(u, { cache: 'reload' })))).then(() => self.skipWaiting()));
});
self.addEventListener('activate', (e) => {
  e.waitUntil(caches.keys().then((ks) => Promise.all(ks.filter((k) => k !== APP && k !== BIG).map((k) => caches.delete(k))))
    .then(() => self.clients.claim()));
});
self.addEventListener('fetch', (e) => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== location.origin) return;
  e.respondWith((async () => {
    const hit = await caches.match(req, { ignoreSearch: true });
    if (hit) return iso(hit);
    const res = await fetch(req);
    if (res.ok && res.status === 200) {
      const c = await caches.open(isBig(req.url) ? BIG : APP);
      c.put(req, res.clone()).catch(() => {});
    }
    return iso(res);
  })());
});
