import * as ort from './ort/ort.webgpu.min.mjs';
import { predict, CFG } from './pipeline.js';

const $ = (id) => document.getElementById(id);
const f = $('f'), btn = $('btn'), msg = $('msg'), cnt = $('count'), cf = $('conf'), out = $('out'), bar = $('bar'), info = $('info');
const q = new URLSearchParams(location.search);
const cfg = { ...CFG, tile: +(q.get('tile') || 512) };
let session = null, ep = '', threshold = 0.5;

async function fetchWithProgress(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  const total = +r.headers.get('Content-Length') || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) { bar.value = got / total; msg.textContent = `${label} ${Math.round(got / 1e6)} / ${Math.round(total / 1e6)} MB`; }
  }
  const buf = new Uint8Array(got);
  let o = 0;
  for (const p of parts) { buf.set(p, o); o += p.length; }
  return buf;
}

async function init() {
  if ('serviceWorker' in navigator) {
    try { await navigator.serviceWorker.register('sw.js'); await navigator.serviceWorker.ready; }
    catch (e) { info.textContent = 'オフライン用の保存に失敗: ' + e; }
  }
  // サービスワーカーが付けるヘッダでスレッドが使えるようになるので、効いていなければ 1 回だけ読み直す
  if (!self.crossOriginIsolated && navigator.serviceWorker && navigator.serviceWorker.controller && !sessionStorage.getItem('reloaded')) {
    sessionStorage.setItem('reloaded', '1');
    location.reload();
    return;
  }
  let parts = ['model.onnx'];
  try { const c = await (await fetch('config.json')).json(); threshold = c.threshold; parts = c.parts || parts; } catch (e) { /* 既定のまま */ }
  ort.env.wasm.wasmPaths = new URL('./ort/', location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  const bufs = [];
  for (let i = 0; i < parts.length; i++) bufs.push(await fetchWithProgress(parts[i], `モデルを読み込み中 (${i + 1}/${parts.length})`));
  const model = new Uint8Array(bufs.reduce((n, b) => n + b.length, 0));
  bufs.reduce((o, b) => (model.set(b, o), o + b.length), 0);
  bufs.length = 0;
  // 既定は CPU(wasm)。WebGPU は iPhone で推論の途中に落ちたので、?ep=webgpu で試すときだけ使う
  const want = [q.get('ep') || 'wasm'];
  for (const e of want) {
    try {
      msg.textContent = `モデルを準備中(${e})…`;
      session = await ort.InferenceSession.create(model, { executionProviders: [e] });
      ep = e;
      break;
    } catch (err) { info.textContent += `\n${e} は使えません: ${err}`; }
  }
  if (!session) { msg.textContent = 'モデルを準備できませんでした'; return; }
  bar.value = 0;
  msg.textContent = '束の側面を、積み上がる方向が縦になるように撮ってください';
  info.textContent += ` 実行: ${ep} / スレッド ${ort.env.wasm.numThreads} / タイル ${cfg.tile}` +
    (navigator.serviceWorker && navigator.serviceWorker.controller ? ' / オフライン可' : ' / (再読み込みでオフライン可)');
  f.disabled = false; btn.classList.remove('off');
}

const run = async (x, h, w) => {
  const t = new ort.Tensor('float32', x, [1, 3, h, w]);
  const o = (await session.run({ rgb: t })).out;
  const d = await o.getData();
  o.dispose && o.dispose();
  return d;
};

// 写真を 1/2 ずつ縮めた段を作っておき、必要な縮尺に近い段から切り出す(細い継ぎ目の折り返しを抑える)
async function makeSource(file) {
  let bmp;
  try { bmp = await createImageBitmap(file, { imageOrientation: 'from-image' }); }
  catch (e) { bmp = await createImageBitmap(file); }
  const W = bmp.width, H = bmp.height, levels = [bmp];
  for (let i = 1; i <= 3; i++) {
    const prev = levels[i - 1], c = document.createElement('canvas');
    c.width = Math.max(1, Math.round(W / 2 ** i)); c.height = Math.max(1, Math.round(H / 2 ** i));
    c.getContext('2d').drawImage(prev, 0, 0, c.width, c.height);
    levels.push(c);
  }
  const getWindow = async (scale, x0, y0, oh, ow) => {
    const lv = scale <= 0.125 ? 3 : scale <= 0.25 ? 2 : scale <= 0.5 ? 1 : 0, red = 2 ** lv, src = levels[lv];
    const c = document.createElement('canvas');
    c.width = ow; c.height = oh;
    const ctx = c.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#000'; ctx.fillRect(0, 0, ow, oh);
    ctx.imageSmoothingEnabled = true; ctx.imageSmoothingQuality = 'high';
    const sx = x0 / red, sy = y0 / red, k = 1 / (scale * red);
    const sw = Math.min(ow * k, src.width - sx), sh = Math.min(oh * k, src.height - sy);
    if (sw > 0 && sh > 0) ctx.drawImage(src, sx, sy, sw, sh, 0, 0, sw / k, sh / k);
    const d = ctx.getImageData(0, 0, ow, oh).data;
    c.width = c.height = 0;
    return d;
  };
  const close = () => { bmp.close && bmp.close(); for (const c of levels.slice(1)) c.width = c.height = 0; };
  return { W, H, getWindow, close };
}

function draw(r) {
  const { h, w, image, density, mask } = r;
  out.width = w; out.height = h;
  const ctx = out.getContext('2d'), id = ctx.createImageData(w, h), d = id.data;
  d.set(image);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (!mask[p]) continue;
    d[p * 4 + 1] = Math.min(255, d[p * 4 + 1] + Math.min(1.5, density[p] * r.pitch) * 110);
    let edge = false;
    for (let j = -2; j <= 2 && !edge; j++) for (let i = -2; i <= 2; i++) {
      const yy = y + j, xx = x + i;
      if (yy < 0 || yy >= h || xx < 0 || xx >= w || !mask[yy * w + xx]) { edge = true; break; }
    }
    if (edge) { d[p * 4] = 0; d[p * 4 + 1] = 128; d[p * 4 + 2] = 255; }
  }
  ctx.putImageData(id, 0, 0);
  out.hidden = false;
}

f.onchange = async () => {
  const file = f.files[0];
  if (!file) return;
  cnt.textContent = ''; cf.textContent = ''; out.hidden = true; bar.value = 0;
  f.disabled = true; btn.classList.add('off');
  const t0 = Date.now();
  let src = null;
  try {
    msg.textContent = '写真を読み込み中…';
    src = await makeSource(file);
    const r = await predict(src.getWindow, run, src.H, src.W, cfg, (done, total) => {
      bar.value = done / total;
      msg.textContent = `推論中… ${done} / ${total}(${Math.round((Date.now() - t0) / 1000)} 秒)`;
    });
    bar.value = 1;
    msg.textContent = `推論 ${((Date.now() - t0) / 1000).toFixed(1)} 秒(${ep}、写真 ${src.W}×${src.H})`;
    if (!r.found) { cnt.textContent = '束が見つかりません'; }
    else {
      const ok = r.conf >= threshold;
      cnt.textContent = `約 ${Math.round(r.count)} 枚`;
      cf.innerHTML = `<span class="${ok ? 'ok' : 'ng'}">${ok ? '自信あり' : '自信なし(撮り直し推奨)'}</span> 信頼度 ${r.conf.toFixed(2)} / 推定値 ${r.count.toFixed(1)}`;
      draw(r);
    }
  } catch (e) { msg.textContent = 'エラー: ' + (e && e.message ? e.message : e); }
  finally { src && src.close(); f.value = ''; f.disabled = false; btn.classList.remove('off'); }
};

init().catch((e) => { msg.textContent = 'エラー: ' + e; });
