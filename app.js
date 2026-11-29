import * as ort from './ort/ort.webgpu.min.mjs';
import { predict, CFG } from './pipeline.js';

const $ = (id) => document.getElementById(id);
const f = $('f'), btn = $('btn'), msg = $('msg'), cnt = $('count'), cf = $('conf'), out = $('out'), bar = $('bar'), info = $('info');
const q = new URLSearchParams(location.search);
const T = CFG.tile;
let sessions = [], mode = '', threshold = 0.5, cfgJson = null;
const logLines = [];
const log = (s) => { logLines.push(s); info.textContent = logLines.join('\n'); };
const mark = (s) => { try { localStorage.setItem('stage', s); } catch (e) { /* 無くてもよい */ } };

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

async function loadModel(parts, label) {
  const bufs = [];
  for (let i = 0; i < parts.length; i++) bufs.push(await fetchWithProgress(parts[i], `${label} (${i + 1}/${parts.length})`));
  if (bufs.length === 1) return bufs[0];
  const all = new Uint8Array(bufs.reduce((n, b) => n + b.length, 0));
  bufs.reduce((o, b) => (all.set(b, o), o + b.length), 0);
  return all;
}

// 試す順: GPU(半精度)→ GPU(単精度)→ CPU(単精度)。?ep=wasm で CPU に固定、?models=1 で 1 モデルだけ
async function makeSessions() {
  const want = q.get('ep') === 'wasm' ? [['wasm', 'fp32']]
    : q.get('ep') === 'webgpu32' ? [['webgpu', 'fp32'], ['wasm', 'fp32']]
    : navigator.gpu ? [['webgpu', 'fp16'], ['webgpu', 'fp32'], ['wasm', 'fp32']] : [['wasm', 'fp32']];
  const set = q.get('set') === 'alt' && cfgJson.alt ? cfgJson.alt : cfgJson.models;  // ?set=alt で、比べるための別の組
  const nModels = Math.min(+(q.get('models') || 99), set.length);
  for (const [ep, prec] of want) {
    const made = [];
    try {
      for (let i = 0; i < nModels; i++) {
        mark(`モデル ${i + 1} の準備(${ep} ${prec})`);
        const data = await loadModel(set[i][prec], `モデル ${i + 1}/${nModels} を読み込み中(${prec})`);
        msg.textContent = `モデル ${i + 1}/${nModels} を準備中(${ep} ${prec})…`;
        const s = await ort.InferenceSession.create(data, { executionProviders: [ep], graphOptimizationLevel: 'all' });
        made.push(s);
      }
      // 1 回通して、実際に動くことを確かめる(GPU は、作れても通すと落ちることがある)
      mark(`試し通し(${ep} ${prec})`);
      const t0 = performance.now();
      for (const s of made) await runSession(s, new Float32Array(3 * T * T));
      const t1 = performance.now();
      for (const s of made) await runSession(s, new Float32Array(3 * T * T));
      log(`実行: ${ep} ${prec} / ${set === cfgJson.alt ? '別の組' : '標準の組'} / モデル ${made.length} / 1 タイル ${((performance.now() - t1) / made.length).toFixed(0)} ms(初回 ${((t1 - t0) / made.length).toFixed(0)} ms)`);
      sessions = made; mode = `${ep} ${prec}`;
      return;
    } catch (err) {
      log(`${ep} ${prec} は使えません: ${err && err.message ? err.message : err}`);
      for (const s of made) { try { await s.release(); } catch (e) { /* 無視 */ } }
    }
  }
}

async function runSession(s, x) {
  const t = new ort.Tensor('float32', x, [1, 3, T, T]);
  const o = (await s.run({ rgb: t })).out;
  const d = await o.getData();
  if (o.dispose) o.dispose();
  if (t.dispose) t.dispose();
  return d;
}

async function init() {
  let prev = null;
  try { prev = localStorage.getItem('stage'); } catch (e) { /* 無くてもよい */ }
  if (prev && prev !== 'ok') log(`前回は「${prev}」の途中で終わりました`);
  if ('serviceWorker' in navigator) {
    try { await navigator.serviceWorker.register('sw.js'); await navigator.serviceWorker.ready; }
    catch (e) { log('オフライン用の保存に失敗: ' + e); }
  }
  // サービスワーカーが付けるヘッダでスレッドが使えるようになるので、効いていなければ 1 回だけ読み直す
  if (!self.crossOriginIsolated && navigator.serviceWorker && navigator.serviceWorker.controller && !sessionStorage.getItem('reloaded')) {
    sessionStorage.setItem('reloaded', '1');
    location.reload();
    return;
  }
  cfgJson = await (await fetch('config.json')).json();
  threshold = cfgJson.threshold;
  ort.env.wasm.wasmPaths = new URL('./ort/', location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  await makeSessions();
  if (!sessions.length) { msg.textContent = 'モデルを準備できませんでした'; return; }
  bar.value = 0;
  mark('ok');
  msg.textContent = '束の側面を、積み上がる方向が縦になるように撮ってください';
  log(`スレッド ${ort.env.wasm.numThreads}` + (navigator.serviceWorker && navigator.serviceWorker.controller ? ' / オフライン可' : ' / (再読み込みでオフライン可)') + ` / 版 ${cfgJson.version}`);
  f.disabled = false; btn.classList.remove('off');
}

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
  const cache = new Map();
  const getWindow = async (scale, x0, y0, oh, ow) => {
    const key = [scale, x0, y0, oh, ow].join(',');
    if (cache.has(key)) return cache.get(key);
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
    if (cache.size < 2) cache.set(key, d);  // 粗い段の画像は、モデルの間で使い回す
    return d;
  };
  const close = () => { if (bmp.close) bmp.close(); for (const c of levels.slice(1)) c.width = c.height = 0; cache.clear(); };
  return { W, H, getWindow, close };
}

// 重みの大きさの色(青 = 重みなし → 緑 → 黄 → 赤 = 重み大)。turbo の色の表を 9 点で折れ線にしたもの
const TURBO = [[48, 18, 59], [70, 107, 227], [40, 187, 236], [50, 242, 152], [164, 252, 60], [238, 207, 58], [251, 128, 34], [210, 49, 5], [122, 4, 3]];
function turbo(v) {
  const t = Math.max(0, Math.min(1, v)) * (TURBO.length - 1), i = Math.min(TURBO.length - 2, Math.floor(t)), fr = t - i;
  return [0, 1, 2].map((k) => TURBO[i][k] + (TURBO[i + 1][k] - TURBO[i][k]) * fr);
}

function draw(r) {
  const { h, w, image, density, mask } = r;
  out.width = w; out.height = h;
  const ctx = out.getContext('2d'), id = ctx.createImageData(w, h), d = id.data;
  d.set(image);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (!mask[p]) continue;
    const c = turbo(Math.min(1, density[p] * r.pitch / 1.5));
    for (let k = 0; k < 3; k++) d[p * 4 + k] = d[p * 4 + k] * 0.4 + c[k] * 0.6;
    let edge = false;
    for (let j = -2; j <= 2 && !edge; j++) for (let i = -2; i <= 2; i++) {
      const yy = y + j, xx = x + i;
      if (yy < 0 || yy >= h || xx < 0 || xx >= w || !mask[yy * w + xx]) { edge = true; break; }
    }
    if (edge) { d[p * 4] = 255; d[p * 4 + 1] = 255; d[p * 4 + 2] = 255; }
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
    mark('写真の読み込み');
    src = await makeSource(file);
    const runs = sessions.map((s) => (x) => runSession(s, x));
    const r = await predict(src.getWindow, runs, src.H, src.W, CFG, (done, total, stage) => {
      bar.value = done / total;
      msg.textContent = `推論中… ${stage}(${done} タイル、${Math.round((Date.now() - t0) / 1000)} 秒)`;
      mark(`推論 ${stage} ${done} タイル目`);
    });
    bar.value = 1;
    mark('ok');
    msg.textContent = `推論 ${((Date.now() - t0) / 1000).toFixed(1)} 秒(${mode}、写真 ${src.W}×${src.H})`;
    if (!r.found) { cnt.textContent = '束が見つかりません'; }
    else {
      const ok = r.conf >= threshold;
      cnt.textContent = `約 ${Math.round(r.count)} 枚`;
      cf.innerHTML = `<span class="${ok ? 'ok' : 'ng'}">${ok ? '自信あり' : '自信なし(撮り直すか、別の面を撮ってください)'}</span><br>信頼度 ${r.conf.toFixed(2)} / 推定値 ${r.count.toFixed(1)}` +
        (r.perModel.length > 1 ? `(モデルごと ${r.perModel.map((v) => v.toFixed(1)).join('・')})` : '');
      draw(r);
    }
  } catch (e) { msg.textContent = 'エラー: ' + (e && e.message ? e.message : e); log('エラー: ' + (e && e.stack ? e.stack : e)); }
  finally { if (src) src.close(); f.value = ''; f.disabled = false; btn.classList.remove('off'); }
};

init().catch((e) => { msg.textContent = 'エラー: ' + e; log(String(e && e.stack ? e.stack : e)); });
