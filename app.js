import { predict, CFG } from './pipeline.js';

const $ = (id) => document.getElementById(id);
const f = $('f'), btn = $('btn'), msg = $('msg'), cnt = $('count'), cf = $('conf'), out = $('out'), bar = $('bar'), info = $('info');
const q = new URLSearchParams(location.search);
const T = CFG.tile;
let mode = '', threshold = 0.5, cfgJson = null;
const logLines = [];
const log = (s) => { logLines.push(s); info.textContent = logLines.join('\n'); };
const mark = (s) => { try { localStorage.setItem('stage', s); } catch (e) { /* 無くてもよい */ } };
// 落ち方の手掛かり。読み直しのあとで画面に出す
const note = (s) => { try { localStorage.setItem('notes', ((localStorage.getItem('notes') || '') + '\n' + new Date().toLocaleTimeString() + ' ' + s).slice(-1500)); } catch (e) { /* 無くてもよい */ } };
addEventListener('pagehide', () => note('pagehide(ページが閉じられた/読み直された)'));
addEventListener('error', (e) => note('error: ' + (e.message || e)));
addEventListener('unhandledrejection', (e) => note('unhandledrejection: ' + (e.reason && e.reason.message ? e.reason.message : e.reason)));
document.addEventListener('visibilitychange', () => note('visibility: ' + document.visibilityState));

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

const modelBytes = new Map();
async function loadModel(parts, label) {
  const key = parts.join('|');
  if (modelBytes.has(key)) return modelBytes.get(key);
  const data = await loadModelRaw(parts, label);
  modelBytes.set(key, data);
  return data;
}
async function loadModelRaw(parts, label) {
  const bufs = [];
  for (let i = 0; i < parts.length; i++) bufs.push(await fetchWithProgress(parts[i], `${label} (${i + 1}/${parts.length})`));
  if (bufs.length === 1) return bufs[0];
  const all = new Uint8Array(bufs.reduce((n, b) => n + b.length, 0));
  bufs.reduce((o, b) => (all.set(b, o), o + b.length), 0);
  return all;
}

// 推論はワーカーで行う。ワーカーは、写真 1 枚を数え終えるたびに止めて捨てる(?worker=keep で使い回す)
let engine = null;  // { worker, n, call }
function startWorker() {
  const worker = new Worker('worker.js', { type: 'module' });
  const pending = new Map();
  let seq = 0;
  worker.onmessage = (e) => {
    const m = e.data;
    if (m.type === 'lost') { note('GPU device lost: ' + m.message); return; }
    const p = pending.get(m.id);
    if (!p) return;
    pending.delete(m.id);
    if (m.type === 'error') p.reject(new Error(m.message)); else p.resolve(m);
  };
  worker.onerror = (e) => { note('worker error: ' + (e.message || e)); for (const p of pending.values()) p.reject(new Error('ワーカーの異常: ' + (e.message || ''))); pending.clear(); };
  const call = (msg, transfer = []) => new Promise((resolve, reject) => { const id = ++seq; pending.set(id, { resolve, reject }); worker.postMessage({ ...msg, id }, transfer); });
  return { worker, call };
}
function stopEngine() { if (engine) { engine.worker.terminate(); engine = null; } }

// 試す順は、GPU の半精度、GPU の単精度、CPU の単精度。?ep=wasm で CPU に固定、?models=1 で 1 モデルだけ
async function makeEngine(test) {
  const want = mode ? [mode.split(' ')].concat(mode.startsWith('wasm') ? [] : [['wasm', 'fp32']])
    : q.get('ep') === 'wasm' ? [['wasm', 'fp32']]
    : q.get('ep') === 'webgpu32' ? [['webgpu', 'fp32'], ['wasm', 'fp32']]
    : navigator.gpu ? [['webgpu', 'fp16'], ['webgpu', 'fp32'], ['wasm', 'fp32']] : [['wasm', 'fp32']];
  const set = q.get('set') === 'alt' && cfgJson.alt ? cfgJson.alt : cfgJson.models;  // ?set=alt で、比べるための別の組
  const nModels = Math.min(+(q.get('models') || 99), set.length);
  const cache = q.get('cache') || 'simple';
  const first = !mode;
  for (const [ep, prec] of want) {
    let eng = null;
    try {
      mark(`モデルの準備(${ep} ${prec})`);
      const models = [];
      for (let i = 0; i < nModels; i++) models.push(await loadModel(set[i][prec], `モデル ${i + 1}/${nModels} を読み込み中(${prec})`));
      msg.textContent = `モデルを準備中(${ep} ${prec})…`;
      eng = startWorker();
      const r = await eng.call({ type: 'init', models, ep, cache, test, threads: ep === 'wasm' && self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1,
        wasmPaths: new URL('./ort/', location.href).href });
      if (first) log(`実行: ${ep} ${prec}${ep === 'webgpu' ? ' cache=' + cache : ''} / ${set === cfgJson.alt ? '別の組' : '標準の組'} / モデル ${nModels}` + (test ? ` / 1 タイル ${r.ms.toFixed(0)} ms` : ''));
      mode = `${ep} ${prec}`;
      engine = { ...eng, n: nModels };
      return;
    } catch (err) {
      log(`${ep} ${prec} は使えません: ${err && err.message ? err.message : err}`);
      if (eng) eng.worker.terminate();
    }
  }
}

async function init() {
  let prev = null;
  try { prev = localStorage.getItem('stage'); } catch (e) { /* 無くてもよい */ }
  if (prev && prev !== 'ok') log(`前回は「${prev}」の途中で終わりました`);
  // 前回の結果を出し直す(推論のあとにページが読み直されても、結果が残るように)
  try {
    const last = JSON.parse(localStorage.getItem('last2') || 'null');
    if (last) {
      cnt.textContent = last.count; cf.innerHTML = last.conf + `<br><span style="font-size:13px;color:#888">前回の結果(${last.msg})</span>`;
      const im = localStorage.getItem('lastImg');
      if (im) { const el = new Image(); el.onload = () => { out.width = el.width; out.height = el.height; out.getContext('2d').drawImage(el, 0, 0); out.hidden = false; }; el.src = im; }
    }
    const notes = localStorage.getItem('notes');
    if (notes) log('前回の経過の記録:' + notes);
    localStorage.removeItem('notes');
  } catch (e) { /* 無くてもよい */ }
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
  await makeEngine(true);  // どの実行が使えるかを確かめる
  if (!engine) { msg.textContent = 'モデルを準備できませんでした'; return; }
  if (q.get('worker') !== 'keep') stopEngine();  // 確かめたら、いったん捨てる
  bar.value = 0;
  mark('ok');
  msg.textContent = '束の側面を、積み上がる方向が縦になるように撮ってください';
  log(`ワーカー ${q.get('worker') === 'keep' ? '使い回し' : '写真ごと'}` + (navigator.serviceWorker && navigator.serviceWorker.controller ? ' / オフライン可' : ' / (再読み込みでオフライン可)') + ` / 版 ${cfgJson.version}`);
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
    c.getContext('2d', { willReadFrequently: true }).drawImage(prev, 0, 0, c.width, c.height);  // GPU 側のメモリを使わない描画にする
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

// 結果の重ね描き。長い辺が 1100 画素を超えるときは、間引いて小さく描く(メモリを抑える)
function draw(r) {
  const { h, w, image, density, mask } = r;
  const k = Math.max(1, Math.ceil(Math.max(h, w) / 1100)), oh = Math.floor(h / k), ow = Math.floor(w / k);
  out.width = ow; out.height = oh;
  const ctx = out.getContext('2d', { willReadFrequently: true }), id = ctx.createImageData(ow, oh), d = id.data;
  const inMask = (y, x) => y >= 0 && y < h && x >= 0 && x < w && mask[y * w + x];
  for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
    const sy = y * k, sx = x * k, p = sy * w + sx, q4 = (y * ow + x) * 4;
    d[q4] = image[p * 4]; d[q4 + 1] = image[p * 4 + 1]; d[q4 + 2] = image[p * 4 + 2]; d[q4 + 3] = 255;
    if (!mask[p]) continue;
    const e = 2 * k;
    if (!inMask(sy - e, sx) || !inMask(sy + e, sx) || !inMask(sy, sx - e) || !inMask(sy, sx + e)) { d[q4] = 255; d[q4 + 1] = 255; d[q4 + 2] = 255; continue; }
    const c = turbo(Math.min(1, density[p] * r.pitch / 1.5));
    for (let m = 0; m < 3; m++) d[q4 + m] = d[q4 + m] * 0.4 + c[m] * 0.6;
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
    if (!engine) { await makeEngine(false); if (!engine) throw new Error('モデルを準備できませんでした'); }
    msg.textContent = '写真を読み込み中…';
    mark('写真の読み込み');
    src = await makeSource(file);
    const eng = engine;
    const runs = Array.from({ length: eng.n }, (_, i) => async (x) => (await eng.call({ type: 'run', model: i, x: x.slice() })).out);
    const r = await predict(src.getWindow, runs, src.H, src.W, CFG, (done, total, stage) => {
      bar.value = done / total;
      msg.textContent = `推論中… ${stage}(${done} タイル、${Math.round((Date.now() - t0) / 1000)} 秒)`;
      mark(`推論 ${stage} ${done} タイル目`);
    });
    bar.value = 1;
    const sec = ((Date.now() - t0) / 1000).toFixed(1), size = `${src.W}×${src.H}`;
    note('推論が終わった');
    if (q.get('keep') !== '1') { src.close(); src = null; }  // 元の写真と縮小版を、描く前に手放す(?keep=1 で手放さない)
    // 数え終えたら、ワーカーごと捨てる(?worker=keep で使い回す)
    if (q.get('worker') !== 'keep') { stopEngine(); note('ワーカーを止めた'); }
    msg.textContent = `推論 ${sec} 秒(${mode}、写真 ${size})`;
    if (!r.found) { cnt.textContent = '束が見つかりません'; mark('ok'); }
    else {
      const ok = r.conf >= threshold;
      cnt.textContent = `約 ${Math.round(r.count)} 枚`;
      cf.innerHTML = `<span class="${ok ? 'ok' : 'ng'}">${ok ? '自信あり' : '自信なし(撮り直すか、別の面を撮ってください)'}</span><br>信頼度 ${r.conf.toFixed(2)} / 推定値 ${r.count.toFixed(1)}` +
        (r.perModel.length > 1 ? `(モデルごと ${r.perModel.map((v) => v.toFixed(1)).join('・')})` : '');
      // ページが落ちても結果が残るよう、先に保存する
      try { localStorage.setItem('last2', JSON.stringify({ count: cnt.textContent, conf: cf.innerHTML, msg: msg.textContent })); localStorage.removeItem('lastImg'); } catch (e) { /* 無くてもよい */ }
      mark('結果の描画');
      await new Promise((res) => setTimeout(res, 50));  // 先に数字を画面に出す
      if (q.get('draw') !== '0') { draw(r); try { localStorage.setItem('lastImg', out.toDataURL('image/jpeg', 0.8)); } catch (e) { /* 入らなければ無しでよい */ } }
      note('結果を出した');
      mark('ok');
    }
  } catch (e) { stopEngine(); msg.textContent = 'エラー: ' + (e && e.message ? e.message : e); log('エラー: ' + (e && e.stack ? e.stack : e)); }
  finally {
    if (src && q.get('keep') !== '1') src.close();
    if (q.get('keep') !== '1') f.value = '';
    f.disabled = false; btn.classList.remove('off');
    setTimeout(() => note('終わってから 3 秒たった'), 3000);
    setTimeout(() => note('終わってから 15 秒たった'), 15000);
  }
};

init().catch((e) => { msg.textContent = 'エラー: ' + e; log(String(e && e.stack ? e.stack : e)); });
