import * as ort from './ort/ort.webgpu.min.mjs';
import { predict, CFG } from './pipeline.js';
import * as store from './store.js';
import { feedbackZipParts, quantizeDensity, sizeOf } from './feedback.js';

const $ = (id) => document.getElementById(id);
const q = new URLSearchParams(location.search);
const ls = {
  get: (k) => { try { return localStorage.getItem(k); } catch (e) { return null; } },
  set: (k, v) => { try { localStorage.setItem(k, v); } catch (e) { /* 無くてもよい */ } },
  del: (k) => { try { localStorage.removeItem(k); } catch (e) { /* 無くてもよい */ } },
};
const MAX_CRASHES = 4;        // 同じ写真でこれだけ止められたら、数えきれなかった写真として残す
const GPU_CRASHES = 2;        // GPU でこれだけ止められたら、その写真の続きは CPU で数える
const ZIP_LIMIT = +(new URLSearchParams(location.search).get('ziplimit') || 300e6);      // 1 つの zip に入れる大きさの上限の目安(端末のメモリに収めるため)。超える分は、次の zip に分ける

let P = { ...CFG };           // 推論の通し方(config.json の pipeline で上書きする)
let cfgJson = null, threshold = 0.5, sessions = [], mode = '', busy = false, reloadWanted = false;
let current = null;           // 結果の欄に出している記録
let overlayBlob = null;       // その重ね描き(共有を、押した直後に呼べるように先に読んでおく)
let zipFile = null;           // 作った zip と、入れた記録
let zipQueue = [], zipTotal = 0;  // 分けて書き出すときの、まだ作っていない zip(記録の id の並び)と、zip の総数
const startedAt = Date.now();
const RELOAD_WAIT = 12000;     // 読み直しを待つ時間の上限(ミリ秒)
let locked = false;           // 読み直しを待っている間
let nextBundle = null;        // 次に撮る写真を入れる束の番号(「同じ束をもう一度撮る」で決まる。null なら新しい束)
let viaSame = false;

// ---------- 動作の記録 ----------
const logLines = [];
function log(s) {
  logLines.push(`${new Date().toLocaleTimeString()} ${s}`);
  if (logLines.length > 80) logLines.shift();
  $('log').textContent = logLines.join('\n');
}
// 落ち方の手掛かり。読み直しのあとで画面に出す
const note = (s) => ls.set('notes', ((ls.get('notes') || '') + '\n' + new Date().toLocaleTimeString() + ' ' + s).slice(-1500));
addEventListener('pagehide', () => note('pagehide'));
addEventListener('error', (e) => note('error: ' + (e.message || e)));
addEventListener('unhandledrejection', (e) => note('unhandledrejection: ' + (e.reason && e.reason.message ? e.reason.message : e.reason)));
const setMsg = (s) => { $('msg').textContent = s; };
// 操作できる所を、いまの状態に合わせる。数えている間と、読み直しを待つ間は閉じる
function refreshControls() {
  const off = busy || locked;
  $('file').disabled = off; $('btn').classList.toggle('off', off); $('recount').disabled = off;
  $('del').disabled = off || !current || current.saved === false;
  for (const b of $('tags').querySelectorAll('button')) b.disabled = off || !current;
  $('true').disabled = off; $('note').disabled = off; $('saveimg').disabled = off; $('same').disabled = off || !current;
}
const setBusy = (b) => { busy = b; refreshControls(); };

// GPU で数えたあと、端末がページを読み直すことがある(数え終えてから 8 秒ほど)。その前に次の写真を選ぶとページごと落ち、
// 入力していると途切れるので、読み直しが済むまで操作を閉じて待つ。読み直しが来ない端末では、RELOAD_WAIT で開く。
// 「情報」のタブで切れる
const waitOn = () => ls.get('wait') !== '0';
function startReloadWait() {
  const base = $('msg').textContent, until = Date.now() + RELOAD_WAIT;
  locked = true; refreshControls();
  const tick = () => {
    const left = Math.ceil((until - Date.now()) / 1000);
    if (left <= 0) { locked = false; refreshControls(); setMsg(base); return; }
    setMsg(`${base}\nまもなく画面が読み直されることがあります。次の写真と入力は、そのあとで(あと約 ${left} 秒)`);
    setTimeout(tick, 500);
  };
  tick();
}

// ---------- タブ ----------
function showTab(name) {
  for (const t of ['count', 'history', 'info']) $('tab-' + t).hidden = t !== name;
  for (const b of document.querySelectorAll('nav button')) b.classList.toggle('on', b.dataset.tab === name);
  if (name === 'history') renderHistory();
  if (name === 'info') renderInfo();
  scrollTo(0, 0);
}
for (const b of document.querySelectorAll('nav button')) b.onclick = () => showTab(b.dataset.tab);

// ---------- モデル ----------
async function fetchWithProgress(url, label) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  const total = +r.headers.get('Content-Length') || 0, reader = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    if (total) { $('bar').value = got / total; setMsg(`${label} ${Math.round(got / 1e6)} / ${Math.round(total / 1e6)} MB`); }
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
  const bufs = [];
  for (let i = 0; i < parts.length; i++) bufs.push(await fetchWithProgress(parts[i], `${label} (${i + 1}/${parts.length})`));
  let data = bufs[0];
  if (bufs.length > 1) {
    data = new Uint8Array(bufs.reduce((n, b) => n + b.length, 0));
    bufs.reduce((o, b) => (data.set(b, o), o + b.length), 0);
  }
  modelBytes.set(key, data);
  return data;
}

const wantCpu = () => q.get('ep') === 'wasm' || ls.get('ep') === 'wasm';

async function releaseSessions() {
  for (const s of sessions) { try { await s.release(); } catch (e) { note('release: ' + e); } }
  sessions = [];
}

// 試す順: GPU(半精度)→ GPU(単精度)→ CPU(単精度)。forceCpu か設定で CPU に固定
async function makeSessions(forceCpu = false) {
  const T = P.tile;
  let want = forceCpu || wantCpu() ? [['wasm', 'fp32']]
    : q.get('ep') === 'webgpu32' ? [['webgpu', 'fp32'], ['wasm', 'fp32']]
    : navigator.gpu ? [['webgpu', 'fp16'], ['webgpu', 'fp32'], ['wasm', 'fp32']] : [['wasm', 'fp32']];
  // 作り直しのときは、前に動いた実行から
  if (mode && !forceCpu && !wantCpu()) { const [e0, p0] = mode.split(' '); want = e0 === 'wasm' ? [['wasm', 'fp32']] : [[e0, p0], ['wasm', 'fp32']]; }
  const set = q.get('set') === 'alt' && cfgJson.alt ? cfgJson.alt : cfgJson.models;  // ?set=alt で、比べるための別の組
  const nModels = Math.min(+(q.get('models') || 99), set.length);
  await releaseSessions();
  for (const [ep, prec] of want) {
    const made = [];
    try {
      for (let i = 0; i < nModels; i++) {
        const data = await loadModel(set[i][prec], `モデル ${i + 1}/${nModels} を読み込み中`);
        setMsg(`モデル ${i + 1}/${nModels} を準備中…`);
        // GPU のバッファは、同じ大きさだけ使い回す('simple')。形を固定したモデルでは、これが GPU のメモリを抑える
        const epOpt = ep === 'webgpu' ? { name: 'webgpu', storageBufferCacheMode: q.get('cache') || 'simple' } : ep;
        made.push(await ort.InferenceSession.create(data, { executionProviders: [epOpt], graphOptimizationLevel: 'all' }));
      }
      // 1 回通して、実際に動くことを確かめる(GPU は、作れても通すと落ちることがある)
      const t0 = performance.now();
      for (const s of made) await runSession(s, new Float32Array(3 * T * T));
      const t1 = performance.now();
      for (const s of made) await runSession(s, new Float32Array(3 * T * T));
      const first = !mode || mode !== `${ep} ${prec}`;
      sessions = made; mode = `${ep} ${prec}`;
      if (first) log(`実行 ${mode} / モデル ${made.length} / 1 タイル ${((performance.now() - t1) / made.length).toFixed(0)} ms(初回 ${((t1 - t0) / made.length).toFixed(0)} ms)`);
      return;
    } catch (err) {
      log(`${ep} ${prec} は使えません: ${err && err.message ? err.message : err}`);
      for (const s of made) { try { await s.release(); } catch (e) { /* 無視 */ } }
    }
  }
  throw new Error('モデルを準備できませんでした');
}

async function runSession(s, x) {
  const t = new ort.Tensor('float32', x, [1, 3, P.tile, P.tile]);
  const o = (await s.run({ rgb: t })).out;
  const d = await o.getData();
  if (o.dispose) o.dispose();
  if (t.dispose) t.dispose();
  return d;
}

// ---------- 写真 ----------
// 写真を 1/2 ずつ縮めた段を作っておき、必要な縮尺に近い段から切り出す(細い継ぎ目の折り返しを抑える)
async function makeSource(blob) {
  let bmp;
  try { bmp = await createImageBitmap(blob, { imageOrientation: 'from-image' }); }
  catch (e) { bmp = await createImageBitmap(blob); }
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

// 重ね描きを JPEG にする。長い辺が 1100 画素を超えるときは、間引いて小さく描く(メモリを抑える)。
// density は重みマップ(dscale を掛けると元の値)、image は同じ範囲の RGBA
async function renderOverlay(image, density, dscale, mask, h, w, pitch) {
  const k = Math.max(1, Math.ceil(Math.max(h, w) / 1100)), oh = Math.floor(h / k), ow = Math.floor(w / k);
  const c = document.createElement('canvas');
  c.width = ow; c.height = oh;
  const ctx = c.getContext('2d', { willReadFrequently: true }), id = ctx.createImageData(ow, oh), d = id.data;
  const inMask = (y, x) => y >= 0 && y < h && x >= 0 && x < w && mask[y * w + x];
  const toJpeg = () => new Promise((res) => c.toBlob(res, 'image/jpeg', 0.85));
  // 先に、色を重ねる前の写真(同じ範囲・同じ大きさ)を作る。見比べるため
  for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
    const p = y * k * w + x * k, q4 = (y * ow + x) * 4;
    d[q4] = image[p * 4]; d[q4 + 1] = image[p * 4 + 1]; d[q4 + 2] = image[p * 4 + 2]; d[q4 + 3] = 255;
  }
  ctx.putImageData(id, 0, 0);
  const plain = await toJpeg();
  for (let y = 0; y < oh; y++) for (let x = 0; x < ow; x++) {
    const sy = y * k, sx = x * k, p = sy * w + sx, q4 = (y * ow + x) * 4;
    if (!mask[p]) continue;
    const e = 2 * k;
    if (!inMask(sy - e, sx) || !inMask(sy + e, sx) || !inMask(sy, sx - e) || !inMask(sy, sx + e)) { d[q4] = 255; d[q4 + 1] = 255; d[q4 + 2] = 255; continue; }
    const col = turbo(Math.min(1, density[p] * dscale * pitch / 1.5));
    for (let m = 0; m < 3; m++) d[q4 + m] = d[q4 + m] * 0.4 + col[m] * 0.6;
  }
  ctx.putImageData(id, 0, 0);
  const blob = await toJpeg();
  // 履歴に出す小さい絵
  const tw = 108, th = Math.max(1, Math.round(oh * tw / ow)), tc = document.createElement('canvas');
  tc.width = tw; tc.height = th;
  tc.getContext('2d').drawImage(c, 0, 0, tw, th);
  const thumb = tc.toDataURL('image/jpeg', 0.6);
  c.width = c.height = tc.width = tc.height = 0;
  return { blob, plain, thumb };
}

// ---------- 数える ----------
// bundle は { id, trueCount }(同じ束として撮るとき)か null(新しい束)
function newRecord(file, bytes, bundle) {
  const id = store.newId(), inherit = bundle && bundle.trueCount !== null && bundle.trueCount !== undefined;
  return {
    id, bundleId: bundle ? bundle.id : id, trueInherited: !!inherit, createdAt: new Date().toISOString(), status: 'running',
    photo: { name: file.name || '', type: file.type || '', bytes, width: null, height: null },
    app: null, pred: null, map: null, trueCount: inherit ? bundle.trueCount : null, note: '', exportedAt: null, crashes: 0, thumb: null, error: null, saved: true,
  };
}
const save = async (rec) => { if (rec.saved) await store.putRecord(rec); };

// rec の写真(blob)を数え、結果を rec と端末に書く。途中で止められたときは、開き直すと続きから数える
async function analyze(rec, blob, forceCpu = false) {
  const t0 = Date.now();
  let src = null, usedGpu = false;
  setBusy(true);
  $('bar').value = 0;
  try {
    if (!sessions.length || (forceCpu && !mode.startsWith('wasm'))) await makeSessions(forceCpu);
    usedGpu = mode.startsWith('webgpu');
    setMsg('写真を読み込み中…');
    src = await makeSource(blob);
    rec.photo.width = src.W; rec.photo.height = src.H;
    const appInfo = { version: cfgJson.version, mode, models: sessions.length, pipeline: P, userAgent: navigator.userAgent };
    // 途中経過は、同じ版・同じ通し方のときだけ引き継ぐ
    const same = rec.app && rec.app.version === appInfo.version && JSON.stringify(rec.app.pipeline) === JSON.stringify(P) && rec.app.models === appInfo.models;
    let done = new Map();
    if (rec.saved) { if (same) done = await store.loadCkpt(rec.id); else await store.clearCkpt(rec.id); }
    if (done.size) log(`続きから数える(済んだ段 ${[...done.keys()].join(' ')})`);
    rec.app = appInfo;
    await save(rec);
    const ck = { get: (k) => done.get(k), put: async (k, v) => { done.set(k, v); if (rec.saved) { try { await store.putCkpt(rec.id, k, v); } catch (e) { note('ckpt: ' + e); } } } };
    const runs = sessions.map((s) => (x) => runSession(s, x));
    const r = await predict(src.getWindow, runs, src.H, src.W, P, (d, total, stage) => {
      $('bar').value = d / total;
      setMsg(`数えています… ${stage}(${Math.round((Date.now() - t0) / 1000)} 秒)`);
    }, ck);
    $('bar').value = 1;
    note('推論が終わった');
    const seconds = +((Date.now() - t0) / 1000).toFixed(1);
    rec.error = null;
    if (!r.found) { rec.status = 'notfound'; rec.pred = null; rec.map = null; }
    else {
      rec.status = 'done';
      rec.pred = { count: r.count, conf: r.conf, confident: r.conf >= threshold, threshold, perModel: r.perModel, width: r.width, spread: r.spread,
        altDiff: r.altDiff, modelDiff: r.modelDiff, pitch: r.pitch, seconds, tiles: r.tiles };
    }
    // 先に数字を保存して画面に出す(このあとで止められても、結果が残るように)
    let dq = null;
    if (r.found && r.map) {
      dq = quantizeDensity(r.map.density);
      rec.map = { h: r.map.h, w: r.map.w, s: r.map.s, x0: r.map.x0, y0: r.map.y0, densityScale: dq.scale };
      if (rec.saved) {
        try { await store.putBlob(rec.id, 'density', dq.data.buffer); await store.putBlob(rec.id, 'mask', r.map.mask.buffer); }
        catch (e) { log('マップを保存できません: ' + e); rec.map = null; }
      }
    }
    await save(rec);
    if (rec.saved) await store.clearCkpt(rec.id);
    ls.del('active'); ls.set('shown', rec.id);
    await showRecord(rec);
    setMsg(`${seconds} 秒で数えました`);
    // GPU で動かしたあとは、モデルを GPU から手放す(次の写真のときに作り直す)。GPU のメモリを持ったまま待つと、
    // iPhone ではしばらくしてページごと止められたため
    if (mode.startsWith('webgpu')) await releaseSessions();
    if (r.found && r.map) {
      // 重ね描きに失敗しても、数えた結果はそのまま残す
      try {
        await new Promise((res) => setTimeout(res, 30));
        const image = await src.getWindow(r.map.s, r.map.x0, r.map.y0, r.map.h, r.map.w);
        src.close(); src = null;
        const ov = await renderOverlay(image, dq.data, dq.scale, r.map.mask, r.map.h, r.map.w, r.pitch);
        rec.thumb = ov.thumb;
        if (rec.saved && ov.blob) await store.putBlob(rec.id, 'overlay', await ov.blob.arrayBuffer());
        if (rec.saved && ov.plain) await store.putBlob(rec.id, 'plain', await ov.plain.arrayBuffer());
        await save(rec);
        if (current && current.id === rec.id && ov.blob) setOverlay(ov.blob, ov.plain);
      } catch (e) { log('重ね描きを作れません: ' + (e && e.message ? e.message : e)); }
    }
    note('結果を出した');
  } catch (e) {
    const text = e && e.message ? e.message : String(e);
    rec.status = 'failed'; rec.error = text;
    try { await save(rec); } catch (e2) { /* 無視 */ }
    ls.del('active');
    setMsg('数えられませんでした: ' + text);
    log('エラー: ' + (e && e.stack ? e.stack : e));
    await showRecord(rec);
  } finally {
    if (src) src.close();
    if (forceCpu) { await releaseSessions(); mode = ''; }  // 次の写真では、また GPU から試す
    setBusy(false);
    if (usedGpu && waitOn()) startReloadWait();
  }
}

$('file').onchange = async () => {
  const file = $('file').files[0];
  if (!file) return;
  setBusy(true);
  $('result').hidden = true; current = null;
  setMsg('写真を保存中…');
  let rec, blob;
  try {
    const buf = await file.arrayBuffer();
    // 同じ束として撮るときは、その束の直前の記録の真の枚数を引き継ぐ
    let bundle = null;
    if (nextBundle) {
      let prev = null;
      try { prev = (await store.listRecords()).find((r) => (r.bundleId || r.id) === nextBundle && r.trueCount !== null && r.trueCount !== undefined); } catch (e) { /* 無くてもよい */ }
      bundle = { id: nextBundle, trueCount: prev ? prev.trueCount : null };
    }
    nextBundle = null;
    rec = newRecord(file, buf.byteLength, bundle);
    blob = new Blob([buf], { type: file.type || 'image/jpeg' });  // 選んだファイルは、あとで読めなくなることがあるので、読んだ中身から作る
    try { await store.putBlob(rec.id, 'photo', buf); await store.putRecord(rec); ls.set('active', rec.id); }
    catch (e) {
      rec.saved = false; log('端末に保存できません(空きが足りない可能性)。この写真は記録に残りません: ' + e);
      try { await store.deleteRecord(rec.id); } catch (e2) { /* 無視 */ }
    }
  } catch (e) { setMsg('写真を読めません: ' + e); setBusy(false); $('file').value = ''; return; }
  $('file').value = '';
  await analyze(rec, blob);
};

// 「同じ束をもう一度撮る」: 次の写真を、いま出ている結果と同じ束に入れる。上の大きいボタンは、いつも新しい束
$('same').onclick = () => {
  if (!current || busy || locked) return;
  nextBundle = current.bundleId || current.id;
  viaSame = true;
  $('file').click();
  viaSame = false;
};
$('btn').addEventListener('click', () => { if (!viaSame) nextBundle = null; });
$('file').addEventListener('cancel', () => { nextBundle = null; });

$('recount').onclick = async () => {
  const rec = current;
  if (!rec || busy) return;
  const buf = await store.getBlob(rec.id, 'photo');
  if (!buf) { setMsg('この記録の写真が端末にありません'); return; }
  rec.status = 'running'; rec.crashes = 0;
  await store.clearCkpt(rec.id); await store.putRecord(rec);
  ls.set('active', rec.id);
  $('result').hidden = true;
  await analyze(rec, new Blob([buf], { type: rec.photo.type || 'image/jpeg' }));
};

// 数えている途中でページが止められていたら、続きから数える
async function resumeIfNeeded() {
  const id = ls.get('active');
  if (!id) return false;
  const rec = await store.getRecord(id);
  if (!rec || rec.status !== 'running') { ls.del('active'); if (rec) ls.set('shown', id); return false; }
  // 止められた回数は、起動のはじめ(モデルの準備の前)に数えてある
  const buf = await store.getBlob(id, 'photo');
  if (!buf || rec.crashes >= MAX_CRASHES) {
    rec.status = 'failed'; rec.error = buf ? `数えている途中で ${rec.crashes} 回止められた` : '写真が端末に残っていない';
    await store.putRecord(rec); ls.del('active');
    await showRecord(rec);
    setMsg('前の写真は数えきれませんでした。記録は「履歴」に残っています');
    return false;
  }
  const cpu = rec.crashes >= GPU_CRASHES;
  log(`前の写真の続きを数える(止められた回数 ${rec.crashes}${cpu ? '、CPU で' : ''})`);
  setMsg('前の写真の続きを数えています…');
  await analyze(rec, new Blob([buf], { type: rec.photo.type || 'image/jpeg' }), cpu);
  return true;
}

// ---------- 結果の欄 ----------
// 重ね描き(blob)と、色を重ねる前の写真(plain)を出す。両方あれば、境目を左右に動かして見比べられる
// (境目の左が写真、右が重ね描き)。plain が無い古い記録は、重ね描きだけを出す
function setOverlay(blob, plain = null) {
  overlayBlob = blob;
  for (const [el, b] of [[$('overlay'), blob], [$('plain'), plain]]) {
    if (el.src) URL.revokeObjectURL(el.src);
    if (b) el.src = URL.createObjectURL(b); else el.removeAttribute('src');
  }
  $('viewer').hidden = !blob; $('viewhint').hidden = !(blob && plain);
  $('viewer').classList.toggle('single', !plain);
  setSplit(0.5);
}
function setSplit(f) {
  f = Math.max(0, Math.min(1, f));
  $('overlay').style.clipPath = `inset(0 0 0 ${(f * 100).toFixed(1)}%)`;
  $('overlay').style.webkitClipPath = $('overlay').style.clipPath;
  $('split').style.left = `${(f * 100).toFixed(1)}%`;
}
{
  const v = $('viewer');
  let drag = false;
  const move = (e) => { const r = v.getBoundingClientRect(); if (r.width > 0) setSplit((e.clientX - r.left) / r.width); };
  v.addEventListener('pointerdown', (e) => { if (v.classList.contains('single')) return; drag = true; try { v.setPointerCapture(e.pointerId); } catch (err) { /* 無くてもよい */ } move(e); });
  v.addEventListener('pointermove', (e) => { if (drag) move(e); });
  for (const ev of ['pointerup', 'pointercancel']) v.addEventListener(ev, () => { drag = false; });
}
const fmtTime = (iso) => { const d = new Date(iso); return `${d.getMonth() + 1}/${d.getDate()} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`; };
function headline(rec) {
  if (rec.status === 'done') return `約 ${Math.round(rec.pred.count)} 枚`;
  return { notfound: '束が見つかりません', failed: '数えられませんでした', running: '数えている途中' }[rec.status] || rec.status;
}

async function showRecord(rec) {
  current = rec;
  $('result').hidden = false;
  $('when').textContent = fmtTime(rec.createdAt) + (rec.bundleId && rec.bundleId !== rec.id ? ' ・ 同じ束の続き' : '') + (rec.saved === false ? '(端末に保存できなかった記録)' : '');
  $('inherit').hidden = !rec.trueInherited;
  $('count').textContent = headline(rec);
  const conf = $('conf'), detail = $('detail');
  conf.textContent = ''; conf.className = ''; detail.textContent = '';
  if (rec.status === 'done') {
    const p = rec.pred;
    conf.textContent = p.confident ? '自信あり' : '自信なし(撮り直すか、別の面を撮ってください)';
    conf.className = p.confident ? 'ok' : 'ng';
    detail.textContent = `信頼度 ${p.conf.toFixed(2)} / 推定値 ${p.count.toFixed(1)}` + (p.perModel.length > 1 ? `(モデルごと ${p.perModel.map((v) => v.toFixed(1)).join('・')})` : '') + ` / ${p.seconds} 秒`;
  } else if (rec.status === 'notfound') detail.textContent = '束の側面が写るように撮り直してください';
  else if (rec.error) detail.textContent = rec.error;
  $('true').value = rec.trueCount ?? ''; $('note').value = rec.note || ''; $('saved').textContent = '';
  showTags(rec);
  setOverlay(null);
  if (rec.saved !== false) {
    const buf = await store.getBlob(rec.id, 'overlay'), pbuf = await store.getBlob(rec.id, 'plain');
    if (buf && current === rec) setOverlay(new Blob([buf], { type: 'image/jpeg' }), pbuf ? new Blob([pbuf], { type: 'image/jpeg' }) : null);
  }
  refreshControls();
}

// 写真の特徴のラベル(数値で測れないもの)。値は true(あり)/ false(なし)/ 未選択(キーが無い)
const TAG_NAMES = { uneven: '凹凸(板の出入り)', glare: '反射・てかり', shadow: '影', clutter: '写り込み・隠れ' };
function showTags(rec) {
  for (const b of $('tags').querySelectorAll('button')) {
    const v = rec && rec.tags ? rec.tags[b.dataset.tag] : undefined;
    b.className = v === true ? 'yes' : v === false ? 'no' : '';
    b.textContent = TAG_NAMES[b.dataset.tag] + (v === true ? ': あり' : v === false ? ': なし' : '');
  }
}
for (const b of $('tags').querySelectorAll('button')) b.onclick = () => {
  const rec = current;
  if (!rec) return;
  const tags = { ...(rec.tags || {}) }, k = b.dataset.tag, v = tags[k];
  if (v === undefined) tags[k] = true; else if (v === true) tags[k] = false; else delete tags[k];
  rec.tags = tags;
  showTags(rec);
  feedbackChanged();
};

let saveTimer = null;
function feedbackChanged() {
  const rec = current;
  if (!rec) return;
  const v = $('true').value.trim();
  const tc = v === '' || !isFinite(+v) || +v < 0 ? null : Math.round(+v);
  if (tc !== rec.trueCount) { rec.trueInherited = false; $('inherit').hidden = true; }  // 使う人が直した値
  rec.trueCount = tc;
  rec.note = $('note').value.trim();
  rec.exportedAt = null;  // 直したら、もう一度書き出す対象にする
  clearTimeout(saveTimer);
  dirty = rec;
  saveTimer = setTimeout(flushSave, 300);
}
let dirty = null;
async function flushSave() {
  const rec = dirty;
  if (!rec) return;
  dirty = null; clearTimeout(saveTimer);
  try { await save(rec); $('saved').textContent = rec.saved === false ? '' : '保存しました'; } catch (e) { $('saved').textContent = '保存できません: ' + e; }
}
addEventListener('pagehide', flushSave);
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'hidden') flushSave(); });
$('true').oninput = feedbackChanged; $('note').oninput = feedbackChanged;

// ファイルを渡す。共有(iPhone では「画像を保存」「ファイルに保存」などが出る)を試し、使えなければダウンロードにする
async function deliver(blob, name, preferShare = true) {
  const file = new File([blob], name, { type: blob.type });
  if (preferShare && navigator.canShare && navigator.canShare({ files: [file] })) {
    try { await navigator.share({ files: [file] }); return 'shared'; }
    catch (e) { if (e && e.name === 'AbortError') return 'cancel'; log('共有できません: ' + e); }
  }
  const a = document.createElement('a'), url = URL.createObjectURL(blob);
  a.href = url; a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
  return 'download';
}

$('saveimg').onclick = async () => {
  if (!current) return;
  if (!overlayBlob) { $('saved').textContent = '保存できる画像がありません'; return; }
  await deliver(overlayBlob, `panel-${current.id}.jpg`);
};

$('del').onclick = async () => {
  const rec = current;
  if (!rec) return;
  if ($('del').dataset.sure !== rec.id) { $('del').dataset.sure = rec.id; $('del').textContent = 'もう一度押すと消します(写真と結果が端末から消えます)'; setTimeout(() => { $('del').dataset.sure = ''; $('del').textContent = 'この記録を消す'; }, 4000); return; }
  $('del').dataset.sure = ''; $('del').textContent = 'この記録を消す';
  await store.deleteRecord(rec.id);
  if (ls.get('shown') === rec.id) ls.del('shown');
  current = null; $('result').hidden = true; setOverlay(null);
  setMsg('記録を消しました');
};

// ---------- 履歴と書き出し ----------
const mb = (n) => (n / 1e6).toFixed(n < 1e7 ? 1 : 0) + ' MB';

async function renderHistory() {
  const recs = await store.listRecords(), list = $('list');
  const pending = recs.filter((r) => !r.exportedAt), est = await store.estimate();
  $('histsum').textContent = `記録 ${recs.length} 件(まだ書き出していない ${pending.length} 件、実際の枚数あり ${recs.filter((r) => r.trueCount !== null && r.trueCount !== undefined).length} 件)` +
    (est && est.usage ? `\n端末の使用量 ${mb(est.usage)}` : '');
  $('export-new').disabled = !pending.length; $('export-all').disabled = !recs.length;
  $('purge').disabled = !recs.some((r) => r.exportedAt);
  list.textContent = '';
  for (const rec of recs) {
    const row = document.createElement('div'); row.className = 'item';
    const pic = document.createElement(rec.thumb ? 'img' : 'div');
    if (rec.thumb) pic.src = rec.thumb; else pic.className = 'ph';
    const main = document.createElement('div'); main.className = 'main';
    const t = document.createElement('div'); t.className = 't'; t.textContent = headline(rec);
    if (rec.status === 'done') { const b = document.createElement('span'); b.className = 'badge ' + (rec.pred.confident ? 'ok' : 'ng'); b.textContent = rec.pred.confident ? '自信あり' : '自信なし'; t.appendChild(b); }
    const s = document.createElement('div'); s.className = 's';
    s.textContent = `${fmtTime(rec.createdAt)} ・ 実際 ${rec.trueCount ?? '未入力'}${rec.bundleId && rec.bundleId !== rec.id ? ' ・ 同じ束の続き' : ''}${rec.note ? ' ・ ' + rec.note : ''}${rec.exportedAt ? ' ・ 書き出し済み' : ''}`;
    main.append(t, s); row.append(pic, main);
    row.onclick = async () => { if (busy) return; showTab('count'); await showRecord(rec); };
    list.appendChild(row);
  }
}

// 記録を zip にまとめる。大きさの上限を超えるときは、いくつかの zip に分け、1 つ取り出すごとに次を自動で作る
// (zip は端末のメモリの上で組み立てるので、1 つずつにする)
async function buildZip(all) {
  if (locked) return;
  const recs = (await store.listRecords()).filter((r) => (all || !r.exportedAt) && r.status !== 'running').reverse();  // 古い順
  if (!recs.length) return;
  zipQueue = [];
  let cur = [], size = 0;
  for (const r of recs) {
    if (cur.length && size + sizeOf(r) > ZIP_LIMIT) { zipQueue.push(cur); cur = []; size = 0; }
    cur.push(r.id); size += sizeOf(r);
  }
  zipQueue.push(cur);
  zipTotal = zipQueue.length; zipFile = null;
  await buildNextZip();
}
async function buildNextZip() {
  const ids = zipQueue.shift();
  if (!ids) return;
  const no = zipTotal - zipQueue.length, label = zipTotal > 1 ? `zip ${no}/${zipTotal}: ` : '';
  $('exportbox').hidden = false; $('zip-share').disabled = true; $('zip-dl').disabled = true; $('zip-done').hidden = true;
  $('exportmsg').textContent = `${label}zip を作っています…(${ids.length} 件)`;
  try {
    const pick = [];
    for (const id of ids) { const r = await store.getRecord(id); if (r) pick.push(r); }
    const d = new Date(), p2 = (n) => String(n).padStart(2, '0');
    const root = `panel-feedback-${d.getFullYear()}${p2(d.getMonth() + 1)}${p2(d.getDate())}-${p2(d.getHours())}${p2(d.getMinutes())}${p2(d.getSeconds())}` + (zipTotal > 1 ? `-${no}of${zipTotal}` : '');
    const parts = await feedbackZipParts(pick, store.getBlob, root);
    const blob = new Blob(parts, { type: 'application/zip' });
    zipFile = { blob, name: root + '.zip', ids: pick.map((r) => r.id) };
    $('exportmsg').textContent = `${label}${pick.length} 件を zip にまとめました(${mb(blob.size)})。下のどちらかで取り出してください。` +
      (zipQueue.length ? `\n記録が多いので、zip を ${zipTotal} 個に分けています。取り出すと、次の zip を自動で作ります。` : '');
    $('zip-share').disabled = !(navigator.canShare && navigator.canShare({ files: [new File([blob], zipFile.name, { type: blob.type })] }));
    $('zip-dl').disabled = false;
  } catch (e) { zipQueue = []; $('exportmsg').textContent = 'zip を作れません: ' + (e && e.message ? e.message : e); log('zip: ' + (e && e.stack ? e.stack : e)); }
}
$('export-new').onclick = () => buildZip(false);
$('export-all').onclick = () => buildZip(true);

async function zipOut(share) {
  if (!zipFile || locked) return;
  const how = await deliver(zipFile.blob, zipFile.name, share);
  if (how === 'cancel') return;
  // 共有は、渡せたことが分かる。ファイルへの保存は分からないので、使う人に確かめてから印を付ける
  if (how === 'shared') await markExported(); else $('zip-done').hidden = false;
}
async function markExported() {
  if (!zipFile) return;
  const at = new Date().toISOString(), n = zipFile.ids.length;
  for (const id of zipFile.ids) { const r = await store.getRecord(id); if (r) { r.exportedAt = at; await store.putRecord(r); if (current && current.id === id) current.exportedAt = at; } }
  $('zip-done').hidden = true; $('zip-share').disabled = true; $('zip-dl').disabled = true;
  zipFile = null;
  await renderHistory();
  if (zipQueue.length) await buildNextZip();  // 続きの zip
  else $('exportmsg').textContent = `${n} 件を書き出し済みにしました。` + (zipTotal > 1 ? `zip ${zipTotal} 個を、すべて取り出しました。` : '');
}
$('zip-done').onclick = markExported;
$('zip-share').onclick = () => zipOut(true);
$('zip-dl').onclick = () => zipOut(false);

$('purge').onclick = async () => {
  const b = $('purge');
  if (b.dataset.sure !== '1') { b.dataset.sure = '1'; b.textContent = 'もう一度押すと、書き出し済みの記録を消します'; setTimeout(() => { b.dataset.sure = ''; b.textContent = '書き出し済みの記録を端末から消す'; }, 4000); return; }
  b.dataset.sure = ''; b.textContent = '書き出し済みの記録を端末から消す';
  for (const r of await store.listRecords()) if (r.exportedAt) { await store.deleteRecord(r.id); if (current && current.id === r.id) { current = null; $('result').hidden = true; } }
  zipFile = null; zipQueue = []; $('exportbox').hidden = true; ls.del('shown');
  await renderHistory();
};

// ---------- 情報と更新 ----------
async function renderInfo() {
  const est = await store.estimate();
  $('info').textContent = `版 ${cfgJson ? cfgJson.version : '-'}\n実行 ${mode || '-'}${wantCpu() ? '(CPU に固定)' : ''}\n` +
    `オフライン ${navigator.serviceWorker && navigator.serviceWorker.controller ? '可' : '不可(通信のある所でもう一度開く)'}` +
    (est && est.usage ? `\n端末の使用量 ${mb(est.usage)}` : '');
  $('toggle-ep').textContent = ls.get('ep') === 'wasm' ? 'GPU を使う(速い)' : 'CPU で数える(遅いが安定)';
  $('toggle-wait').textContent = waitOn() ? '数えたあとの読み直し待ち: オン(押すとオフ)' : '数えたあとの読み直し待ち: オフ(押すとオン)';
}
$('toggle-wait').onclick = async () => { if (waitOn()) ls.set('wait', '0'); else ls.del('wait'); await renderInfo(); };
$('toggle-ep').onclick = async () => {
  if (busy) return;
  if (ls.get('ep') === 'wasm') ls.del('ep'); else ls.set('ep', 'wasm');
  mode = ''; await releaseSessions();
  await renderInfo();
};

let swReg = null;
async function setupServiceWorker() {
  if (!('serviceWorker' in navigator)) return;
  const had = !!navigator.serviceWorker.controller;
  // 新しい版に入れ替わったら、読み直して新しい版で動かす(数えている途中なら、終わってから)
  // 新しい版に入れ替わったら、読み直して新しい版で動かす。開いた直後なら自動で、使っている途中なら押してもらう
  navigator.serviceWorker.addEventListener('controllerchange', () => {
    if (!had) return;
    if (!busy && !dirty && !zipFile && Date.now() - startedAt < 8000) { location.reload(); return; }
    reloadWanted = true;
    $('banner').textContent = '新しい版があります。ここを押すと読み直します'; $('banner').hidden = false;
  });
  $('banner').onclick = async () => { if (busy) return; await flushSave(); location.reload(); };
  try {
    swReg = await navigator.serviceWorker.register('sw.js');
    // 保存が済むのを待つ。保存に失敗しても起動は続ける
    await Promise.race([navigator.serviceWorker.ready, new Promise((res) => setTimeout(res, 4000))]);
  } catch (e) { log('オフライン用の保存に失敗: ' + e); }
}
$('update').onclick = async () => {
  if (!swReg) { $('info').textContent += '\nこの環境では更新を確かめられません'; return; }
  try { await swReg.update(); $('info').textContent += swReg.installing || swReg.waiting ? '\n新しい版を取り込んでいます…' : '\n最新の版です'; }
  catch (e) { $('info').textContent += '\n更新を確かめられません(通信なし?)'; }
};
document.addEventListener('visibilitychange', () => { if (document.visibilityState === 'visible' && swReg && !busy) swReg.update().catch(() => {}); });

// ---------- 起動 ----------
async function init() {
  const notes = ls.get('notes');
  if (notes) { log('前回の経過:' + notes); ls.del('notes'); }
  await setupServiceWorker();
  // サービスワーカーが付けるヘッダでスレッドが使えるようになるので、効いていなければ 1 回だけ読み直す
  if (!self.crossOriginIsolated && navigator.serviceWorker && navigator.serviceWorker.controller && !sessionStorage.getItem('reloaded')) {
    sessionStorage.setItem('reloaded', '1');
    location.reload();
    return;
  }
  cfgJson = await (await fetch('config.json')).json();
  threshold = cfgJson.threshold;
  P = { ...CFG, ...(cfgJson.pipeline || {}) };
  ort.env.wasm.wasmPaths = new URL('./ort/', location.href).href;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 2) : 1;
  store.persist().then((ok) => log(`端末の記録の保護 ${ok ? 'あり' : 'なし(空きが減ると、端末が記録を消すことがある)'}`));
  let pending = null;
  try {
    const id = ls.get('active');
    pending = id ? await store.getRecord(id) : null;
    // 数えている途中で止められた写真。モデルの準備の途中でまた止められても回数が進むよう、ここで数える
    if (pending && pending.status === 'running') { pending.crashes = (pending.crashes || 0) + 1; await store.putRecord(pending); }
    // 途中のまま取り残された記録は、数えきれなかった記録にそろえる
    for (const r of await store.listRecords()) if (r.status === 'running' && r.id !== id) { r.status = 'failed'; r.error = r.error || '途中で終わった'; await store.putRecord(r); }
  } catch (e) { log('記録の置き場を開けません: ' + e); }
  // モデルの準備の途中で続けて止められたら、CPU から始める
  const boots = +(ls.get('boot') || 0);
  ls.set('boot', String(boots + 1));
  const cpuFirst = boots >= 2 || (pending && pending.status === 'running' && pending.crashes >= GPU_CRASHES);
  if (boots >= 2) log('準備の途中で続けて止められたので、CPU で動かします');
  await makeSessions(!!cpuFirst);
  ls.del('boot');
  $('bar').value = 0;
  log(`版 ${cfgJson.version} / スレッド ${ort.env.wasm.numThreads}`);
  setBusy(false);
  setMsg('束の側面を、積み上がる方向が縦になるように撮ってください');
  if (await resumeIfNeeded()) return;
  // 直前に出していた結果を出し直す(数えたあとにページが読み直されても、結果が残るように)
  const shown = ls.get('shown');
  if (shown && !current) { const rec = await store.getRecord(shown); if (rec) await showRecord(rec); }
}

init().catch((e) => { setMsg('エラー: ' + (e && e.message ? e.message : e)); log(String(e && e.stack ? e.stack : e)); });
