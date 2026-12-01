// 2 段の推論(src/panel_counter/infer.py の写し)。DOM に依らない。
//   runs[i](x: Float32Array(3*T*T, RGB 0〜1, CHW)) -> Float32Array(4*T*T)  [重みマップ, 領域ロジット, log ピッチ, 誤差の見込み]
//     入力はいつも T×T(cfg.tile)。形を固定して、GPU のメモリを取り直さないようにしている。
//   getWindow(scale, x0, y0, oh, ow) -> RGBA(oh*ow*4)。原寸の (x0 + x'/scale, y0 + y'/scale) が出力の (x', y')。画像の外は 0。
// 通し方の項目は infer.py の Variant と同じ意味:
//   wholeReduce(粗い段の縮め方)、shareCoarse(粗い段を 1 つ目のモデルだけで通す)、mainPitch(本段のピッチ)、
//   altRatio(数え直しのピッチの比。0 で数え直さない)、maxWidth(本段で切り出す幅の上限。0 で絞らない)
export const CFG = { mainPitch: 14, altRatio: 9 / 14, tile: 512, overlap: 128, readQ: 0.6, wholeReduce: 4, shareCoarse: false, maxWidth: 0, pickMass: false };

const ceil32 = (v) => Math.max(64, Math.ceil(v / 32) * 32);

function tileStarts(len, tile, overlap) {
  const step = tile - overlap, out = new Set();
  for (let v = 0; v < Math.max(len - overlap, 1); v += step) out.add(Math.min(v, Math.max(len - tile, 0)));
  return [...out].sort((a, b) => a - b);
}

export function countTiles(h, w, cfg) {
  return tileStarts(Math.max(h, cfg.tile), cfg.tile, cfg.overlap).length * tileStarts(Math.max(w, cfg.tile), cfg.tile, cfg.overlap).length;
}

// 画像(RGBA、h×w)を T×T のタイルに分けて通し、重なりは縁ほど軽くして平均する。T に足りない所は黒で埋める
async function forward(run, rgba, h, w, cfg, tick) {
  const T = cfg.tile, overlap = cfg.overlap, H = Math.max(h, T), W = Math.max(w, T);
  const n = h * w, acc = new Float32Array(4 * n), wsum = new Float32Array(n), tn = T * T;
  const x = new Float32Array(3 * tn);
  for (const ty of tileStarts(H, T, overlap)) for (const tx of tileStarts(W, T, overlap)) {
    x.fill(0);
    const hh = Math.min(T, h - ty), ww = Math.min(T, w - tx);
    for (let j = 0; j < hh; j++) {
      let s = ((ty + j) * w + tx) * 4, d = j * T;
      for (let i = 0; i < ww; i++, s += 4, d++) {
        x[d] = rgba[s] / 255; x[tn + d] = rgba[s + 1] / 255; x[2 * tn + d] = rgba[s + 2] / 255;
      }
    }
    const o = await run(x);
    for (let j = 0; j < hh; j++) {
      const wy = Math.min(j + 1, T - j, overlap);
      for (let i = 0; i < ww; i++) {
        const wt = wy * Math.min(i + 1, T - i, overlap), d = (ty + j) * w + tx + i, s = j * T + i;
        acc[d] += o[s] * wt; acc[n + d] += o[tn + s] * wt; acc[2 * n + d] += o[2 * tn + s] * wt; acc[3 * n + d] += o[3 * tn + s] * wt;
        wsum[d] += wt;
      }
    }
    tick && tick();
  }
  for (let k = 0; k < 4; k++) for (let d = 0; d < n; d++) acc[k * n + d] /= wsum[d];
  return acc;
}

// 領域(ロジット > 0)のうち、ひとかたまり(8 近傍)を選ぶ。density を渡すと、重みの和が最大のかたまり
// (板がいちばん多く写っている、最も確かな束)。渡さなければ、面積が最大のかたまり
function largestComponent(region, h, w, density) {
  const n = h * w, lab = new Int32Array(n), stack = new Int32Array(n);
  let best = 0, bestArea = 0, cur = 0;
  for (let p = 0; p < n; p++) {
    if (!(region[p] > 0) || lab[p]) continue;
    cur++;
    let sp = 0, area = 0;
    stack[sp++] = p; lab[p] = cur;
    while (sp) {
      const q = stack[--sp], qy = (q / w) | 0, qx = q - qy * w;
      area += density ? density[q] : 1;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = qy + dy;
        if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = qx + dx;
          if (xx < 0 || xx >= w) continue;
          const r = yy * w + xx;
          if (region[r] > 0 && !lab[r]) { lab[r] = cur; stack[sp++] = r; }
        }
      }
    }
    if (!best || area > bestArea) { bestArea = area; best = cur; }
  }
  const mask = new Uint8Array(n);
  if (best) for (let p = 0; p < n; p++) mask[p] = lab[p] === best ? 1 : 0;
  return mask;
}

function quantile(sorted, q) {
  const pos = q * (sorted.length - 1), lo = Math.floor(pos), hi = Math.min(lo + 1, sorted.length - 1);
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

function read(out, h, w, cfg) {
  const n = h * w, mask = largestComponent(out.subarray(n, 2 * n), h, w, cfg && cfg.pickMass ? out.subarray(0, n) : null);
  const col = new Float32Array(w), s = new Float32Array(w), height = new Float32Array(w);
  const lp = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (mask[p]) { col[x] += out[p]; s[x] += out[3 * n + p]; height[x] += 1; lp.push(out[2 * n + p]); }
  }
  let maxh = 0, x0 = w, x1 = -1, y0 = h, y1 = -1;
  for (let x = 0; x < w; x++) if (height[x] > maxh) maxh = height[x];
  const res = { mask, height, h, w, nColumns: 0, count: 0, width: Infinity, spread: 0, pitch: NaN };
  if (!lp.length) return res;
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  res.bbox = [x0, y0, x1 + 1, y1 + 1];
  const lps = Float32Array.from(lp).sort();
  res.pitch = Math.exp(lps[(lps.length - 1) >> 1]);
  const thr = Math.max(0.5 * maxh, 1), v = [];
  let ssum = 0;
  for (let x = 0; x < w; x++) if (height[x] >= thr) { v.push(col[x]); ssum += s[x] + 0.05; }
  if (!v.length) return res;
  const vs = Float32Array.from(v).sort();
  res.nColumns = v.length;
  res.count = quantile(vs, cfg.readQ);
  res.width = ssum / v.length;
  res.spread = quantile(vs, 0.75) - quantile(vs, 0.25);
  return res;
}

export const countTol = (c) => Math.min(3, Math.max(1, Math.round(0.15 * c)));

// 粗い段の大きさ(写真全体を縮めたもの)
export function coarseSize(H, W, cfg) {
  return [ceil32(Math.floor(H / cfg.wholeReduce)), ceil32(Math.floor(W / cfg.wholeReduce))];
}

// 粗い段: 束の範囲(原寸)と、おおよそのピッチ(原寸)
async function coarse(getWindow, run, H, W, cfg, tick) {
  const s1 = 1 / cfg.wholeReduce, [h1, w1] = coarseSize(H, W, cfg);
  const r1 = read(await forward(run, await getWindow(s1, 0, 0, h1, w1), h1, w1, cfg, tick), h1, w1, cfg);
  if (!r1.nColumns || !isFinite(r1.pitch)) return { found: false };
  const pitch0 = r1.pitch / s1, m = 3 * pitch0;
  let x0 = Math.max(0, r1.bbox[0] / s1 - m), x1 = Math.min(W, r1.bbox[2] / s1 + m);
  const y0 = Math.max(0, r1.bbox[1] / s1 - m), y1 = Math.min(H, r1.bbox[3] / s1 + m);
  const s2 = Math.min(cfg.mainPitch / pitch0, 1);
  if (cfg.maxWidth && (x1 - x0) * s2 > cfg.maxWidth) {
    // 幅を絞る: 束の高さの和がいちばん大きい横の範囲(束の全体がよく写っている所)を選ぶ。同点なら真ん中
    const wwin = Math.max(1, Math.round(cfg.maxWidth / s2 * s1)), cs = new Float64Array(w1 + 1);
    for (let x = 0; x < w1; x++) cs[x + 1] = cs[x] + r1.height[x];
    let best = -1;
    const sums = [];
    for (let i = 0; i + wwin <= w1; i++) { const v = cs[i + wwin] - cs[i]; sums.push(v); if (v > best) best = v; }
    const ties = [];
    for (let i = 0; i < sums.length; i++) if (sums[i] >= best - 1e-9) ties.push(i);
    if (ties.length) {
      x0 = Math.max(0, ties[ties.length >> 1] / s1);
      x1 = Math.min(W, x0 + cfg.maxWidth / s2);
    }
  }
  return { found: true, pitch0, bbox: [x0, y0, x1, y1] };
}

const geo = (c1, pitch) => {
  const s = Math.min(pitch / c1.pitch0, 1), [x0, y0, x1, y1] = c1.bbox;
  return { s, x0, y0, ow: ceil32((x1 - x0) * s), oh: ceil32((y1 - y0) * s) };
};

// モデルが複数なら枚数は平均し、モデルの間の食い違い(最大と最小の差)を信頼度に入れる。
// ck は途中経過の置き場({ get(key), put(key, value) })。渡すと、済んだ段を飛ばして続きから数える
// (途中でページが止められても、開き直して続けられるように)。段の鍵は c<i>(粗い段)、m<i>(本段)、a<i>(数え直し)。
export async function predict(getWindow, runs, H, W, cfg = CFG, onProgress = null, ck = null) {
  const n = runs.length, [h1, w1] = coarseSize(H, W, cfg), tCoarse = countTiles(h1, w1, cfg);
  const get = (k) => (ck ? ck.get(k) : undefined), put = async (k, v) => { if (ck) await ck.put(k, v); };
  let done = 0, stage = '';
  const plan = new Array(n).fill(null);  // モデルごとの、通すタイルの数(分かった段から確かな数に置き換える)
  const total = () => plan.reduce((a, p, i) => a + (p !== null ? p : (cfg.shareCoarse && i > 0 ? 0 : tCoarse) + 2 * tCoarse), 0);
  const report = () => { onProgress && onProgress(done, Math.max(total(), done + 1), stage); };
  const tick = () => { done++; report(); };
  const say = (i, s) => { stage = `モデル ${i + 1}/${n} ${s}`; report(); };
  const rs = [];
  let shared = null;
  for (let i = 0; i < n; i++) {
    let c1 = cfg.shareCoarse && i > 0 ? shared : get('c' + i);
    const ownCoarse = !(cfg.shareCoarse && i > 0);
    if (!c1) { say(i, '束を探す'); c1 = await coarse(getWindow, runs[i], H, W, cfg, tick); await put('c' + i, c1); }
    else if (ownCoarse) done += tCoarse;
    if (i === 0) shared = c1;
    if (!c1.found) { plan[i] = ownCoarse ? tCoarse : 0; rs.push({ found: false }); continue; }
    const g2 = geo(c1, cfg.mainPitch), g3 = cfg.altRatio ? geo(c1, cfg.mainPitch * cfg.altRatio) : null;
    const t2 = countTiles(g2.oh, g2.ow, cfg), t3 = g3 ? countTiles(g3.oh, g3.ow, cfg) : 0;
    plan[i] = (ownCoarse ? tCoarse : 0) + t2 + t3;
    let m = get('m' + i);
    if (!m) {
      say(i, `数える ${g2.ow}×${g2.oh}`);
      const o2 = await forward(runs[i], await getWindow(g2.s, g2.x0, g2.y0, g2.oh, g2.ow), g2.oh, g2.ow, cfg, tick);
      const r2 = read(o2, g2.oh, g2.ow, cfg);
      m = { nColumns: r2.nColumns, count: r2.count, width: r2.width, spread: r2.spread, pitch: r2.pitch };
      // 重ね描きと書き出しに使うのは 1 つ目のモデルのマップだけ
      if (i === 0) { m.density = o2.slice(0, g2.oh * g2.ow); m.mask = r2.mask; }
      await put('m' + i, m);
    } else done += t2;
    if (!m.nColumns) { rs.push({ found: false }); continue; }
    let alt = 0;
    if (g3) {
      let a = get('a' + i);
      if (!a) {
        say(i, `数え直す ${g3.ow}×${g3.oh}`);
        const r3 = read(await forward(runs[i], await getWindow(g3.s, g3.x0, g3.y0, g3.oh, g3.ow), g3.oh, g3.ow, cfg, tick), g3.oh, g3.ow, cfg);
        a = { nColumns: r3.nColumns, count: r3.count };
        await put('a' + i, a);
      } else done += t3;
      alt = a.nColumns ? Math.abs(m.count - a.count) : m.count;
    }
    rs.push({ found: true, count: m.count, width: m.width, spread: m.spread, alt, pitch: m.pitch,
      map: m.density ? { s: g2.s, x0: g2.x0, y0: g2.y0, h: g2.oh, w: g2.ow, density: m.density, mask: m.mask } : null });
  }
  const ok = rs.filter((r) => r.found);
  if (!ok.length) return { found: false, count: 0, conf: 0, tiles: done };
  const cs = ok.map((r) => r.count), mean = (a) => a.reduce((p, q) => p + q, 0) / a.length;
  const count = mean(cs), width = mean(ok.map((r) => r.width)), spread = mean(ok.map((r) => r.spread));
  const alt = Math.max(...ok.map((r) => r.alt));
  const mdiff = ok.length === rs.length ? Math.max(...cs) - Math.min(...cs) : count;
  const conf = 1 / (1 + Math.max(width, 0.5 * spread, alt, mdiff) / countTol(count));
  const map = (ok.find((r) => r.map) || {}).map || null;
  return { found: true, count, conf, width, spread, altDiff: alt, modelDiff: mdiff, perModel: cs, pitch: ok[0].pitch, map, tiles: done };
}
