// 2 段の推論(src/panel_counter/infer.py の写し)。DOM に依らない。
//   run(x: Float32Array(3*h*w, RGB 0〜1, CHW), h, w) -> Float32Array(4*h*w)  [重みマップ, 領域ロジット, log ピッチ, 誤差の見込み]
//   getWindow(scale, x0, y0, oh, ow) -> RGBA(oh*ow*4)。原寸の (x0 + x'/scale, y0 + y'/scale) が出力の (x', y')。画像の外は 0。
export const CFG = { mainPitch: 14, altRatio: 9 / 14, tile: 1024, overlap: 128, readQ: 0.6, wholeReduce: 4 };

const ceil32 = (v) => Math.max(64, Math.ceil(v / 32) * 32);

function toTensor(rgba, h, w, y0 = 0, x0 = 0, ph = h, pw = w) {
  const n = ph * pw, x = new Float32Array(3 * n);
  for (let y = 0; y < ph; y++) {
    let s = ((y0 + y) * w + x0) * 4, d = y * pw;
    for (let i = 0; i < pw; i++, s += 4, d++) {
      x[d] = rgba[s] / 255; x[n + d] = rgba[s + 1] / 255; x[2 * n + d] = rgba[s + 2] / 255;
    }
  }
  return x;
}

function tileStarts(len, tile, overlap) {
  const step = tile - overlap, out = new Set();
  for (let v = 0; v < Math.max(len - overlap, 1); v += step) out.add(Math.min(v, Math.max(len - tile, 0)));
  return [...out].sort((a, b) => a - b);
}

async function forward(run, rgba, h, w, cfg, tick) {
  const { tile, overlap } = cfg;
  if (h <= tile + overlap && w <= tile + overlap) {
    const o = await run(toTensor(rgba, h, w), h, w);
    tick && tick();
    return o;
  }
  const n = h * w, acc = new Float32Array(4 * n), wsum = new Float32Array(n);
  const ys = tileStarts(h, tile, overlap), xs = tileStarts(w, tile, overlap);
  for (const y of ys) for (const x of xs) {
    const ph = Math.min(tile, h - y), pw = Math.min(tile, w - x), pn = ph * pw;
    const o = await run(toTensor(rgba, h, w, y, x, ph, pw), ph, pw);
    for (let j = 0; j < ph; j++) {
      const wy = Math.min(j + 1, ph - j, overlap);
      for (let i = 0; i < pw; i++) {
        const wt = wy * Math.min(i + 1, pw - i, overlap), d = (y + j) * w + x + i, s = j * pw + i;
        acc[d] += o[s] * wt; acc[n + d] += o[pn + s] * wt; acc[2 * n + d] += o[2 * pn + s] * wt; acc[3 * n + d] += o[3 * pn + s] * wt;
        wsum[d] += wt;
      }
    }
    tick && tick();
  }
  for (let k = 0; k < 4; k++) for (let d = 0; d < n; d++) acc[k * n + d] /= wsum[d];
  return acc;
}

export function countTiles(h, w, cfg) {
  if (h <= cfg.tile + cfg.overlap && w <= cfg.tile + cfg.overlap) return 1;
  return tileStarts(h, cfg.tile, cfg.overlap).length * tileStarts(w, cfg.tile, cfg.overlap).length;
}

// 領域(ロジット > 0)のうち、面積が最大のひとかたまり(8 近傍)
function largestComponent(region, h, w) {
  const n = h * w, lab = new Int32Array(n), stack = new Int32Array(n);
  let best = 0, bestArea = 0, cur = 0;
  for (let p = 0; p < n; p++) {
    if (!(region[p] > 0) || lab[p]) continue;
    cur++;
    let sp = 0, area = 0;
    stack[sp++] = p; lab[p] = cur;
    while (sp) {
      const q = stack[--sp], qy = (q / w) | 0, qx = q - qy * w;
      area++;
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
    if (area > bestArea) { bestArea = area; best = cur; }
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
  const n = h * w, mask = largestComponent(out.subarray(n, 2 * n), h, w);
  const col = new Float32Array(w), s = new Float32Array(w), height = new Float32Array(w);
  const lp = [];
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const p = y * w + x;
    if (mask[p]) { col[x] += out[p]; s[x] += out[3 * n + p]; height[x] += 1; lp.push(out[2 * n + p]); }
  }
  let maxh = 0, x0 = w, x1 = -1, y0 = h, y1 = -1;
  for (let x = 0; x < w; x++) if (height[x] > maxh) maxh = height[x];
  const res = { mask, col, h, w, nColumns: 0, count: 0, width: Infinity, spread: 0, pitch: NaN };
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

export async function predict(getWindow, run, H, W, cfg = CFG, onProgress = null) {
  const s1 = 1 / cfg.wholeReduce;
  const h1 = ceil32(Math.floor(H / cfg.wholeReduce)), w1 = ceil32(Math.floor(W / cfg.wholeReduce));
  let done = 0, total = countTiles(h1, w1, cfg) * 3;  // 本段の大きさが決まるまでは仮
  const tick = () => { done++; onProgress && onProgress(done, Math.max(total, done)); };
  const o1 = await forward(run, await getWindow(s1, 0, 0, h1, w1), h1, w1, cfg, tick);
  const r1 = read(o1, h1, w1, cfg);
  const none = { found: false, count: 0, conf: 0, width: Infinity, spread: 0, altDiff: 0 };
  if (!r1.nColumns || !isFinite(r1.pitch)) return none;
  const pitch0 = r1.pitch / s1, m = 3 * pitch0;
  const x0 = Math.max(0, r1.bbox[0] / s1 - m), y0 = Math.max(0, r1.bbox[1] / s1 - m);
  const x1 = Math.min(W, r1.bbox[2] / s1 + m), y1 = Math.min(H, r1.bbox[3] / s1 + m);
  const stage = async (pitch) => {
    const s = Math.min(pitch / pitch0, 1), ow = ceil32((x1 - x0) * s), oh = ceil32((y1 - y0) * s);
    return { s, ow, oh };
  };
  const g2 = await stage(cfg.mainPitch), g3 = await stage(cfg.mainPitch * cfg.altRatio);
  total = done + countTiles(g2.oh, g2.ow, cfg) + countTiles(g3.oh, g3.ow, cfg);
  const img2 = await getWindow(g2.s, x0, y0, g2.oh, g2.ow);
  const o2 = await forward(run, img2, g2.oh, g2.ow, cfg, tick);
  const r2 = read(o2, g2.oh, g2.ow, cfg);
  const r3 = read(await forward(run, await getWindow(g3.s, x0, y0, g3.oh, g3.ow), g3.oh, g3.ow, cfg, tick), g3.oh, g3.ow, cfg);
  if (!r2.nColumns) return none;
  const count = r2.count, alt = r3.nColumns ? Math.abs(count - r3.count) : count;
  const conf = 1 / (1 + Math.max(r2.width, 0.5 * r2.spread, alt) / countTol(count));
  return { found: true, count, conf, width: r2.width, spread: r2.spread, altDiff: alt, pitch: r2.pitch, scale: g2.s,
    coarseCount: r1.count, image: img2, h: g2.oh, w: g2.ow, density: o2.subarray(0, g2.oh * g2.ow), mask: r2.mask };
}
