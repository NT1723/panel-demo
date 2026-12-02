// 記録を、学習や検証に戻すための zip にまとめる。DOM に依らない。形式は docs/spec/feedback-export.md。
import { zipParts, npy, utf8, csvRow } from './zip.js';

const EXT = { 'image/jpeg': 'jpg', 'image/png': 'png', 'image/heic': 'heic', 'image/heif': 'heif', 'image/webp': 'webp' };
export function photoFileName(rec) {
  const fromName = /\.([A-Za-z0-9]{2,5})$/.exec(rec.photo.name || '');
  return 'photo.' + (EXT[rec.photo.type] || (fromName ? fromName[1].toLowerCase() : 'jpg'));
}

// 写真の特徴のラベルの名前: 凹凸(板の出入り)、反射・てかり、影、写り込み・隠れ
export const TAGS = ['uneven', 'glare', 'shadow', 'clutter'];

// 1 件ぶんの meta.json の中身
export function metaOf(rec) {
  const p = rec.pred, m = rec.map;
  return {
    format: 1,
    id: rec.id,
    bundle_id: rec.bundleId || rec.id,  // 束の番号(その束の最初の記録の id)。同じ束として撮った写真は同じ番号
    created_at: rec.createdAt,
    status: rec.status,  // done(数えた)/ notfound(束が見つからない)/ failed(数えきれなかった)/ running(途中)
    true_count: rec.trueCount ?? null,  // 人が入れた真の枚数(未入力は null)
    true_count_inherited: !!rec.trueInherited,  // 同じ束の前の記録から引き継いだまま(使う人が直していない)
    note: rec.note || '',
    // 写真の特徴のラベル。true(あり)/ false(なし)/ null(付けていない)
    tags: Object.fromEntries(TAGS.map((k) => [k, rec.tags && typeof rec.tags[k] === 'boolean' ? rec.tags[k] : null])),
    photo: { file: photoFileName(rec), name: rec.photo.name || '', type: rec.photo.type || '', bytes: rec.photo.bytes, width: rec.photo.width ?? null, height: rec.photo.height ?? null },
    prediction: p ? {
      count: p.count, conf: p.conf, confident: p.confident, threshold: p.threshold, per_model: p.perModel,
      width: Number.isFinite(p.width) ? p.width : null, spread: p.spread, alt_diff: p.altDiff, model_diff: p.modelDiff,
      main_pitch: p.pitch, seconds: p.seconds, tiles: p.tiles,
    } : null,
    // マップの画素 (x, y) は、写真(向きを直したあと)の (offset[0] + x / scale, offset[1] + y / scale) に当たる
    map: m ? { density: 'density.npy', mask: 'mask.npy', shape: [m.h, m.w], scale: m.s, offset: [m.x0, m.y0], density_scale: m.densityScale } : null,
    app: rec.app || null,
    crashes: rec.crashes || 0,
    error: rec.error || null,
  };
}

const tagCell = (rec, k) => (rec.tags && typeof rec.tags[k] === 'boolean' ? (rec.tags[k] ? 1 : 0) : '');
const COLS = ['id', 'bundle_id', 'created_at', 'status', 'photo', 'width', 'height', 'pred_count', 'pred_conf', 'confident', 'threshold',
  'true_count', 'note', 'per_model', 'seconds', 'tiles', 'mode', 'app_version', ...TAGS.map((k) => 'tag_' + k)];
function rowOf(rec) {
  const p = rec.pred || {};
  return [rec.id, rec.bundleId || rec.id, rec.createdAt, rec.status, `${rec.id}/${photoFileName(rec)}`, rec.photo.width, rec.photo.height,
    p.count !== undefined ? p.count.toFixed(2) : '', p.conf !== undefined ? p.conf.toFixed(4) : '',
    p.confident === undefined ? '' : p.confident ? 1 : 0, p.threshold ?? '', rec.trueCount ?? '', rec.note || '',
    (p.perModel || []).map((v) => v.toFixed(2)).join(';'), p.seconds ?? '', p.tiles ?? '', (rec.app || {}).mode || '', (rec.app || {}).version || '', ...TAGS.map((k) => tagCell(rec, k))];
}

// records を zip の部品にする。getBlob(id, kind) は ArrayBuffer か undefined を返す。root は zip の中の最上位のフォルダ名
export async function feedbackZipParts(records, getBlob, root) {
  const entries = [], rows = [csvRow(COLS)];
  for (const rec of records) {
    const date = new Date(rec.createdAt), dir = `${root}/${rec.id}/`;
    const photo = await getBlob(rec.id, 'photo');
    if (photo) entries.push({ name: dir + photoFileName(rec), data: new Uint8Array(photo), date });
    entries.push({ name: dir + 'meta.json', data: utf8(JSON.stringify(metaOf(rec), null, 1)), compress: true, date });
    if (rec.map) {
      const den = await getBlob(rec.id, 'density'), mask = await getBlob(rec.id, 'mask');
      if (den) entries.push({ name: dir + 'density.npy', data: npy(new Uint16Array(den), [rec.map.h, rec.map.w]), compress: true, date });
      if (mask) entries.push({ name: dir + 'mask.npy', data: npy(new Uint8Array(mask), [rec.map.h, rec.map.w]), compress: true, date });
    }
    const overlay = await getBlob(rec.id, 'overlay');
    if (overlay) entries.push({ name: dir + 'overlay.jpg', data: new Uint8Array(overlay), date });
    rows.push(csvRow(rowOf(rec)));
  }
  entries.unshift({ name: `${root}/index.csv`, data: utf8('\ufeff' + rows.join('\r\n') + '\r\n'), compress: true });
  return zipParts(entries);
}

// 記録 1 件が zip の中で占める大きさの目安(バイト)。写真はそのまま、マップは圧縮後(1 画素あたり 1.5 バイトほど)、
// 重ね描きと meta で 0.3MB ほど
export const sizeOf = (rec) => (rec.photo.bytes || 0) + (rec.map ? rec.map.h * rec.map.w * 1.5 : 0) + 300000;

// 重みマップを 16 ビットに丸める。返す scale を掛けると元の値に戻る
export function quantizeDensity(density) {
  let max = 0;
  for (let i = 0; i < density.length; i++) if (density[i] > max) max = density[i];
  const scale = max > 0 ? max / 65535 : 1, out = new Uint16Array(density.length);
  for (let i = 0; i < density.length; i++) out[i] = Math.round(Math.max(0, density[i]) / scale);
  return { data: out, scale };
}
