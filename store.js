// 端末の中の記録の置き場(IndexedDB)。写真・予測・真の枚数を、書き出すまで端末に持っておく。
//   records: 1 枚の写真の記録(小さい項目だけ。鍵は id)
//   blobs:   記録に付く大きいもの(鍵は "<id>/<種類>"。photo / density / mask / overlay)
//   ckpt:    数えている途中の経過(鍵は "<id>/<段>")。数え終えたら消す
const DB = 'panel-counter', VER = 1;
let dbp = null;

function open() {
  if (!dbp) {
    dbp = new Promise((res, rej) => {
      const r = indexedDB.open(DB, VER);
      r.onupgradeneeded = () => {
        const db = r.result;
        if (!db.objectStoreNames.contains('records')) db.createObjectStore('records', { keyPath: 'id' });
        if (!db.objectStoreNames.contains('blobs')) db.createObjectStore('blobs');
        if (!db.objectStoreNames.contains('ckpt')) db.createObjectStore('ckpt');
      };
      r.onsuccess = () => {
        // 端末が接続を切ったら(裏に回ったあとなど)、次に使うときに開き直す
        r.result.onclose = () => { dbp = null; };
        r.result.onversionchange = () => { r.result.close(); dbp = null; };
        res(r.result);
      };
      r.onerror = () => { dbp = null; rej(r.error); };
      r.onblocked = () => { dbp = null; rej(new Error('記録の置き場を開けません(ほかのタブが使用中)')); };
    });
  }
  return dbp;
}

// 1 つの取引で fn(store...) を呼び、取引が済んだら fn の返した要求の結果を返す
async function tx(names, mode, fn) {
  let db = await open(), t;
  try { t = db.transaction(names, mode); }
  catch (e) { dbp = null; db = await open(); t = db.transaction(names, mode); }  // 接続が切れていたら、開き直して 1 回だけやり直す
  return new Promise((res, rej) => {
    const out = fn(...names.map((n) => t.objectStore(n)));
    t.oncomplete = () => res(out && 'result' in out ? out.result : out);
    t.onerror = () => rej(t.error);
    t.onabort = () => rej(t.error || new Error('記録の書き込みが中断された(空きが足りない可能性)'));
  });
}

const range = (id) => IDBKeyRange.bound(id + '/', id + '/\uffff');

export const putRecord = (rec) => tx(['records'], 'readwrite', (s) => s.put(rec));
export const getRecord = (id) => tx(['records'], 'readonly', (s) => s.get(id));
export async function listRecords() {
  const all = await tx(['records'], 'readonly', (s) => s.getAll());
  return all.sort((a, b) => (a.id < b.id ? 1 : -1));  // 新しい順(id は時刻で始まる)
}
export const deleteRecord = (id) => tx(['records', 'blobs', 'ckpt'], 'readwrite', (r, b, c) => { r.delete(id); b.delete(range(id)); c.delete(range(id)); });

export const putBlob = (id, kind, buf) => tx(['blobs'], 'readwrite', (s) => s.put(buf, `${id}/${kind}`));
export const getBlob = (id, kind) => tx(['blobs'], 'readonly', (s) => s.get(`${id}/${kind}`));

export const putCkpt = (id, key, value) => tx(['ckpt'], 'readwrite', (s) => s.put(value, `${id}/${key}`));
export const clearCkpt = (id) => tx(['ckpt'], 'readwrite', (s) => s.delete(range(id)));
// 途中経過を全部読む → Map(段 → 値)
export async function loadCkpt(id) {
  const db = await open();
  return new Promise((res, rej) => {
    const out = new Map(), req = db.transaction(['ckpt'], 'readonly').objectStore('ckpt').openCursor(range(id));
    req.onsuccess = () => { const c = req.result; if (!c) return res(out); out.set(String(c.key).slice(id.length + 1), c.value); c.continue(); };
    req.onerror = () => rej(req.error);
  });
}

// 端末の空きの目安 { usage, quota }(バイト)。分からなければ null
export async function estimate() {
  try { return navigator.storage && navigator.storage.estimate ? await navigator.storage.estimate() : null; } catch (e) { return null; }
}
// 端末が勝手に消さないように頼む(聞き入れられたかを返す)
export async function persist() {
  try { return navigator.storage && navigator.storage.persist ? await navigator.storage.persist() : false; } catch (e) { return false; }
}

// 記録の id: 時刻(端末の時計) + 乱数。並べると時刻の順になる
export function newId(d = new Date()) {
  const p = (n, w = 2) => String(n).padStart(w, '0');
  return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}-${Math.random().toString(36).slice(2, 6).padEnd(4, '0')}`;
}
