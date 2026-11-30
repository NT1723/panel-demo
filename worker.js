// 推論を受け持つワーカー。写真 1 枚ごとに作り、数え終わったら親が止める(terminate)。
// iPhone の Safari では、推論の実行系(Asyncify で作った WebAssembly)をしばらく動かすと、あとから
// ブラウザの最適化コンパイラがメモリを大きく使い、ページごと止められることがある。ワーカーごと捨てて、それを避ける狙い。
import * as ort from './ort/ort.webgpu.min.mjs';

const T = 512;
let sessions = [];

async function runOne(s, x) {
  const t = new ort.Tensor('float32', x, [1, 3, T, T]);
  const o = (await s.run({ rgb: t })).out;
  const d = await o.getData();
  if (o.dispose) o.dispose();
  if (t.dispose) t.dispose();
  return d;
}

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'init') {
      ort.env.wasm.wasmPaths = m.wasmPaths;
      ort.env.wasm.numThreads = m.threads;
      const epOpt = m.ep === 'webgpu' ? { name: 'webgpu', storageBufferCacheMode: m.cache } : m.ep;
      for (const data of m.models) sessions.push(await ort.InferenceSession.create(data, { executionProviders: [epOpt], graphOptimizationLevel: 'all' }));
      let ms = 0;
      if (m.test) {  // 実際に通ることを確かめ、1 タイルの時間を測る
        for (const s of sessions) await runOne(s, new Float32Array(3 * T * T));
        const t1 = performance.now();
        for (const s of sessions) await runOne(s, new Float32Array(3 * T * T));
        ms = (performance.now() - t1) / sessions.length;
      }
      try { if (m.ep === 'webgpu' && ort.env.webgpu && ort.env.webgpu.device) ort.env.webgpu.device.lost.then((i) => self.postMessage({ type: 'lost', message: i && i.message })); } catch (err) { /* 無くてもよい */ }
      self.postMessage({ type: 'ready', id: m.id, ms });
    } else if (m.type === 'run') {
      const d = await runOne(sessions[m.model], m.x);
      const out = d.buffer.byteLength === d.byteLength ? d : new Float32Array(d);
      self.postMessage({ type: 'out', id: m.id, out }, [out.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: err && err.message ? err.message : String(err) });
  }
};
