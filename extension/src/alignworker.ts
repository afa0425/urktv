// The helper models, on their own thread: the Chinese speech-alignment model (k2-fsa zipformer CTC,
// Apache-2.0) and the pitch model (FCPE, MIT). Both listen to the separated vocal (16 kHz); nothing
// leaves the computer.
import * as ort from 'onnxruntime-web/webgpu';
import { fbank } from '../../src/core/fbank';

const sessions = new Map<string, ort.InferenceSession>();
// FCPE's 360 bins, evenly spaced in cents between 32.7 and 1975.5 Hz
const C0 = 1200 * Math.log2(32.7 / 10);
const C1 = 1200 * Math.log2(1975.5 / 10);
const FCPE_CENTS = Array.from({ length: 360 }, (_, i) => C0 + ((C1 - C0) * i) / 359);
const FCPE_VOICED = 0.33;

if ((self as any).name !== 'em-pthread')
  self.onmessage = async (e: MessageEvent) => {
    const m = e.data;
    const name: string = m.name ?? 'align';
    try {
      if (m.type === 'init') {
        ort.env.wasm.wasmPaths = m.wasmPaths;
        ort.env.wasm.numThreads = 1;
        sessions.set(name, await ort.InferenceSession.create(new Uint8Array(m.bytes), { executionProviders: ['wasm'] }));
        (self as any).postMessage({ type: 'ready', name });
      } else if (m.type === 'run' && name === 'pitch') {
        // pitch every 10 ms (frame i at i*10 ms + 5 ms): the salience-weighted mean of the bins around the peak
        const s = sessions.get('pitch');
        if (!s) throw new Error('not ready');
        const out = await s.run({ audio: new ort.Tensor('float32', m.audio as Float32Array, [1, (m.audio as Float32Array).length]) });
        const sal = out.salience.data as Float32Array;
        const T = (out.salience.dims as number[])[1];
        const f0 = new Float32Array(T);
        for (let t = 0; t < T; t++) {
          const row = t * 360;
          let pk = 0;
          for (let k = 1; k < 360; k++) if (sal[row + k] > sal[row + pk]) pk = k;
          if (sal[row + pk] <= FCPE_VOICED) continue;
          let w = 0;
          let c = 0;
          for (let k = Math.max(0, pk - 4); k <= Math.min(359, pk + 4); k++) {
            const v = Math.max(0, sal[row + k]);
            w += v;
            c += v * FCPE_CENTS[k];
          }
          f0[t] = w > 0 ? 10 * Math.pow(2, c / w / 1200) : 0;
        }
        (self as any).postMessage({ type: 'out', id: m.id, name, f0 }, [f0.buffer]);
      } else if (m.type === 'run') {
        const session = sessions.get('align');
        if (!session) throw new Error('not ready');
        const f = fbank(m.audio as Float32Array);
        const out = await session.run({
          x: new ort.Tensor('float32', f.data, [1, f.frames, 80]),
          x_lens: new ort.Tensor('int64', BigInt64Array.from([BigInt(f.frames)]), [1]),
        });
        const lp = out.log_probs.data as Float32Array;
        const [, T, V] = out.log_probs.dims as number[];
        const ids = m.ids as Int32Array;
        const K = ids.length;
        // only the song's own tokens (and the blank), as -log p in 1/16 steps: small to send
        const q = new Uint8Array(T * K);
        for (let t = 0; t < T; t++) for (let k = 0; k < K; k++) q[t * K + k] = Math.min(255, Math.round(-lp[t * V + ids[k]] * 16));
        (self as any).postMessage({ type: 'out', id: m.id, name, T, K, q }, [q.buffer]);
      }
    } catch (err: any) {
      (self as any).postMessage({ type: 'error', id: m.id, name, message: String(err?.message ?? err) });
    }
  };
