// The Chinese speech-alignment model (k2-fsa zipformer CTC, Apache-2.0), on its own thread: it
// listens to the separated vocal and says, 25 times a second, how likely each of the song's lyric
// tokens is. The page lines the known lyrics up with that (core/ctcAlign). Nothing leaves the computer.
import * as ort from 'onnxruntime-web/webgpu';
import { fbank } from '../../src/core/fbank';

let session: ort.InferenceSession | null = null;

if ((self as any).name !== 'em-pthread')
  self.onmessage = async (e: MessageEvent) => {
    const m = e.data;
    try {
      if (m.type === 'init') {
        ort.env.wasm.wasmPaths = m.wasmPaths;
        ort.env.wasm.numThreads = 1;
        session = await ort.InferenceSession.create(new Uint8Array(m.bytes), { executionProviders: ['wasm'] });
        (self as any).postMessage({ type: 'ready' });
      } else if (m.type === 'run') {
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
        (self as any).postMessage({ type: 'out', id: m.id, T, K, q }, [q.buffer]);
      }
    } catch (err: any) {
      (self as any).postMessage({ type: 'error', id: m.id, message: String(err?.message ?? err) });
    }
  };
