// What the speech-alignment model heard in the separated vocal: 25 frames a second, for each of the
// song's lyric tokens (and the blank) how likely it is. Lines the known lyrics up with it (ctcAlign).
import { charTokens, ctcAlign, type Vocab } from './ctcAlign';

export class AlignFrames {
  tag = '';
  k = 0;
  readonly fps = 25;
  private rows = new Map<number, Uint8Array>();

  reset(tag: string) {
    this.tag = tag;
    this.k = 0;
    this.rows.clear();
  }
  add(m: { tag: string; t0: number; fps: number; n: number; k: number; q: string }) {
    if (m.tag !== this.tag || m.fps !== this.fps) return;
    if (this.k && m.k !== this.k) this.rows.clear();
    this.k = m.k;
    const s = atob(m.q);
    const u = new Uint8Array(s.length);
    for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
    const f0 = Math.round(m.t0 * this.fps);
    for (let i = 0; i < m.n; i++) this.rows.set(f0 + i, u.subarray(i * m.k, (i + 1) * m.k));
  }
  get size() {
    return this.rows.size;
  }
  /** Every frame between a and b (seconds) was heard. */
  covered(a: number, b: number) {
    if (!this.k) return false;
    for (let f = Math.max(0, Math.floor(a * this.fps)); f < Math.ceil(b * this.fps); f++) if (!this.rows.has(f)) return false;
    return true;
  }
  /** log-probabilities between a and b: frames × k */
  matrix(a: number, b: number): { lp: Float32Array; frames: number; f0: number } {
    const f0 = Math.max(0, Math.floor(a * this.fps));
    const f1 = Math.ceil(b * this.fps);
    const lp = new Float32Array((f1 - f0) * this.k);
    for (let f = f0; f < f1; f++) {
      const r = this.rows.get(f);
      if (r) for (let k = 0; k < this.k; k++) lp[(f - f0) * this.k + k] = -r[k] / 16;
    }
    return { lp, frames: f1 - f0, f0 };
  }
}

/** One lyric character to place: its line, its place in the line, the tokens it is written with. */
export interface AlignChar {
  line: number;
  part: number;
  ids: number[];
}

/** The lyric characters the model can write (Simplified forms, per line), and the token ids to ask for. */
export function alignPlan(simplifiedLines: string[][], v: Vocab): { chars: AlignChar[][]; ids: number[] } {
  const all = new Set<number>();
  const chars = simplifiedLines.map((cs, line) => {
    const out: AlignChar[] = [];
    cs.forEach((c, part) => {
      if (!/[㐀-鿿]/.test(c)) return;
      const ids = charTokens(c, v);
      if (!ids) return;
      ids.forEach((i) => all.add(i));
      out.push({ line, part, ids });
    });
    return out;
  });
  return { chars, ids: [...all].sort((a, b) => a - b) };
}

/**
 * The characters of some lines placed on the vocal between a and b (media seconds). col: token id ->
 * column (0 is the blank). Returns each character's start (media seconds) and how sure the model is.
 */
export function alignChars(store: AlignFrames, chars: AlignChar[], col: Map<number, number>, a: number, b: number): { starts: number[]; conf: number } | null {
  const seq: number[] = [];
  const owner: number[] = [];
  chars.forEach((c, i) =>
    c.ids.forEach((id) => {
      const k = col.get(id);
      if (k !== undefined) {
        seq.push(k);
        owner.push(i);
      }
    }),
  );
  if (seq.length < 3) return null;
  const m = store.matrix(a, b);
  const r = ctcAlign(m.lp, m.frames, store.k, seq);
  if (!r) return null;
  const starts = chars.map(() => NaN);
  r.spans.forEach((sp, k) => {
    if (sp && Number.isNaN(starts[owner[k]])) starts[owner[k]] = (m.f0 + sp[0]) / store.fps;
  });
  return { starts, conf: r.conf };
}
