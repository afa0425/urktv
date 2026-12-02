// Forced alignment: the lyrics are known, the speech model says frame by frame how likely each
// token is; the most likely way the known tokens line up with the frames gives every character's
// time (CTC Viterbi). The model's tokens are byte-level BPE pieces (icefall): a common Chinese
// character is one token, a rare one is split into its UTF-8 bytes.

// icefall's printable stand-ins for the 256 byte values
const P = [
  ...range(256, 287), ...range(32, 126), ...range(288, 305), ...range(308, 318), ...range(321, 328), ...range(330, 382), ...range(384, 422),
];
function range(a: number, b: number) {
  return Array.from({ length: b - a + 1 }, (_, i) => a + i);
}
const B2C = P.map((c) => String.fromCharCode(c));

export interface Vocab {
  /** token text (without the word mark) -> id */
  ids: Map<string, number>;
  longest: number;
}

/** tokens.txt ("<text> <id>" per line) -> vocabulary. */
export function parseTokens(txt: string): Vocab {
  const ids = new Map<string, number>();
  let longest = 1;
  for (const line of txt.split('\n')) {
    const i = line.lastIndexOf(' ');
    if (i <= 0) continue;
    const id = Number(line.slice(i + 1));
    const t = line.slice(0, i).replace(/▁/g, '');
    if (id <= 2 || !t) continue; // <blk> <sos/eos> <unk>
    if (!ids.has(t)) ids.set(t, id);
    longest = Math.max(longest, t.length);
  }
  return { ids, longest };
}

/** A character -> its token ids (null: the model cannot write it, e.g. Latin letters it never saw). */
export function charTokens(ch: string, v: Vocab): number[] | null {
  const s = [...new TextEncoder().encode(ch)].map((b) => B2C[b]).join('');
  const out: number[] = [];
  let i = 0;
  while (i < s.length) {
    let found = 0;
    for (let j = Math.min(s.length, i + v.longest); j > i; j--) {
      const id = v.ids.get(s.slice(i, j));
      if (id !== undefined) {
        out.push(id);
        found = j;
        break;
      }
    }
    if (!found) return null;
    i = found;
  }
  return out;
}

/**
 * CTC Viterbi. logp: frames × cols (row-major) of log-probabilities, column 0 the blank;
 * seq: column indices of the tokens to align, in order. Returns each token's first and last frame,
 * and the mean log-probability of the tokens' own frames (how sure the model is).
 */
export function ctcAlign(logp: Float32Array, frames: number, cols: number, seq: number[]): { spans: ([number, number] | null)[]; conf: number } | null {
  const L = seq.length;
  if (!L || frames < L) return null;
  const S = 2 * L + 1;
  const ext = new Int32Array(S);
  for (let s = 0; s < S; s++) ext[s] = s % 2 ? seq[(s - 1) >> 1] : 0;
  const NEG = -1e30;
  let prev = new Float64Array(S).fill(NEG);
  let cur = new Float64Array(S);
  const bp = new Uint8Array(frames * S);
  prev[0] = logp[ext[0]];
  if (S > 1) prev[1] = logp[ext[1]];
  for (let t = 1; t < frames; t++) {
    const row = t * cols;
    // a token cannot start before there is room for those before it, nor end too late for the rest
    const sMin = Math.max(0, S - 2 * (frames - t) - 1);
    const sMax = Math.min(S - 1, 2 * t + 1);
    cur.fill(NEG);
    for (let s = sMin; s <= sMax; s++) {
      let best = prev[s];
      let b = 0;
      if (s >= 1 && prev[s - 1] > best) {
        best = prev[s - 1];
        b = 1;
      }
      if (s >= 2 && ext[s] !== 0 && ext[s] !== ext[s - 2] && prev[s - 2] > best) {
        best = prev[s - 2];
        b = 2;
      }
      if (best <= NEG) continue;
      cur[s] = best + logp[row + ext[s]];
      bp[t * S + s] = b;
    }
    [prev, cur] = [cur, prev];
  }
  let s = S > 1 && prev[S - 2] > prev[S - 1] ? S - 2 : S - 1;
  if (prev[s] <= NEG) return null;
  const spans: ([number, number] | null)[] = new Array(L).fill(null);
  let sum = 0;
  let cnt = 0;
  for (let t = frames - 1; t >= 0; t--) {
    if (s % 2) {
      const k = (s - 1) >> 1;
      const sp = spans[k];
      spans[k] = sp ? [t, sp[1]] : [t, t];
      sum += logp[t * cols + ext[s]];
      cnt++;
    }
    s -= bp[t * S + s];
  }
  return { spans, conf: cnt ? sum / cnt : -99 };
}
