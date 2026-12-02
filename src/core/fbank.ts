// Kaldi-style 80-band log-mel features (16 kHz, 25 ms windows every 10 ms, Povey window, no dither,
// frames centred like snip_edges=false): what the Chinese speech-alignment model was trained on.
const N_FFT = 512;
const WIN = 400;
const SHIFT = 160;
const mel = (f: number) => 1127 * Math.log(1 + f / 700);

let banks: Float32Array[] | null = null;
function melBanks() {
  if (banks) return banks;
  const n = 80;
  const lo = mel(20);
  const hi = mel(8000 - 400);
  const d = (hi - lo) / (n + 1);
  banks = [];
  for (let i = 0; i < n; i++) {
    const l = lo + i * d;
    const c = l + d;
    const r = c + d;
    const b = new Float32Array(N_FFT / 2 + 1);
    for (let k = 0; k <= N_FFT / 2; k++) {
      const m = mel((k * 16000) / N_FFT);
      if (m <= l || m >= r) continue;
      b[k] = Math.max(0, Math.min((m - l) / (c - l), (r - m) / (r - c)));
    }
    banks.push(b);
  }
  return banks;
}

const win = (() => {
  const w = new Float64Array(WIN);
  for (let i = 0; i < WIN; i++) w[i] = Math.pow(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (WIN - 1)), 0.85);
  return w;
})();

/** In-place radix-2 FFT of length N_FFT (re, im). */
function fft(re: Float64Array, im: Float64Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wr = Math.cos(ang);
    const wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1;
      let ci = 0;
      for (let j = 0; j < len / 2; j++) {
        const a = i + j;
        const b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci;
        const ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr;
        im[b] = im[a] - ti;
        re[a] += tr;
        im[a] += ti;
        const nr = cr * wr - ci * wi;
        ci = cr * wi + ci * wr;
        cr = nr;
      }
    }
  }
}

/** x: mono 16 kHz in [-1, 1] -> frames × 80 (row-major) and the frame count. */
export function fbank(x: Float32Array): { data: Float32Array; frames: number } {
  const B = melBanks();
  const n = Math.floor((x.length + SHIFT / 2) / SHIFT);
  const pad = WIN / 2 - SHIFT / 2;
  const at = (i: number) => {
    // reflected at both ends
    if (i < 0) i = -i - 1;
    if (i >= x.length) i = 2 * x.length - i - 1;
    return i >= 0 && i < x.length ? x[i] * 32768 : 0;
  };
  const out = new Float32Array(n * 80);
  const re = new Float64Array(N_FFT);
  const im = new Float64Array(N_FFT);
  const f = new Float64Array(WIN);
  for (let t = 0; t < n; t++) {
    let mean = 0;
    for (let i = 0; i < WIN; i++) {
      f[i] = at(t * SHIFT - pad + i);
      mean += f[i];
    }
    mean /= WIN;
    for (let i = 0; i < WIN; i++) f[i] -= mean;
    for (let i = WIN - 1; i > 0; i--) f[i] -= 0.97 * f[i - 1];
    f[0] -= 0.97 * f[0];
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < WIN; i++) re[i] = f[i] * win[i];
    fft(re, im);
    for (let b = 0; b < 80; b++) {
      const bank = B[b];
      let e = 0;
      for (let k = 0; k <= N_FFT / 2; k++) if (bank[k]) e += bank[k] * (re[k] * re[k] + im[k] * im[k]);
      out[t * 80 + b] = Math.log(Math.max(e, 1.1920929e-7));
    }
  }
  return { data: out, frames: n };
}
