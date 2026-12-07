"""
Vocal and accompaniment SDR of the site's FAST separator (models.json "backing.fast" = UVR-MDX-NET 9703,
the ONNX file from its official URL), run on the CPU with onnxruntime exactly the way the site runs it
(src/separate/mdx.ts, MODELS.mid), so our own models can be compared with what users have today.

Site processing mirrored here (mdx.ts):
  input     stereo 44.1 kHz float, as decoded (no normalisation)
  STFT      n_fft 6144, hop 1024, periodic Hann, centred with reflect padding inside each chunk,
            first dim_f = 2048 bins kept, layout [1, 4, 2048, 256] = (L re, L im, R re, R im)
  chunks    dim_t = 256 frames = 261120 samples; nFft/2 = 3072 samples thrown away on each side, so each
            run adds 254976 new samples; the song is zero-padded at both ends
  inverse   bins 2048..3072 = 0, Hermitian, overlap-add with the window / window-square envelope
  output    primary stem = vocals; vocals = out * 1.03 (compensate), accompaniment = mix - vocals
SDR = MSST's utils.metrics.sdr per song (same as eval_sdr.py); accompaniment reference = other.* (eval_sdr's
default --acc-ref other).  The report gives mean and median.

  CUDA_VISIBLE_DEVICES=-1 venv-msst/Scripts/python.exe pipeline/sepmodel/eval_site_fast.py \
      --model C:/Users/AFA/urktv-work/models/site/UVR_MDXNET_1_9703.onnx \
      --valid C:/Users/AFA/urktv-work/data/msst-cmn-v1/valid --out C:/Users/AFA/urktv-work/exp/sep/eval_site_fast.json \
      --save-stems C:/Users/AFA/urktv-work/exp/site_eval/mdx9703_22k
--save-stems keeps what the extension's pitch path sees (offscreen.ts down(): 22.05 kHz mono, the mean of
2 samples x 2 channels) of the vocal and the accompaniment, for pipeline/pitchmodel/eval_site_pitch.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

MSST = Path('C:/Users/AFA/urktv-work/code/msst')

# src/separate/mdx.ts MODELS.mid
N_FFT, DIM_F, DIM_T, HOP, COMPENSATE = 6144, 2048, 256, 1024, 1.03


def read(path: Path) -> np.ndarray:
    y, _ = sf.read(str(path), dtype='float32', always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    return y[:, :2].T.copy()  # (2, n)


def find(folder: Path, stem: str) -> Path | None:
    for ext in ('flac', 'wav'):
        if (folder / f'{stem}.{ext}').exists():
            return folder / f'{stem}.{ext}'
    return None


class Spectral:
    """Port of mdx.ts Spectral (float64 FFTs, float32 model I/O)."""

    def __init__(self, n_fft=N_FFT, dim_f=DIM_F, dim_t=DIM_T, hop=HOP):
        self.n_fft, self.dim_f, self.dim_t, self.hop = n_fft, dim_f, dim_t, hop
        self.win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)  # periodic, like torch
        self.chunk = hop * (dim_t - 1)
        env = np.zeros(self.chunk + n_fft)
        for t in range(dim_t):
            env[t * hop: t * hop + n_fft] += self.win ** 2
        self.env_inv = np.where(env > 1e-10, 1 / np.maximum(env, 1e-30), 0)
        # frame sample indices with reflect padding (torch.stft center=True) inside the chunk
        j = np.arange(dim_t)[:, None] * hop - n_fft // 2 + np.arange(n_fft)[None, :]
        n = self.chunk
        j = np.where(j < 0, -j, j)
        j = np.where(j >= n, 2 * (n - 1) - j, j)
        self.idx = j

    def stft(self, ch: np.ndarray) -> np.ndarray:
        """ch (2, chunk) -> (1, 4, dim_f, dim_t) float32."""
        out = np.empty((4, self.dim_f, self.dim_t), np.float32)
        for c in range(2):
            fr = ch[c].astype(np.float64)[self.idx] * self.win[None, :]  # (dim_t, n_fft)
            X = np.fft.rfft(fr, axis=1)[:, : self.dim_f]  # (dim_t, dim_f)
            out[2 * c] = X.real.T
            out[2 * c + 1] = X.imag.T
        return out[None]

    def istft(self, spec: np.ndarray) -> np.ndarray:
        """(1, 4, dim_f, dim_t) -> (2, chunk) float32."""
        spec = spec[0].astype(np.float64)
        half = self.n_fft // 2
        res = []
        for c in range(2):
            X = np.zeros((self.dim_t, half + 1), np.complex128)
            X[:, : self.dim_f] = (spec[2 * c] + 1j * spec[2 * c + 1]).T
            X[:, 0] = X[:, 0].real  # im[0] = 0 (im[half] is 0 already: dim_f < half)
            fr = np.fft.irfft(X, n=self.n_fft, axis=1) * self.win[None, :]
            acc = np.zeros(self.chunk + self.n_fft)
            for t in range(self.dim_t):
                acc[t * self.hop: t * self.hop + self.n_fft] += fr[t]
            res.append((acc[half: half + self.chunk] * self.env_inv[half: half + self.chunk]).astype(np.float32))
        return np.stack(res)


def separate(mix: np.ndarray, run, sp: Spectral) -> np.ndarray:
    """Port of mdx.ts separate(): returns the (compensated) primary stem = vocals, shape (2, n)."""
    chunk = sp.chunk
    trim = sp.n_fft // 2
    gen = chunk - 2 * trim
    n = mix.shape[1]
    padded = -(-n // gen) * gen
    p = np.zeros((2, padded + 2 * trim), np.float32)
    p[:, trim: trim + n] = mix
    prim = np.zeros((2, padded), np.float32)
    for k in range(padded // gen):
        i = k * gen
        y = sp.istft(run(sp.stft(p[:, i: i + chunk])))
        prim[:, i: i + gen] = y[:, trim: trim + gen]
    return prim[:, :n] * np.float32(COMPENSATE)


def down(x: np.ndarray) -> np.ndarray:
    """offscreen.ts down(): (2, n) 44.1 kHz -> 22.05 kHz mono, mean of 2 samples x 2 channels."""
    m = x.shape[1] // 2
    return ((x[0, 0:2 * m:2] + x[0, 1:2 * m:2] + x[1, 0:2 * m:2] + x[1, 1:2 * m:2]) / 4).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--valid', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0, help='first N songs only')
    ap.add_argument('--save-stems', type=Path, default=None)
    ap.add_argument('--seconds', type=float, default=0.0, help='smoke test: only this many seconds per song')
    args = ap.parse_args()

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise SystemExit('set CUDA_VISIBLE_DEVICES=-1 (CPU only)')
    import onnxruntime as ort

    sys.path.insert(0, str(MSST))
    from utils.metrics import sdr

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, so, providers=['CPUExecutionProvider'])
    iname, oname = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    run = lambda x: sess.run([oname], {iname: x})[0]  # noqa: E731
    sp = Spectral()

    # self-check of the transforms: an identity "model" must give back the mix (as mdx.test.ts)
    # (sines well below the 2048th bin, 14.7 kHz, since the bins above it are dropped)
    t = np.arange(600000) / 44100
    x = np.stack([0.3 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 3001 * t),
                  0.2 * np.sin(2 * np.pi * 1234.5 * t)]).astype(np.float32)
    # (away from the abrupt start and end, which are broadband)
    err = float(np.abs(separate(x, lambda s: s, sp) / COMPENSATE - x)[:, 5000:-5000].max())
    print(f'identity check (max |err|, identity model): {err:.3g}', flush=True)
    if err > 1e-3:
        raise SystemExit('STFT/ISTFT port does not reconstruct')

    songs = sorted(d for d in args.valid.iterdir() if d.is_dir() and find(d, 'mixture'))
    if args.limit:
        songs = songs[: args.limit]
    if args.save_stems:
        args.save_stems.mkdir(parents=True, exist_ok=True)
    rows = {}
    t_all = time.time()
    for k, d in enumerate(songs):
        sr = sf.info(str(find(d, 'mixture'))).samplerate
        assert sr == 44100, sr
        mix = read(find(d, 'mixture'))
        voc = read(find(d, 'vocals'))
        acc = read(find(d, 'other')) if find(d, 'other') else mix - voc
        if args.seconds:
            m = int(args.seconds * sr)
            mix, voc, acc = mix[:, :m], voc[:, :m], acc[:, :m]
        t0 = time.time()
        est = separate(mix, run, sp)
        dt = time.time() - t0
        n = min(est.shape[-1], voc.shape[-1], acc.shape[-1])
        inst = mix[:, :n] - est[:, :n]
        sv = float(sdr(voc[None, :, :n], est[None, :, :n])[0])
        sa = float(sdr(acc[None, :, :n], inst[None])[0])
        rows[d.name] = {'vocals_sdr': round(sv, 3), 'acc_sdr': round(sa, 3), 'seconds': round(n / sr, 1),
                        'compute_s': round(dt, 1)}
        if args.save_stems:
            np.save(args.save_stems / f'{d.name}.voc22k.npy', down(est[:, :n]))
            np.save(args.save_stems / f'{d.name}.inst22k.npy', down(inst))
        print(f'[{k + 1}/{len(songs)}] {d.name}: {rows[d.name]}', flush=True)

    def stat(key):
        v = np.array([r[key] for r in rows.values()])
        return {'mean': round(float(v.mean()), 3), 'median': round(float(np.median(v)), 3)}

    report = {'model': args.model, 'model_bytes': os.path.getsize(args.model), 'valid': str(args.valid),
              'processing': 'site mdx.ts MODELS.mid: n_fft 6144 hop 1024 dim_f 2048 dim_t 256, trim 3072, '
                            'vocals = out*1.03, accompaniment = mix - vocals',
              'acc_ref': 'other', 'device': f'cpu onnxruntime {ort.__version__} x{args.threads}',
              'songs': len(rows), 'excerpt_s': args.seconds or None,
              'vocals_sdr': stat('vocals_sdr'), 'acc_sdr': stat('acc_sdr'),
              'audio_s': round(sum(r['seconds'] for r in rows.values())),
              'compute_s': round(sum(r['compute_s'] for r in rows.values())),
              'wall_s': round(time.time() - t_all), 'per_song': rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_song'}, indent=1))


if __name__ == '__main__':
    main()
