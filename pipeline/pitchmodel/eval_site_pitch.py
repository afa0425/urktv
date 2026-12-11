"""
Pitch metrics of the site's CURRENT pitch model (models.json "pitch" = FCPE, the ONNX file from its official
URL) on the held-out cmn-v1 songs, scored exactly like eval.py (same labels, same trusted frames, same
RPA / RCA / VR / VFA / OA, pooled over all frames), so our own pitch model can be compared with it.

How the site runs it (extension/src/offscreen.ts + alignworker.ts), mirrored here:
  audio      the SEPARATED vocal (44.1 kHz stereo) -> down(): 22.05 kHz mono, mean of 2 samples x 2 channels
             -> alignFeed(): linear interpolation to 16 kHz
  chunks     2 s at a time with 0.3 s of context on each side (from = 2k - 0.3, to = 2k + 2.3, clipped to
             the song); each chunk is one FCPE run; its frames serve the times in [2k, 2k + 2)
  frames     FCPE frame i is centred at i * 10 ms + 5 ms (checked in the ONNX graph: reflect pad 432,
             1024-sample window, hop 160); a time t takes frame round((t - from - 0.005) / 0.01), as the site
  decode     voiced when the peak salience > 0.33 (FCPE_VOICED); f0 = salience-weighted mean of the cents of
             the 9 bins around the peak (negative salience counted as 0); 360 bins evenly spaced in cents
             between 32.7 and 1975.5 Hz
  gates      80 < f0 < 1050 Hz, else no pitch; kept as midi rounded to 0.1 semitone
  leak       where the vocal is quieter than 0.08 x the accompaniment (energy over 1024 samples at 22.05 kHz,
             every other sample, hop 512) the site shows no pitch (pitchFeed's "music that leaked in")
Inputs (--input):
  mdx9703   the site's fast separator's vocal/accompaniment, from eval_site_fast.py --save-stems (exact path)
  roformer  mix1.sep16k.wav = Kim Mel-RoFormer vocal (the original checkpoint via audio-separator, 16 kHz mono
            by resample_poly; written by alignmodel/separate.py).  Not the site's fp16 ONNX nor its 22.05 kHz
            path; the leak test uses accompaniment = mix (same 16 kHz path) - vocal, on a 16 kHz grid (approx.)
  mix1      the full mix through the same down() + 16 kHz path (the site never does this; for comparison
            with eval.py's mix1 numbers).  No leak test (no accompaniment).
  vocals    the clean vocal stem vocals.wav (16 kHz by resample_poly, as eval.py --input vocals): a sanity check
            of this script, since the labels were made on it.  No leak test.
The time grid: labels are at i * 10 ms; the site itself then puts the pitch on a 23.2 ms bar grid (512 / 22050 s)
for the page; that last resampling is not reproduced (scoring is on the labels' 10 ms grid).

  CUDA_VISIBLE_DEVICES=-1 venv-msst/Scripts/python.exe pipeline/pitchmodel/eval_site_pitch.py --input mdx9703 \
      --model C:/Users/AFA/urktv-work/models/site/fcpe.onnx --stems C:/Users/AFA/urktv-work/exp/site_eval/mdx9703_22k \
      --out C:/Users/AFA/urktv-work/exp/pitch/eval_site_fcpe_mdx9703.json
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'sepmodel'))
from split import SONGS, W, load_split  # noqa: E402

LABELS = W / 'data' / 'pitch-cmn-v1'
AR = 16000
PR = 22050
PF, PH = 1024, 512  # pitchFeed's frames at 22.05 kHz
H = PH / PR  # the site's bar grid
PW, CTX = 2.0, 0.3
SITE_THRED = 0.33
C0 = 1200 * np.log2(32.7 / 10)
C1 = 1200 * np.log2(1975.5 / 10)
FCPE_CENTS = C0 + (C1 - C0) * np.arange(360) / 359
THREDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.33, 0.4, 0.5, 0.6, 0.7]


def counts(est: np.ndarray, ref: np.ndarray, use: np.ndarray) -> dict:
    """Same as eval.py counts()."""
    n = min(len(est), len(ref), len(use))
    est, ref, use = est[:n], ref[:n], use[:n].astype(bool)
    rv, ev = (ref > 0) & use, (est > 0) & use
    ru = (ref <= 0) & use
    cents = np.zeros(n)
    both = rv & ev
    cents[both] = 1200 * np.abs(np.log2(est[both] / ref[both]))
    ok = both & (cents <= 50)
    chroma = np.abs(cents - 1200 * np.round(cents / 1200))
    okc = both & (chroma <= 50)
    return {'ref_voiced': int(rv.sum()), 'ref_unvoiced': int(ru.sum()), 'pitch_ok': int(ok.sum()),
            'chroma_ok': int(okc.sum()), 'voiced_hit': int(both.sum()), 'false_alarm': int((ru & ev).sum()),
            'unvoiced_ok': int((ru & ~ev).sum())}


def rates(c: dict) -> dict:
    """Same as eval.py rates()."""
    v, u = max(c['ref_voiced'], 1), max(c['ref_unvoiced'], 1)
    return {'RPA': round(c['pitch_ok'] / v, 4), 'RCA': round(c['chroma_ok'] / v, 4), 'VR': round(c['voiced_hit'] / v, 4),
            'VFA': round(c['false_alarm'] / u, 4),
            'OA': round((c['pitch_ok'] + c['unvoiced_ok']) / max(c['ref_voiced'] + c['ref_unvoiced'], 1), 4)}


def down(x: np.ndarray) -> np.ndarray:
    """offscreen.ts down(): (2, n) 44.1 kHz -> 22.05 kHz mono."""
    m = x.shape[1] // 2
    return ((x[0, 0:2 * m:2] + x[0, 1:2 * m:2] + x[1, 0:2 * m:2] + x[1, 1:2 * m:2]) / 4).astype(np.float32)


def to16k(mono22: np.ndarray) -> np.ndarray:
    """offscreen.ts alignFeed(): linear interpolation 22.05 -> 16 kHz."""
    ratio = PR / AR
    n = int(len(mono22) // ratio)
    src = np.arange(n) * ratio
    i0 = src.astype(np.int64)
    i1 = np.minimum(i0 + 1, len(mono22) - 1)
    return (mono22[i0] + (mono22[i1] - mono22[i0]) * (src - i0)).astype(np.float32)


def leak_grid(voc: np.ndarray, inst: np.ndarray, rate: int) -> np.ndarray:
    """pitchFeed's leak test per bar g (centre g * H): vocal energy < 0.08 x accompaniment energy.
    At 22.05 kHz exactly as the site (1024 samples, every other one); at another rate, the same span in seconds."""
    pf = int(round(PF * rate / PR))
    n = min(len(voc), len(inst))
    nb = int((n / rate) / H) + 2
    out = np.zeros(nb, bool)
    for g in range(1, nb):
        c = g * H  # frame centre (s)
        a = int(round(c * rate)) - pf // 2
        if a < 0 or a + pf > n:
            continue
        v, i = voc[a: a + pf: 2], inst[a: a + pf: 2]
        out[g] = float(v @ v) < 0.08 * float(i @ i)
    return out


RMVPE_CENTS = 1997.3794084376191 + 20 * np.arange(360)  # our big pitch model (export_onnx.py): bins and frame i at i * 10 ms


def fcpe_frames(sess, y16: np.ndarray, n_out: int, offset_s: float = 0.0, cents: np.ndarray | None = None,
                frame_offset: float = 0.005):
    """Per label frame (t = i * 10 ms, i < n_out): FCPE peak salience and decoded f0, run the site's way.
    cents / frame_offset: another model with the same input and output names (RMVPE: RMVPE_CENTS, 0.0)."""
    cents = FCPE_CENTS if cents is None else cents
    dur = len(y16) / AR
    pk = np.zeros(n_out, np.float32)
    f0 = np.zeros(n_out, np.float32)
    t_lab = np.arange(n_out) * 0.01
    k = 0
    while k * PW < dur:
        frm = max(0.0, k * PW - CTX)
        to = min(dur, k * PW + PW + CTX)
        L = int(round((to - frm) * AR))
        a = int(round(frm * AR))
        audio = np.zeros(L, np.float32)
        seg = y16[a: a + L]
        audio[: len(seg)] = seg
        sal = sess.run(['salience'], {'audio': audio[None]})[0][0]  # (T, 360)
        T = sal.shape[0]
        sel = np.nonzero((t_lab >= k * PW) & (t_lab < min(to, k * PW + PW)))[0]
        if len(sel):
            # JS Math.round: half up
            j = np.floor((t_lab[sel] + offset_s - frm - frame_offset) / 0.01 + 0.5 + 1e-9).astype(np.int64)
            j = np.clip(j, 0, T - 1)
            s = sal[j]  # (m, 360)
            p = s.argmax(1)
            pk[sel] = s[np.arange(len(sel)), p]
            idx = np.clip(p[:, None] + np.arange(-4, 5)[None, :], 0, 359)
            valid = (p[:, None] + np.arange(-4, 5)[None, :] >= 0) & (p[:, None] + np.arange(-4, 5)[None, :] <= 359)
            w = np.where(valid, np.maximum(0, s[np.arange(len(sel))[:, None], idx]), 0)
            c = (w * cents[idx]).sum(1) / np.maximum(w.sum(1), 1e-30)
            f0[sel] = np.where(w.sum(1) > 0, 10 * 2 ** (c / 1200), 0)
        k += 1
    return pk, f0


def site_f0(pk, f0, thred, leak_lab=None, gates=True):
    out = np.where(pk > thred, f0, 0).astype(np.float64)
    if gates:
        out = np.where((out > 80) & (out < 1050), out, 0)
        v = out > 0
        midi = np.round((69 + 12 * np.log2(out[v] / 440)) * 10) / 10
        out[v] = 440 * 2 ** ((midi - 69) / 12)
    if leak_lab is not None:
        out[leak_lab] = 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(W / 'models' / 'site' / 'fcpe.onnx'))
    ap.add_argument('--input', required=True, choices=['mdx9703', 'sep', 'roformer', 'mix1', 'vocals'],
                    help="sep = any separator's saved stems in --stems (eval_site_fast.py --save-stems); "
                         'mdx9703 = the same, named for the first run')
    ap.add_argument('--stems', type=Path, default=W / 'exp' / 'site_eval' / 'mdx9703_22k')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--labels', type=Path, default=LABELS)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--offset-s', type=float, default=0.0, help='debug: shift the times frames are picked for')
    ap.add_argument('--bins', default='fcpe', choices=['fcpe', 'rmvpe'],
                    help='rmvpe = our big pitch model (export_onnx.py): RMVPE cents table, frame i at i * 10 ms')
    args = ap.parse_args()
    cents, frame_offset = (RMVPE_CENTS, 0.0) if args.bins == 'rmvpe' else (FCPE_CENTS, 0.005)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise SystemExit('set CUDA_VISIBLE_DEVICES=-1 (CPU only)')
    import onnxruntime as ort
    from rmvpe_model import load_audio16k

    so = ort.SessionOptions()
    so.intra_op_num_threads = args.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.model, so, providers=['CPUExecutionProvider'])

    split = load_split()
    ids = [s for s in split['heldout'] if (args.labels / f'{s}.use.npy').exists()]
    if args.limit:
        ids = ids[: args.limit]
    variants = {f'site_t{t}': (t, True, True) for t in THREDS}  # gates + leak (where there is an accompaniment)
    variants.update({f'noleak_t{t}': (t, True, False) for t in THREDS})  # gates, no leak test
    variants.update({f'raw_t{t}': (t, False, False) for t in THREDS})  # model + threshold only
    tot = {v: {} for v in variants}
    per = {}
    t0 = time.time()
    for n_song, sid in enumerate(ids):
        ref = np.load(args.labels / f'{sid}.f0.npy')
        use = np.load(args.labels / f'{sid}.use.npy')
        leak = None
        if args.input in ('mdx9703', 'sep'):
            v22 = np.load(args.stems / f'{sid}.voc22k.npy')
            i22 = np.load(args.stems / f'{sid}.inst22k.npy')
            y16 = to16k(v22)
            leak = leak_grid(v22, i22, PR)
        elif args.input == 'roformer':
            y16, sr = sf.read(str(SONGS / sid / 'mix1.sep16k.wav'), dtype='float32')
            assert sr == AR
            m16 = load_audio16k(str(SONGS / sid / 'mix1.flac'))
            n = min(len(y16), len(m16))
            leak = leak_grid(y16[:n], m16[:n] - y16[:n], AR)
        elif args.input == 'vocals':
            y16 = load_audio16k(str(SONGS / sid / 'vocals.wav'))
        else:
            x, sr = sf.read(str(SONGS / sid / 'mix1.flac'), dtype='float32', always_2d=True)
            assert sr == 44100
            x = x.T if x.shape[1] >= 2 else np.repeat(x.T, 2, 0)
            y16 = to16k(down(x[:2]))
        n_out = min(len(ref), len(use), len(y16) // 160 + 1)  # eval.py: RMVPE's frame count
        pk, f0 = fcpe_frames(sess, y16, n_out, args.offset_s, cents, frame_offset)
        leak_lab = None
        if leak is not None:
            g = np.clip(np.round(np.arange(n_out) * 0.01 / H).astype(np.int64), 0, len(leak) - 1)
            leak_lab = leak[g]
        per[sid] = {}
        for name, (thr, gates, use_leak) in variants.items():
            est = site_f0(pk, f0, thr, leak_lab if use_leak else None, gates)
            c = counts(est, ref[:n_out], use[:n_out])
            if name in (f'site_t{SITE_THRED}', f'noleak_t{SITE_THRED}', f'raw_t{SITE_THRED}'):
                per[sid][name] = rates(c)
            for key, v in c.items():
                tot[name][key] = tot[name].get(key, 0) + v
        print(f'[{n_song + 1}/{len(ids)}] {sid}: {per[sid]}', flush=True)

    res = {name: rates(c) for name, c in tot.items()}
    best = {kind: max((n for n in res if n.startswith(kind + '_t')), key=lambda n: res[n]['OA'])
            for kind in ('site', 'noleak', 'raw')}
    report = {'model': args.model, 'model_bytes': os.path.getsize(args.model), 'input': args.input,
              'stems': str(args.stems) if args.input in ('mdx9703', 'sep') else None,
              'offset_s': args.offset_s, 'bins': args.bins,
              'songs': len(ids), 'site_threshold': SITE_THRED,
              'site_default': res[f'site_t{SITE_THRED}'], 'best': {k: {'variant': v, **res[v]} for k, v in best.items()},
              'variants': res, 'counts': tot, 'device': f'cpu onnxruntime {ort.__version__} x{args.threads}',
              'wall_s': round(time.time() - t0), 'per_song': per}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: report[k] for k in ('input', 'songs', 'site_default', 'best', 'wall_s')}, indent=1))
    for name in variants:
        print(name, res[name])


if __name__ == '__main__':
    main()
