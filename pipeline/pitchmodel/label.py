"""
Pitch labels ("the answer") for every cmn-v1 song, measured on the CLEAN vocal stem vocals.wav.

Teacher = the original RMVPE (MIT weights) run on the clean, solo vocal, where it is at its most
reliable.  The student (train.py) then learns to give the same answer from the full mix.
Remixes only change level/EQ/compression/reverb/codec and never shift time (remix.py), and every
mixN of a song uses that song's own vocal, so one label track serves all of its mixes.

Per frame (16 kHz, hop 160 = 10 ms, frame i at i * 10 ms, same grid as RMVPE):
  f0   float32 Hz, 0 = unvoiced                                    -> LABELS/<id>.f0.npy
  use  uint8, 1 = trust this frame in training/metrics, 0 = skip   -> LABELS/<id>.use.npy

Which frames are trusted:
  - silent: vocal level < --gate-db below the song's sung level (95th pct)  -> unvoiced, trusted
  - teacher peak salience >= --voiced (0.5)  and not silent                   -> voiced, trusted
  - teacher peak salience <  --unvoiced (0.1)                                  -> unvoiced, trusted
  - in between                                                                 -> skipped (unsure)
  - octave errors: a voiced frame about one octave (0.8..1.2 octaves) away from the running
    median of the voiced pitch around it (0.31 s) is skipped, not "fixed" (we cannot know which
    octave is right without a second opinion, and skipping costs little)
  - voiced runs shorter than 50 ms, and one frame on each side of every voiced run, are skipped
  - harmony / double copies that remix.py adds are not in vocals.wav, so the label is the lead line

  python pipeline/pitchmodel/label.py --limit 5 --device cpu     # proof run
  python pipeline/pitchmodel/label.py --device cuda               # all songs (when the GPU is free)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'sepmodel'))
from rmvpe_model import HOP, Mel, decode, load_audio16k, load_net, salience_of  # noqa: E402
from split import SONGS, W, load_split  # noqa: E402

LABELS = W / 'data' / 'pitch-cmn-v1'


def frame_db(y: np.ndarray) -> np.ndarray:
    """Level of each 10 ms frame (centred 1024-sample window), dB."""
    p = np.pad(y, 512, mode='reflect')
    n = len(y) // HOP + 1
    idx = np.arange(n)[:, None] * HOP + np.arange(0, 1024, 4)[None, :]
    return 10 * np.log10(np.mean(p[idx] ** 2, axis=1) + 1e-12)


def make_label(sal: np.ndarray, y: np.ndarray, gate_db: float, voiced: float, unvoiced: float) -> tuple[np.ndarray, np.ndarray, dict]:
    n = min(len(sal), len(y) // HOP + 1)
    sal = sal[:n]
    peak = sal.max(1)
    f0 = decode(sal, thred=0.0)
    lev = frame_db(y)[:n]
    sung = np.percentile(lev, 95)
    silent = lev < sung - gate_db

    is_v = (peak >= voiced) & ~silent
    is_u = silent | (peak < unvoiced)
    use = is_v | is_u
    f0 = np.where(is_v, f0, 0).astype(np.float32)

    # octave jumps against the running median of the voiced pitch
    lc = np.where(is_v, np.log2(np.maximum(f0, 1e-3)), np.nan)
    med = np.full(n, np.nan)
    vi = np.flatnonzero(is_v)
    if len(vi):
        # median over the voiced frames only (in index order), 31 voiced frames wide
        med[vi] = median_filter(lc[vi], size=31, mode='nearest')
    dist = np.abs(lc - med)
    octave = is_v & (dist > 0.8) & (dist < 1.2)
    use &= ~octave

    # short voiced runs and the edges of every voiced run
    edge = np.zeros(n, bool)
    short = 0
    v = np.concatenate([[False], is_v, [False]])
    starts, ends = np.flatnonzero(v[1:] & ~v[:-1]), np.flatnonzero(~v[1:] & v[:-1])
    for s, e in zip(starts, ends):
        if e - s < 5:
            use[s:e] = False
            short += 1
        edge[max(0, s - 1)] = edge[min(n - 1, e)] = True
    use &= ~edge
    stats = {'frames': int(n), 'voiced': int((is_v & use).sum()), 'unvoiced': int((~is_v & use).sum()),
             'skipped': int((~use).sum()), 'octave_skipped': int(octave.sum()), 'short_runs': short}
    return f0, use.astype(np.uint8), stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', type=Path, default=SONGS)
    ap.add_argument('--out', type=Path, default=LABELS)
    ap.add_argument('--ckpt', default=str(W / 'models' / 'pitch' / 'rmvpe.pt'))
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--limit', type=int, default=0, help='only the first N songs (0 = all)')
    ap.add_argument('--gate-db', type=float, default=45.0)
    ap.add_argument('--voiced', type=float, default=0.5)
    ap.add_argument('--unvoiced', type=float, default=0.1)
    args = ap.parse_args()

    split = load_split(args.songs)
    ids = split['heldout'] + split['train']  # held-out first: the proof run covers validation songs too
    if args.limit:
        ids = ids[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    man_path = args.out / 'manifest.json'
    manifest = json.loads(man_path.read_text(encoding='utf-8')) if man_path.exists() else {}
    manifest.setdefault('songs', {})
    manifest.update({'teacher': Path(args.ckpt).name, 'source': 'vocals.wav (clean stem)', 'sr': 16000, 'hop': HOP,
                     'frame_time': 'i * 0.01 s', 'split': split['source'],
                     'rules': {'gate_db': args.gate_db, 'voiced': args.voiced, 'unvoiced': args.unvoiced}})
    net = load_net(args.ckpt, args.device)
    mel = Mel().to(args.device)
    t_all = time.time()
    for k, sid in enumerate(ids):
        if (args.out / f'{sid}.use.npy').exists() and sid in manifest['songs']:
            continue
        t0 = time.time()
        y = load_audio16k(str(args.songs / sid / 'vocals.wav'))
        sal = salience_of(net, y, args.device, mel)
        f0, use, st = make_label(sal, y, args.gate_db, args.voiced, args.unvoiced)
        np.save(args.out / f'{sid}.f0.npy', f0)
        np.save(args.out / f'{sid}.use.npy', use)
        st.update({'part': 'heldout' if sid in split['heldout'] else 'train', 'seconds': round(len(y) / 16000, 1),
                   'compute_s': round(time.time() - t0, 1)})
        manifest['songs'][sid] = st
        man_path.write_text(json.dumps(manifest, indent=1), encoding='utf-8')
        print(f'[{k + 1}/{len(ids)}] {sid}: {st}', flush=True)
    print(f'done in {time.time() - t_all:.0f} s; manifest {man_path}')


if __name__ == '__main__':
    main()
