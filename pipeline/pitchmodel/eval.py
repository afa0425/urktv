"""
Pitch metrics of an RMVPE checkpoint on the held-out cmn-v1 songs, against the labels from label.py.

Input = the FULL MIX (mix1.flac by default; --input vocals = the clean stem, as a sanity check).
Only frames the label trusts (use == 1) are scored.  Definitions as in mir_eval / the RMVPE paper:
  RPA  raw pitch accuracy:  ref voiced, est voiced and within 50 cents       / ref voiced
  RCA  raw chroma accuracy: same, octave errors forgiven                      / ref voiced
  VR   voicing recall:      ref voiced and est voiced                         / ref voiced
  VFA  voicing false alarm: ref unvoiced and est voiced                       / ref unvoiced
  OA   overall accuracy:    (voiced and within 50 c) or (both unvoiced)       / all scored frames
(an unvoiced estimate on a voiced frame counts as wrong in RPA/RCA, as in RMVPE's own evaluation).
Totals are pooled over all frames of all songs; per-song values are in the JSON.

  # baseline = the original weights
  python pipeline/pitchmodel/eval.py --ckpt C:/Users/AFA/urktv-work/models/pitch/rmvpe.pt --out C:/Users/AFA/urktv-work/exp/pitch/eval_baseline_mix1.json --device cuda
  # fine-tuned
  python pipeline/pitchmodel/eval.py --ckpt C:/Users/AFA/urktv-work/exp/pitch/rmvpe_ft_v1/best.pt --out .../eval_ft_mix1.json --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'sepmodel'))
from rmvpe_model import HOP, SR, Mel, decode, load_audio16k, load_net, salience_of  # noqa: E402
from split import SONGS, W, load_split  # noqa: E402

LABELS = W / 'data' / 'pitch-cmn-v1'


def counts(est: np.ndarray, ref: np.ndarray, use: np.ndarray) -> dict:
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
    v, u = max(c['ref_voiced'], 1), max(c['ref_unvoiced'], 1)
    return {'RPA': round(c['pitch_ok'] / v, 4), 'RCA': round(c['chroma_ok'] / v, 4), 'VR': round(c['voiced_hit'] / v, 4),
            'VFA': round(c['false_alarm'] / u, 4),
            'OA': round((c['pitch_ok'] + c['unvoiced_ok']) / max(c['ref_voiced'] + c['ref_unvoiced'], 1), 4)}


def evaluate(net, ids: list[str], device: str, songs: Path = SONGS, labels: Path = LABELS, inp: str = 'mix1',
             thred: float = 0.03, start_s: float = 0.0, seconds: float = 0.0, verbose: bool = False) -> dict:
    mel = Mel().to(device)
    total: dict = {}
    per = {}
    for k, sid in enumerate(ids):
        ref = np.load(labels / f'{sid}.f0.npy')
        use = np.load(labels / f'{sid}.use.npy')
        path = songs / sid / ('vocals.wav' if inp == 'vocals' else f'{inp}.flac')
        y = load_audio16k(str(path), start_s, seconds or None)
        f0 = decode(salience_of(net, y, device, mel), thred)
        a = int(round(start_s * SR / HOP))
        c = counts(f0, ref[a:a + len(f0)], use[a:a + len(f0)])
        per[sid] = rates(c)
        for key, v in c.items():
            total[key] = total.get(key, 0) + v
        if verbose:
            print(f'[{k + 1}/{len(ids)}] {sid}: {per[sid]}', flush=True)
    return {'total': rates(total), 'counts': total, 'per_song': per}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(W / 'models' / 'pitch' / 'rmvpe.pt'))
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--input', default='mix1', help='mix1 / mix2 / mix3 / vocals')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--labels', type=Path, default=LABELS)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--thred', type=float, default=0.03, help='voicing threshold on the peak salience')
    ap.add_argument('--start-s', type=float, default=0.0)
    ap.add_argument('--seconds', type=float, default=0.0, help='CPU smoke tests: excerpt length')
    args = ap.parse_args()

    split = load_split()
    ids = [s for s in split['heldout'] if (args.labels / f'{s}.use.npy').exists()]
    if args.limit:
        ids = ids[: args.limit]
    if not ids:
        raise SystemExit('no labelled held-out songs: run label.py first')
    t0 = time.time()
    net = load_net(args.ckpt, args.device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=args.device.startswith('cuda')):
        res = evaluate(net, ids, args.device, labels=args.labels, inp=args.input, thred=args.thred,
                       start_s=args.start_s, seconds=args.seconds, verbose=True)
    res = {'ckpt': args.ckpt, 'input': args.input, 'songs': len(ids), 'excerpt_s': args.seconds or None,
           'device': args.device, 'wall_s': round(time.time() - t0), **res}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in res.items() if k != 'per_song'}, indent=1))


if __name__ == '__main__':
    main()
