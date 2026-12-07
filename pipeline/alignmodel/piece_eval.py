"""
Clean test for lyric-alignment models: token error on held-out pieces where the singer sang the lyrics.

The full-song yardstick (aisongs/align_eval.py) compares what a model hears with the WRITTEN lyrics.  The
AI singer often leaves the written lyrics (about a third of the characters on these stems), so that error
is mostly the singer's, the same for every model, and hides real differences between models.

Here only pieces of the held-out test songs whose lyrics the teacher could place (prep.py --part test,
conf >= --min-conf) are used, and each ONNX model writes down what it hears in each piece on its own
(greedy CTC), exactly as train.py validates.  The teacher is the site's large model, so the choice of
pieces leans towards it: a model that beats the large model here beats it despite that.

  python piece_eval.py --data C:/Users/AFA/urktv-work/data/align-cmnv1-test --sets audio-mix1sep,audio \
      --model online-small=C:/Users/AFA/urktv-work/models/align/small/model.int8.onnx --model ...
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from rapidfuzz.distance import Levenshtein

from train import SR, features


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, type=Path, help='prep.py output for the test songs')
    ap.add_argument('--sets', default='audio-mix1sep,audio', help='audio versions to score, comma-separated')
    ap.add_argument('--model', action='append', required=True, help='NAME=PATH to an ONNX model')
    ap.add_argument('--min-conf', type=float, default=-2.5)
    ap.add_argument('--max-s', type=float, default=14.0)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()

    rows = [json.loads(l) for l in (args.data / 'pieces.jsonl').read_text(encoding='utf-8').splitlines()]
    rows = [r for r in rows if r['conf'] >= args.min_conf and r['end'] - r['start'] <= args.max_s
            and len(r['tokens']) <= 0.8 * (r['end'] - r['start']) * 25]
    songs = sorted({r['song'] for r in rows})
    print(f'{len(rows)} pieces from {len(songs)} songs, {sum(r["end"] - r["start"] for r in rows) / 3600:.2f} h')
    audio: dict[tuple[str, str], np.ndarray] = {}
    result = {}
    for spec in args.model:
        name, path = spec.split('=', 1)
        sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        names = [i.name for i in sess.get_inputs()]
        result[name] = {}
        for s in args.sets.split(','):
            errs = chars = 0
            per_song: dict[str, list[int]] = {}
            for r in rows:
                key = (s, r['song'])
                if key not in audio:
                    audio[key] = np.load(args.data / s / f'{r["song"]}.npy', mmap_mode='r')
                y = audio[key]
                w = torch.from_numpy(np.asarray(y[int(r['start'] * SR):int(r['end'] * SR)], dtype=np.float32) / 32768.0)
                x, lens = features([w], 'cpu', False, random.Random(0))
                logp = sess.run(None, {names[0]: x.numpy(), names[1]: lens.numpy().astype(np.int64)})[0][0]
                ids = logp.argmax(-1)
                heard = [int(i) for j, i in enumerate(ids) if i != 0 and (j == 0 or i != ids[j - 1])]
                e = Levenshtein.distance(heard, r['tokens'])
                errs += e
                chars += len(r['tokens'])
                ps = per_song.setdefault(r['song'], [0, 0])
                ps[0] += e
                ps[1] += len(r['tokens'])
            result[name][s] = {'token_err': round(errs / max(chars, 1), 4),
                               'per_song': {k: round(v[0] / max(v[1], 1), 4) for k, v in per_song.items()}}
            print(f'{name:28s} {s:15s} token error {errs / max(chars, 1):.4f}')
    names = list(result)
    for s in args.sets.split(','):
        for a in names[1:]:
            base = names[0]
            d = [result[a][s]['per_song'][k] - result[base][s]['per_song'][k] for k in songs if k in result[a][s]['per_song']]
            print(f'{s}: {a} vs {base}: better in {sum(x < 0 for x in d)}/{len(d)} songs, median per-song diff {np.median(d):+.4f}')
    if args.out:
        args.out.write_text(json.dumps({'pieces': len(rows), 'songs': len(songs), 'models': result}, ensure_ascii=False, indent=1),
                            encoding='utf-8')


if __name__ == '__main__':
    main()
