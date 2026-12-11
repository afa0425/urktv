"""
More random remixes of the TRAINING songs, for the separation models (CPU), linked straight into the
MSST type-6 layout.  The first fast model stopped improving at about the old site model's score with
3 remixes per song; more variety is the cheapest lever.

  mixN.flac / mixN.vocals.flac / mixN.accompaniment.flac / mixN.json   in the song folder (N = --first ..)
  OUT/train_mix/<id>_mixN/{mixture,vocals,other}.flac                     hard links

A share (--cross) of the new remixes puts the song's vocal over ANOTHER training song's accompaniment
(trimmed or looped to length), so the model hears singers over bands it was not generated with.
Held-out songs are never used, neither as vocal nor as accompaniment.
Resumable: a remix counts as done when its .json exists (written last).

  python pipeline/sepmodel/more_mixes.py --first 4 --last 8 --shard 0/6     (run 6 shards side by side)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'aisongs'))
from remix import SR, find_ffmpeg, load, remix, rms_db  # noqa: E402
from split import SONGS, W, load_split  # noqa: E402


def link(src: Path, dst: Path) -> None:
    if dst.exists():
        if os.path.samefile(src, dst):
            return
        dst.unlink()
    os.link(src, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', type=Path, default=SONGS)
    ap.add_argument('--out', type=Path, default=W / 'data' / 'msst-cmn-v1')
    ap.add_argument('--first', type=int, default=4)
    ap.add_argument('--last', type=int, default=8)
    ap.add_argument('--cross', type=float, default=0.3)
    ap.add_argument('--shard', default='0/1')
    args = ap.parse_args()
    k, n = (int(x) for x in args.shard.split('/'))
    train = sorted(load_split(args.songs)['train'])
    mine = train[k::n]
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        sys.exit('ffmpeg not found (put urktv-work/tools/ffmpeg/bin on PATH)')
    t0, made = time.time(), 0
    for i, sid in enumerate(mine, 1):
        d = args.songs / sid
        vocals = acc = None
        for m in range(args.first, args.last + 1):
            if (d / f'mix{m}.json').exists():
                continue
            rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f'{sid}|more|{m}'.encode()).digest()[:8], 'big'))
            if vocals is None:
                vocals, acc_own = load(d / 'vocals.wav'), load(d / 'accompaniment.wav')
            acc_from = sid
            acc = acc_own
            if rng.random() < args.cross:
                acc_from = train[int(rng.integers(len(train)))]
                if acc_from != sid:
                    acc = load(args.songs / acc_from / 'accompaniment.wav')
            o = remix(vocals, acc, rng, ffmpeg=ffmpeg)
            for part, suffix in (('mix', ''), ('vocals', '.vocals'), ('accompaniment', '.accompaniment')):
                sf.write(str(d / f'mix{m}{suffix}.flac'), o[part], SR, subtype='PCM_16')
            residual = rms_db(o['mix'] - o['vocals'] - o['accompaniment']) - rms_db(o['mix'])
            info = {'mix': f'mix{m}.flac', 'vocals': f'mix{m}.vocals.flac', 'accompaniment': f'mix{m}.accompaniment.flac',
                    'accompaniment_from': acc_from, 'peak': round(float(np.abs(o['mix']).max()), 3),
                    'answers_vs_mix_db': round(residual, 1), 'made_by': 'sepmodel/more_mixes.py', **o['params']}
            (d / f'mix{m}.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
            made += 1
        for m in range(args.first, args.last + 1):
            t = args.out / 'train_mix' / f'{sid}_mix{m}'
            t.mkdir(parents=True, exist_ok=True)
            for src, name in ((d / f'mix{m}.flac', 'mixture.flac'), (d / f'mix{m}.vocals.flac', 'vocals.flac'),
                              (d / f'mix{m}.accompaniment.flac', 'other.flac')):
                link(src, t / name)
        print(f'[{time.strftime("%H:%M:%S")}] shard {k}/{n}: {i}/{len(mine)} {sid}, {made} new remixes, '
              f'{(time.time() - t0) / max(made, 1):.1f} s each', flush=True)
    print(f'shard {k}/{n} done: {made} new remixes')


if __name__ == '__main__':
    main()
