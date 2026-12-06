"""
Fixed split of a song set into training and held-out test songs, by song id, written once to a
file and never redrawn (held-out songs must never reach training in any form).

  python split.py --songs C:/Users/AFA/urktv-work/songs/cmn-v1 --test 50 --out split-cmn-v1.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_split(path: Path) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text(encoding='utf-8'))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--test', type=int, default=50)
    ap.add_argument('--seed', type=int, default=20261207)
    ap.add_argument('--out', required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; the split is fixed, not redrawn')
    ids = sorted(d.name for d in args.songs.iterdir() if (d / 'song.json').exists() and (d / 'vocals.wav').exists())
    test = sorted(random.Random(args.seed).sample(ids, args.test))
    train = [i for i in ids if i not in set(test)]
    args.out.write_text(json.dumps({'songs': str(args.songs.name), 'seed': args.seed, 'train': train, 'test': test},
                                   indent=1), encoding='utf-8')
    print(f'{len(train)} train, {len(test)} test -> {args.out}')


if __name__ == '__main__':
    main()
