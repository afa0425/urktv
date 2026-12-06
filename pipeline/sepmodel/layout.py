"""
Lay out the cmn-v1 songs as MSST datasets, with HARD LINKS only (no audio is copied).

  OUT/train_mix/<id>_mixN/   mixture.flac, vocals.flac, other.flac     (MSST dataset type 6)
        the pre-made random remixes: mixture = mixN.flac (mastered, codec round trip),
        vocals/other = mixN.vocals.flac / mixN.accompaniment.flac (the answers as they sit in the mix)
  OUT/valid/<id>/           mixture.flac, vocals.flac, other.flac      (MSST validation format)
        held-out songs, mix1 only
  OUT/layout.json            what was linked, and the audio format check

"other" is MSST's name for the accompaniment in the vocals/other configs.

Why no clean-stem set (MSST type 1/4 with vocals.wav/accompaniment.wav): those files are
48 kHz (ACE-Step output) while the Kim model is 44.1 kHz, and MSST's loader does not resample,
so linking them would silently train at the wrong rate.  The remixes are already 44.1 kHz
(remix.py resamples).  If on-the-fly mixing is ever wanted, resample the stems to 44.1 kHz FLAC
first (about 18 GB for 453 songs).

  python pipeline/sepmodel/layout.py [--out C:/Users/AFA/urktv-work/data/msst-cmn-v1]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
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
    ap.add_argument('--mixes', type=int, default=3)
    args = ap.parse_args()

    split = load_split(args.songs)
    print(f"split: {split['source']}: {len(split['train'])} train, {len(split['heldout'])} held out")
    fmt: Counter = Counter()
    n = Counter()

    def check(p: Path) -> None:
        i = sf.info(str(p))
        fmt[(i.samplerate, i.channels)] += 1

    for sid in split['train']:
        d = args.songs / sid
        for m in range(1, args.mixes + 1):
            t = args.out / 'train_mix' / f'{sid}_mix{m}'
            t.mkdir(parents=True, exist_ok=True)
            for src, name in ((d / f'mix{m}.flac', 'mixture.flac'), (d / f'mix{m}.vocals.flac', 'vocals.flac'),
                              (d / f'mix{m}.accompaniment.flac', 'other.flac')):
                check(src)
                link(src, t / name)
            n['train_mix'] += 1
    for sid in split['heldout']:
        d = args.songs / sid
        t = args.out / 'valid' / sid
        t.mkdir(parents=True, exist_ok=True)
        for src, name in ((d / 'mix1.flac', 'mixture.flac'), (d / 'mix1.vocals.flac', 'vocals.flac'),
                          (d / 'mix1.accompaniment.flac', 'other.flac')):
            check(src)
            link(src, t / name)
        n['valid'] += 1

    info = {'split': split['source'], 'folders': dict(n),
            'audio_formats': {f'{sr} Hz x {ch} ch': c for (sr, ch), c in fmt.items()}}
    (args.out / 'layout.json').write_text(json.dumps(info, indent=1), encoding='utf-8')
    print(json.dumps(info, indent=1))
    if set(fmt) != {(44100, 2)}:
        raise SystemExit('ERROR: not every file is 44.1 kHz stereo; the Kim config expects that, resample first')


if __name__ == '__main__':
    main()
