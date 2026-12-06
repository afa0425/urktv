"""
Pull the vocal out of finished remixes with Mel-Band RoFormer (MIT), the way the user's computer
will do it before the lyric-alignment model hears the song.  Writes mixN.sep16k.wav (16 kHz mono,
what the alignment model is fed) next to each mixN.flac.

Order: mix1 of the test songs, mix1 of the training songs, then mix2, mix3 ... of the training
songs, until --hours is used up (resumable; finished files are skipped).

  python separate.py --songs C:/Users/AFA/urktv-work/songs/cmn-v1 --split split-cmn-v1.json \
      --models C:/Users/AFA/urktv-work/models/sep --mixes 3 --hours 3
"""
from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from split import load_split

SEP_MODEL = 'vocals_mel_band_roformer.ckpt'


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def main() -> None:
    import soundfile as sf
    from audio_separator.separator import Separator
    from scipy.signal import resample_poly

    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--split', required=True, type=Path)
    ap.add_argument('--models', required=True, type=Path)
    ap.add_argument('--mixes', type=int, default=3)
    ap.add_argument('--hours', type=float, default=3.0)
    args = ap.parse_args()

    split = load_split(args.split)
    jobs = [(s, 1) for s in split['test']] + [(s, 1) for s in split['train']]
    jobs += [(s, m) for m in range(2, args.mixes + 1) for s in split['train']]
    jobs = [(s, m) for s, m in jobs if (args.songs / s / f'mix{m}.flac').exists()
            and not (args.songs / s / f'mix{m}.sep16k.wav').exists()]
    log(f'{len(jobs)} remixes to separate, budget {args.hours} h')
    if not jobs:
        return
    tmp = Path(tempfile.mkdtemp(prefix='sepmix_'))
    t_start = time.time()
    try:
        sep = Separator(model_file_dir=str(args.models), output_dir=str(tmp), output_format='WAV', log_level=40)
        sep.load_model(model_filename=SEP_MODEL)
        for n, (s, m) in enumerate(jobs, 1):
            if time.time() - t_start > args.hours * 3600:
                log(f'time budget used up; {len(jobs) - n + 1} remixes left unseparated')
                break
            t0 = time.time()
            for f in sep.separate(str(args.songs / s / f'mix{m}.flac')):
                p = tmp / Path(f).name
                if '(vocals)' in p.name.lower():
                    y, sr = sf.read(str(p), dtype='float32', always_2d=True)
                    y = resample_poly(y.mean(axis=1), 16000, sr).astype(np.float32)
                    out = args.songs / s / f'mix{m}.sep16k.wav'
                    sf.write(str(out.with_suffix('.part.wav')), y, 16000, subtype='PCM_16')
                    out.with_suffix('.part.wav').replace(out)
                p.unlink(missing_ok=True)
            log(f'{n}/{len(jobs)} {s} mix{m} ({time.time() - t0:.1f} s)')
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
