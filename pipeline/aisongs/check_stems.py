"""
Are an AI song's stems really clean?  Measures how much accompaniment leaks into the vocal
stem and how much singing leaks into the accompaniment stem, using strong vocal separators
as the judge (they were trained on real mixes, so anything they pull out of a "clean" stem
is leakage or an artifact).

Song layout (written by make_songs.py):  SONGS/<id>/vocals.wav, accompaniment.wav,
optional mix.wav (what the generator itself mixed) and meta.json.

usage:
  python pipeline/aisongs/check_stems.py --songs C:/Users/AFA/urktv-work/songs/pilot \
      --model-dir C:/Users/AFA/urktv-work/models/sep --out pipeline/aisongs/pilot/stems_report.json

Numbers per song and per judge model:
  leak_in_vocals_db   energy the judge calls "not vocals" inside the vocal stem, relative to
                      the stem (dB; lower is cleaner, -30 dB is about inaudible under singing)
  leak_in_acc_db      energy the judge calls "vocals" inside the accompaniment stem (dB)
  inst_frames_pct     share of sung 0.1 s frames of the vocal stem where the non-vocal part is
                      within 12 dB of the stem (clearly audible instruments)
  voice_frames_pct    share of accompaniment frames where the judge hears a voice within
                      12 dB of the accompaniment and above -50 dBFS
  rest_level_db       vocal-stem level while the singer rests (judge vocals silent), relative
                      to the stem's sung level: instruments or noise left in the gaps show here
  mix_residual_db     mix - (vocals + accompaniment), relative to mix (only if mix.wav exists)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
FRAME = SR // 10
JUDGES = ['vocals_mel_band_roformer.ckpt', 'htdemucs_ft.yaml']  # both MIT
EPS = 1e-12


def is_clean(row: dict, max_in_vocals_db: float = -25.0, max_in_acc_db: float = -30.0, judge: str = JUDGES[0]) -> bool:
    """A song's stems are usable as the answer when the judge finds almost nothing of the other
    part in each.  The two limits are a first guess (not yet checked against human ears)."""
    r = row.get('judges', {}).get(judge)
    return bool(r) and r['leak_in_vocals_db'] <= max_in_vocals_db and r['leak_in_acc_db'] <= max_in_acc_db


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def load(path: Path) -> np.ndarray:
    """Float32 stereo at 44.1 kHz, shape (n, 2)."""
    import librosa

    y, sr = sf.read(str(path), dtype='float32', always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    y = y[:, :2]
    if sr != SR:
        y = librosa.resample(y.T, orig_sr=sr, target_sr=SR, res_type='soxr_hq').T
    return np.ascontiguousarray(y, dtype=np.float32)


def fit(y: np.ndarray, n: int) -> np.ndarray:
    if len(y) >= n:
        return y[:n]
    return np.pad(y, ((0, n - len(y)), (0, 0)))


def energy(y: np.ndarray) -> float:
    return float(np.mean(np.square(y, dtype=np.float64)))


def db(x: float) -> float:
    return float(10 * np.log10(max(x, EPS)))


def frame_db(y: np.ndarray) -> np.ndarray:
    n = len(y) // FRAME
    if n == 0:
        return np.full(1, -120.0)
    e = np.mean(np.square(y[: n * FRAME].reshape(n, FRAME, -1), dtype=np.float64), axis=(1, 2))
    return 10 * np.log10(np.maximum(e, EPS))


class Judge:
    """One audio-separator model, loaded once, run on many files."""

    def __init__(self, model: str, model_dir: Path, work: Path):
        from audio_separator.separator import Separator

        self.name = model
        self.work = work / model.split('.')[0]
        self.work.mkdir(parents=True, exist_ok=True)
        self.sep = Separator(model_file_dir=str(model_dir), output_dir=str(self.work), output_format='WAV',
                             sample_rate=SR)
        self.sep.load_model(model_filename=model)

    def split(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns (vocals, rest) of y, both aligned with y."""
        src = self.work / 'in.wav'
        sf.write(str(src), y, SR, subtype='FLOAT')
        files = self.sep.separate(str(src))
        voc = None
        for f in files:
            p = self.work / Path(f).name
            if '(vocals)' in p.name.lower():
                voc = fit(load(p), len(y))
            p.unlink(missing_ok=True)
        if voc is None:
            raise RuntimeError(f'{self.name}: no vocals output for {src}')
        rest = y - voc
        return voc, rest


def judge_song(vocals: np.ndarray, acc: np.ndarray, judge: Judge) -> dict:
    v_voc, v_rest = judge.split(vocals)
    a_voc, a_rest = judge.split(acc)

    fv, fv_rest, fv_voc = frame_db(vocals), frame_db(v_rest), frame_db(v_voc)
    sung = fv > fv.max() - 40
    inst_frames = sung & (fv_rest - fv > -12)
    resting = fv_voc < fv_voc.max() - 45
    sung_level = db(float(np.mean(10 ** (fv[sung] / 10)))) if sung.any() else -120.0
    rest_level = db(float(np.mean(10 ** (fv[resting] / 10)))) - sung_level if resting.any() else None

    fa, fa_voc = frame_db(acc), frame_db(a_voc)
    loud = fa > fa.max() - 40
    voice = loud & (fa_voc - fa > -12) & (fa_voc > -50)

    return {
        'leak_in_vocals_db': round(db(energy(v_rest)) - db(energy(vocals)), 1),
        'leak_in_acc_db': round(db(energy(a_voc)) - db(energy(acc)), 1),
        'inst_frames_pct': round(float(100 * inst_frames.sum() / max(sung.sum(), 1)), 1),
        'voice_frames_pct': round(float(100 * voice.sum() / max(loud.sum(), 1)), 1),
        'rest_level_db': None if rest_level is None else round(rest_level, 1),
        'rest_seconds': round(float(resting.sum()) / 10, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--model-dir', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--judges', default=','.join(JUDGES))
    ap.add_argument('--only', default='', help='comma-separated song ids')
    args = ap.parse_args()

    songs = sorted(p for p in args.songs.iterdir() if (p / 'vocals.wav').exists())
    if args.only:
        keep = set(args.only.split(','))
        songs = [p for p in songs if p.name in keep]
    if not songs:
        sys.exit(f'no songs with vocals.wav under {args.songs}')

    report = json.loads(args.out.read_text(encoding='utf-8')) if args.out.exists() else {}
    work = Path(tempfile.mkdtemp(prefix='stems_'))
    try:
        for model in args.judges.split(','):
            judge = None
            for song in songs:
                row = report.setdefault(song.name, {})
                if model in row.get('judges', {}):
                    continue
                acc_path = song / 'accompaniment.wav'
                if not acc_path.exists():
                    log(f'{song.name}: no accompaniment.wav, skipped')
                    continue
                if judge is None:
                    judge = Judge(model, args.model_dir, work)
                vocals, acc = load(song / 'vocals.wav'), load(acc_path)
                n = max(len(vocals), len(acc))
                vocals, acc = fit(vocals, n), fit(acc, n)
                if (song / 'mix.wav').exists() and 'mix_residual_db' not in row:
                    mix = fit(load(song / 'mix.wav'), n)
                    row['mix_residual_db'] = round(db(energy(mix - vocals - acc)) - db(energy(mix)), 1)
                row['seconds'] = round(n / SR, 1)
                row['vocals_dbfs'] = round(db(energy(vocals)), 1)
                row['acc_dbfs'] = round(db(energy(acc)), 1)
                t0 = time.time()
                row.setdefault('judges', {})[model] = judge_song(vocals, acc, judge)
                log(f'{song.name} {model.split(".")[0]}: {row["judges"][model]} ({time.time() - t0:.0f} s)')
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    finally:
        shutil.rmtree(work, ignore_errors=True)
    log(f'wrote {args.out} ({len(report)} songs)')


if __name__ == '__main__':
    main()
