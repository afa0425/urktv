"""
Random remix: one finished "song" out of separately generated stems, a different one every time.

The AI songs come as a vocal stem and an accompaniment stem (make_songs.py: accompaniment
first, then the vocal layered on it).  Training needs finished mixes plus the answer (the two
stems, and the lyric times), so this module mixes them the way real releases and YouTube MVs
sound, with every choice drawn at random:

  level       vocal louder or quieter than the band (-9 .. +7 dB around the natural balance)
  EQ          a few random bell / shelf filters on each stem
  compressor  on the vocal
  reverb      on the vocal (the reverb stays part of the vocal answer)
  double      a short delayed copy of the vocal; harmony = a pitch-shifted quiet copy
  cross       vocal of song A over the accompaniment of song B
  master      loudness push into a limiter (one gain curve applied to mix and to both
              answers, so answers still add up to the mix exactly)
  playback    lossy codec round trip (Opus / AAC / MP3 like YouTube) and band limit; applied to
              the mix only, the answers stay clean

Nothing is stretched or shifted in time, so the lyric times of the vocal stem stay valid.

As a library:   from remix import remix;  out = remix(vocals, acc, rng)
As a tool (writes examples to listen to):
  python pipeline/aisongs/remix.py --songs C:/Users/AFA/urktv-work/songs/pilot100 \
      --out C:/Users/AFA/urktv-work/songs/remix-demo --n 8 \
      --stems-report C:/Users/AFA/urktv-work/songs/reports100/stems.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import ndimage, signal

SR = 44100


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def lin(db: float) -> float:
    return float(10 ** (db / 20))


def rms_db(y: np.ndarray) -> float:
    return float(10 * np.log10(max(float(np.mean(np.square(y, dtype=np.float64))), 1e-12)))


def load(path: Path, sr: int = SR) -> np.ndarray:
    """Float32 stereo, shape (n, 2)."""
    y, file_sr = sf.read(str(path), dtype='float32', always_2d=True)
    if y.shape[1] == 1:
        y = np.repeat(y, 2, axis=1)
    y = y[:, :2]
    if file_sr != sr:
        y = signal.resample_poly(y, sr, file_sr, axis=0).astype(np.float32)
    return np.ascontiguousarray(y)


def fit(y: np.ndarray, n: int) -> np.ndarray:
    """Cut, or repeat from the start, to exactly n samples."""
    if len(y) >= n:
        return y[:n]
    reps = int(np.ceil(n / max(len(y), 1)))
    return np.tile(y, (reps, 1))[:n]


# ---------- effects (all take and return (n, 2) float32) ----------

def biquad(kind: str, f: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    """RBJ cookbook filter as one second-order section."""
    a = 10 ** (gain_db / 40)
    w = 2 * np.pi * f / sr
    cw, sw = np.cos(w), np.sin(w)
    alpha = sw / (2 * q)
    if kind == 'bell':
        b = [1 + alpha * a, -2 * cw, 1 - alpha * a]
        den = [1 + alpha / a, -2 * cw, 1 - alpha / a]
    else:
        s = 2 * np.sqrt(a) * alpha
        sign = 1 if kind == 'low' else -1  # low shelf / high shelf
        b = [a * ((a + 1) - sign * (a - 1) * cw + s), sign * 2 * a * ((a - 1) - sign * (a + 1) * cw),
             a * ((a + 1) - sign * (a - 1) * cw - s)]
        den = [(a + 1) + sign * (a - 1) * cw + s, -sign * 2 * ((a - 1) + sign * (a + 1) * cw),
               (a + 1) + sign * (a - 1) * cw - s]
    return np.array([[b[0] / den[0], b[1] / den[0], b[2] / den[0], 1.0, den[1] / den[0], den[2] / den[0]]])


def random_eq(y: np.ndarray, rng: np.random.Generator, sr: int, strength: float = 1.0) -> tuple[np.ndarray, list]:
    bands = []
    sos = []
    for _ in range(int(rng.integers(1, 4))):
        f, g, q = float(np.exp(rng.uniform(np.log(120), np.log(9000)))), float(rng.uniform(-5, 5) * strength), float(rng.uniform(0.6, 2.5))
        sos.append(biquad('bell', f, g, q, sr))
        bands.append(['bell', round(f), round(g, 1)])
    if rng.random() < 0.5:
        kind = 'low' if rng.random() < 0.5 else 'high'
        f = float(rng.uniform(80, 250) if kind == 'low' else rng.uniform(5000, 10000))
        g = float(rng.uniform(-4, 4) * strength)
        sos.append(biquad(kind, f, g, 0.707, sr))
        bands.append([kind, round(f), round(g, 1)])
    return signal.sosfilt(np.concatenate(sos), y, axis=0).astype(np.float32), bands


def compress(y: np.ndarray, rng: np.random.Generator, sr: int) -> tuple[np.ndarray, dict]:
    """Feed-forward compressor; the level is followed in 5 ms steps."""
    hop = sr // 200
    n = len(y) // hop
    if n < 4:
        return y, {}
    level = 10 * np.log10(np.maximum(np.mean(np.square(y[: n * hop].reshape(n, hop, -1), dtype=np.float64), axis=(1, 2)), 1e-12))
    sung = level[level > level.max() - 40]
    thresh = float(np.percentile(sung, rng.uniform(40, 75)))
    ratio = float(rng.uniform(2, 6))
    want = np.minimum(0.0, (thresh - level) * (1 - 1 / ratio))  # gain reduction in dB (<= 0)
    att, rel = np.exp(-1 / (0.005 * 200)), np.exp(-1 / (rng.uniform(0.08, 0.3) * 200))
    red = np.empty(n)
    g = 0.0
    for i, w in enumerate(want):
        c = att if w < g else rel
        g = c * g + (1 - c) * w
        red[i] = g
    gain = np.interp(np.arange(len(y)), (np.arange(n) + 0.5) * hop, red)
    makeup = -float(np.mean(red[level > level.max() - 40]))
    out = y * (10 ** ((gain + makeup) / 20))[:, None]
    return out.astype(np.float32), {'threshold_db': round(thresh, 1), 'ratio': round(ratio, 1)}


def reverb(y: np.ndarray, rng: np.random.Generator, sr: int) -> tuple[np.ndarray, dict]:
    """Noise-burst room: decaying stereo noise, darker over time, after a short pre-delay."""
    rt60 = float(np.exp(rng.uniform(np.log(0.3), np.log(2.8))))
    wet_db = float(rng.uniform(-26, -9))
    pre = int(rng.uniform(0, 0.04) * sr)
    n = int(rt60 * sr)
    t = np.arange(n) / sr
    ir = rng.standard_normal((n, 2)) * np.exp(-6.908 * t / rt60)[:, None]
    ir = signal.sosfilt(signal.butter(2, [200, float(rng.uniform(4000, 11000))], 'bandpass', fs=sr, output='sos'), ir, axis=0)
    ir /= np.sqrt(np.sum(ir ** 2, axis=0, keepdims=True)) + 1e-9
    wet = np.stack([signal.fftconvolve(y[:, c], ir[:, c])[: len(y)] for c in range(2)], axis=1)
    wet = np.concatenate([np.zeros((pre, 2)), wet])[: len(y)]
    return (y + lin(wet_db) * wet).astype(np.float32), {'rt60': round(rt60, 2), 'wet_db': round(wet_db, 1)}


def double(y: np.ndarray, rng: np.random.Generator, sr: int) -> tuple[np.ndarray, dict]:
    d = int(rng.uniform(0.012, 0.035) * sr)
    level = float(rng.uniform(-14, -6))
    copy = np.concatenate([np.zeros((d, 2), np.float32), y])[: len(y)]
    copy = copy[:, ::-1] if rng.random() < 0.5 else copy  # swap sides for width
    return (y + lin(level) * copy).astype(np.float32), {'delay_ms': round(1000 * d / sr), 'level_db': round(level, 1)}


def harmony(y: np.ndarray, rng: np.random.Generator, sr: int) -> tuple[np.ndarray, dict]:
    import librosa

    steps = int(rng.choice([-5, -4, -3, 3, 4, 5]))
    level = float(rng.uniform(-16, -9))
    shifted = librosa.effects.pitch_shift(y.T, sr=sr, n_steps=steps).T
    return (y + lin(level) * fit(shifted.astype(np.float32), len(y))).astype(np.float32), {'semitones': steps, 'level_db': round(level, 1)}


def limiter_gain(mix: np.ndarray, sr: int, ceiling_db: float = -1.0) -> np.ndarray:
    """Per-sample gain (<= 1) that keeps |mix| under the ceiling: look-ahead peak hold, then smoothing.
    The hold window is longer than the smoothing window, so the smoothed gain never overshoots."""
    peak = np.max(np.abs(mix), axis=1)
    hold = ndimage.maximum_filter1d(peak, size=int(0.006 * sr) | 1)
    gain = np.minimum(1.0, lin(ceiling_db) / np.maximum(hold, 1e-9))
    return ndimage.uniform_filter1d(gain, size=int(0.004 * sr) | 1).astype(np.float32)


def find_ffmpeg() -> str | None:
    return shutil.which('ffmpeg')


def align_to(ref: np.ndarray, y: np.ndarray, sr: int) -> np.ndarray:
    """Undo a codec's delay: shift y so it lines up with ref (searched within +-60 ms), and fit the length."""
    a = ref[: 20 * sr].mean(axis=1)[::4]
    b = fit(y, len(ref))[: 20 * sr].mean(axis=1)[::4]
    corr = signal.correlate(b, a, mode='full', method='fft')
    lags = signal.correlation_lags(len(b), len(a))
    keep = np.abs(lags) <= int(0.06 * sr / 4)
    lag = int(lags[keep][np.argmax(corr[keep])]) * 4
    if lag > 0:
        y = y[lag:]
    elif lag < 0:
        y = np.concatenate([np.zeros((-lag, 2), np.float32), y])
    if len(y) < len(ref):
        y = np.concatenate([y, np.zeros((len(ref) - len(y), 2), np.float32)])
    return y[: len(ref)]


def codec(mix: np.ndarray, rng: np.random.Generator, sr: int, ffmpeg: str) -> tuple[np.ndarray, dict]:
    """Encode and decode with a lossy codec, as a streaming site does."""
    kind = str(rng.choice(['opus', 'aac', 'mp3'], p=[0.45, 0.4, 0.15]))
    kbps = int(rng.choice({'opus': [64, 96, 128, 160], 'aac': [96, 128, 192], 'mp3': [128, 192, 320]}[kind]))
    ext, enc = {'opus': ('.opus', 'libopus'), 'aac': ('.m4a', 'aac'), 'mp3': ('.mp3', 'libmp3lame')}[kind]
    tmp = Path(tempfile.mkdtemp(prefix='remix_'))
    try:
        sf.write(str(tmp / 'in.wav'), mix, sr, subtype='PCM_24')
        for cmd in ([ffmpeg, '-v', 'error', '-y', '-i', str(tmp / 'in.wav'), '-c:a', enc, '-b:a', f'{kbps}k', str(tmp / f'x{ext}')],
                    [ffmpeg, '-v', 'error', '-y', '-i', str(tmp / f'x{ext}'), '-ar', str(sr), '-c:a', 'pcm_f32le', str(tmp / 'out.wav')]):
            subprocess.run(cmd, check=True, capture_output=True)
        out = load(tmp / 'out.wav', sr)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return align_to(mix, out, sr), {'codec': kind, 'kbps': kbps}


# ---------- one remix ----------

def remix(vocals: np.ndarray, acc: np.ndarray, rng: np.random.Generator, sr: int = SR, ffmpeg: str | None = None,
          allow_harmony: bool = True) -> dict:
    """vocals, acc: (n, 2) float32 stems.  Returns mix, vocals, accompaniment (the answers, as they
    sit inside the mix) and params (every random choice, for the record)."""
    n = len(vocals)
    acc = fit(acc, n)
    p: dict = {}

    v, p['vocal_eq'] = random_eq(vocals, rng, sr)
    if rng.random() < 0.7:
        v, p['compressor'] = compress(v, rng, sr)
    if allow_harmony and rng.random() < 0.12:
        v, p['harmony'] = harmony(v, rng, sr)
    if rng.random() < 0.25:
        v, p['double'] = double(v, rng, sr)
    if rng.random() < 0.75:
        v, p['reverb'] = reverb(v, rng, sr)
    a, p['acc_eq'] = random_eq(acc, rng, sr, strength=0.6)

    # Balance: bring the vocal to the band's level over the sung part, then move it at random.
    sung = np.abs(v).max(axis=1) > lin(-50)
    v_level = rms_db(v[sung]) if sung.any() else rms_db(v)
    a_level = rms_db(a[sung]) if sung.any() else rms_db(a)
    p['vocal_vs_acc_db'] = round(float(rng.uniform(-9, 7)), 1)
    v = v * lin(a_level + p['vocal_vs_acc_db'] - v_level)

    # Master: a quiet-to-very-loud target, pushed into a limiter; one gain curve for mix and answers.
    mix = v + a
    p['master_rms_db'] = round(float(rng.uniform(-20, -8)), 1)
    push = lin(p['master_rms_db'] - rms_db(mix))
    g = limiter_gain(mix * push, sr)[:, None] * push
    mix, v, a = mix * g, v * g, a * g

    if ffmpeg and rng.random() < 0.7:
        mix, p['playback'] = codec(mix.astype(np.float32), rng, sr, ffmpeg)
    if rng.random() < 0.15:  # old upload / phone speaker recording: narrow band
        hi = float(rng.uniform(3500, 9000))
        # zero-phase, so the mix stays lined up with the answers and the lyric times
        mix = signal.sosfiltfilt(signal.butter(2, [float(rng.uniform(60, 200)), hi], 'bandpass', fs=sr, output='sos'), mix, axis=0)
        p['band_limit_hz'] = round(hi)
    peak = float(np.abs(mix).max())
    if peak > 1.0:  # a codec or filter can overshoot the limiter's ceiling a little
        mix, v, a = mix / peak, v / peak, a / peak
    return {'mix': np.asarray(mix, np.float32), 'vocals': np.asarray(v, np.float32),
            'accompaniment': np.asarray(a, np.float32), 'params': p}


def main() -> None:
    from check_stems import is_clean

    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--cross', type=float, default=0.3, help='share of remixes with another song\'s accompaniment')
    ap.add_argument('--stems-report', type=Path, help='stems.json from check_stems.py: use only clean songs')
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    songs = sorted(d for d in args.songs.iterdir() if (d / 'vocals.wav').exists() and (d / 'accompaniment.wav').exists())
    if args.stems_report:
        report = json.loads(args.stems_report.read_text(encoding='utf-8'))
        songs = [d for d in songs if is_clean(report.get(d.name, {}))]
    if not songs:
        raise SystemExit('no usable songs')
    ffmpeg = find_ffmpeg()
    log(f'{len(songs)} usable songs; ffmpeg: {ffmpeg or "not found (no codec step)"}')
    args.out.mkdir(parents=True, exist_ok=True)
    for i in range(args.n):
        va = songs[int(rng.integers(len(songs)))]
        ac = songs[int(rng.integers(len(songs)))] if rng.random() < args.cross else va
        t0 = time.time()
        out = remix(load(va / 'vocals.wav'), load(ac / 'accompaniment.wav'), rng, ffmpeg=ffmpeg)
        name = f'{i:03d}_{va.name}' + ('' if ac == va else f'_x_{ac.name}')
        for part in ('mix', 'vocals', 'accompaniment'):
            sf.write(str(args.out / f'{name}.{part}.flac'), out[part], SR, subtype='PCM_16')
        if (va / 'vocals.timing.json').exists():
            shutil.copyfile(va / 'vocals.timing.json', args.out / f'{name}.timing.json')
        residual = rms_db(out['mix'] - out['vocals'] - out['accompaniment']) - rms_db(out['mix'])
        info = {'vocals_from': va.name, 'accompaniment_from': ac.name, 'peak': round(float(np.abs(out['mix']).max()), 3),
                'answers_vs_mix_db': round(residual, 1), **out['params']}
        (args.out / f'{name}.json').write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding='utf-8')
        log(f'{name}: {info} ({time.time() - t0:.1f} s)')


if __name__ == '__main__':
    main()
