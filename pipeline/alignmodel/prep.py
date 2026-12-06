"""
Cut generated songs into training pieces for the lyric-alignment model.

For every song folder (made by pipeline/aisongs/make_songs.py and separated by check_lyrics.py)
it takes the SEPARATED vocal of the finished song (the site's model also hears a separated
vocal), 16 kHz mono, and the lyrics the song was generated from.  The strongest online model
places all the lyrics on the song in one pass (fed at the correct scale); the song is then cut
at line ends into pieces of a few seconds, each with its text.  A piece keeps the teacher's
score so the trainer can drop the pieces where the song clearly does not sing its lyrics.

  python prep.py --songs C:/Users/AFA/urktv-work/songs/cmnA --lyrics C:/Users/AFA/urktv-work/lyrics/cmnA \
      --teacher C:/Users/AFA/urktv-work/models/align/large/model.int8.onnx \
      --tokens C:/Users/AFA/urktv-work/models/align/large/tokens.txt --out C:/Users/AFA/urktv-work/data/align-cmnA

Writes OUT/audio/<song>.npy (int16, 16 kHz mono) and OUT/pieces.jsonl
(song, start, end in seconds, text in simplified characters, tokens, conf).

Song sets made by factory.py (cmn-v1: clean vocals.wav + lyrics.json in each folder, plus remixes):
place the lyrics on the CLEAN vocal, training songs of a fixed split only:
  python prep.py --songs C:/Users/AFA/urktv-work/songs/cmn-v1 --audio vocals.wav \
      --split split-cmn-v1.json --part train --teacher .../large/model.int8.onnx --tokens .../large/tokens.txt \
      --out C:/Users/AFA/urktv-work/data/align-cmnv1
then give the same pieces other audio versions of the same song (same timing), e.g. the processed
vocal inside a remix or the vocal separated from the remix:
  python prep.py --songs ... --out ... --add-audio mix1.sep16k.wav:mix1sep
Each version is checked against the clean vocal by cross-correlation (median lag of a few 10 s
windows); a song whose version is shifted by more than --max-lag-ms is left out of that version.
Writes OUT/audio-TAG/<song>.npy and OUT/audio-TAG/lags.json.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'aisongs'))
from align_eval import FPS, HAN, Model, Vocab, ctc_align  # noqa: E402

SR = 16000


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sung_lines(lyrics: str) -> list[str]:
    return [ln.strip() for ln in lyrics.splitlines() if ln.strip() and not re.fullmatch(r'\[.*\]', ln.strip())]


def load16k(path: Path) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    y, sr = sf.read(str(path), dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    if sr != SR:
        y = resample_poly(y, SR, sr).astype(np.float32)
    return y


def lag_vs(ref: np.ndarray, y: np.ndarray, search_s: float = 0.5, win_s: float = 10.0) -> tuple[float, float]:
    """Median lag (ms; positive = y is late) of y against ref over a few loud 10 s windows, and the
    median normalised correlation at that lag."""
    from scipy.signal import correlate

    s, w = int(search_s * SR), int(win_s * SR)
    n = min(len(ref), len(y))
    lags, peaks = [], []
    for frac in (0.2, 0.35, 0.5, 0.65, 0.8):
        a = int(frac * n) - w // 2
        if a - s < 0 or a + w + s > n:
            continue
        r, seg = ref[a:a + w].astype(np.float64), y[a - s:a + w + s].astype(np.float64)
        if np.sqrt(np.mean(r ** 2)) < 1e-3:
            continue
        c = correlate(seg, r, mode='valid', method='fft')
        cs = np.concatenate([[0.0], np.cumsum(seg ** 2)])
        energy = np.sqrt(np.maximum(cs[w:] - cs[:-w], 0.0)) * np.sqrt(np.sum(r ** 2)) + 1e-12
        k = int(np.argmax(c / energy))
        lags.append((k - s) / SR * 1000)
        peaks.append(float(c[k] / energy[k]))
    if not lags:
        return float('nan'), 0.0
    return float(np.median(lags)), float(np.median(peaks))


def add_audio(args) -> None:
    fname, tag = args.add_audio.split(':')
    out = args.out / f'audio-{tag}'
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / 'lags.json'
    report = json.loads(report_path.read_text(encoding='utf-8')) if report_path.exists() else {}
    songs = sorted({json.loads(ln)['song'] for ln in (args.out / 'pieces.jsonl').read_text(encoding='utf-8').splitlines() if ln})
    todo = [s for s in songs if s not in report and (args.songs / s / fname).exists()]
    log(f'{tag}: {len(todo)} songs to add ({len(report)} done, {len(songs) - len(todo) - len(report)} have no {fname})')
    for n, s in enumerate(todo, 1):
        ref = np.load(args.out / 'audio' / f'{s}.npy').astype(np.float32) / 32768.0
        y = load16k(args.songs / s / fname)
        y = np.concatenate([y, np.zeros(max(0, len(ref) - len(y)), np.float32)])[:len(ref)]
        lag, corr = lag_vs(ref, y)
        ok = bool(abs(lag) <= args.max_lag_ms)
        report[s] = {'lag_ms': round(lag, 2), 'corr': round(corr, 3), 'kept': ok}
        if ok:
            np.save(out / f'{s}.npy', np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16))
        if n % 50 == 0 or not ok:
            log(f'{tag} {n}/{len(todo)} {s}: lag {lag:.1f} ms, corr {corr:.2f}{"" if ok else ", LEFT OUT"}')
        if n % 50 == 0:
            report_path.write_text(json.dumps(report, indent=1), encoding='utf-8')
    report_path.write_text(json.dumps(report, indent=1), encoding='utf-8')
    lags = [abs(r['lag_ms']) for r in report.values() if r['lag_ms'] == r['lag_ms']]
    log(f'{tag}: {sum(r["kept"] for r in report.values())} of {len(report)} kept; |lag| median {np.median(lags):.2f} ms, '
        f'max {max(lags):.2f} ms; corr median {np.median([r["corr"] for r in report.values()]):.2f}')


def main() -> None:
    from opencc import OpenCC

    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--lyrics', type=Path, help='folder of <song>.json (default: lyrics.json inside each song folder)')
    ap.add_argument('--teacher', type=Path)
    ap.add_argument('--tokens', type=Path)
    ap.add_argument('--split', type=Path, help='split file from split.py: cut only the songs of --part')
    ap.add_argument('--part', default='train')
    ap.add_argument('--add-audio', help='FILE:TAG  give the songs already cut another audio version (same timing)')
    ap.add_argument('--max-lag-ms', type=float, default=10.0)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--audio', default='full.sepvocals.wav')
    ap.add_argument('--langs', default='cmn')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--min-s', type=float, default=4.0)
    ap.add_argument('--max-s', type=float, default=14.0)
    args = ap.parse_args()

    if args.add_audio:
        return add_audio(args)
    keep = set(args.langs.split(','))
    if args.lyrics:
        lyrics = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in args.lyrics.glob('*.json')}
    else:
        lyrics = {d.name: json.loads((d / 'lyrics.json').read_text(encoding='utf-8'))
                  for d in args.songs.iterdir() if (d / 'lyrics.json').exists()}
    if args.split:
        part = set(json.loads(args.split.read_text(encoding='utf-8'))[args.part])
        lyrics = {k: v for k, v in lyrics.items() if k in part}
    (args.out / 'audio').mkdir(parents=True, exist_ok=True)
    manifest = args.out / 'pieces.jsonl'
    done = set()
    if manifest.exists():
        done = {json.loads(ln)['song'] for ln in manifest.read_text(encoding='utf-8').splitlines() if ln}
    skipped = args.out / 'skipped.txt'
    if skipped.exists():
        done |= set(skipped.read_text(encoding='utf-8').split())
    dirs = sorted(d for d in args.songs.iterdir() if (d / args.audio).exists() and d.name in lyrics
                  and lyrics[d.name]['lang'] in keep and d.name not in done)
    log(f'{len(dirs)} songs to cut ({len(done)} already done)')
    if not dirs:
        return
    vocab, model, t2s = Vocab(args.tokens), Model(args.teacher, args.device), OpenCC('t2s')

    for n, d in enumerate(dirs, 1):
        t0 = time.time()
        y = load16k(d / args.audio)
        logp = model.song(y, 1.0)

        # every sung line as tokens; lines with a character the vocabulary cannot spell are left out
        lines = []
        for text in sung_lines(lyrics[d.name]['lyrics']):
            chars = HAN.findall(t2s.convert(text))
            toks = [vocab.char_tokens(c) for c in chars]
            if chars and all(toks):
                lines.append((''.join(chars), [t for ts in toks for t in ts]))
        seq = [t for _, toks in lines for t in toks]
        got = ctc_align(logp, seq) if len(seq) >= 20 else None
        if got is None:
            with skipped.open('a', encoding='utf-8') as f:
                f.write(d.name + '\n')
            log(f'{n}/{len(dirs)} {d.name}: could not be placed, skipped')
            continue
        spans, _ = got
        tok_score = [float(logp[a:b + 1, t].mean()) for (a, b), t in zip(spans, seq)]

        # line -> (first frame, last frame, text, token scores)
        placed, k = [], 0
        for text, toks in lines:
            placed.append((spans[k][0], spans[k + len(toks) - 1][1], text, toks, tok_score[k:k + len(toks)]))
            k += len(toks)

        # group neighbouring lines into pieces of a random length, cut in the middle of the silence between lines
        rng = random.Random(d.name)
        rows, i = [], 0
        while i < len(placed):
            target = rng.uniform(args.min_s, args.max_s)
            j = i
            while (j + 1 < len(placed) and (placed[j + 1][1] - placed[i][0]) / FPS <= target
                   and (placed[j + 1][0] - placed[j][1]) / FPS < 4.0):
                j += 1
            first, last = placed[i][0], placed[j][1]
            lo = 0 if i == 0 else (placed[i - 1][1] + first) // 2
            hi = len(logp) if j + 1 == len(placed) else (last + placed[j + 1][0]) // 2 + 1
            start = max(lo, first - round(0.4 * FPS)) / FPS
            end = min(hi, last + 1 + round(0.5 * FPS)) / FPS
            toks = [t for p in placed[i:j + 1] for t in p[3]]
            scores = [s for p in placed[i:j + 1] for s in p[4]]
            if end - start <= args.max_s + 6 and end - start >= 1.0:
                rows.append({'song': d.name, 'start': round(start, 2), 'end': round(end, 2),
                             'text': ''.join(p[2] for p in placed[i:j + 1]), 'tokens': toks,
                             'conf': round(float(np.mean(scores)), 2)})
            i = j + 1

        np.save(args.out / 'audio' / f'{d.name}.npy', np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16))
        with manifest.open('a', encoding='utf-8') as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        confs = [r['conf'] for r in rows]
        log(f'{n}/{len(dirs)} {d.name}: {len(rows)} pieces, {sum(r["end"] - r["start"] for r in rows):.0f} s, '
            f'median score {np.median(confs) if confs else float("nan"):.2f} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
