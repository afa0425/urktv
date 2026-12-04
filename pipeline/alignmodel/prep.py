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


def main() -> None:
    import soundfile as sf
    from opencc import OpenCC
    from scipy.signal import resample_poly

    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--lyrics', required=True, type=Path)
    ap.add_argument('--teacher', required=True, type=Path)
    ap.add_argument('--tokens', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--audio', default='full.sepvocals.wav')
    ap.add_argument('--langs', default='cmn')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--min-s', type=float, default=4.0)
    ap.add_argument('--max-s', type=float, default=14.0)
    args = ap.parse_args()

    keep = set(args.langs.split(','))
    lyrics = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in args.lyrics.glob('*.json')}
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
        y, sr = sf.read(str(d / args.audio), dtype='float32', always_2d=True)
        y = y.mean(axis=1)
        if sr != SR:
            y = resample_poly(y, SR, sr).astype(np.float32)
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
