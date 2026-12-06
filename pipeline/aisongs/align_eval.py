"""
The yardstick for lyric-alignment models: how well does a CTC model hear SINGING?

It feeds a model exactly as the site does (16 kHz mono vocal, Kaldi fbank 80 bins, 5 s windows
with 1 s of context on each side, lyrics in simplified characters spelled as the model's
byte-level BPE tokens, CTC Viterbi per line) and reports, per song:

  cer          what the model writes when it listens freely (greedy CTC) against the lyrics
               (character error rate; lower is better, 0 = every character heard)
  conf         the site's "AI score": median over lines of the mean log-probability along the
               forced path (closer to 0 is better; the site accepts a verse at >= -4.5)
  placed_pct   share of lines the site would accept (conf >= -4.5)
  off_s        median |line start found by the model - line start in the song's .lrc|
               (the .lrc comes from the song generator and is itself not verified, so this
               measures how well the two agree, not the truth)

--wrong-lyrics scores every song against another song's lyrics: the gap between those scores and
the real ones is where the site's thresholds have to sit.

Run the same songs through the current online model and a new one and compare the rows:
  python align_eval.py --songs C:/Users/AFA/urktv-work/songs/pilot100 --lyrics pilot/songs \
      --model C:/Users/AFA/urktv-work/models/align/small/model.int8.onnx \
      --tokens C:/Users/AFA/urktv-work/models/align/small/tokens.txt --name online-small \
      --out C:/Users/AFA/urktv-work/songs/reports100/align_online-small.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import time
from pathlib import Path

import numpy as np

FPS = 25          # model output frames per second (40 ms)
WINDOW, CONTEXT = 5, 1   # seconds, as in extension/src/offscreen.ts
ACCEPT = -4.5     # the site's verse threshold

# icefall's printable stand-ins for the 256 byte values (same table as src/core/ctcAlign.ts)
_P = [*range(256, 288), *range(32, 127), *range(288, 306), *range(308, 319), *range(321, 329), *range(330, 383), *range(384, 423)]
B2C = [chr(c) for c in _P]
C2B = {c: b for b, c in enumerate(B2C)}


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


class Vocab:
    def __init__(self, path: Path):
        self.ids: dict[str, int] = {}
        self.text: dict[int, str] = {}
        for line in path.read_text(encoding='utf-8').split('\n'):
            i = line.rfind(' ')
            if i <= 0:
                continue
            tid, t = int(line[i + 1:]), line[:i].replace('\u2581', '')
            if tid <= 2 or not t:
                continue
            self.ids.setdefault(t, tid)
            self.text[tid] = t
        self.longest = max(len(t) for t in self.ids)

    def char_tokens(self, ch: str) -> list[int] | None:
        s = ''.join(B2C[b] for b in ch.encode('utf-8'))
        out, i = [], 0
        while i < len(s):
            for j in range(min(len(s), i + self.longest), i, -1):
                if s[i:j] in self.ids:
                    out.append(self.ids[s[i:j]])
                    i = j
                    break
            else:
                return None
        return out

    def decode(self, ids: list[int]) -> str:
        raw = bytes(C2B[c] for t in ids for c in self.text.get(t, '') if c in C2B)
        return raw.decode('utf-8', errors='ignore')


def fbank(y: np.ndarray, scale: float) -> np.ndarray:
    """Kaldi fbank as the site computes it (src/core/fbank.ts): 80 bins, 25 ms / 10 ms, Povey window,
    no dither, snip_edges=false.  scale 32768 = the site's choice."""
    import torch
    import torchaudio

    feats = torchaudio.compliance.kaldi.fbank(torch.from_numpy(y * scale)[None], num_mel_bins=80, sample_frequency=16000,
                                              frame_length=25, frame_shift=10, dither=0.0, snip_edges=False,
                                              low_freq=20, high_freq=-400, energy_floor=0.0, window_type='povey')
    return feats.numpy().astype(np.float32)


class Model:
    fps = FPS

    def __init__(self, path: Path, device: str):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if device == 'cuda' else ['CPUExecutionProvider']
        self.sess = ort.InferenceSession(str(path), opts, providers=providers)

    def song(self, y: np.ndarray, scale: float) -> np.ndarray:
        """Log-probabilities for the whole song, frames x vocabulary, 25 per second, window by window."""
        sr, out = 16000, []
        for start in range(0, len(y), WINDOW * sr):
            a, b = max(0, start - CONTEXT * sr), min(len(y), start + (WINDOW + CONTEXT) * sr)
            if b - a < sr // 2:
                break
            x = fbank(y[a:b], scale)[None]
            lp = self.sess.run(['log_probs'], {'x': x, 'x_lens': np.array([x.shape[1]], np.int64)})[0][0]
            skip = round((start - a) / sr * FPS)
            keep = min(WINDOW * FPS, int(np.ceil((min(len(y), start + WINDOW * sr) - start) / sr * FPS)))
            out.append(lp[skip: skip + keep])
        return np.concatenate(out)


class OmniVocab:
    """Character vocabulary of Meta's Omnilingual ASR CTC models (one token per character, blank = 0)."""

    def __init__(self, model_dir: Path):
        self.ids = json.loads((Path(model_dir) / 'vocab.json').read_text(encoding='utf-8'))
        self.text = {i: t for t, i in self.ids.items()}

    def char_tokens(self, ch: str) -> list[int] | None:
        return [self.ids[ch]] if ch in self.ids else None

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.text.get(i, '') for i in ids if i > 3)


class OmniModel:
    """omniASR CTC (Transformers port, e.g. hf-audio/omniasr-ctc-300m-v2): raw 16 kHz waveform in,
    50 frames per second out; fed the same 5 s windows with 1 s context as the site's models."""
    fps = 50

    def __init__(self, model_dir: Path, device: str):
        import torch
        from transformers import AutoModelForCTC, AutoProcessor

        self.torch, self.device = torch, device
        self.proc = AutoProcessor.from_pretrained(str(model_dir))
        self.model = AutoModelForCTC.from_pretrained(str(model_dir)).to(device).eval()

    def song(self, y: np.ndarray, scale: float) -> np.ndarray:
        sr, out = 16000, []
        for start in range(0, len(y), WINDOW * sr):
            a, b = max(0, start - CONTEXT * sr), min(len(y), start + (WINDOW + CONTEXT) * sr)
            if b - a < sr // 2:
                break
            x = self.proc(y[a:b] * scale, sampling_rate=sr, return_tensors='pt')
            with self.torch.no_grad():
                lg = self.model(**{k: v.to(self.device) for k, v in x.items()}).logits[0].float()
            lp = self.torch.log_softmax(lg, -1).cpu().numpy()
            skip = round((start - a) / sr * self.fps)
            keep = min(WINDOW * self.fps, int(np.ceil((min(len(y), start + WINDOW * sr) - start) / sr * self.fps)))
            out.append(lp[skip: skip + keep])
        return np.concatenate(out)


def ctc_align(logp: np.ndarray, seq: list[int]) -> tuple[list[tuple[int, int]], float] | None:
    """CTC Viterbi (port of src/core/ctcAlign.ts).  Returns each token's (first, last) frame and the
    mean log-probability over the tokens' own frames."""
    frames, n = len(logp), len(seq)
    if not n or frames < n:
        return None
    ext = np.zeros(2 * n + 1, np.int64)
    ext[1::2] = seq
    s_count = len(ext)
    skip_ok = np.zeros(s_count, bool)
    skip_ok[2:] = (ext[2:] != 0) & (ext[2:] != ext[:-2])
    emit = logp[:, ext]
    neg = -1e30
    prev = np.full(s_count, neg)
    prev[0], prev[1] = emit[0, 0], emit[0, 1]
    bp = np.zeros((frames, s_count), np.uint8)
    for t in range(1, frames):
        stay, step, skip = prev, np.concatenate([[neg], prev[:-1]]), np.concatenate([[neg, neg], prev[:-2]])
        skip = np.where(skip_ok, skip, neg)
        best = np.maximum(np.maximum(stay, step), skip)
        bp[t] = np.where(best == stay, 0, np.where(best == step, 1, 2))
        prev = np.where(best > neg / 2, best + emit[t], neg)
    s = s_count - 2 if prev[s_count - 2] > prev[s_count - 1] else s_count - 1
    if prev[s] <= neg / 2:
        return None
    spans: list = [None] * n
    total, count = 0.0, 0
    for t in range(frames - 1, -1, -1):
        if s % 2:
            k = (s - 1) // 2
            spans[k] = (t, spans[k][1]) if spans[k] else (t, t)
            total += float(emit[t, s])
            count += 1
        s -= int(bp[t, s])
    if any(sp is None for sp in spans):
        return None
    return spans, (total / count if count else -99.0)


HAN = re.compile(r'[\u3400-\u9fff]')


def lrc_lines(path: Path) -> list[tuple[float, str]]:
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        m = re.match(r'\[(\d+):(\d+(?:\.\d+)?)\](.*)', line)
        if m and not re.fullmatch(r'\s*\[.*\]\s*', m.group(3)):
            out.append((int(m.group(1)) * 60 + float(m.group(2)), m.group(3)))
    return out


def main() -> None:
    import soundfile as sf
    from opencc import OpenCC
    from rapidfuzz.distance import Levenshtein
    from scipy.signal import resample_poly

    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--lyrics', required=True, type=Path)
    ap.add_argument('--model', required=True, type=Path, help='ONNX file, or the model folder for --backend omni')
    ap.add_argument('--tokens', type=Path)
    ap.add_argument('--backend', default='onnx', choices=['onnx', 'omni'])
    ap.add_argument('--cache', type=Path, help="keep each song's log-probabilities here (the --wrong-lyrics run reuses them)")
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--audio', default='full.sepvocals.wav', help='which file of each song folder the model hears')
    ap.add_argument('--lrc', default='full.lrc')
    ap.add_argument('--langs', default='cmn')
    ap.add_argument('--scale', type=float, default=32768.0, help='sample scale before fbank (the site uses 32768)')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--wrong-lyrics', action='store_true',
                    help="give every song the NEXT song's .lrc: what scores do wrong lyrics get? (for setting thresholds)")
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--split', type=Path, help='split file from pipeline/alignmodel/split.py: score only the songs of --part')
    ap.add_argument('--part', default='test')
    args = ap.parse_args()

    lyrics = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in args.lyrics.glob('*.json')}
    keep = set(args.langs.split(','))
    dirs = sorted(d for d in args.songs.iterdir() if (d / args.audio).exists() and (d / args.lrc).exists()
                  and d.name.split('@')[0] in lyrics and lyrics[d.name.split('@')[0]]['lang'] in keep)
    if args.split:
        part = set(json.loads(args.split.read_text(encoding='utf-8'))[args.part])
        dirs = [d for d in dirs if d.name in part]
    report = json.loads(args.out.read_text(encoding='utf-8')) if args.out.exists() and not args.force else {}
    todo = [d for d in dirs if d.name not in report]
    log(f'{args.name}: {len(todo)} of {len(dirs)} songs to score')
    if todo:
        if args.backend == 'omni':
            vocab, model = OmniVocab(args.model), OmniModel(args.model, args.device)
        else:
            vocab, model = Vocab(args.tokens), Model(args.model, args.device)
        t2s, fps = OpenCC('t2s'), model.fps
    for d in todo:
        t0 = time.time()
        y, sr = sf.read(str(d / args.audio), dtype='float32', always_2d=True)
        y = y.mean(axis=1)
        if sr != 16000:
            y = resample_poly(y, 16000, sr).astype(np.float32)
        cached = args.cache / f'{d.name}.npy' if args.cache else None
        if cached and cached.exists():
            logp = np.load(cached)
        else:
            logp = model.song(y, args.scale)
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                np.save(cached, logp.astype(np.float16))
            logp = logp.astype(np.float32)
        logp = logp.astype(np.float32)

        # 1. free listening
        ids = logp.argmax(axis=1)
        heard = vocab.decode([int(i) for k, i in enumerate(ids) if i > 2 and (k == 0 or i != ids[k - 1])])
        src = dirs[(dirs.index(d) + 1) % len(dirs)] if args.wrong_lyrics else d
        lines = [(t, t2s.convert(text)) for t, text in lrc_lines(src / args.lrc) if t < len(y) / 16000 - 2]
        ref = ''.join(HAN.findall(''.join(text for _, text in lines)))
        cer = Levenshtein.distance(ref, ''.join(HAN.findall(heard))) / max(len(ref), 1)

        # 2. forced alignment per line, inside the .lrc line's time +-1.5 s
        confs, offs = [], []
        for k, (t, text) in enumerate(lines):
            seq = [tok for ch in HAN.findall(text) for tok in (vocab.char_tokens(ch) or [])]
            if len(seq) < 2:
                continue
            end = lines[k + 1][0] if k + 1 < len(lines) else len(y) / 16000
            a, b = max(0, int((t - 1.5) * fps)), min(len(logp), int((end + 1.5) * fps))
            got = ctc_align(logp[a:b], seq)
            if got is None:
                confs.append(-99.0)
                continue
            spans, conf = got
            confs.append(conf)
            offs.append(abs((a + spans[0][0]) / fps - t))
        row = {'lang': lyrics[d.name.split('@')[0]]['lang'], 'chars': len(ref), 'cer': round(cer, 3),
               'conf': round(st.median(confs), 2) if confs else None,
               'placed_pct': round(100 * sum(c >= ACCEPT for c in confs) / max(len(confs), 1), 1),
               'off_s': round(st.median(offs), 2) if offs else None, 'lines': len(confs)}
        report[d.name] = row
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
        log(f'{d.name}: {row} ({time.time() - t0:.0f} s)')

    rows = [r for name, r in report.items() if (args.songs / name).exists() and any(d.name == name for d in dirs)]
    if rows:
        log(f'{args.name}: {len(rows)} songs  median cer {st.median(r["cer"] for r in rows):.3f}  '
            f'median conf {st.median(r["conf"] for r in rows if r["conf"] is not None):.2f}  '
            f'median placed {st.median(r["placed_pct"] for r in rows):.0f}%  '
            f'median off {st.median(r["off_s"] for r in rows if r["off_s"] is not None):.2f} s')


if __name__ == '__main__':
    main()
