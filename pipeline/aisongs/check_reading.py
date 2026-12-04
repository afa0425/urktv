"""
Which READING was sung?  The same Chinese characters can be sung in Mandarin, Cantonese or
Taiwanese, and an ASR writes the same characters either way, so text cannot tell.  This check
listens to sounds only: a phoneme recognizer (facebook/wav2vec2-xlsr-53-espeak-cv-ft,
Apache-2.0) writes the vocal as phonemes, reduced to coarse sound classes, and compares them
with the lyric line read three ways:

  cmn   Mandarin reading of the characters (pypinyin)
  yue   Cantonese reading (our Jyutping for Cantonese songs, pycantonese otherwise)
  nan   Taiwanese reading (our Tâi-lô; Taiwanese songs only)

Per song: err_cmn / err_yue / err_nan (edit distance over the reference length; lower = closer)
and sung_as = the closest reading.  Mandarin songs are the control: they must come out "cmn".

usage:
  python pipeline/aisongs/check_reading.py --songs C:/Users/AFA/urktv-work/songs/pilot \
      --lyrics pipeline/aisongs/pilot/songs --track full --out pipeline/aisongs/pilot/reading_full.json
(--track full needs full.sepvocals.wav, which check_lyrics.py writes.)
"""
from __future__ import annotations

import argparse
import json
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

from check_lyrics import han_keep_trad, load_16k, log, strip_tags, windows

MODEL = 'facebook/wav2vec2-xlsr-53-espeak-cv-ft'

# IPA symbol -> coarse class.  Aspiration, tone, length and nasalisation are dropped.
IPA = {}
for cls, chars in {
    'P': 'pb', 'T': 'tdʈɖ', 'K': 'kɡgq', 'M': 'mɱ', 'N': 'nɲɳ', 'G': 'ŋ', 'F': 'fvɸβ',
    'S': 'szʃʒɕʑʂθð', 'R': 'ʐɻɹrɾ', 'H': 'hxɣχħ', 'L': 'lɫɭ', 'J': 'j', 'W': 'w',
    'A': 'aɑɐäæʌ', 'E': 'eɛəɤɜɘ', 'I': 'iɪɨ', 'O': 'oɔ', 'U': 'uʊɯ', 'Y': 'yʏɥ', 'Q': 'øœɵ',
}.items():
    for ch in chars:
        IPA[ch] = cls


def merge(seq: str) -> str:
    """Affricates are one sound: T+S -> C (applied to references too, so it is symmetric)."""
    return seq.replace('TS', 'C')


def classes_of_ipa(tokens: list[str]) -> str:
    return merge(''.join(IPA.get(ch, '') for tok in tokens for ch in tok))


PINYIN_INITIAL = [('zh', 'C'), ('ch', 'C'), ('sh', 'S'), ('b', 'P'), ('p', 'P'), ('m', 'M'), ('f', 'F'), ('d', 'T'),
                  ('t', 'T'), ('n', 'N'), ('l', 'L'), ('g', 'K'), ('k', 'K'), ('h', 'H'), ('j', 'C'), ('q', 'C'),
                  ('x', 'S'), ('r', 'R'), ('z', 'C'), ('c', 'C'), ('s', 'S'), ('y', 'J'), ('w', 'W')]


def classes_of_pinyin(syllables: list[str]) -> str:
    out = []
    for syl in syllables:
        syl = syl.lower().replace('ü', 'v')
        ini = ''
        for k, v in PINYIN_INITIAL:
            if syl.startswith(k):
                ini, syl = v, syl[len(k):]
                front = k in ('j', 'q', 'x', 'y')
                break
        else:
            front = False
        if front and syl.startswith('u'):
            syl = 'v' + syl[1:]
        if ini == 'J' and syl.startswith(('i', 'v')):
            ini = ''
        if ini == 'W' and syl.startswith('u'):
            ini = ''
        syl = syl.replace('ng', 'G')
        fin = ''.join({'a': 'A', 'o': 'O', 'e': 'E', 'i': 'I', 'u': 'U', 'v': 'Y', 'n': 'N', 'r': 'R', 'G': 'G'}.get(c, '') for c in syl)
        out.append(ini + fin)
    return merge(''.join(out))


JYUT_INITIAL = [('gw', 'KW'), ('kw', 'KW'), ('ng', 'G'), ('b', 'P'), ('p', 'P'), ('m', 'M'), ('f', 'F'), ('d', 'T'),
                ('t', 'T'), ('n', 'N'), ('l', 'L'), ('g', 'K'), ('k', 'K'), ('h', 'H'), ('w', 'W'), ('z', 'C'),
                ('c', 'C'), ('s', 'S'), ('j', 'J')]


def classes_of_jyutping(syllables: list[str]) -> str:
    out = []
    for syl in syllables:
        syl = re.sub(r'[1-6]', '', syl.lower())
        if syl in ('m', 'ng'):
            out.append('M' if syl == 'm' else 'G')
            continue
        ini = ''
        for k, v in JYUT_INITIAL:
            if syl.startswith(k):
                ini, syl = v, syl[len(k):]
                break
        syl = syl.replace('yu', 'Y').replace('oe', 'Q').replace('eo', 'Q').replace('aa', 'A').replace('ng', 'G')
        fin = ''.join({'a': 'A', 'e': 'E', 'i': 'I', 'o': 'O', 'u': 'U', 'm': 'M', 'n': 'N', 'p': 'P', 't': 'T',
                       'k': 'K', 'Y': 'Y', 'Q': 'Q', 'G': 'G'}.get(c, '') for c in syl)
        out.append(ini + fin)
    return merge(''.join(out))


TAILO_INITIAL = [('tsh', 'C'), ('ts', 'C'), ('ph', 'P'), ('th', 'T'), ('kh', 'K'), ('ng', 'G'), ('p', 'P'), ('b', 'P'),
                 ('m', 'M'), ('t', 'T'), ('n', 'N'), ('l', 'L'), ('k', 'K'), ('g', 'K'), ('h', 'H'), ('s', 'S'), ('j', 'C')]


def classes_of_tailo(text: str) -> str:
    text = strip_tags(text).lower().replace('o\u0358', 'oo').replace('\u207f', 'nn')
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if not unicodedata.combining(c))
    out = []
    for syl in re.findall(r'[a-z]+', re.sub(r'[0-9]', '', text)):
        if syl in ('m', 'ng'):
            out.append('M' if syl == 'm' else 'G')
            continue
        ini = ''
        for k, v in TAILO_INITIAL:
            if syl.startswith(k) and len(syl) > len(k):
                ini, syl = v, syl[len(k):]
                break
        syl = syl.replace('nn', '').replace('ng', 'G').replace('oo', 'o')
        if syl.endswith('h'):
            syl = syl[:-1]
        fin = ''.join({'a': 'A', 'e': 'E', 'i': 'I', 'o': 'O', 'u': 'U', 'm': 'M', 'n': 'N', 'p': 'P', 't': 'T',
                       'k': 'K', 'G': 'G'}.get(c, '') for c in syl)
        out.append(ini + fin)
    return merge(''.join(out))


def references(song: dict) -> dict[str, str]:
    from pypinyin import lazy_pinyin

    text = strip_tags(song['lyrics'])
    chars = ''.join(han_keep_trad(text))
    refs = {'cmn': classes_of_pinyin(lazy_pinyin(chars, errors='ignore'))}
    if song['lang'] == 'yue':
        refs['yue'] = classes_of_jyutping(re.findall(r'[a-z]+[1-6]', strip_tags(song['romanization']).lower()))
    else:
        import pycantonese

        syl = []
        for _, jp in pycantonese.characters_to_jyutping(chars):
            syl += re.findall(r'[a-z]+[1-6]', jp or '')
        refs['yue'] = classes_of_jyutping(syl)
    if song['lang'] == 'nan':
        refs['nan'] = classes_of_tailo(song['romanization'])
    return refs


class Phones:
    def __init__(self):
        import torch
        from huggingface_hub import hf_hub_download
        from transformers import Wav2Vec2ForCTC

        self.torch = torch
        vocab = json.loads(Path(hf_hub_download(MODEL, 'vocab.json')).read_text(encoding='utf-8'))
        self.id2tok = {i: t for t, i in vocab.items()}
        self.blank = vocab.get('<pad>', 0)
        self.model = Wav2Vec2ForCTC.from_pretrained(MODEL).to('cuda').eval()

    def __call__(self, y: np.ndarray) -> str:
        torch = self.torch
        toks: list[str] = []
        for w in windows(y, seconds=20):
            w = (w - w.mean()) / (w.std() + 1e-7)
            with torch.inference_mode():
                ids = self.model(torch.from_numpy(w).float()[None].to('cuda')).logits[0].argmax(-1).tolist()
            prev = None
            for i in ids:
                if i != prev and i != self.blank:
                    t = self.id2tok.get(i, '')
                    if not t.startswith('<') and t != '|':
                        toks.append(t)
                prev = i
        return classes_of_ipa(toks)


def main() -> None:
    from rapidfuzz.distance import Levenshtein

    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--lyrics', required=True, type=Path)
    ap.add_argument('--track', required=True, choices=['full', 'vocals'])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--langs', default='cmn,yue,nan')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    lyrics = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in args.lyrics.glob('*.json')}
    name = 'full.sepvocals.wav' if args.track == 'full' else 'vocals.wav'
    keep = set(args.langs.split(','))
    dirs = sorted(d for d in args.songs.iterdir() if (d / name).exists() and d.name.split('@')[0] in lyrics
                  and lyrics[d.name.split('@')[0]]['lang'] in keep)
    report = json.loads(args.out.read_text(encoding='utf-8')) if args.out.exists() else {}
    todo = [d for d in dirs if args.force or d.name not in report]
    log(f'{len(todo)} of {len(dirs)} songs to check ({args.track})')
    if not todo:
        return
    phones = Phones()
    for d in todo:
        song = lyrics[d.name.split('@')[0]]
        t0 = time.time()
        hyp = phones(load_16k(d / name))
        row = {'lang': song['lang'], 'heard_sounds': len(hyp)}
        for reading, ref in references(song).items():
            row[f'err_{reading}'] = round(Levenshtein.distance(ref, hyp) / max(len(ref), 1), 3)
        errs = {k[4:]: v for k, v in row.items() if k.startswith('err_')}
        row['sung_as'] = min(errs, key=errs.get)
        own = errs.get(song['lang'])
        others = [v for k, v in errs.items() if k != song['lang']]
        row['margin'] = None if own is None or not others else round(min(others) - own, 3)
        report[d.name] = row
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
        log(f'{d.name}: {row} ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
