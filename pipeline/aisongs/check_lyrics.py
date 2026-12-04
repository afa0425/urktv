"""
Did the AI singer sing the lyrics we gave it, in the language we asked for?

For every song folder (written by make_songs.py) the vocal is transcribed by Qwen3-ASR-1.7B
(Apache-2.0) and compared with the intended lyrics.  The lyrics are never shown to the ASR.

  --track full     full.wav is a finished mix: the vocal is first pulled out with Mel-Band
                   RoFormer (kept as full.sepvocals.wav, for checking only, not a training stem)
  --track vocals   vocals.wav is already a vocal stem

Per song:
  heard_language   what the ASR thinks the language is when not told (Chinese / Cantonese / ...)
  cer / wer        character (zh, yue, ja, ko) or word (en) error rate against the lyrics
  syl_err          error rate on syllables without tones: pinyin (Mandarin), Jyutping (Cantonese),
                   kana (Japanese); tolerant of the ASR writing a homophone
  whisper_lang     Whisper large-v3's language guess averaged over 30 s windows of the vocal, with
                   p_zh (Mandarin) and p_yue (Cantonese).  The ASR text cannot tell the two apart
                   (it writes the same characters either way); this can.
  tailo_err        Taiwanese only: the vocal written down as Tâi-lô by Breeze-ASR-26 + the gua-hang
                   adapter (Apache-2.0), compared with our Tâi-lô, syllables without tones.  The
                   adapter was measured at about 21% on read speech; singing in Mandarin gives far more.

usage:
  python pipeline/aisongs/check_lyrics.py --songs C:/Users/AFA/urktv-work/songs/pilot \
      --lyrics pipeline/aisongs/pilot/songs --track full --out pipeline/aisongs/pilot/lyrics_full.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

ASR_LANG = {'cmn': 'Chinese', 'yue': 'Cantonese', 'eng': 'English', 'jpn': 'Japanese', 'kor': 'Korean',
            'nan': 'Chinese'}
SEP_MODEL = 'vocals_mel_band_roformer.ckpt'
TAG = re.compile(r'^\[[^\]]*\]\s*$', re.M)


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def strip_tags(text: str) -> str:
    return TAG.sub('', text)


def han(text: str) -> list[str]:
    """CJK ideographs only, simplified, one per item."""
    from opencc import OpenCC

    global _cc
    try:
        _cc
    except NameError:
        _cc = OpenCC('t2s')
    return [c for c in _cc.convert(text) if '\u3400' <= c <= '\u9fff' or '\U00020000' <= c <= '\U0002ebef']


def hangul(text: str) -> list[str]:
    return [c for c in text if '\uac00' <= c <= '\ud7a3']


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace('’', "'"))


def pinyin(chars: list[str]) -> list[str]:
    from pypinyin import lazy_pinyin

    return lazy_pinyin(''.join(chars), errors='ignore')


def jyutping_of_text(text: str, tones: bool) -> list[str]:
    import pycantonese

    from opencc import OpenCC

    global _hk
    try:
        _hk
    except NameError:
        _hk = OpenCC('s2hk')
    out = []
    for _, jp in pycantonese.characters_to_jyutping(''.join(han_keep_trad(_hk.convert(text)))):
        if jp:
            out += re.findall(r'[a-z]+[1-6]', jp)
    return out if tones else [s[:-1] for s in out]


def han_keep_trad(text: str) -> list[str]:
    return [c for c in text if '\u3400' <= c <= '\u9fff' or '\U00020000' <= c <= '\U0002ebef']


def jyutping_of_roman(roman: str, tones: bool) -> list[str]:
    syl = re.findall(r'[a-z]+[1-6]', strip_tags(roman).lower())
    return syl if tones else [s[:-1] for s in syl]


def kana(text: str) -> list[str]:
    """Japanese text -> katakana reading, one character per item."""
    import fugashi

    global _tagger
    try:
        _tagger
    except NameError:
        _tagger = fugashi.Tagger()
    out = []
    for w in _tagger(text):
        k = getattr(w.feature, 'kana', None) or getattr(w.feature, 'pron', None) or w.surface
        out += [c for c in unicodedata.normalize('NFKC', k) if '\u30a1' <= c <= '\u30fa' or '\u3041' <= c <= '\u3096']
    return [chr(ord(c) + 0x60) if '\u3041' <= c <= '\u3096' else c for c in out]


def err(ref: list[str], hyp: list[str]) -> float | None:
    from rapidfuzz.distance import Levenshtein

    if not ref:
        return None
    return round(Levenshtein.distance(ref, hyp) / len(ref), 3)


def load_16k(path: Path) -> np.ndarray:
    import librosa

    y, sr = sf.read(str(path), dtype='float32', always_2d=True)
    y = y.mean(axis=1)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type='soxr_hq')
    peak = float(np.abs(y).max())
    return (y / peak * 0.9).astype(np.float32) if peak > 0 else y


def separate_vocals(todo: list[Path], model_dir: Path) -> None:
    """full.wav -> full.sepvocals.wav for every folder that lacks it."""
    todo = [d for d in todo if not (d / 'full.sepvocals.wav').exists()]
    if not todo:
        return
    from audio_separator.separator import Separator

    tmp = Path(tempfile.mkdtemp(prefix='sepv_'))
    try:
        sep = Separator(model_file_dir=str(model_dir), output_dir=str(tmp), output_format='WAV')
        sep.load_model(model_filename=SEP_MODEL)
        for d in todo:
            for f in sep.separate(str(d / 'full.wav')):
                p = tmp / Path(f).name
                if '(vocals)' in p.name.lower():
                    shutil.move(str(p), d / 'full.sepvocals.wav')
                else:
                    p.unlink(missing_ok=True)
            log(f'{d.name}: vocal pulled out of the mix')
        del sep
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    import torch

    torch.cuda.empty_cache()


def tailo_syllables(text: str) -> list[str]:
    """Tâi-lô with tone marks or tone numbers -> syllables without tones."""
    text = strip_tags(text).lower().replace('o͘', 'oo').replace('ⁿ', 'nn')
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if not unicodedata.combining(c))
    return re.findall(r'[a-z]+', re.sub(r'[0-9]', '', text))


def windows(y: np.ndarray, seconds: int = 30, floor_db: float = -45.0) -> list[np.ndarray]:
    """Consecutive windows of a 16 kHz signal, skipping the ones that are (nearly) silent."""
    n = seconds * 16000
    out = []
    for i in range(0, len(y), n):
        w = y[i:i + n]
        if len(w) > 16000 and 10 * np.log10(float(np.mean(w ** 2)) + 1e-12) > floor_db:
            out.append(w)
    return out


class WhisperLID:
    def __init__(self, name: str = 'openai/whisper-large-v3'):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.torch = torch
        self.proc = WhisperProcessor.from_pretrained(name)
        self.model = WhisperForConditionalGeneration.from_pretrained(name, dtype=torch.float16).to('cuda').eval()
        tok = self.proc.tokenizer
        self.langs = {code: tok.convert_tokens_to_ids(f'<|{code}|>') for code in ('zh', 'yue', 'en', 'ja', 'ko')}
        self.all_ids = [i for t, i in tok.get_added_vocab().items() if re.fullmatch(r'<\|[a-z]{2,3}\|>', t)]
        self.sot = tok.convert_tokens_to_ids('<|startoftranscript|>')

    def __call__(self, y: np.ndarray) -> dict:
        torch = self.torch
        ws = windows(y)
        if not ws:
            return {}
        x = self.proc.feature_extractor(ws, sampling_rate=16000, return_tensors='pt').input_features
        x = x.to('cuda', dtype=torch.float16)
        with torch.inference_mode():
            dec = torch.full((len(ws), 1), self.sot, device='cuda')
            logits = self.model(input_features=x, decoder_input_ids=dec).logits[:, 0].float()
        mask = torch.full_like(logits, float('-inf'))
        mask[:, self.all_ids] = 0
        p = torch.softmax(logits + mask, dim=-1).mean(0)
        probs = {k: round(float(p[i]), 3) for k, i in self.langs.items()}
        return {'whisper_lang': max(probs, key=probs.get), **{f'p_{k}': v for k, v in probs.items()}}


class Taigi:
    """Breeze-ASR-26 + the gua-hang LoRA adapter: Taiwanese speech -> numeric Tâi-lô."""
    BASE, REV, ADAPTER = 'MediaTek-Research/Breeze-ASR-26', '7b992682e7f5ceedd0a41ebec240f01ba469d19e', 'Ryanjelly/gua-hang-taigi-asr'

    def __init__(self):
        import torch
        from peft import PeftModel
        from transformers import WhisperFeatureExtractor, WhisperForConditionalGeneration, WhisperTokenizer

        self.torch = torch
        m = WhisperForConditionalGeneration.from_pretrained(self.BASE, dtype=torch.bfloat16, attn_implementation='sdpa',
                                                            revision=self.REV)
        m.config.forced_decoder_ids = None
        m.generation_config.forced_decoder_ids = None
        self.model = PeftModel.from_pretrained(m, self.ADAPTER).merge_and_unload().to('cuda').eval()
        self.tok = WhisperTokenizer.from_pretrained(self.BASE, revision=self.REV)
        self.fe = WhisperFeatureExtractor.from_pretrained(self.BASE, revision=self.REV)

    def __call__(self, y: np.ndarray) -> str:
        torch = self.torch
        ws = windows(y, seconds=15)
        if not ws:
            return ''
        x = self.fe(ws, sampling_rate=16000, return_tensors='pt', padding='max_length').input_features
        x = x.to('cuda', dtype=torch.bfloat16)
        with torch.inference_mode():
            g = self.model.generate(input_features=x, language='zh', task='transcribe', return_timestamps=False,
                                    num_beams=1, do_sample=False, max_new_tokens=160)
        return ' '.join(self.tok.decode(s, skip_special_tokens=True).strip() for s in g)


def score(song: dict, heard: dict[str, str]) -> dict:
    lang = song['lang']
    ref_text = strip_tags(song['lyrics'])
    hyp = heard['forced']
    row: dict = {}
    if lang in ('cmn', 'yue', 'nan'):
        ref, h = han(ref_text), han(hyp)
        row['cer'] = err(ref, h)
        if lang == 'cmn':
            row['syl_err'] = err(pinyin(ref), pinyin(h))
        if lang == 'yue':
            row['syl_err'] = err(jyutping_of_roman(song['romanization'], False), jyutping_of_text(hyp, False))
            row['syl_tone_err'] = err(jyutping_of_roman(song['romanization'], True), jyutping_of_text(hyp, True))
    elif lang == 'eng':
        row['wer'] = err(words(ref_text), words(hyp))
    elif lang == 'jpn':
        row['cer'] = err([c for c in ref_text if not c.isspace()], [c for c in hyp if not c.isspace() and c not in '、。！？'])
        row['syl_err'] = err(kana(ref_text), kana(hyp))
    elif lang == 'kor':
        row['cer'] = err(hangul(ref_text), hangul(hyp))
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--songs', required=True, type=Path)
    ap.add_argument('--lyrics', required=True, type=Path)
    ap.add_argument('--track', required=True, choices=['full', 'vocals'])
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--model-dir', type=Path, default=Path('C:/Users/AFA/urktv-work/models/sep'))
    ap.add_argument('--asr', default='Qwen/Qwen3-ASR-1.7B')
    ap.add_argument('--only', default='', help='comma-separated folder names')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    lyrics = {p.stem: json.loads(p.read_text(encoding='utf-8')) for p in args.lyrics.glob('*.json')}
    dirs = sorted(d for d in args.songs.iterdir() if d.is_dir() and (d / f'{args.track}.wav').exists()
                  and d.name.split('@')[0] in lyrics)
    if args.only:
        keep = set(args.only.split(','))
        dirs = [d for d in dirs if d.name in keep]
    report = json.loads(args.out.read_text(encoding='utf-8')) if args.out.exists() else {}
    todo = [d for d in dirs if args.force or d.name not in report]
    log(f'{len(todo)} of {len(dirs)} songs to check ({args.track})')
    if not todo:
        return
    if args.track == 'full':
        separate_vocals(todo, args.model_dir)

    import torch
    from qwen_asr import Qwen3ASRModel

    def save() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')

    def vocal(d: Path) -> np.ndarray:
        return load_16k(d / ('full.sepvocals.wav' if args.track == 'full' else 'vocals.wav'))

    asr = Qwen3ASRModel.from_pretrained(args.asr, dtype=torch.bfloat16, device_map='cuda:0',
                                        max_inference_batch_size=8, max_new_tokens=1024)
    for n, d in enumerate(todo, 1):
        song = lyrics[d.name.split('@')[0]]
        audio = (vocal(d), 16000)
        t0 = time.time()
        free = asr.transcribe(audio=audio, language=None)[0]
        forced = asr.transcribe(audio=audio, language=ASR_LANG[song['lang']])[0]
        heard = {'free': free.text, 'forced': forced.text}
        report[d.name] = {'lang': song['lang'], 'heard_language': free.language, **score(song, heard), 'heard': heard}
        save()
        log(f'asr {n}/{len(todo)} {d.name}: {free.language} {score(song, heard)} ({time.time() - t0:.0f} s)')
    del asr
    torch.cuda.empty_cache()

    lid = WhisperLID()
    for d in todo:
        report[d.name].update(lid(vocal(d)))
        save()
        log(f'lid {d.name}: ' + str({k: v for k, v in report[d.name].items() if k.startswith(('whisper', 'p_'))}))
    del lid
    torch.cuda.empty_cache()

    taigi_todo = [d for d in todo if lyrics[d.name.split('@')[0]]['lang'] == 'nan']
    if taigi_todo:
        taigi = Taigi()
        for d in taigi_todo:
            song = lyrics[d.name.split('@')[0]]
            hyp = taigi(vocal(d))
            report[d.name]['heard']['tailo'] = hyp
            report[d.name]['tailo_err'] = err(tailo_syllables(song['romanization']), tailo_syllables(hyp))
            save()
            log(f'taigi {d.name}: tailo_err {report[d.name]["tailo_err"]}')


if __name__ == '__main__':
    main()
