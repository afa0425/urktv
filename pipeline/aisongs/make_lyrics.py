"""
Write many original song lyrics with ACE-Step 1.5's own planner LM (MIT), for mass generation
of training songs.  One JSON per song, in the same shape as pipeline/aisongs/pilot/songs, so
make_songs.py takes the folder as it is.

The LM gets a one-line request built from styles.json (era x genre x voice) and a topic, and
answers with a caption, lyrics, tempo, key and length.  Songs whose lyrics are too short, too
repetitive or not in the wanted script are thrown away and asked again with another seed.
Only styles are named: no real singers, no real song titles.

Run it with ACE-Step's own Python, alone on the GPU:
  ACE\\.venv\\Scripts\\python.exe pipeline\\aisongs\\make_lyrics.py --ace ACE --lang cmn --n 500 \\
      --prefix cmnA --out C:\\Users\\AFA\\urktv-work\\lyrics\\cmnA
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
LANGS = {  # our code -> (name in styles.json, name in the request, ACE-Step language code)
    'cmn': ('國語', 'Mandarin Chinese', 'zh'),
    'yue': ('粵語', 'Cantonese', 'yue'),
    'eng': ('英文', 'English', 'en'),
    'jpn': ('日文', 'Japanese', 'ja'),
    'kor': ('韓文', 'Korean', 'ko'),
}
GENRES_EN = {'抒情': 'ballad', '流行': 'pop', '搖滾': 'rock', '民謠': 'folk', '嘻哈': 'hip-hop', '中國風': 'Chinese-style pop',
             '電音': 'electronic dance pop', '城市流行': 'city pop', '獨立樂團': 'indie band', '粵語抒情': 'ballad',
             '粵語流行': 'pop', '粵語搖滾': 'rock', '粵語舞曲': 'dance pop', '動畫歌': 'anime theme song', '演歌': 'enka'}
VOICES_EN = ['male vocal', 'female vocal', 'male vocal, low warm voice', 'female vocal, bright high voice',
             'male vocal, breathy soft voice', 'female vocal, breathy soft voice', 'male vocal, raspy voice',
             'female vocal, powerful belting', 'male vocal, clear tenor', 'female vocal, sweet light voice',
             'male and female duet', 'female vocal with backing harmonies', 'male vocal with backing harmonies']
TOPICS = [
    'first love at school', 'a breakup on a rainy night', 'missing home while working in a big city', "a mother's cooking",
    'an old friend moving abroad', 'the last train home', 'summer by the sea', 'a typhoon day off', 'graduation day',
    'working overtime and still dreaming', 'a night market date', 'a long-distance relationship', 'growing old together',
    'a letter never sent', 'starting over after failure', 'a road trip with friends', 'the first snow', 'a cat waiting at home',
    'grandfather and his bicycle', 'a wedding day', 'unrequited love for a classmate', 'a rooftop under the stars',
    'saying sorry too late', 'chasing a dream on a small stage', 'the smell of rain on the street', 'an old photograph',
    'a coffee shop on a quiet afternoon', 'running a marathon', 'the moon over the old house', 'dancing all night',
    'a city that never sleeps', 'leaving a small town', 'being brave and confessing love', 'a lonely birthday',
    'spring flowers and a new start', 'a father who says little', 'friendship that lasted twenty years', 'a windy harbour',
    'forgiving yourself', 'the night before an exam', 'a scooter ride for two', 'a phone call at midnight',
    'the sunrise after a hard night', 'waiting at the bus stop', 'lanterns at a festival', 'an umbrella for two',
    'homesick during the new year', 'a song for a newborn child', 'walking the dog at dusk', 'being young and free',
    'a goodbye at the airport', 'tea with grandmother', 'healing after heartbreak', 'a secret crush at work',
    'mountains and morning fog', 'a promise under a tree', 'dancing alone in the kitchen', 'a memory of a summer festival',
    'fireworks over the river', 'the courage to say no', 'a quiet thank-you to a teacher', 'autumn leaves and letting go',
]
HAN = re.compile(r'[\u3400-\u9fff]')
KANA = re.compile(r'[\u3040-\u30ff]')
HANGUL = re.compile(r'[\uac00-\ud7af]')
LATIN = re.compile(r'[A-Za-z]')


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def sung_lines(lyrics: str) -> list[str]:
    return [ln.strip() for ln in lyrics.splitlines() if ln.strip() and not re.fullmatch(r'\[.*\]', ln.strip())]


def tidy(lang: str, lyrics: str) -> str:
    """Chinese lyrics: sung lines with Latin letters or digits are dropped (the alignment model only
    spells Chinese characters), up to a quarter of the song; more than that and the draft fails below."""
    if lang not in ('cmn', 'yue'):
        return lyrics.strip()
    lines = lyrics.strip().splitlines()
    bad = [k for k, ln in enumerate(lines) if not re.fullmatch(r'\s*\[.*\]\s*', ln) and re.search(r'[A-Za-z0-9]', ln)]
    if len(bad) > len(sung_lines(lyrics)) // 4:
        return lyrics.strip()
    return '\n'.join(ln for k, ln in enumerate(lines) if k not in set(bad))


def problem(lang: str, lyrics: str) -> str | None:
    """Why these lyrics cannot be used, or None."""
    lines = sung_lines(lyrics)
    text = ''.join(lines)
    han, kana, hangul, latin = (len(r.findall(text)) for r in (HAN, KANA, HANGUL, LATIN))
    letters = han + kana + hangul + latin
    if len(lines) < 10 or len(set(lines)) < 6:
        return f'too few lines ({len(lines)}, {len(set(lines))} different)'
    if lang in ('cmn', 'yue'):
        if han < 80:
            return f'too short ({han} characters)'
        if han < 0.95 * letters:
            return 'not all in Chinese characters'
    elif lang == 'jpn':
        if kana < 40 or latin > 0.2 * letters or hangul:
            return 'not Japanese enough'
    elif lang == 'kor':
        if hangul < 80 or latin > 0.2 * letters or kana:
            return 'not Korean enough'
    elif lang == 'eng':
        if len(text.split()) < 60 or latin < 0.98 * letters:
            return 'not English enough'
    if max(len(ln) for ln in lines) > (40 if lang in ('cmn', 'yue', 'jpn', 'kor') else 120):
        return 'a line is too long to be sung in one breath'
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ace', required=True, type=Path)
    ap.add_argument('--lang', required=True, choices=sorted(LANGS))
    ap.add_argument('--n', required=True, type=int)
    ap.add_argument('--prefix', required=True, help='song ids are PREFIX-00001 ...')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--lm', default='acestep-5Hz-lm-1.7B')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tries', type=int, default=4)
    ap.add_argument('--retry-gave-up', action='store_true',
                    help='also retry ids given up on before (listed in OUT/PREFIX.gave-up.txt); off by default, '
                         'since every factory top-up used to spend minutes on each of those gaps again')
    args = ap.parse_args()

    styles = json.loads((HERE / 'styles.json').read_text(encoding='utf-8'))
    zh_name, en_name, code = LANGS[args.lang]
    genres, eras = styles['genres'][zh_name], styles['eras']
    args.out.mkdir(parents=True, exist_ok=True)
    gave_up_file = args.out / f'{args.prefix}.gave-up.txt'
    gave_up = set() if args.retry_gave_up or not gave_up_file.exists() else set(gave_up_file.read_text(encoding='utf-8').split())
    todo = [k for k in range(1, args.n + 1)
            if not (args.out / f'{args.prefix}-{k:05d}.json').exists() and f'{args.prefix}-{k:05d}' not in gave_up]
    log(f'{len(todo)} of {args.n} lyrics to write in {en_name} with {args.lm} ({len(gave_up)} given up before, skipped)')
    if not todo:
        return

    ace = args.ace.resolve()
    os.environ.setdefault('ACESTEP_PROJECT_ROOT', str(ace))
    os.chdir(ace)
    sys.path.insert(0, str(ace))
    import torch
    from acestep.inference import create_sample
    from acestep.llm_inference import LLMHandler

    llm = LLMHandler()
    for backend in ('vllm', 'pt'):
        msg, ok = llm.initialize(checkpoint_dir=str(ace / 'checkpoints'), lm_model_path=args.lm,
                                 backend=backend, device='cuda', offload_to_cpu=False)
        if ok:
            log(f'LM {args.lm} ({backend}) loaded')
            break
        log(f'LM backend {backend} failed: {msg}')
    else:
        sys.exit('LM init failed')

    made = thrown = 0
    for k in todo:
        song_id = f'{args.prefix}-{k:05d}'
        rng = random.Random(f'{args.seed}|{song_id}')
        era, genre, voice, topic = rng.choice(eras), rng.choice(genres), rng.choice(VOICES_EN), rng.choice(TOPICS)
        query = f'a {era} {en_name} {GENRES_EN.get(genre, genre)} song about {topic}, {voice}, lyrics in {en_name} only'
        t0, why = time.time(), ''
        for attempt in range(args.tries):
            seed = rng.randrange(2**31)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            r = create_sample(llm, query, instrumental=False, vocal_language=code, temperature=0.9)
            if not r.success:
                why = f'LM error: {r.error}'
                continue
            r.lyrics = tidy(args.lang, r.lyrics)
            why = problem(args.lang, r.lyrics) or ''
            if not why:
                break
            thrown += 1
        else:
            log(f'{song_id}: gave up after {args.tries} tries ({why})')
            with open(gave_up_file, 'a', encoding='utf-8') as f:
                f.write(song_id + '\n')
            continue
        lines = sung_lines(r.lyrics)
        bpm = r.bpm if r.bpm and 50 <= r.bpm <= 200 else rng.choice([72, 84, 96, 108, 120, 132])
        duration = int(min(200, max(90, r.duration or 150)))
        song = {'id': song_id, 'lang': args.lang, 'language': zh_name, 'era': era, 'genre': genre, 'voice': voice,
                'mv_like': [], 'title': '', 'caption': r.caption, 'bpm': int(bpm), 'key': r.keyscale or 'C major',
                'duration': duration, 'lyrics': r.lyrics.strip(), 'romanization': '',
                'notes': query, 'written_by': args.lm, 'seed': seed}
        (args.out / f'{song_id}.json').write_text(json.dumps(song, ensure_ascii=False, indent=1), encoding='utf-8')
        made += 1
        log(f'{made}/{len(todo)} {song_id}: {len(lines)} lines, {duration} s, {bpm} bpm, try {attempt + 1}, {time.time() - t0:.0f} s')
    log(f'wrote {made} lyrics, threw away {thrown} drafts')


if __name__ == '__main__':
    main()
