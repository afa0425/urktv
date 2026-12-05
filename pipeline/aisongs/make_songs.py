"""
Make AI songs with ACE-Step 1.5 (MIT) from the lyric files in pipeline/aisongs/pilot/songs.

Run it with ACE-Step's own Python (its .venv), one route per run (each route keeps one model
loaded):

  full   one finished song (text2music with lyrics)            -> <id>/full.wav (+ full.lrc)
  inst   the accompaniment alone (text2music, "[Instrumental]") -> <id>/accompaniment.wav
  lego   a vocal track sung over accompaniment.wav (base model) -> <id>/vocals.wav (+ vocals.lrc)

  vocal  the vocal alone from text (base, a cappella caption)    -> <id>/vocals.wav      (experiment)
  complete  accompaniment added to vocals.wav (base, "complete") -> <id>/accompaniment.wav (experiment)

"inst" then "lego" is the way to make a vocal stem and an accompaniment stem as two separate
generations.  Whether the lego vocal is really clean is what check_stems.py measures.  --recipe v2
(default) is the setting that measured cleanest on 2026-12-06, mainly because the LM's section tags
lose their instrument hints ("[Intro - Synth Arpeggio]" -> "[Intro]"); --recipe v1 is the old one.
See pilot/STEM_SETTINGS.md.  ("vocal" then "complete" was tried and was worse.)

usage:
  ACE\\.venv\\Scripts\\python.exe pipeline\\aisongs\\make_songs.py --ace ACE --route full \\
      --lyrics pipeline\\aisongs\\pilot\\songs --out C:\\Users\\AFA\\urktv-work\\songs\\pilot
options: --only id,id  --model NAME  --steps N  --tag NAME (writes <id>@NAME, to compare settings)
         --nan han-zh|han-unknown|han-yue|tailo|tailo-plain   how Taiwanese lyrics are fed in
         --yue han|jyutping                        how Cantonese lyrics are fed in
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

LANG = {'cmn': 'zh', 'yue': 'yue', 'eng': 'en', 'jpn': 'ja', 'kor': 'ko', 'nan': 'zh'}
TAGS = {'intro': 'Intro', 'verse': 'Verse', 'pre-chorus': 'Pre-Chorus', 'chorus': 'Chorus',
        'bridge': 'Bridge', 'outro': 'Outro'}
DEFAULT_MODEL = {'full': 'acestep-v15-turbo', 'inst': 'acestep-v15-turbo', 'lego': 'acestep-v15-base',
                 'vocal': 'acestep-v15-base', 'complete': 'acestep-v15-base'}
OUT_NAME = {'full': 'full', 'inst': 'accompaniment', 'lego': 'vocals', 'vocal': 'vocals', 'complete': 'accompaniment'}
SECTION = re.compile(r'(?i)^(intro|verse|pre-chorus|chorus|post-chorus|bridge|outro|hook|refrain|interlude|break|rap|instrumental)\b')


def log(msg: str) -> None:
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def ace_lyrics(text: str) -> str:
    """Our lowercase tags -> ACE-Step's [Verse] style."""
    def tag(m: re.Match) -> str:
        return '[' + TAGS.get(m.group(1).lower(), m.group(1).title()) + ']'
    return re.sub(r'^\[([^\]]+)\]\s*$', tag, text.strip(), flags=re.M)


def plain_ascii(text: str) -> str:
    """Tâi-lô without tone marks: o͘ and nasal ⁿ kept as oo / nn, everything else ASCII."""
    text = text.replace('o͘', 'oo').replace('ⁿ', 'nn')
    out = unicodedata.normalize('NFD', text)
    return ''.join(c for c in out if not unicodedata.combining(c))


def song_inputs(song: dict, args) -> tuple[str, str, str]:
    """(lyrics, vocal_language, caption) for this song and the chosen language mode."""
    lang, lyrics, caption = song['lang'], song['lyrics'], song['caption']
    code = LANG[lang]
    if lang == 'nan':
        if args.nan.startswith('tailo'):
            lyrics = song['romanization']
            if args.nan == 'tailo-plain':
                lyrics = plain_ascii(lyrics)
            code = 'unknown'
        else:
            code = {'han-zh': 'zh', 'han-unknown': 'unknown', 'han-yue': 'yue'}[args.nan]
    if lang == 'yue' and args.yue == 'jyutping':
        lyrics = song['romanization']
    return ace_lyrics(lyrics), code, caption


VOCAL_WORDS = re.compile(r'(?i)\b(vocals?|voice|voices|singer|sung|singing|harmon(y|ies)|choir|duet|a cappella|falsetto|vibrato|rap|rapping|belting|whisper\w*)\b')


VOCAL_PROSE = re.compile(VOCAL_WORDS.pattern.replace('singer|', 'singers?|vocalists?|'))
INSTRUMENT_WORDS = re.compile(
    r'(?i)\b(instrument\w*|guitars?|piano|keys|keyboards?|synth\w*|drums?|beats?|bass\w*|strings?|violins?|cellos?|'
    r'pads?|percussion|organ|sax\w*|trumpets?|horns?|brass|flutes?|guzheng|erhu|pipa|chimes?|bells?|arrangement|'
    r'production|groove|riffs?|solos?|band|orchestra\w*|808s?|claps?|snaps?|arpeggi\w*|drops?|loops?|samples?)\b')
SENTENCES = re.compile(r'(?<=[.!?;])\s+')
LANG_EN = {'cmn': 'Mandarin', 'yue': 'Cantonese', 'eng': 'English', 'jpn': 'Japanese', 'kor': 'Korean', 'nan': 'Taiwanese'}
VOCAL_STEM_TAGS = ['isolated lead vocal stem', 'no instruments', 'dry studio vocal']


def vocal_caption(caption: str, song: dict | None = None) -> str:
    """Only the parts of the caption that describe the singing: a lego vocal must not be told about instruments.
    Hand-written captions are tag lists (split on commas).  Captions written by the LM (make_lyrics.py) are
    prose: there whole sentences about the singing are kept, unless they also name an instrument, and the
    requested voice is the fallback."""
    if song and song.get('written_by'):
        keep = [t.strip().rstrip('.') for t in SENTENCES.split(caption.strip().strip("'\""))
                if VOCAL_PROSE.search(t) and not INSTRUMENT_WORDS.search(t)]
        head = [f'{LANG_EN.get(song.get("lang"), "")} vocals'.strip()]
        if not keep and song.get('voice'):
            keep = [song['voice']]
        return ', '.join(head + keep + VOCAL_STEM_TAGS)
    parts = [t.strip() for t in caption.split(',')]
    keep = [t for t in parts if VOCAL_WORDS.search(t)]
    return ', '.join(keep + VOCAL_STEM_TAGS)


ANY_VOICE = re.compile(VOCAL_PROSE.pattern.replace('rap|rapping|', 'rap|raps|rapp\w*|spoken|speech|monologue|narrat\w*|'
                                                   'chant\w*|ad-libs?|hum\w*|lyrics?|verses?|mc|'))


def inst_caption(caption: str, song: dict | None = None, broad: bool = False) -> str:
    """The caption without anything about singing, for the accompaniment alone.  broad: also drop sentences about
    rappers, spoken word, monologues, verses and lyrics (the old filter let "A male rapper delivers verses" through)."""
    if song and song.get('written_by'):  # LM prose: drop whole sentences about the singing
        pat = ANY_VOICE if broad else VOCAL_PROSE
        keep = [t.strip() for t in SENTENCES.split(caption.strip().strip("'\"")) if not pat.search(t)]
        return ' '.join(keep).strip(' ,') + ', instrumental, no vocals'
    out = re.sub(r'(?i)\b[^,]*\b(vocals?|voice|singer|sung|singing|harmon(y|ies)|choir|duet|a cappella)\b[^,]*,?\s*', '', caption)
    return out.strip(' ,') + ', instrumental, no vocals'


def plain_tags(lyrics: str, strict: bool = False) -> str:
    """Section tags without the instrument hints the LM writes into them: "[Intro - Synth Arpeggio]" -> "[Intro]",
    "[Instrumental Break - Synth Lead]" -> "[Interlude]", and tag lines that are not a section at all
    ("[Synth arpeggio and beat fade out]") are dropped.  A vocal stem must not be told about instruments.
    strict: also split "[Intro: Spoken Word]" at the colon and drop instrumental sections entirely."""
    out = []
    for line in lyrics.splitlines():
        m = re.match(r'^\s*\[([^\]]*)\]\s*$', line)
        if not m:
            out.append(line)
            continue
        cut = r'\s*:\s*|\s+[-\u2013]\s*|\s*\(' if strict else r'\s+[-\u2013:]\s*|\s*\('
        head = re.split(cut, m.group(1).strip())[0].strip()
        if not SECTION.match(head):
            continue
        if re.match(r'(?i)instrumental|break|interlude', head):
            if strict:  # no instrumental sections at all: nothing in the lyrics speaks of instruments
                continue
            head = 'Interlude'
        out.append(f'[{head}]')
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).strip()


def fixed_vocal_caption(song: dict) -> str:
    """A short fixed tag caption for a vocal stem: only the kind of voice, nothing from the song caption."""
    voice = (song.get('voice') or '').lower()
    if 'duet' in voice:
        who = 'male and female duet vocals'
    else:
        who = f"solo {'female' if 'female' in voice else 'male'} vocal"
    return f'{who}, a cappella, dry, no instruments'


# Stem settings.  v1 = what the factory used until 2026-12-06 (1 of 12 test songs clean on the first take);
# v2 = the winner of the 12-song comparison in pipeline/aisongs/pilot/STEM_SETTINGS.md.
RECIPES = {
    'v1': dict(lego_caption='vocal', lego_instr='lower', chunk_mask='auto', lyric_tags='keep', inst_caption='derived'),
    'v2': dict(lego_caption='fixed', lego_instr='upper', chunk_mask='explicit', lyric_tags='plain', inst_caption='derived'),
}

STRICT_INST_TAGS = 'pure instrumental, no vocals, no singing, no humming, no choir, no vocal chops'


def seed_of(song_id: str, route: str, take: int) -> int:
    h = hashlib.sha256(f'{song_id}|{route}|{take}'.encode()).digest()
    return int.from_bytes(h[:4], 'big') % 2_000_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ace', required=True, type=Path, help='ACE-Step-1.5 checkout')
    ap.add_argument('--route', required=True, choices=['full', 'inst', 'lego', 'vocal', 'complete'])
    ap.add_argument('--lyrics', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--only', default='')
    ap.add_argument('--model', default='')
    ap.add_argument('--steps', type=int, default=0)
    ap.add_argument('--guidance', type=float, default=7.0)
    ap.add_argument('--tag', default='')
    ap.add_argument('--take', type=int, default=0, help='another take = another seed')
    ap.add_argument('--nan', default='han-zh', choices=['han-zh', 'han-unknown', 'han-yue', 'tailo', 'tailo-plain'])
    ap.add_argument('--yue', default='han', choices=['han', 'jyutping'])
    ap.add_argument('--no-lm', action='store_true', help='skip the planner LM (DiT alone)')
    ap.add_argument('--lm', default='acestep-5Hz-lm-1.7B')
    ap.add_argument('--src-tag', default='', help='lego: take accompaniment.wav from <id>@SRC_TAG')
    ap.add_argument('--recipe', default='v2', choices=sorted(RECIPES),
                    help='stem settings: v2 (default, measured 2026-12-06) or v1 (the settings before that); '
                         'the five options below override single parts of it')
    ap.add_argument('--lego-caption', default=None, choices=['vocal', 'full', 'fixed'],
                    help="lego: the singing parts of the song caption, the whole caption, or a short fixed tag caption")
    ap.add_argument('--lego-instr', default=None, choices=['lower', 'upper'],
                    help="lego instruction: 'vocals' (old) or 'VOCALS' as ACE-Step's own generate_instruction() writes it")
    ap.add_argument('--chunk-mask', default=None, choices=['auto', 'explicit'],
                    help="lego/complete: ACE-Step's chunk_mask_mode (auto = 2.0 'model decides', explicit = 0/1 mask)")
    ap.add_argument('--lyric-tags', default=None, choices=['keep', 'plain', 'strict'],
                    help="lego/vocal: keep the LM's section tags, strip instrument hints from them, or (strict) also drop instrumental sections")
    ap.add_argument('--inst-caption', default=None, choices=['derived', 'strict'],
                    help="inst: the caption without singing (old) or that plus explicit 'no vocals' tags")
    ap.add_argument('--shift', type=float, default=0.0, help='0 = 3.0 for turbo, 1.0 otherwise')
    ap.add_argument('--cfg-start', type=float, default=0.0)
    ap.add_argument('--cfg-end', type=float, default=1.0)
    ap.add_argument('--adg', action='store_true', help='base models: Adaptive Dual Guidance instead of APG')
    ap.add_argument('--caption-prefix', default='', help='text put in front of every caption (full and lego)')
    ap.add_argument('--offload', action='store_true', help='XL models on 16 GB: keep idle parts on the CPU')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    for k, v in RECIPES[args.recipe].items():
        if getattr(args, k) is None:
            setattr(args, k, v)

    ace = args.ace.resolve()
    os.environ.setdefault('ACESTEP_PROJECT_ROOT', str(ace))
    os.chdir(ace)
    sys.path.insert(0, str(ace))
    import soundfile as sf
    import torch
    from acestep.handler import AceStepHandler
    from acestep.inference import GenerationConfig, GenerationParams, generate_music
    from acestep.llm_inference import LLMHandler

    model = args.model or DEFAULT_MODEL[args.route]
    turbo = 'turbo' in model
    steps = args.steps or (8 if turbo else 50)
    songs = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(args.lyrics.glob('*.json'))]
    if args.only:
        keep = set(args.only.split(','))
        songs = [s for s in songs if s['id'] in keep]
    suffix = f'@{args.tag}' if args.tag else ''
    name = OUT_NAME[args.route]
    todo = [s for s in songs if args.force or not (args.out / (s['id'] + suffix) / f'{name}.wav').exists()]
    log(f'{args.route}: {len(todo)} of {len(songs)} songs to make with {model}, {steps} steps')
    if not todo:
        return

    dit = AceStepHandler()
    t0 = time.time()
    msg, ok = dit.initialize_service(project_root=str(ace), config_path=model, device='cuda',
                                     use_flash_attention=False, compile_model=False,
                                     offload_to_cpu=args.offload, offload_dit_to_cpu=False, quantization=None)
    if not ok:
        sys.exit(f'DiT init failed: {msg}')
    log(f'DiT {model} loaded in {time.time() - t0:.0f} s')

    llm = None
    if args.route in ('full', 'inst') and not args.no_lm:
        llm = LLMHandler()
        t0 = time.time()
        for backend in ('vllm', 'pt'):
            msg, ok = llm.initialize(checkpoint_dir=str(ace / 'checkpoints'), lm_model_path=args.lm,
                                     backend=backend, device='cuda', offload_to_cpu=False)
            if ok:
                log(f'LM {args.lm} ({backend}) loaded in {time.time() - t0:.0f} s')
                break
            log(f'LM backend {backend} failed: {msg}')
        else:
            sys.exit('LM init failed')

    for n, song in enumerate(todo, 1):
        out = args.out / (song['id'] + suffix)
        out.mkdir(parents=True, exist_ok=True)
        lyrics, code, caption = song_inputs(song, args)
        caption = args.caption_prefix + caption
        seed = seed_of(song['id'], args.route, args.take)
        common = dict(bpm=int(song['bpm']), keyscale=song['key'], timesignature='4',
                      inference_steps=steps, guidance_scale=args.guidance,
                      shift=args.shift or (3.0 if turbo else 1.0), seed=seed,
                      cfg_interval_start=args.cfg_start, cfg_interval_end=args.cfg_end, use_adg=args.adg,
                      use_cot_metas=False, use_cot_caption=False, use_cot_language=False)
        if args.route == 'full':
            params = GenerationParams(task_type='text2music', caption=caption, lyrics=lyrics,
                                      vocal_language=code, duration=float(song['duration']),
                                      thinking=llm is not None, **common)
        elif args.route == 'inst':
            cap = inst_caption(caption, song, broad=args.inst_caption == 'strict')
            if args.inst_caption == 'strict':
                cap = cap.removesuffix(', instrumental, no vocals') + ', ' + STRICT_INST_TAGS
            params = GenerationParams(task_type='text2music', caption=cap,
                                      lyrics='[Instrumental]', vocal_language='unknown',
                                      duration=float(song['duration']), thinking=llm is not None, **common)
        elif args.route == 'vocal':  # the vocal alone, from text (reverse order: accompaniment comes after)
            params = GenerationParams(task_type='text2music', caption=fixed_vocal_caption(song),
                                      lyrics=(plain_tags(lyrics, args.lyric_tags == 'strict') if args.lyric_tags != 'keep' else lyrics),
                                      vocal_language=code, duration=float(song['duration']), thinking=False, **common)
        else:
            src_name = 'vocals.wav' if args.route == 'complete' else 'accompaniment.wav'
            src_dir = args.out / (song['id'] + (f'@{args.src_tag}' if args.src_tag else ''))
            src = src_dir / src_name
            if not src.exists():
                log(f'{song["id"]}: no {src}, skipped')
                continue
            if args.route == 'complete':
                params = GenerationParams(task_type='complete', src_audio=str(src),
                                          instruction='Complete the input track with DRUMS | BASS | KEYBOARD | GUITAR | SYNTH:',
                                          caption=inst_caption(caption, song), lyrics='[Instrumental]',
                                          vocal_language='unknown', duration=float(song['duration']),
                                          chunk_mask_mode=args.chunk_mask, thinking=False, **common)
            else:
                cap = {'full': caption, 'fixed': fixed_vocal_caption(song)}.get(args.lego_caption) \
                    or vocal_caption(caption, song)
                track = 'VOCALS' if args.lego_instr == 'upper' else 'vocals'
                params = GenerationParams(task_type='lego', src_audio=str(src),
                                          instruction=f'Generate the {track} track based on the audio context:',
                                          caption=cap, lyrics=(plain_tags(lyrics, args.lyric_tags == 'strict') if args.lyric_tags != 'keep' else lyrics),
                                          vocal_language=code, chunk_mask_mode=args.chunk_mask,
                                          repainting_start=0.0, repainting_end=-1, thinking=False, **common)
        config = GenerationConfig(batch_size=1, use_random_seed=False, seeds=[seed], audio_format='wav')
        t0 = time.time()
        try:
            result = generate_music(dit, llm, params, config, save_dir=None)
        except Exception as e:  # keep the batch going; the failure is recorded
            log(f'{song["id"]}: FAILED {type(e).__name__}: {e}')
            (out / f'{name}.error.txt').write_text(repr(e), encoding='utf-8')
            continue
        if not result.success or not result.audios:
            log(f'{song["id"]}: FAILED {result.error}')
            (out / f'{name}.error.txt').write_text(str(result.error), encoding='utf-8')
            continue
        audio = result.audios[0]
        wav = audio['tensor'].detach().cpu().float().numpy().T
        sr = int(audio['sample_rate'])
        sf.write(str(out / f'{name}.wav'), wav, sr, subtype='PCM_24')
        if args.route in ('lego', 'complete') and src_dir != out:  # keep the pair together so check_stems finds both
            import shutil
            shutil.copyfile(src, out / src_name)
        took = time.time() - t0
        meta = {'id': song['id'], 'route': args.route, 'model': model, 'steps': steps, 'seed': seed,
                'vocal_language': code, 'nan_mode': args.nan if song['lang'] == 'nan' else None,
                'yue_mode': args.yue if song['lang'] == 'yue' else None,
                'lm': None if llm is None else args.lm, 'caption': params.caption,
                'instruction': params.instruction, 'guidance': args.guidance, 'shift': params.shift,
                'chunk_mask': params.chunk_mask_mode, 'recipe': args.recipe, 'lyric_tags': args.lyric_tags,
                'inst_caption_mode': args.inst_caption, 'cfg_interval': [args.cfg_start, args.cfg_end],
                'lyrics_fed': params.lyrics, 'seconds': round(len(wav) / sr, 2),
                'made_in_seconds': round(took, 1), 'sample_rate': sr}

        # Lyric timing from the model's own cross-attention (per tokenizer token and per line).
        if args.route not in ('inst', 'complete'):
            try:
                x = result.extra_outputs
                lrc = dit.get_lyric_timestamp(
                    pred_latent=x['pred_latents'][0:1], encoder_hidden_states=x['encoder_hidden_states'][0:1],
                    encoder_attention_mask=x['encoder_attention_mask'][0:1], context_latents=x['context_latents'][0:1],
                    lyric_token_ids=x['lyric_token_idss'][0:1], total_duration_seconds=len(wav) / sr,
                    vocal_language=code, inference_steps=steps, seed=42)
                if lrc.get('success'):
                    (out / f'{name}.lrc').write_text(lrc.get('lrc_text', ''), encoding='utf-8')
                    (out / f'{name}.timing.json').write_text(json.dumps(
                        {'tokens': lrc.get('token_timestamps'), 'lines': lrc.get('sentence_timestamps')},
                        ensure_ascii=False, default=lambda o: getattr(o, '__dict__', str(o))), encoding='utf-8')
                else:
                    meta['timing_error'] = str(lrc.get('error'))
            except Exception as e:
                meta['timing_error'] = f'{type(e).__name__}: {e}'
        (out / f'{name}.meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
        vram = torch.cuda.max_memory_allocated() / 2**30
        log(f'{n}/{len(todo)} {song["id"]}{suffix} {name}: {meta["seconds"]:.0f} s of audio in {took:.0f} s, peak VRAM {vram:.1f} GB'
            + (f', timing: {meta["timing_error"]}' if 'timing_error' in meta else ''))


if __name__ == '__main__':
    main()
