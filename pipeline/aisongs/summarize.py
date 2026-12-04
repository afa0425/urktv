"""
One table from the check reports (stems.json, lyrics_*.json, reading_*.json), grouped by
language and by the setting tag after "@" in the folder name.

usage: python pipeline/aisongs/summarize.py REPORT_DIR [--tags tag,tag] [--json OUT]
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def load(d: Path, name: str) -> dict:
    p = d / name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}


def med(xs: list) -> str:
    xs = [x for x in xs if x is not None]
    return '-' if not xs else f'{st.median(xs):.2f}'


def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    ap = argparse.ArgumentParser()
    ap.add_argument('dir', type=Path)
    ap.add_argument('--tags', default='')
    ap.add_argument('--json', type=Path)
    args = ap.parse_args()
    only = set(args.tags.split(',')) if args.tags else None
    out: dict = {}

    for track in ('full', 'vocals'):
        lyr, rd = load(args.dir, f'lyrics_{track}.json'), load(args.dir, f'reading_{track}.json')
        groups: dict = defaultdict(list)
        for name, row in lyr.items():
            sid, _, tag = name.partition('@')
            if only is None or tag in only:
                groups[(row['lang'], tag)].append((name, row, rd.get(name, {})))
        if not groups:
            continue
        print(f'\n== {track}: what was sung (median per group; error rates, lower is better) ==')
        print(f'{"lang":5}{"setting":18}{"n":>3}  {"text err":>8} {"syllable":>8} {"tailo":>6}  {"reading: cmn / yue / nan":26} sung as')
        for (lang, tag), rows in sorted(groups.items()):
            text = [r.get('cer', r.get('wer')) for _, r, _ in rows]
            syl = [r.get('syl_err') for _, r, _ in rows]
            tl = [r.get('tailo_err') for _, r, _ in rows]
            errs = '/'.join(med([q.get(f'err_{k}') for _, _, q in rows]) for k in ('cmn', 'yue', 'nan'))
            sung = defaultdict(int)
            for _, _, q in rows:
                if q:
                    sung[q['sung_as']] += 1
            sung_s = ' '.join(f'{k}:{v}' for k, v in sorted(sung.items()))
            print(f'{lang:5}{tag or "(default)":18}{len(rows):>3}  {med(text):>8} {med(syl):>8} {med(tl):>6}  {errs:26} {sung_s}')
            out[f'{track}|{lang}|{tag}'] = {'n': len(rows), 'text_err': med(text), 'syl_err': med(syl), 'tailo_err': med(tl),
                                            'reading_err': errs, 'sung_as': dict(sung)}

    stems = load(args.dir, 'stems.json')
    if stems:
        print('\n== stems: leakage, dB relative to the stem (lower is cleaner) ==')
        print(f'{"song":22}{"sec":>5}  ' + '  '.join(f'{j[:14]:>30}' for j in ('vocals_mel_band_roformer', 'htdemucs_ft')))
        print(' ' * 29 + '  '.join(f'{"in vocals / in acc / inst%":>30}' for _ in range(2)))
        for name, row in sorted(stems.items()):
            sid, _, tag = name.partition('@')
            if only is not None and tag not in only:
                continue
            cells = []
            for j in ('vocals_mel_band_roformer.ckpt', 'htdemucs_ft.yaml'):
                r = row.get('judges', {}).get(j)
                cells.append(f'{"-":>30}' if not r else f'{r["leak_in_vocals_db"]:>10.1f} /{r["leak_in_acc_db"]:>7.1f} /{r["inst_frames_pct"]:>6.1f}%')
            print(f'{name:22}{row.get("seconds", 0):>5.0f}  ' + '  '.join(cells))
        out['stems'] = stems
    if args.json:
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
