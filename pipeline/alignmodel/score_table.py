"""
One table out of align_eval.py reports: for every model x test set, median CER / conf / placed %
with the right lyrics, and median and best conf / placed % with the wrong lyrics (--wrong-lyrics).

  python score_table.py --reports C:/Users/AFA/urktv-work/reports/alignv1
reports are named <set>__<model>.json and <set>__<model>__wrong.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--reports', required=True, type=Path)
    args = ap.parse_args()
    rows = []
    for p in sorted(args.reports.glob('*.json')):
        if p.stem.endswith('__wrong') or '__' not in p.stem:
            continue
        tset, model = p.stem.split('__', 1)
        r = json.loads(p.read_text(encoding='utf-8'))
        w = p.with_name(p.stem + '__wrong.json')
        w = json.loads(w.read_text(encoding='utf-8')) if w.exists() else {}
        confs = [x['conf'] for x in r.values() if x['conf'] is not None]
        wc = [x['conf'] for x in w.values() if x['conf'] is not None]
        rows.append({
            'set': tset, 'model': model, 'songs': len(r),
            'cer': round(st.median(x['cer'] for x in r.values()), 3),
            'conf': round(st.median(confs), 2), 'worst_right_conf': round(min(confs), 2),
            'placed': round(st.median(x['placed_pct'] for x in r.values()), 1),
            'wrong_conf_median': round(st.median(wc), 2) if wc else None,
            'wrong_conf_best': round(max(wc), 2) if wc else None,
            'wrong_placed_median': round(st.median(x['placed_pct'] for x in w.values()), 1) if w else None,
            'wrong_placed_best': round(max(x['placed_pct'] for x in w.values()), 1) if w else None,
        })
    print('| set | model | songs | CER | conf | placed % | worst right conf | wrong conf median / best | wrong placed % median / best |')
    print('|---|---|---|---|---|---|---|---|---|')
    for x in rows:
        print(f"| {x['set']} | {x['model']} | {x['songs']} | {x['cer']} | {x['conf']} | {x['placed']} | {x['worst_right_conf']} | "
              f"{x['wrong_conf_median']} / {x['wrong_conf_best']} | {x['wrong_placed_median']} / {x['wrong_placed_best']} |")
    (args.reports / 'table.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
