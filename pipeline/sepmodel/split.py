"""
The fixed train / held-out split of the cmn-v1 songs, shared by the separation and pitch models.

The repo's shared split pipeline/alignmodel/split-cmn-v1.json (written by the align-model work,
seeded, 453 train / 50 "test") is used first, so all three own models hold out the same songs.
Else C:/Users/AFA/urktv-work/data/cmn-v1-split.json if it exists.  Otherwise it is made deterministically: sort the finished song ids, every 10th one
(index 9, 19, 29, ... of the sorted list) is held out, and the file is written.  With 503 songs
that gives 453 train / 50 held out.

  python pipeline/sepmodel/split.py            # print the counts (makes the file if missing)
"""
from __future__ import annotations

import json
from pathlib import Path

W = Path('C:/Users/AFA/urktv-work')
SONGS = W / 'songs' / 'cmn-v1'
SPLIT = W / 'data' / 'cmn-v1-split.json'
SHARED = Path(__file__).resolve().parent.parent / 'alignmodel' / 'split-cmn-v1.json'


def finished_ids(songs: Path = SONGS) -> list[str]:
    return sorted(d.name for d in songs.iterdir() if d.is_dir() and (d / 'song.json').exists())


def load_split(songs: Path = SONGS, path: Path = SPLIT) -> dict:
    """{'train': [...ids], 'heldout': [...ids], ...}"""
    if path == SPLIT and SHARED.exists():
        path = SHARED
    if path.exists():
        s = json.loads(path.read_text(encoding='utf-8'))
        # accept a few spellings another tool might use
        held = s.get('heldout') or s.get('held_out') or s.get('test') or s.get('valid') or s.get('val')
        return {'train': list(s['train']), 'heldout': list(held), 'source': str(path)}
    ids = finished_ids(songs)
    held = [x for i, x in enumerate(ids) if i % 10 == 9]
    train = [x for x in ids if x not in set(held)]
    s = {'rule': 'sorted finished ids of songs/cmn-v1; every 10th id (index % 10 == 9) is held out',
         'songs': str(songs), 'train': train, 'heldout': held}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding='utf-8')
    return {**s, 'source': f'{path} (made now)'}


if __name__ == '__main__':
    s = load_split()
    print(f"{s['source']}: {len(s['train'])} train, {len(s['heldout'])} held out")
