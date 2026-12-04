"""
Builds the home page's scenes (public/scenes.json) from the song book (pipeline/songbook.txt):
every song is matched to its music video on YouTube the same strict way as the charts (search only,
nothing is downloaded) and to a public synced lyric file, so the lyrics are settled before anybody
sings. A song whose video cannot be matched is left out.

usage: python pipeline/scenes.py [--out public/scenes.json] [--yt-dlp yt-dlp] [--fresh]
"""
import argparse
import json
import os
import re
import time
import urllib.parse
import urllib.request

import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # (so it also runs with python -I)
from charts import find_video, heard_wrong, krc_near, name_fit, pair_video, ref_clash, title_fit
from lang import lang_clash, marked_lang, want_lang

HERE = os.path.dirname(os.path.abspath(__file__))
# key, name, line under it, the one big character on its card, and whether the decade filter leaves it alone
SCENES = [
    ('now', '現在最常點', '好樂迪點播榜、KKBOX 榜上這週的歌', '夯', True),
    ('show', '追劇主題曲', '《兩京十五日》開播，戲劇歌衝上榜', '劇', True),
    ('viral', '短影音洗腦', '滑到就會哼，停不下來', '洗', True),
    ('party', '嗨翻全場', '一開口全場跟著跳', '嗨', False),
    ('funny', '搞笑亂唱', '走音也沒關係，好笑最重要', '笑', False),
    ('heartbreak', '失戀療傷', '唱完哭一哭，明天會更好', '淚', False),
    ('love', '告白求婚', '唱給那個人聽', '愛', False),
    ('duet', '男女對唱', '拉一個人一起唱', '對', False),
    ('high', '飆高音挑戰', '敢不敢？唱上去就是英雄', '飆', False),
    ('easy', '新手好唱', '音不高、好跟，第一首就選這裡', '易', False),
    ('team', '尾牙團康', '同事一起吼，氣氛馬上有', '夥', False),
    ('taiwanese', '台語金曲', '一開口就是氣口', '台', False),
    ('kids', '小孩搶麥', '卡通、兒歌、全家都會的那幾首', '童', True),
    ('classic', '爸媽也會唱', '長輩一聽就接下去', '憶', True),
]
ERAS = [('20', '20 年代'), ('10', '10 年代'), ('00', '00 年代'), ('90', '90 年代'), ('80', '80 年代'), ('70', '更早')]

OFFICIAL = re.compile(r'official|官方', re.I)


def book() -> list[dict]:
    out = []
    for line in open(os.path.join(HERE, 'songbook.txt'), encoding='utf-8'):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        f = line.split('|')
        title, artist, era, tags = f[:4]
        tags = tags.split(',')
        # the language it is sung in: a fifth field (yue, nan, ja, ko, en, zh), else Taiwanese for the
        # Taiwanese scene, else nothing (Mandarin, or what the video's title says)
        lang = (f[4].strip() if len(f) > 4 else '') or ('nan' if 'taiwanese' in tags else None)
        out.append({'title': title, 'artist': artist, 'era': era, 'tags': tags, 'lang': lang})
    return out


try:  # lyric libraries often hold a song under its Simplified name
    from opencc import OpenCC
    _S2T, _T2S = OpenCC('s2t'), OpenCC('t2s')
    s2t, t2s = _S2T.convert, _T2S.convert
except Exception:  # without it only names written the same way are found
    s2t = t2s = lambda x: x


def _ask(title: str, artist: str) -> list:
    qs = 'track_name=' + urllib.parse.quote(title) + ('&artist_name=' + urllib.parse.quote(artist) if artist else '')
    try:
        req = urllib.request.Request('https://lrclib.net/api/search?' + qs, headers={'User-Agent': 'urktv-scenes'})
        return json.load(urllib.request.urlopen(req, timeout=25))
    except Exception:
        return []


def lyric_pick(title: str, artist: str, vdur: float, want=None) -> dict | None:
    """The public synced lyric file for this song whose recording is closest in length to the video."""
    best, score = None, 1e9
    asked = set()
    for t, a in ((title, artist), (t2s(title), t2s(artist)), (title, ''), (t2s(title), '')):
        if (t, a) in asked:
            continue
        asked.add((t, a))
        for c in _ask(t, a):
            if not c.get('syncedLyrics') or not c.get('id') or not title_fit(title, s2t(c.get('trackName') or '')):
                continue
            if c['syncedLyrics'].count('[') < 8:
                continue
            if lang_clash(want, c.get('trackName') or '', c['syncedLyrics']):
                continue
            d = abs((c.get('duration') or 0) - vdur) if vdur else 30
            # somebody else's song of the same name is worse than a longer cut of the right one
            if artist and name_fit(artist, s2t(c.get('artistName') or '')) < 0.6 and name_fit(s2t(c.get('artistName') or ''), artist) < 0.6:
                d += 40
            if d < score:
                best, score = c, d
        if best and score < 40:
            break
        time.sleep(0.5)
    if not best or score >= 40:
        return None
    return {'ref': f"L:{best['id']}", 'dur': round(float(best.get('duration') or 0), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'public', 'scenes.json'))
    ap.add_argument('--yt-dlp', default='yt-dlp')
    ap.add_argument('--pair', action='store_true', help='for songs whose video fits no lyric file in length, look for a video that does')
    ap.add_argument('--fresh', action='store_true', help='match every video again (default: keep the videos already in the file)')
    ap.add_argument('--lang-check', action='store_true', help='read every pinned lyric file and drop the ones in another language than their video')
    a = ap.parse_args()
    known: dict[str, dict] = {}
    if not a.fresh and os.path.exists(a.out):
        for s in json.load(open(a.out, encoding='utf-8')).get('scenes', []):
            for i in s['items']:
                known.setdefault(i['title'] + '|' + i['artist'], i)  # (the same name by another singer is another song)
    # what singers' computers heard (the site's summary): lyric files that are not what is sung
    heard = heard_wrong()
    if heard:
        print('lyric files heard wrong, by video:', sum(len(x) for x in heard.values()), flush=True)
    songs = []
    for b in book():
        who = '' if b['artist'] == '群星' else b['artist']
        k = known.get(b['title'] + '|' + b['artist'])
        v = lrc = None
        L = b['lang']
        if k and k.get('video'):
            v = {'id': k['video'], 'title': k.get('videoTitle', ''), 'duration': k.get('duration')}
            lrc = k.get('lrc')
            # a video of the song in another language (its Cantonese version…): look again
            vl = marked_lang(v['title'])
            if vl and vl != (L or 'zh') and not marked_lang(b['title']):
                print('  language: video', b['title'], '-', b['artist'], '|', v['title'][:50], flush=True)
                v = lrc = None
        if v is not None and lrc and lrc.get('ref') in heard.get(v['id'], ()):
            # singers' computers heard that this lyric file is not what is sung in this video
            print('  heard wrong:', b['title'], '-', b['artist'], lrc['ref'], flush=True)
            lrc = None
        if v is not None:
            # lyrics in another language than the video: not these
            if lrc and a.lang_check and ref_clash(lrc['ref'], want_lang(v['title'], L)):
                print('  language: lyrics', b['title'], '-', b['artist'], '|', v['title'][:40], lrc['ref'], flush=True)
                lrc = None
                time.sleep(0.2)
            # no KTV lyrics yet for the video we have: look for them
            if who and not (lrc and str(lrc.get('ref', '')).startswith('K:')):
                kk = krc_near(b['title'], who, v.get('duration') or 0, want_lang(v['title'], L), exclude=heard.get(v['id'], ()))
                time.sleep(0.4)
                if kk:
                    lrc = kk
        fits = lambda: bool(v and lrc and v.get('duration') and abs(v['duration'] - lrc['dur']) <= 2.5)
        # nothing yet, or a video whose length fits no lyric file: choose the video and the lyrics together
        if who and (v is None or (a.pair and not fits())):
            v2, k2 = pair_video(a.yt_dlp, b['title'], who, L)
            # an official upload is never given up for somebody's re-upload, however well its length fits
            keep = v is not None and OFFICIAL.search(v.get('title') or '') and not (v2 and OFFICIAL.search(v2.get('title') or ''))
            if v2 and not keep and (v is None or (k2 and abs(k2['dur'] - (v2.get('duration') or 0)) <= 2.0)):
                v, lrc = v2, k2 or (lrc if v is not None and v2['id'] == v['id'] else None)
        if v is None:
            v = find_video(a.yt_dlp, b['title'], who, 0, L)
            time.sleep(0.3)
        if not v:
            print('NO VIDEO', b['title'], '-', b['artist'], flush=True)
            continue
        if not lrc:
            lrc = lyric_pick(b['title'], who, v.get('duration') or 0, want_lang(v.get('title') or '', L))
            time.sleep(0.9)
        sync = fits()
        print(b['title'], '-', b['artist'], '->', v['id'], (v.get('title') or '')[:40], v.get('duration'), '| lyrics', lrc, 'SYNC' if sync else '', flush=True)
        songs.append({**b, 'video': v['id'], 'videoTitle': v.get('title', ''), 'duration': v.get('duration'), 'lrc': lrc, 'sync': sync})
        if not L:
            songs[-1].pop('lang', None)
    scenes = []
    for key, label, tag, mark, universal in SCENES:
        pick = [s for s in songs if (s['era'] in ('70', '80') if key == 'classic' else key in s['tags'])]
        # the ones whose lyrics need no guessing first
        pick.sort(key=lambda s: (not s['sync'], s['lrc'] is None))
        items = [{k: s[k] for k in ('title', 'artist', 'era', 'video', 'videoTitle', 'duration', 'lrc', 'sync', 'lang') if k in s} for s in pick]
        scenes.append({'key': key, 'label': label, 'tag': tag, 'mark': mark, 'universal': universal, 'items': items})
    json.dump({'eras': [{'key': k, 'label': l} for k, l in ERAS], 'scenes': scenes}, open(a.out, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    n = len(songs)
    print('wrote', a.out, n, 'songs;', sum(1 for s in songs if s['sync']), 'with lyrics as long as the video;', sum(1 for s in songs if s['lrc'] is None), 'without lyrics;', [(s['key'], len(s['items'])) for s in scenes])


if __name__ == '__main__':
    main()
