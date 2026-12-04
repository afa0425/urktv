"""
Builds the home-page charts: KKBOX weekly song charts per language, each song matched to its
official music video on YouTube (search only, nothing is downloaded).

usage: python pipeline/charts.py [--top 20] [--out public/charts.json] [--yt-dlp yt-dlp]
"""
import argparse
import base64
import zlib
import json
import re
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

SITE = 'https://urktv.afa0425.workers.dev'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'

sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.abspath(__file__)))  # (so it also runs with python -I)
from lang import lang_clash, marked_lang, want_lang

CHARTS = [('zh', '華語', 297), ('tw', '台語', 304), ('yue', '粵語', 320), ('ja', '日語', 308), ('en', '西洋', 390), ('ko', '韓語', 314)]
API = 'https://kma.kkbox.com/charts/api/v1/{}?category={}&lang=tc&limit=50&terr=tw&type={}'
# more lists beside the weekly ones: what is played today, and what came out lately (key, label, category, period, type)
EXTRA = [('zh-day', '今日華語', 297, 'daily', 'song'), ('zh-new', '華語新歌', 297, 'weekly', 'newrelease'), ('tw-new', '台語新歌', 304, 'weekly', 'newrelease')]
# not the song as recorded: never
BAD = re.compile(r'cover|live|伴奏|karaoke|ktv|翻唱|remix|reaction|教學|教学|1小時|1小时|1 hour|dj|純享|纯享|舞臺|舞台'
                 r'|concert|演唱會|演唱会|dance practice|performance|show!|仿mv|fan ?made|新歌會|新歌会|音樂榜|音乐榜|teaser|預告|预告|shorts|合輯|合辑|串燒'
                 r'|tour|arena|first take|acoustic|amv|piano|instrumental|sped up|slowed|nightcore|8d|紅白|歌合戦|文化祭|歌うま|ドッキリ|歌ってみた|弾いてみた', re.I)
# the song as recorded, but somebody's lyric upload: only when nothing better exists
SOFT = re.compile(r'lyric|歌詞|歌词|動態|动态|ซับ|thaisub|thai sub|เพลง|vietsub|sub español|pinyin|拼音|字幕', re.I)
GOOD = re.compile(r'official|mv|music video|官方|完整版', re.I)
LRCLIB = 'https://lrclib.net/api/search?track_name={}&artist_name={}'


def clean_title(t: str) -> str:
    t = re.split(r' - |（|\(|《|\[', t)[0]
    return t.strip()


def clean_artist(a: str) -> str:
    return re.split(r' \(|、|,|&| feat', a)[0].strip()


def norm(s: str) -> str:
    return re.sub(r'[\W_]+', '', unicodedata.normalize('NFKC', s).lower())


def name_fit(a: str, b: str) -> float:
    """How well name a is found in b, in order (1 = b contains it whole). Tolerates 繁/简 spellings."""
    A, B = norm(a), norm(b)
    if not A or not B:
        return 0.0
    if A in B:
        return 1.0
    prev = [0] * (len(B) + 1)
    for x in A:
        cur = [0]
        for j in range(1, len(B) + 1):
            cur.append(prev[j - 1] + 1 if x == B[j - 1] else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[len(B)] / len(A) * 0.8


CJK = r'぀-ヿ㐀-鿿가-힯'
SAME = str.maketrans('妳祢', '你你')


def title_fit(title: str, name: str) -> bool:
    """Does the video's title carry the song's name (whole, or its Chinese part)?"""
    title, name = (unicodedata.normalize('NFKC', x).translate(SAME) for x in (title, name))
    forms = [title]
    cjk = ''.join(re.findall(f'[{CJK}]+', title))
    if cjk and cjk != title and len(cjk) >= 2:
        forms.append(cjk)
    for f in forms:
        n = norm(f)
        is_cjk = bool(re.search(f'[{CJK}]', f))
        if len(n) <= (2 if is_cjk else 4):
            # a short name is in many titles (她 in 她他, Zoo in Zootopia): it must stand on its own
            edge = f'[{CJK}]' if is_cjk else '[a-z0-9]'
            if re.search(f'(?<!{edge}){re.escape(f.lower())}(?!{edge})', name.lower()):
                return True
        elif name_fit(f, name) >= (0.6 if is_cjk and len(n) >= 4 else 0.75):
            # (one character written another way still counts in a Chinese name; Latin letters must all be there)
            return True
    return False


def track_length(title: str, artist: str) -> float:
    """Length of the recording the public synced lyrics are timed to (0 = unknown)."""
    try:
        url = LRCLIB.format(urllib.parse.quote(title), urllib.parse.quote(artist))
        req = urllib.request.Request(url, headers={'User-Agent': 'urktv-charts'})
        for c in json.load(urllib.request.urlopen(req, timeout=20)):
            if c.get('syncedLyrics') and name_fit(title, c.get('trackName') or '') >= 0.6:
                return float(c.get('duration') or 0)
    except Exception:
        pass
    return 0.0


def search(ytdlp: str, q: str) -> list[dict]:
    out = subprocess.run([ytdlp, '--flat-playlist', '--no-warnings', '-j', f'ytsearch8:{q}'],
                         capture_output=True, text=True, timeout=90).stdout
    return [json.loads(l) for l in out.splitlines() if l.strip()]


def rate(r: dict, title: str, artist: str, track: float = 0, want=None) -> float:
    """Score of one search result for this song; below 2 it is not this song's video."""
    name = unicodedata.normalize('NFKC', r.get('title') or '')
    # the song in another language (its Cantonese / Taiwanese / Mandarin version) is another video
    vl = marked_lang(name)
    if vl and vl != (want or 'zh') and not marked_lang(title):
        return -99
    ch = r.get('channel') or r.get('uploader') or ''
    dur = r.get('duration') or 0
    by_artist = bool(artist) and (name_fit(artist, ch) >= 0.7 or name_fit(artist, name) >= 0.7)
    same_len = track > 0 and dur > 0 and abs(dur - track) <= 2.5
    # another song's video is worse than no video: the name must be there, or (a name written in
    # another language: Idol / アイドル) it is the singer's own official video of exactly that length
    # (only for a name in another script: a Chinese name that is not in a Chinese title is simply another song)
    cjk_both = bool(re.search(f'[{CJK}]', title)) and bool(re.search(f'[{CJK}]', name))
    if not title_fit(title, name) and not (by_artist and same_len and GOOD.search(name) and not cjk_both):
        return -99
    s = 2.0
    if BAD.search(name):
        s -= 5
    elif SOFT.search(name):
        # no official MV exists for some songs: a lyric video of the recording is the next best
        s -= 1 if re.search(r'official', name, re.I) else 2
    if GOOD.search(name):
        s += 2
    if by_artist:
        s += 2
    elif artist:
        s -= 1
    if r.get('channel_is_verified'):
        s += 1
    if not 120 <= dur <= 480:
        s -= 3
    # as long as the recording the lyrics are timed to: the lyrics fit without any guessing
    if same_len:
        s += 1.5
    elif track > 0 and dur > 0 and (dur - track < -8 or dur - track > 60):
        s -= 2
    return s


def pick(results: list[dict], title: str, artist: str, track: float = 0, want=None) -> dict | None:
    best, score = None, -99.0
    for r in results:
        s = rate(r, title, artist, track, want)
        if s > score:
            best, score = r, s
    return best if score >= 2 else None


try:  # KTV lyric libraries file songs under Simplified names
    from opencc import OpenCC
    _T2S, _S2T = OpenCC('t2s'), OpenCC('s2t')
    t2s, s2t = _T2S.convert, _S2T.convert
except Exception:
    t2s = s2t = lambda x: x

KRC_BAD = re.compile(r'live|现场|現場|伴奏|dj|remix|片段|铃声|鈴聲', re.I)


def ref_text(ref: str) -> str:
    """The words of a lyric file we point at (through our own server, which keeps a copy for a while)."""
    try:
        if ref.startswith('K:'):
            # (read here only to check its language; the site itself never handles lyric text)
            _, kid, key = ref.split(':')
            u = f'https://lyrics.kugou.com/download?ver=1&client=pc&id={kid}&accesskey={key}&fmt=krc&charset=utf8'
            d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': UA}), timeout=30))
            raw = base64.b64decode(d.get('content') or '')[4:]
            KEY = [64, 71, 97, 119, 94, 50, 116, 71, 81, 54, 49, 45, 206, 210, 110, 105]
            return zlib.decompress(bytes(b ^ KEY[i % 16] for i, b in enumerate(raw))).decode('utf-8', 'replace') if raw else ''
        if ref.startswith('L:'):
            u = 'https://lrclib.net/api/get/' + ref[2:]
            return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': UA}), timeout=30)).get('syncedLyrics') or ''
        if ref.startswith('N:'):
            u = f'https://music.163.com/api/song/lyric?id={ref[2:]}&lv=1&tv=-1'
            d = json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': UA, 'Referer': 'https://music.163.com/'}), timeout=30))
            return (d.get('lrc') or {}).get('lyric') or ''
    except Exception:
        return ''
    return ''


def ref_clash(ref: str, want, name: str = '') -> bool | None:
    """True: this lyric file is in another language than the video (None: could not be read)."""
    t = ref_text(ref)
    if not t:
        return None
    return lang_clash(want, name, t)


def krc_near(title: str, artist: str, dur: float, want=None, exclude=()) -> dict | None:
    """The KTV lyric file (every character timed) for this song whose recording is closest to `dur`
    seconds, in the video's language (`want`, see lang.py)."""
    if not artist or not dur:
        return None
    try:
        url = 'https://krcs.kugou.com/search?ver=1&man=yes&client=mobi&keyword={}&duration={}&hash='.format(urllib.parse.quote(t2s(f'{artist} - {title}')), int(dur * 1000))
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
        cands = json.load(urllib.request.urlopen(req, timeout=20)).get('candidates') or []
    except Exception:
        return None
    ok = []
    for c in cands:
        song, who, d = s2t(c.get('song') or ''), s2t(c.get('singer') or ''), (c.get('duration') or 0) / 1000
        if KRC_BAD.search(c.get('song') or '') or not title_fit(title, re.sub(r'[(（].*?[)）]', ' ', song)):
            continue
        if max(name_fit(artist, who), name_fit(who, artist)) < 0.6:
            continue
        if not (dur * 0.6 <= d <= dur * 1.25):
            continue
        ok.append((abs(d - dur), c))
    # closest in length first; each one's words are read to make sure it is in the video's language
    for _, best in sorted(ok, key=lambda x: x[0])[:5]:
        ref = f"K:{best['id']}:{best['accesskey']}"
        if ref in exclude:  # singers' computers heard that this file is not what is sung
            continue
        if ref_clash(ref, want, best.get('song') or ''):
            continue
        return {'ref': ref, 'dur': round(best['duration'] / 1000, 1)}
    return None


def pair_video(ytdlp: str, title: str, artist: str, lang=None) -> tuple[dict | None, dict | None]:
    """
    The video AND the KTV lyric file for a song, chosen together: among this song's videos, one whose
    length equals a lyric file's recording wins (then the lyric timing is right for everybody, with
    nothing left to guess on anybody's computer).
    """
    cjk = ''.join(re.findall(r'[\u3400-\u9fff]+', title))
    best = (None, None, -99.0)
    for q in dict.fromkeys([f'{artist} {title} MV', f'{artist} {title}', f'{artist} {cjk}' if cjk and cjk != title else '']):
        if not q:
            continue
        try:
            res = search(ytdlp, q)
        except Exception as e:
            print('  search failed:', title, e)
            continue
        ranked = sorted(((rate(r, title, artist, 0, lang), r) for r in res), key=lambda x: -x[0])
        for sc, r in ranked[:4]:
            if sc < 2:
                break
            k = krc_near(title, artist, r.get('duration') or 0, want_lang(r.get('title') or '', lang))
            time.sleep(0.4)
            # only an official upload by the singer can win on length: lyric libraries hold files of
            # every odd length (fan edits, sped-up cuts), and a fan video that happens to fit one is not the song
            if k and abs(k['dur'] - (r.get('duration') or 0)) <= 2.0 and sc >= 5 and GOOD.search(r.get('title') or '') and not SOFT.search(r.get('title') or ''):
                sc += 3
            if sc > best[2]:
                best = (r, k, sc)
        if best[0] is not None and best[1] is not None and abs(best[1]['dur'] - (best[0].get('duration') or 0)) <= 2.0:
            break
    return best[0], best[1]


def find_video(ytdlp: str, title: str, artist: str, track: float = 0, lang=None) -> dict | None:
    # several wordings: '… MV' sometimes finds nothing, the bare name with the artist usually does
    cjk = ''.join(re.findall(r'[\u3400-\u9fff]+', title))
    for q in dict.fromkeys([f'{artist} {title} MV', f'{artist} {title}', f'{artist} {cjk}' if cjk and cjk != title else '']):
        if not q:
            continue
        try:
            v = pick(search(ytdlp, q), title, artist, track, lang)
        except Exception as e:  # keep the song even if the search fails
            print('  search failed:', title, e)
            v = None
        if v:
            return v
    return None


def fill_missing(path: str, ytdlp: str) -> None:
    """Look again for the songs of an existing chart file that have no video yet."""
    c = json.load(open(path, encoding='utf-8'))
    for l in c['lists']:
        for it in l['items']:
            if it.get('video'):
                continue
            artist = '' if it['artist'] == 'Various Artists' else it['artist']
            v = find_video(ytdlp, it['title'], artist, track_length(it['title'], artist))
            print(l['key'], it['rank'], it['title'], '->', v and (v['id'], v.get('title')))
            if v:
                it['video'] = v['id']
                it['videoTitle'] = v.get('title', '')
                it['duration'] = v.get('duration')
    json.dump(c, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def recheck(path: str, ytdlp: str) -> None:
    """Go through an existing chart file: a video that is not this song's is replaced (or removed)."""
    c = json.load(open(path, encoding='utf-8'))
    for l in c['lists']:
        for it in l['items']:
            artist = '' if it['artist'] == 'Various Artists' else it['artist']
            track = track_length(it['title'], artist)
            cur = {'title': it.get('videoTitle') or '', 'duration': it.get('duration') or 0, 'channel': ''}
            ok = bool(it.get('video')) and cur['title'] and rate(cur, it['title'], artist, track) >= 2
            if ok:
                continue
            v = find_video(ytdlp, it['title'], artist, track)
            print(l['key'], it['rank'], it['title'], '|', it.get('videoTitle') or '-', '->', v and (v['id'], v.get('title'), v.get('duration')), flush=True)
            it['video'] = v['id'] if v else ''
            it['videoTitle'] = v.get('title', '') if v else ''
            it['duration'] = v.get('duration') if v else None
            time.sleep(0.3)
    json.dump(c, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def build_list(key: str, label: str, cat: int, period: str, kind: str, top: int, ytdlp: str) -> tuple[dict, str]:
    req = urllib.request.Request(API.format(period, cat, kind), headers={'User-Agent': 'Mozilla/5.0'})
    data = json.load(urllib.request.urlopen(req, timeout=30))['data']
    items = []
    for s in data['charts'][kind][:top]:
        title, artist = clean_title(s['song_name']), clean_artist(s['artist_name'])
        v = find_video(ytdlp, title, artist, track_length(title, artist))
        r = s.get('rankings', {})
        items.append({
            'rank': r.get('this_period') or len(items) + 1, 'last': r.get('last_period'),
            'title': title, 'artist': artist, 'cover': (s.get('cover_image') or {}).get('small', ''),
            'video': v['id'] if v else '', 'videoTitle': v.get('title', '') if v else '',
            'duration': v.get('duration') if v else None,
            # the year the song came out (KKBOX's own date)
            'year': time.gmtime(s['release_date']).tm_year if s.get('release_date') else None,
            # the KTV lyric file (every character timed) closest in length to this video: the same for everybody
            'lrc': krc_near(title, artist, v.get('duration') or 0, want_lang(v.get('title') or '')) if v else None,
        })
        print(f"  {key} #{items[-1]['rank']:>2} {title} - {artist} -> {items[-1]['video'] or '(no MV found)'}", flush=True)
        time.sleep(0.3)
    return {'key': key, 'label': label, 'items': items}, data.get('date', '')


def pin_lyrics(path: str) -> None:
    """Give every song of an existing chart file its KTV lyric file (no video is changed)."""
    c = json.load(open(path, encoding='utf-8'))
    n = 0
    for l in c['lists']:
        for it in l['items']:
            if not it.get('video') or it.get('lrc'):
                continue
            it['lrc'] = krc_near(it['title'], '' if it['artist'] == 'Various Artists' else it['artist'], it.get('duration') or 0, want_lang(it.get('videoTitle') or ''))
            n += bool(it['lrc'])
            time.sleep(0.4)
    json.dump(c, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    tot = sum(1 for l in c['lists'] for it in l['items'] if it.get('video'))
    fit = sum(1 for l in c['lists'] for it in l['items'] if it.get('lrc') and abs(it['lrc']['dur'] - (it.get('duration') or 0)) <= 2.5)
    print('pinned', n, 'new;', sum(1 for l in c['lists'] for it in l['items'] if it.get('lrc')), 'of', tot, 'songs have KTV lyrics;', fit, 'as long as their video')


def heard_wrong() -> dict:
    """From singers' computers (the site's summary, numbers only): per video, the lyric files the AI
    heard are not what is sung (score below -5)."""
    try:
        d = json.load(urllib.request.urlopen(urllib.request.Request(f'{SITE}/api/diag/summary', headers={'User-Agent': UA}), timeout=30))
    except Exception:
        return {}
    out = {}
    for s in d.get('all', []) + d.get('suspect', []):
        bad = {r for r, sc in (s.get('scores') or {}).items() if sc is not None and sc < -5}
        if bad:
            out.setdefault(s['id'], set()).update(bad)
    return out


def fix_heard(path: str) -> None:
    """Chart songs whose lyric file singers' computers heard was wrong: another file, not that one."""
    bad = heard_wrong()
    c = json.load(open(path, encoding='utf-8'))
    n = 0
    for l in c['lists']:
        for it in l['items']:
            refs = bad.get(it.get('video') or '')
            if not refs or not it.get('lrc') or it['lrc']['ref'] not in refs:
                continue
            it['lrc'] = krc_near(it['title'], '' if it['artist'] == 'Various Artists' else it['artist'], it.get('duration') or 0, want_lang(it.get('videoTitle') or ''), exclude=refs)
            n += 1
            print('  heard wrong:', l['key'], it['title'], '-', it['artist'], '->', it['lrc'], flush=True)
    json.dump(c, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('lyric files replaced because singers heard them wrong:', n)


def audit_lang(path: str) -> None:
    """Every pinned lyric file of an existing chart file is read: one in another language than its
    video is replaced by the closest one in the right language (or none)."""
    c = json.load(open(path, encoding='utf-8'))
    bad = 0
    for l in c['lists']:
        for it in l['items']:
            if not it.get('lrc'):
                continue
            want = want_lang(it.get('videoTitle') or '')
            if ref_clash(it['lrc']['ref'], want):
                bad += 1
                it['lrc'] = krc_near(it['title'], '' if it['artist'] == 'Various Artists' else it['artist'], it.get('duration') or 0, want)
                print('  language:', l['key'], it['title'], '-', it['artist'], '|', it.get('videoTitle', '')[:40], '->', it['lrc'], flush=True)
            time.sleep(0.2)
    json.dump(c, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('language check:', bad, 'lyric files were in another language than their video')


def add_extra(path: str, ytdlp: str, top: int) -> None:
    """Build only the extra lists and put them into an existing chart file."""
    c = json.load(open(path, encoding='utf-8'))
    for key, label, cat, period, kind in EXTRA:
        lst, _ = build_list(key, label, cat, period, kind, top, ytdlp)
        c['lists'] = [l for l in c['lists'] if l['key'] != key] + [lst]
    json.dump(c, open(path, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--top', type=int, default=20)
    ap.add_argument('--out', default='public/charts.json')
    ap.add_argument('--yt-dlp', default='yt-dlp')
    ap.add_argument('--fill-missing', action='store_true', help='only look again for songs with no video')
    ap.add_argument('--pin', action='store_true', help='only add the KTV lyric file to every song of the existing file')
    ap.add_argument('--extra', action='store_true', help='only build the extra lists (today, new releases) into the existing file')
    ap.add_argument('--recheck', action='store_true', help='check every video of an existing chart file, replace the wrong ones')
    ap.add_argument('--lang', action='store_true', help='check the language of every pinned lyric file of the existing file')
    ap.add_argument('--heard', action='store_true', help="replace lyric files singers' computers heard were wrong")
    a = ap.parse_args()
    if a.heard:
        return fix_heard(a.out)
    if a.lang:
        return audit_lang(a.out)
    if a.pin:
        return pin_lyrics(a.out)
    if a.extra:
        return add_extra(a.out, a.yt_dlp, a.top)
    if a.recheck:
        return recheck(a.out, a.yt_dlp)
    if a.fill_missing:
        return fill_missing(a.out, a.yt_dlp)
    lists = []
    date = ''
    for key, label, cat in CHARTS:
        lst, d = build_list(key, label, cat, 'weekly', 'song', a.top, a.yt_dlp)
        date = d or date
        lists.append(lst)
    for key, label, cat, period, kind in EXTRA:
        lists.append(build_list(key, label, cat, period, kind, a.top, a.yt_dlp)[0])
    json.dump({'updated': date, 'source': 'KKBOX', 'lists': lists}, open(a.out, 'w'), ensure_ascii=False, indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()
