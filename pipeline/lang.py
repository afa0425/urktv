"""Which language a song is sung in (the same rules as src/core/lang.ts): a Mandarin MV never gets
the Cantonese version's lyrics, a Japanese song never a Chinese cover's words."""
import re

MARK = [
    ('yue', re.compile(r'粤语|粵語|粤語|广东话|廣東話|廣東|cantonese', re.I)),
    ('nan', re.compile(r'闽南|閩南|台语|台語|臺語|taiwanese|hokkien', re.I)),
    ('zh', re.compile(r'国语|國語|普通话|普通話|华语版|華語版|mandarin', re.I)),
    ('ja', re.compile(r'日语|日語|日文|japanese', re.I)),
    ('ko', re.compile(r'韩语|韓語|韩文|韓文|korean', re.I)),
    ('en', re.compile(r'英文版|英语版|英語版|english ver', re.I)),
]
YUE = re.compile(r'[嘅咗唔冇喺佢哋啲嚟乜嘢噉㗎囉嗰攞諗瞓嘥啱搵咩冚揸嚿]')
NAN = re.compile(r'[袂毋阮恁佇攏嘸甲擱欲咱汝伊]')
FOREIGN = {'ja', 'ko', 'en'}


def marked_langs(s: str) -> set:
    return {l for l, r in MARK if r.search(s or '')}


def marked_lang(s: str):
    """The one language a title names (None: none, or several: "粵語：沉默是金 / 國語：明月夜")."""
    m = marked_langs(s)
    return next(iter(m)) if len(m) == 1 else None


def script_lang(text: str):
    s = re.sub(r'\[[^\]]*\]|<[^>]*>', '', text or '')
    kana = len(re.findall(r'[぀-ヿ]', s))
    hangul = len(re.findall(r'[가-힯ᄀ-ᇿ]', s))
    han = len(re.findall(r'[一-鿿]', s))
    latin = len(re.findall(r'[A-Za-z]', s))
    n = kana + hangul + han + latin
    if not n:
        return None
    # (a Mandarin song with a Japanese or Korean verse is still a Mandarin song: it takes a quarter)
    if kana > n * 0.25:
        return 'ja'
    if hangul > n * 0.25:
        return 'ko'
    if latin > n * 0.7:
        return 'en'
    if han < 20:
        return None
    y = len(YUE.findall(s))
    if y >= 3 and y > han * 0.006:
        return 'yue'
    t = len(NAN.findall(s))
    if t >= 6 and t > han * 0.02:
        return 'nan'
    return None


def want_lang(video_title: str, known=None):
    if known in ('zh', 'yue', 'nan', 'ja', 'ko', 'en'):
        return known
    m = marked_lang(video_title)
    if m:
        return m
    # Japanese / Korean writing in the title, more of it than Chinese (a title that only adds a
    # Korean translation of a Chinese name is still a Chinese song)
    t = video_title or ''
    han = len(re.findall(r'[\u4e00-\u9fff]', t))
    # (a singer's name in katakana, "ジェイ・チョウ", is no Japanese song: hiragana is, or mostly katakana)
    if len(re.findall(r'[\u3041-\u309f]', t)) >= max(2, han * 0.5) or len(re.findall(r'[\u30a1-\u30fa\u30fc]', t)) > max(2, han * 2):
        return 'ja'
    if len(re.findall(r'[\uac00-\ud7af]', t)) > max(2, han * 2):
        return 'ko'
    return None


def lang_clash(want, name: str, text: str) -> bool:
    first = next((l for l in (text or '').split('\n') if re.sub(r'\[[^\]]*\]|<[^>]*>', '', l).strip()), '')
    m = marked_lang((name or '') + ' ' + re.sub(r'\[[^\]]*\]|<[^>]*>', '', first))
    got, marked = (m, True) if m else (script_lang(text), False)
    if not want:
        # the MV says nothing (a Japanese song's title can be all kanji: 米津玄師 - 感電): only a file
        # that calls itself another language's version is not this one
        return marked and got != 'zh'
    if got == want:
        return False
    if got in FOREIGN and want in FOREIGN:
        return False  # K-pop / J-pop with English lines, and the other way round
    if got is None:
        return want in FOREIGN
    if got == 'zh' and not marked:
        return want not in ('yue', 'nan')
    return True
