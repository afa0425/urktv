// Which language a song is sung in, so that a Mandarin MV never gets Cantonese lyrics (a song is
// often recorded in two languages, with lyric files of about the same length), a Japanese song never
// gets a Chinese cover's words, and so on.
export type Lang = 'zh' | 'yue' | 'nan' | 'ja' | 'ko' | 'en';

const MARK: [Lang, RegExp][] = [
  ['yue', /粤语|粵語|粤語|广东话|廣東話|廣東|cantonese/i],
  ['nan', /闽南|閩南|台语|台語|臺語|taiwanese|hokkien/i],
  ['zh', /国语|國語|普通话|普通話|华语版|華語版|mandarin/i],
  ['ja', /日语|日語|日文|japanese/i],
  ['ko', /韩语|韓語|韩文|韓文|korean/i],
  ['en', /英文版|英语版|英語版|english ver/i],
];

/** A language named in a title (“粵語版”, “台語”, “Japanese ver.”…). */
export function markedLang(s: string): Lang | null {
  // a title naming several ("粵語：沉默是金 / 國語：明月夜") names none for sure
  const m = MARK.filter(([, re]) => re.test(s)).map(([l]) => l);
  return m.length === 1 ? m[0] : null;
}

// words only Cantonese / Taiwanese writing uses
const YUE = /[嘅咗唔冇喺佢哋啲嚟乜嘢噉㗎囉嗰攞諗瞓嘥啱搵咩冚揸嚿]/g;
const NAN = /[袂毋阮恁佇攏嘸甲擱欲咱汝伊]/g;

/** The language the words are written in, when the writing shows it (null: Chinese, which kind unknown). */
export function scriptLang(text: string): Lang | null {
  const s = text.replace(/\[[^\]]*\]|<[^>]*>/g, '');
  const kana = (s.match(/[぀-ヿ]/g) ?? []).length;
  const hangul = (s.match(/[가-힯ᄀ-ᇿ]/g) ?? []).length;
  const han = (s.match(/[一-鿿]/g) ?? []).length;
  const latin = (s.match(/[A-Za-z]/g) ?? []).length;
  const all = kana + hangul + han + latin;
  if (!all) return null;
  // (a Mandarin song with a Japanese or Korean verse is still a Mandarin song: it takes a quarter)
  if (kana > all * 0.25) return 'ja';
  if (hangul > all * 0.25) return 'ko';
  if (latin > all * 0.7) return 'en';
  if (han < 20) return null;
  const yue = (s.match(YUE) ?? []).length;
  if (yue >= 3 && yue > han * 0.006) return 'yue';
  // Taiwanese lyrics use these over and over; one or two of them are ordinary Chinese
  const nan = (s.match(NAN) ?? []).length;
  if (nan >= 6 && nan > han * 0.02) return 'nan';
  return null;
}

/**
 * What language the MV is in: what our song list knows, else what its title says (a version named in
 * it, or Japanese / Korean writing). Null: nothing says, which is most Mandarin MVs.
 */
export function wantLang(videoTitle: string, known?: string | null): Lang | null {
  if (known && /^(zh|yue|nan|ja|ko|en)$/.test(known)) return known as Lang;
  const m = markedLang(videoTitle);
  if (m) return m;
  // Japanese / Korean writing in the title, more of it than Chinese (a title that only adds a Korean
  // translation of a Chinese name is still a Chinese song)
  const han = (videoTitle.match(/[\u4e00-\u9fff]/g) ?? []).length;
  // (a singer's name in katakana, "ジェイ・チョウ", is no Japanese song: hiragana is, or mostly katakana)
  if ((videoTitle.match(/[\u3041-\u309f]/g) ?? []).length >= Math.max(2, han * 0.5) || (videoTitle.match(/[\u30a1-\u30fa\u30fc]/g) ?? []).length > Math.max(2, han * 2)) return 'ja';
  if ((videoTitle.match(/[\uac00-\ud7af]/g) ?? []).length > Math.max(2, han * 2)) return 'ko';
  return null;
}

/** The language of a lyric file: a version named in its title or first line, else its writing. */
export function lyricLang(name: string, text: string): { lang: Lang | null; marked: boolean } {
  const head = name + ' ' + (text.split('\n').find((l) => l.replace(/\[[^\]]*\]|<[^>]*>/g, '').trim()) ?? '');
  const m = markedLang(head);
  if (m) return { lang: m, marked: true };
  return { lang: scriptLang(text), marked: false };
}

/** True when these lyrics are in another language than the MV. */
export function langClash(want: Lang | null, name: string, text: string): boolean {
  const got = lyricLang(name, text);
  if (!want) {
    // the MV says nothing: a file that calls itself another language's version is not this one
    // (Japanese / Korean / English writing on an MV whose title is Chinese is not it either)
    // (a Japanese song's title can be all kanji, 米津玄師 - 感電: Japanese words are no proof of a clash)
    return got.marked && got.lang !== 'zh';
  }
  if (got.lang === want) return false;
  const foreign = (l: Lang | null) => l === 'ja' || l === 'ko' || l === 'en';
  if (foreign(got.lang) && foreign(want)) return false;
  // Chinese whose kind does not show in the writing is fine for any Chinese MV
  if (got.lang === null) return want === 'ja' || want === 'ko' || want === 'en';
  // Cantonese / Taiwanese songs are often written in plain Chinese: that is no clash
  if (got.lang === 'zh' && !got.marked) return !(want === 'yue' || want === 'nan');
  return true;
}
