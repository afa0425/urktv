// Finding synced lyrics for a YouTube MV title on LRCLIB (free, public): pull the artist and the song
// name out of the title, ask for both, score every answer and only accept one that matches the song.

export interface LrcHit {
  /** the file's own first line ("嘉宾 (粤语版) - 张远"): says which version it is */
  head?: string;
  lrc: string;
  name: string;
  /** Length of the recording these lyrics were timed to (seconds; 0 = unknown). */
  duration: number;
  /** How many usable lyric files were found: `skip` up to this picks another one. */
  count: number;
  /** Which public lyric file this is ("L:<LRCLIB id>" or "N:<NetEase id>"): what a shared song sheet points at. */
  ref?: string;
}

/** What the song list already knows about a song: better than guessing from the MV's title. */import { extLyrics } from './extension';
import { langClash, wantLang, type Lang } from './lang';

export interface SongHint {
  artist: string;
  name: string;
}

const LATIN_GAP = /[㐀-鿿豈-﫿]+/g;
/** A name as written in a chart ("甲乙丙丁Strangers", "DIOR 大穎"): whole, Chinese part, Latin part. */
export const nameFormsOf = (s: string) => nameForms(s);
function nameForms(s: string): string[] {
  const whole = s.replace(/[(（].*?[)）]/g, ' ').replace(/\s+/g, ' ').trim();
  const out = [whole];
  const c = cjk(whole);
  if (c && c !== whole) out.push(c);
  const latin = whole.replace(LATIN_GAP, ' ').replace(/\s+/g, ' ').trim();
  if (latin.length > 2 && latin !== whole) out.push(latin);
  return [...new Set(out.filter(Boolean))];
}

const BR_SONG = /[\[【「『〈<＜«](.+?)[\]】」』〉>＞»]/g; // brackets that usually hold the song name
const NOISE = /official\s*(music\s*)?video|music video|lyrics?\s*video|\bm\/?v\b|\bmv\b|official|官方|完整版|動態歌詞|歌詞版?|高音質|4k|hd|\bhq\b|ktv|伴奏|karaoke|首播|cover/gi;
const cjk = (s: string) => (s.match(/[㐀-鿿豈-﫿]+/g) ?? []).join('');
const norm = (s: string) => s.toLowerCase().replace(/[\s\p{P}\p{S}]/gu, '');

/** Shared characters, order ignored: tolerant of 繁/简 (most characters are the same in both). */
export function overlap(a: string, b: string): number {
  const A = [...norm(a)];
  const B = [...norm(b)];
  if (!A.length || !B.length) return 0;
  const bag = new Map<string, number>();
  for (const c of B) bag.set(c, (bag.get(c) ?? 0) + 1);
  let n = 0;
  for (const c of A) {
    const k = bag.get(c) ?? 0;
    if (k) {
      n++;
      bag.set(c, k - 1);
    }
  }
  return n / A.length;
}

/**
 * How well name `a` is found in `b`, in order: 1 when b contains it whole; otherwise the share of its
 * characters that appear in b in the same order, marked down (a jumble of the same characters, or
 * Latin letters that merely occur somewhere, is not the same name).
 */
export function nameFit(a: string, b: string): number {
  const A = [...norm(a)];
  const B = [...norm(b)];
  if (!A.length || !B.length) return 0;
  if (B.join('').includes(A.join(''))) return 1;
  let prev = new Array<number>(B.length + 1).fill(0);
  for (const x of A) {
    const cur = [0];
    for (let j = 1; j <= B.length; j++) cur.push(x === B[j - 1] ? prev[j - 1] + 1 : Math.max(prev[j], cur[j - 1]));
    prev = cur;
  }
  return (prev[B.length] / A.length) * 0.8;
}

/** Artist and song-name guesses from a title like "蕭秉治Xiao Bing Chih [ 想悄悄住進你的靈魂 I'm So Into You ] Official MV | 電視劇《難哄》". */
export function parseTitle(title: string): { artists: string[]; songs: string[] } {
  const main = title.split(/[|｜]/)[0];
  const songs: string[] = [];
  for (const m of main.matchAll(BR_SONG)) {
    const inner = m[1].replace(NOISE, ' ').trim();
    if (!inner) continue;
    const c = cjk(inner);
    if (c) songs.push(c);
    const latin = inner.replace(/[㐀-鿿豈-﫿]+/g, ' ').replace(/\s+/g, ' ').trim();
    if (latin.length > 2) songs.push(latin);
  }
  let artistPart = main.replace(BR_SONG, ' ');
  let dashSong = '';
  const dash = artistPart.split(/\s[-–—]\s|[-–—]/);
  if (dash.length > 1) {
    artistPart = dash[0];
    dashSong = dash.slice(1).join(' ');
  }
  artistPart = artistPart.replace(/《.*?》|\(.*?\)|（.*?）/g, ' ').replace(NOISE, ' ').trim();
  if (dashSong) {
    const d = dashSong.replace(/《.*?》|\(.*?\)|（.*?）/g, ' ').replace(NOISE, ' ').trim();
    if (cjk(d)) songs.push(cjk(d));
    else if (d) songs.push(d);
  }
  const artists: string[] = [];
  if (cjk(artistPart)) artists.push(cjk(artistPart));
  const latinA = artistPart.replace(/[㐀-鿿豈-﫿]+/g, ' ').replace(/\s+/g, ' ').trim();
  if (latinA.length > 1) artists.push(latinA);
  // 《…》 is often a drama or album, but when nothing else names the song it is the song
  if (!songs.length) {
    const book = /《(.+?)》/.exec(main)?.[1]?.replace(NOISE, ' ').trim();
    if (book && cjk(book)) songs.push(cjk(book));
  }
  // no brackets and no dash: the whole cleaned title is all we have
  if (!songs.length) {
    const whole = main.replace(/《.*?》/g, ' ').replace(NOISE, ' ').replace(/\s+/g, ' ').trim();
    if (whole) songs.push(whole);
  }
  return { artists: [...new Set(artists)], songs: [...new Set(songs)] };
}

interface Cand {
  /** LRCLIB's own id of this lyric file */
  id?: number;
  artistName: string;
  trackName: string;
  duration: number;
  syncedLyrics: string | null;
  /** NetEase song id: its lyrics are fetched only if it wins */
  ne?: number;
}

/** Credits that some lyric files carry as timed lines (作词 : …): not to be sung. */
const CREDIT = /^\[[\d:.]+\]\s*(絃樂編寫|弦乐编写|配唱製作|配唱制作|作词|作詞|作曲|编曲|編曲|制作人|製作人|监制|監製|混音|母带|母帶|和声|和聲|录音|錄音|吉他|贝斯|貝斯|鼓|弦乐|弦樂|出品|发行|發行|OP|SP|Lyricist|Composer|Arranger|Producer)\s*[:：]/i;

/** Any "role : name" line whose role speaks of making the record (製作團隊 : …, 混音/母帶 : …, 製作人 Producer : …). */
const CREDIT2 = /^\[[\d:.]+\]\s*[^:：]{0,24}(製作|制作|混音|母帶|母带|錄音|录音|編曲|编曲|作詞|作词|作曲|監製|监制|統籌|统筹|企劃|企划|和聲|和声|吉他|鋼琴|钢琴|弦樂|弦乐|發行|发行|出品|Producer|Mixing|Mastering|Arrang|Lyric|Compos|Guitar|Studio|OP|SP)[^:：]{0,24}[:：]/i;

/** NetEase writes every credit as "role : name" with spaces round the colon (Bass : …, 詞 : …); and 【notices】. */
const CREDIT3 = /^\[[\d:.]+\]\s*(\S[^:：]{0,22}\s[:：]\s.*|【.*】)\s*$/;

/** Simplified → Traditional (Taiwan, with phrases); loaded only when a lyric needs it. */
let toTw: ((s: string) => string) | null = null;
async function traditional(text: string): Promise<string> {
  if (!toTw) {
    const { Converter } = await import('opencc-js/cn2t');
    toTw = Converter({ from: 'cn', to: 'twp' });
  }
  return toTw!(text);
}

async function tidy(lrc: string): Promise<string> {
  // drop credit lines and translations appended to a line ("…^English", "… / English")
  const lines = lrc
    .split('\n')
    .filter((l) => !CREDIT.test(l.trim()) && !CREDIT2.test(l.trim()) && !CREDIT3.test(l.trim()))
    .map((l) => l.replace(/\^.*$/, '').replace(/\s+\/\s+[A-Za-z].*$/, ''));
  return traditional(lines.join('\n'));
}

/** How well an LRCLIB answer fits: the song name must match; artist and length add confidence. */
export function scoreCand(c: Cand, artists: string[], songs: string[], videoDur: number, sureArtist = false): number {
  // the track name without its "(電視劇《…》插曲)" style notes
  const track = c.trackName.replace(/[(（].*?[)）]/g, ' ');
  let song = 0;
  for (const s of songs) song = Math.max(song, nameFit(s, track), nameFit(track, s) * 0.9);
  if (song < 0.6) return 0;
  let artist = 0;
  for (const a of artists) artist = Math.max(artist, nameFit(a, c.artistName));
  let sc = song * 3 + artist * 2;
  // the singer is known for sure and this is somebody else: most likely another song with the same
  // name (only an equally long recording can still pass)
  if (sureArtist && artists.length && artist < 0.5) sc -= 1.5;
  if (/various artists/i.test(c.artistName)) sc -= 0.5;
  // uploads named like videos ("【動態歌詞MV】", 『lyric quote』) are less reliable than the real track
  if (/[【『]|動態|动态|\bmv\b|歌詞版|歌词版|lyrics?/i.test(c.trackName)) sc -= 1;
  // an MV is usually as long as the song or longer (intro, story); much shorter means another version
  if (videoDur > 0 && c.duration > 0) {
    const d = videoDur - c.duration;
    if (d >= -8 && d <= 45) sc += Math.abs(d) <= 3 ? 1.5 : 1;
    else if (d < -20) sc -= 1.5;
  }
  return sc;
}

/** Answers already fetched (ten minutes): a second look at the same song asks nobody again. */
const memo = new Map<string, { at: number; p: Promise<unknown> }>();
function getJson<T>(url: string, alt?: string): Promise<T | null> {
  const hit = memo.get(url);
  if (hit && Date.now() - hit.at < 600000) return hit.p as Promise<T | null>;
  const one = async (u: string) => {
    // the lyric libraries that a browser page may not ask itself are asked by the extension, on this
    // computer (the site's own server does not fetch, keep or pass on lyrics)
    if (u.startsWith('/api/lyrics/')) {
      const r = await extLyrics(u.slice(5));
      return r && r.status === 200 ? (r.body as T) : null;
    }
    const r = await fetch(u);
    return r.ok ? ((await r.json()) as T) : null;
  };
  const p = one(url)
    .catch(() => null)
    // refused (the library limits how often one address may ask): asked through the extension instead
    .then((d) => d ?? (alt ? one(alt).catch(() => null) : null));
  memo.set(url, { at: Date.now(), p });
  void p.then((d) => d === null && memo.delete(url));
  return p;
}
const lrclib = (qs: string) => getJson<Cand[]>('https://lrclib.net/api/search?' + qs, '/api/lyrics/lrclib?' + qs);

/** Traditional → Simplified, for asking libraries that file songs under Simplified names. */
let toCn: ((s: string) => string) | null = null;
export async function simplified(text: string): Promise<string> {
  if (!toCn) {
    const { Converter } = await import('opencc-js/t2cn');
    toCn = Converter({ from: 'tw', to: 'cn' });
  }
  return toCn!(text);
}

/** A credit or a title line of a KTV lyric file (they are timed like lyrics, but nobody sings them). */
const KRC_CREDIT = /^.{0,24}[:：]|^\s*(词|曲|編曲|编曲|制作人|製作人|和声|和聲|录音|錄音|混音|母带|母帶|监制|監製|出品|发行|發行|OP|SP)\b|未经.*许可|著作权|版权|音乐人/i;

/**
 * KTV lyrics as text: credit lines out, Simplified → Traditional with every character keeping its own
 * time (a line whose length changes in conversion is converted piece by piece instead).
 */
async function tidyKrc(krc: string, songName: string): Promise<string> {
  await traditional('');
  const out: string[] = [];
  let seenLyric = false;
  for (const row of krc.split(/\r?\n/)) {
    const m = /^\s*(\[\d+,\d+\])(.*)$/.exec(row);
    if (!m) continue;
    const segs = [...m[2].matchAll(/(<\d+,\d+,-?\d+>)([^<]*)/g)].map((x) => ({ tag: x[1], text: x[2] }));
    const text = segs.map((x) => x.text).join('');
    if (!text.trim()) continue;
    // the title line ("晴天 - 周杰伦") and the credits come before the first sung line
    // notices ("未经授权不得翻唱") and whole-line remarks in brackets are not sung either
    if (/未[经經].{0,6}(授[权權]|[许許]可)|不得翻唱|版[权權]所有/.test(text) || /^\s*[(（【].*[)）】]\s*$/.test(text)) continue;
    if (!seenLyric && (KRC_CREDIT.test(text.trim()) || /\s[-–]\s/.test(text) || nameFit(songName, toTw!(text)) >= 0.99 || [...text.trim()].length <= 1)) continue;
    if (KRC_CREDIT.test(text.trim()) && /[:：]/.test(text)) continue;
    seenLyric = true;
    const conv = toTw!(text);
    if ([...conv].length === [...text].length) {
      const cs = [...conv];
      let i = 0;
      for (const sg of segs) {
        const n = [...sg.text].length;
        sg.text = cs.slice(i, i + n).join('');
        i += n;
      }
    } else for (const sg of segs) sg.text = toTw!(sg.text);
    out.push(m[1] + segs.map((x) => x.tag + x.text).join(''));
  }
  return out.join('\n');
}

interface KrcCand {
  id: string;
  key: string;
  artistName: string;
  trackName: string;
  duration: number;
}

/**
 * KTV lyrics (every character timed) for a song whose singer and name are known: the cut whose
 * recording is closest in length to the video. Null unless both the name and the singer match.
 */
export async function findKrc(artists: string[], songs: string[], videoDur: number, want: Lang | null = null): Promise<LrcHit | null> {
  if (!artists.length || !songs.length) return null;
  await traditional('');
  const seen = new Map<string, KrcCand>();
  for (const a of artists.slice(0, 2)) {
    for (const sName of songs.slice(0, 2)) {
      const q = await simplified(`${a} - ${sName}`);
      const d = await getJson<{ songs: KrcCand[] }>(`/api/lyrics/krc/search?q=${encodeURIComponent(q)}&dur=${Math.round(videoDur)}`);
      for (const c of d?.songs ?? []) seen.set(c.id, c);
    }
    if (seen.size) break;
  }
  const fit = [...seen.values()]
    .map((c) => {
      const track = toTw!(c.trackName).replace(/[(（].*?[)）]/g, ' ');
      const who = toTw!(c.artistName);
      const song = Math.max(...songs.map((x) => Math.max(nameFit(toTw!(x), track), nameFit(track, toTw!(x)) * 0.9)));
      const artist = Math.max(...artists.map((x) => Math.max(nameFit(toTw!(x), who), nameFit(who, toTw!(x)))));
      return { c, song, artist, off: videoDur > 0 && c.duration > 0 ? Math.abs(videoDur - c.duration) : 30 };
    })
    // (a clip of the song, a live cut or a remix is not the song; a file far shorter than the MV is a clip)
    .filter((x) => x.song >= 0.75 && x.artist >= 0.6 && !/live|现场|現場|伴奏|dj|remix|片段|铃声|鈴聲/i.test(x.c.trackName))
    .filter((x) => !(videoDur > 0) || (x.c.duration >= videoDur * 0.6 && x.c.duration <= videoDur * 1.25))
    .sort((x, y) => x.off - y.off);
  for (const { c } of fit.slice(0, 6)) {
    const got = await getJson<{ krc: string }>(`/api/lyrics/krc/${c.id}/${c.key}`);
    if (!got?.krc) continue;
    // the same song in another language (a Cantonese version of a Mandarin hit…) is not this MV's song
    if (langClash(want, c.trackName, krcWords(got.krc))) continue;
    const text = await tidyKrc(got.krc, songs[0]);
    if (text.split('\n').length < 8) continue;
    return { lrc: text, name: `${toTw!(c.artistName)} – ${toTw!(c.trackName)}（KTV 逐字）`, duration: c.duration || 0, count: fit.length, ref: `K:${c.id}:${c.key}`, head: krcHead(got.krc) };
  }
  return null;
}

export async function findLyrics(videoTitle: string, videoDur = 0, hint?: SongHint, skip = 0, want: Lang | null = wantLang(videoTitle)): Promise<LrcHit | null> {
  // a file in another language than the MV is passed over: the next one is tried (a few at most)
  for (let k = skip; k < skip + 4; k++) {
    const h = await findOne(videoTitle, videoDur, hint, k, want);
    if (!h || !hitClash(h, want)) return h;
  }
  return null;
}

/** True when a lyric file is in another language than the MV (see core/lang). */
export function hitClash(h: LrcHit, want: Lang | null): boolean {
  return langClash(want, h.name + ' ' + (h.head ?? ''), h.lrc);
}

/** The words of a KTV file (its timing tags taken out), title line included. */
function krcWords(krc: string): string {
  return krc
    .split(/\r?\n/)
    .filter((r) => /^\s*\[\d+,\d+\]/.test(r))
    .map((r) => r.replace(/\[[^\]]*\]|<[^>]*>/g, ''))
    .join('\n');
}
function krcHead(krc: string): string {
  return krcWords(krc).split('\n').find((l) => l.trim()) ?? '';
}

async function findOne(videoTitle: string, videoDur: number, hint: SongHint | undefined, skip: number, want: Lang | null): Promise<LrcHit | null> {
  // first choice: KTV lyrics, every character timed (the other files only say when a line starts)
  if (skip === 0) {
    const p = parseTitle(videoTitle);
    const known = hint && !/various artists|群星|合輯/i.test(hint.artist) ? nameForms(hint.artist) : [];
    const k = await findKrc(hint ? [...new Set([...known, ...p.artists])] : p.artists, hint ? nameForms(hint.name) : p.songs, videoDur, want).catch(() => null);
    if (k) return k;
  }
  const hit = await search(videoTitle, videoDur, hint, skip);
  if (hit || !hint) return hit;
  // nothing under the chart's singer and name: the wider search by title, as for a pasted link
  // ...but only an answer that carries this song's name: better no lyrics than another song's
  const mine = (h: LrcHit | null) => (h && nameForms(hint.name).some((n) => nameFit(n, h.name) >= 0.64) ? h : null);
  return (
    mine(await search(`${hint.name} · ${hint.artist}`, videoDur, undefined, skip)) ??
    (videoTitle.includes(' · ') ? null : mine(await search(videoTitle, videoDur, undefined, skip)))
  );
}

async function search(videoTitle: string, videoDur: number, hint: SongHint | undefined, skip: number): Promise<LrcHit | null> {
  const parsed = parseTitle(videoTitle);
  // a song from the charts: its singer and name are known, the MV title only adds spellings
  // "Various Artists" names nobody: such a song is found by its name alone
  const known = hint && !/various artists|群星|合輯/i.test(hint.artist) ? nameForms(hint.artist) : [];
  // the MV's title often has the singer's other spelling (Jay Chou); the chart's own "name · singer" string has nothing new
  const extra = hint && videoTitle.includes(' · ') ? [] : parsed.artists;
  const artists = hint ? [...new Set([...known, ...extra])] : parsed.artists;
  const songs = hint ? nameForms(hint.name) : parsed.songs;
  const queries: string[] = [];
  for (const s of songs) {
    for (const a of artists) queries.push(`${a} ${s}`);
    queries.push(s);
  }
  const uniq = [...new Set(queries)];
  const seen = new Map<string, Cand>();
  // source 1: LRCLIB (free, public, many languages)
  const take = (list: Cand[] | null) => {
    for (const c of list ?? []) if (c.syncedLyrics) seen.set(`L|${c.artistName}|${c.trackName}|${c.duration}`, c);
  };
  if (hint && known.length) take(await lrclib(`track_name=${encodeURIComponent(songs[0])}&artist_name=${encodeURIComponent(known[0])}`));
  for (const q of uniq.slice(0, 4)) {
    if (seen.size >= 8) break;
    take(await lrclib('q=' + encodeURIComponent(q)));
  }
  // compare in Traditional Chinese: 貓/猫, 膽/胆 must count as the same character
  await traditional('');
  const tw = (c: Cand): Cand => ({ ...c, trackName: toTw!(c.trackName), artistName: toTw!(c.artistName) });
  const ranked = () =>
    [...seen.values()]
      .map((c) => ({ c, sc: scoreCand(tw(c), artists.map(toTw!), songs.map(toTw!), videoDur, known.length > 0) }))
      .filter((x) => x.sc >= 2.2)
      .sort((a, b) => b.sc - a.sc);
  let list = ranked();
  // source 2: NetEase Cloud Music through our server (most Mandarin, Taiwanese and Cantonese songs)
  // (also when the best so far is another cut: much longer or shorter than this MV)
  const offLen = (c: Cand) => videoDur > 0 && c.duration > 0 && (videoDur - c.duration < -8 || videoDur - c.duration > 45);
  if (!list.length || list[0].sc < 3.5 || offLen(list[0].c)) {
    for (const q of uniq.slice(0, 2)) {
      const d = await getJson<{ songs: { id: number; trackName: string; artistName: string; duration: number }[] }>('/api/lyrics/search?q=' + encodeURIComponent(q));
      for (const x of d?.songs ?? []) seen.set(`N|${x.id}`, { ...x, syncedLyrics: null, ne: x.id });
    }
    list = ranked();
  }
  // the best matches that really have timed lyrics (some entries have none, or only a few lines)
  const good: { lrc: string; c: Cand }[] = [];
  const texts = new Set<string>();
  for (const { c } of list.slice(0, 6)) {
    let lrc = c.syncedLyrics;
    if (c.ne) {
      lrc = (await getJson<{ lrc: string }>('/api/lyrics/163/' + c.ne))?.lrc ?? '';
    }
    if (!lrc || (lrc.match(/\[\d+:\d+/g) ?? []).length < 8) continue;
    // the same file under two names is one choice, not two
    const sig = `${Math.round(c.duration)}|${lrc.replace(/\[[^\]]*\]|\s/g, '').slice(0, 60)}`;
    if (texts.has(sig)) continue;
    texts.add(sig);
    good.push({ lrc, c });
    if (good.length > skip + 2) break;
  }
  if (!good.length) return null; // nothing that is clearly this song: better no lyrics than wrong ones
  const { lrc, c } = good[skip % good.length];
  const t = tw(c);
  const ref = c.ne ? `N:${c.ne}` : c.id ? `L:${c.id}` : undefined;
  return { lrc: await tidy(lrc), name: `${t.artistName} – ${t.trackName}`, duration: c.duration || 0, count: good.length, ref };
}

/** The lyric file a shared song sheet points at (see LrcHit.ref). */
export async function lyricsByRef(ref: string, name: string, duration: number): Promise<LrcHit | null> {
  const id = ref.slice(2);
  let lrc = '';
  if (ref.startsWith('K:')) {
    const [, kid, key] = ref.split(':');
    if (!/^\d+$/.test(kid) || !/^[0-9A-Fa-f]+$/.test(key ?? '')) return null;
    const got = await getJson<{ krc: string }>(`/api/lyrics/krc/${kid}/${key}`);
    const text = got?.krc ? await tidyKrc(got.krc, name.split(' – ').pop() ?? name) : '';
    return text.split('\n').length >= 8 ? { lrc: text, name, duration, count: 1, ref, head: krcHead(got!.krc) } : null;
  }
  if (ref.startsWith('L:')) lrc = (await getJson<Cand>('https://lrclib.net/api/get/' + id, '/api/lyrics/lrclibid/' + id))?.syncedLyrics ?? '';
  else if (ref.startsWith('N:')) lrc = (await getJson<{ lrc: string }>('/api/lyrics/163/' + id))?.lrc ?? '';
  if ((lrc.match(/\[\d+:\d+/g) ?? []).length < 8) return null;
  return { lrc: await tidy(lrc), name, duration, count: 1, ref };
}
