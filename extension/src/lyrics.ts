// Lyrics, fetched by this computer for its own user, only after they asked for them on the song's
// page (the site's server never touches lyric text). Same answers as the site used to get from its
// server: NetEase search and LRC, LRCLIB, and Kugou's KTV lyrics (every character timed), which are
// unpacked here.
const json = (status: number, body: unknown) => ({ status, body });
const memo = new Map<string, { at: number; v: { status: number; body: unknown } }>();

export async function lyricsGet(path: string): Promise<{ status: number; body: unknown }> {
  const hit = memo.get(path);
  if (hit && Date.now() - hit.at < 3600e3) return hit.v;
  const v = await get(path).catch(() => json(502, null));
  if (v.status === 200) memo.set(path, { at: Date.now(), v });
  if (memo.size > 300) memo.delete(memo.keys().next().value!);
  return v;
}

async function get(path: string) {
  const url = new URL('https://x/' + path);
  const p = url.pathname.slice(1);
  if (p === 'lyrics/search') {
    const q = (url.searchParams.get('q') || '').slice(0, 100);
    if (!q.trim()) return json(200, { songs: [] });
    const r = await fetch('https://music.163.com/api/cloudsearch/pc', {
      method: 'POST',
      headers: { 'content-type': 'application/x-www-form-urlencoded' },
      body: new URLSearchParams({ s: q, type: '1', limit: '6' }),
    });
    if (!r.ok) return json(502, { songs: [] });
    const d = await r.json();
    const songs = (d?.result?.songs || []).map((s: any) => ({
      id: s.id,
      trackName: s.name,
      artistName: (s.ar || []).map((a: any) => a.name).join(', '),
      duration: Math.round((s.dt || 0) / 1000),
    }));
    return json(200, { songs });
  }
  if (p === 'lyrics/lrclib') {
    const qs = new URLSearchParams();
    for (const k of ['q', 'track_name', 'artist_name']) {
      const v = (url.searchParams.get(k) || '').slice(0, 100);
      if (v.trim()) qs.set(k, v);
    }
    if (![...qs.keys()].length) return json(200, []);
    const r = await fetch('https://lrclib.net/api/search?' + qs);
    return r.ok ? json(200, await r.json()) : json(r.status === 429 ? 429 : 502, []);
  }
  if (p === 'lyrics/krc/search') {
    const q = (url.searchParams.get('q') || '').slice(0, 100);
    const dur = Math.max(0, Math.min(1200, Number(url.searchParams.get('dur')) || 0));
    if (!q.trim()) return json(200, { songs: [] });
    const r = await fetch(`https://krcs.kugou.com/search?ver=1&man=yes&client=mobi&keyword=${encodeURIComponent(q)}${dur ? '&duration=' + Math.round(dur * 1000) : ''}&hash=`);
    if (!r.ok) return json(502, { songs: [] });
    const d = await r.json();
    const songs = (d?.candidates || []).slice(0, 20).map((c: any) => ({ id: String(c.id), key: String(c.accesskey), artistName: c.singer || '', trackName: c.song || '', duration: Math.round((c.duration || 0) / 100) / 10 }));
    return json(200, { songs });
  }
  const kg = /^lyrics\/krc\/(\d{1,12})\/([0-9A-Fa-f]{8,64})$/.exec(p);
  if (kg) {
    const r = await fetch(`https://lyrics.kugou.com/download?ver=1&client=pc&id=${kg[1]}&accesskey=${kg[2]}&fmt=krc&charset=utf8`);
    if (!r.ok) return json(502, { krc: '' });
    const d = await r.json();
    if (!d?.content) return json(404, { krc: '' });
    const bin = atob(d.content);
    const KEY = [64, 71, 97, 119, 94, 50, 116, 71, 81, 54, 49, 45, 206, 210, 110, 105];
    const buf = new Uint8Array(Math.max(0, bin.length - 4));
    for (let i = 4; i < bin.length; i++) buf[i - 4] = bin.charCodeAt(i) ^ KEY[(i - 4) % 16];
    const text = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('deflate'))).text();
    return json(200, { krc: text });
  }
  const li = /^lyrics\/lrclibid\/(\d{1,12})$/.exec(p);
  if (li) {
    const r = await fetch('https://lrclib.net/api/get/' + li[1]);
    return r.ok ? json(200, await r.json()) : json(r.status === 429 ? 429 : 502, null);
  }
  const ne = /^lyrics\/163\/(\d{1,15})$/.exec(p);
  if (ne) {
    const r = await fetch(`https://music.163.com/api/song/lyric?id=${ne[1]}&lv=1&tv=-1`);
    if (!r.ok) return json(502, { lrc: '' });
    const d = await r.json();
    return json(200, { lrc: d?.lrc?.lyric || '' });
  }
  return json(404, null);
}
