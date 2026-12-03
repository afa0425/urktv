// Serves the static site from Workers KV (keys are paths without the leading slash).
const TYPES = {
  html: 'text/html; charset=utf-8', js: 'text/javascript; charset=utf-8', mjs: 'text/javascript; charset=utf-8',
  css: 'text/css; charset=utf-8', json: 'application/json; charset=utf-8', wasm: 'application/wasm',
  mp3: 'audio/mpeg', png: 'image/png', svg: 'image/svg+xml', onnx: 'application/octet-stream', txt: 'text/plain; charset=utf-8',
};
// ---------- shared song library: guide notes + lyric timing only, never audio ----------
const SLUG = /^[a-z0-9][a-z0-9-]{0,63}$/;
const VIDEO = /^[A-Za-z0-9_-]{11}$/;
const MAX_SONG = 600 * 1024; // a song file is notes, lyrics and a pitch curve: well under this

const json = (data, status = 200) =>
  new Response(JSON.stringify(data), { status, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-store' } });

function checkSong(p) {
  if (!p || typeof p !== 'object') return 'not a song';
  if (p.audio) return 'audio is not accepted: notes and lyrics only';
  if (!SLUG.test(p.slug || '')) return 'slug: lowercase letters, digits and dashes';
  if (typeof p.title !== 'string' || !p.title.trim() || p.title.length > 120) return 'title';
  if (p.artist != null && (typeof p.artist !== 'string' || p.artist.length > 120)) return 'artist';
  if (!p.video || !VIDEO.test(p.video.id || '') || typeof (p.video.offset ?? 0) !== 'number') return 'video: a YouTube id';
  if (!Array.isArray(p.notes) || p.notes.length < 10 || p.notes.length > 5000) return 'notes';
  for (const n of p.notes) if (!(n && n.e > n.s && n.s >= 0 && n.m > 20 && n.m < 110)) return 'a note is invalid';
  if (!Array.isArray(p.lyrics) || p.lyrics.length > 400) return 'lyrics';
  return null;
}


// ---------- rooms: sing together / watch live. One Durable Object per room code ----------
// The room only keeps who is in it, the song queue, the shared clock and chat; it relays WebRTC
// signalling. Voices and cameras go browser to browser; every member plays the MV on their own
// YouTube player (the MV itself is never re-streamed).
const ROOM_CODE = /^[A-Z0-9]{4,8}$/;
const clean = (s, n) => String(s ?? '').replace(/[\u0000-\u001f]/g, '').slice(0, n);

export class Room {
  constructor(state) {
    this.state = state;
    this.socks = new Map(); // id -> { ws, name, role, cam }
    this.queue = [];
    this.now = null; // { videoId, title, singer, singerName, startAt, pausedAt }
    this.chat = [];
    this.seq = 0;
  }
  async fetch(req) {
    if (req.headers.get('upgrade') !== 'websocket') return new Response('websocket only', { status: 426 });
    const [client, server] = Object.values(new WebSocketPair());
    server.accept();
    const id = 'u' + (++this.seq).toString(36) + Math.random().toString(36).slice(2, 6);
    this.socks.set(id, { ws: server, name: '', role: 'watch', cam: false, joined: false });
    server.addEventListener('message', (e) => this.onMsg(id, e.data));
    const bye = () => this.leave(id);
    server.addEventListener('close', bye);
    server.addEventListener('error', bye);
    server.send(JSON.stringify({ type: 'hello', id, server: Date.now() }));
    return new Response(null, { status: 101, webSocket: client });
  }
  send(id, m) {
    try {
      this.socks.get(id)?.ws.send(JSON.stringify(m));
    } catch {}
  }
  all(m, except) {
    const s = JSON.stringify(m);
    for (const [id, u] of this.socks) if (id !== except && u.joined) try { u.ws.send(s); } catch {}
  }
  snapshot() {
    const members = [...this.socks].filter(([, u]) => u.joined).map(([id, u]) => ({ id, name: u.name, role: u.role, cam: u.cam }));
    return { type: 'state', members, queue: this.queue, now: this.now, server: Date.now() };
  }
  broadcast() {
    this.all(this.snapshot());
  }
  leave(id) {
    const u = this.socks.get(id);
    if (!u) return;
    this.socks.delete(id);
    if (this.now && this.now.singer === id) this.nextSong();
    this.all({ type: 'left', id });
    this.broadcast();
  }
  nextSong() {
    const n = this.queue.shift();
    this.now = n ? { ...n, singer: n.by, singerName: n.byName, startAt: Date.now() + 4000, pausedAt: null } : null;
  }
  onMsg(id, raw) {
    let m;
    try {
      m = JSON.parse(raw);
    } catch {
      return;
    }
    const u = this.socks.get(id);
    if (!u) return;
    switch (m.type) {
      case 'ping':
        return this.send(id, { type: 'pong', t0: m.t0, server: Date.now() });
      case 'join':
        if (this.socks.size > 30) return this.send(id, { type: 'full' });
        u.name = clean(m.name, 20) || '歌手';
        u.role = m.role === 'sing' ? 'sing' : 'watch';
        u.cam = !!m.cam;
        u.joined = true;
        this.send(id, { type: 'chatlog', chat: this.chat });
        this.all({ type: 'joined', id, name: u.name, role: u.role }, id);
        return this.broadcast();
      case 'cam':
        u.cam = !!m.on;
        return this.broadcast();
      case 'chat': {
        const c = { from: u.name, text: clean(m.text, 200), at: Date.now() };
        if (!c.text.trim()) return;
        this.chat = [...this.chat.slice(-49), c];
        return this.all({ type: 'chat', ...c });
      }
      case 'react':
        return this.all({ type: 'react', from: u.name, emoji: clean(m.emoji, 8) });
      case 'queue': {
        if (!/^[A-Za-z0-9_-]{11}$/.test(m.videoId || '') || this.queue.length >= 50) return;
        this.queue.push({ videoId: m.videoId, title: clean(m.title, 120), by: id, byName: u.name });
        if (!this.now) this.nextSong();
        return this.broadcast();
      }
      case 'unqueue':
        this.queue = this.queue.filter((q, i) => !(i === m.index && (q.by === id || this.now?.singer === id)));
        return this.broadcast();
      case 'next':
        if (this.now && this.now.singer !== id && this.socks.has(this.now.singer)) return; // only the singer skips (or anyone if they left)
        this.nextSong();
        return this.broadcast();
      case 'ended':
        if (this.now && this.now.singer === id) {
          this.nextSong();
          this.broadcast();
        }
        return;
      case 'pause':
      case 'resume':
      case 'seek': {
        if (!this.now || this.now.singer !== id) return; // the singer controls the song
        const t = Date.now();
        const pos = this.now.pausedAt ?? (t - this.now.startAt) / 1000;
        if (m.type === 'pause') this.now.pausedAt = pos;
        if (m.type === 'resume') {
          this.now.startAt = t - (this.now.pausedAt ?? pos) * 1000;
          this.now.pausedAt = null;
        }
        if (m.type === 'seek') {
          const to = Math.max(0, +m.t || 0);
          if (this.now.pausedAt !== null) this.now.pausedAt = to;
          else this.now.startAt = t - to * 1000;
        }
        return this.broadcast();
      }
      case 'signal':
        // WebRTC offer / answer / ICE between two members
        if (this.socks.has(m.to)) this.send(m.to, { type: 'signal', from: id, data: m.data });
        return;
    }
  }
}

async function roomSocket(req, env, code) {
  if (!env.ROOMS) return json({ error: 'rooms not configured' }, 503);
  if (!ROOM_CODE.test(code)) return json({ error: 'bad room code' }, 400);
  return env.ROOMS.get(env.ROOMS.idFromName(code)).fetch(req);
}


// ---------- lyrics from NetEase Cloud Music (a second source after LRCLIB): search and timed LRC ----------
// The browser cannot call it (no CORS); the Worker asks and caches the answer for a day.
const NE_H = { Referer: 'https://music.163.com/', 'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)' };
async function cached(req, make) {
  const cache = caches.default;
  const hit = await cache.match(req);
  if (hit) return hit;
  const res = await make();
  if (res.ok) {
    const r = new Response(res.body, res);
    r.headers.set('cache-control', 'public, max-age=86400');
    await cache.put(req, r.clone());
    return r;
  }
  return res;
}
async function lyricsApi(req, url, path) {
  if (path === 'lyrics/search') {
    const q = (url.searchParams.get('q') || '').slice(0, 100);
    if (!q.trim()) return json({ songs: [] });
    return cached(new Request(url.toString()), async () => {
      const r = await fetch('https://music.163.com/api/cloudsearch/pc', {
        method: 'POST',
        headers: { ...NE_H, 'content-type': 'application/x-www-form-urlencoded' },
        body: new URLSearchParams({ s: q, type: '1', limit: '6' }),
      });
      if (!r.ok) return json({ songs: [] }, 502);
      const d = await r.json();
      const songs = (d?.result?.songs || []).map((s) => ({
        id: s.id,
        trackName: s.name,
        artistName: (s.ar || []).map((a) => a.name).join(', '),
        duration: Math.round((s.dt || 0) / 1000),
      }));
      return json({ songs });
    });
  }
  if (path === 'lyrics/lrclib') {
    // the public lyric library limits how often one address may ask: answers are kept a day and shared
    const qs = new URLSearchParams();
    for (const k of ['q', 'track_name', 'artist_name']) {
      const v = (url.searchParams.get(k) || '').slice(0, 100);
      if (v.trim()) qs.set(k, v);
    }
    if (![...qs.keys()].length) return json([]);
    return cached(new Request(`${url.origin}/api/lyrics/lrclib?${qs}`), async () => {
      const r = await fetch('https://lrclib.net/api/search?' + qs, { headers: { 'User-Agent': 'URKTV (karaoke site; lyrics lookup)' } });
      if (!r.ok) return json([], r.status === 429 ? 429 : 502);
      return json(await r.json());
    });
  }
  // Kugou's KTV lyrics: every character has its own time (KRC). Searched by "singer - song" (Simplified)
  // and the length of the recording, so the cut that is as long as the MV can be chosen.
  if (path === 'lyrics/krc/search') {
    const q = (url.searchParams.get('q') || '').slice(0, 100);
    const dur = Math.max(0, Math.min(1200, Number(url.searchParams.get('dur')) || 0));
    if (!q.trim()) return json({ songs: [] });
    return cached(new Request(`${url.origin}/api/lyrics/krc/search?q=${encodeURIComponent(q)}&dur=${Math.round(dur)}`), async () => {
      const r = await fetch(`https://krcs.kugou.com/search?ver=1&man=yes&client=mobi&keyword=${encodeURIComponent(q)}${dur ? '&duration=' + Math.round(dur * 1000) : ''}&hash=`, { headers: { 'User-Agent': NE_H['User-Agent'] } });
      if (!r.ok) return json({ songs: [] }, 502);
      const d = await r.json();
      const songs = (d?.candidates || []).slice(0, 20).map((c) => ({ id: String(c.id), key: String(c.accesskey), artistName: c.singer || '', trackName: c.song || '', duration: Math.round((c.duration || 0) / 100) / 10 }));
      return json({ songs });
    });
  }
  const kg = /^lyrics\/krc\/(\d{1,12})\/([0-9A-Fa-f]{8,64})$/.exec(path);
  if (kg) {
    return cached(new Request(url.toString()), async () => {
      const r = await fetch(`https://lyrics.kugou.com/download?ver=1&client=pc&id=${kg[1]}&accesskey=${kg[2]}&fmt=krc&charset=utf8`, { headers: { 'User-Agent': NE_H['User-Agent'] } });
      if (!r.ok) return json({ krc: '' }, 502);
      const d = await r.json();
      if (!d?.content) return json({ krc: '' }, 404);
      // base64 -> skip "krc1" -> XOR with the well-known key -> inflate
      const bin = atob(d.content);
      const KEY = [64, 71, 97, 119, 94, 50, 116, 71, 81, 54, 49, 45, 206, 210, 110, 105];
      const buf = new Uint8Array(Math.max(0, bin.length - 4));
      for (let i = 4; i < bin.length; i++) buf[i - 4] = bin.charCodeAt(i) ^ KEY[(i - 4) % 16];
      try {
        const text = await new Response(new Blob([buf]).stream().pipeThrough(new DecompressionStream('deflate'))).text();
        return json({ krc: text });
      } catch {
        return json({ krc: '' }, 502);
      }
    });
  }
  const li = /^lyrics\/lrclibid\/(\d{1,12})$/.exec(path);
  if (li) {
    return cached(new Request(url.toString()), async () => {
      const r = await fetch('https://lrclib.net/api/get/' + li[1], { headers: { 'User-Agent': 'URKTV (karaoke site; lyrics lookup)' } });
      if (!r.ok) return json(null, r.status === 429 ? 429 : 502);
      return json(await r.json());
    });
  }
  const m = /^lyrics\/163\/(\d{1,15})$/.exec(path);
  if (m) {
    return cached(new Request(url.toString()), async () => {
      const r = await fetch(`https://music.163.com/api/song/lyric?id=${m[1]}&lv=1&tv=-1`, { headers: NE_H });
      if (!r.ok) return json({ lrc: '' }, 502);
      const d = await r.json();
      return json({ lrc: d?.lrc?.lyric || '' });
    });
  }
  return null;
}

// ---------- song sheets: what singers' own computers worked out for an MV, shared with everyone ----------
// A sheet is data about a video, never sound: which public lyric file fits it and by how many seconds
// it must be shifted, and the pitch of the sung melody (the gray bars). Worked out once, used by all.
const REF = /^(?:[LN]:\d{1,15}|K:\d{1,12}:[0-9A-Fa-f]{8,64})$/;
const median = (a) => {
  const s = [...a].sort((x, y) => x - y);
  return s.length ? s[s.length >> 1] : 0;
};
/** The lyric file most singers settled on, and where they put it. */
function sheetView(sh) {
  let best = null;
  for (const [ref, l] of Object.entries(sh.lyrs || {})) {
    const man = l.offs.filter((o) => o.how === 'manual');
    const weight = man.length * 2 + (l.offs.length - man.length);
    if (!best || weight > best.weight) best = { ref, name: l.name, dur: l.dur, off: median((man.length ? man : l.offs).map((o) => o.o)), votes: l.offs.length, sure: man.length > 0, weight };
  }
  if (best) delete best.weight;
  // where the AI heard each character of the chosen lyric file (centiseconds of the video), line by line
  // (the chosen file's; else the newest: a song from our lists has its lyric file chosen in advance, nobody votes on it)
  const faRef = best && sh.fa && sh.fa[best.ref] ? best.ref : Object.keys(sh.fa || {}).sort((x, y) => sh.fa[y].at - sh.fa[x].at)[0];
  const fa = faRef ? { ref: faRef, lines: sh.fa[faRef].lines } : null;
  return { lyr: best, bars: sh.bars || null, fa };
}
async function sheetApi(req, env, id) {
  const key = 'sheet:' + id;
  if (req.method === 'GET') {
    const sh = await env.SONGS.get(key, { type: 'json' });
    if (!sh) return new Response('null', { status: 200, headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'public, max-age=120' } });
    return new Response(JSON.stringify(sheetView(sh)), { headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'public, max-age=60' } });
  }
  if (req.method !== 'POST') return json({ error: 'method' }, 405);
  const body = await req.text();
  if (body.length > 200 * 1024) return json({ error: 'too large' }, 413);
  let p;
  try {
    p = JSON.parse(body);
  } catch {
    return json({ error: 'not JSON' }, 400);
  }
  if (!p || typeof p !== 'object' || p.audio) return json({ error: 'a sheet is lyric timing and pitch only' }, 400);
  const sh = (await env.SONGS.get(key, { type: 'json' })) || { lyrs: {}, bars: null };
  let changed = false;
  const l = p.lyr;
  if (l) {
    if (!REF.test(l.ref || '') || typeof l.off !== 'number' || !(Math.abs(l.off) <= 600)) return json({ error: 'lyr' }, 400);
    const cur = (sh.lyrs[l.ref] ||= { name: clean(l.name, 160), dur: Number(l.dur) || 0, offs: [] });
    cur.offs.push({ o: Math.round(l.off * 100) / 100, how: l.how === 'manual' ? 'manual' : 'auto', at: Date.now() });
    cur.offs = cur.offs.slice(-9);
    // a handful of lyric files per video at most: the least used goes
    const refs = Object.keys(sh.lyrs);
    if (refs.length > 4) delete sh.lyrs[refs.sort((a, b) => sh.lyrs[a].offs.length - sh.lyrs[b].offs.length)[0]];
    changed = true;
  }
  const f = p.fa;
  if (f) {
    // per line: the start of each character in centiseconds of the video (numbers only, no words)
    const lines = f.lines;
    const ok = REF.test(f.ref || '') && lines && typeof lines === 'object' && Object.keys(lines).length <= 400 &&
      Object.entries(lines).every(([k, v]) => /^\d{1,3}$/.test(k) && Array.isArray(v) && v.length <= 120 && v.every((x) => Number.isInteger(x) && x >= 0 && x <= 360000));
    if (!ok) return json({ error: 'fa' }, 400);
    sh.fa ||= {};
    const cur = (sh.fa[f.ref] ||= { lines: {}, at: 0 });
    Object.assign(cur.lines, lines);
    cur.at = Date.now();
    // the lyric files no longer chosen for this video go
    const keep = Object.keys(sh.fa).sort((x, y) => sh.fa[y].at - sh.fa[x].at).slice(0, 3);
    for (const r of Object.keys(sh.fa)) if (!keep.includes(r)) delete sh.fa[r];
    changed = true;
  }
  const b = p.bars;
  if (b) {
    const ok = typeof b.data === 'string' && b.data.length > 400 && b.data.length < 160 * 1024 && /^[A-Za-z0-9+/=]+$/.test(b.data) &&
      b.hop > 0.005 && b.hop < 0.1 && Number.isInteger(b.k0) && b.k0 > -100 && b.k0 < 100000 && [1, 2].includes(b.q) && b.cover > 0 && b.cover <= 1.05;
    if (!ok) return json({ error: 'bars' }, 400);
    const old = sh.bars;
    // a better model wins; the same model wins when it has heard clearly more of the song
    if (!old || b.q > old.q || (b.q === old.q && b.cover > old.cover + 0.05)) {
      sh.bars = { hop: b.hop, k0: b.k0, q: b.q, cover: Math.round(b.cover * 100) / 100, data: b.data, at: Date.now() };
      changed = true;
    }
  }
  if (changed) await env.SONGS.put(key, JSON.stringify(sh));
  return json({ ok: true, saved: changed });
}

async function api(req, env, url) {
  const path = url.pathname.replace(/^\/api\/?/, '');
  const rm = /^room\/([A-Za-z0-9]+)$/.exec(path);
  if (rm) return roomSocket(req, env, rm[1].toUpperCase());
  if (path.startsWith('lyrics/') && req.method === 'GET') {
    const r = await lyricsApi(req, url, path);
    if (r) return r;
  }
  if (!env.SONGS) return json({ error: 'song library not configured' }, 503);
  // what a singer's page measured about lyric timing (numbers only: no sound, no account). Kept: the last 80.
  if (path === 'diag' && req.method === 'POST') {
    const body = await req.text();
    if (body.length > 24 * 1024) return json({ error: 'too large' }, 413);
    let d;
    try {
      d = JSON.parse(body);
    } catch {
      return json({ error: 'not JSON' }, 400);
    }
    const list = (await env.SONGS.get('diag:list', { type: 'json' })) || [];
    list.push({ at: new Date().toISOString(), ...d });
    await env.SONGS.put('diag:list', JSON.stringify(list.slice(-80)));
    return json({ ok: true });
  }
  if (path === 'diag' && req.method === 'GET') {
    if (!env.DIAG_KEY || req.headers.get('x-diag-key') !== env.DIAG_KEY) return json({ error: 'forbidden' }, 403);
    return json((await env.SONGS.get('diag:list', { type: 'json' })) || []);
  }
  const sm = /^sheet\/([A-Za-z0-9_-]{11})$/.exec(path);
  if (sm) return sheetApi(req, env, sm[1]);
  // list
  if (path === 'songs' && req.method === 'GET') {
    const idx = (await env.SONGS.get('index', { type: 'json' })) || { songs: [] };
    return json(idx);
  }
  const m = /^songs\/([a-z0-9-]+)$/.exec(path);
  if (m && req.method === 'GET') {
    const song = await env.SONGS.get('song:' + m[1]);
    return song ? new Response(song, { headers: { 'content-type': 'application/json; charset=utf-8', 'cache-control': 'no-cache' } }) : json({ error: 'not found' }, 404);
  }
  // upload (the importer sends notes + lyric timing; the audio stays on the importer's computer)
  if (path === 'songs' && req.method === 'POST') {
    // only importers with the upload key may add songs (the site itself is open)
    if (env.UPLOAD_KEY && req.headers.get('x-upload-key') !== env.UPLOAD_KEY) return json({ error: 'upload key required' }, 403);
    const body = await req.text();
    if (body.length > MAX_SONG) return json({ error: 'too large' }, 413);
    let p;
    try {
      p = JSON.parse(body);
    } catch {
      return json({ error: 'not JSON' }, 400);
    }
    const bad = checkSong(p);
    if (bad) return json({ error: bad }, 400);
    if (!p.rights) return json({ error: 'confirm you have the right to use this content (rights: true)' }, 400);
    const pkg = { ...p, audio: false, rights: undefined, uploadedAt: new Date().toISOString() };
    await env.SONGS.put('song:' + p.slug, JSON.stringify(pkg));
    const idx = (await env.SONGS.get('index', { type: 'json' })) || { songs: [] };
    const entry = {
      slug: p.slug, title: p.title, artist: p.artist || '', duration: p.duration || 0, video: p.video.id,
      key: p.key || null, highest: (p.range && p.range.highest) || null, notes: p.notes.length, lines: p.lyrics.length,
      updatedAt: pkg.uploadedAt,
    };
    idx.songs = [entry, ...idx.songs.filter((x) => x.slug !== p.slug)];
    await env.SONGS.put('index', JSON.stringify(idx));
    return json({ ok: true, slug: p.slug, songs: idx.songs.length });
  }
  // problem reports, and takedown for copyright requests (admin only)
  if (path === 'report' && req.method === 'POST') {
    let r;
    try {
      r = await req.json();
    } catch {
      return json({ error: 'not JSON' }, 400);
    }
    if (!SLUG.test(r.slug || '')) return json({ error: 'slug' }, 400);
    const key = 'reports:' + r.slug;
    const list = (await env.SONGS.get(key, { type: 'json' })) || [];
    list.push({ at: new Date().toISOString(), issue: String(r.issue || '').slice(0, 40), note: String(r.note || '').slice(0, 500), t: Number(r.t) || null });
    await env.SONGS.put(key, JSON.stringify(list.slice(-200)));
    return json({ ok: true });
  }
  const del = /^songs\/([a-z0-9-]+)$/.exec(path);
  if (del && req.method === 'DELETE') {
    if (!env.ADMIN_KEY || req.headers.get('x-admin-key') !== env.ADMIN_KEY) return json({ error: 'forbidden' }, 403);
    await env.SONGS.delete('song:' + del[1]);
    const idx = (await env.SONGS.get('index', { type: 'json' })) || { songs: [] };
    idx.songs = idx.songs.filter((x) => x.slug !== del[1]);
    await env.SONGS.put('index', JSON.stringify(idx));
    return json({ ok: true, removed: del[1] });
  }
  return json({ error: 'not found' }, 404);
}

// Private for now: HTTP Basic auth with the SITE_USER / SITE_PASS Worker secrets.
function authorized(req, env) {
  if (!env.SITE_PASS) return true;
  const h = req.headers.get('authorization') || '';
  if (!h.startsWith('Basic ')) return false;
  let pair = '';
  try {
    pair = atob(h.slice(6));
  } catch {
    return false;
  }
  const i = pair.indexOf(':');
  const user = pair.slice(0, i);
  const pass = pair.slice(i + 1);
  // constant-time-ish compare
  const want = `${env.SITE_USER || 'urktv'}:${env.SITE_PASS}`;
  const got = `${user}:${pass}`;
  let diff = want.length ^ got.length;
  for (let k = 0; k < Math.max(want.length, got.length); k++) diff |= (want.charCodeAt(k) || 0) ^ (got.charCodeAt(k) || 0);
  return diff === 0;
}

export default {
  async fetch(req, env) {
    if (!authorized(req, env)) {
      return new Response('需要登入 / Login required', {
        status: 401,
        headers: { 'www-authenticate': 'Basic realm="URKTV", charset="UTF-8"', 'cache-control': 'no-store' },
      });
    }
    const url = new URL(req.url);
    if (url.pathname.startsWith('/api/')) return api(req, env, url);
    let key = decodeURIComponent(url.pathname.replace(/^\/+/, ''));
    if (key === '' || key.endsWith('/')) key += 'index.html';
    if (key === 'robots.txt') return new Response('User-agent: *\nDisallow: /\n', { headers: { 'content-type': 'text/plain' } });
    const ttl = key.startsWith('assets/') || key.startsWith('models/') ? 3600 : 60; // pages and small files: fresh within a minute
    let { value, metadata } = await env.SITE.getWithMetadata(key, { type: 'arrayBuffer', cacheTtl: ttl });
    if (value === null && !key.includes('.')) {
      key = 'index.html';
      ({ value, metadata } = await env.SITE.getWithMetadata(key, { type: 'arrayBuffer', cacheTtl: 60 }));
    }
    // a big file (an AI model) is kept in parts of 20 MB: hand them out one after the other as one file
    let parts = null;
    if (value === null && key.includes('.')) {
      const man = await env.SITE.get(key + '.parts.json', { type: 'json', cacheTtl: ttl });
      if (man && man.parts > 0) parts = man;
    }
    if (value === null && !parts) return new Response('Not found', { status: 404 });
    const ext = key.split('.').pop().toLowerCase();
    const h = new Headers({ 'content-type': TYPES[ext] || 'application/octet-stream' });
    h.set('cache-control', key.startsWith('assets/') ? 'private, max-age=31536000, immutable' : key.startsWith('models/') ? 'private, max-age=2592000' : 'no-cache');
    h.set('x-robots-tag', 'noindex, nofollow');
    if (key === 'import.html' || key === 'bench.html') {
      // the import page runs cross-origin isolated (multi-threaded AI)
      h.set('cross-origin-opener-policy', 'same-origin');
      h.set('cross-origin-embedder-policy', 'require-corp');
    } else if (!key.endsWith('.html')) {
      h.set('cross-origin-embedder-policy', 'require-corp');
    }
    // range requests for audio seeking
    const range = req.headers.get('range');
    if (range && ext === 'mp3') {
      const m = /bytes=(\d*)-(\d*)/.exec(range);
      const size = value.byteLength;
      const start = m && m[1] ? +m[1] : 0;
      const end = m && m[2] ? Math.min(+m[2], size - 1) : size - 1;
      h.set('content-range', `bytes ${start}-${end}/${size}`);
      h.set('accept-ranges', 'bytes');
      return new Response(value.slice(start, end + 1), { status: 206, headers: h });
    }
    if (parts) {
      h.set('content-length', String(parts.size));
      const name = key;
      let i = 0;
      const body = new ReadableStream({
        async pull(ctrl) {
          if (i >= parts.parts) return ctrl.close();
          const piece = await env.SITE.get(`${name}.part${i++}`, { type: 'arrayBuffer', cacheTtl: ttl });
          if (piece === null) return ctrl.error(new Error('missing part'));
          ctrl.enqueue(new Uint8Array(piece));
        },
      });
      return new Response(body, { headers: h });
    }
    return new Response(value, { headers: h });
  },
};
