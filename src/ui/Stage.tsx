import { useEffect, useMemo, useRef, useState } from 'react';
import { MicPitch } from '../audio/mic';
import { midiName } from '../audio/pitch';
import { lineAt, parseChart, type Chart, type Note } from '../core/chart';
import { foldNear, FreeScorer, gradeOf, GuideScorer, type Difficulty, type ScoreExtras, type Scorer, type ScoreResult } from '../core/score';
import { charts, DEMO_ID, renameSong, settings, useStore, type SavedChart, type Song } from '../core/store';
import { demoChart, DualTransport, LocalTransport, SynthTransport, toUltraStar, YouTubeTransport, type Transport } from '../core/transport';
import { extPost, LEAD, LITE_AHEAD, useExtension } from '../core/extension';
import { MODELS } from '../separate/mdx';
import { MODEL_BASE, ORT_BASE } from '../separate/client';
import { runWorker } from '../separate/client';
import { fromInt16, getLocal, isLocal } from '../separate/db';
import { computeHighlights, isCatalog, loadCatalog, type Layered } from '../core/catalog';
import { LiveNotes, offsetBounds } from '../core/liveNotes';
import { ExtUpdate } from './ExtUpdate';
import { NewVersion } from './NewVersion';
import { Prep } from './Prep';
import { cheer } from './cheers';
import { playSfx, SFX, type SfxKind } from '../audio/sfx';
import { findKrc, findLyrics, hitClash, lyricsByRef, nameFormsOf, simplified, type LrcHit } from '../core/lyricsSearch';
import { wantLang } from '../core/lang';
import { AlignFrames, alignChars, alignPlan, type AlignChar } from '../core/alignFrames';
import { parseTokens, type Vocab } from '../core/ctcAlign';
import { onAlign } from '../core/extension';
import { loadModels, type ModelInfo } from '../core/models';
import { loadSheet, shareBars, shareCharTimes, shareLyricTiming, unpackBars, type Sheet } from '../core/sheet';
import { loadPitch, savePitch } from '../core/songCache';
import { drawDualLane, meanOffset, type DualState } from './dualLane';
import { useT, type I18nKey } from '../i18n';
import { Icon } from './icons';
import { drawLane, nearestNote, type LaneState, type TracePoint } from './lane';

interface Props {
  song: Song;
  nextTitle?: string;
  /** Skip to the next song in the queue (no result screen). */
  onNext?(): void;
  onExit(): void;
  onDone(result: ScoreResult, song: Song): void;
}

/** Version of the lyrics search; lyrics saved by an older one are looked up again. */
const LYRICS_V = 8;
// ?debug: the lyrics search can be tried from the console
if (typeof location !== 'undefined' && /[?&]debug\b/.test(location.search)) (window as any).urktvFindLyrics = findLyrics;


/** The lead player runs at most this far (seconds) before the singer presses start. */
const PRE_MAX = 20;
/** With the lyrics placed by the AI, the lead keeps at least this far ahead: each line is worked out before the picture gets there. */
const ALIGN_AHEAD = 11;
/** The speech-alignment model's tokens (fetched once). */
let vocabP: Promise<Vocab | null> | null = null;
const loadVocab = () =>
  (vocabP ??= fetch(MODEL_BASE + 'zh-align-tokens.txt')
    .then((r) => (r.ok ? r.text() : Promise.reject()))
    .then(parseTokens)
    .catch(() => ((vocabP = null), null)));
const ALIGN_MODEL = 'zh-align-ctc.int8.onnx';
/** This computer's graphics card, as the browser names it (for the speed table: which cards run the strongest). */
let gpuP: Promise<string> | null = null;
const gpuName = () =>
  (gpuP ??= (async () => {
    try {
      const a = await (navigator as { gpu?: { requestAdapter: (o: object) => Promise<any> } }).gpu?.requestAdapter({ powerPreference: 'high-performance' });
      if (!a) return 'none';
      const i = a.info || (a.requestAdapterInfo ? await a.requestAdapterInfo() : {});
      return [i.vendor, i.architecture, i.device, i.description].filter(Boolean).join(' ').slice(0, 120) || 'unnamed';
    } catch {
      return 'error';
    }
  })());
/** A graphics card does a whole model a little less well than a plain matrix test: kept until real reports say more. */
const GPU_MARGIN = 0.7;
/** what each model is for, in the singer's words */
const MODEL_USE: Record<string, string> = { 'backing.fast': '伴唱（快速）', 'backing.best': '伴唱（最強）', pitch: '音高條', 'align.fast': 'AI 對歌詞（快速）', 'align.best': 'AI 對歌詞（最強）' };
/** The singer agreed (once) that their computer prepares the songs they choose. */
const AGREE_KEY = 'urktv.agree1';
const agreedBefore = () => {
  try {
    return !!localStorage.getItem(AGREE_KEY);
  } catch {
    return false;
  }
};
const verNum = (v?: string) => (v ?? '0').split('.').reduce((a, x) => a * 1000 + (Number(x) || 0), 0);
/** Longest wait for the AI after start is pressed (ms): then the song starts anyway. */
const START_WAIT = 8000;

/** About how long a lyric line takes to sing (web lyrics only give when it starts). */
/** How loud the original plays when it sings along on a computer too slow for a clean backing. */
const QUIET = 0.45;
const sungDur = (text: string) => Math.max(1, text.replace(/\s/g, '').length * 0.33 + 0.4);

const fmt = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

export function Stage({ song, nextTitle, onNext, onExit, onDone }: Props) {
  const t = useT();
  const cfg = useStore(settings);
  const saved = useStore(charts)[song.id];
  const isDemo = song.id === DEMO_ID;
  const cat = isCatalog(song.id);
  // layered songs: backing + original vocal as separate tracks (your own import, or the AI catalog)
  const own = isLocal(song.id) || cat;

  const [phase, setPhase] = useState<'ready' | 'live'>('ready');
  const [run, setRun] = useState(0); // bump to rebuild the player and start over
  const [title, setTitle] = useState(song.title);
  const [micErr, setMicErr] = useState<I18nKey | null>(null);
  const [ytErr, setYtErr] = useState<I18nKey | null>(null);
  const [hud, setHud] = useState({ score: 0, note: '', level: 0, time: 0, dur: 0, playing: false });
  // your own song: tracks from this browser's storage
  const [local, setLocal] = useState<Layered | null>(null);
  const [localErr, setLocalErr] = useState(false);
  const [key, setKey] = useState(0);
  const [keyBusy, setKeyBusy] = useState(false);
  const [vocal, setVocal] = useState(1); // the original by default
  const vocalRef = useRef(0);
  vocalRef.current = vocal;
  const base = useRef<{ inst: Float32Array[]; voc: Float32Array[] } | null>(null);
  const video = useRef<YouTubeTransport | null>(null);

  const hostRef = useRef<HTMLDivElement>(null);
  const leadRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const ktvRef = useRef<HTMLDivElement>(null);
  const transport = useRef<Transport | null>(null);
  const mic = useRef(new MicPitch());
  const scorer = useRef<Scorer>(new FreeScorer());
  const trace = useRef<TracePoint[]>([]);
  const lane = useRef<LaneState>({ center: 60 });
  const dual = useRef<DualState>({ center: 60 });
  // encouragement: combo, high notes, per-line praise, gentle hints
  const newCoach = () => ({ idx: 0, combo: 0, max: 0, highHit: new Set<number>(), lines: new Map<number, number>(), lastHint: 0, lastPraise: 0, lastHigh: 0 });
  const coach = useRef(newCoach());
  // live gray bars (made by the extension): which notes were judged, how high the song goes
  const liveJudge = useRef({ done: new Set<number>(), run: 0, mids: new Map<number, number>(), w: 0, h: 0, n: 0 });
  /** Score from the live bars: the share of the melody (by length) sung on pitch. Null until enough was judged. */
  const barScore = () => {
    const J = liveJudge.current;
    return J.n >= 3 && J.w > 0 ? 100 * Math.pow(J.h / J.w, 0.8) : null;
  };
  const [pops, setPops] = useState<{ id: number; text: string; kind: string }[]>([]);
  const [combo, setCombo] = useState(0);
  const popId = useRef(0);
  // each lyric line gets a verdict when it ends (how much of it was sung on the bars)
  const [verdict, setVerdict] = useState<{ id: number; text: string; cls: string } | null>(null);
  const lineJudge = useRef({ done: new Set<number>(), stars: 0 });
  const [stars, setStars] = useState(0);
  // nothing but the song: the side column goes under the stage, the browser goes full screen
  const [focus, setFocus] = useState(false);
  const [tools, setTools] = useState(false);
  /** The basic backing is in use (the clean model cannot keep up on this computer). */
  const [basic, setBasic] = useState(false);
  const toggleFocus = () => {
    const on = !focus;
    setFocus(on);
    try {
      if (on) void document.documentElement.requestFullscreen?.();
      else if (document.fullscreenElement) void document.exitFullscreen?.();
    } catch {
      /* no full screen here: the wide layout alone */
    }
  };
  const [musicVol, setMusicVol] = useState(() => Number(localStorage.getItem('urktv.music') ?? 1));
  const changeMusic = (v: number) => {
    setMusicVol(v);
    localStorage.setItem('urktv.music', String(v));
    extPost({ type: 'volume', level: v * (extRef.current.fellBack ? QUIET : 1) } as any);
  };
  const comboRef = useRef(0);
  const howlRef = useRef(false);
  const pop = (text: string, kind: string) => {
    const id = ++popId.current;
    setPops((p) => [...p.slice(-2), { id, text, kind }]);
    setTimeout(() => setPops((p) => p.filter((x) => x.id !== id)), 1700);
  };

  const baseChart: Chart | null = useMemo(() => {
    if (isDemo) return demoChart();
    if (own) return local ? { title: local.title, notes: local.notes, lines: local.lines, hasPitch: local.notes.length > 0 } : null;
    if (!saved) return null;
    try {
      return parseChart(saved.raw, saved.kind);
    } catch {
      return null;
    }
  }, [isDemo, own, local, saved?.raw, saved?.kind]);
  /** Lyrics following the singer: how far each line is moved from the file's own timing (seconds),
   *  for an MV that is not the recording the lyrics were timed to. Null: the file's timing as it is. */
  const [warp, setWarp] = useState<number[] | null>(null);
  const warpRef = useRef<number[] | null>(null);
  warpRef.current = warp;
  /** Per line: when the original singer sings each character (media seconds), worked out from the
   *  separated vocal once the whole line has been heard (it is heard before the picture gets there). */
  const sungParts = useRef(new Map<number, { key: string; parts: { start: number; end: number; text: string }[] | null }>());
  const [partsVer, setPartsVer] = useState(0);
  // the speech-alignment model's view of the vocal, the lyric characters it can place, and what it placed
  const alignStore = useRef(new AlignFrames());
  const alignPlanRef = useRef<{ tag: string; chars: AlignChar[][]; col: Map<number, number>; ids: number[] } | null>(null);
  /** per line: its characters where the model heard them (media seconds) */
  const faParts = useRef(new Map<number, { start: number; end: number; text: string }[]>());
  const faDone = useRef(new Set<string>());
  const faKey = useRef('');
  /** lines placed by the AI here, not yet shared (line -> starts in centiseconds of the video) */
  const faPending = useRef<Record<string, number[]>>({});
  const faStats = useRef<{ verses: number; ok: number; dev: number[]; conf: number[]; ahead: number[] }>({ verses: 0, ok: 0, dev: [], conf: [], ahead: [] });
  const chart: Chart | null = useMemo(() => {
    const useWarp = !!warp && warp.length === baseChart?.lines.length;
    if (!baseChart || (!useWarp && !faParts.current.size)) return baseChart;
    const lines = baseChart.lines.map((l, j) => {
      const d = useWarp ? warp![j] : 0;
      const start = l.start + d;
      // a line never runs into the next one
      const next = j + 1 < baseChart.lines.length ? baseChart.lines[j + 1].start + (useWarp ? warp![j + 1] : 0) : Infinity;
      const end = Math.max(start + 0.3, Math.min(l.end + d, next));
      // KTV lyrics: every character keeps its own timing, the verse moved to where the original sings it.
      // Line-only lyrics: once the line is heard, character by character along the voice; before, whole
      const off0 = (saved?.offsetMs ?? 0) / 1000;
      const sp = sungParts.current.get(j)?.parts;
      const fa = faParts.current.get(j);
      if (fa?.length) {
        const ps = fa.map((x) => ({ ...x, start: x.start - off0, end: x.end - off0 }));
        return { ...l, start: ps[0].start, end: Math.max(ps[ps.length - 1].end, ps[0].start + 0.3), parts: ps };
      }
      const parts = l.parts.length
        ? l.parts.map((x) => ({ ...x, start: x.start + d, end: x.end + d }))
        : sp
          ? sp.map((x) => ({ ...x, start: x.start - off0, end: x.end - off0 }))
          : [{ start, end: start + 0.3, text: l.text }];
      return { ...l, start, end, parts };
    });
    return { ...baseChart, lines };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [baseChart, warp, partsVer, saved?.offsetMs]);
  const guide = !!chart?.hasPitch;
  // a catalog song without hosted audio plays its YouTube MV (with the original vocal), like KAREOKIE's web
  const hasAudio = !!local && local.inst.length > 0;
  const ytCat = own && !!local && !hasAudio && !!local.video;
  // with the URKTV extension (computer Chrome) the MV's vocal is removed on this computer, live
  const ext = useExtension();
  // with the extension, every mode runs through it: the original too (its gray bars and lyric timing
  // come from the separated vocal); without it, the plain MV
  const [wantBacking] = useState(true);
  // AI backing (clean, may need a head start) or fast backing (classic cut: starts at once, duller)
  // high-quality AI for the backing (a second step: it can mean a long wait); else the light AI
  // the guide vocal: the original kept faintly under the backing, at the singer's own level
  const [guideLvl, setGuideLvl] = useState(() => Number(localStorage.getItem('urktv.guide')) || 0.25);
  const [laneMsg, setLaneMsg] = useState('');
  const laneMsgRef = useRef('');
  const [voiceFx, setVoiceFx] = useState(0); // voice changer for the monitor (semitones) // high quality is a second step: it can mean a long wait
  // any YouTube song can get the live backing track: library songs, and links pasted on Home
  const ytPlain = !own && !isDemo;
  const ytAny = ytCat || ytPlain;
  const backing = ytAny && ext.present && wantBacking;
  // with the extension the backing changes key too; own songs re-pitch their tracks
  const transpose = own || (ytAny && ext.present) ? key : saved?.transpose ?? 0;
  // installing the extension is the consent; the extension still keeps the flag
  useEffect(() => {
    if (ext.present && !ext.consent) extPost({ type: 'consent', ok: true });
  }, [ext.present, ext.consent]);
  // agreed once (the first time), remembered on this computer: from then on choosing a song is asking for it
  const [prepared, setPrepared] = useState(() => agreedBefore());
  const lyricsAsked = prepared;
  const agree = () => {
    try {
      localStorage.setItem(AGREE_KEY, String(Date.now()));
    } catch {
      /* private window: asked again next time */
    }
    setPrepared(true);
  };
  // the models and their official download addresses (public/models.json)
  const [reg, setReg] = useState<Record<string, ModelInfo>>({});
  useEffect(() => void loadModels().then(setReg), []);
  /** where the singer's computer downloads a model: its author's page (the site's own copy until the list is read) */
  const mUrl = (key: string, fallback: string) => reg[key]?.url || fallback;
  const alignUrl = () => mUrl(localStorage.getItem('urktv.align') === 'best' ? 'align.best' : 'align.fast', MODEL_BASE + ALIGN_MODEL);
  const backingUrl = (key: string) =>
    key === 'mid' ? mUrl('backing.fast', MODEL_BASE + MODELS.mid.file) : key === 'roformer' ? mUrl('backing.best', '') : MODEL_BASE + MODELS[key as keyof typeof MODELS].file;
  /** fast / strongest, for the backing and for placing the lyrics (kept on this computer) */
  const [tiers, setTiers] = useState(() => ({ backing: localStorage.getItem('urktv.backing') === 'best' ? 'best' : 'fast', align: localStorage.getItem('urktv.align') === 'best' ? 'best' : 'fast' }));
  const [tierNote, setTierNote] = useState<string | null>(null);
  const gpuCache = useRef('');
  /**
   * This computer's graphics card, measured (a second or two, after the singer agreed; kept a week):
   * how many billions of operations a second it does, so it is known before any download whether
   * the strongest backing can keep up. (On this kind of work the measure matched the real model on
   * a CPU to 1 %; on graphics cards a margin is kept until the reports say more.)
   */
  const [probe, setProbe] = useState<{ gflops: number; at: number } | { none: true; at: number } | null>(() => {
    try {
      const p = JSON.parse(localStorage.getItem('urktv.probe') || 'null');
      return p && Date.now() - p.at < 7 * 86400e3 ? p : null;
    } catch {
      return null;
    }
  });
  useEffect(() => {
    if (!prepared || !backing || probe) return;
    const job = runWorker({ type: 'probe', url: new URL('bench/speed-probe.onnx', document.baseURI).href, ortBase: ORT_BASE });
    void job.done
      .then((r) => (r.type === 'probed' ? { gflops: Math.round(r.gflops), at: Date.now() } : { none: true as const, at: Date.now() }))
      .catch(() => ({ none: true as const, at: Date.now() }))
      .then((p) => {
        setProbe(p);
        try {
          localStorage.setItem('urktv.probe', JSON.stringify(p));
        } catch {
          /* kept for this visit only */
        }
      });
    return () => job.cancel();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prepared, backing]);
  /** how many times the song's own speed the strongest backing would run here (null: not measured yet) */
  const bestSpeed = (): number | null => {
    if (!probe) return null;
    if ('none' in probe) return 0;
    const w = reg['backing.best']?.work ?? { gflop: 3187.7, seconds: 7.953 };
    return (probe.gflops * GPU_MARGIN) / (w.gflop / w.seconds);
  };
  useEffect(() => void gpuName().then((g) => (gpuCache.current = g)), []);
  useEffect(() => {
    const st = ext.status;
    if (!st || st.state !== 'fallback' || localStorage.getItem('urktv.backing') !== 'best') return;
    // the strongest backing cannot run on this computer (no graphics card for it, or it failed to load): the fast one, at once
    localStorage.setItem('urktv.backing', 'fast');
    setTiers((t) => ({ ...t, backing: 'fast' }));
    setTierNote(/needs-gpu/.test(st.message ?? '') ? '這台電腦沒有可用的顯示卡跑「最強」伴唱，已改用「快速」' : '「最強」伴唱在這台電腦載入失敗，已改用「快速」');
    if (phase === 'live' && backing) extPost(startMsg());
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ext.status]);
  const chooseTier = (what: 'backing' | 'align', v: 'fast' | 'best') => {
    const info = reg[what + '.' + v];
    if (v === 'best' && tiers[what] !== 'best' && info) {
      const x = what === 'backing' ? bestSpeed() : null;
      if (x !== null && x < 1.5 && !window.confirm(x === 0 ? '這台電腦沒有可用的顯示卡，「最強」伴唱跑不動。還是要試嗎？' : `這台電腦實測「最強」伴唱約 ${x.toFixed(1)} 倍速，跟不上歌（要 1.5 倍以上），會自動改回「快速」。還是要試嗎？`)) return;
      const ok = window.confirm(`要從官方頁面下載「${MODEL_USE[what + '.best']}」模型到你的電腦嗎？\n\n${info.name}\n${Math.round(info.size / 1e6)}MB，${info.license}\n官方頁面：${info.source}\n\n只下載一次，之後直接用。`);
      if (!ok) return;
    }
    localStorage.setItem('urktv.' + what, v);
    setTiers((t) => ({ ...t, [what]: v }));
    setTierNote(null);
    if (what === 'align') {
      const pl = alignPlanRef.current;
      if (pl) extPost({ type: 'align-ids', tag: pl.tag + ':' + v, ids: pl.ids, modelUrl: alignUrl(), dur: transport.current?.duration() || 0 });
      if (pl) alignStore.current.reset((pl.tag = pl.tag + ':' + v));
      faDone.current.clear();
    } else if (phase === 'live' && backing) restart();
  };
  // get the AI ready while the singer looks at the page (it is then instant on start)
  useEffect(() => {
    if (backing && prepared && Object.keys(reg).length) {
      const key = localStorage.getItem('urktv.hq') === '1' ? 'inst_hq3' : 'mid';
      extPost({ type: 'preload', liteBase: MODEL_BASE, modelUrl: new URLSearchParams(location.search).get('midurl') || backingUrl(key), model: key, ortBase: ORT_BASE, alignUrl: alignUrl(), pitchUrl: mUrl('pitch', '') });
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [backing, reg, prepared]);
  const [backingFailed, setBackingFailed] = useState(false);
  const [drag, setDrag] = useState<number | null>(null);
  const triedLyrics = useRef('');
  // lyrics found by an older search (it could pick another song from the same drama): look again
  // (also when an older version had "settled" and locked its guess: those guesses were often wrong and
  // would otherwise stay on this computer for good; only what the singer placed by hand since is kept)
  const staleAuto = saved?.kind === 'lrc' && !!saved.auto && saved.auto !== LYRICS_V && !saved.mine && !saved.name?.startsWith('manual');
  const hint = song.artist && song.name ? { artist: song.artist, name: song.name } : undefined;
  /** The language this MV is sung in (our list, else its title): lyrics in another one are never used. */
  const wantLyr = wantLang(song.mv || title, song.lang);
  const sameLang = <T extends LrcHit | null>(h: T): T | null => (h && hitClash(h, wantLyr) ? null : h);
  const [lyricBusy, setLyricBusy] = useState(false);
  /**
   * The singer asked their own computer to prepare this song (each song asks again): only then is
   * anything worked out — the backing (the original singer taken out), the pitch bars, the lyrics
   * fetched and placed on the singer. Before, the page only shows the MV.
   */
  // a song from the charts is searched once, by its known singer and name (not again when the MV's title arrives)
  const lyricKey = hint ? `${hint.artist}|${hint.name}` : title;
  // the shared song sheet for this MV (undefined: still asking; null: nobody has made one yet)
  const [sheet, setSheet] = useState<Sheet | null | undefined>(undefined);
  useEffect(() => {
    if (!ytPlain) return;
    let off = false;
    setSheet(undefined);
    void loadSheet(song.id).then((sh) => !off && setSheet(sh));
    return () => {
      off = true;
    };
  }, [ytPlain, song.id]);
  const fromHit = (hit: { lrc: string; name: string; duration: number; ref?: string }, more: Partial<SavedChart> = {}): SavedChart => ({
    raw: hit.lrc, kind: 'lrc', offsetMs: 0, transpose: 0, auto: LYRICS_V, name: hit.name, dur: hit.duration, alt: 0, ref: hit.ref, ...more,
  });
  useEffect(() => {
    // lyrics only when the singer asked for this song's (their computer fetches them, see core/extension)
    if (!ytPlain || sheet === undefined || !lyricsAsked) return;
    // somebody already matched lyrics to this MV and timed them: use that (unless this singer placed their own)
    const sl = sheet?.lyr;
    if (sl && !saved?.mine) {
      const offsetMs = Math.round(sl.off * 1000);
      if (saved?.ref === sl.ref) {
        if (saved.offsetMs !== offsetMs || !saved.locked) patchChart({ offsetMs, locked: true, shared: true });
        return;
      }
      if (triedLyrics.current === 'sheet:' + sl.ref) return;
      triedLyrics.current = 'sheet:' + sl.ref;
      let off = false;
      void lyricsByRef(sl.ref, sl.name, sl.dur).then((hit) => {
        if (off) return;
        // (a shared choice in another language than this MV: not used)
        if (hit && hitClash(hit, wantLyr)) hit = null;
        if (hit) charts.set((c) => ({ ...c, [song.id]: fromHit(hit, { offsetMs, locked: true, shared: true }) }));
        else setSheet({ ...sheet!, lyr: null }); // that file is gone: look for lyrics the usual way
      });
      return () => {
        off = true;
      };
    }
    if ((saved && !staleAuto) || !lyricKey || lyricKey.startsWith('YouTube · ') || triedLyrics.current === lyricKey) return;
    triedLyrics.current = lyricKey;
    let off = false;
    const go = () =>
      // a song from the scenes comes with its lyric file already chosen; anything else is searched for
      // KTV lyrics (every character timed) first; then the file chosen in advance for a scene song; then the search
      // (a song from our lists comes with its KTV lyric file already chosen for this very video: everybody
      // gets the same file, nothing is searched or guessed on the singer's computer)
      (song.lrcRef?.startsWith('K:')
        ? lyricsByRef(song.lrcRef, hint ? `${hint.artist} – ${hint.name}（KTV 逐字）` : title, song.lrcDur ?? 0).catch(() => null)
        : Promise.resolve(null)
      )
        .then(sameLang)
        .then((pin) => pin ?? (hint ? findKrc(nameFormsOf(hint.artist), nameFormsOf(hint.name), transport.current?.duration() || 0, wantLyr).catch(() => null) : null))
        .then((ktv) => ktv ?? (song.lrcRef ? lyricsByRef(song.lrcRef, hint ? `${hint.artist} – ${hint.name}` : title, song.lrcDur ?? 0).then(sameLang) : null))
        .then((pinned) => pinned ?? findLyrics(song.mv || title, transport.current?.duration() || 0, hint, 0, wantLyr))
        .then((hit) => {
        if (off) return;
        if (!hit) {
          if (staleAuto) removeChart();
          return;
        }
        charts.set((c) => ({ ...c, [song.id]: fromHit(hit) }));
      });
    // the video's length helps pick the right version: give the player a moment to know it
    const id = window.setTimeout(go, transport.current?.duration() ? 0 : 1500);
    return () => {
      off = true;
      window.clearTimeout(id);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [ytPlain, saved, lyricKey, song.id, sheet, lyricsAsked]);
  const [diagCopied, setDiagCopied] = useState(false);
  // getting the backing ready: progress 0-100, or null while the model loads
  const [prep, setPrep] = useState<{ pct: number | null; label: string } | null>(null);
  const mainSince = useRef(0);
  const manualLyrics = useRef(false);
  const alignHist = useRef<number[]>([]);
  /** The first line was placed on the first singing heard (once per song). */
  const firstFit = useRef(false);
  /** A start that got nothing from the extension was reported (once per song page). */
  const stuckSent = useRef(false);
  /** Start said again to an engine that did not answer (per start press). */
  const startResends = useRef(0);
  const lastStartAt = useRef(0);
  const lostResent = useRef(0);
  const lastRestart = useRef(0);
  const [hold, setHold] = useState<number | null>(null); // mid-song wait: progress 0-100
  // gray bars made live by the extension (songs without prepared bars)
  const liveNotes = useRef(new LiveNotes());
  /** This computer listened to the song itself this time (not only bars from the cache or the sheet). */
  const heardLive = useRef(false);
  /** The best model that listened this time: 2 high quality, 1 light. */
  const heardQ = useRef<0 | 1 | 2>(0);
  const hqHeard = useRef(0);
  useEffect(() => {
    const on = (e: MessageEvent) => {
      if (e.source !== window || e.data?.source !== 'urktv-ext' || e.data.type !== 'pitch') return;
      liveNotes.current.add(e.data.t, e.data.hop, e.data.midi);
      heardLive.current = true;
      // heard through the high-quality model (live, in the background, or kept from another day)
      if (e.data.q === 2) hqHeard.current += e.data.midi.length * e.data.hop;
      else if (heardQ.current < 1) heardQ.current = 1;
    };
    window.addEventListener('message', on);
    return () => window.removeEventListener('message', on);
  }, []);
  // sung here before: the vocal's pitch is already known (gray bars for the whole song at once,
  // lyrics timed from the start); keep what is learned now for next time
  useEffect(() => {
    if (!ytPlain) return;
    void loadPitch(song.id).then((c) => c && liveNotes.current.restore(c));
    if (/[?&]debug\b/.test(location.search)) (window as any).urktvLive = liveNotes.current;
    if (/[?&]debug\b/.test(location.search)) (window as any).urktvJudge = () => ({ ...liveJudge.current, done: liveJudge.current.done.size, mids: liveJudge.current.mids.size, trace: trace.current.length, sung: trace.current.filter((p) => p.midi !== null).length });
    const save = () => {
      const d = liveNotes.current.dump();
      if (d && d.data.length > 200) void savePitch(song.id, d);
      return d;
    };
    const id = window.setInterval(save, 15000);
    return () => {
      window.clearInterval(id);
      const d = save();
      // heard (nearly) the whole song here: its gray bars go to the shared sheet, for everyone
      const dur = transport.current?.duration() || songDur.current;
      const q = dur > 0 && hqHeard.current >= dur * 0.7 ? 2 : heardQ.current;
      if (d && heardLive.current && q && sheetQ.current < 2) shareBars(song.id, d, q as 1 | 2, dur);
    };
  }, [ytPlain, song.id]);
  // gray bars somebody's computer already made for this MV
  const sheetQ = useRef(0);
  const songDur = useRef(0);
  useEffect(() => {
    if (!sheet?.bars) return;
    try {
      liveNotes.current.restore(unpackBars(sheet.bars));
      sheetQ.current = sheet.bars.q;
    } catch {
      /* a broken sheet: the bars come live as before */
    }
  }, [sheet]);
  const rebuffering = useRef(false);
  /** How far in front of the picture the lead runs with the light AI: what the head start gave (4 s at least). */
  const leadGap = useRef(LITE_AHEAD);
  /** The lead already runs and the engine already listens (before the singer pressed start). */
  const prerolled = useRef(false);
  // Head start: as soon as the song page is up, the small lead player starts and the engine listens.
  // By the time the singer presses start there are seconds of backing ready (singing begins at once),
  // and the cleaner mid-weight backing has the room it needs to be in time.
  useEffect(() => {
    if (phase !== 'ready' || !backing || !prepared) return;
    prerolled.current = false;
    leadGap.current = LITE_AHEAD;
    let tries = 0;
    const id = window.setInterval(() => {
      const tr = transport.current;
      if (!(tr instanceof DualTransport) || !extRef.current.present) return;
      if (!prerolled.current) {
        // the song's length is known once the players are ready: the engine needs it
        if (!(tr.duration() || tr.lead.duration()) && ++tries < 40) return;
        if (tries >= 40) return window.clearInterval(id);
        prerolled.current = true;
        runSpeeds.current = [];
        lastSpeed.current = 0;
        extRef.current.fellBack = knownSlow();
        setBasic(extRef.current.fellBack);
        extPost(startMsg());
        window.setTimeout(() => !tr.started && tr.lead.play(), 400);
        return;
      }
      // the clean model's first runs show whether this computer can keep up with a song: if it
      // clearly cannot, the basic backing is chosen now, before the singer presses start
      const st = extRef.current.status;
      // Chrome closed the engine's page while the singer looked at the song (it does that to quiet
      // pages): the engine says it lost the song; it gets the start again
      if (st?.state === 'lost' && performance.now() - lostResent.current > 1500) {
        lostResent.current = performance.now();
        extPost(startMsg());
      }
      if (st?.mode === 'ai') noteSpeed(st.speed);
      if (st?.mode === 'ai' && clearlySlow() && !extRef.current.fellBack) useBasic(true);
      // far enough: the lead waits there for the singer
      if (!tr.started && tr.lead.time() >= PRE_MAX && tr.lead.playing()) tr.lead.pause();
    }, 250);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, backing, run, song.id, local, prepared]);
  const extRef = useRef(ext);
  extRef.current = ext;

  // Values the animation loop reads without restarting.
  const live = useRef({ chart, offset: 0, transpose: 0, latency: 0, title, layered: local as Layered | null });
  live.current = {
    layered: local,
    chart,
    offset: own ? (ytCat ? local!.video!.offset : 0) : (saved?.offsetMs ?? 0) / 1000,
    transpose,
    latency: cfg.latencyMs / 1000,
    title,
  };
  // tests (?debug): the lyrics as shown (media seconds = chart time + offset) and the alignment's numbers
  if (typeof window !== 'undefined' && /[?&]debug\b/.test(location.search))
    (window as any).urktvLyricState = () => ({ offset: live.current.offset, lines: live.current.chart?.lines.map((l) => l.parts.map((p) => [p.text, Math.round((p.start + live.current.offset) * 100) / 100])), fa: faStats.current, frames: alignStore.current.size, plan: !!alignPlanRef.current, warp: warpRef.current, heard: [liveNotes.current.heardFrom(), liveNotes.current.edge], vdur: transport.current?.duration(), eng: (extRef.current.status?.diag as { align?: unknown } | undefined)?.align, pitch: (extRef.current.status?.diag as { pitch?: unknown } | undefined)?.pitch, bars: liveNotes.current.all().length, mode: extRef.current.status?.mode, check: { tried: Object.fromEntries(lyricCheck.current.tried), tries: lyricCheck.current.tries, done: lyricCheck.current.done } });

  useEffect(() => {
    const s = guide ? new GuideScorer(chart!, cfg.difficulty) : new FreeScorer();
    if (s instanceof GuideScorer) s.transpose = transpose;
    scorer.current = s;
    trace.current = [];
    coach.current = newCoach();
    liveJudge.current = { done: new Set(), run: 0, mids: new Map(), w: 0, h: 0, n: 0 };
    lineJudge.current = { done: new Set(), stars: 0 };
    setStars(0);
    firstFit.current = false;
    setWarp(null);
    sungParts.current.clear();
    setCombo(0);
  }, [chart, guide, cfg.difficulty, run]);
  useEffect(() => {
    if (scorer.current instanceof GuideScorer) scorer.current.transpose = transpose;
  }, [transpose]);

  // load the layered song's tracks
  useEffect(() => {
    if (!own) return;
    let off = false;
    const load: Promise<Layered | undefined> = cat
      ? loadCatalog(song.id.slice(4))
      : getLocal(song.id).then((s) =>
          s ? { title: s.title, notes: s.notes, lines: s.lines, inst: fromInt16(s.inst, 2), voc: fromInt16(s.voc, 1), rate: 44100 } : undefined,
        );
    load
      .then((s) => {
        if (off) return;
        if (!s) return setLocalErr(true);
        base.current = { inst: s.inst, voc: s.voc };
        if (!s.highlights) s.highlights = computeHighlights(s.notes);
        setTitle(s.title);
        setLocal(s);
      })
      .catch(() => !off && setLocalErr(true));
    return () => {
      off = true;
    };
  }, [own, cat, song.id]);

  // the player
  useEffect(() => {
    setYtErr(null);
    const host = hostRef.current!;
    if (own && !local) return;
    const plain = own && local!.inst.length === 0;
    const ytErrCb = (code: number) =>
      setYtErr(code === 101 || code === 150 ? 'stage.yt.embed' : code === -1 ? 'stage.yt.api' : 'stage.yt.gone');
    const tr: Transport = plain && backing
      ? new DualTransport(
          new YouTubeTransport(host, local!.video!.id, { muted: true, onError: ytErrCb }),
          new YouTubeTransport(leadRef.current!, local!.video!.id, { bare: true, onError: ytErrCb }),
          LEAD,
        )
      : ytPlain && backing
      ? new DualTransport(
          new YouTubeTransport(host, song.id, { muted: true, onError: ytErrCb, onTitle: (name) => setTitle(name) }),
          new YouTubeTransport(leadRef.current!, song.id, { bare: true, onError: ytErrCb }),
          LEAD,
        )
      : plain
      ? new YouTubeTransport(host, local!.video!.id, {
          onError: (code) =>
            setYtErr(code === 101 || code === 150 ? 'stage.yt.embed' : code === -1 ? 'stage.yt.api' : 'stage.yt.gone'),
        })
      : own
      ? new LocalTransport(base.current!.inst, base.current!.voc, vocal, local!.rate)
      : isDemo
      ? new SynthTransport(demoChart(), () => settings.get().guideVolume)
      : new YouTubeTransport(host, song.id, {
          onTitle: (name) => {
            setTitle(name);
            renameSong(song.id, name);
          },
          onError: (code) =>
            setYtErr(code === 101 || code === 150 ? 'stage.yt.embed' : code === -1 ? 'stage.yt.api' : 'stage.yt.gone'),
        });
    transport.current = tr;
    // the MV as a muted picture that follows our audio clock
    let follow = 0;
    if (own && !plain && local?.video) {
      const v = local.video;
      const yt = new YouTubeTransport(host, v.id, { muted: true, onError: () => setYtErr(null) });
      video.current = yt;
      follow = window.setInterval(() => {
        const want = tr.time() + v.offset;
        if (tr.playing()) {
          if (!yt.playing()) yt.play();
          if (Math.abs(yt.time() - want) > 0.3) yt.seek(want);
        } else if (yt.playing()) {
          yt.pause();
          yt.seek(want);
        }
      }, 400);
    }
    return () => {
      window.clearInterval(follow);
      video.current?.destroy();
      video.current = null;
      tr.destroy();
      if (tr instanceof DualTransport) extPost({ type: 'stop' });
      if (!isDemo) host.replaceChildren();
      leadRef.current?.replaceChildren();
      transport.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [song.id, isDemo, own, local, run, backing]);

  // backing via the extension: tell it where the picture is, keep the lead player in front
  useEffect(() => {
    if (phase !== 'live' || !backing) return;
    const id = window.setInterval(() => {
      const tr = transport.current;
      if (!(tr instanceof DualTransport)) return;
      const e0 = extRef.current;
      const st = e0.status;
      // the extension's engine was reopened by Chrome and knows nothing: start it again from here
      if (st?.state === 'lost' && tr.started && !tr.solo && performance.now() - lastRestart.current > 3000) {
        lastRestart.current = performance.now();
        extPost(startMsg());
        rebuffering.current = true;
        tr.main.pause();
        tr.seek(tr.time(), true);
      }
      if (st?.mode === 'ai' && (st.speed ?? 0) > 0) {
        localStorage.setItem('urktv.midSpeed', String(st.speed));
        // slower than the song for a while: this computer cannot run the clean model live. The basic
        // backing takes over (the clean one is still worked out in the background and kept for next time)
        if (st.speed! < 1.02 && tr.started && !e0.fellBack) {
          if (!slowSince.current) slowSince.current = performance.now();
          else if (performance.now() - slowSince.current > 7000) useBasic(true);
        } else slowSince.current = 0;
      }
      if (tr.duration()) songDur.current = tr.duration();
      const left = Math.max(0, (tr.duration() || 300) - tr.time());
      // the lead runs as far ahead as the chosen model needs
      const pl = plan(left);
      const want = pl.resume + 0.5;
      if (tr.started) tr.ahead = Math.max(2, pl.ahead);
      if (!rebuffering.current) tr.keepAhead();
      if (!tr.solo && mainSince.current) {
        // no word from the extension for 2 s: it is stuck, there is no backing to play
        const fresh = performance.now() - ((st as any)?.at ?? 0) < 2000;
        const b = fresh ? st?.buffered ?? 0 : 0;
        if (tr.playing() && b < 0.8) {
          // like a video buffering: the picture waits for the backing, the small window keeps going
          tr.holdForBacking();
          rebuffering.current = true;
        } else if (rebuffering.current && (b >= Math.min(want, 600) - 0.5 || (tr.lead.ended() && b > 0.3))) {
          rebuffering.current = false;
          tr.main.play();
        }
        const pct = rebuffering.current && !tr.lead.ended() ? Math.round((Math.max(0, b) / Math.max(0.5, Math.min(want, 600) - 0.5)) * 100) : null;
        setHold((h) => (h === pct ? h : pct));
      }
      // the backing follows the picture: while the picture plays, so does the backing (even if the
      // lead is waiting for it to catch up: what the picture needs is already in the buffer)
      extPost({ type: 'clock', t: tr.time(), playing: tr.playing() });
      // safety net: the picture has been playing for 6 s and the extension still hears nothing
      if (tr.playing() && !tr.solo) {
        if (!mainSince.current) mainSince.current = performance.now();
        const blocks = Number((extRef.current.status?.diag as any)?.blocks ?? 0);
        if (blocks === 0 && performance.now() - mainSince.current > 6000) {
          tr.fallbackToOriginal();
          extPost({ type: 'stop' });
          setBackingFailed(true);
        }
      }
    }, 200);
    return () => window.clearInterval(id);
  }, [phase, backing, local]);

  // lyrics from the web follow the album, the MV often has an intro: line them up with where the
  // separated vocal actually sings (until you fix them by hand)
  /**
   * Verse by verse, the lyric characters placed where the speech-alignment model hears them in the
   * separated vocal (forced alignment: the words are known, only where they are sung is found). A
   * verse is taken only when the model is fairly sure and agrees with the verse's place found from
   * the singing (within a second or so): otherwise the KTV file's own timing, moved, stays.
   */
  const placeVerses = (chart: Chart, per: number[]): boolean => {
    const pl = alignPlanRef.current;
    const st = alignStore.current;
    if (!pl || !st.size || pl.tag !== st.tag) return false;
    const L = chart.lines;
    const endOf = (j: number) => {
      const ps = L[j].parts;
      return Math.max(L[j].end, ps.length ? ps[ps.length - 1].end : 0);
    };
    // line by line (a very short line goes with the next): each is placed as soon as the lead has
    // played it, seconds before the picture gets there
    const blocks: number[][] = [];
    let cur: number[] = [];
    let n = 0;
    L.forEach((_l, j) => {
      cur.push(j);
      n += (pl.chars[j] ?? []).length;
      const gapNext = j + 1 < L.length ? L[j + 1].start - endOf(j) : 99;
      if (n >= 5 || gapNext >= 3) {
        blocks.push(cur);
        cur = [];
        n = 0;
      }
    });
    if (cur.length) blocks.push(cur);
    let changed = false;
    for (const b of blocks) {
      const sh = per[b[0]];
      const a = L[b[0]].start + sh - 1.5;
      const z = endOf(b[b.length - 1]) + sh + 1.5;
      const key = `${b[0]}:${sh.toFixed(1)}`;
      if (faDone.current.has(key) || !st.covered(a, z)) continue;
      faDone.current.add(key);
      const chars = b.flatMap((j) => pl.chars[j] ?? []);
      const total = b.reduce((n, j) => n + (L[j].parts.length || [...L[j].text].length), 0);
      if (chars.length < 3) continue;
      const r = alignChars(st, chars, pl.col, a, z);
      faStats.current.verses++;
      if (!r) continue;
      // where the file (moved) says each character is
      const expect = (c: AlignChar) => {
        const l = L[c.line];
        return (l.parts.length ? l.parts[c.part]?.start ?? l.start : c.part === 0 ? l.start : NaN) + sh;
      };
      const diffs = chars.map((c, i) => r.starts[i] - expect(c)).filter((d) => Number.isFinite(d)).sort((x, y) => x - y);
      const found = r.starts.filter((x) => Number.isFinite(x)).length;
      const med = diffs.length ? diffs[diffs.length >> 1] : 99;
      const dev = diffs.length ? diffs.map((d) => Math.abs(d - med)).sort((x, y) => x - y)[diffs.length >> 1] : 99;
      faStats.current.dev.push(Math.round(med * 100) / 100);
      faStats.current.conf.push(Math.round(r.conf * 100) / 100);
      if (r.conf < -4.5 || found < Math.max(3, total * 0.6) || Math.abs(med) > 1.5 || dev > 0.6) continue;
      faStats.current.ok++;
      // how long before the picture reached this line it was placed (seconds; below 0 = too late)
      faStats.current.ahead.push(Math.round((L[b[0]].start + sh - (transport.current?.time() ?? 0)) * 10) / 10);
      // the placed characters; the others (Latin letters, signs) keep their file time with the verse's correction
      for (const j of b) {
        const l = L[j];
        const ps = l.parts.length ? l.parts : [...l.text].map((t, i, all) => ({ start: l.start + ((l.end - l.start) * i) / all.length, end: l.start + ((l.end - l.start) * (i + 1)) / all.length, text: t }));
        const at = new Map<number, number>();
        chars.forEach((c, i) => c.line === j && Number.isFinite(r.starts[i]) && at.set(c.part, r.starts[i]));
        const starts = ps.map((p, i) => at.get(i) ?? p.start + sh + med);
        for (let i = 1; i < starts.length; i++) if (starts[i] < starts[i - 1]) starts[i] = starts[i - 1];
        const out = ps.map((p, i) => {
          const len = Math.max(0.08, p.end - p.start);
          const nx = i + 1 < starts.length ? starts[i + 1] : Infinity;
          return { start: starts[i], end: Math.max(starts[i] + 0.08, Math.min(starts[i] + len * 1.6, nx)), text: p.text };
        });
        faParts.current.set(j, out);
        faPending.current[String(j)] = out.map((p) => Math.max(0, Math.round(p.start * 100)));
        changed = true;
      }
    }
    return changed;
  };
  /**
   * Is this lyric file the song the original singer sings? The speech model's confidence tells:
   * the right words score about -2 or better, another song's words about -8 to -11, another version
   * with a few words changed about -2.5. Lyrics that clearly do not fit are replaced by the next file
   * found for the song, which is checked the same way; after a few tries the best one stays.
   */
  const lyricCheck = useRef<{ song: string; tried: Map<string, number>; busy: boolean; tries: number; done: boolean }>({ song: '', tried: new Map(), busy: false, tries: 0, done: false });
  const checkLyrics = () => {
    const sv = savedRef.current;
    const lc = lyricCheck.current;
    if (lc.song !== song.id) Object.assign(lc, { song: song.id, tried: new Map(), busy: false, tries: 0, done: false });
    const confs = faStats.current.conf;
    if (!sv?.ref || sv.mine || lc.busy || lc.done || confs.length < 5) return;
    const med = [...confs].sort((a, b) => a - b)[confs.length >> 1];
    lc.tried.set(sv.ref, med);
    if (med >= -5) return void (lc.done = true); // these are the words being sung
    const best = () => [...lc.tried.entries()].sort((a, b) => b[1] - a[1])[0];
    const settle = () => {
      lc.done = true;
      const [ref, score] = best();
      // none fits well: the one that fitted best stays (if it is not the one showing, it comes back)
      if (ref !== sv.ref && score > med) {
        void lyricsByRef(ref, sv.name ?? title, sv.dur ?? 0).then((hit) => hit && charts.set((c) => ({ ...c, [song.id]: fromHit(hit, { alt: sv.alt ?? 0 }) })));
      }
    };
    if (lc.tries >= 3) return settle();
    lc.busy = true;
    lc.tries++;
    const alt = (sv.alt ?? 0) + 1;
    void findLyrics(song.mv || title, transport.current?.duration() || 0, hint, alt, wantLyr)
      .then((hit) => {
        if (!hit || !hit.ref || lc.tried.has(hit.ref)) return settle();
        manualLyrics.current = false;
        alignHist.current = [];
        charts.set((c) => ({ ...c, [song.id]: fromHit(hit, { alt }) }));
      })
      .catch(() => settle())
      .finally(() => (lc.busy = false));
  };
  // the speech-alignment model (extension 0.6.0 and later): which lyric characters it should listen for
  const alignOn = backing && saved?.kind === 'lrc' && !!baseChart?.lines.length && verNum(ext.version) >= verNum('0.6.0');
  useEffect(() => {
    alignPlanRef.current = null;
    // another song or another lyric file: what was placed for the last one goes (the same one keeps it)
    const planKey = `${song.id}:${saved?.ref ?? ''}`;
    if (planKey !== faKey.current) {
      faKey.current = planKey;
      faParts.current.clear();
      faPending.current = {};
    }
    faDone.current.clear();
    faStats.current = { verses: 0, ok: 0, dev: [], conf: [], ahead: [] };
    if (!alignOn || !baseChart) return;
    let off = false;
    void (async () => {
      const v = await loadVocab();
      if (!v || off) return;
      const lines = baseChart.lines.map((l) => (l.parts.length ? l.parts.map((p) => p.text) : [...l.text]));
      // the model writes Simplified Chinese: character by character (a separator keeps them apart)
      const sim = (await simplified(lines.map((cs) => cs.join('\u0001')).join('\u0002'))).split('\u0002').map((x) => x.split('\u0001'));
      if (off || sim.length !== lines.length) return;
      const plan = alignPlan(sim.map((cs, i) => (cs.length === lines[i].length ? cs : [])), v);
      if (plan.ids.length < 5) return;
      const tag = `${song.id}:${saved?.ref ?? ''}:${plan.ids.length}`;
      alignStore.current.reset(tag);
      alignPlanRef.current = { tag, chars: plan.chars, ids: plan.ids, col: new Map(plan.ids.map((id, i) => [id, i + 1])) };
      extPost({ type: 'align-ids', tag, ids: plan.ids, modelUrl: alignUrl(), dur: transport.current?.duration() || 0 });
    })();
    return () => {
      off = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [alignOn, baseChart, song.id, saved?.ref]);
  useEffect(() => onAlign((m) => alignStore.current.add(m)), []);
  // what the AI placed goes to the shared song sheet (numbers only): the next singer of this MV has it at once
  useEffect(() => {
    if (phase !== 'live') return;
    const flush = () => {
      const ref = savedRef.current?.ref;
      const lines = faPending.current;
      if (!ref || !Object.keys(lines).length) return;
      faPending.current = {};
      shareCharTimes(song.id, ref, lines);
    };
    const id = window.setInterval(flush, 5000);
    // (closing the tab runs no clean-up: the page going away sends what is left)
    window.addEventListener('pagehide', flush);
    return () => {
      window.clearInterval(id);
      window.removeEventListener('pagehide', flush);
      flush();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, song.id]);
  // somebody already had the AI place this lyric file on this MV: use it from the first line
  useEffect(() => {
    const fa = sheet?.fa;
    if (!fa || !baseChart || saved?.kind !== 'lrc' || fa.ref !== saved.ref || saved.mine) return;
    let n = 0;
    for (const [k, cs] of Object.entries(fa.lines)) {
      const j = Number(k);
      const l = baseChart.lines[j];
      if (!l || faParts.current.has(j)) continue;
      const ps = l.parts.length ? l.parts : [...l.text].map((t) => ({ start: l.start, end: l.end, text: t }));
      if (cs.length !== ps.length) continue;
      const starts = cs.map((c) => c / 100);
      faParts.current.set(
        j,
        ps.map((p, i) => {
          const len = Math.max(0.08, p.end - p.start);
          const nx = i + 1 < starts.length ? starts[i + 1] : Infinity;
          return { start: starts[i], end: Math.max(starts[i] + 0.08, Math.min(starts[i] + len * 1.6, nx)), text: p.text };
        }),
      );
      n++;
    }
    if (n) setPartsVer((v) => v + 1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sheet, baseChart, saved?.ref, saved?.mine]);
  // the engine may have been opened again (Chrome closes quiet ones): it hears the request again now and then
  useEffect(() => {
    if (phase !== 'live') return;
    const id = window.setInterval(() => {
      const pl = alignPlanRef.current;
      if (pl) extPost({ type: 'align-ids', tag: pl.tag, ids: pl.ids, modelUrl: alignUrl(), dur: transport.current?.duration() || 0 });
    }, 8000);
    return () => window.clearInterval(id);
  }, [phase]);
  useEffect(() => {
    if (phase !== 'live' || saved?.kind !== 'lrc' || !baseChart?.lines.length) return;
    const chart = baseChart; // (the file's own timing: what is found here is what moves it)
    /** each line goes to where the original singer starts it (see core/follow) */
    const follow = () => {
      const vd = transport.current?.duration() || 0;
      const b = offsetBounds(vd, saved.dur ?? 0);
      if (b === null || saved.mine || !liveNotes.current.has()) return setWarp((w) => (w ? null : w));
      const off0 = (saved.offsetMs ?? 0) / 1000;
      const ln = liveNotes.current;
      // verse by verse over the separated vocal: a KTV file's characters, else the time a line takes to sing
      const per = ln.blockOffsets(
        chart.lines.map((l) => ({ start: l.start, end: Math.min(l.end, l.start + sungDur(l.text)), parts: l.parts.filter((p) => p.text.trim()) })),
        off0,
        typeof b === 'number' ? [-b, b] : b,
      );
      const next = per.map((o) => Math.round((o - off0) * 10) / 10);
      if (placeVerses(chart, per)) setPartsVer((v) => v + 1);
      checkLyrics();
      // lines heard to their end: where the voice is, character by character (worked out once per place)
      let fresh = false;
      chart.lines.forEach((l, j) => {
        if (!l.text.trim() || l.parts.length) return; // (a KTV line has its characters' times already)
        const a = l.start + off0 + next[j];
        const nx = j + 1 < chart.lines.length ? chart.lines[j + 1].start + off0 + next[j + 1] : Infinity;
        const b = Math.max(a + 0.3, Math.min(l.end + off0 + next[j], nx));
        if (a < ln.heardFrom() || ln.edge < b + 0.2) return;
        const key = a.toFixed(1) + ':' + b.toFixed(1);
        if (sungParts.current.get(j)?.key === key) return;
        sungParts.current.set(j, { key, parts: ln.charTimes(l.text, a - 0.15, b) });
        fresh = true;
      });
      if (fresh) setPartsVer((v) => v + 1);
      setWarp((w) => (w && w.length === next.length && w.every((x, i) => Math.abs(x - next[i]) < 0.15) ? w : next.some((x) => x !== 0) ? next : w ? null : w));
    };
    const id = window.setInterval(() => {
      follow();
      if (manualLyrics.current || saved.locked) return;
      const lines = chart.lines.filter((l) => l.text.trim()).map((l) => ({ start: l.start, end: Math.min(l.end, l.start + sungDur(l.text)) }));
      // the MV is as long as the recording the lyrics were timed to: they are right as they are
      const bounds = offsetBounds(transport.current?.duration() || 0, saved.dur ?? 0);
      if (bounds === null) {
        // ...so a shift left over from a guess goes back to none
        if ((saved.offsetMs ?? 0) !== 0 && !saved.mine && !saved.shared) patchChart({ offsetMs: 0, locked: false });
        return;
      }
      // An MV longer than the recording nearly always has its extra at the front (an opening scene, a
      // long intro). So the lyrics wait: they never start before singing has been heard, and when the
      // first singing is heard, the first line goes there. (The finer search below takes over later.)
      const vd = transport.current?.duration() || 0;
      const extra = vd - (saved.dur ?? 0);
      // (only for a long extra part: with a few seconds more, the whole-song match below is surer than one guessed first line)
      if (extra > 8 && (saved.dur ?? 0) > 0 && lines.length && liveNotes.current.heardFrom() < 3 && !firstFit.current) {
        const first = lines[0].start;
        const fv = liveNotes.current.firstSinging();
        const cur0 = (saved.offsetMs ?? 0) / 1000;
        const cap = extra + 3;
        if (fv !== null) {
          firstFit.current = true;
          const off = Math.max(-3, Math.min(cap, fv - first));
          if (Math.abs(off - cur0) >= 0.3) patchChart({ offsetMs: Math.round(off * 1000) });
          return;
        }
        // nothing sung up to where the song has been heard: the first line cannot be earlier than that
        const wait = Math.min(cap, liveNotes.current.edge - first);
        if (wait > cur0 + 0.5) patchChart({ offsetMs: Math.round(wait * 1000) });
        return;
      }
      const r = liveNotes.current.alignOffset(lines, bounds);
      // not clear yet: leave the lyrics where they are (a very clear answer may come from less singing)
      if (!r || !((r.voiced >= 12 && r.conf >= 1.15) || (r.voiced >= 5 && r.conf >= 1.5))) return;
      // settled: three answers in a row agree with plenty heard -> stop moving the lyrics
      const hist = alignHist.current;
      hist.push(r.off);
      if (hist.length > 3) hist.shift();
      const settled = hist.length === 3 && r.voiced > 30 && Math.max(...hist) - Math.min(...hist) < 0.35;
      if (settled) {
        manualLyrics.current = true;
        if (saved.ref) shareLyricTiming(song.id, { ref: saved.ref, name: saved.name ?? '', dur: saved.dur ?? 0, off: r.off, how: 'auto' });
      }
      const cur = (saved.offsetMs ?? 0) / 1000;
      if (Math.abs(r.off - cur) >= 0.3) patchChart({ offsetMs: Math.round(r.off * 1000), ...(settled ? { locked: true } : {}) });
      else if (settled) patchChart({ locked: true });
    }, 2000);
    return () => window.clearInterval(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, saved?.kind, saved?.offsetMs, saved?.locked, saved?.mine, baseChart]);

  /** The singer moves the lyrics earlier or later; they then stay where the singer put them. */
  const nudgeLyrics = (sec: number) => {
    if (!saved) return;
    manualLyrics.current = true;
    nudged.current = true;
    patchChart({ offsetMs: Math.round((saved.offsetMs ?? 0) + sec * 1000), locked: true, mine: true, shared: false });
  };
  // where this singer put the lyrics goes to the shared sheet when they leave the song
  const nudged = useRef(false);
  const savedRef = useRef(saved);
  savedRef.current = saved;
  useEffect(
    () => () => {
      const sv = savedRef.current;
      if (nudged.current && sv?.ref) shareLyricTiming(song.id, { ref: sv.ref, name: sv.name ?? '', dur: sv.dur ?? 0, off: (sv.offsetMs ?? 0) / 1000, how: 'manual' });
      nudged.current = false;
    },
    [song.id],
  );
  /** Wrong lyrics: take the next lyric file that was found for this song. */
  const otherLyrics = () => {
    if (!saved || lyricBusy) return;
    setLyricBusy(true);
    const alt = (saved.alt ?? 0) + 1;
    findLyrics(song.mv || title, transport.current?.duration() || 0, hint, alt, wantLyr)
      .then((hit) => {
        if (!hit) return;
        manualLyrics.current = false;
        alignHist.current = [];
        nudged.current = false;
        // the singer chose another file: the shared sheet's choice no longer applies here
        charts.set((c) => ({ ...c, [song.id]: fromHit(hit, { alt, mine: true }) }));
      })
      .finally(() => setLyricBusy(false));
  };
  /** Let the computer line the lyrics up again (after a nudge went wrong). */
  const autoLyrics = () => {
    manualLyrics.current = false;
    alignHist.current = [];
    patchChart({ offsetMs: 0, locked: false, mine: false, shared: false });
  };

  /**
   * What this page measured about the lyric timing, sent to our server so the timing can be checked
   * without asking the singer to copy anything: numbers only (when lines start, when singing was
   * heard, what shift is in use), never any sound.
   */
  const diagSent = useRef(0);
  const sendDiag = (why: string) => {
    if (!ytPlain || isDemo || diagSent.current >= 4) return;
    const sv = savedRef.current;
    const ch = live.current.chart;
    const tr = transport.current;
    if (!tr || !(tr.time() > 12)) return;
    diagSent.current++;
    const ln = liveNotes.current;
    const lines = (ch?.lines ?? []).filter((l) => l.text.trim());
    const st = extRef.current.status;
    let align: unknown = null;
    try {
      align = lines.length ? ln.alignOffset(lines.map((l) => ({ start: l.start, end: Math.min(l.end, l.start + sungDur(l.text)) })), 60) : null;
    } catch {
      align = 'error';
    }
    const body = {
      why,
      song: song.id,
      title: live.current.title,
      t: Math.round(tr.time()),
      vdur: Math.round(tr.duration() || 0),
      ext: { present: extRef.current.present, v: extRef.current.version, mode: st?.mode, speed: st?.speed, fellBack: !!extRef.current.fellBack, hq: (st?.diag as any)?.hq ?? null, model: liveModel(), tiers, gpu: gpuCache.current, ep: (st?.diag as any)?.ep ?? null },
      lyr: sv?.kind === 'lrc' ? { name: sv.name, ref: sv.ref, dur: sv.dur, off: (sv.offsetMs ?? 0) / 1000, locked: !!sv.locked, mine: !!sv.mine, shared: !!sv.shared, pinned: !!song.lrcRef, n: lines.length } : null,
      lines: lines.slice(0, 30).map((l) => Math.round(l.start * 100) / 100),
      // how far each verse was moved from the whole-song shift (KTV lyrics over the original singer)
      warp: warpRef.current ? [...new Set(warpRef.current)].slice(0, 12) : null,
      fa: alignPlanRef.current ? { ...faStats.current, frames: alignStore.current.size, eng: (st?.diag as { align?: unknown } | undefined)?.align ?? null, tried: Object.fromEntries(lyricCheck.current.tried) } : null,
      heard: { from: Math.round(ln.heardFrom() * 10) / 10, edge: Math.round(ln.edge * 10) / 10, secs: Math.round(ln.heard()), first: ln.firstSinging(), onsets: ln.onsets(0.35, 60), notes: ln.all().length },
      align,
      ua: navigator.userAgent.slice(0, 160),
    };
    void fetch('/api/diag', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body), keepalive: true }).catch(() => {});
  };
  const sendDiagRef = useRef(sendDiag);
  sendDiagRef.current = sendDiag;
  useEffect(() => {
    if (phase !== 'live') return;
    diagSent.current = 0;
    const a0 = window.setTimeout(() => sendDiagRef.current('25s'), 25000);
    const a = window.setTimeout(() => sendDiagRef.current('60s'), 60000);
    const b = window.setTimeout(() => sendDiagRef.current('150s'), 150000);
    return () => {
      window.clearTimeout(a0);
      window.clearTimeout(a);
      window.clearTimeout(b);
      sendDiagRef.current('leave');
    };
  }, [phase, song.id, run]);

  /** Everything needed to see where the backing track gets stuck, as text to copy. */
  const diagText = () => {
    const tr = transport.current;
    const d = (ext.status?.diag ?? {}) as Record<string, unknown>;
    const fmt2 = (x: unknown) => (typeof x === 'number' ? x.toFixed(2) : String(x ?? '-'));
    return [
      `擴充功能：${ext.present ? 'v' + ext.version : '沒偵測到'}，同意：${ext.consent ? '是' : '否'}，伴奏版：${backing ? '開' : '關'}`,
      `原版小視窗：${tr instanceof DualTransport ? `${tr.lead.playing() ? '播放中' : '沒在播'} ${fmt2(tr.lead.time())} 秒` : '-'}`,
      `主畫面：${tr instanceof DualTransport ? `${tr.main.playing() ? '播放中' : '沒在播'} ${fmt2(tr.main.time())} 秒${tr.syncing() ? '（等待同步）' : ''}` : '-'}`,
      `擷取：${ext.tap === 'connected' ? '已接上' : ext.tap === 'blocked' ? '被瀏覽器擋住' : '還沒接上'}`,
      `引擎：${ext.status?.state ?? '-'} / ${ext.status?.mode ?? '-'}，速度 ${fmt2(ext.status?.speed)} 倍，領先 ${fmt2(ext.status?.buffered)} 秒`,
      saved?.kind === 'lrc'
        ? `歌詞：${saved.name ?? '-'}｜MV ${fmt2(tr?.duration())} 秒／歌詞版本 ${fmt2(saved.dur)} 秒｜目前移 ${fmt2((saved.offsetMs ?? 0) / 1000)} 秒（${saved.mine ? '你調的' : saved.shared ? '共用歌譜' : saved.locked ? '自動對好' : Math.abs((tr?.duration() || 0) - (saved.dur ?? 0)) <= 2.5 ? '長度一樣，不移' : '自動對時中'}）`
        : '歌詞：沒有',
      d.hq ? `乾淨伴奏（存在這台電腦）：已存 ${(d.hq as any).have}／${(d.hq as any).dur} 秒，這次用了存好的 ${(d.hq as any).used} 秒、即時換上 ${(d.hq as any).live ?? 0} 秒，每次算 ${fmt2((d.hq as any).cost)} 秒，背景速度 ${fmt2((d.hq as any).bg)} 倍` : '',
      `收到聲音 ${d.blocks ?? '-'} 段（最後 ${fmt2(d.lastTap)} 秒），待播 ${d.segments ?? '-'} 段，已播 ${d.played ?? '-'} 段，重來 ${d.resets ?? '-'} 次`,
      d.ep ? `高品質模型跑在：${d.ep === 'wasm' ? 'CPU' : '顯示卡'}（實測 ${Object.entries(d.epTimes ?? {}).map(([k, v]) => `${k === 'wasm' ? 'CPU' : '顯示卡'} ${v}ms`).join('、') || '已記住'}）` : '',
      `引擎時鐘 ${fmt2(d.clock)} 秒（${d.playing ? '播放中' : '暫停'}），音訊 ${d.ctx ?? '-'}${d.err ? '，錯誤：' + d.err : ''}${ext.status?.message ? '，訊息：' + ext.status.message : ''}`,
      `瀏覽器：${navigator.userAgent}`,
    ].join('\n');
  };

  const changeVocal = (v: number) => {
    setVocal(v);
    if (transport.current instanceof LocalTransport) transport.current.setVocal(v);
    if (transport.current instanceof DualTransport) extPost({ type: 'vocal', level: extRef.current.fellBack ? 1 : v });
  };

  /** Key change for your own song: re-pitch the backing and the guide vocal from the originals. */
  const changeKey = async (k: number) => {
    if (k === key) return;
    if (ytCat) {
      // the MV's own key cannot change: move the notes you are scored on instead
      setKey(k);
      return;
    }
    if (!base.current || keyBusy) return;
    setKeyBusy(true);
    try {
      const b = base.current;
      const chans = [...b.inst, ...b.voc].map((c) => c.slice());
      const out = await runWorker({ type: 'shift', channels: chans, semitones: k }, undefined, chans.map((c) => c.buffer)).done;
      if (out.type === 'shifted' && transport.current instanceof LocalTransport) {
        transport.current.replace(out.channels.slice(0, 2), out.channels.slice(2));
        setKey(k);
      }
    } catch {
      /* keep the current key */
    } finally {
      setKeyBusy(false);
    }
  };

  /** Key change on a YouTube song: the extension re-pitches the backing; bars and scoring follow. */
  const changeLiveKey = (k: number) => {
    k = Math.max(-6, Math.min(6, k));
    setKey(k);
    extPost({ type: 'key', semitones: k });
  };

  const exportChart = () => {
    if (!local) return;
    const blob = new Blob([toUltraStar(local.title, local.notes)], { type: 'text/plain' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${local.title}.txt`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  };

  useEffect(() => () => mic.current.stop(), []);
  // keys: space play/pause, 1 2 3 original/guide/backing, up/down key, F full screen
  const keyRef = useRef<(e: KeyboardEvent) => void>(() => {});
  keyRef.current = (e) => {
    const el = e.target as HTMLElement | null;
    if (el && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName) && (el as HTMLInputElement).type !== 'range') return;
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const k = e.key.toLowerCase();
    if (k === 'f') toggleFocus();
    else if (phase !== 'live') return;
    else if (k === ' ') hud.playing ? transport.current?.pause() : transport.current?.play();
    else if (k === '1') vocalPreset(1);
    else if (k === '2') vocalPreset(guideLvl);
    else if (k === '3') vocalPreset(0);
    else if (k === 'arrowup' && backing) changeLiveKey(key + 1);
    else if (k === 'arrowdown' && backing) changeLiveKey(key - 1);
    else return;
    e.preventDefault();
  };
  useEffect(() => {
    const on = (e: KeyboardEvent) => keyRef.current(e);
    window.addEventListener('keydown', on);
    return () => window.removeEventListener('keydown', on);
  }, []);
  useEffect(() => {
    if (phase !== 'live' || !backing) return;
    // a computer too slow for a clean backing: the original, quietly, sings along instead of a muffled one
    if (basic) extPost({ type: 'vocal', level: 1 });
    else extPost({ type: 'vocal', level: vocalRef.current });
    if (musicVol !== 1 || basic) extPost({ type: 'volume', level: musicVol * (basic ? QUIET : 1) } as any);
    else extPost({ type: 'volume', level: 1 } as any);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, backing, basic]);
  const [howl, setHowl] = useState(false);
  // hearing yourself follows the settings while the mic runs
  useEffect(() => {
    if (phase === 'live') mic.current.setMonitor(cfg.monitor, cfg.monitorVol, cfg.echo);
  }, [phase, cfg.monitor, cfg.monitorVol, cfg.echo]);

  // keep the canvas sharp at any size
  useEffect(() => {
    const cv = canvasRef.current!;
    const fit = () => {
      const dpr = window.devicePixelRatio || 1;
      cv.width = Math.round(cv.clientWidth * dpr);
      cv.height = Math.round(cv.clientHeight * dpr);
    };
    fit();
    const ro = new ResizeObserver(fit);
    ro.observe(cv);
    return () => ro.disconnect();
  }, []);

  const finish = () => {
    const tr = transport.current;
    tr?.pause();
    mic.current.stop();
    const res = scorer.current.result();
    // a song followed on live bars is scored on them (free scoring alone is far too kind)
    const bs = barScore();
    if (res.mode === 'free' && bs !== null) {
      res.score = bs;
      res.grade = gradeOf(bs);
    }
    const ch = live.current.chart;
    if (res.mode === 'guide' && ch) res.extras = extras(ch);
    onDone(res, { id: song.id, title: live.current.title });
  };
  /** What to celebrate on the result screen. */
  const extras = (ch: Chart): ScoreExtras => {
    const c = coach.current;
    const g = scorer.current as GuideScorer;
    const scored = ch.notes.map((n, i) => ({ n, i })).filter(({ n }) => n.kind !== 'free');
    const hit = scored.filter(({ i }) => g.noteRatio(i) >= 0.5);
    const golden = scored.filter(({ n }) => n.kind === 'golden');
    let bestLine: ScoreExtras['bestLine'] = null;
    c.lines.forEach((ratio, li) => {
      const text = ch.lines[li]?.text;
      if (text && (!bestLine || ratio > bestLine.ratio)) bestLine = { text, ratio };
    });
    const similarity = scored.length ? hit.length / scored.length : 0;
    const longHit = hit.filter(({ n }) => n.end - n.start >= 1).length;
    const titles: string[] = [];
    if (golden.length && c.highHit.size >= Math.max(1, golden.length / 2)) titles.push('high');
    if (similarity >= 0.7) titles.push('stable');
    if (c.max >= 15) titles.push('combo');
    if (longHit >= 3) titles.push('long');
    if (!titles.length) titles.push('rising');
    return {
      maxCombo: c.max,
      highNotesHit: c.highHit.size,
      highNotesTotal: golden.length,
      highestHit: hit.length ? Math.max(...hit.map(({ n }) => n.midi + (g.transpose ?? 0))) : null,
      bestLine,
      similarity,
      titles,
    };
  };
  const finishRef = useRef(finish);
  finishRef.current = finish;

  // the loop: read the mic, score, draw
  useEffect(() => {
    if (phase !== 'live') return;
    let raf = 0;
    let prev = performance.now();
    let lastHud = 0;
    let done = false;
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      const tr = transport.current;
      const cv = canvasRef.current;
      if (!tr || !cv) return;
      const dt = Math.min(0.1, (now - prev) / 1000);
      prev = now;
      const L = live.current;
      const frame = mic.current.read(now);
      const time = tr.time();
      const playing = tr.playing();
      const tc = time - L.offset - L.latency; // chart time the voice we hear now belongs to
      let notes = L.chart?.hasPitch ? L.chart.notes : null;
      // no prepared bars: the ones the extension makes from the separated vocal (media time -> chart time)
      if (!notes && liveNotes.current.has()) {
        notes = liveNotes.current.between(time - 4, time + 8).map((n) => ({ ...n, start: n.start - L.offset, end: n.end - L.offset }));
      }
      const liveBars = !(L.chart?.hasPitch) && !!notes;

      if (playing) {
        const tp = trace.current;
        if (tp.length && tc < tp[tp.length - 1].t - 0.5) tp.length = 0; // jumped back
        const r = scorer.current.push(tc, frame.midi, dt);
        let shown = frame.midi;
        if (shown !== null && notes) {
          const target = nearestNote(notes, tc);
          if (target) shown = foldNear(shown, target.midi + L.transpose);
        }
        let hit = r.hit;
        if (liveBars && shown !== null && notes) {
          const target = nearestNote(notes, tc);
          hit = !!target && tc >= target.start - 0.15 && tc <= target.end + 0.15 && Math.abs(shown - (target.midi + L.transpose)) < 1;
        }
        tp.push({ t: tc, midi: shown, hit });
        while (tp.length && tp[0].t < tc - 10) tp.shift();

        // judge notes as they finish
        const g = scorer.current;
        if (g instanceof GuideScorer && notes && !liveBars) {
          const c = coach.current;
          while (c.idx < notes.length && notes[c.idx].end < tc) {
            const i = c.idx++;
            const n = notes[i];
            if (n.kind === 'free') continue;
            const ratio = g.noteRatio(i);
            if (ratio >= 0.5) {
              c.combo++;
              c.max = Math.max(c.max, c.combo);
              if (n.kind === 'golden' && !c.highHit.has(i)) {
                c.highHit.add(i);
                if (now - c.lastHigh > 2500) {
                  c.lastHigh = now;
                  pop(cheer('high'), 'gold');
                }
              }
              if ([5, 10, 20, 30, 50, 80, 120].includes(c.combo)) pop(cheer('combo', c.combo), 'combo');
            } else {
              c.combo = 0;
              const off = meanOffset(trace.current, n, L.transpose);
              // only clear misses, and rarely: hints should help, not nag
              if (off !== null && Math.abs(off) > 0.9 && now - c.lastHint > 10000) {
                c.lastHint = now;
                pop(cheer(off > 0 ? 'lower' : 'higher'), 'hint');
              }
            }
            // a line just ended: praise it if it went well
            if (notes[c.idx]?.line !== n.line) {
              const ln = notes.map((x, k) => ({ x, k })).filter(({ x }) => x.line === n.line && x.kind !== 'free');
              const lr = ln.length ? ln.reduce((a, { k }) => a + g.noteRatio(k), 0) / ln.length : 0;
              c.lines.set(n.line, lr);
              if (lr >= 0.8 && now - c.lastPraise > 3000) {
                c.lastPraise = now;
                pop(cheer('line'), 'praise');
              }
            }
          }
          if (c.combo !== comboRef.current) {
            comboRef.current = c.combo;
            setCombo(c.combo);
          }
        }
      }

      // live bars: judge each note as it ends (combo, praise, hints), like prepared songs
      if (playing && liveBars && notes) {
        const J = liveJudge.current;
        const c = coach.current;
        for (const n of notes) {
          if (n.end >= tc - 0.05 || n.end < tc - 1.5) continue;
          const key = Math.round(n.start * 20);
          if (J.done.has(key)) continue;
          J.done.add(key);
          let tot = 0;
          let hit = 0;
          let all = 0;
          for (const p of trace.current) {
            if (p.t < n.start || p.t > n.end) continue;
            all++;
            if (p.midi === null) continue;
            tot++;
            if (p.hit) hit++;
          }
          if (n.end - n.start < 0.25) continue; // too short to judge fairly
          const ratio = tot ? hit / tot : 0;
          // the score: every note of the melody counts by its length, sung or not
          J.w += n.end - n.start;
          J.h += (n.end - n.start) * Math.min(1, (all ? hit / all : 0) / 0.7); // (on pitch for most of the note = full marks)
          J.n++;
          if (ratio >= 0.5) {
            c.combo++;
            c.max = Math.max(c.max, c.combo);
            J.run++;
            const high = (J.mids.get(-1) ?? 0) && n.midi >= (J.mids.get(-1) ?? 999);
            if (high && now - c.lastHigh > 2500) {
              c.lastHigh = now;
              pop(cheer('high'), 'gold');
            } else if ([5, 10, 20, 30, 50, 80, 120].includes(c.combo)) pop(cheer('combo', c.combo), 'combo');
            else if (J.run >= 4 && now - c.lastPraise > 4000) {
              c.lastPraise = now;
              J.run = 0;
              pop(cheer('line'), 'praise');
            }
          } else {
            c.combo = 0;
            J.run = 0;
            const off = tot >= 5 ? meanOffset(trace.current, n, L.transpose) : null;
            if (off !== null && Math.abs(off) > 0.9 && now - c.lastHint > 10000) {
              c.lastHint = now;
              pop(cheer(off > 0 ? 'lower' : 'higher'), 'hint');
            }
          }
        }
        if (c.combo !== comboRef.current) {
          comboRef.current = c.combo;
          setCombo(c.combo);
        }
      }

      // a lyric line just ended: how did it go?
      if (playing && L.chart?.lines.length) {
        const LJ = lineJudge.current;
        const tl2 = time - L.offset;
        for (let j = 0; j < L.chart.lines.length; j++) {
          const ln = L.chart.lines[j];
          if (!ln.text.trim()) continue;
          const end = Math.min(ln.end, ln.start + sungDur(ln.text));
          if (end > tl2 - L.latency - 0.25) break;
          if (LJ.done.has(j)) continue;
          LJ.done.add(j);
          if (end < tl2 - 3) continue; // jumped past it
          let tot = 0;
          let sung = 0;
          let hit = 0;
          for (const p of trace.current) {
            if (p.t < ln.start - 0.2 || p.t > end + 0.2) continue;
            tot++;
            if (p.midi !== null) sung++;
            if (p.hit) hit++;
          }
          if (tot < 5 || sung / tot < 0.15) continue; // did not sing this one: say nothing
          // with bars to follow: how much of the singing was on them; without: how much of the line was sung
          const r = notes ? hit / Math.max(1, sung) : (sung / tot) * 0.8;
          const v = r >= 0.7 ? ['完美！', 'v-perfect'] : r >= 0.45 ? ['很棒', 'v-great'] : r >= 0.2 ? ['不錯', 'v-good'] : ['加油', 'v-try'];
          if (r >= 0.45) {
            LJ.stars += r >= 0.7 ? 2 : 1;
            setStars(LJ.stars);
          }
          setVerdict({ id: j, text: v[0], cls: v[1] });
        }
      }

      ktvRef.current?.style.setProperty('--t', String(time - L.offset));
      const ctx = cv.getContext('2d')!;
      const dpr = cv.width / Math.max(1, cv.clientWidth);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      if (notes) {
        drawDualLane(ctx, cv.clientWidth, cv.clientHeight, dual.current, {
          now: tc,
          trace: trace.current,
          notes,
          transpose: L.transpose,
          curve: L.layered?.curve,
          highlights: L.layered?.highlights ?? (liveBars && notes ? liveHighs(notes) : undefined),
          syl: sylNear(tc),
          knownTo: liveBars ? liveNotes.current.edge - L.offset : undefined,
          level: frame.level,
          combo: coach.current.combo,
        });
      } else {
        drawLane(ctx, cv.clientWidth, cv.clientHeight, lane.current, {
          now: tc,
          trace: trace.current,
          notes,
          transpose: L.transpose,
          live: frame.midi,
          level: frame.level,
        });
      }

      if (now - lastHud > 120) {
        lastHud = now;
        // why the lane is empty, when it is
        const e = extRef.current;
        let msg = '';
        if (!notes || !notes.length) {
          if (L.chart?.hasPitch) msg = '';
          else if (!e.present) msg = '灰條要裝免費擴充功能（電腦 Chrome）·  AI 會邊播邊畫出原唱的音';
          else if (!playing && !liveNotes.current.has()) msg = '按播放後，AI 聽幾秒就會畫出灰條';
          else if (e.status?.mode === 'classic') msg = '輕量 AI 沒載入：灰條可能不準（看「擴充功能 · 診斷」）';
          else if (!liveNotes.current.has()) msg = '🎧 AI 正在聽這首歌，灰條馬上出來…';
          else msg = '🎵 這段沒有人聲（前奏／間奏）';
        }
        if (msg !== laneMsgRef.current) {
          laneMsgRef.current = msg;
          setLaneMsg(msg);
        }
        if (mic.current.howl !== howlRef.current) {
          howlRef.current = mic.current.howl;
          setHowl(mic.current.howl);
        }
        setHud({
          score: barScore() ?? (liveBars ? 0 : scorer.current.live()),
          note: frame.midi !== null ? midiName(frame.midi) : '',
          level: frame.level,
          time,
          dur: tr.duration(),
          playing,
        });
      }
      if (tr.ended() && !done) {
        done = true;
        finishRef.current();
      }
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [phase]);

  /** How fast the clean model runs here (× real time): measured now, or remembered. */
  const aiSpeed = () => {
    const st = extRef.current.status;
    if (st?.mode === 'ai' && (st.speed ?? 0) > 0) return st.speed!;
    return Number(localStorage.getItem('urktv.midSpeed')) || 0;
  };
  /**
   * What the extension runs live: the clean (mid-weight) model. The basic one only where the clean
   * one cannot keep up with the song (a slow computer), or could not load.
   */
  // (the original singing along quietly needs no AI for its sound: the instant cut, which also gives the bars)
  const engineMode = (): 'ai' | 'classic' => (extRef.current.fellBack ? 'classic' : 'ai');
  const slowSince = useRef(0);
  /** This computer was too slow for the clean model the last time (looked at again after a week). */
  const knownSlow = () => Date.now() - Number(localStorage.getItem('urktv.midSlow3') || 0) < 86400e3;
  /** Speeds the clean model reported, one per run: a single slow first run (a cold start) proves nothing. */
  const runSpeeds = useRef<number[]>([]);
  const lastSpeed = useRef(0);
  const noteSpeed = (sp?: number) => {
    if (!sp || sp === lastSpeed.current) return;
    lastSpeed.current = sp;
    runSpeeds.current.push(sp);
  };
  /** Three runs in a row slower than the song: this computer cannot run the clean model live. */
  const clearlySlow = () => runSpeeds.current.length >= 3 && runSpeeds.current.slice(-3).every((x) => x < 0.97);
  const useBasic = (remember: boolean) => {
    if (extRef.current.fellBack) return;
    extRef.current.fellBack = true;
    // the high-quality model was the slow one: it is switched off, the standard model gets its chance next song
    if (hqOn()) {
      localStorage.setItem('urktv.backing', 'fast');
      setTierNote('這台電腦跑「最強」伴唱跟不上歌，已改回「快速」（下一首起）');
    }
    else if (remember) localStorage.setItem('urktv.midSlow3', String(Date.now()));
    setBasic(true);
    extPost({ ...startMsg(), type: 'setmode' });
  };
  /** The singer switched on the high-quality model on the test page (their graphics card does the work). */
  /** The singer chose the strongest backing (their graphics card does the work); else the fast one. */
  const hqOn = () => localStorage.getItem('urktv.backing') === 'best';
  const liveModel = () => (hqOn() ? 'roformer' : 'mid');
  const startMsg = () => {
    // tests: a model that answers at once stands in for a fast computer (?midurl=…)
    const testUrl = new URLSearchParams(location.search).get('midurl');
    // the video and its length: the backing worked out here is kept on this computer per video
    const vid = ytCat ? live.current.layered?.video?.id : song.id;
    const tr0 = transport.current;
    return { type: 'start', lead: LEAD, vocal: extRef.current.fellBack ? 1 : vocalRef.current, mode: engineMode(), modelUrl: testUrl || backingUrl(liveModel()), ortBase: ORT_BASE, model: liveModel(), liteBase: MODEL_BASE, bgUrl: backingUrl('mid'), pitchUrl: mUrl('pitch', ''), bgModel: 'mid', video: vid, dur: tr0?.duration() || (tr0 instanceof DualTransport ? tr0.lead.duration() : 0) || 0, bgAlways: /[?&]bgalways\b/.test(location.search) };
  };
  /** How far ahead the lead player should run, and how much backing to have before (re)starting. */
  const plan = (_left: number) => {
    // the original quietly: ready at once (the lead keeps the distance it has: shrinking it would pause it)
    if (engineMode() === 'classic') return { ahead: leadGap.current, resume: 1 };
    return { ahead: leadGap.current, resume: 2 };
  };

  /** Original 100 % / guide (the original faintly) / backing 0 %: only the vocal level changes. */
  const vocalPreset = (v: number) => {
    if (!backing) return;
    changeVocal(v);
  };
  const start = async (withMic: boolean) => {
    setMicErr(null);
    if (withMic) {
      if (!navigator.mediaDevices?.getUserMedia) setMicErr('stage.mic.insecure');
      else {
        try {
          await mic.current.start(cfg.micId || undefined);
        } catch (e: any) {
          const name = e?.name;
          if (name === 'OverconstrainedError' && cfg.micId) {
            // the remembered microphone is unplugged: fall back to the default one
            settings.set((s) => ({ ...s, micId: '' }));
            try {
              await mic.current.start();
            } catch {
              setMicErr('stage.mic.none');
            }
          } else setMicErr(name === 'NotFoundError' ? 'stage.mic.none' : 'stage.mic.denied');
        }
      }
    }
    const tr = transport.current;
    if (tr instanceof DualTransport) {
      // the lead player starts first and the chosen model gets its head start
      if (prerolled.current && tr.lead.time() > 0.5) {
        // it already did, while the singer looked at the page: keep that distance through the song
        leadGap.current = Math.max(LITE_AHEAD, Math.min(PRE_MAX + 1, tr.lead.time()));
      } else {
        if (prerolled.current) tr.lead.seek(0);
        extRef.current.fellBack = knownSlow();
        setBasic(extRef.current.fellBack);
        extPost(startMsg());
      }
      let started = false;
      const t0 = performance.now();
      startResends.current = 0;
      lastStartAt.current = 0;
      tr.startStaggered(
        () => {
          started = true;
          setPrep(null);
          // how long the start took on this computer, and why (the site's own diagnostics: no sound, no words)
          try {
            const st = extRef.current.status;
            const dg = (st?.diag ?? {}) as Record<string, unknown>;
            void fetch('/api/diag', { method: 'POST', headers: { 'content-type': 'application/json' }, keepalive: true, body: JSON.stringify({
              why: 'start', song: song.id, waitMs: Math.round(performance.now() - t0), mode: st?.mode, state: st?.state, speed: st?.speed,
              basic: !!extRef.current.fellBack, ext: extRef.current.version, ep: dg.ep ?? null, epTimes: dg.epTimes ?? null,
              cores: navigator.hardwareConcurrency, mem: (navigator as { deviceMemory?: number }).deviceMemory ?? null, preroll: prerolled.current,
              tiers, model: liveModel(), gpu: gpuCache.current, probe,
            }) }).catch(() => {});
          } catch {
            /* diagnostics are never in the way */
          }
          // the distance the lead has now is the distance it keeps
          leadGap.current = Math.max(LITE_AHEAD, Math.min(PRE_MAX + 1, tr.lead.time() - tr.main.time()));
          tr.ahead = leadGap.current;
        },
        () => {
          const st = extRef.current.status;
          const waited = performance.now() - t0;
          // the engine has said nothing since start was pressed (Chrome closed its page while it was
          // idle, and the start sent when the song page opened went with it): say start again
          const heardAt = (st as { at?: number } | null)?.at ?? 0;
          // (an engine page Chrome opened again says so itself: "lost")
          if ((st?.state === 'lost' || (heardAt < t0 && waited > 1500)) && waited - lastStartAt.current > 1500 && startResends.current < 6) {
            startResends.current++;
            lastStartAt.current = waited;
            extPost(startMsg());
          }
          // the clean model is not ready after a few seconds (first download, slow start): the song
          // starts now with the original singing along quietly; the next song has the model ready
          // (also when the model is there but this computer is too slow to have backing ready in time:
          // then it is remembered, and the next songs start at once)
          // (model loaded yet no backing in 8 s: this computer is too slow for it; still loading: maybe just the download)
          if (engineMode() === 'ai' && waited > START_WAIT) useBasic(st?.mode === 'ai');
          // nothing comes from the extension at all (no status, or it hears no sound): never stuck here —
          // the MV plays with its own sound, and what the extension said goes to the diagnostics
          if (waited > START_WAIT + 4000 && !stuckSent.current) {
            stuckSent.current = true;
            try {
              void fetch('/api/diag', { method: 'POST', headers: { 'content-type': 'application/json' }, keepalive: true, body: JSON.stringify({
                why: 'stuck', song: song.id, waitMs: Math.round(waited), present: extRef.current.present, ext: extRef.current.version, consent: ext.consent ?? null, tap: (ext as { tap?: string }).tap ?? null, resends: startResends.current,
                status: st ? JSON.stringify(st).slice(0, 3000) : null, lead: Math.round(tr.lead.time() * 10) / 10, leadPlaying: tr.lead.playing(), main: Math.round(tr.main.time() * 10) / 10,
                ua: navigator.userAgent.slice(0, 160), cores: navigator.hardwareConcurrency,
              }) }).catch(() => {});
            } catch {
              /* diagnostics are never in the way */
            }
            tr.fallbackToOriginal();
            extPost({ type: 'stop' });
            setBackingFailed(true);
            setPrep(null);
            return false;
          }
          // nothing usable from the extension at all after 12 s (it does not answer, cannot hear the video…):
          // the MV plays with its own sound, so the singer is never left waiting; and we are told why
          if (waited > START_WAIT + 4000 && !((st?.buffered ?? 0) >= 1)) {
            try {
              void fetch('/api/diag', { method: 'POST', headers: { 'content-type': 'application/json' }, keepalive: true, body: JSON.stringify({
                why: 'stuck', song: song.id, waitMs: Math.round(waited), present: extRef.current.present, ext: extRef.current.version,
                status: st ? { state: st.state, mode: st.mode, buffered: st.buffered, speed: st.speed, message: (st as { message?: string }).message ?? null, diag: st.diag ?? null } : null,
                lead: Math.round(tr.lead.time() * 10) / 10, leadPlaying: tr.lead.playing(), cores: navigator.hardwareConcurrency,
              }) }).catch(() => {});
            } catch {
              /* diagnostics are never in the way */
            }
            started = true;
            setPrep(null);
            extPost({ type: 'stop' });
            setBackingFailed(true);
            tr.fallbackToOriginal();
            return false;
          }
          if (st?.mode === 'ai') noteSpeed(st.speed);
          if (engineMode() === 'ai' && st?.mode === 'ai' && clearlySlow()) useBasic(true);
          // (singing starts within seconds, whatever is still loading: never a long wait)
          if (engineMode() === 'ai' && st?.mode !== 'ai') return false;
          // the lyrics are placed by the AI as the lead plays them: give it a head start (within the same few seconds)
          if (alignPlanRef.current && tr.lead.time() - tr.main.time() < ALIGN_AHEAD && waited < START_WAIT && !tr.lead.ended()) return false;
          const pl = plan(tr.duration() || 300);
          // as soon as a little backing is ready
          return (st?.buffered ?? 0) >= pl.resume;
        },
      );
      setPrep({ pct: null, label: '載入 AI 模型' });
      const cd = window.setInterval(() => {
        if (started || tr.started) {
          setPrep(null);
          return window.clearInterval(cd);
        }
        const st = extRef.current.status;
        if (!st || st.state === 'loading' || st.mode !== engineMode()) {
          setPrep({ pct: null, label: '載入 AI 模型（第一次要下載，之後很快）' });
          return;
        }
        const pl = plan(tr.duration() || 300);
        const b = Math.max(0, st.buffered ?? 0);
        setPrep({ pct: (b / Math.max(0.5, pl.resume)) * 100, label: 'AI 正在做這首歌的伴奏' });
      }, 250);
    } else tr?.play();
    setPhase('live');
  };

  /** Jump in the song (also over the intro). Scoring then counts only the notes you reached. */
  const seekTo = (t: number) => {
    const tr = transport.current;
    if (!tr) return;
    const d = tr.duration() || 0;
    const to = Math.max(0, d ? Math.min(t, d - 1) : t);
    // outside what the lead has heard the picture waits for the lead: only the short distance, not the long head start
    if (tr instanceof DualTransport && !(to >= tr.main.time() && to <= tr.lead.time() - 1)) leadGap.current = LITE_AHEAD;
    tr.seek(to + (live.current.offset || 0) * 0);
    trace.current = [];
    if (scorer.current instanceof GuideScorer) scorer.current.skipped = true;
    const notes = live.current.chart?.notes ?? [];
    const tc = to - live.current.offset;
    coach.current.idx = Math.max(0, notes.findIndex((n) => n.end >= tc));
    coach.current.combo = 0;
  };
  /** A long stretch with nothing to sing ahead (the intro, an interlude): where to jump to skip it. */
  const gapSkip = () => {
    const c = live.current.chart;
    if (!c?.lines.length) return null;
    const off = live.current.offset;
    const now = hud.time - off;
    const k = c.lines.findIndex((l) => l.text.trim() && l.start > now);
    if (k < 0) return null;
    const prev = c.lines.slice(0, k).reverse().find((l) => l.text.trim());
    const prevEnd = prev ? Math.min(prev.end, prev.start + sungDur(prev.text)) : -99;
    if (c.lines[k].start - now < 9 || now < prevEnd + 1) return null;
    return { to: Math.max(0, c.lines[k].start + off - 3), intro: !prev };
  };
  const restart = () => {
    setPhase('ready');
    setHud((h) => ({ ...h, score: 0, time: 0, playing: false }));
    setRun((r) => r + 1);
  };

  const patchChart = (p: Partial<SavedChart>) =>
    charts.set((c) => (c[song.id] ? { ...c, [song.id]: { ...c[song.id], ...p } } : c));
  const removeChart = () =>
    charts.set((c) => {
      const { [song.id]: _gone, ...rest } = c;
      return rest;
    });
  const setCfg = (p: Partial<typeof cfg>) => settings.set((s) => ({ ...s, ...p }));

  // lyrics
  const tl = hud.time - live.current.offset;
  const li = chart ? lineAt(chart.lines, tl) : -1;
  /** KTV rows: even lines on the top row (left), odd lines on the bottom row (right); each row shows
   *  its line until it has been sung, then the next one of its parity. */
  const ktvLine = (row: number) => {
    if (!chart) return -1;
    for (let j = row; j < chart.lines.length; j += 2) if (chart.lines[j].end > tl - 0.4) return j;
    return -1;
  };

  /** Lyric characters around now, with their sung times, to write on the bars. */
  const sylNear = (tc: number) => {
    const ch = live.current.chart;
    if (!ch?.lines.length) return undefined;
    const out: { start: number; end: number; text: string }[] = [];
    ch.lines.forEach((l, j) => {
      if (l.end < tc - 3 || l.start > tc + 7) return;
      // only characters whose sung time is really known go on the bars (web lyrics know just the line)
      for (const p of l.parts) out.push(p);
      void j;
    });
    return out;
  };
  /** High notes among the live bars: near the top of what the song has reached so far, and held. */
  const liveHighs = (notes: Note[]) => {
    const J = liveJudge.current;
    for (const n of notes) J.mids.set(Math.round(n.start * 20), n.midi);
    const all = [...J.mids.entries()].filter(([k]) => k >= 0).map(([, m]) => m).sort((a, b) => a - b);
    if (all.length < 12) return undefined; // not enough of the song heard yet to know what is high
    const top = all[Math.floor(all.length * 0.9)];
    const med = all[all.length >> 1];
    const bar = Math.max(top, med + 4);
    J.mids.set(-1, bar);
    return notes.filter((n) => n.midi >= bar && n.end - n.start >= 0.35).map((n) => ({ start: n.start, end: n.end, peak: midiName(n.midi + transpose) }));
  };
  /**
   * A web-lyrics line only says when it starts: it lights up evenly, character by character, over
   * the time such a line takes to sing. (Guessing each character from the live vocal made the
   * colour jump about; a steady sweep is what a KTV screen does.)
   */
  const lrcParts = (j: number) => {
    const line = chart!.lines[j];
    // how long the line is sung: singers fill most of the time to the next line; only when a long
    // pause follows (an interlude) is it the usual pace of that many characters
    const next = chart!.lines.slice(j + 1).find((l) => l.text.trim())?.start ?? line.end;
    const gap = Math.max(0.6, next - line.start);
    const pace = sungDur(line.text);
    const end = line.start + (gap <= pace * 2.2 ? gap * 0.9 : pace * 1.25);
    const chars = [...line.text];
    const units = chars.filter((c) => c.trim()).length || 1;
    const step = (end - line.start) / units;
    let u = 0;
    return chars.map((c) => {
      const start = line.start + u * step;
      if (c.trim()) u++;
      return { start, end: c.trim() ? start + step : start, text: c };
    });
  };

  return (
    <div className={'stage neon t3 t4' + (focus ? ' focus' : '')}>
      <div className="beams" aria-hidden="true">
        <i />
        <i />
        <i />
      </div>
      <header className="stage-top">
        <button className="btn ghost back-btn" onClick={onExit}>
          <Icon name="left" size={18} />
          {t('stage.back')}
        </button>
        <h1 className="stage-title">{isDemo ? t('stage.demoTitle') : title}</h1>
        <div className="hud">
          {combo >= 3 && (
            <span key={combo} className={'hud-combo' + (combo >= 10 ? ' hot' : '')}>
              連中 <b>×{combo}</b>
            </span>
          )}
          {stars > 0 && (
            <span className="hud-stars" title="唱得好的句子累積的星星">
              <Icon name="star" size={16} /> {stars}
            </span>
          )}
          <span className="hud-score">
            <small>{t('stage.score')}</small>
            <b>{Math.round(hud.score)}</b>
            {hud.score >= 40 && <em className="hud-grade">{gradeOf(hud.score)}</em>}
          </span>
          <span className="hud-mic" title="麥克風收到的音量">
            <i style={{ height: `${Math.round(Math.min(1, hud.level) * 100)}%` }} />
          </span>
          <button className="btn ghost small hud-focus" onClick={toggleFocus} title="專注模式：全螢幕、只留唱歌畫面（F）">
            <Icon name={focus ? 'min' : 'max'} size={16} />
            {focus ? '離開全螢幕' : '全螢幕'}
          </button>
        </div>
      </header>
      <NewVersion />
      <ExtUpdate />

      <div className="stage-grid">
        <section className="stage-main">
          <div className="screen">
          <div className={'video ' + (isDemo || (own && !local?.video) ? 'video-demo' : '')}>
            <div className="video-host" ref={hostRef} />
            {isDemo && <div className="demo-art">♪ Do · Re · Mi · Fa · Sol</div>}
            {own && !local?.video && <div className="demo-art">♪ {title}</div>}
            {ytErr && <div className="overlay error">{t(ytErr)}</div>}
            {phase === 'live' && backing && prep && (
              <Prep
                pct={prep.pct}
                label={prep.label}
              />
            )}
            {phase === 'live' && backing && !prep && hold !== null && (
              <Prep
                pct={hold}
                label="伴奏跟上中"
                sub={!basic && aiSpeed() > 0 && aiSpeed() < 1.1 ? '這台電腦算得比歌慢，可以改成原唱小聲陪唱' : undefined}
                onFast={!basic ? () => useBasic(true) : undefined}
              />
            )}
            {localErr && <div className="overlay error">{t('mine.missing')}</div>}
            {own && !local && !localErr && <div className="overlay">{t('mine.loading')}</div>}
            {phase === 'ready' && !ytErr && ytPlain && !prepared && (
              <div className="overlay prepare">
                <p className="prepare-title">開始之前，請先同意</p>
                <small className="muted prepare-note">
                  之後你點的每一首歌，都由<b>你自己的電腦</b>準備：{ext.present ? '去掉原唱做成伴唱、算出音高條、' : ''}向公開歌詞網站取得歌詞{ext.present ? '並對準原唱' : ''}。
                  全部只在你的電腦上進行、只供你自己唱歌用；本站不儲存也不提供任何音樂或歌詞。
                  {!ext.present && ' （伴唱要裝擴充功能）'}
                </small>
                {ext.present && (
                  <div className="model-list">
                    <b>同意後，會從各模型作者的官方頁面下載到你的電腦（只下載一次）：</b>
                    <ul>
                      {(['backing.fast', 'pitch', 'align.fast'] as const).map((k) =>
                        reg[k] ? (
                          <li key={k}>
                            {MODEL_USE[k]}：{reg[k].name}（{Math.round(reg[k].size / 1e6)}MB，{reg[k].license}）·{' '}
                            <a href={reg[k].source} target="_blank" rel="noopener">
                              官方頁面
                            </a>
                          </li>
                        ) : null,
                      )}
                    </ul>
                    <small className="muted">
                      共約 {Math.round((['backing.fast', 'pitch', 'align.fast'] as const).reduce((n, k) => n + (reg[k]?.size ?? 0), 0) / 1e6)}MB。
                      之後若選「最強」，會再問一次才下載。也可以自己到官方頁面下載。
                    </small>
                  </div>
                )}
                <button className="btn primary big start-btn" onClick={agree}>
                  {ext.present ? '我同意，一鍵從官方下載並準備我點的歌' : '我同意，用我的電腦準備我點的歌'}
                </button>
                <small className="muted">只需要同意一次</small>
              </div>
            )}
            {phase === 'ready' && !ytErr && (!own || local) && (!ytPlain || prepared) && (
              <div className="overlay">
                <button className="btn primary big start-btn" onClick={() => start(true)}>
                  <Icon name="mic" size={24} />
                  {t('stage.start')}
                </button>
                <p className="muted">{t('stage.startHint')}</p>
                <button className="btn link" onClick={() => start(false)}>
                  {t('stage.noMicStart')}
                </button>
              </div>
            )}
          </div>
          <div className={'ktv' + (chart && chart.lines.length ? '' : ' empty')} ref={ktvRef} aria-live="off">
            {chart && chart.lines.length > 0 ? (
              [0, 1].map((row) => {
                const j = ktvLine(row);
                const line = j >= 0 ? chart.lines[j] : null;
                const prevEnd = j > 0 ? chart.lines[j - 1].end : -99;
                const dots = line && line.start - tl > 0 && line.start - tl <= 3 && line.start - prevEnd > 2 ? Math.ceil(line.start - tl) : 0;
                return (
                  <p key={row + ':' + j} className={'ktv-row ' + (row ? 'r' : 'l') + (j === li ? ' now' : '')}>
                    {dots > 0 && <span className="ktv-dots">{'●'.repeat(dots)}</span>}
                    {line &&
                      (line.parts.length ? line.parts : lrcParts(j)).map((p, k) => (
                        <span
                          key={k}
                          className="ktv-ch"
                          style={{ ['--s' as string]: p.start, ['--d' as string]: Math.max(0.05, p.end - p.start) } as React.CSSProperties}
                        >
                          {p.text}
                        </span>
                      ))}
                  </p>
                );
              })
            ) : (
              ytPlain && !chart && !lyricsAsked ? (
                <p className="lyric-next">同意後，歌詞會出現在這裡</p>
              ) : (
                <p className="lyric-next">{chart ? '♪' : ytPlain && lyricsAsked && !ext.present ? '找不到可用的歌詞（裝擴充功能可以找更多來源）' : ytPlain && phase === 'live' ? '這首歌還沒找到歌詞' : ''}</p>
              )
            )}
            {verdict && <i key={'f' + verdict.id} className={'ktv-flash ' + verdict.cls} aria-hidden="true" />}
            {verdict && (
              <span key={verdict.id} className={'verdict ' + verdict.cls}>
                {verdict.text}
              </span>
            )}
            {ytPlain && saved?.kind === 'lrc' && phase === 'live' && (
              <div className="ktv-nudge">
                <button onClick={() => nudgeLyrics(-0.5)} title="歌詞比歌聲慢時按這個">
                  歌詞早一點
                </button>
                <button onClick={() => nudgeLyrics(0.5)} title="歌詞比歌聲快時按這個">
                  歌詞晚一點
                </button>
                {saved.shared && (
                  <span title="別的歌手已經對好這支 MV 的歌詞時間">
                    <Icon name="check" size={13} /> 已對好時間
                  </span>
                )}
              </div>
            )}
          </div>

          <div className={'lane-wrap' + (guide ? ' dual' : '')}>
            <canvas ref={canvasRef} className="lane" />
            {laneMsg && <div className="lane-msg">{laneMsg}</div>}
            <div className="pops" aria-live="polite">
              {pops.map((p) => (
                <div key={p.id} className={'pop pop-' + p.kind}>
                  {p.text}
                </div>
              ))}
            </div>
          </div>
          </div>
          {(phase === 'live' || (ytAny && !backingFailed)) && (
            <div className="console">
              {phase === 'live' && (
                <div className="c-transport">
                  <button className="c-play" onClick={() => (hud.playing ? transport.current?.pause() : transport.current?.play())} aria-label={hud.playing ? t('stage.pause') : t('stage.resume')}>
                    <Icon name={hud.playing ? 'pause' : 'play'} size={22} />
                  </button>
                  {!isDemo && (
                    <>
                      <button className="c-ic" onClick={() => seekTo(hud.time - 10)} aria-label="-10" title="倒退 10 秒">
                        <Icon name="back" />
                      </button>
                      <span className="seek-time">{fmt(drag ?? hud.time)}</span>
                      <input
                        className="seek"
                        type="range"
                        min={0}
                        max={Math.max(1, Math.floor(hud.dur))}
                        step={1}
                        value={drag ?? Math.floor(hud.time)}
                        aria-label={t('stage.seek')}
                        style={{ ['--p' as string]: `${hud.dur ? ((drag ?? hud.time) / hud.dur) * 100 : 0}%`, ['--k' as string]: `${hud.dur ? Math.min(100, (Math.max(drag ?? hud.time, liveNotes.current.edge) / hud.dur) * 100) : 0}%` } as React.CSSProperties}
                        title={liveNotes.current.edge > hud.time + 1 ? `AI 已經先算到 ${fmt(liveNotes.current.edge)}（藍色）` : undefined}
                        onChange={(e) => setDrag(Number(e.target.value))}
                        onPointerUp={() => drag !== null && (seekTo(drag), setDrag(null))}
                        onKeyUp={() => drag !== null && (seekTo(drag), setDrag(null))}
                        onBlur={() => setDrag(null)}
                      />
                      <span className="seek-time">{fmt(hud.dur)}</span>
                      <button className="c-ic" onClick={() => seekTo(hud.time + 10)} aria-label="+10" title="快轉 10 秒">
                        <Icon name="fwd" />
                      </button>
                      {(() => {
                        const g = gapSkip();
                        return g ? (
                          <button className="c-pill skip-gap" onClick={() => seekTo(g.to)}>
                            <Icon name="skip" size={16} />
                            {g.intro ? t('stage.skipIntro') : '跳過間奏'}
                          </button>
                        ) : null;
                      })()}
                    </>
                  )}
                </div>
              )}
              {ytAny && !backingFailed && (
                <div className="c-row sing-mode">
                  <div className="c-group">
                    <span className="c-label">人聲</span>
                    <div className="c-seg" role="radiogroup" aria-label="原唱、導唱或伴唱">
                      {(
                        [
                          ['原唱', 1],
                          ['導唱', guideLvl],
                          ['伴唱', 0],
                        ] as const
                      ).map(([label, v]) => {
                        const on = backing ? Math.abs(vocal - v) < 0.01 : v === 1;
                        return (
                          <button key={label} role="radio" aria-checked={on} disabled={v !== 1 && !ext.present} className={on ? 'on' : ''} onClick={() => vocalPreset(v)}>
                            {label}
                          </button>
                        );
                      })}
                    </div>
                    {backing && (
                      <label className="c-slide" title="原唱人聲大小：拉到你喜歡的導唱程度">
                        <input
                          type="range"
                          min={0}
                          max={1}
                          step={0.05}
                          value={vocal}
                          aria-label="原唱人聲大小"
                          style={{ ['--p' as string]: `${vocal * 100}%` } as React.CSSProperties}
                          onChange={(e) => {
                            const v = Number(e.target.value);
                            changeVocal(v);
                            // a level between the ends becomes this singer's guide level
                            if (v > 0.02 && v < 0.98) {
                              setGuideLvl(v);
                              localStorage.setItem('urktv.guide', String(v));
                            }
                          }}
                        />
                        <span>{Math.round(vocal * 100)}%</span>
                      </label>
                    )}
                  </div>
                  {backing && (
                    <div className="c-group" title="升降 Key：伴奏、導唱、灰條一起移（↑ ↓）">
                      <span className="c-label">音調</span>
                      <div className="c-step">
                        <button onClick={() => changeLiveKey(key - 1)} disabled={key <= -6} aria-label="降 Key">
                          <Icon name="minus" size={16} />
                        </button>
                        <b>{key === 0 ? '原調' : (key > 0 ? '+' : '') + key}</b>
                        <button onClick={() => changeLiveKey(key + 1)} disabled={key >= 6} aria-label="升 Key">
                          <Icon name="plus" size={16} />
                        </button>
                      </div>
                    </div>
                  )}
                  <div className="c-group c-end">
                    {phase === 'live' && (
                      <>
                        <button className="c-pill c-big" onClick={restart} title="從頭再唱一次">
                          <Icon name="redo" size={20} />
                          重唱
                        </button>
                        <button className="c-pill c-big" onClick={onNext ?? finish} title={onNext ? '不看成績，直接唱下一首' : '結束這首，看成績'}>
                          <Icon name="next" size={20} />
                          {onNext ? '切歌' : '結束'}
                        </button>
                      </>
                    )}
                    <details className="mixer">
                      <summary className="c-pill" title="音樂、耳機裡自己的聲音、殘響">
                        <Icon name="sliders" size={17} />
                        音量
                      </summary>
                      <div className="mixer-pop">
                        {backing && (
                          <label>
                            <span>音樂 {Math.round(musicVol * 100)}%</span>
                            <input type="range" min={0} max={1.5} step={0.05} value={musicVol} onChange={(e) => changeMusic(Number(e.target.value))} />
                          </label>
                        )}
                        <label>
                          <span>聽到自己 {cfg.monitor ? Math.round(cfg.monitorVol * 100) + '%' : '關'}</span>
                          <input type="range" min={0} max={1.5} step={0.05} value={cfg.monitor ? cfg.monitorVol : 0} onChange={(e) => setCfg({ monitor: Number(e.target.value) > 0, monitorVol: Number(e.target.value) || cfg.monitorVol })} />
                        </label>
                        <label>
                          <span>殘響 {Math.round(cfg.echo * 100)}%</span>
                          <input type="range" min={0} max={1} step={0.05} value={cfg.echo} onChange={(e) => setCfg({ echo: Number(e.target.value) })} />
                        </label>
                        <small className="muted">聽到自己建議戴耳機，才不會回授。</small>
                      </div>
                    </details>
                    {phase === 'live' && (
                      <button className={'c-pill c-more' + (tools ? ' on' : '')} onClick={() => setTools(!tools)} aria-expanded={tools}>
                        <Icon name="grid" size={17} />
                        更多
                      </button>
                    )}
                  </div>
                </div>
              )}
              {!ext.present && ytAny && !backingFailed && (
                <p className="muted small sing-mode-note">
                  導唱、伴唱、升降 Key 要裝免費擴充功能（電腦 Chrome）·{' '}
                  <a href="extension.html" target="_blank" rel="noopener">
                    一分鐘裝好
                  </a>
                </p>
              )}
              {tools && phase === 'live' && (ytAny || own) && (
                <div className="c-tools">
                  <div className="c-group" title="男生唱女生的歌按男調，女生唱男生的歌按女調">
                    <span className="c-label">快速換調</span>
                    <div className="c-seg">
                      {(
                        [
                          ['男調', -5],
                          ['原調', 0],
                          ['女調', 5],
                        ] as const
                      ).map(([label, k]) => (
                        <button key={label} className={key === k ? 'on' : ''} disabled={!backing && !own} onClick={() => (own ? changeKey(k) : changeLiveKey(k))}>
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                  {backing && (
                    <div className="c-group tier" title="伴唱由你的電腦計算：快速＝一般電腦都行；最強＝去人聲最乾淨，要高階獨立顯卡">
                      <span className="c-label">伴唱</span>
                      <div className="c-seg">
                        <button className={tiers.backing === 'fast' ? 'on' : ''} onClick={() => chooseTier('backing', 'fast')}>
                          快速
                        </button>
                        <button className={tiers.backing === 'best' ? 'on' : ''} onClick={() => chooseTier('backing', 'best')}>
                          最強
                        </button>
                      </div>
                      <small className="tier-note">
                        最強：顯示卡實測要約 {Math.round((((reg['backing.best']?.work?.gflop ?? 3187.7) / (reg['backing.best']?.work?.seconds ?? 7.953)) * 1.5) / GPU_MARGIN)} GFLOPS（每秒十億次運算）以上，第一次下載 {Math.round((reg['backing.best']?.size ?? 464e6) / 1e6)}MB。
                        {(() => {
                          const x = bestSpeed();
                          if (x === null) return ' 正在測這台電腦…';
                          if (x === 0) return ' 這台電腦：沒有可用的顯示卡，只能用「快速」。';
                          return ` 這台電腦實測：顯示卡約 ${(probe as { gflops: number }).gflops} GFLOPS → 「最強」約 ${x.toFixed(1)} 倍速，${x >= 1.5 ? '✅ 可以用' : '❌ 不夠（要 1.5 倍以上）'}。`;
                        })()}{' '}
                        <a href="bench.html" target="_blank" rel="noopener">
                          完整測速
                        </a>
                      </small>
                    </div>
                  )}
                  {backing && (
                    <div className="c-group tier" title="AI 聽原唱、把歌詞的每個字放到唱的時間">
                      <span className="c-label">歌詞對齊</span>
                      <div className="c-seg">
                        <button className={tiers.align === 'fast' ? 'on' : ''} onClick={() => chooseTier('align', 'fast')}>
                          快速
                        </button>
                        <button className={tiers.align === 'best' ? 'on' : ''} onClick={() => chooseTier('align', 'best')}>
                          最強
                        </button>
                      </div>
                      <small className="tier-note">
                        快速下載 {Math.round((reg['align.fast']?.size ?? 63e6) / 1e6)}MB；最強更準，下載 {Math.round((reg['align.best']?.size ?? 367e6) / 1e6)}MB（一般電腦可用，第一次較久）
                      </small>
                    </div>
                  )}
                  <div className="c-group" title="聽自己的聲音時變聲（建議戴耳機）">
                    <span className="c-label">變聲</span>
                    <div className="c-seg">
                      {(
                        [
                          ['本人', 0],
                          ['可愛', 7],
                          ['怪獸', -6],
                        ] as const
                      ).map(([label, v]) => (
                        <button
                          key={label}
                          className={voiceFx === v ? 'on' : ''}
                          onClick={() => {
                            setVoiceFx(v);
                            mic.current.setVoice(v);
                            if (v !== 0 && !cfg.monitor) setCfg({ monitor: true });
                          }}
                        >
                          {label}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div className="c-group">
                    <span className="c-label">氣氛</span>
                    <div className="c-sfx">
                      {(Object.keys(SFX) as SfxKind[]).map((k) => (
                        <button
                          key={k}
                          className="chip-btn sfx"
                          title={SFX[k].label}
                          onClick={() => {
                            playSfx(k);
                            pop(`${SFX[k].icon} ${SFX[k].label}`, 'praise');
                          }}
                        >
                          {SFX[k].icon}
                        </button>
                      ))}
                    </div>
                  </div>
                  {ytPlain && saved?.kind === 'lrc' && (
                    <div className="c-group lyric-tools" title={`現在的歌詞：${saved.name ?? '網路歌詞'}`}>
                      <span className="c-label">歌詞</span>
                      <div className="c-seg">
                        {saved.locked && (
                          <button onClick={autoLyrics} title="交給電腦重新對時">
                            自動對時
                          </button>
                        )}
                        <button onClick={otherLyrics} disabled={lyricBusy} title={`現在的歌詞：${saved.name ?? '網路歌詞'}。不是這首歌？換下一份`}>
                          {lyricBusy ? '找歌詞中…' : '歌詞不對，換一份'}
                        </button>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}
          {micErr && <p className="notice warn">{t(micErr)}</p>}
          {!guide && !liveNotes.current.has() && <p className="notice">{t('stage.mode.free.hint')}</p>}
        </section>

        <aside className="stage-side">
          <div className="card scorebox">
            <div className="label">{t('stage.score')}</div>
            <div className="score-num">{Math.round(hud.score)}</div>
            <div className="meter" aria-hidden="true">
              <i style={{ width: `${Math.round(hud.level * 100)}%` }} />
            </div>
            {guide && (
              <div className={'combo' + (combo >= 5 ? ' hot' : '')}>
                {t('stage.combo')} ×{combo}
              </div>
            )}
            <div className="row between">
              <span className="label">{t('stage.note')}</span>
              <strong className="note-name">{hud.note || '–'}</strong>
            </div>
            <div className="label time">
              {fmt(hud.time)} / {fmt(hud.dur)}
            </div>
          </div>

          {phase === 'live' && (
            <div className="card col end-card">
              <button className="btn primary with-ic" onClick={finish}>
                <Icon name="flag" size={18} />
                {t('stage.finish')}
              </button>
              <button className="btn with-ic" onClick={restart}>
                <Icon name="redo" size={18} />
                {t('stage.restart')}
              </button>
              {onNext && (
                <button className="btn" onClick={onNext} title="不看成績，直接唱下一首">
                  <Icon name="next" size={18} /> 切歌
                </button>
              )}
              {nextTitle && <p className="muted small">{t('queue.next', { title: nextTitle })}</p>}
            </div>
          )}

          {ytAny && (
            <div className="card col backing-card">
              {backingFailed && <p className="notice warn">{t('ext.failed')}</p>}
              {backing && (
                <>
                  {/* the lead player must stay visible and uncovered (YouTube rules): it sits here, not over the MV */}
                  <div className="lead-box" title={t('ext.leadTitle')}>
                    <span className="lead-label">
                      <i className="ai-dot" /> AI 即時計算中
                    </span>
                    <div className="lead-host" ref={leadRef} />
                    <span className="lead-note">AI 正從這裡聽歌、做出你的伴奏（會比畫面早幾秒）。不用操作它。</span>
                  </div>
                  {ext.status && (
                    <small className="muted">
                      {ext.status.state === 'error'
                        ? t(ext.status.message === 'audio-blocked' ? 'ext.blocked' : 'ext.error')
                        : ext.status.state === 'loading'
                          ? t('ext.loading')
                          : ext.status.mode === 'ai'
                            ? t('ext.ai', { x: (ext.status.speed ?? 0).toFixed(1) })
                            : ext.status.mode === 'lite'
                              ? `輕量 AI 分析中（${(ext.status.speed ?? 0).toFixed(1)} 倍即時）`
                              : t('ext.classic')}
                      {ext.status.buffered !== undefined && phase === 'live' ? ' · ' + t('ext.ahead', { s: Math.max(0, ext.status.buffered).toFixed(1) }) : ''}
                    </small>
                  )}
                  {tierNote && <div className="notice small">{tierNote}</div>}
                  {basic && !backingFailed && (
                    <div className="notice warn small">
                      這台電腦算乾淨伴奏比歌慢，所以改成「原唱小聲陪唱」（不給悶悶的伴奏）。
                      <button
                        className="btn small"
                        onClick={() => {
                          localStorage.removeItem('urktv.midSlow3');
                          extRef.current.fellBack = false;
                          setBasic(false);
                          restart();
                        }}
                      >
                        再試一次乾淨伴奏
                      </button>
                    </div>
                  )}
                  {(() => {
                    const h = (ext.status?.diag as any)?.hq as { have: number; dur: number; used: number; live?: number } | null | undefined;
                    if (!h || !(h.dur > 0)) return null;
                    const pct = Math.min(100, Math.round((h.have / h.dur) * 100));
                    return (
                      <small className="hq-kept" title="更乾淨的伴奏是這台電腦自己算的，只存在這台電腦，不會上傳">
                        {pct >= 97 ? '✨ 這首的乾淨伴奏已存在這台電腦，之後一開就有' : (h.live ?? 0) > 2 ? `✨ 正在播更乾淨的伴奏（邊唱邊算，已存 ${pct}%）` : h.used > 0 ? `✨ 正在用這台電腦存好的乾淨伴奏（已存 ${pct}%）` : pct > 0 ? `✨ 邊唱邊在背景準備更乾淨的伴奏 ${pct}%（存在這台電腦，下次直接用）` : ''}
                      </small>
                    );
                  })()}
                </>
              )}
              <details className="diag">
                <summary className="small muted">{ext.present ? `擴充功能 v${ext.version}` : '擴充功能未安裝'} · 診斷</summary>
                <button
                  className="btn small diag-btn"
                  onClick={async () => {
                    try {
                      await navigator.clipboard.writeText(diagText());
                      setDiagCopied(true);
                    } catch {
                      /* the text is shown below to copy by hand */
                    }
                  }}
                >
                  📋 {diagCopied ? t('ext.diagCopied') : t('ext.diagCopy')}
                </button>
                <pre className="diag-pre">{diagText()}</pre>
                <a className="small" href="extension.html" target="_blank" rel="noopener">
                  安裝／更新擴充功能
                </a>
              </details>
            </div>
          )}

          <details className="card col more-settings">
            <summary>進階設定</summary>
          <div className="card col">
            <label className="field">
              <span>{t('stage.difficulty')}</span>
              <select value={cfg.difficulty} onChange={(e) => setCfg({ difficulty: e.target.value as Difficulty })}>
                <option value="easy">{t('stage.difficulty.easy')}</option>
                <option value="normal">{t('stage.difficulty.normal')}</option>
                <option value="hard">{t('stage.difficulty.hard')}</option>
              </select>
            </label>
            <label className="field">
              <span>
                {t('stage.latency')} · {cfg.latencyMs} ms
              </span>
              <input
                type="range"
                min={0}
                max={300}
                step={10}
                value={cfg.latencyMs}
                onChange={(e) => setCfg({ latencyMs: Number(e.target.value) })}
              />
            </label>
            {isDemo && (
              <label className="field">
                <span>{t('stage.guideVol')}</span>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={cfg.guideVolume}
                  onChange={(e) => setCfg({ guideVolume: Number(e.target.value) })}
                />
              </label>
            )}
          </div>

          <div className="card col">
            <label className="check">
              <input type="checkbox" checked={cfg.monitor} onChange={(e) => setCfg({ monitor: e.target.checked })} />
              🎧 {t('stage.monitor')}
            </label>
            {cfg.monitor && (
              <>
                <label className="field">
                  <span>
                    {t('stage.monitorVol')} · {Math.round(cfg.monitorVol * 100)}%
                  </span>
                  <input type="range" min={0} max={1.5} step={0.05} value={cfg.monitorVol} onChange={(e) => setCfg({ monitorVol: Number(e.target.value) })} />
                </label>
                <label className="field">
                  <span>
                    {t('stage.echo')} · {Math.round(cfg.echo * 100)}%
                  </span>
                  <input type="range" min={0} max={1} step={0.05} value={cfg.echo} onChange={(e) => setCfg({ echo: Number(e.target.value) })} />
                </label>
                <small className="muted">{t('stage.monitorHint')}</small>
              </>
            )}
            {howl && (
              <div className="notice warn">
                {t('stage.howl')}{' '}
                <button className="btn small" onClick={() => mic.current.setMonitor(cfg.monitor, cfg.monitorVol, cfg.echo)}>
                  {t('stage.howlOn')}
                </button>
              </div>
            )}
          </div>

          </details>

          {own && local && (
            <div className="card col">
              {hasAudio ? (
                <label className="field">
                  <span>
                    {t('mine.vocal')} · {Math.round(vocal * 100)}%
                  </span>
                  <input type="range" min={0} max={1} step={0.05} value={vocal} onChange={(e) => changeVocal(Number(e.target.value))} />
                </label>
              ) : (
                <p className="muted small">{backing ? t('ext.backingNote') : t('stage.assisted')}</p>
              )}
              <div className="field">
                <span>
                  {t('stage.key')} · {key > 0 ? '+' : ''}
                  {key} {t('common.semitone')}
                  {keyBusy ? ' · ' + t('mine.keyBusy') : ''}
                </span>
                {ytCat && <small className="muted">{t('stage.keyNotes')}</small>}
                <div className="row">
                  <button className="btn small" disabled={keyBusy || key <= -6} onClick={() => changeKey(key - 1)}>
                    ♭ −1
                  </button>
                  <button className="btn small" disabled={keyBusy || key === 0} onClick={() => changeKey(0)}>
                    0
                  </button>
                  <button className="btn small" disabled={keyBusy || key >= 6} onClick={() => changeKey(key + 1)}>
                    ♯ +1
                  </button>
                </div>
              </div>
              <button className="btn link" onClick={exportChart}>
                {t('mine.export')}
              </button>
            </div>
          )}

        </aside>
      </div>
    </div>
  );
}
