// The URKTV extension (Chrome, computer): makes the backing track on this computer from the MV
// that is playing. This module talks to it through window messages.
import { useSyncExternalStore } from 'react';

export interface ExtStatus {
  state: 'loading' | 'running' | 'fallback' | 'error' | 'lost';
  mode?: string;
  speed?: number;
  buffered?: number;
  message?: string;
  diag?: Record<string, unknown>;
}
export interface ExtState {
  present: boolean;
  consent: boolean;
  version?: string;
  status?: ExtStatus;
  /** The lead player's frame: connected to the extension, blocked by the browser, or not yet. */
  tap?: 'connected' | 'blocked';
  /** The AI could not be used this session (model failed to load, or switched to classic). */
  fellBack?: boolean;
}

let state: ExtState = { present: false, consent: false };
/** What the speech-alignment model heard (see core/alignFrames): handed to whoever listens. */
export interface AlignMsg {
  tag: string;
  t0: number;
  fps: number;
  n: number;
  k: number;
  q: string;
}
const alignSubs = new Set<(m: AlignMsg) => void>();
const lyricsWait = new Map<number, (r: { status: number; body: unknown } | null) => void>();
let lyricsId = 0;
/**
 * Lyrics, fetched by the extension on this computer (the site's server never handles lyric text).
 * path: "lyrics/…" as the site's server used to answer it. Null without the extension (0.7.0+).
 */
export function extLyrics(path: string): Promise<{ status: number; body: unknown } | null> {
  const v = state.version ?? '0';
  const num = (x: string) => x.split('.').reduce((a, y) => a * 1000 + (Number(y) || 0), 0);
  if (!state.present || num(v) < num('0.7.0')) return Promise.resolve(null);
  const id = ++lyricsId;
  return new Promise((ok) => {
    lyricsWait.set(id, ok);
    setTimeout(() => lyricsWait.has(id) && (lyricsWait.delete(id), ok(null)), 20000);
    extPost({ type: 'lyrics', id, path });
  });
}
export const onAlign = (f: (m: AlignMsg) => void) => {
  alignSubs.add(f);
  return () => void alignSubs.delete(f);
};
const subs = new Set<() => void>();
const set = (p: Partial<ExtState>) => {
  state = { ...state, ...p };
  subs.forEach((f) => f());
};

if (typeof window !== 'undefined') {
  window.addEventListener('message', (e) => {
    if (e.source !== window || e.data?.source !== 'urktv-ext') return;
    const m = e.data;
    if (m.type === 'ready') set({ present: true, consent: !!m.consent, version: m.version });
    else if (m.type === 'status') {
      if (m.mode === 'tap') {
        set({ tap: m.state === 'error' ? 'blocked' : 'connected' });
        if (m.state !== 'error') return;
      }
      if (m.state === 'fallback') set({ fellBack: true });
      set({ status: { state: m.state, mode: m.mode, speed: m.speed, buffered: m.buffered, message: m.message, diag: m.diag, at: performance.now() } as any });
    }
    else if (m.type === 'align') alignSubs.forEach((f) => f(m));
    else if (m.type === 'lyrics-reply') {
      const w = lyricsWait.get(m.id);
      if (w) {
        lyricsWait.delete(m.id);
        w({ status: m.status, body: m.body });
      }
    }
  });
  // ask: the extension answers if it is installed
  setTimeout(() => extPost({ type: 'hello' }), 0);
}

export function extPost(m: Record<string, unknown>) {
  window.postMessage({ source: 'urktv-page', ...m }, location.origin);
}

export const useExtension = () =>
  useSyncExternalStore(
    (f) => (subs.add(f), () => subs.delete(f)),
    () => state,
  );

/** How far the hidden-lead player runs ahead of the visible one (seconds): room for the AI to work. */
export const LEAD = 9;

/** The newest extension version (the one the site offers). */
export const EXT_LATEST: string = __EXT_VERSION__;
const num = (v: string) => v.split('.').map(Number).reduce((a, x) => a * 1000 + (x || 0), 0);
/** The installed extension is older than the one the site offers. */
export const extOutdated = (v?: string) => !!v && num(v) < num(EXT_LATEST);
/** Light AI: how far the lead player runs ahead (it works in 4 s windows with 1 s look-ahead). */
export const LITE_AHEAD = 4;
