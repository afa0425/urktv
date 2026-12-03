import { lyricsGet } from './lyrics';
// Relays messages: page <-> offscreen engine, and the YouTube tap's audio blocks -> offscreen engine.
let pageTab: number | null = null;
let creating: Promise<void> | null = null;

async function ensureOffscreen() {
  const url = chrome.runtime.getURL('offscreen.html');
  const ctxs = await (chrome.runtime as any).getContexts?.({ contextTypes: ['OFFSCREEN_DOCUMENT'], documentUrls: [url] });
  if (ctxs && ctxs.length) return;
  if (!creating) {
    creating = chrome.offscreen
      .createDocument({ url: 'offscreen.html', reasons: [chrome.offscreen.Reason.AUDIO_PLAYBACK, chrome.offscreen.Reason.WORKERS], justification: 'Plays the backing track made from the video on this computer; runs the vocal-removal model in a worker.' })
      .catch((e) => engineTrouble('engine page could not open: ' + String(e?.message ?? e)))
      .finally(() => (creating = null));
  }
  await creating;
}

/** Something went wrong on our side: the page shows the original and reports it. */
function engineTrouble(message: string) {
  if (pageTab != null) chrome.tabs.sendMessage(pageTab, { to: 'page', msg: { type: 'status', state: 'error', message } }).catch(() => {});
}

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
/**
 * To the engine page. Chrome closes that page when it has been quiet for a while; a page just
 * opened again needs a moment before it listens, and a message sent in that moment is lost (that
 * lost "start" left the song waiting for ever). So: tried again until it is heard.
 */
async function toEngine(msg: unknown) {
  for (let i = 0; i < 40; i++) {
    try {
      await chrome.runtime.sendMessage({ to: 'engine', msg });
      return;
    } catch (e: any) {
      if (!/receiving end|establish connection/i.test(String(e?.message ?? e))) return;
      await sleep(100);
    }
  }
  engineTrouble('engine page does not answer');
}

chrome.runtime.onMessage.addListener((m: any, sender) => {
  // lyrics the singer asked for on the song's page: fetched here, on their own computer
  if (m?.to === 'offscreen' && m.from === 'page' && m.msg?.type === 'lyrics') {
    const tab = sender.tab?.id;
    const { id, path } = m.msg as { id: number; path: string };
    void lyricsGet(String(path)).then((r) => tab != null && chrome.tabs.sendMessage(tab, { to: 'page', msg: { type: 'lyrics-reply', id, ...r } }).catch(() => {}));
    return;
  }
  if (m?.to === 'offscreen' && m.from === 'page') {
    const tab = sender.tab?.id;
    if (tab != null) pageTab = tab;
    void ensureOffscreen().then(() => toEngine(m.msg));
    // the player frames only take the sound while a backing session runs
    if (tab != null && m.msg?.type === 'start') {
      // give the engine a moment, then arm the frames (the lead player is the unmuted one)
      setTimeout(() => chrome.tabs.sendMessage(tab, { type: 'arm' }).catch(() => {}), 300);
    }
    if (tab != null && m.msg?.type === 'stop') chrome.tabs.sendMessage(tab, { type: 'disarm' }).catch(() => {});
  } else if (m?.to === 'page' && pageTab != null) {
    chrome.tabs.sendMessage(pageTab, m).catch(() => {});
  } else if (m?.to === 'page-status' && pageTab != null) {
    chrome.tabs.sendMessage(pageTab, { to: 'page', msg: m.msg }).catch(() => {});
  }
});

chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== 'tap') return;
  port.onMessage.addListener((block) => {
    if (port.sender?.tab?.id !== pageTab) return; // only the tab that started singing
    chrome.runtime.sendMessage({ to: 'engine', msg: block }).catch(() => {});
  });
});
