// The speech-alignment model end to end: a test "song" made of sample speech (public/bench/fa-test.wav)
// and a KTV lyric file timed 0.8 s late. The characters shown must end up where they are really said.
// Run: node scripts/e2e/align.cjs scripts/e2e/fa-test.json  (needs npm run build with public/models/zh-align-*, both preview servers)
const { chromium } = require('playwright');
const fs = require('fs');
(async () => {
  const T = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const ext = '/home/user/urktv/extension/dist';
  const ctx = await chromium.launchPersistentContext('', { headless: true, channel: 'chromium', viewport: { width: 1360, height: 900 }, locale: 'zh-TW',
    args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] });
  ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker');
  await ctx.addInitScript((krc) => {
    // (this test machine is too slow for the AI backing; the quick cut from the start keeps the vocal whole)
    localStorage.setItem('urktv.midSlow3', String(Date.now()));
    localStorage.setItem('hs.charts', JSON.stringify({ faTestSong1: { raw: krc, kind: 'lrc', offsetMs: 0, transpose: 0, auto: 8, name: '測試（KTV 逐字）', dur: 21.8, locked: true, ref: 'K:1:ABCDEF12' } }));
  }, T.krc);
  // the shared song sheet, kept here (the preview server has no Worker)
  let sheet = null;
  const posted = [];
  await ctx.route('**/api/sheet/**', (r) => {
    const q = r.request();
    if (q.method() === 'POST') {
      const b = JSON.parse(q.postData() || '{}');
      posted.push(Object.keys(b).join(','));
      if (b.fa) sheet = { lyr: null, bars: null, fa: { ref: b.fa.ref, lines: { ...(sheet?.fa?.lines ?? {}), ...b.fa.lines } } };
      return r.fulfill({ status: 200, contentType: 'application/json', body: '{"ok":true}' });
    }
    return r.fulfill({ status: 200, contentType: 'application/json', body: JSON.stringify(sheet) });
  });
  const p = await ctx.newPage(); const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto('http://localhost:4173/?fakeyt&debug#');
  await p.waitForSelector('.h-search input');
  await p.fill('.h-search input', 'https://youtu.be/faTestSong1');
  await p.locator('.h-search button').click();
  await p.waitForSelector('.lead-box');
  await p.waitForTimeout(1500);
  await p.getByRole('button', { name: /我同意/ }).click({ timeout: 5000 }).catch((e) => console.log('agree:', e.message.split('\n')[0])); await p.waitForTimeout(1500);
  if (process.env.DEBUG) { console.log('buttons', await p.locator('.overlay button').allInnerTexts()); await p.screenshot({ path: '/tmp/urktv-e2e/align-after-agree.png' }); }
  await p.getByRole('button', { name: /開始演唱/ }).first().click();
  let s = null;
  for (let i = 0; i < 40; i++) {
    await p.waitForTimeout(1000);
    s = await p.evaluate(() => window.urktvLyricState && window.urktvLyricState());
    if (i >= 28) break; // (the test song is 22 s)
  }
  console.log('pitch model', JSON.stringify(s.pitch), 'bars', s.bars, '\ncheck', JSON.stringify(s.check), 'plan', s.plan, 'frames', s.frames, 'fa', JSON.stringify(s.fa), 'offset', s.offset, 'warp', JSON.stringify(s.warp), 'heard', JSON.stringify(s.heard), 'vdur', s.vdur, '\nengine', JSON.stringify(s.eng), s.mode);
  const shown = s.lines.flat();
  const truth = T.truth.flat();
  // compare character by character, in order
  const errsAbs = [];
  let k = 0;
  for (const [c, t] of truth) {
    while (k < shown.length && !shown[k]) k++;
    if (k >= shown.length) break;
    errsAbs.push(Math.abs(shown[k][1] - t));
    k++;
  }
  errsAbs.sort((a, b) => a - b);
  console.log('characters', errsAbs.length, 'median error', errsAbs[errsAbs.length >> 1]?.toFixed(2), 's, 90%', errsAbs[Math.floor(errsAbs.length * 0.9)]?.toFixed(2), 's (file was', T.err, 's late)');
  // a second singer of the same MV: the AI's timing comes with the shared sheet, before anything is heard
  await p.close({ runBeforeUnload: true }); // (leaving the song shares what is left)
  await new Promise((r) => setTimeout(r, 1000));
  const p2 = await ctx.newPage();
  await p2.goto('http://localhost:4173/?fakeyt&debug#');
  await p2.waitForSelector('.h-search input');
  await p2.fill('.h-search input', 'https://youtu.be/faTestSong1');
  await p2.locator('.h-search button').click();
  await p2.waitForSelector('.lead-box');
  await p2.waitForTimeout(2500);
  const s2 = await p2.evaluate(() => window.urktvLyricState());
  if (process.env.DEBUG) console.log('sheet', JSON.stringify(sheet).slice(0, 300), '\nshown', JSON.stringify(s2.lines.slice(0, 2)));
  const shown2 = s2.lines.flat();
  const e2 = truth.map(([, t], i) => (shown2[i] ? Math.abs(shown2[i][1] - t) : 9)).sort((a, b) => a - b);
  console.log('shared:', posted.filter((x) => x.includes('fa')).length, 'posts with character times; second visit, before start: median error', e2[e2.length >> 1].toFixed(2), 's, 90%', e2[Math.floor(e2.length * 0.9)].toFixed(2), 's');
  console.log('errors:', errs.length ? errs : 'none');
  await ctx.close();
})();
