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
  const p = await ctx.newPage(); const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto('http://localhost:4173/?fakeyt&debug#');
  await p.waitForSelector('.h-search input');
  await p.fill('.h-search input', 'https://youtu.be/faTestSong1');
  await p.locator('.h-search button').click();
  await p.waitForSelector('.lead-box');
  await p.waitForTimeout(1500);
  await p.getByRole('button', { name: /開始演唱/ }).first().click();
  let s = null;
  for (let i = 0; i < 40; i++) {
    await p.waitForTimeout(1000);
    s = await p.evaluate(() => window.urktvLyricState && window.urktvLyricState());
    if (i >= 28) break; // (the test song is 22 s)
  }
  console.log('plan', s.plan, 'frames', s.frames, 'fa', JSON.stringify(s.fa), 'offset', s.offset, 'warp', JSON.stringify(s.warp), 'heard', JSON.stringify(s.heard), 'vdur', s.vdur, '\nengine', JSON.stringify(s.eng), s.mode);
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
  console.log('errors:', errs.length ? errs : 'none');
  await ctx.close();
})();
