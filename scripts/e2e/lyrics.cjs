// Lyrics only when the singer asks: a song from the song book shows the "get lyrics" button; after
// pressing it, the extension (this computer) fetches the KTV lyrics; the site's server answers 410.
const { chromium } = require('playwright');
(async () => {
  const ext = '/home/user/urktv/extension/dist';
  const ctx = await chromium.launchPersistentContext('', { headless: true, channel: 'chromium', viewport: { width: 1360, height: 900 }, locale: 'zh-TW',
    args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] });
  ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker');
  const p = await ctx.newPage(); const errs = []; const server = [];
  p.on('pageerror', e => errs.push(e.message));
  p.on('request', (r) => { if (r.url().includes('/api/lyrics')) server.push(r.url()); });
  await p.goto('http://localhost:4173/?fakeyt&debug#');
  await p.waitForSelector('.scene-card', { timeout: 15000 });
  await p.locator('.scene-card').first().click();
  await p.waitForSelector('.scene-song');
  await p.locator('.scene-song').first().click();
  await p.waitForSelector('.lead-box', { timeout: 20000 });
  await p.waitForTimeout(2500);
  const before = await p.evaluate(() => window.urktvLyricState().lines?.length ?? 0);
  const btn = await p.getByRole('button', { name: '我同意，用我的電腦準備我點的歌' }).count();
  console.log('before asking: lines', before, '| button shown', btn);
  await p.getByRole('button', { name: '我同意，用我的電腦準備我點的歌' }).click();
  let n = 0;
  for (let i = 0; i < 30 && !n; i++) {
    await p.waitForTimeout(1000);
    n = await p.evaluate(() => window.urktvLyricState().lines?.length ?? 0);
  }
  const first = await p.evaluate(() => (window.urktvLyricState().lines || []).slice(0, 2).map((l) => l.map((x) => x[0]).join('')));
  console.log('after asking: lines', n, first, '| requests to the site server for lyrics:', server.length);
  console.log('errors:', errs.length ? errs : 'none');
  await ctx.close();
})();
