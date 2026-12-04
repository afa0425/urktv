// The extension's engine page is closed (Chrome closes quiet ones) before or right after start: the
// engine says it lost the song, the page sends start again, and the AI backing starts (about 6 s).
// If nothing at all came back, the MV would play with its own sound after 12 s and a "stuck" report go out.
const { chromium } = require('playwright');
(async () => {
  const ext = '/home/user/urktv/extension/dist';
  const ctx = await chromium.launchPersistentContext('', { headless: true, channel: 'chromium', viewport: { width: 1360, height: 900 }, locale: 'zh-TW',
    args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] });
  const sw = ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker');
  const p = await ctx.newPage(); const errs = []; const diags = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.route('**/api/diag', (r) => { diags.push(JSON.parse(r.request().postData() || '{}').why); r.fulfill({ status: 200, body: '{}' }); });
  await p.goto('http://localhost:4173/?fakeyt#');
  await p.waitForSelector('.h-search input');
  await p.fill('.h-search input', 'https://youtu.be/abcdefghijk');
  await p.locator('.h-search button').click();
  await p.waitForSelector('.lead-box');
  await p.waitForTimeout(1000);
  // MODE=cold: the engine page is gone before start (Chrome closes it when idle): start must bring it back
  // MODE=dead (default): it goes away right after start: the song must still start
  const cold = process.env.MODE === 'cold';
  if (cold) { await sw.evaluate(() => chrome.offscreen.closeDocument().catch(() => {})); await p.waitForTimeout(500); }
  const t0 = Date.now();
  await p.getByRole('button', { name: '我同意，用我的電腦準備我點的歌' }).click({ timeout: 5000 }).catch(() => {}); await p.waitForTimeout(1500);
  await p.getByRole('button', { name: /開始演唱/ }).first().click();
  await p.waitForTimeout(300);
  if (!cold) await sw.evaluate(() => chrome.offscreen.closeDocument().catch(() => {}));
  let at = 0;
  for (let i = 0; i < 100; i++) {
    await p.waitForTimeout(250);
    const d = await p.evaluate(() => document.querySelector('.seek-time')?.textContent || '');
    if (d && d !== '0:00') { at = Date.now() - t0; break; }
  }
  console.log('picture playing after', at ? (at / 1000).toFixed(1) + ' s' : 'NEVER (25 s)');
  console.log('notice:', await p.locator('.notice.warn').allInnerTexts());
  console.log('reports:', diags);
  console.log('errors:', errs.length ? errs : 'none');
  await ctx.close();
})();
