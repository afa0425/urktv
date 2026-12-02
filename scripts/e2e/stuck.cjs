// The extension stops answering (its engine page closed over and over): the MV must still start, with its own sound.
const { chromium } = require('playwright');
(async () => {
  const ext = '/home/user/urktv/extension/dist';
  const ctx = await chromium.launchPersistentContext('', { headless: true, channel: 'chromium', viewport: { width: 1360, height: 900 }, locale: 'zh-TW',
    args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] });
  const sw = ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker');
  const p = await ctx.newPage(); const errs = []; p.on('pageerror', e => errs.push(e.message));
  await p.route('**/api/diag', (r) => { console.log('diag sent:', r.request().postData().slice(0, 300)); r.fulfill({ status: 200, body: '{}' }); });
  await p.goto('http://localhost:4173/?fakeyt#');
  await p.waitForSelector('.h-search input');
  await p.fill('.h-search input', 'https://youtu.be/abcdefghijk');
  await p.locator('.h-search button').click();
  await p.waitForSelector('.lead-box');
  await p.waitForTimeout(1000);
  // from now on the engine never runs: every message to it is dropped
  await sw.evaluate(() => { setInterval(() => chrome.offscreen.closeDocument().catch(() => {}), 100); });
  const t0 = Date.now();
  await p.getByRole('button', { name: /開始演唱/ }).first().click();
  let at = 0;
  for (let i = 0; i < 200; i++) {
    await p.waitForTimeout(200);
    const d = await p.evaluate(() => document.querySelector('.seek-time')?.textContent || '');
    if (d && d !== '0:00') { at = Date.now() - t0; break; }
  }
  console.log('picture playing after', at ? (at / 1000).toFixed(1) + ' s' : 'NEVER');
  console.log('notice:', (await p.locator('.notice.warn').allInnerTexts()).join(' | ').slice(0, 120));
  console.log('errors:', errs.length ? errs : 'none');
  await ctx.close();
})();
