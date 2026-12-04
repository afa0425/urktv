// A computer known to be too slow for the clean backing: the original sings along quietly instead.
const { chromium } = require('playwright');
(async () => {
  const ext = '/home/user/urktv/extension/dist';
  const ctx = await chromium.launchPersistentContext('', { headless: true, channel: 'chromium', viewport: { width: 1360, height: 900 }, locale: 'zh-TW',
    args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] });
  ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker', { timeout: 15000 });
  const p = await ctx.newPage(); const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto('http://localhost:4173/?fakeyt#');
  await p.evaluate(() => localStorage.setItem('urktv.midSlow2', String(Date.now())));
  await p.reload();
  await p.waitForSelector('.h-search input');
  await p.fill('.h-search input', 'https://youtu.be/abcdefghijk');
  await p.locator('.h-search button').click();
  await p.waitForSelector('.lead-box');
  await p.waitForTimeout(1500);
  await p.getByRole('button', { name: '我同意，用我的電腦準備我點的歌' }).click({ timeout: 5000 }).catch(() => {}); await p.waitForTimeout(1500);
  await p.getByRole('button', { name: /開始演唱/ }).first().click();
  await p.waitForTimeout(4000);
  await p.getByRole('radio', { name: '伴唱' }).click();
  await p.waitForTimeout(14000);
  const d = await ctx.serviceWorkers()[0].evaluate(() => chrome.runtime.sendMessage({ to: 'engine-diag' }));
  console.log('using:', d.using, '| vocal level:', d.vocGain, '| inst rms:', d.instRms, '| voc rms:', d.vocRms, '| volume:', d.volume ?? d.master ?? '(not reported)');
  console.log('notice:', await p.locator('.notice.warn').allInnerTexts());
  console.log('errors:', errs.length ? errs : 'none');
  await ctx.close();
})();
