const { chromium } = require('playwright');
(async () => {
  const ext = '/home/user/urktv/extension/dist';
  const ctx = await chromium.launchPersistentContext('', { headless: true, channel: 'chromium', viewport: { width: 1360, height: 900 }, locale: 'zh-TW',
    args: [`--disable-extensions-except=${ext}`, `--load-extension=${ext}`, '--use-fake-ui-for-media-stream', '--use-fake-device-for-media-stream'] });
  ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker');
  const p = await ctx.newPage();
  for (const round of [1, 2]) {
    await p.goto('http://localhost:4173/?fakeyt&r=' + round + '#');
    await p.waitForSelector('.h-search input');
    await p.fill('.h-search input', 'https://youtu.be/abcdefghij' + round);
    await p.locator('.h-search button').click();
    await p.waitForSelector('.lead-box');
    await p.waitForTimeout(round === 1 ? 1000 : 3000);
    const t0 = Date.now();
    await p.getByRole('button', { name: '我同意，用我的電腦準備我點的歌' }).click({ timeout: 5000 }).catch(() => {}); await p.waitForTimeout(1500);
    await p.getByRole('button', { name: /開始演唱/ }).first().click();
    if (!(await p.locator('details.diag[open]').count())) await p.locator('details.diag summary').click({ timeout: 2000 }).catch(() => {});
    for (let i = 0; i < 40; i++) {
      await p.waitForTimeout(500);
      const d = (await p.locator('.diag-pre').innerText({ timeout: 300 }).catch(() => '')).split('\n').filter(l => /原版小視窗|主畫面|引擎/.test(l)).join(' | ');
      const prep = await p.locator('.prep-label').innerText({ timeout: 300 }).catch(() => '-');
      console.log(round, ((Date.now() - t0) / 1000).toFixed(1), prep, '|', d.slice(0, 170));
      if (/主畫面：播放中/.test(d)) break;
    }
  }
  await ctx.close();
})();
