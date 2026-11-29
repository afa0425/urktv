// A picture of the home page: the scenes, one decade chosen, one scene opened.
const { chromium } = require('playwright');
(async () => {
  const out = process.argv[2] || '/tmp/urktv-e2e/home.png';
  const b = await chromium.launch();
  const c = await b.newContext({ viewport: { width: Number(process.argv[3] || 1440), height: Number(process.argv[4] || 1000) }, deviceScaleFactor: Number(process.argv[5] || 1), locale: 'zh-TW' });
  const p = await c.newPage(); const errs = [];
  p.on('pageerror', e => errs.push(e.message));
  await p.goto(process.env.SITE_URL || 'http://localhost:4173/'); await p.waitForSelector('.scene-card', { timeout: 15000 }); await p.waitForTimeout(1500);
  const all = await p.locator('.scene-card').count();
  await p.locator('.scene-card').first().click(); await p.waitForTimeout(2500);
  await p.screenshot({ path: out });
  await p.getByRole('radio', { name: '90 年代' }).click(); await p.waitForTimeout(600);
  const n90 = await p.locator('.scene-card').count();
  await p.locator('.scene-card.sc-heartbreak').click(); await p.waitForTimeout(2500);
  await p.screenshot({ path: out.replace('.png', '-90.png') });
  console.log('scenes:', all, '| with 90s chosen:', n90, '| songs shown:', await p.locator('.scene-song').count(), '| errors:', errs.length ? errs : 'none');
  await b.close();
})().catch(e => { console.error('FAILED', e.message); process.exit(1); });
