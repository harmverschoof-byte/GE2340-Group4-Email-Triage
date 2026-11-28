// Screenshot every <figure id=...> of figures.html to <outdir>/<id>.png (2x for slides).
// Usage: node eval/render_figures.js figures/figures.html figures
const { chromium } = require('playwright');
const path = require('path');
(async () => {
  const [html, outdir] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1600, height: 900 }, deviceScaleFactor: 2 });
  await page.goto('file://' + path.resolve(html));
  await page.evaluate(() => document.fonts.ready);
  for (const fig of await page.$$('figure')) {
    const id = await fig.getAttribute('id');
    await (await fig.$('svg')).screenshot({ path: path.join(outdir, id + '.png') });
    console.log(id + '.png');
  }
  await browser.close();
})();
