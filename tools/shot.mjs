// Headless screenshots of the running dev server (npm run dev) at given hours.
//   node tools/shot.mjs <outdir> [hour ...]      e.g. node tools/shot.mjs /tmp/shots 7 12 18.9 22
// Needs puppeteer-core (PUPPETEER=<path to its package>) and Google Chrome.
const PUP = process.env.PUPPETEER || 'puppeteer-core'
const { default: puppeteer } = await import(PUP)
const CHROME = process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
const [out, ...hours] = process.argv.slice(2)
const W = 1280, H = 720
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: ['--use-angle=metal', '--ignore-gpu-blocklist', `--window-size=${W},${H}`],
  defaultViewport: { width: W, height: H, deviceScaleFactor: 1 },
})
const page = await browser.newPage()
page.on('pageerror', (e) => console.log('[pageerror]', e.message))
page.on('console', (m) => console.log('[console]', m.text().slice(0, 2000)))
await page.goto(`http://localhost:${process.env.PORT || 5400}/`, { waitUntil: 'load', timeout: 120000 })
await page.waitForFunction(() => !document.getElementById('loading'), { timeout: 60000 })
const cam = process.env.CAM ? JSON.parse(process.env.CAM) : null
for (const h of hours.length ? hours : ['18.6']) {
  await page.evaluate((h, cam) => {
    const o = window.__ls
    o.setSpeed(0); o.setHours(Number(h))
    if (cam) { const c = o.app.root.findByName('camera'); c.setPosition(cam[0], cam[1], cam[2]); if (cam.length > 3) { o.fly.yaw = cam[3]; o.fly.pitch = cam[4] } }
  }, h, cam)
  await new Promise((r) => setTimeout(r, 2500))   // the atmosphere worker + exposure settle
  const info = await page.evaluate(() => ({ nodes: window.__ls.terrain.nodes, culled: window.__ls.terrain.culled }))
  await page.screenshot({ path: `${out}/h${String(h).replace('.', '_')}.png` })
  console.log('hour', h, JSON.stringify(info))
}
await browser.close()
