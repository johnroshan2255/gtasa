// Uncapped frame rate while flying across the map with time racing (the sky worker busy).
//   node tools/perf.mjs [width] [height]
const { default: puppeteer } = await import(process.env.PUPPETEER || 'puppeteer-core')
const W = Number(process.argv[2] || 1920), H = Number(process.argv[3] || 1080)
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  headless: 'new',
  args: ['--use-angle=metal', '--ignore-gpu-blocklist', '--disable-gpu-vsync', '--disable-frame-rate-limit', `--window-size=${W},${H}`],
  defaultViewport: { width: W, height: H, deviceScaleFactor: 1 },
})
const page = await browser.newPage()
page.on('pageerror', (e) => console.log('[pageerror]', e.message))
await page.goto(`http://localhost:${process.env.PORT || 5400}/${process.env.QUERY || ''}`, { waitUntil: 'load', timeout: 120000 })
await page.waitForFunction(() => !document.getElementById('loading'), { timeout: 60000 })
await new Promise((r) => setTimeout(r, 2500))   // (shaders compiled, caches warm)
const r = await page.evaluate((STILL, NOROADS) => new Promise((done) => {
  const o = window.__ls, cam = o.app.root.findByName('camera')
  o.setSpeed(600); window.__still = STILL
  if (NOROADS) { o.roads.update = () => {}; for (const m of o.roads.mis) m.visible = false }
  const times = [], nodes = []
  let last = performance.now(), t0 = last
  o.app.on('update', () => {
    const p = cam.getPosition()
    if (!window.__still) cam.setPosition(p.x - 0.15, p.y, p.z + 0.35)   // drift south-west across the basin
  })
  const tick = () => {
    const now = performance.now()
    times.push(now - last); last = now; nodes.push(o.terrain.nodes)
    if (now - t0 < 6000) requestAnimationFrame(tick)
    else {
      times.sort((a, b) => a - b)
      const n = times.length
      done({ frames: n, fps: n / 6, median_ms: times[n >> 1], p90_ms: times[Math.floor(n * 0.9)], p99_ms: times[Math.floor(n * 0.99)], max_ms: times[n - 1], over8: times.filter((x) => x > 8).length,
             nodes_max: Math.max(...nodes), nodes_mean: nodes.reduce((a, b) => a + b, 0) / n })
    }
  }
  requestAnimationFrame(tick)
}), process.env.STILL === '1', process.env.NOROADS === '1')
console.log(`${W}x${H}`, JSON.stringify(r))
await browser.close()
