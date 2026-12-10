// Headless screenshots of the vegetation sandbox (sandbox.html on the running dev server).
//   node tools/sandbox_shots.mjs <outdir> [hour] [view ...]     e.g. node tools/sandbox_shots.mjs shots 12.8 wide grass
// A view is a name below or inline "x,z,up,yaw,pitch" (the sandbox's own world metres; yaw 0 = north, 90 = west).
// Needs puppeteer-core (PUPPETEER=<a folder where it is installed>) and Google Chrome. PORT (5400), HIDE_HUD=1.
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
const where = process.env.PUPPETEER
const entry = where ? pathToFileURL(createRequire(import.meta.url).resolve('puppeteer-core', { paths: [where] })).href : 'puppeteer-core'
const mod = await import(entry)
const puppeteer = mod.default ?? mod
const WIN = process.platform === 'win32'
const CHROME = process.env.CHROME || (WIN ? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
  : process.platform === 'darwin' ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome')
const ANGLE = WIN ? 'd3d11' : process.platform === 'darwin' ? 'metal' : 'gl'

/** name: [x, z, height above ground, yaw, pitch] */
const VIEWS = {
  wide: [-95, 150, 30, -32, -17],        // over the lawn toward the track, the palms and the grove
  birch: [22, -22, 5, -40, 4],           // a broadleaf tree close, from the track's side
  grove: [10, -20, 9, -55, -2],          // the grove's edge
  palm: [-30, 22, 7, 15, 12],            // up at the palms along the track
  palmTop: [-21, 3, 13, 0, 2],           // a palm's crown level with the eye
  grass: [-128, 14, 2.2, -78, -14],      // down the track through the long grass
  grassLow: [-128, 30, 1.0, -60, -4],    // in the grass
  bushes: [-40, 50, 3.5, 185, -12],      // the hedge along the lawn
  meadow: [-150, -70, 6, -110, -10],     // bushes and singles in the long grass
}

const [out, hourArg, ...names] = process.argv.slice(2)
const hour = Number(hourArg || 12.8)
const W = 1280, H = 720
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: [`--use-angle=${ANGLE}`, '--ignore-gpu-blocklist', '--enable-gpu', `--window-size=${W},${H}`],
  defaultViewport: { width: W, height: H, deviceScaleFactor: 1 },
})
const page = await browser.newPage()
page.on('pageerror', (e) => console.log('[pageerror]', e.message))
page.on('console', (m) => { const t = m.text(); if (!/MiniStats|Powered by/.test(t)) console.log('[console]', t.slice(0, 2000)) })
await page.goto(`http://localhost:${process.env.PORT || 5400}/sandbox.html`, { waitUntil: 'load', timeout: 180000 })
await page.waitForFunction(() => !document.getElementById('loading'), { timeout: 180000 })
if (process.env.HIDE_HUD) await page.addStyleTag({ content: '#hud{display:none}' })
for (const name of names.length ? names : ['wide']) {
  const p = VIEWS[name] ?? (/^-?\d/.test(name) ? name.split(',').map(Number) : undefined)
  if (!p) { console.log('no view', name); continue }
  await page.evaluate((x, z, up, yaw, pitch, hour) => {
    const o = window.__sandbox
    o.setSpeed(0); o.setHours(hour)
    const c = o.app.root.findByName('camera')
    c.setPosition(x, o.terrain.heightAt(x, z) + up, z)
    o.fly.yaw = yaw; o.fly.pitch = pitch
  }, p[0], p[1], p[2], p[3], p[4], hour)
  await new Promise((r) => setTimeout(r, 3500))   // the atmosphere worker, the exposure, the trees' shadows settle
  const file = `${out}/${name.replace(/[^\w-]/g, '_')}.png`
  await page.screenshot({ path: file })
  console.log('shot', file)
}
await browser.close()
