// Headless screenshots of the LA map (the main page, index.html, on the running dev server).
//   node tools/la/la_shots.mjs <outdir> [hour] [view ...]     e.g. node tools/la/la_shots.mjs shots 12.8 start river
// A view is a name below or inline "x,z,up,yaw,pitch" (world metres: x east, z south; yaw 0 = north, 90 = west).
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
  start: [1060, 842, 3, 270, -3],         // Darwin Avenue, Lincoln Heights, looking west (the map's start)
  river: [455, 300, 30, 10, -14],         // up the channel
  interchange: [640, -640, 120, 30, -32], // the I-5 / SR-110 decks from above
  ramps: [700, -700, 22, 20, -6],         // among the ramps
  hills: [-700, -300, 40, 200, -12],      // the Elysian hills
  stadium: [-900, 300, 160, 150, -35],    // the stadium's lots
  street: [1200, 600, 2.2, 0, -3],        // down a residential street at eye height
  junction: [1100, 700, 18, 45, -40],     // a city crossing from above
  top: [0, 0, 1500, 0, -89],              // the whole map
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
await page.goto(`http://localhost:${process.env.PORT || 5400}/${process.env.QUERY ? '?' + process.env.QUERY : ''}`, { waitUntil: 'load', timeout: 180000 })
await page.waitForFunction(() => !document.getElementById('loading'), { timeout: 180000 })
if (process.env.HIDE_HUD) await page.addStyleTag({ content: '#hud{display:none}' })
for (const name of names.length ? names : ['start']) {
  const p = VIEWS[name] ?? (/^-?\d/.test(name) ? name.split(',').map(Number) : undefined)
  if (!p) { console.log('no view', name); continue }
  await page.evaluate((x, z, up, yaw, pitch, hour) => {
    const o = window.__sandbox
    o.setSpeed(0); o.setHours(hour)
    const c = o.app.root.findByName('camera')
    c.setPosition(x, o.terrain.heightAt(x, z) + up, z)
    o.fly.yaw = yaw; o.fly.pitch = pitch
  }, p[0], p[1], p[2], p[3], p[4], hour)
  await new Promise((r) => setTimeout(r, Number(process.env.WAIT || 3500)))   // the atmosphere worker, the exposure, the trees' shadows settle
  const file = `${out}/${name.replace(/[^\w-]/g, '_')}.png`
  await page.screenshot({ path: file })
  console.log('shot', file)
}
await browser.close()
