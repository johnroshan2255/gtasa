// Headless screenshots of the running dev server (npm run dev) from named places.
//   node tools/shots.mjs <outdir> [hour] [place ...]      e.g. node tools/shots.mjs shots 17.6 grove air
// Places are given in SA world coordinates (x east, y north, z up) and converted here.
// Needs puppeteer-core (PUPPETEER=<path to its package dir, or its name>) and Google Chrome.
import { createRequire } from 'node:module'
import { pathToFileURL } from 'node:url'
// PUPPETEER: a folder where puppeteer-core is installed (its node_modules' parent), or nothing
const where = process.env.PUPPETEER
const entry = where ? pathToFileURL(createRequire(import.meta.url).resolve('puppeteer-core', { paths: [where] })).href : 'puppeteer-core'
const mod = await import(entry)
const puppeteer = mod.default ?? mod
const WIN = process.platform === 'win32'
const CHROME = process.env.CHROME || (WIN ? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
  : process.platform === 'darwin' ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : 'google-chrome')
const ANGLE = WIN ? 'd3d11' : process.platform === 'darwin' ? 'metal' : 'gl'

// SA x, y → world x, z (from public/terrain/terrain.json: the grid's centre is the origin)
import { readFileSync } from 'node:fs'
const TJ = JSON.parse(readFileSync(new URL('../public/terrain/terrain.json', import.meta.url), 'utf8'))
const sa = (x, y) => [x - TJ.sa_world_x_west - (TJ.width - 1) / 2, TJ.sa_world_y_north - y - (TJ.height - 1) / 2]
/** name: [SA x, SA y, height above ground, yaw (0 = north, 90 = west), pitch] */
const PLACES = {
  grove: [2470, -1760, 45, 10, -24],          // Grove Street's cul-de-sac from the south, the channel on the left
  ref: [2540, -1730, 26, 42, -13],            // as docs/reference/style/: over the cul-de-sac toward downtown
  groveLow: [2490, -1720, 12, 15, -12],
  channel: [2440, -1700, 25, 0, -20],          // the LS river channel by Grove
  ganton: [2330, -1740, 70, 330, -22],
  downtown: [1500, -1500, 160, 20, -25],
  stack: [1700, -1050, 120, 210, -25],
  air: [2000, -2300, 700, 0, -45],
  vinewood: [1200, -900, 120, 180, -18],
  beach: [400, -1750, 80, 60, -15],
  edgeEast: [2700, -1700, 60, 270, -8],       // toward SA's east edge (the sea)
  edgeNorth: [1300, -800, 90, 0, -8],         // over the Vinewood hills toward the river
  edgeWest: [150, -1500, 70, 90, -8],         // over the bridges into Flint County
  stackLow: [1620, -1180, 8, 330, 12],        // under the freeway interchange north of downtown
  stackMid: [1560, -1260, 45, 20, -18],
}

const [out, hourArg, ...names] = process.argv.slice(2)
const hour = Number(hourArg || 17.6)
const W = 1280, H = 720
const browser = await puppeteer.launch({
  executablePath: CHROME, headless: 'new',
  args: [`--use-angle=${ANGLE}`, '--ignore-gpu-blocklist', '--enable-gpu', `--window-size=${W},${H}`],
  defaultViewport: { width: W, height: H, deviceScaleFactor: 1 },
})
const page = await browser.newPage()
page.on('pageerror', (e) => console.log('[pageerror]', e.message))
page.on('console', (m) => { const t = m.text(); if (!/MiniStats|Powered by/.test(t)) console.log('[console]', t.slice(0, 2000)) })
await page.goto(`http://localhost:${process.env.PORT || 5400}/${process.env.QUERY || ''}`, { waitUntil: 'load', timeout: 180000 })
await page.waitForFunction(() => !document.getElementById('loading'), { timeout: 180000 })
// DUMP=1: the plants' impostor atlases as images (colour: tone, hue, part + coverage; normal)
if (process.env.DUMP) {
  const { writeFileSync } = await import('node:fs')
  for (const which of ['col', 'nor']) {
    const url = await page.evaluate((which) => {
      const a = window.__ls.plants.impAtlas, c = document.createElement('canvas')
      c.width = a.W; c.height = a.H
      const d = new ImageData(a.W, a.H)
      const src = a[which]
      for (let i = 0; i < a.W * a.H; i++) { d.data[i * 4] = src[i * 4]; d.data[i * 4 + 1] = src[i * 4 + 1]; d.data[i * 4 + 2] = src[i * 4 + 2]; d.data[i * 4 + 3] = which === 'col' ? Math.max(src[i * 4 + 3], 40) : 255 }
      c.getContext('2d').putImageData(d, 0, 0)
      return c.toDataURL('image/png')
    }, which)
    writeFileSync(`${out}/imp_${which}.png`, Buffer.from(url.split(',')[1], 'base64'))
  }
}
for (const name of names.length ? names : ['grove']) {
  // a place may also be given inline: "sax,say,up,yaw,pitch"
  const p = PLACES[name] ?? (/^-?\d/.test(name) ? name.split(',').map(Number) : undefined)
  if (!p) { console.log('no place', name); continue }
  const [x, z] = sa(p[0], p[1])
  await page.evaluate((x, z, up, yaw, pitch, hour) => {
    const o = window.__ls
    o.setSpeed(0); o.setHours(hour)
    const c = o.app.root.findByName('camera')
    c.setPosition(x, o.terrain.heightAt(x, z) + up, z)
    o.fly.yaw = yaw; o.fly.pitch = pitch
  }, x, z, p[2], p[3], p[4], hour)
  await new Promise((r) => setTimeout(r, 3000))   // the atmosphere worker + exposure settle
  const file = `${out}/${name.replace(/[^\w-]/g, '_')}_h${String(hour).replace('.', '_')}.png`
  await page.screenshot({ path: file })
  console.log('shot', file)
  // PERF=1: the frame time here (headless: a rough guide — the relative costs are what count)
  if (process.env.PERF) {
    const ms = await page.evaluate(() => new Promise((res) => {
      const t = []; let last = performance.now()
      const f = (now) => { t.push(now - last); last = now; if (t.length < 90) requestAnimationFrame(f); else { t.sort((a, b) => a - b); res(t[45]) } }
      requestAnimationFrame(f)
    }))
    const o = await page.evaluate(() => ({ grass: window.__ls.grass.count, plants: window.__ls.plants.drawn }))
    console.log(`  frame ${ms.toFixed(1)} ms (median)  grass cells ${o.grass}  plants near/mid/imp ${o.plants.join('/')}`)
  }
}
await browser.close()
