import {
  ADDRESS_CLAMP_TO_EDGE, AppBase, AppOptions, CameraComponentSystem, Color, Entity,
  FILLMODE_FILL_WINDOW, FILTER_LINEAR, FILTER_LINEAR_MIPMAP_LINEAR, FILTER_NEAREST,
  LAYERID_SKYBOX, LAYERID_WORLD, Mat4, MiniStats, PIXELFORMAT_R32F, PIXELFORMAT_RGBA8,
  PIXELFORMAT_SRGBA8, RESOLUTION_AUTO, RenderComponentSystem, SORTMODE_MANUAL, Texture, createGraphicsDevice,
  type GraphicsDevice,
} from 'playcanvas'
import { formatClock, phaseName, skyAt } from './celestial'
import { createDetailTexture } from './detail'
import { FlyCam } from './flycam'
import { Grass } from './grass'
import { Plants, TreeShadow, type PlantsInfo } from './plants'
import { createGritTexture } from './grit'
import { IS_TOUCH, mountTouchControls } from './touch'
import { Roads, type RoadsInfo } from './roads'
import { SkySystem } from './sky'
import { Terrain, type TerrainInfo } from './terrain'

const BASE = './terrain/'
const HAZE = 1 / 7000                // the low air's extinction (1/m): a clear summer day's light haze (the look)
const DPR_CAP = 1.5                  // pixels are the GPU's cost: cap the device pixel ratio
// THE FOG: the far land fades into the sky's horizon from FOG_START, gone by FOG_END — and
// nothing past FOG_END is drawn (terrain nodes, road tiles, the camera's far plane)
const FOG_START = 900
const FOG_END = 3000

async function loadImage(url: string): Promise<ImageBitmap> {
  const blob = await (await fetch(url)).blob()
  // data images (normals, horizons) must not be colour-managed or premultiplied
  return createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
}

function imageTexture(device: GraphicsDevice, img: ImageBitmap, srgb: boolean, name: string): Texture {
  const t = new Texture(device, {
    name, width: img.width, height: img.height,
    format: srgb ? PIXELFORMAT_SRGBA8 : PIXELFORMAT_RGBA8, mipmaps: true,
    minFilter: FILTER_LINEAR_MIPMAP_LINEAR, magFilter: FILTER_LINEAR,
    addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE,
    anisotropy: 8,
  })
  t.setSource(img as unknown as HTMLImageElement)
  return t
}

async function main(): Promise<void> {
  const canvas = document.getElementById('app') as HTMLCanvasElement
  const device = await createGraphicsDevice(canvas, { deviceTypes: ['webgl2'], antialias: true, alpha: false })
  // phones and tablets: their GPUs are smaller and their pixels denser — a lower cap
  device.maxPixelRatio = Math.min(window.devicePixelRatio, IS_TOUCH ? 1.25 : DPR_CAP)
  const opts = new AppOptions()
  opts.graphicsDevice = device
  opts.componentSystems = [RenderComponentSystem, CameraComponentSystem]
  const app = new AppBase(canvas)
  app.init(opts)
  app.setCanvasFillMode(FILLMODE_FILL_WINDOW)
  app.setCanvasResolution(RESOLUTION_AUTO)
  window.addEventListener('resize', () => app.resizeCanvas())

  const [info, hbuf, albedo, surface, horA, horB, dirtImg, roadsInfo, roadsBin, vegImg, plantsInfo, plantsBin] = await Promise.all([
    fetch(BASE + 'terrain.json').then((r) => r.json() as Promise<TerrainInfo>),
    fetch(BASE + 'height.bin').then((r) => r.arrayBuffer()),
    loadImage(BASE + 'albedo.png'), loadImage(BASE + 'surface.png'),
    loadImage(BASE + 'horizon_a.png'), loadImage(BASE + 'horizon_b.png'),
    loadImage(BASE + 'dirt.png'),
    fetch('./roads/roads.json').then((r) => r.json() as Promise<RoadsInfo>),
    fetch('./roads/roads.bin').then((r) => r.arrayBuffer()),
    loadImage(BASE + 'veg.png'),
    fetch('./veg/plants.json').then((r) => r.json() as Promise<PlantsInfo>),
    fetch('./veg/plants.bin').then((r) => r.arrayBuffer()),
  ])
  const u16 = new Uint16Array(hbuf)
  const heights = new Float32Array(u16.length)
  for (let i = 0; i < u16.length; i++) heights[i] = u16[i] / 100 - info.offset_m
  const heightTex = new Texture(device, {
    name: 'height', width: info.width, height: info.height, format: PIXELFORMAT_R32F, mipmaps: false,
    minFilter: FILTER_NEAREST, magFilter: FILTER_NEAREST,
    addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE, levels: [heights],
  })

  app.start()
  const world = app.scene.layers.getLayerById(LAYERID_WORLD)!
  const skyLayer = app.scene.layers.getLayerById(LAYERID_SKYBOX)!

  const horATex = imageTexture(device, horA, false, 'horizon-a')
  const horBTex = imageTexture(device, horB, false, 'horizon-b')
  const albedoTex = imageTexture(device, albedo, true, 'albedo')
  const surfaceTex = imageTexture(device, surface, false, 'surface')
  const terrain = new Terrain(device, world, info, heights, {
    height: heightTex,
    albedo: albedoTex,
    surface: surfaceTex,
    horA: horATex,
    horB: horBTex,
  }, { gridN: 32, near: 160 })
  terrain.maxDist = FOG_END
  const grit = createGritTexture(device)
  terrain.material.setParameter('uDetail', createDetailTexture(device))
  terrain.material.setParameter('uDirt', imageTexture(device, dirtImg, false, 'dirt'))
  terrain.material.setParameter('uGrit', grit)
  // the roads first, nearest first, then the terrain (drawOrder): early-z
  world.opaqueSortMode = SORTMODE_MANUAL
  const roads = new Roads(device, world, roadsInfo, roadsBin)
  const rm = roads.material
  rm.setParameter('uGrit', grit)
  rm.setParameter('uHorA', horATex)
  rm.setParameter('uHorB', horBTex)
  rm.setParameter('uGrid', [info.width, info.height, -(info.width - 1) / 2, -(info.height - 1) / 2])
  rm.setParameter('uHorRange', [info.horizon.lo_deg, info.horizon.hi_deg])
  // THE PLANTS (tools/plant.py): the grass round the camera, the trees, palms and bushes
  const gridU = [info.width, info.height, -(info.width - 1) / 2, -(info.height - 1) / 2]
  const vegTex = imageTexture(device, vegImg, false, 'veg')
  terrain.material.setParameter('uVeg', vegTex)
  const grass = new Grass(device, world, { height: heightTex, veg: vegTex, albedo: albedoTex, surface: surfaceTex },
    gridU, (x, z) => terrain.heightAt(x, z))
  const plants = new Plants(device, world, plantsInfo, plantsBin)
  for (const m of [...grass.materials, plants.material, plants.impMaterial]) {
    m.setParameter('uHorA', horATex)
    m.setParameter('uHorB', horBTex)
    m.setParameter('uGrid', gridU)
    m.setParameter('uHorRange', [info.horizon.lo_deg, info.horizon.hi_deg])
  }
  const ground = [terrain.material, rm, ...grass.materials, plants.material, plants.impMaterial]
  const treeShadow = new TreeShadow(device, info.width, info.height, plants.records)
  for (const m of ground) m.setParameter('uTreeShadow', treeShadow.tex)
  const sky = new SkySystem(device, skyLayer)

  const camera = new Entity('camera')
  camera.addComponent('camera', {
    clearColor: new Color(0, 0, 0), nearClip: 0.3, farClip: FOG_END + 600, fov: 60,
    layers: [LAYERID_WORLD, LAYERID_SKYBOX],
  })
  app.root.addChild(camera)
  // SA world coordinates (x east, y north) → this world's x, z (the grid's centre is the origin)
  const sa = (x: number, y: number): [number, number] =>
    [x - info.sa_world_x_west - (info.width - 1) / 2, info.sa_world_y_north - y - (info.height - 1) / 2]
  // start up in the hills on the basin's north side, looking south-west across it
  const [sx, sz] = sa(1690, -870)
  camera.setPosition(sx, terrain.heightAt(sx, sz) + 45, sz)
  const fly = new FlyCam(camera, canvas, 140, -9)
  const speedo = document.getElementById('speedo')!
  fly.onSpeed = (v) => { speedo.textContent = `${v < 10 ? v.toFixed(1) : Math.round(v)} m/s` }
  fly.setSpeed(fly.speed)
  if (IS_TOUCH || new URLSearchParams(location.search).get('touch') === '1') mountTouchControls(fly)

  const stats = new MiniStats(app)
  stats.enabled = false
  window.addEventListener('keydown', (e) => { if (e.code === 'F3') { stats.enabled = !stats.enabled; e.preventDefault() } })

  // ---- the clock: local solar time, starting at midday (the look's bright noon) ----
  let hours = Number(new URLSearchParams(location.search).get('h') ?? 12.8)
  let speed = 60                     // game seconds per real second
  const clockEl = document.getElementById('clock')!, phaseEl = document.getElementById('phase')!
  const slider = document.getElementById('time') as HTMLInputElement
  slider.addEventListener('input', () => { hours = Math.floor(hours / 24) * 24 + Number(slider.value) })
  for (const b of document.querySelectorAll<HTMLButtonElement>('.speeds button')) {
    b.addEventListener('click', () => {
      speed = Number(b.dataset.speed)
      document.querySelectorAll('.speeds button').forEach((x) => x.classList.toggle('on', x === b))
    })
  }

  let exposure = 3, t = 0, lastSky = -1, prevElev = 0
  const FOG = [FOG_START, FOG_END]
  const camPos = [0, 0, 0]
  const cam = camera.camera!
  const vpM = new Mat4()
  app.on('update', (dt: number) => {
    t += dt
    hours += (dt * speed) / 3600
    const s = skyAt(hours)
    // re-run the atmosphere when the sky has moved (~every 1.5 game-minutes)
    if (Math.abs(hours - lastSky) > 0.025) { sky.request(s); lastSky = hours }

    fly.update(dt, (x, z) => terrain.heightAt(x, z))
    terrain.update(cam)
    const cp = camera.getPosition()
    camPos[0] = cp.x; camPos[1] = cp.y; camPos[2] = cp.z
    roads.update(cp, FOG_END)
    vpM.mul2(cam.projectionMatrix, cam.viewMatrix)
    grass.update(vpM.data as unknown as Float32Array, cp)
    plants.update(vpM.data as unknown as Float32Array, cp, camera.forward, FOG_END)
    treeShadow.update(s.sun)
    sky.update(cam, s, t)

    // the light on the land
    const sunE = sky.sunT.map((v) => v * (s.sun[1] > -0.02 ? 1 : 0))
    const moonE = sky.moonT.map((v) => v * 2.6e-6 * s.moonLit * (s.moon[1] > -0.02 ? 1 : 0))
    // auto-exposure on what a mid-grey up-facing field would reflect; night held darker
    const key = 0.25 / Math.PI * (
      0.2126 * (sunE[0] * Math.max(s.sun[1], 0) + moonE[0] * Math.max(s.moon[1], 0) + sky.skyIrr[0]) +
      0.7152 * (sunE[1] * Math.max(s.sun[1], 0) + moonE[1] * Math.max(s.moon[1], 0) + sky.skyIrr[1]) +
      0.0722 * (sunE[2] * Math.max(s.sun[1], 0) + moonE[2] * Math.max(s.moon[1], 0) + sky.skyIrr[2]))
    // ...balanced against the sky's own brightness, so dusk doesn't blow the sky out
    const hz = 0.2126 * sky.horizon[0] + 0.7152 * sky.horizon[1] + 0.0722 * sky.horizon[2]
    const target = Math.min(Math.max(0.185 / Math.max(key, hz * 0.4, 1e-12), 1.5), 3.5e5)
    exposure *= Math.pow(target / exposure, Math.min(1, dt * 2.5))   // eased in log space
    const night = Math.min(Math.max((Math.log10(exposure) - 2.0) / 2.6, 0), 1)

    for (const m of [terrain.material, rm, sky.material, ...grass.materials, plants.material, plants.impMaterial]) {
      m.setParameter('uExposure', exposure)
      m.setParameter('uNight', night)
      m.setParameter('uSkyLut', sky.lut)
      m.setParameter('uLutScale', sky.lutScale)
    }
    for (const m of ground) {
      m.setParameter('uSunDir', s.sun)
      m.setParameter('uSunE', sunE)
      m.setParameter('uMoonDir', s.moon)
      m.setParameter('uMoonE', moonE)
      m.setParameter('uSkyIrr', sky.skyIrr)
      m.setParameter('uHaze', HAZE)
      m.setParameter('uFog', FOG)
      m.setParameter('uCamPos', camPos)
      m.setParameter('uTime', t)
    }

    const elev = (Math.asin(s.sun[1]) * 180) / Math.PI
    clockEl.textContent = formatClock(hours)
    phaseEl.textContent = phaseName(elev, elev > prevElev)
    prevElev = elev
    if (document.activeElement !== slider) slider.value = String(((hours % 24) + 24) % 24)
  })

  // wait for the first sky before showing anything
  sky.request(skyAt(hours))
  const wait = () => (sky.ready ? document.getElementById('loading')!.remove() : requestAnimationFrame(wait))
  wait()
  ;(window as unknown as Record<string, unknown>).__ls = { app, terrain, roads, sky, fly, grass, plants, setHours: (h: number) => { hours = h }, setSpeed: (v: number) => { speed = v } }
}

main().catch((err) => {
  console.error(err)
  document.getElementById('loading')!.textContent = String(err)
})
