import {
  ADDRESS_CLAMP_TO_EDGE, AppBase, AppOptions, CameraComponentSystem, Color, Entity,
  FILLMODE_FILL_WINDOW, FILTER_LINEAR, FILTER_LINEAR_MIPMAP_LINEAR, FILTER_NEAREST,
  LAYERID_SKYBOX, LAYERID_WORLD, Mat4, MiniStats, PIXELFORMAT_R32F, PIXELFORMAT_RGBA8,
  PIXELFORMAT_SRGBA8, RESOLUTION_AUTO, RenderComponentSystem, SORTMODE_MANUAL, Texture, createGraphicsDevice,
  type GraphicsDevice,
} from 'playcanvas'
import { formatClock, phaseName, skyAt } from '../celestial'
import { FlyCam } from '../flycam'
import { IS_TOUCH, mountTouchControls } from '../touch'
import { SkySystem } from '../sandbox/sky'
import { Terrain, type TerrainInfo } from '../sandbox/terrain'
import { Grass } from '../sandbox/grass'
import { createDetailTexture, createGritTexture } from '../sandbox/noise'
import { Plants, TreeShadow, type PlantsInfo } from '../sandbox/plants'
import { Roads, type RoadsInfo } from './roads'
import { Buildings, type BuildingsInfo } from './buildings'

/**
 * THE LA MAP (la.html): a 3.5 x 2.7 km box of real Los Angeles — the river's concrete channel, the Elysian
 * hills, the freeways on their decks — built from public data (USGS 3DEP lidar; OpenStreetMap,
 * © OpenStreetMap contributors) by tools/la/, drawn with the sandbox's look: its terrain shader, grass,
 * trees and palms, sky and light (../sandbox, imported as they are), and this map's own roads.
 * ?x=&z=&up=&yaw=&pitch=&h= place the camera and set the hour.
 */
const BASE = './la/terrain/'
const HAZE = 1 / 2600                // the reference's air: the middle distance already pale
const DPR_CAP = 1.5
const FOG_START = 900
const FOG_END = 3000

async function loadImage(url: string): Promise<ImageBitmap> {
  const blob = await (await fetch(url)).blob()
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
  const Q = new URLSearchParams(location.search)
  const num = (k: string, d: number) => (Q.has(k) ? Number(Q.get(k)) : d)
  const canvas = document.getElementById('app') as HTMLCanvasElement
  const device = await createGraphicsDevice(canvas, { deviceTypes: ['webgl2'], antialias: true, alpha: false })
  device.maxPixelRatio = Math.min(window.devicePixelRatio, IS_TOUCH ? 1.25 : DPR_CAP)
  const opts = new AppOptions()
  opts.graphicsDevice = device
  opts.componentSystems = [RenderComponentSystem, CameraComponentSystem]
  const app = new AppBase(canvas)
  app.init(opts)
  app.setCanvasFillMode(FILLMODE_FILL_WINDOW)
  app.setCanvasResolution(RESOLUTION_AUTO)
  window.addEventListener('resize', () => app.resizeCanvas())

  const [info, hbuf, albedo, surface, horA, horB, dirtImg, vegImg, plantsInfo, plantsBin, roadsInfo, roadsBin, bldInfo, bldBin] = await Promise.all([
    fetch(BASE + 'terrain.json').then((r) => r.json() as Promise<TerrainInfo>),
    fetch(BASE + 'height.bin').then((r) => r.arrayBuffer()),
    loadImage(BASE + 'albedo.png'), loadImage(BASE + 'surface.png'),
    loadImage(BASE + 'horizon_a.png'), loadImage(BASE + 'horizon_b.png'),
    loadImage(BASE + 'dirt.png'),
    loadImage(BASE + 'veg.png'),
    fetch('./la/veg/plants.json').then((r) => r.json() as Promise<PlantsInfo>),
    fetch('./la/veg/plants.bin').then((r) => r.arrayBuffer()),
    fetch('./la/roads/roads.json').then((r) => r.json() as Promise<RoadsInfo>),
    fetch('./la/roads/roads.bin').then((r) => r.arrayBuffer()),
    fetch('./la/buildings/buildings.json').then((r) => r.json() as Promise<BuildingsInfo>),
    fetch('./la/buildings/buildings.bin').then((r) => r.arrayBuffer()),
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
    height: heightTex, albedo: albedoTex, surface: surfaceTex, horA: horATex, horB: horBTex,
  }, { gridN: 32, near: 160 })
  terrain.maxDist = FOG_END
  terrain.material.setParameter('uDetail', createDetailTexture(device))
  terrain.material.setParameter('uDirt', imageTexture(device, dirtImg, false, 'dirt'))
  const gritTex = createGritTexture(device)
  terrain.material.setParameter('uGrit', gritTex)
  const roads = new Roads(device, world, roadsInfo, roadsBin)
  roads.material.setParameter('uGrit', gritTex)
  const buildings = new Buildings(device, world, bldInfo, bldBin)
  buildings.material.setParameter('uGrit', gritTex)
  world.opaqueSortMode = SORTMODE_MANUAL
  const gridU = [info.width, info.height, -(info.width - 1) / 2, -(info.height - 1) / 2]
  const vegTex = imageTexture(device, vegImg, false, 'veg')
  terrain.material.setParameter('uVeg', vegTex)
  const grass = new Grass(device, world, { height: heightTex, veg: vegTex, albedo: albedoTex, surface: surfaceTex },
    gridU, (x, z) => terrain.heightAt(x, z))
  const plants = new Plants(device, world, plantsInfo, plantsBin)
  for (const m of [...grass.materials, plants.material, plants.impMaterial, roads.material, buildings.material]) {
    m.setParameter('uHorA', horATex)
    m.setParameter('uHorB', horBTex)
    m.setParameter('uGrid', gridU)
    m.setParameter('uHorRange', [info.horizon.lo_deg, info.horizon.hi_deg])
  }
  const ground = [terrain.material, ...grass.materials, plants.material, plants.impMaterial, roads.material, buildings.material]
  const treeShadow = new TreeShadow(device, info.width, info.height, plants.records)
  for (const m of ground) m.setParameter('uTreeShadow', treeShadow.tex)
  const sky = new SkySystem(device, skyLayer)

  const camera = new Entity('camera')
  camera.addComponent('camera', {
    clearColor: new Color(0, 0, 0), nearClip: 0.3, farClip: FOG_END + 600, fov: 60,
    layers: [LAYERID_WORLD, LAYERID_SKYBOX],
  })
  app.root.addChild(camera)
  // start in Lincoln Heights on Darwin Avenue, east of the river, at eye height, looking west down the street
  const sx = num('x', 1060), sz = num('z', 842)
  camera.setPosition(sx, terrain.heightAt(sx, sz) + num('up', 3), sz)
  const fly = new FlyCam(camera, canvas, num('yaw', 270), num('pitch', -3))
  const speedo = document.getElementById('speedo')!
  fly.onSpeed = (v) => { speedo.textContent = `${v < 10 ? v.toFixed(1) : Math.round(v)} m/s` }
  fly.setSpeed(20)
  if (IS_TOUCH || Q.get('touch') === '1') mountTouchControls(fly)

  const stats = new MiniStats(app)
  stats.enabled = false
  window.addEventListener('keydown', (e) => { if (e.code === 'F3') { stats.enabled = !stats.enabled; e.preventDefault() } })

  // the clock: held at the look's bright midday until a speed is picked
  let hours = num('h', 12.8)
  let speed = 0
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
    if (Math.abs(hours - lastSky) > 0.025) { sky.request(s); lastSky = hours }

    fly.update(dt, (x, z) => terrain.heightAt(x, z))
    terrain.update(cam)
    const cp = camera.getPosition()
    roads.update(cp, FOG_END)
    buildings.update(cp, FOG_END)
    camPos[0] = cp.x; camPos[1] = cp.y; camPos[2] = cp.z
    vpM.mul2(cam.projectionMatrix, cam.viewMatrix)
    grass.update(vpM.data as unknown as Float32Array, cp)
    plants.update(vpM.data as unknown as Float32Array, cp, camera.forward, FOG_END)
    treeShadow.update(s.sun)
    sky.update(cam, s, t)

    const sunE = sky.sunT.map((v) => v * (s.sun[1] > -0.02 ? 1 : 0))
    const moonE = sky.moonT.map((v) => v * 2.6e-6 * s.moonLit * (s.moon[1] > -0.02 ? 1 : 0))
    const key = 0.25 / Math.PI * (
      0.2126 * (sunE[0] * Math.max(s.sun[1], 0) + moonE[0] * Math.max(s.moon[1], 0) + sky.skyIrr[0]) +
      0.7152 * (sunE[1] * Math.max(s.sun[1], 0) + moonE[1] * Math.max(s.moon[1], 0) + sky.skyIrr[1]) +
      0.0722 * (sunE[2] * Math.max(s.sun[1], 0) + moonE[2] * Math.max(s.moon[1], 0) + sky.skyIrr[2]))
    const hz = 0.2126 * sky.horizon[0] + 0.7152 * sky.horizon[1] + 0.0722 * sky.horizon[2]
    const target = Math.min(Math.max(0.185 / Math.max(key, hz * 0.4, 1e-12), 1.5), 3.5e5)
    exposure *= Math.pow(target / exposure, Math.min(1, dt * 2.5))
    const night = Math.min(Math.max((Math.log10(exposure) - 2.0) / 2.6, 0), 1)

    for (const m of [terrain.material, sky.material, ...grass.materials, plants.material, plants.impMaterial, roads.material, buildings.material]) {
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

  sky.request(skyAt(hours))
  const wait = () => (sky.ready ? document.getElementById('loading')!.remove() : requestAnimationFrame(wait))
  wait()
  ;(window as unknown as Record<string, unknown>).__sandbox = { app, terrain, sky, fly, grass, plants, roads, buildings, setHours: (h: number) => { hours = h }, setSpeed: (v: number) => { speed = v } }
}

main().catch((err) => {
  console.error(err)
  document.getElementById('loading')!.textContent = String(err)
})
