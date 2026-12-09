/**
 * The physical sky, off the main thread: single scattering through Rayleigh air, Mie haze
 * and ozone (Bruneton / Hillaire coefficients), lit by the sun and the moon, ray-marched
 * into a small sky-view table (Hillaire's sky-view LUT: world azimuth × elevation, more
 * rows near the horizon). The sky dome, the terrain's haze and its ambient light all read
 * this one table, so they always agree.
 *
 * Units: radiance relative to the sun's illuminance at the top of the atmosphere (= 1).
 */
export interface AtmosRequest {
  id: number
  sun: number[]
  moon: number[]
  moonLit: number
  w: number
  h: number
}
export interface AtmosResult {
  id: number
  lut: Uint16Array          // RGBA16F, w × h, radiance / scale (half floats can't hold night's 1e-8)
  scale: number
  sunT: number[]            // transmittance toward the sun from the ground (RGB)
  moonT: number[]
  skyIrr: number[]          // irradiance on an up-facing surface from the whole sky (RGB)
  horizon: number[]         // mean radiance round the horizon (fog colour at night etc.)
}

const R = 6360e3, TOP = 6460e3, CAM_H = 250
const BR = [5.802e-6, 13.558e-6, 33.1e-6], HR = 8000
const HAZE = 2.2                                  // Los Santos' smog: more Mie than clean air
const BMS = 3.996e-6 * HAZE, BME = 4.4e-6 * HAZE, HM = 1200, G = 0.78
const BO = [0.65e-6, 1.881e-6, 0.085e-6]
const MOON_E = 2.6e-6                              // full moon illuminance / sun's
const AIRGLOW = [0.9e-8, 1.3e-8, 2.4e-8]           // the night sky's own faint glow
const STEPS = 24, LSTEPS = 8

function intersectTop(oy: number, dy: number, ox: number, oz: number, dx: number, dz: number, rad: number): number {
  // ray o + t d against a sphere of radius rad at the origin; far hit or −1
  const b = ox * dx + oy * dy + oz * dz
  const c = ox * ox + oy * oy + oz * oz - rad * rad
  const disc = b * b - c
  if (disc < 0) return -1
  return -b + Math.sqrt(disc)
}
function hitGround(ox: number, oy: number, oz: number, dx: number, dy: number, dz: number): number {
  const b = ox * dx + oy * dy + oz * dz
  const c = ox * ox + oy * oy + oz * oz - R * R
  const disc = b * b - c
  if (disc < 0) return -1
  const t = -b - Math.sqrt(disc)
  return t > 0 ? t : -1
}

const od = [0, 0, 0]
/** optical depth from p toward l, or null if the planet is in the way */
function opticalDepthToLight(px: number, py: number, pz: number, l: number[]): number[] | null {
  if (hitGround(px, py, pz, l[0], l[1], l[2]) > 0) return null
  const tMax = intersectTop(py, l[1], px, pz, l[0], l[2], TOP)
  const ds = tMax / LSTEPS
  let r = 0, m = 0, o = 0
  for (let i = 0; i < LSTEPS; i++) {
    const t = (i + 0.5) * ds
    const x = px + l[0] * t, y = py + l[1] * t, z = pz + l[2] * t
    const hgt = Math.sqrt(x * x + y * y + z * z) - R
    r += Math.exp(-hgt / HR) * ds
    m += Math.exp(-hgt / HM) * ds
    o += Math.max(0, 1 - Math.abs(hgt - 25000) / 15000) * ds
  }
  od[0] = r; od[1] = m; od[2] = o
  return od
}

function transmittance(l: number[]): number[] {
  const d = opticalDepthToLight(0, R + CAM_H, 0, l)
  if (!d) return [0, 0, 0]
  return [0, 1, 2].map((c) => Math.exp(-(BR[c] * d[0] + BME * d[1] + BO[c] * d[2])))
}

const phaseR = (mu: number) => (3 / (16 * Math.PI)) * (1 + mu * mu)
const phaseM = (mu: number) => {
  const g2 = G * G
  return ((1 - g2) / (4 * Math.PI)) * (1 + mu * mu) / Math.pow(1 + g2 - 2 * G * mu, 1.5) * 1.5 / (2 + g2)
}

const out3 = [0, 0, 0]
/** ∫ T_view · β_scatter ds along the last view ray: how much of an isotropic glow it gathers */
const gather = [0, 0, 0]
/** in-scattered radiance along view direction d from the camera, from the lights given */
function scatter(d: number[], lights: { dir: number[]; e: number }[]): number[] {
  const oy = R + CAM_H
  let tMax = intersectTop(oy, d[1], 0, 0, d[0], d[2], TOP)
  const g = hitGround(0, oy, 0, d[0], d[1], d[2])
  if (g > 0) tMax = g
  const acc = [0, 0, 0]
  const tv = [0, 0, 0]          // optical depth along the view so far, per channel
  gather[0] = gather[1] = gather[2] = 0
  let tPrev = 0
  for (let i = 0; i < STEPS; i++) {
    const f = (i + 1) / STEPS
    const t = tMax * f * f      // denser steps near the camera
    const ds = t - tPrev
    const tm = tPrev + ds * 0.5
    tPrev = t
    const x = d[0] * tm, y = oy + d[1] * tm, z = d[2] * tm
    const hgt = Math.sqrt(x * x + y * y + z * z) - R
    const rr = Math.exp(-hgt / HR), mm = Math.exp(-hgt / HM), oo = Math.max(0, 1 - Math.abs(hgt - 25000) / 15000)
    for (let c = 0; c < 3; c++) {
      tv[c] += (BR[c] * rr + BME * mm + BO[c] * oo) * ds
      gather[c] += Math.exp(-tv[c]) * (BR[c] * rr + BMS * mm) * ds
    }
    for (const L of lights) {
      if (L.e <= 0) continue
      const ld = opticalDepthToLight(x, y, z, L.dir)
      if (!ld) continue
      const mu = d[0] * L.dir[0] + d[1] * L.dir[1] + d[2] * L.dir[2]
      const pr = phaseR(mu), pm = phaseM(mu)
      for (let c = 0; c < 3; c++) {
        const tl = BR[c] * ld[0] + BME * ld[1] + BO[c] * ld[2]
        const tr = Math.exp(-(tv[c] + tl))
        // + a little of the light scattered more than once (a cheap isotropic share)
        acc[c] += tr * (BR[c] * rr * (pr + 0.03) + BMS * mm * (pm + 0.02)) * L.e * ds
      }
    }
  }
  out3[0] = acc[0]; out3[1] = acc[1]; out3[2] = acc[2]
  return out3
}

// float32 → float16 bits
const f32 = new Float32Array(1), u32 = new Uint32Array(f32.buffer)
function half(v: number): number {
  f32[0] = v
  const x = u32[0], sign = (x >>> 16) & 0x8000
  let e = ((x >>> 23) & 0xff) - 127 + 15
  const m = x & 0x7fffff
  if (e <= 0) {
    if (e < -10) return sign
    const mm = (m | 0x800000) >> (1 - e)
    return sign | (mm >> 13)
  }
  if (e >= 31) return sign | 0x7bff
  return sign | (e << 10) | (m >> 13)
}

/** LUT row → elevation (radians): v in 0..1, finer near the horizon (Hillaire 2020) */
export function rowElevation(v: number): number {
  const s = v * 2 - 1
  return Math.sign(s) * s * s * (Math.PI / 2)
}

self.onmessage = (ev: MessageEvent<AtmosRequest>) => {
  const { id, sun, moon, moonLit, w, h } = ev.data
  const lights = [
    { dir: sun, e: sun[1] > -0.3 ? 1 : 0 },
    { dir: moon, e: moon[1] > -0.3 ? MOON_E * moonLit : 0 },
  ]
  // pass 1: single scattering (+ the glow each ray would gather from an even sky)
  const rad = new Float32Array(w * h * 3), gat = new Float32Array(w * h * 3)
  const d = [0, 0, 0]
  let irr0 = 0, irr1 = 0, irr2 = 0
  for (let j = 0; j < h; j++) {
    const el = rowElevation((j + 0.5) / h)
    const ce = Math.cos(el), se = Math.sin(el)
    const dEl = rowElevation((j + 1) / h) - rowElevation(j / h)
    const dw = ce * dEl * ((2 * Math.PI) / w)
    for (let i = 0; i < w; i++) {
      const az = ((i + 0.5) / w - 0.5) * 2 * Math.PI    // clockwise from north
      d[0] = Math.sin(az) * ce; d[1] = se; d[2] = -Math.cos(az) * ce
      const L = scatter(d, lights)
      const o = (j * w + i) * 3
      rad[o] = L[0]; rad[o + 1] = L[1]; rad[o + 2] = L[2]
      gat[o] = gather[0]; gat[o + 1] = gather[1]; gat[o + 2] = gather[2]
      if (el > 0) { irr0 += L[0] * se * dw; irr1 += L[1] * se * dw; irr2 += L[2] * se * dw }
    }
  }
  // pass 2: light scattered more than once, as an even glow of the sky's own mean
  // radiance (irradiance / π) gathered along each ray — lifts the Earth's shadow at dusk
  // and the far side of the sky from black to its deep blue
  const MS = 1.6
  const ms = [irr0 / Math.PI * MS, irr1 / Math.PI * MS, irr2 / Math.PI * MS]
  let max = 1e-30, hz0 = 0, hz1 = 0, hz2 = 0, hzN = 0
  let sIrr0 = 0, sIrr1 = 0, sIrr2 = 0
  for (let j = 0; j < h; j++) {
    const el = rowElevation((j + 0.5) / h)
    const ce = Math.cos(el), se = Math.sin(el)
    const dEl = rowElevation((j + 1) / h) - rowElevation(j / h)
    const dw = ce * dEl * ((2 * Math.PI) / w)
    for (let i = 0; i < w; i++) {
      const o = (j * w + i) * 3
      for (let c = 0; c < 3; c++) {
        rad[o + c] += gat[o + c] * ms[c] + AIRGLOW[c]
        if (rad[o + c] > max) max = rad[o + c]
      }
      if (el > 0) { sIrr0 += rad[o] * se * dw; sIrr1 += rad[o + 1] * se * dw; sIrr2 += rad[o + 2] * se * dw }
      if (Math.abs(el) < 0.06) { hz0 += rad[o]; hz1 += rad[o + 1]; hz2 += rad[o + 2]; hzN++ }
    }
  }
  const scale = max
  const lut = new Uint16Array(w * h * 4)
  for (let k = 0, o = 0; k < w * h; k++, o += 3) {
    lut[k * 4] = half(rad[o] / scale); lut[k * 4 + 1] = half(rad[o + 1] / scale)
    lut[k * 4 + 2] = half(rad[o + 2] / scale); lut[k * 4 + 3] = half(1)
  }
  irr0 = sIrr0; irr1 = sIrr1; irr2 = sIrr2
  const res: AtmosResult = {
    id, lut, scale,
    sunT: transmittance(sun), moonT: transmittance(moon),
    skyIrr: [irr0, irr1, irr2],
    horizon: hzN ? [hz0 / hzN, hz1 / hzN, hz2 / hzN] : [0, 0, 0],
  }
  ;(self as unknown as Worker).postMessage(res, [lut.buffer])
}
