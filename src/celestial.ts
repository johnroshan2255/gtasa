/**
 * Where the sun, the moon and the stars are, for a clock time over Los Santos (≈ 34° N).
 *
 * World axes (PlayCanvas): x = east, y = up, z = south. Directions point TOWARD the body.
 * Time is local solar time in hours since day 0, 00:00 — noon is when the sun transits.
 */
export const LATITUDE_DEG = 34.05
const DEG = Math.PI / 180
const START_DOY = 172            // day of year of day 0 (≈ the June solstice: long, warm days)
const MOON_START_ELONGATION = 150 // degrees: a waxing gibbous moon on day 0, up through the evening
const SYNODIC_DAYS = 29.53

export interface Sky {
  sun: [number, number, number]
  moon: [number, number, number]
  /** sun – moon angle as seen from Earth, degrees (0 new, 180 full) */
  elongation: number
  /** illuminated fraction of the moon's disc, 0..1 */
  moonLit: number
  /** world → equatorial (right ascension frame) rotation for the star field, row-major 3×3 */
  starRot: Float32Array
}

/** ENU (east, north, up) from hour angle H and declination d (degrees), at LATITUDE. */
function enu(Hdeg: number, ddeg: number): [number, number, number] {
  const H = Hdeg * DEG, d = ddeg * DEG, phi = LATITUDE_DEG * DEG
  const cd = Math.cos(d), sd = Math.sin(d), sp = Math.sin(phi), cp = Math.cos(phi)
  // Q = (0, -sin φ, cos φ) the meridian-equator point, E = east, P = (0, cos φ, sin φ) the pole
  const a = cd * Math.cos(H), b = -cd * Math.sin(H)
  return [b, -a * sp + sd * cp, a * cp + sd * sp]
}

const toWorld = (v: [number, number, number]): [number, number, number] => [v[0], v[2], -v[1]]

export function skyAt(hours: number): Sky {
  const day = Math.floor(hours / 24)
  const solar = hours - day * 24
  const doy = START_DOY + hours / 24
  const decl = 23.44 * Math.sin((2 * Math.PI * (doy - 80)) / 365.25)
  const Hsun = (solar - 12) * 15
  const elong = (MOON_START_ELONGATION + (360 * hours) / (24 * SYNODIC_DAYS)) % 360
  // the moon trails the sun eastward by its elongation; on the ecliptic its declination
  // swings to the opposite of the sun's at full moon
  const Hmoon = Hsun - elong
  const declMoon = decl * Math.cos(elong * DEG) + 5.1 * Math.sin(((hours / 24) * 2 * Math.PI) / 27.2)
  const sun = toWorld(enu(Hsun, decl))
  const moon = toWorld(enu(Hmoon, declMoon))

  // stars: local sidereal time = the sun's hour angle + the sun's right ascension
  const raSun = ((doy - 80) / 365.25) * 360
  const lst = (Hsun + raSun) * DEG
  const phi = LATITUDE_DEG * DEG
  // world dir → (Q, E, P) components → rotate by −LST about the pole: RA frame
  const Q = [0, Math.cos(phi), Math.sin(phi)]      // world: (east, up, south) of (0, -sinφ, cosφ)
  const E = [1, 0, 0]
  const P = [0, Math.sin(phi), -Math.cos(phi)]
  const c = Math.cos(lst), s = Math.sin(lst)
  // d = cosδcosH·Q − cosδsinH·E + sinδ·P and RA = LST − H, so a fixed star's
  // (cosδcosRA, cosδsinRA, sinδ) = ((cQ − sE)·d, (sQ + cE)·d, P·d)
  const r0 = [c * Q[0] - s * E[0], c * Q[1] - s * E[1], c * Q[2] - s * E[2]]
  const r1 = [s * Q[0] + c * E[0], s * Q[1] + c * E[1], s * Q[2] + c * E[2]]
  const starRot = new Float32Array([...r0, ...r1, ...P])
  return { sun, moon, elongation: elong, moonLit: (1 - Math.cos(elong * DEG)) / 2, starRot }
}

export function formatClock(hours: number): string {
  const h = ((hours % 24) + 24) % 24
  const hh = Math.floor(h), mm = Math.floor((h - hh) * 60)
  return `${String(hh).padStart(2, '0')}:${String(mm).padStart(2, '0')}`
}

export function phaseName(elevDeg: number, rising: boolean): string {
  if (elevDeg > 10) return 'day'
  if (elevDeg > -0.833) return rising ? 'sunrise' : 'sunset'
  if (elevDeg > -6) return rising ? 'dawn' : 'dusk'
  if (elevDeg > -12) return 'twilight'
  return 'night'
}
