import {
  ADDRESS_CLAMP_TO_EDGE, BUFFER_DYNAMIC, CULLFACE_NONE, Entity, FILTER_LINEAR, FILTER_LINEAR_MIPMAP_LINEAR,
  GraphicsDevice, Mesh, MeshInstance, PIXELFORMAT_R8, PIXELFORMAT_RGBA8, SEMANTIC_ATTR12, SEMANTIC_ATTR13,
  SEMANTIC_ATTR14, SEMANTIC_ATTR15, SEMANTIC_NORMAL, SEMANTIC_POSITION, ShaderMaterial, TYPE_FLOAT32, Texture,
  VertexBuffer, VertexFormat, type Layer,
} from 'playcanvas'
import { clusterUv, frondUv, LEAF_GLSL, LEAF_N, leafAt, makeLeafAtlas, type LeafAtlas } from './leaves'
import { COMMON, LIGHT, NOISE } from './shaders'

/** public/veg/plants.json (tools/plant.py) */
export interface PlantsInfo {
  tile: number
  ntx: number
  count: number
  tiles: [number, number, number, number][]      // tile x, tile z, first record, records
}

/**
 * THE TREES, PALMS AND BUSHES (tools/plant.py places them) — built as overhill's woods are:
 *  - every crown LEAF CARDS: octagons showing a cluster of small separate leaves (src/leaves.ts),
 *    cut out round them, many cards a clump, clumps round the crown's oval — lit as the crown's
 *    volume (a sunny side and a shaded one) with the sun through the leaves behind;
 *  - a palm's FRONDS: long strips folded along their midrib, the leaflets in the texture,
 *    arching out and drooping, dead brown ones hanging under the crown; a ringed, curving trunk;
 *  - near (LOD 0) the full shapes, then (LOD 1) fewer, bigger cards, and past that an IMPOSTOR:
 *    each species' near shape drawn at load (on the CPU) from 8 sides × 3 heights into an image
 *    atlas — its leaves' tone, hue, kind and occlusion, and its normal — and a far plant is one
 *    camera-facing quad showing the view nearest its own, lit with the sun from that normal.
 * Kinds: 0 oak (the round dark broadleaf), 1 palm, 2 bush, 3 tall palm, 4 birch (pale trunk,
 * light yellow-green tall crown — a share of plant.py's broadleaf, chosen here).
 */
const REC = 8                                   // x, y, z, scale | rotation, kind, hue, -
const KINDS = 5
const NEAR = [75, 80, 45, 90, 75]               // m: LOD 0 to here
const MID = [190, 200, 110, 220, 190]           // LOD 1 to here, then the impostor
const BUSH_FAR = 750                            // bushes stop here (the rest at the fog)

// ------------------------------------------------------------------ the shapes
/** part: 0 bark, 1 leaf card, 2 frond, 3 dead frond */
class Geo {
  p: number[] = []
  n: number[] = []
  a: number[] = []    // part, ao, sway, tint
  l: number[] = []    // atlas u, v, -, -
  i: number[] = []
  vert(x: number, y: number, z: number, nx: number, ny: number, nz: number, part: number, ao: number, sway: number, tint = 0.5, u = 0, v = 0): number {
    this.p.push(x, y, z); this.n.push(nx, ny, nz); this.a.push(part, ao, sway, tint); this.l.push(u, v, 0, 0)
    return this.p.length / 3 - 1
  }
}

function rng(seed: number): () => number {
  let s = seed >>> 0 || 1
  return () => ((s = (Math.imul(s ^ (s >>> 15), 2246822519) + 0x6d2b79f5) >>> 0) / 4294967296)
}
type V3 = [number, number, number]
const norm = (v: V3): V3 => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l] }
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]

/** a tapered tube along a polyline (trunks, limbs) */
function tube(g: Geo, pts: V3[], radii: number[], sides: number, sway: number, ao0 = 0.55): void {
  const base = g.p.length / 3
  for (let k = 0; k < pts.length; k++) {
    const q = pts[Math.min(k + 1, pts.length - 1)], o = pts[Math.max(k - 1, 0)]
    const t = norm([q[0] - o[0], q[1] - o[1], q[2] - o[2]])
    const u = norm(cross(t, Math.abs(t[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0]))
    const w = cross(t, u)
    for (let s = 0; s <= sides; s++) {
      const an = (s / sides) * Math.PI * 2, c = Math.cos(an), si = Math.sin(an)
      const n: V3 = [u[0] * c + w[0] * si, u[1] * c + w[1] * si, u[2] * c + w[2] * si]
      const p = pts[k]
      g.vert(p[0] + n[0] * radii[k], p[1] + n[1] * radii[k], p[2] + n[2] * radii[k], n[0], n[1], n[2], 0,
        Math.min(1, ao0 + 0.1 * p[1]), sway * Math.max(0, p[1] - 1) / 8, 0.5, s / sides, p[1])
    }
  }
  const S = sides + 1
  for (let k = 0; k < pts.length - 1; k++) {
    for (let s = 0; s < sides; s++) {
      const a = base + k * S + s, b = a + 1, c = a + S, d = b + S
      g.i.push(a, d, b, a, c, d)
    }
  }
}

const OCT_R = 0.96 / Math.cos(Math.PI / 8)
/**
 * one LEAF CARD: an octagon round a leaf cluster, centre c, facing nrm (never flat: a level card is
 * a dark streak edge-on), spun in its plane; lit as the crown's volume — its normal mostly the
 * crown's outward one (from `centre`, tilted up), a little its own.
 */
function card(g: Geo, c: V3, nrm: V3, spin: number, h: number, ao: number, tile: number, centre: V3, sway: number, tint: number): void {
  let n = norm(nrm)
  if (Math.abs(n[1]) > 0.62) {
    const l = Math.hypot(n[0], n[2]) || 1, k = Math.sqrt(1 - 0.62 * 0.62) / l
    n = l < 1e-3 ? [Math.sqrt(1 - 0.62 * 0.62), Math.sign(n[1]) * 0.62, 0] : [n[0] * k, Math.sign(n[1]) * 0.62, n[2] * k]
  }
  const uu = norm(cross(n, Math.abs(n[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0])), vv = cross(n, uu)
  const cs = Math.cos(spin), sn = Math.sin(spin)
  const a1: V3 = [uu[0] * cs + vv[0] * sn, uu[1] * cs + vv[1] * sn, uu[2] * cs + vv[2] * sn]
  const a2: V3 = [-uu[0] * sn + vv[0] * cs, -uu[1] * sn + vv[1] * cs, -uu[2] * sn + vv[2] * cs]
  const out = norm([c[0] - centre[0], c[1] - centre[1] + 0.45 * Math.hypot(c[0] - centre[0], c[1] - centre[1], c[2] - centre[2]), c[2] - centre[2]])
  const s = norm([out[0] * 0.88 + n[0] * 0.12, out[1] * 0.88 + n[1] * 0.12, out[2] * 0.88 + n[2] * 0.12])
  const base = g.p.length / 3
  for (let k = 0; k < 8; k++) {
    const an = (k + 0.5) * (Math.PI / 4), ua = Math.cos(an) * OCT_R, vb = Math.sin(an) * OCT_R
    const x = c[0] + (a1[0] * ua + a2[0] * vb) * h, y = c[1] + (a1[1] * ua + a2[1] * vb) * h, z = c[2] + (a1[2] * ua + a2[2] * vb) * h
    const [u, v] = clusterUv(tile, ua * 0.5 + 0.5, vb * 0.5 + 0.5)
    g.vert(x, y, z, s[0], s[1], s[2], 1, ao, sway, tint, u, v)
  }
  for (let k = 1; k < 7; k++) g.i.push(base, base + k, base + k + 1)
}

interface Lobe { c: V3; r: number }

/**
 * a CROWN of LOBES (the reference's billowing crowns): each lobe a ball of leaf cards — cards over
 * its outer and upper sides, tilted every way —, lit as its own round mass: the normal mostly the
 * lobe's outward one, a little the whole crown's; the occlusion dark under each lobe and deep in
 * the crown, open on the tops and the rim. `per` cards a lobe of half size hk × the lobe's radius.
 */
function lobes(g: Geo, rnd: () => number, centre: V3, R: number, L: Lobe[], per: number, hk: number, tiles: number[], sway: number, aoMin = 0.3): void {
  for (const lb of L) {
    const tile = tiles[Math.floor(rnd() * tiles.length)], tint = rnd()
    const out = norm([lb.c[0] - centre[0], lb.c[1] - centre[1] + 0.35 * lb.r, lb.c[2] - centre[2]])
    // the point the cards' normals lean away from: between the lobe's middle and the crown's
    const pc: V3 = [lb.c[0] * 0.7 + centre[0] * 0.3, lb.c[1] * 0.7 + centre[1] * 0.3 - 0.25 * lb.r, lb.c[2] * 0.7 + centre[2] * 0.3]
    for (let k = 0; k < per; k++) {
      const zz = 1 - (2 * (k + 0.5)) / per, rr = Math.sqrt(1 - zz * zz), ph = k * 2.39996 + rnd() * 0.8
      let d: V3 = [Math.cos(ph) * rr, zz, Math.sin(ph) * rr]
      // (the side turned into the crown is hidden: those cards go to the outside instead)
      if (d[0] * out[0] + d[1] * out[1] + d[2] * out[2] < -0.3) d = norm([d[0] + out[0] * 1.1, d[1] + out[1] * 1.1, d[2] + out[2] * 1.1])
      const off = lb.r * (0.5 + 0.38 * rnd())
      const c: V3 = [lb.c[0] + d[0] * off, lb.c[1] + d[1] * off * 0.92, lb.c[2] + d[2] * off]
      const nrm: V3 = [d[0] + (rnd() - 0.5) * 0.9, d[1] + (rnd() - 0.5) * 0.9, d[2] + (rnd() - 0.5) * 0.9]
      const up = d[1] * 0.5 + 0.5                                           // 0 the lobe's underside … 1 its top
      const dc = Math.min(1, Math.hypot(c[0] - centre[0], (c[1] - centre[1]) * 1.2, c[2] - centre[2]) / R)
      const ao = Math.min(1.05, (aoMin + (1 - aoMin) * up * up * (3 - 2 * up)) * (0.5 + 0.2 * aoMin + (0.5 - 0.2 * aoMin) * dc) * (0.88 + 0.24 * rnd()))
      card(g, c, nrm, rnd() * Math.PI * 2, lb.r * hk * (0.8 + 0.4 * rnd()), ao, tile, pc, sway, tint)
    }
    // the lobe's core (overhill's): one darker card through its middle — a loose crown, not a hollow one
    const ca = rnd() * Math.PI * 2
    card(g, lb.c, [Math.cos(ca), 0.3 * (rnd() - 0.5), Math.sin(ca)], rnd() * Math.PI * 2, lb.r * 0.85, aoMin * 0.85, tile, pc, sway, tint)
  }
}

/** the OAK — the reference's round dark trees: a stout brown trunk forking low, a broad billowing
 *  crown of big lobes: a heart, a ring round it, domes on top, a few hanging low */
function oak(lod: number): Geo {
  const g = new Geo(), rnd = rng(11 + lod * 7)
  const sides = lod === 0 ? 7 : 5
  tube(g, [[0, -0.4, 0], [0.05, 1.3, 0.02], [0.12, 2.7, 0.06]], [0.36, 0.28, 0.24], sides, 0.05, 0.4)
  const nl = lod === 0 ? 4 : 3
  for (let b = 0; b < nl; b++) {
    const a = (b / nl) * Math.PI * 2 + rnd() * 0.7, l = 1.6 + rnd() * 0.9
    tube(g, [[0.12, 2.6, 0.06], [Math.cos(a) * l * 0.5, 3.9 + rnd() * 0.4, Math.sin(a) * l * 0.5], [Math.cos(a) * l, 5.3 + rnd() * 0.8, Math.sin(a) * l]],
      [0.19, 0.12, 0.05], Math.max(3, sides - 2), 0.3, 0.4)
  }
  const C: V3 = [0, 6.4, 0], L: Lobe[] = [{ c: [0.2, 6.3, -0.1], r: 2.3 }]
  const ring = 6
  for (let k = 0; k < ring; k++) {
    const a = (k / ring) * Math.PI * 2 + rnd() * 0.6, rad = 2.2 + rnd() * 0.9
    L.push({ c: [Math.cos(a) * rad, 5.7 + rnd() * 1.3, Math.sin(a) * rad], r: 1.55 + rnd() * 0.6 })
  }
  for (let k = 0; k < 3; k++) {
    const a = (k / 3) * Math.PI * 2 + rnd() * 1.2, rad = 0.7 + rnd() * 1.0
    L.push({ c: [Math.cos(a) * rad, 8.0 + rnd() * 0.9, Math.sin(a) * rad], r: 1.5 + rnd() * 0.45 })
  }
  for (let k = 0; k < 3; k++) {
    const a = rnd() * Math.PI * 2, rad = 2.7 + rnd() * 0.7
    L.push({ c: [Math.cos(a) * rad, 4.5 + rnd() * 0.5, Math.sin(a) * rad], r: 1.15 + rnd() * 0.3 })
  }
  lobes(g, rnd, C, 4.6, L, lod === 0 ? 13 : 7, lod === 0 ? 0.64 : 0.86, [0, 1, 2, 3], 1)
  return g
}

/** the BIRCH — the reference's light trees: a pale slender trunk showing up through a tall, loose
 *  crown of small bright lobes, the lowest near the ground, thin limbs between them */
function birch(lod: number): Geo {
  const g = new Geo(), rnd = rng(23 + lod * 5)
  const sides = lod === 0 ? 6 : 4
  tube(g, [[0, -0.3, 0], [0.1, 2.5, 0.05], [0.04, 5.0, -0.05], [0.16, 7.5, 0.0], [0.12, 10.2, 0.05]], [0.2, 0.16, 0.12, 0.07, 0.03], sides, 0.4, 0.62)
  const C: V3 = [0.1, 6.4, 0], L: Lobe[] = []
  const n = 17
  for (let k = 0; k < n; k++) {
    const t = (k + 0.5) / n, y = 3.1 + t * 7.4
    const wide = Math.sin(Math.PI * Math.min(1, 0.12 + t * 0.95)) ** 0.8            // narrow low, widest above the middle, a point on top
    const a = k * 2.39996 + rnd() * 0.9, rad = (0.35 + 1.75 * wide) * (0.4 + 0.75 * rnd())
    const c: V3 = [0.1 + Math.cos(a) * rad, y + (rnd() - 0.5) * 0.5, Math.sin(a) * rad]
    L.push({ c, r: 0.8 + 0.85 * wide * (0.55 + 0.75 * rnd()) })
    if (lod === 0 && k % 3 === 0) tube(g, [[0.08, y - 0.9, 0], [c[0] * 0.6, y - 0.3, c[2] * 0.6], [c[0], y, c[2]]], [0.06, 0.035, 0.015], 3, 0.5, 0.62)
  }
  lobes(g, rnd, C, 4.6, L, lod === 0 ? 10 : 5, lod === 0 ? 0.8 : 1.0, [0, 1, 2, 3], 1.3, 0.55)
  return g
}

/** a BUSH — the reference's shrubs: a low, wide, uneven mound of a few packed lobes */
function bush(lod: number): Geo {
  const g = new Geo(), rnd = rng(31 + lod * 3)
  const C: V3 = [0, 0.55, 0], L: Lobe[] = [{ c: [0.05, 0.72, 0], r: 0.78 }]
  for (let k = 0; k < 5; k++) {
    const a = (k / 5) * Math.PI * 2 + rnd() * 0.8, rad = 0.62 + rnd() * 0.42
    L.push({ c: [Math.cos(a) * rad, 0.42 + rnd() * 0.42, Math.sin(a) * rad], r: 0.48 + rnd() * 0.26 })
  }
  lobes(g, rnd, C, 1.55, L, lod === 0 ? 9 : 5, lod === 0 ? 0.8 : 1.0, [4, 5, 6, 7], 0.35, 0.42)
  return g
}

/** a PALM — the reference's: a thin dark ringed trunk, a shaggy brown skirt of old fronds under the
 *  crown, and a compact head of BROAD glossy fronds — the young ones standing, the rest arching
 *  out, their tips bending over. Each frond a strip folded along its midrib. */
function palm(lod: number, H: number, L: number, seed: number): Geo {
  const g = new Geo(), rnd = rng(seed + lod * 13)
  const segs = lod === 0 ? 12 : 6, sides = lod === 0 ? 8 : 5
  const pts: V3[] = [], radii: number[] = []
  const lean = 0.05 + 0.04 * rnd()
  for (let k = 0; k <= segs; k++) {
    const t = k / segs
    pts.push([lean * H * t * t, t * H, 0.02 * H * t * t])
    radii.push((0.17 - 0.04 * t) * (1 + 0.7 * Math.max(0, 1 - t * 9)) * (0.9 + H / 90))
  }
  tube(g, pts, radii, sides, 0.12, 0.6)
  const top = pts[pts.length - 1]
  // the skirt: the old fronds' bases, a shaggy brown bulb under the head
  const sk = g.p.length / 3
  tube(g, [[top[0], top[1] - 1.9, top[2]], [top[0], top[1] - 1.3, top[2]], [top[0], top[1] - 0.5, top[2]], [top[0], top[1] + 0.25, top[2]]], [0.2, 0.36, 0.44, 0.2], sides, 0.12, 0.45)
  for (let v = sk; v < g.p.length / 3; v++) g.a[v * 4] = 3
  const fs = lod === 0 ? 8 : 4
  const frond = (az: number, e0: number, len: number, drop: number, part: number, w0: number, variant: number) => {
    const cs = Math.cos(az), sn = Math.sin(az)
    const side: V3 = [-sn, 0, cs]
    let p: V3 = [top[0] + cs * 0.18, top[1] + 0.05, top[2] + sn * 0.18]
    const base = g.p.length / 3
    for (let s = 0; s <= fs; s++) {
      const t = s / fs
      const e = e0 - drop * t * t                         // straight out of the head, bending over toward the tip
      const dir: V3 = [cs * Math.cos(e), Math.sin(e), sn * Math.cos(e)]
      if (s > 0) p = [p[0] + dir[0] * len / fs, p[1] + dir[1] * len / fs, p[2] + dir[2] * len / fs]
      const up = norm(cross(side, dir))                  // the frond's upper face
      const W = w0 * Math.min(1, 0.3 + t * 5)
      const fold = 0.38                                   // the halves hang: a tent along the midrib
      const sw = 0.6 + 1.2 * t
      for (const c of [-1, 0, 1]) {
        const x = p[0] + side[0] * W * c * 0.92 - up[0] * W * Math.abs(c) * fold
        const y = p[1] + side[1] * W * c * 0.92 - up[1] * W * Math.abs(c) * fold
        const z = p[2] + side[2] * W * c * 0.92 - up[2] * W * Math.abs(c) * fold
        const nn = norm([up[0] + side[0] * c * 0.4, up[1] + side[1] * c * 0.4, up[2] + side[2] * c * 0.4])
        const [u, v] = frondUv(variant, t, c)
        g.vert(x, y, z, nn[0], nn[1], nn[2], part, 0.55 + 0.45 * t, sw, rnd(), u, v)
      }
    }
    for (let s = 0; s < fs; s++) {
      const a = base + s * 3, b = a + 3
      g.i.push(a, a + 1, b + 1, a, b + 1, b, a + 1, a + 2, b + 2, a + 1, b + 2, b + 1)
    }
  }
  const fronds = lod === 0 ? 24 : 12
  for (let k = 0; k < fronds; k++) {
    const az = k * 2.39996 + (rnd() - 0.5) * 0.4
    const ring = k % 4                                   // the young ones up, the older ones out and over
    const e0 = [1.2, 0.85, 0.5, 0.15][ring] + (rnd() - 0.5) * 0.2
    const drop = [0.55, 0.9, 1.2, 1.4][ring] + rnd() * 0.3
    frond(az, e0, L * (0.82 + 0.3 * rnd()) * (ring === 0 ? 0.8 : 1), drop, 2, 0.72, k % 2)
  }
  // the dead ones: short, brown, hanging down round the skirt
  const dead = lod === 0 ? 7 : 4
  for (let k = 0; k < dead; k++) frond(k * 2.39996 + rnd(), -0.9 - rnd() * 0.4, L * (0.42 + 0.2 * rnd()), 0.5, 3, 0.42, k % 2)
  return g
}

function shapeOf(kind: number, lod: number): Geo {
  return kind === 0 ? oak(lod) : kind === 4 ? birch(lod) : kind === 2 ? bush(lod) : kind === 1 ? palm(lod, 9.5, 4.0, 41) : palm(lod, 17, 4.0, 57)
}

function toMesh(device: GraphicsDevice, g: Geo): Mesh {
  const m = new Mesh(device)
  m.setPositions(g.p)
  m.setNormals(g.n)
  m.setVertexStream(SEMANTIC_ATTR14, g.a, 4)
  m.setVertexStream(SEMANTIC_ATTR15, g.l, 4)
  m.setIndices(g.i)
  m.update()
  return m
}

// ------------------------------------------------------------------ the impostor bake (CPU)
const IMP_AZ = 8
const IMP_EL = [0, 0.42, 0.85]                  // rad: the views' heights (0°, 24°, 49°)
const IMP_N = 128                               // px a view
const IMP_VIEWS = IMP_AZ * IMP_EL.length

interface Frame { S: number; yc: number }

/**
 * Draw every species' near shape from IMP_AZ × IMP_EL directions into two atlases (a row a kind):
 *   colour: R tone, G the leaf's hue, B part (bark 0, leaf ⅓, frond ⅔, dead 1), A coverage
 *   normal: RGB the shape's normal (tree space), A occlusion
 * — a z-buffered rasteriser at twice the size, the leaves cut out by the atlas, averaged down, the
 * colour spread into the empty texels (no fringe in the mipmaps).
 */
function bakeImpostors(geos: Geo[], A: LeafAtlas): { col: Uint8Array; nor: Uint8Array; W: number; H: number; frames: Frame[] } {
  const W = IMP_N * IMP_VIEWS, H = IMP_N * KINDS
  const col = new Uint8Array(W * H * 4), nor = new Uint8Array(W * H * 4)
  const M = IMP_N * 2
  const zb = new Float32Array(M * M), sc = new Float32Array(M * M * 8), cov = new Uint8Array(M * M)
  const frames: Frame[] = []
  const tex = [0, 0, 0, 0]
  for (let kind = 0; kind < KINDS; kind++) {
    const g = geos[kind], P = g.p
    let ymin = Infinity, ymax = -Infinity, rmax = 0
    for (let i = 0; i < P.length; i += 3) { ymin = Math.min(ymin, P[i + 1]); ymax = Math.max(ymax, P[i + 1]); rmax = Math.max(rmax, Math.hypot(P[i], P[i + 2])) }
    const yc = (ymin + ymax) / 2, S = 2.04 * Math.hypot(rmax, (ymax - ymin) / 2)
    frames.push({ S, yc })
    const nv = P.length / 3
    const sx = new Float32Array(nv), sy = new Float32Array(nv), sz = new Float32Array(nv)
    for (let e = 0; e < IMP_EL.length; e++) {
      for (let az = 0; az < IMP_AZ; az++) {
        const phi = (az / IMP_AZ) * Math.PI * 2, el = IMP_EL[e]
        const D: V3 = [Math.cos(el) * Math.cos(phi), Math.sin(el), Math.cos(el) * Math.sin(phi)]
        const R = norm([D[2], 0, -D[0]]), U = cross(D, R)
        for (let v = 0; v < nv; v++) {
          const x = P[v * 3], y = P[v * 3 + 1] - yc, z = P[v * 3 + 2]
          sx[v] = ((x * R[0] + y * R[1] + z * R[2]) / S + 0.5) * M
          sy[v] = (0.5 - (x * U[0] + y * U[1] + z * U[2]) / S) * M
          sz[v] = x * D[0] + y * D[1] + z * D[2]
        }
        zb.fill(-1e9); cov.fill(0)
        const I = g.i
        for (let t = 0; t < I.length; t += 3) {
          const a = I[t], b = I[t + 1], c = I[t + 2]
          const ax = sx[a], ay = sy[a], bx = sx[b], by = sy[b], cx = sx[c], cy = sy[c]
          const area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
          if (Math.abs(area) < 1e-9) continue
          const x0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), x1 = Math.min(M - 1, Math.ceil(Math.max(ax, bx, cx)))
          const y0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), y1 = Math.min(M - 1, Math.ceil(Math.max(ay, by, cy)))
          const part = g.a[a * 4]
          for (let py = y0; py <= y1; py++) {
            for (let px = x0; px <= x1; px++) {
              const qx = px + 0.5, qy = py + 0.5
              const w0 = ((bx - qx) * (cy - qy) - (by - qy) * (cx - qx)) / area
              const w1 = ((cx - qx) * (ay - qy) - (cy - qy) * (ax - qx)) / area
              const w2 = 1 - w0 - w1
              if (w0 < 0 || w1 < 0 || w2 < 0) continue
              const z = w0 * sz[a] + w1 * sz[b] + w2 * sz[c]
              const q = py * M + px
              if (z <= zb[q]) continue
              let tone = 0.5, hue = 0.5, depth = 1
              if (part >= 1) {
                const u = w0 * g.l[a * 4] + w1 * g.l[b * 4] + w2 * g.l[c * 4]
                const vv = w0 * g.l[a * 4 + 1] + w1 * g.l[b * 4 + 1] + w2 * g.l[c * 4 + 1]
                leafAt(A, u, vv, tex)
                if (tex[3] < 0.5) continue
                tone = tex[0]; depth = tex[1]
                const tint = w0 * g.a[a * 4 + 3] + w1 * g.a[b * 4 + 3] + w2 * g.a[c * 4 + 3]
                hue = tex[2] * 0.6 + tint * 0.4
              } else {
                const vy = w0 * g.l[a * 4 + 1] + w1 * g.l[b * 4 + 1] + w2 * g.l[c * 4 + 1]
                tone = 0.5 + 0.25 * Math.sin(vy * 16.3)
              }
              let nx = w0 * g.n[a * 3] + w1 * g.n[b * 3] + w2 * g.n[c * 3]
              let ny = w0 * g.n[a * 3 + 1] + w1 * g.n[b * 3 + 1] + w2 * g.n[c * 3 + 1]
              let nz = w0 * g.n[a * 3 + 2] + w1 * g.n[b * 3 + 2] + w2 * g.n[c * 3 + 2]
              const nl = Math.hypot(nx, ny, nz) || 1
              nx /= nl; ny /= nl; nz /= nl
              if (part >= 2 && nx * D[0] + ny * D[1] + nz * D[2] < 0) { nx = -nx; ny = -ny; nz = -nz }
              const ao = (w0 * g.a[a * 4 + 1] + w1 * g.a[b * 4 + 1] + w2 * g.a[c * 4 + 1]) * (part >= 1 ? 0.55 + 0.45 * depth : 1)
              zb[q] = z; cov[q] = 1
              const o = q * 8
              sc[o] = tone; sc[o + 1] = hue; sc[o + 2] = part / 3; sc[o + 3] = nx; sc[o + 4] = ny; sc[o + 5] = nz; sc[o + 6] = ao
            }
          }
        }
        // down to IMP_N: coverage the share, the rest averaged over the covered
        const view = e * IMP_AZ + az, ox = view * IMP_N, oy = kind * IMP_N
        const acc = [0, 0, 0, 0, 0, 0, 0]
        for (let y = 0; y < IMP_N; y++) {
          for (let x = 0; x < IMP_N; x++) {
            let n = 0
            acc.fill(0)
            for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
              const q = (y * 2 + j) * M + x * 2 + i
              if (!cov[q]) continue
              n++
              for (let k = 0; k < 7; k++) acc[k] += sc[q * 8 + k]
            }
            const o = ((oy + y) * W + ox + x) * 4
            if (!n) continue
            for (let k = 0; k < 7; k++) acc[k] /= n
            const nl = Math.hypot(acc[3], acc[4], acc[5]) || 1
            col[o] = Math.round(acc[0] * 255); col[o + 1] = Math.round(acc[1] * 255); col[o + 2] = Math.round(acc[2] * 255)
            col[o + 3] = Math.round((n / 4) * 255)
            nor[o] = Math.round((acc[3] / nl * 0.5 + 0.5) * 255); nor[o + 1] = Math.round((acc[4] / nl * 0.5 + 0.5) * 255)
            nor[o + 2] = Math.round((acc[5] / nl * 0.5 + 0.5) * 255); nor[o + 3] = Math.max(1, Math.round(Math.min(1, acc[6]) * 255))
          }
        }
      }
    }
  }
  // the colour and normal spread into the empty texels (4 passes) — the mipmaps' edges the plant's own
  const filled = new Uint8Array(W * H)
  for (let i = 0; i < W * H; i++) filled[i] = col[i * 4 + 3] > 0 ? 1 : 0
  for (let pass = 0; pass < 6; pass++) {
    const was = filled.slice()
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x
        if (filled[i]) continue
        let n = 0, c0 = 0, c1 = 0, c2 = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0
        for (const [dx, dy] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
          const X = x + dx, Y = y + dy
          if (X < 0 || Y < 0 || X >= W || Y >= H) continue
          const j = Y * W + X
          if (!was[j]) continue
          n++
          c0 += col[j * 4]; c1 += col[j * 4 + 1]; c2 += col[j * 4 + 2]
          n0 += nor[j * 4]; n1 += nor[j * 4 + 1]; n2 += nor[j * 4 + 2]; n3 += nor[j * 4 + 3]
        }
        if (!n) continue
        col[i * 4] = c0 / n; col[i * 4 + 1] = c1 / n; col[i * 4 + 2] = c2 / n
        nor[i * 4] = n0 / n; nor[i * 4 + 1] = n1 / n; nor[i * 4 + 2] = n2 / n; nor[i * 4 + 3] = n3 / n
        filled[i] = 1
      }
    }
  }
  return { col, nor, W, H, frames }
}

// ------------------------------------------------------------------ the shaders
/** a plant's albedo — the near shapes and the impostors alike. part: 0 bark, 1 leaf, 2 frond, 3 dead;
 *  tone, lh: the leaf texel's tone and hue; hue: the plant's own (0 deep … 1 light) */
const ALBEDO_GLSL = /* glsl */ `
vec3 plantAlbedo(float kind, float part, float tone, float lh, float hue) {
  if (part < 0.5) {
    if (kind == 1.0 || kind == 3.0) return vec3(0.16, 0.105, 0.065) * (0.55 + 0.8 * tone);       // a palm's dark ringed trunk
    if (kind == 4.0) return mix(vec3(0.05, 0.045, 0.04), vec3(0.6, 0.58, 0.53) * (0.8 + 0.3 * tone), step(0.27, tone));
    return vec3(0.13, 0.085, 0.055) * (0.7 + 0.6 * tone);
  }
  if (part > 2.5) return vec3(0.21, 0.135, 0.06) * (0.5 + 0.8 * tone);                              // the skirt, the dead fronds
  vec3 dk, lt;
  if (part > 1.5) { dk = vec3(0.024, 0.065, 0.02); lt = vec3(0.3, 0.46, 0.1); }                // palm fronds: a glossy bright green
  else if (kind == 2.0) { dk = vec3(0.003, 0.014, 0.005); lt = vec3(0.07, 0.22, 0.06); }           // bushes
  else if (kind == 4.0) { dk = vec3(0.035, 0.09, 0.014); lt = vec3(0.4, 0.52, 0.1); }          // birch: light yellow-green
  else { dk = vec3(0.028, 0.068, 0.012); lt = vec3(0.34, 0.44, 0.09); }                            // oak: deep green, olive in the sun
  float k = clamp(tone * (0.8 + 0.4 * lh) + (hue - 0.5) * 0.4 - 0.08, 0.0, 1.0);
  vec3 c = mix(dk, lt, k * k * (3.0 - 2.0 * k));
  if (kind == 2.0) {
    if (hue < 0.4) c *= vec3(1.25, 0.95, 0.7);                                                    // the olive shrubs (the rest a cool deep green)
  }
  return c * mix(vec3(1.0), vec3(1.1, 1.03, 0.75), smoothstep(0.55, 1.0, lh) * 0.55);
}
// the greens' law for a plant's part (finish): how far held to it, its red's share, its blue's
vec3 plantLaw(float kind, float part, float hue) {
  if (part < 0.5 || part > 2.5) return vec3(0.0, 1.0, 1.0);                 // wood, the dead fronds
  if (part > 1.5) return vec3(0.8, 0.9, 1.9);                              // fronds: a greyer green
  if (kind == 2.0) return hue < 0.4 ? vec3(0.8, 1.0, 1.7) : vec3(0.8, 0.62, 2.2);   // bushes: olive, or a cool deep green
  if (kind == 4.0) return vec3(0.8, 0.82, 1.1);                             // birch: a fresh green
  return vec3(0.8, 1.1, 1.3);                                               // oak: olive
}
`

const VS = /* glsl */ `
attribute vec3 vertex_position;
attribute vec3 vertex_normal;
attribute vec4 aPart;
attribute vec4 aLeaf;
attribute vec4 aInst0;
attribute vec4 aInst1;
uniform mat4 matrix_viewProjection;
uniform float uTime;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec4 vPart;
varying vec4 vInst;
varying vec2 vUv;
varying vec3 vLocal;
void main(void) {
  float c = cos(aInst1.x), s = sin(aInst1.x);
  vec3 p = vertex_position * aInst0.w;
  vec3 n = vertex_normal;
  p = vec3(c * p.x + s * p.z, p.y, -s * p.x + c * p.z);
  n = vec3(c * n.x + s * n.z, n.y, -s * n.x + c * n.z);
  // the wind: the crown sways as one, the leaves and fronds flutter
  float ph = aInst0.x * 0.13 + aInst0.z * 0.07;
  float sw = aPart.z * aInst0.w;
  p.x += sw * (0.06 * sin(uTime * 1.2 + ph) + 0.025 * sin(uTime * 3.3 + ph * 2.0 + p.y * 1.3));
  p.z += sw * (0.045 * sin(uTime * 1.0 + ph * 1.7) + 0.025 * sin(uTime * 2.9 + ph + p.x * 1.1));
  p.y += sw * 0.02 * sin(uTime * 3.7 + ph + p.x);
  vLocal = vertex_position;
  vWorld = aInst0.xyz + p;
  vNormal = n;
  vPart = aPart;
  vInst = vec4(aInst1.yz, aInst0.w, aInst1.x);
  vUv = aLeaf.xy;
  gl_Position = matrix_viewProjection * vec4(vWorld, 1.0);
}
`

const FS = /* glsl */ `
${COMMON}
${LIGHT}
${NOISE}
${LEAF_GLSL}
${ALBEDO_GLSL}
varying vec3 vWorld;
varying vec3 vNormal;
varying vec4 vPart;
varying vec4 vInst;
varying vec2 vUv;
varying vec3 vLocal;
void main(void) {
  float part = vPart.x, ao = vPart.y, kind = vInst.x, hue = vInst.y;
  vec3 n = normalize(vNormal);
  vec3 V = normalize(uCamPos - vWorld);
  float tone, lh, cov = 1.0;
  if (part < 0.5) {
    tone = 0.5 + 0.25 * sin(vLocal.y * 16.3) + 0.3 * (vn3(vLocal * vec3(9.0, 2.0, 9.0)) - 0.5);
    if (kind == 4.0) tone = vn3(vLocal * vec3(14.0, 3.5, 14.0)) * 1.1;                       // the birch's dark marks
    lh = 0.5;
  } else {
    vec4 t = leafTex(vUv);
    // (alpha to coverage: the leaves' edges smoothed by the multisampling, no crawling speckle)
    cov = clamp((t.a - 0.5) / max(fwidth(t.a), 1e-4) + 0.5, 0.0, 1.0);
    if (cov < 0.02) discard;
    tone = t.r; lh = t.b * 0.6 + vPart.w * 0.4;
    ao *= 0.55 + 0.45 * t.g;
    if (part > 1.5 && dot(n, V) < 0.0) n = -n;                                                 // fronds: two-sided
  }
  vec3 alb = plantAlbedo(kind, part, tone, lh, hue);
  // the crown shades itself: the cards under a lobe and deep in the crown get little of the sun
  float sh = part > 0.5 && part < 1.5 ? mix(0.17, 1.0, smoothstep(0.22, 0.62, ao)) : part > 1.5 ? mix(0.45, 1.0, ao) : 1.0;
  bool frondP = part > 1.5 && part < 2.5;
  vec3 col = shade(vWorld, alb, n, ao, sh, frondP ? 22.0 : 8.0, part < 0.5 ? 0.01 : frondP ? 0.09 : 0.04);
  // light through the leaves (seen against the sun), and a wrap so the shaded side stays green
  if (part > 0.5 && uSunDir.y > -0.05) {
    float k = lit(mapUv(vWorld), uSunDir);
    float back = pow(max(dot(-V, uSunDir), 0.0), 4.0) * 0.6 + max(dot(-n, uSunDir), 0.0) * (part > 1.5 ? 0.12 : 0.25);
    col += uSunE * k * alb * back * ao * sh / PI;
  }
  gLaw = plantLaw(kind, part, hue);
  gl_FragColor = vec4(finishL(applyAir(col, vWorld)), cov);
}
`

const IMP_VS = /* glsl */ `
attribute vec3 vertex_position;
attribute vec4 aInst0;
attribute vec4 aInst1;
uniform mat4 matrix_viewProjection;
uniform vec3 uCamPos;
uniform vec4 uFrame[${KINDS}];       // S (frame size), yc (its centre's height), -, -
varying vec3 vWorld;
varying vec4 vUv;                     // the two nearest views' uv
varying vec3 vInfo;                   // kind, hue, the blend to the second view
varying vec2 vRot;
void main(void) {
  float kind = aInst1.y;
  vec4 F = uFrame[int(kind + 0.5)];
  float sc = aInst0.w;
  vec3 c = aInst0.xyz + vec3(0.0, F.y * sc, 0.0);
  vec3 D = normalize(uCamPos - c);
  vec3 R = normalize(vec3(D.z, 0.0, -D.x) + vec3(1e-5, 0.0, 0.0));
  vec3 U = cross(D, R);
  vec3 p = c + (R * vertex_position.x + U * vertex_position.y) * F.x * sc;
  // the view: the camera's direction in the plant's own frame
  float co = cos(aInst1.x), si = sin(aInst1.x);
  vec3 L = vec3(co * D.x - si * D.z, D.y, si * D.x + co * D.z);
  float az = atan(L.z, L.x) / 6.2831853 * ${IMP_AZ}.0;
  az = mod(az + ${IMP_AZ}.0, ${IMP_AZ}.0);
  float a0 = mod(floor(az + 0.5), ${IMP_AZ}.0), f = 0.0, a1 = a0;
  float el = asin(clamp(L.y, 0.0, 1.0));
  float e = el < 0.21 ? 0.0 : el < 0.635 ? 1.0 : 2.0;
  vec2 q = vec2(vertex_position.x + 0.5, 0.5 - vertex_position.y);
  vec2 tsz = vec2(1.0 / ${IMP_VIEWS}.0, 1.0 / ${KINDS}.0);
  vUv = vec4((vec2(e * ${IMP_AZ}.0 + a0, kind) + q) * tsz, (vec2(e * ${IMP_AZ}.0 + a1, kind) + q) * tsz);
  vInfo = vec3(kind, aInst1.z, f);
  vRot = vec2(co, si);
  vWorld = p;
  gl_Position = matrix_viewProjection * vec4(p, 1.0);
}
`

const IMP_FS = /* glsl */ `
${COMMON}
${LIGHT}
${ALBEDO_GLSL}
uniform sampler2D uImpCol;
uniform sampler2D uImpNor;
varying vec3 vWorld;
varying vec4 vUv;
varying vec3 vInfo;
varying vec2 vRot;
void main(void) {
  vec2 uv = vUv.xy;
  vec4 c = texture2D(uImpCol, uv);
  vec2 px = uv * vec2(${IMP_N * IMP_VIEWS}.0, ${IMP_N * KINDS}.0);
  float lod = max(0.0, 0.5 * log2(max(dot(dFdx(px), dFdx(px)), dot(dFdy(px), dFdy(px)))));
  float a = c.a * (1.0 + 0.18 * min(lod, 3.0));
  float cov = clamp((a - 0.5) / max(fwidth(a), 1e-4) + 0.5, 0.0, 1.0);
  if (cov < 0.02) discard;
  vec4 nt = texture2D(uImpNor, uv);
  vec3 nl = normalize(nt.rgb * 2.0 - 1.0);
  // (tree space to the world: the plant's turn)
  vec3 n = vec3(vRot.x * nl.x + vRot.y * nl.z, nl.y, -vRot.y * nl.x + vRot.x * nl.z);
  float part = floor(c.b * 3.0 + 0.5);
  vec3 alb = plantAlbedo(vInfo.x, part, c.r, c.g, vInfo.y);
  vec3 V = normalize(uCamPos - vWorld);
  float sh = part > 0.5 && part < 1.5 ? mix(0.17, 1.0, smoothstep(0.22, 0.62, nt.a)) : part > 1.5 ? mix(0.45, 1.0, nt.a) : 1.0;
  vec3 col = shade(vWorld, alb, n, nt.a, sh, 8.0, 0.03);
  if (part > 0.5 && uSunDir.y > -0.05) {
    float k = lit(mapUv(vWorld), uSunDir);
    float back = pow(max(dot(-V, uSunDir), 0.0), 4.0) * 0.6 + max(dot(-n, uSunDir), 0.0) * 0.25;
    col += uSunE * k * alb * back * nt.a * sh / PI;
  }
  gLaw = plantLaw(vInfo.x, part, vInfo.y);
  gl_FragColor = vec4(finishL(applyAir(col, vWorld)), cov);
}
`

// ------------------------------------------------------------------ the draws
interface Tile { cx: number; cz: number; r: number; y0: number; y1: number; first: number; count: number }
interface Draw { mi: MeshInstance; vb: VertexBuffer; buf: Float32Array; n: number; cap: number }

/**
 * The plants, drawn as LOD 0 / LOD 1 shapes (one instanced draw a kind and level) and impostors (one
 * draw for every kind). The lists are rebuilt when the camera has moved a few metres or turned:
 * the 200 m tiles in reach and in view, then every plant in them by its distance.
 */
export class Plants {
  readonly material: ShaderMaterial
  readonly impMaterial: ShaderMaterial
  readonly records: Float32Array
  private readonly tiles: Tile[] = []
  private readonly draws: Draw[][] = []         // [kind][lod]
  private readonly imp: Draw
  private readonly planes = new Float32Array(24)
  private readonly fmt: VertexFormat
  private last = { x: 1e9, y: 0, z: 0, fx: 0, fy: 0, fz: 0 }
  private lastImp = { x: 1e9, z: 0 }
  drawn = [0, 0, 0]

  constructor(private readonly device: GraphicsDevice, layer: Layer, info: PlantsInfo, bin: ArrayBuffer) {
    const R = new Float32Array(bin)
    this.records = R
    // a share of the broadleaf are birches (by place: the same each load)
    for (let i = 0; i < R.length / REC; i++) {
      const o = i * REC
      if (R[o + 5] === 0) {
        const h = Math.sin(R[o] * 12.9898 + R[o + 2] * 78.233) * 43758.5453
        if (h - Math.floor(h) < 0.38) R[o + 5] = 4
      }
    }
    for (const [, , first, count] of info.tiles) {
      let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, y0 = Infinity, y1 = -Infinity
      for (let i = first; i < first + count; i++) {
        const o = i * REC
        x0 = Math.min(x0, R[o]); x1 = Math.max(x1, R[o]); z0 = Math.min(z0, R[o + 2]); z1 = Math.max(z1, R[o + 2])
        y0 = Math.min(y0, R[o + 1]); y1 = Math.max(y1, R[o + 1])
      }
      if (count) this.tiles.push({ cx: (x0 + x1) / 2, cz: (z0 + z1) / 2, r: Math.hypot(x1 - x0, z1 - z0) / 2 + 8, y0: y0 - 1, y1: y1 + 26, first, count })
    }

    const atlas = makeLeafAtlas()
    const texOf = (name: string, w: number, h: number, data: Uint8Array) => {
      const t = new Texture(device, {
        name, width: w, height: h, format: PIXELFORMAT_RGBA8, mipmaps: true,
        minFilter: FILTER_LINEAR_MIPMAP_LINEAR, magFilter: FILTER_LINEAR, addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE, anisotropy: 4,
      })
      ;(t.lock() as Uint8Array).set(data)
      t.unlock()
      return t
    }
    this.material = new ShaderMaterial({
      uniqueName: 'plants', vertexGLSL: VS, fragmentGLSL: FS,
      attributes: { vertex_position: SEMANTIC_POSITION, vertex_normal: SEMANTIC_NORMAL, aPart: SEMANTIC_ATTR14, aLeaf: SEMANTIC_ATTR15, aInst0: SEMANTIC_ATTR12, aInst1: SEMANTIC_ATTR13 },
    })
    this.material.cull = CULLFACE_NONE
    this.material.alphaToCoverage = true
    this.material.setParameter('uLeaf', texOf('leaves', LEAF_N, LEAF_N, atlas.data))
    this.material.update()

    // the shapes, and the impostors drawn from the near ones
    const geos: Geo[][] = []
    for (let k = 0; k < KINDS; k++) geos.push([shapeOf(k, 0), shapeOf(k, 1)])
    const t0 = performance.now()
    const bake = bakeImpostors(geos.map((g) => g[0]), atlas)
    console.log(`[plants] impostors baked in ${(performance.now() - t0).toFixed(0)} ms; verts LOD0 ${geos.map((g) => g[0].p.length / 3).join(' ')}`)
    this.impMaterial = new ShaderMaterial({
      uniqueName: 'plants-imp', vertexGLSL: IMP_VS, fragmentGLSL: IMP_FS,
      attributes: { vertex_position: SEMANTIC_POSITION, aInst0: SEMANTIC_ATTR12, aInst1: SEMANTIC_ATTR13 },
    })
    this.impMaterial.cull = CULLFACE_NONE
    this.impMaterial.alphaToCoverage = true
    this.impMaterial.setParameter('uImpCol', texOf('imp-col', bake.W, bake.H, bake.col))
    this.impMaterial.setParameter('uImpNor', texOf('imp-nor', bake.W, bake.H, bake.nor))
    const fr: number[] = []
    for (const f of bake.frames) fr.push(f.S, f.yc, 0, 0)
    this.impMaterial.setParameter('uFrame[0]', fr)
    this.impMaterial.update()
    this.impAtlas = bake

    this.fmt = new VertexFormat(device, [
      { semantic: SEMANTIC_ATTR12, components: 4, type: TYPE_FLOAT32 },
      { semantic: SEMANTIC_ATTR13, components: 4, type: TYPE_FLOAT32 },
    ])
    const ent = new Entity('plants')
    const draw = (mesh: Mesh, mat: ShaderMaterial, cap: number): Draw => {
      const vb = new VertexBuffer(device, this.fmt, cap, { usage: BUFFER_DYNAMIC })
      const mi = new MeshInstance(mesh, mat, ent)
      mi.setInstancing(vb)
      mi.cull = false
      mi.instancingCount = 0
      layer.addMeshInstances([mi])
      return { mi, vb, buf: new Float32Array(cap * REC), n: 0, cap }
    }
    for (let k = 0; k < KINDS; k++) this.draws.push([draw(toMesh(device, geos[k][0]), this.material, 256), draw(toMesh(device, geos[k][1]), this.material, 1024)])
    const quad = new Mesh(device)
    quad.setPositions([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0])
    quad.setIndices([0, 1, 2, 0, 2, 3])
    quad.update()
    this.imp = draw(quad, this.impMaterial, Math.max(1024, R.length / REC))
  }
  /** (the impostor atlas, for a look at it: __ls.plants.impAtlas) */
  readonly impAtlas: { col: Uint8Array; nor: Uint8Array; W: number; H: number }

  private push(d: Draw, o: number): void {
    if (d.n >= d.cap) {
      const cap = d.cap * 2, buf = new Float32Array(cap * REC)
      buf.set(d.buf)
      d.vb.destroy()
      d.vb = new VertexBuffer(this.device, this.fmt, cap, { usage: BUFFER_DYNAMIC })
      d.mi.setInstancing(d.vb)
      d.buf = buf; d.cap = cap
    }
    const R = this.records, b = d.buf, q = d.n * REC
    // (the instance: x, y, z, scale | rotation, kind, hue, -)
    for (let k = 0; k < 7; k++) b[q + k] = R[o + k]
    b[q + 7] = 0
    d.n++
  }

  private flush(d: Draw): void {
    d.vb.setData(d.buf.buffer as ArrayBuffer)
    d.mi.instancingCount = d.n
  }

  update(vp: Float32Array, cam: { x: number; y: number; z: number }, fwd: { x: number; y: number; z: number }, farDist: number): void {
    const L = this.last
    const moved = Math.hypot(cam.x - L.x, cam.y - L.y, cam.z - L.z)
    const turned = fwd.x * L.fx + fwd.y * L.fy + fwd.z * L.fz
    const impMoved = Math.hypot(cam.x - this.lastImp.x, cam.z - this.lastImp.z)
    if (moved < 2 && turned > 0.9993 && impMoved < 25) return
    this.last = { x: cam.x, y: cam.y, z: cam.z, fx: fwd.x, fy: fwd.y, fz: fwd.z }
    const doImp = impMoved >= 25
    if (doImp) this.lastImp = { x: cam.x, z: cam.z }
    // the view's planes (Gribb–Hartmann), column-major
    const m = vp, pl = this.planes
    const row = (r: number, c: number) => m[c * 4 + r]
    let o = 0
    for (const [r, s] of [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]]) {
      pl[o] = row(3, 0) + s * row(r, 0); pl[o + 1] = row(3, 1) + s * row(r, 1)
      pl[o + 2] = row(3, 2) + s * row(r, 2); pl[o + 3] = row(3, 3) + s * row(r, 3); o += 4
    }
    const inView = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number) => {
      for (let q = 0; q < 24; q += 4) {
        const a = pl[q], b = pl[q + 1], c = pl[q + 2], d = pl[q + 3]
        if (a * (a > 0 ? x1 : x0) + b * (b > 0 ? y1 : y0) + c * (c > 0 ? z1 : z0) + d < 0) return false
      }
      return true
    }
    for (const per of this.draws) for (const d of per) d.n = 0
    if (doImp) this.imp.n = 0
    const R = this.records, nearMax = Math.max(...MID) + 40
    for (const t of this.tiles) {
      const dc = Math.hypot(t.cx - cam.x, t.cz - cam.z), dn = dc - t.r
      if (dn > farDist) continue
      // impostors: every plant in reach, in view or not (rebuilt only every 25 m: turning costs nothing);
      // they start 15 m inside the shapes' reach — the list is a step behind the camera
      if (doImp) {
        for (let i = t.first; i < t.first + t.count; i++) {
          const q = i * REC, k = R[q + 5]
          const d = Math.hypot(R[q] - cam.x, R[q + 2] - cam.z)
          if (d >= MID[k] - 15 && d < (k === 2 ? BUSH_FAR : farDist)) this.push(this.imp, q)
        }
      }
      if (dn > nearMax || !inView(t.cx - t.r, t.cx + t.r, t.y0, t.y1, t.cz - t.r, t.cz + t.r)) continue
      for (let i = t.first; i < t.first + t.count; i++) {
        const q = i * REC, k = R[q + 5], x = R[q], z = R[q + 2]
        const d = Math.hypot(x - cam.x, z - cam.z)
        if (d >= MID[k] + 15) continue
        const rr = (k === 3 ? 22 : k === 2 ? 3 : 11) * R[q + 3]
        if (!inView(x - rr, x + rr, R[q + 1] - 1, R[q + 1] + rr * 1.2, z - rr, z + rr)) continue
        this.push(this.draws[k][d < NEAR[k] ? 0 : 1], q)
      }
    }
    this.drawn = [0, 0, 0]
    for (const per of this.draws) per.forEach((d, l) => { this.flush(d); this.drawn[l] += d.n })
    if (doImp) this.flush(this.imp)
    this.drawn[2] = this.imp.n
  }
}

/**
 * THE TREES' SHADOWS ON THE GROUND (as overhill: no shadow map pass) — every tree, palm and bush
 * stamps a soft ellipse, away from the sun, into a 1 m R8 image the ground, the roads and the
 * grass read. Re-stamped when the sun has moved ~1.5°, a slice of the plants a frame, then sent.
 */
export class TreeShadow {
  readonly tex: Texture
  private readonly buf: Uint8Array
  private work: Uint8Array
  private next = -1
  private sun = [0, 1, 0]
  private done = [0, -1, 0]

  constructor(device: GraphicsDevice, private readonly W: number, private readonly H: number, private readonly R: Float32Array) {
    this.buf = new Uint8Array(W * H)
    this.work = new Uint8Array(W * H)
    this.tex = new Texture(device, {
      name: 'tree-shadow', width: W, height: H, format: PIXELFORMAT_R8, mipmaps: false,
      minFilter: FILTER_LINEAR, magFilter: FILTER_LINEAR, addressU: ADDRESS_CLAMP_TO_EDGE, addressV: ADDRESS_CLAMP_TO_EDGE,
    })
  }

  update(sunDir: ArrayLike<number>): void {
    if (this.next < 0) {
      const dot = sunDir[0] * this.done[0] + sunDir[1] * this.done[1] + sunDir[2] * this.done[2]
      if (dot > Math.cos((1.5 * Math.PI) / 180) || sunDir[1] < 0.03) return
      this.sun = [sunDir[0], sunDir[1], sunDir[2]]
      this.work.fill(0)
      this.next = 0
    }
    const R = this.R, n = R.length / REC, W = this.W, H = this.H, w = this.work
    const [lx, ly, lz] = this.sun
    const ty = Math.max(ly, 0.12)
    const ox = -lx / ty, oz = -lz / ty                       // ground metres per metre of height
    const end = Math.min(n, this.next + 6000)
    const x0 = (W - 1) / 2, z0 = (H - 1) / 2
    const stretch = Math.min(1 / ty, 3)
    const al = Math.hypot(ox, oz) || 1, ax = ox / al, az = oz / al
    for (let i = this.next; i < end; i++) {
      const o = i * REC, kind = R[o + 5], s = R[o + 3]
      // the crown's height and radius, how dark (a palm's fronds let more through)
      const hc = kind === 0 ? 6.4 * s : kind === 4 ? 6.4 * s : kind === 1 ? 9.5 * s : kind === 3 ? 17 * s : 0.7 * s
      const rc = kind === 0 ? 4.6 * s : kind === 4 ? 2.7 * s : kind === 1 ? 3.0 * s : kind === 3 ? 3.0 * s : 1.6 * s
      const dark = kind === 0 ? 0.75 : kind === 4 ? 0.62 : kind === 2 ? 0.7 : 0.5
      const cx = R[o] + x0 + ox * hc, cz = R[o + 2] + z0 + oz * hc
      const ext = rc * stretch + 1
      const i0 = Math.max(0, Math.floor(cx - ext)), i1 = Math.min(W - 1, Math.ceil(cx + ext))
      const j0 = Math.max(0, Math.floor(cz - ext)), j1 = Math.min(H - 1, Math.ceil(cz + ext))
      for (let j = j0; j <= j1; j++) {
        for (let k = i0; k <= i1; k++) {
          const dx = k - cx, dz = j - cz
          const along = (dx * ax + dz * az) / stretch, across = -dx * az + dz * ax
          const r = Math.hypot(along, across) / rc
          if (r >= 1) continue
          const v = Math.round(255 * dark * Math.min(1, (1 - r) * 2.2))
          const q = j * W + k
          if (v > w[q]) w[q] = v
        }
      }
    }
    this.next = end
    if (end >= n) {
      this.buf.set(w)
      ;(this.tex.lock() as Uint8Array).set(this.buf)
      this.tex.unlock()
      this.done = this.sun
      this.next = -1
    }
  }
}
