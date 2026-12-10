/**
 * THE LEAF ATLAS (made at boot, nothing downloaded): 1024² RGBA, as overhill's leafTexture.ts —
 *   row 0: 4 BROADLEAF clusters, 256² each — ~85 small separate pointed leaves over a ragged
 *          blob, gaps between them (the sky shows through the crown's edge)
 *   row 1: 4 BUSH clusters — more, smaller, rounder leaves, packed tighter (a dense shrub)
 *   rows 2, 3: 2 PALM FRONDS, 1024 × 256 each — the midrib along x (base at u 0, tip at u 1), ~55
 *          long narrow leaflets a side sweeping forward, longest past the middle
 * Channels: R the leaf's tone (lit from its upper side, a faint midrib), G its depth in the cluster
 * (dark toward the middle: occlusion), B the leaf's own hue (0 deep green … 1 yellow-green), A
 * coverage. The empty texels keep a mid tone (no dark fringe in the mipmaps).
 * `leafAt` reads it on the CPU (the impostor bake, src/plants.ts).
 */
export const LEAF_N = 1024
const T = 256

export interface LeafAtlas { data: Uint8Array; small: Uint8Array; smallN: number }

export function makeLeafAtlas(): LeafAtlas {
  const N = LEAF_N
  const data = new Uint8Array(N * N * 4)
  for (let i = 0; i < N * N; i++) { data[i * 4] = 140; data[i * 4 + 1] = 150; data[i * 4 + 2] = 120; data[i * 4 + 3] = 0 }
  let s = 0x5eed1eaf
  const rnd = () => ((s = (Math.imul(s ^ (s >>> 15), 2246822519) + 0x6d2b79f5) >>> 0) / 4294967296)
  /** blend one texel: coverage c of (tone, depth, hue) over what's there */
  const put = (x: number, y: number, c: number, tone: number, depth: number, hue: number) => {
    if (x < 0 || y < 0 || x >= N || y >= N || c <= 0) return
    const k = (y * N + x) * 4, old = data[k + 3] / 255
    const w = c
    data[k] = Math.round(255 * Math.min(1, Math.max(0, tone)) * w + data[k] * (1 - w))
    data[k + 1] = Math.round(255 * Math.min(1, Math.max(0, depth)) * w + data[k + 1] * (1 - w))
    data[k + 2] = Math.round(255 * Math.min(1, Math.max(0, hue)) * w + data[k + 2] * (1 - w))
    data[k + 3] = Math.round((c + old * (1 - c)) * 255)
  }
  /** a pointed leaf at (x, y), length L, width W, pointing `ang` */
  const leaf = (x: number, y: number, L: number, W: number, ang: number, tone: number, depth: number, hue: number) => {
    const ca = Math.cos(ang), sa = Math.sin(ang), ext = L / 2 + 2
    for (let py = Math.floor(y - ext); py <= Math.ceil(y + ext); py++) {
      for (let px = Math.floor(x - ext); px <= Math.ceil(x + ext); px++) {
        const dx = px + 0.5 - x, dy = py + 0.5 - y
        const lx = dx * ca + dy * sa, ly = -dx * sa + dy * ca
        const u = lx / (L / 2)                          // −1 stem … 1 tip
        if (u < -1.05 || u > 1.05) continue
        const w = (W / 2) * Math.sqrt(Math.max(0, 1 - u * u)) * (1 - 0.3 * Math.max(0, u))
        const c = Math.min(1, Math.max(0, w - Math.abs(ly) + 0.5))
        if (c <= 0) continue
        // lit from its upper side (−y in the image is up the card), a faint darker midrib
        const sh = tone * (0.88 + 0.2 * (-ly / Math.max(W, 1))) * (1 - 0.1 * Math.exp(-(ly * ly) / 1.0))
        put(px, py, c, sh, depth, hue)
      }
    }
  }
  // ROWS 0–1: the broadleaf and bush clusters
  for (let tile = 0; tile < 8; tile++) {
    const bush = tile >= 4
    const ox = (tile % 4) * T, oy = Math.floor(tile / 4) * T
    const cx = ox + T / 2, cy = oy + T / 2, R = T * 0.45
    const ph = [rnd() * 6.28, rnd() * 6.28, rnd() * 6.28]
    const edge = (a: number) => R * (0.84 + 0.08 * Math.sin(3 * a + ph[0]) + 0.05 * Math.sin(5 * a + ph[1]) + 0.03 * Math.sin(9 * a + ph[2]))
    const placed: [number, number][] = []
    const want = bush ? 170 : 100
    for (let tries = 0; tries < 9000 && placed.length < want; tries++) {
      const a = rnd() * Math.PI * 2, u = Math.sqrt(rnd()), r = u * edge(a)
      const x = cx + Math.cos(a) * r, y = cy + Math.sin(a) * r
      // OVERHILL'S LEAVES (its leafTexture.ts): each leaf small and SEPARATE, a clear gap to the next,
      // wider toward the cluster's ragged edge — the sky seen between them, not a thick pad
      const L = T * (bush ? 0.044 + 0.018 * rnd() : 0.062 + 0.026 * rnd()), W = L * (bush ? 0.66 + 0.14 * rnd() : 0.6 + 0.14 * rnd())
      const gap = L * (bush ? 0.82 + 0.36 * u : 1.02 + 0.45 * u)
      if (placed.some(([px, py]) => (px - x) ** 2 + (py - y) ** 2 < gap * gap)) continue
      placed.push([x, y])
      const ang = a + (rnd() - 0.5) * 1.8 + 0.4
      // the leaves at the cluster's outside lit, those inside it deeper
      const tone = 0.3 + 0.7 * rnd() ** 1.4, depth = 0.3 + 0.7 * u * (0.65 + 0.35 * rnd()), hue = rnd()
      leaf(x, y, L, W, ang, tone, depth, hue)
    }
  }
  // ROWS 2–3: the palm fronds
  for (let f = 0; f < 2; f++) {
    const oy = (2 + f) * T, cy = oy + T / 2
    const along = (u: number) => u * (N - 8) + 4
    // the leaflets, either side, from u 0.1 to the tip
    for (const side of [-1, 1]) {
      const n = 24
      for (let k = 0; k < n; k++) {
        const u = 0.08 + 0.9 * (k + 0.3 + 0.4 * rnd()) / n
        const env = Math.sin(Math.PI * Math.min(1, 0.12 + u * 0.92)) ** 0.7 // short by the base and the tip
        const len = (T / 2 - 6) * (0.55 + 0.45 * env) * (0.88 + 0.12 * rnd())
        const fwd = 1.0 + 0.3 * rnd()                     // how far forward its tip sits (×len)
        const x0 = along(u), y0 = cy + side * 3
        const tipX = x0 + len * fwd * 0.75, tipY = cy + side * len * 0.98
        const w0 = 26 + 8 * rnd()
        const tone = 0.45 + 0.55 * rnd(), hue = rnd()
        // a slightly curved strip, widest a third of the way, pointed
        const steps = 40
        for (let q = 0; q < steps; q++) {
          const t = q / steps, t1 = (q + 1) / steps
          const bend = Math.sin(Math.PI * t) * 6 * side
          const ax = x0 + (tipX - x0) * t + bend * 0.3, ay = y0 + (tipY - y0) * t
          const bx = x0 + (tipX - x0) * t1, by = y0 + (tipY - y0) * t1
          const w = w0 * Math.min(1, t / 0.15 + 0.35) * (1 - t ** 1.6)
          const ex = Math.ceil(w + 2)
          for (let py = Math.floor(Math.min(ay, by) - ex); py <= Math.ceil(Math.max(ay, by) + ex); py++) {
            for (let px = Math.floor(Math.min(ax, bx) - ex); px <= Math.ceil(Math.max(ax, bx) + ex); px++) {
              const vx = bx - ax, vy = by - ay, l2 = vx * vx + vy * vy || 1
              const h = Math.min(1, Math.max(0, ((px + 0.5 - ax) * vx + (py + 0.5 - ay) * vy) / l2))
              const d = Math.hypot(px + 0.5 - ax - vx * h, py + 0.5 - ay - vy * h)
              const c = Math.min(1, Math.max(0, w / 2 - d + 0.5))
              if (c <= 0) continue
              const k4 = (py * N + px) * 4
              if (data[k4 + 3] > 250 && c < 1) continue
              // darker by the midrib, lighter out along the leaflet, a faint crease along it
              put(px, py, c, tone * (0.7 + 0.42 * t) * (1 - 0.22 * Math.exp(-(d * d) / 3.0)) * (0.82 + 0.36 * Math.min(1, d / (w / 2 + 0.01))), 0.35 + 0.65 * Math.min(1, u * 1.4) * (0.6 + 0.4 * t), hue)
            }
          }
        }
      }
    }
    // the midrib: a pale stalk tapering to the tip
    for (let px = 0; px < N; px++) {
      const u = px / N, w = 4.5 * (1 - 0.75 * u)
      for (let py = Math.floor(cy - w - 2); py <= Math.ceil(cy + w + 2); py++) {
        const c = Math.min(1, Math.max(0, w - Math.abs(py + 0.5 - cy) + 0.5))
        if (c > 0) put(px, py, c, 0.75 + 0.15 * (1 - u), 0.3 + 0.7 * u, 0.95)
      }
    }
  }
  // the CPU's copy a quarter the size (the impostor bake samples it: a card there is a few dozen pixels)
  const smallN = N / 4, small = new Uint8Array(smallN * smallN * 4)
  for (let y = 0; y < smallN; y++) {
    for (let x = 0; x < smallN; x++) {
      let r = 0, g = 0, b = 0, a = 0
      for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) {
        const k = ((y * 4 + j) * N + x * 4 + i) * 4, w = data[k + 3]
        r += data[k] * w; g += data[k + 1] * w; b += data[k + 2] * w; a += w
      }
      const o = (y * smallN + x) * 4
      small[o] = a ? r / a : 140; small[o + 1] = a ? g / a : 150; small[o + 2] = a ? b / a : 120; small[o + 3] = a / 16
    }
  }
  return { data, small, smallN }
}

/** the atlas's texel at uv (the quarter-size copy, nearest): tone, depth, hue, coverage 0..1 */
export function leafAt(A: LeafAtlas, u: number, v: number, out: number[]): void {
  const n = A.smallN
  const x = Math.min(n - 1, Math.max(0, Math.floor(u * n))), y = Math.min(n - 1, Math.max(0, Math.floor(v * n)))
  const k = (y * n + x) * 4
  out[0] = A.small[k] / 255; out[1] = A.small[k + 1] / 255; out[2] = A.small[k + 2] / 255; out[3] = A.small[k + 3] / 255
}

/** atlas uv of a broadleaf (0–3) or bush (4–7) cluster tile at card-local (s, t) ∈ 0..1 */
export function clusterUv(tile: number, s: number, t: number): [number, number] {
  return [((tile % 4) + 0.01 + s * 0.98) / 4, (Math.floor(tile / 4) + 0.01 + t * 0.98) / 4]
}
/** atlas uv of palm frond f (0, 1) at s (base 0 … tip 1) and c (−1 one edge … 1 the other) */
export function frondUv(f: number, s: number, c: number): [number, number] {
  return [0.004 + s * 0.992, (2 + f + 0.5 + c * 0.49) / 4]
}

/** the leaf atlas sampled in a fragment shader: tone, depth, hue, coverage (mip-corrected). */
export const LEAF_GLSL = /* glsl */ `
uniform sampler2D uLeaf;
vec4 leafTex(vec2 uv) {
  vec4 t = texture2D(uLeaf, uv);
  vec2 px = uv * ${LEAF_N}.0;
  float lod = max(0.0, 0.5 * log2(max(dot(dFdx(px), dFdx(px)), dot(dFdy(px), dFdy(px)))));
  t.a = clamp(t.a * (1.0 + 0.4 * lod), 0.0, 1.0);
  return t;
}
`
