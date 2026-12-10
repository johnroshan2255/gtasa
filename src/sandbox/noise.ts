import {
  ADDRESS_REPEAT, FILTER_LINEAR, FILTER_LINEAR_MIPMAP_LINEAR, PIXELFORMAT_RGBA8, Texture,
  type GraphicsDevice,
} from 'playcanvas'

/**
 * THE SANDBOX'S OWN NOISE TEXTURES (the shared src/grit.ts and src/detail.ts stay as they are): the
 * same channels, made from GRADIENT noise (overhill's noiseTex.ts: periodic Perlin, quintic fade)
 * instead of value noise. Value noise sets a random value at each corner of a square grid, so its
 * octaves leave axis-aligned square cells, and close up the ground showed them as a faint blocky grid
 * a warp can't hide. Gradient noise has no squares. Each fbm is set to the old textures' mean and
 * spread (0.5, ~0.18), so the shaders' thresholds read them as before.
 */

function hash(ix: number, iy: number, s: number): number {
  let h = (Math.imul(ix, 374761393) + Math.imul(iy, 668265263) + Math.imul(s, 144665)) | 0
  h = Math.imul(h ^ (h >>> 13), 1274126177)
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296
}

/** periodic gradient noise (period p cells both ways), ~[-1, 1] */
function gnoise(x: number, y: number, p: number, s: number): number {
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy
  const g = (dx: number, dy: number) => {
    const a = hash((((ix + dx) % p) + p) % p, (((iy + dy) % p) + p) % p, s) * Math.PI * 2
    return Math.cos(a) * (fx - dx) + Math.sin(a) * (fy - dy)
  }
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10), uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
  const a = g(0, 0) + (g(1, 0) - g(0, 0)) * ux
  const b = g(0, 1) + (g(1, 1) - g(0, 1)) * ux
  return (a + (b - a) * uy) * 1.4
}

/** a size² tile of fbm: `octaves` octaves from `base` cells, amplitude × gain each; mean 0.5, spread `sd` */
function fbm(size: number, octaves: number, base: number, gain: number, seed: number, sd = 0.18): Float32Array {
  const h = new Float32Array(size * size)
  for (let o = 0, amp = 1, cells = base; o < octaves; o++, amp *= gain, cells *= 2) {
    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) h[y * size + x] += amp * gnoise((x / size) * cells, (y / size) * cells, cells, seed + o * 31)
    }
  }
  let m = 0, q = 0
  for (const v of h) { m += v; q += v * v }
  m /= h.length
  const k = sd / Math.sqrt(Math.max(q / h.length - m * m, 1e-12))
  for (let i = 0; i < h.length; i++) h[i] = Math.min(1, Math.max(0, 0.5 + (h[i] - m) * k))
  return h
}

/** THE GRIT (as src/grit.ts): R fbm, G stones (Worley F1), B cracks, A a second fbm */
export function createGritTexture(device: GraphicsDevice, size = 512, seed = 9001): Texture {
  const a = fbm(size, 6, 4, 0.55, seed)
  const b = fbm(size, 5, 6, 0.6, seed + 1000)
  const c = fbm(size, 4, 5, 0.5, seed + 2000)
  // stones: Worley F1 over a jittered grid (each cell's point and size its own)
  let s = seed >>> 0
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 }
  const cells = 64, cs = size / cells
  const px = new Float32Array(cells * cells), py = new Float32Array(cells * cells), pr = new Float32Array(cells * cells)
  for (let i = 0; i < cells * cells; i++) { px[i] = rnd(); py[i] = rnd(); pr[i] = 0.35 + 0.65 * rnd() }
  const out = new Uint8Array(size * size * 4)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const gx = Math.floor(x / cs), gy = Math.floor(y / cs)
      let best = 9
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const cx = (gx + i + cells) % cells, cy = (gy + j + cells) % cells, k = cy * cells + cx
        const d = Math.hypot(x - (gx + i + px[k]) * cs, y - (gy + j + py[k]) * cs) / (cs * pr[k])
        if (d < best) best = d
      }
      const i = y * size + x, o = i * 4
      out[o] = a[i] * 255
      out[o + 1] = Math.min(best, 1) * 255
      out[o + 2] = Math.pow(1 - Math.abs(c[i] * 2 - 1), 14) * 255   // hairlines where the noise crosses its middle
      out[o + 3] = b[i] * 255
    }
  }
  return new Texture(device, {
    name: 'sandbox-grit', width: size, height: size, format: PIXELFORMAT_RGBA8, mipmaps: true,
    minFilter: FILTER_LINEAR_MIPMAP_LINEAR, magFilter: FILTER_LINEAR,
    addressU: ADDRESS_REPEAT, addressV: ADDRESS_REPEAT, anisotropy: 8, levels: [out],
  })
}

/** THE DETAIL (as src/detail.ts): R, G the slope east / south, B the height (a tone) */
export function createDetailTexture(device: GraphicsDevice, size = 256, seed = 1337): Texture {
  const h = fbm(size, 5, 4, 0.55, seed)
  const at = (x: number, y: number) => h[((y + size) % size) * size + ((x + size) % size)]
  const px = new Uint8Array(size * size * 4)
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const k = (y * size + x) * 4
    const dx = (at(x + 1, y) - at(x - 1, y)) * 6, dy = (at(x, y + 1) - at(x, y - 1)) * 6
    px[k] = Math.max(0, Math.min(255, 128 - dx * 127))
    px[k + 1] = Math.max(0, Math.min(255, 128 - dy * 127))
    px[k + 2] = h[y * size + x] * 255
    px[k + 3] = 255
  }
  return new Texture(device, {
    name: 'sandbox-detail', width: size, height: size, format: PIXELFORMAT_RGBA8, mipmaps: true,
    minFilter: FILTER_LINEAR_MIPMAP_LINEAR, magFilter: FILTER_LINEAR,
    addressU: ADDRESS_REPEAT, addressV: ADDRESS_REPEAT, anisotropy: 8, levels: [px],
  })
}
