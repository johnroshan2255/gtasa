import {
  ADDRESS_REPEAT, FILTER_LINEAR, FILTER_LINEAR_MIPMAP_LINEAR, PIXELFORMAT_RGBA8, Texture,
  type GraphicsDevice,
} from 'playcanvas'

/**
 * THE GRIT: one tileable surface texture made at boot (512², RGBA8, ~40 ms), read by the roads'
 * asphalt and concrete and by the dirt's earth at their own scales — the height fields their
 * parallax marches through and their light is bent by:
 *   R  fbm (6 octaves) — the soil's clods, the asphalt's swells, the concrete's trowel marks
 *   G  Worley F1 (64 cells a tile, jittered): 0 at a stone's middle — aggregate / pebbles
 *   B  cracks: 1 − |noise| ridged and sharpened — a net of hairlines
 *   A  a second fbm (another seed) — stains, tone, patching
 */
export function createGritTexture(device: GraphicsDevice, size = 512, seed = 9001): Texture {
  let s = seed >>> 0
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 }
  const fbm = (octaves: number, base: number, gain: number) => {
    const h = new Float32Array(size * size)
    for (let o = 0, amp = 1, cells = base; o < octaves; o++, amp *= gain, cells *= 2) {
      const g = new Float32Array(cells * cells).map(() => rnd())
      for (let y = 0; y < size; y++) {
        const fy = (y / size) * cells, y0 = Math.floor(fy), ty = fy - y0, sy = ty * ty * (3 - 2 * ty)
        const r0 = (y0 % cells) * cells, r1 = ((y0 + 1) % cells) * cells
        for (let x = 0; x < size; x++) {
          const fx = (x / size) * cells, x0 = Math.floor(fx), tx = fx - x0, sx = tx * tx * (3 - 2 * tx)
          const c0 = x0 % cells, c1 = (x0 + 1) % cells
          h[y * size + x] += amp * ((g[r0 + c0] * (1 - sx) + g[r0 + c1] * sx) * (1 - sy) + (g[r1 + c0] * (1 - sx) + g[r1 + c1] * sx) * sy)
        }
      }
    }
    let mn = Infinity, mx = -Infinity
    for (const v of h) { if (v < mn) mn = v; if (v > mx) mx = v }
    for (let i = 0; i < h.length; i++) h[i] = (h[i] - mn) / (mx - mn)
    return h
  }
  const a = fbm(6, 4, 0.55)
  const b = fbm(5, 6, 0.6)
  const c = fbm(4, 5, 0.5)

  // stones: Worley F1 over a jittered grid (each cell's point and size its own)
  const cells = 64, cs = size / cells
  const px = new Float32Array(cells * cells), py = new Float32Array(cells * cells), pr = new Float32Array(cells * cells)
  for (let i = 0; i < cells * cells; i++) { px[i] = rnd(); py[i] = rnd(); pr[i] = 0.35 + 0.65 * rnd() }
  const stone = new Float32Array(size * size)
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const gx = Math.floor(x / cs), gy = Math.floor(y / cs)
      let best = 9
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const cx = (gx + i + cells) % cells, cy = (gy + j + cells) % cells, k = cy * cells + cx
        const qx = (gx + i + px[k]) * cs, qy = (gy + j + py[k]) * cs
        const d = Math.hypot(x - qx, y - qy) / (cs * pr[k])
        if (d < best) best = d
      }
      stone[y * size + x] = Math.min(best, 1)
    }
  }

  const out = new Uint8Array(size * size * 4)
  for (let i = 0, k = 0; i < size * size; i++, k += 4) {
    const ridge = Math.pow(1 - Math.abs(c[i] * 2 - 1), 14)    // hairlines where the noise crosses its middle
    out[k] = a[i] * 255
    out[k + 1] = stone[i] * 255
    out[k + 2] = ridge * 255
    out[k + 3] = b[i] * 255
  }
  return new Texture(device, {
    name: 'grit', width: size, height: size, format: PIXELFORMAT_RGBA8, mipmaps: true,
    minFilter: FILTER_LINEAR_MIPMAP_LINEAR, magFilter: FILTER_LINEAR,
    addressU: ADDRESS_REPEAT, addressV: ADDRESS_REPEAT, anisotropy: 8, levels: [out],
  })
}
