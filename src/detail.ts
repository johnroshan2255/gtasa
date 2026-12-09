import {
  ADDRESS_REPEAT, FILTER_LINEAR, FILTER_LINEAR_MIPMAP_LINEAR, PIXELFORMAT_RGBA8, Texture,
  type GraphicsDevice,
} from 'playcanvas'

/**
 * The ground's close-up grain, made at boot: a tileable fractal noise (256², 5 octaves) as
 * RGBA8 — R, G its slope east / south (a detail normal), B the height itself (a tone
 * variation). Read at two world scales near the camera and faded out with distance, so far
 * pixels pay nothing (overhill's "shader LOD by distance").
 */
export function createDetailTexture(device: GraphicsDevice, size = 256, seed = 1337): Texture {
  let s = seed >>> 0
  const rnd = () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 }
  const h = new Float32Array(size * size)
  for (let o = 0, amp = 1, cells = 4; o < 5; o++, amp *= 0.55, cells *= 2) {
    const g = new Float32Array(cells * cells).map(() => rnd())
    for (let y = 0; y < size; y++) {
      const fy = (y / size) * cells, y0 = Math.floor(fy), ty = fy - y0, sy = ty * ty * (3 - 2 * ty)
      for (let x = 0; x < size; x++) {
        const fx = (x / size) * cells, x0 = Math.floor(fx), tx = fx - x0, sx = tx * tx * (3 - 2 * tx)
        const a = g[(y0 % cells) * cells + (x0 % cells)], b = g[(y0 % cells) * cells + ((x0 + 1) % cells)]
        const c = g[((y0 + 1) % cells) * cells + (x0 % cells)], d = g[((y0 + 1) % cells) * cells + ((x0 + 1) % cells)]
        h[y * size + x] += amp * ((a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy)
      }
    }
  }
  let mn = Infinity, mx = -Infinity
  for (const v of h) { if (v < mn) mn = v; if (v > mx) mx = v }
  const px = new Uint8Array(size * size * 4)
  const at = (x: number, y: number) => h[((y + size) % size) * size + ((x + size) % size)]
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const k = (y * size + x) * 4
    const dx = (at(x + 1, y) - at(x - 1, y)) / (mx - mn) * 6
    const dy = (at(x, y + 1) - at(x, y - 1)) / (mx - mn) * 6
    px[k] = Math.max(0, Math.min(255, 128 - dx * 127))
    px[k + 1] = Math.max(0, Math.min(255, 128 - dy * 127))
    px[k + 2] = ((h[y * size + x] - mn) / (mx - mn)) * 255
    px[k + 3] = 255
  }
  return new Texture(device, {
    name: 'detail', width: size, height: size, format: PIXELFORMAT_RGBA8, mipmaps: true,
    minFilter: FILTER_LINEAR_MIPMAP_LINEAR, magFilter: FILTER_LINEAR,
    addressU: ADDRESS_REPEAT, addressV: ADDRESS_REPEAT, anisotropy: 8, levels: [px],
  })
}
