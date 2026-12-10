import {
  BUFFER_DYNAMIC, CULLFACE_NONE, Entity, GraphicsDevice, Mesh, MeshInstance, SEMANTIC_ATTR12,
  SEMANTIC_ATTR13, SEMANTIC_ATTR14, SEMANTIC_POSITION, ShaderMaterial, TYPE_FLOAT32, Texture,
  VertexBuffer, VertexFormat, type Layer,
} from 'playcanvas'
import { GRASS_FS, GRASS_VS } from './grassShaders'

/**
 * THE GRASS — a meadow grown round the camera as overhill's glade: TUFTS of long thin blades that
 * arc over and droop, splayed and lying across each other, the root dark, the tip light and warm,
 * lit as one soft mound. Three rings of world-locked cells, one instanced draw each — the nearest
 * dense with three-segment blades, the farther ones fewer tufts with simpler, wider blades. Each
 * tuft has a RANK: it grows only while rank < the density wanted at its distance ÷ its ring's, so
 * the field thins smoothly outward at the same cover; a tuft belongs to the ring its own root's
 * distance falls in (no seam, nothing twice). Whether a tuft grows, how tall: veg.png
 * (tools/plant.py): R density, G the tall grass, B the lawns. Nothing stored per tuft.
 */
interface Ring { rin: number; rout: number; cell: number; tufts: number; blades: number; segs: number }
const RINGS: Ring[] = [
  { rin: 0, rout: 13, cell: 2, tufts: 100, blades: 7, segs: 3 },    // 25 tufts a m²
  { rin: 13, rout: 30, cell: 4, tufts: 160, blades: 6, segs: 2 },   // 10
  { rin: 30, rout: 70, cell: 8, tufts: 192, blades: 5, segs: 1 },   // 3
  { rin: 70, rout: 140, cell: 16, tufts: 256, blades: 4, segs: 1 }, // 1: the meadow's far texture
]
const RANGE = RINGS[RINGS.length - 1].rout

interface Draw { ring: Ring; mi: MeshInstance; vb: VertexBuffer; inst: Float32Array; max: number; material: ShaderMaterial }

export class Grass {
  readonly materials: ShaderMaterial[] = []
  private readonly draws: Draw[] = []
  private readonly planes = new Float32Array(24)
  count = 0

  constructor(device: GraphicsDevice, layer: Layer, tex: { height: Texture; veg: Texture; albedo: Texture; surface: Texture },
    grid: number[], private readonly heightAt: (x: number, z: number) => number) {
    const fmt = new VertexFormat(device, [{ semantic: SEMANTIC_ATTR14, components: 4, type: TYPE_FLOAT32 }])
    for (const ring of RINGS) {
      const mesh = this.patch(device, ring)
      const m = new ShaderMaterial({
        uniqueName: `grass-${ring.cell}`, vertexGLSL: GRASS_VS, fragmentGLSL: GRASS_FS,
        attributes: { vertex_position: SEMANTIC_POSITION, aBlade: SEMANTIC_ATTR12, aShape: SEMANTIC_ATTR13, aCell: SEMANTIC_ATTR14 },
      })
      m.cull = CULLFACE_NONE
      m.setParameter('uHeight', tex.height)
      m.setParameter('uVeg', tex.veg)
      m.setParameter('uAlbedo', tex.albedo)
      m.setParameter('uSurface', tex.surface)
      m.setParameter('uGrid', grid)
      // the ring: inner, outer radius, its tufts a m², the grass's whole reach
      m.setParameter('uRing', [ring.rin, ring.rout, ring.tufts / (ring.cell * ring.cell), RANGE])
      m.update()
      const max = Math.ceil((2 * ring.rout) / ring.cell + 2) ** 2
      const vb = new VertexBuffer(device, fmt, max, { usage: BUFFER_DYNAMIC })
      const mi = new MeshInstance(mesh, m, new Entity('grass'))
      mi.setInstancing(vb)
      mi.cull = false
      mi.instancingCount = 0
      layer.addMeshInstances([mi])
      this.materials.push(m)
      this.draws.push({ ring, mi, vb, inst: new Float32Array(max * 4), max, material: m })
    }
  }

  /** one cell's tufts: per vertex (tuft x, z in the cell 0..1, its angle, its rank) and (across
   *  −1..1, t 0 root … 1 tip, the blade's lean, its own random) */
  private patch(device: GraphicsDevice, ring: Ring): Mesh {
    const blade: number[] = [], shape: number[] = [], pos: number[] = [], idx: number[] = []
    let seed = 7 + ring.cell
    const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647 }
    // tufts on a jittered grid, their ranks shuffled (a low rank survives the thinning: even cover)
    const ranks = Array.from({ length: ring.tufts }, (_, i) => (i + rnd()) / ring.tufts).sort(() => rnd() - 0.5)
    for (let t = 0; t < ring.tufts; t++) {
      // (scattered, not on a grid: rows of tufts showed as stripes across the far meadow)
      const gx = rnd(), gz = rnd()
      for (let b = 0; b < ring.blades; b++) {
        const ang = (b / ring.blades) * Math.PI * 2 + rnd() * 0.9, lean = rnd(), r = rnd()
        const base = pos.length / 3
        // a blade: a pair of vertices a segment, then the tip
        for (let s = 0; s < ring.segs; s++) {
          const tt = s / ring.segs
          for (const a of [-1, 1]) { pos.push(0, 0, 0); blade.push(gx, gz, ang, ranks[t]); shape.push(a, tt, lean, r) }
        }
        pos.push(0, 0, 0); blade.push(gx, gz, ang, ranks[t]); shape.push(0, 1, lean, r)
        for (let s = 0; s < ring.segs - 1; s++) {
          const a = base + s * 2
          idx.push(a, a + 1, a + 3, a, a + 3, a + 2)
        }
        const l = base + (ring.segs - 1) * 2
        idx.push(l, l + 1, l + 2)
      }
    }
    const mesh = new Mesh(device)
    mesh.setPositions(pos)
    mesh.setVertexStream(SEMANTIC_ATTR12, blade, 4)
    mesh.setVertexStream(SEMANTIC_ATTR13, shape, 4)
    mesh.setIndices(idx)
    mesh.update()
    return mesh
  }

  /** this frame's cells: each ring's in its annulus and in view, nearest first */
  update(vp: Float32Array, cam: { x: number; y: number; z: number }): void {
    const m = vp, pl = this.planes
    const row = (r: number, c: number) => m[c * 4 + r]
    let o = 0
    for (const [r, s] of [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]]) {
      pl[o] = row(3, 0) + s * row(r, 0); pl[o + 1] = row(3, 1) + s * row(r, 1)
      pl[o + 2] = row(3, 2) + s * row(r, 2); pl[o + 3] = row(3, 3) + s * row(r, 3); o += 4
    }
    const agl = cam.y - this.heightAt(cam.x, cam.z)
    this.count = 0
    for (const d of this.draws) {
      const { ring, inst: a } = d
      const C = ring.cell
      let n = 0
      if (agl < RANGE) {
        const cxC = Math.floor(cam.x / C), czC = Math.floor(cam.z / C), maxR = Math.ceil(ring.rout / C) + 1
        for (let rr = 0; rr <= maxR; rr++) {
          for (let j = czC - rr; j <= czC + rr; j++) {
            for (let i = cxC - rr; i <= cxC + rr; i++) {
              if (Math.max(Math.abs(i - cxC), Math.abs(j - czC)) !== rr) continue
              const x0 = i * C, z0 = j * C
              // the cell's nearest and farthest points from the camera against the annulus
              const dx = Math.max(x0 - cam.x, 0, cam.x - x0 - C), dz = Math.max(z0 - cam.z, 0, cam.z - z0 - C)
              const fx = Math.max(Math.abs(x0 - cam.x), Math.abs(x0 + C - cam.x)), fz = Math.max(Math.abs(z0 - cam.z), Math.abs(z0 + C - cam.z))
              if (dx * dx + dz * dz > ring.rout * ring.rout || fx * fx + fz * fz < ring.rin * ring.rin) continue
              const y = this.heightAt(x0 + C / 2, z0 + C / 2)
              let vis = true
              for (let q = 0; q < 24; q += 4) {
                const A = pl[q], B = pl[q + 1], Cc = pl[q + 2], D = pl[q + 3]
                if (A * (A > 0 ? x0 + C : x0) + B * (B > 0 ? y + 3 + C * 0.3 : y - 2 - C * 0.3) + Cc * (Cc > 0 ? z0 + C : z0) + D < 0) { vis = false; break }
              }
              if (!vis || n >= d.max) continue
              const k = n++ * 4
              a[k] = x0; a[k + 1] = z0; a[k + 2] = C; a[k + 3] = 0
            }
          }
        }
      }
      d.vb.setData(a.buffer as ArrayBuffer)
      d.mi.instancingCount = n
      this.count += n
    }
  }
}
