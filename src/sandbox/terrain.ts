import {
  BUFFER_DYNAMIC, CULLFACE_BACK, Entity, GraphicsDevice, Mat4, Mesh, MeshInstance,
  SEMANTIC_ATTR12, SEMANTIC_POSITION, ShaderMaterial, TYPE_FLOAT32, Texture, VertexBuffer,
  VertexFormat, type CameraComponent, type Layer,
} from 'playcanvas'
import { TERRAIN_FS, TERRAIN_VS } from './shaders'

export interface TerrainInfo {
  width: number
  height: number
  offset_m: number
  min_m: number
  max_m: number
  sa_world_x_west: number
  sa_world_y_north: number
  horizon: { lo_deg: number; hi_deg: number }
}

/** Per-tier knobs: the patch's quads per side and the first level's range (metres). */
export interface TerrainQuality { gridN: number; near: number }

const LEAF = 32          // metres: the finest node, 1 m cells with a 32-quad patch
const MAX_NODES = 2048
const PLANE_ROWS = [[0, 1], [0, -1], [1, 1], [1, -1], [2, 1], [2, -1]] as const

/**
 * THE GROUND: continuous distance-dependent LOD (CDLOD, Strugar 2010), as overhill draws its
 * world — one small patch mesh instanced once per selected quadtree node, heights read in the
 * vertex shader from a float texture, every vertex geomorphed so levels meet without cracks
 * or pops. The whole map is ONE draw call.
 *
 * Culling and ordering, per frame on the CPU (~0.05 ms):
 *  - FRUSTUM: each node is tested as a box (its min/max height from a pyramid built at load)
 *    against the camera's six planes; a node outside skips its whole subtree;
 *  - LOD: a node splits only while the camera is within its children's range (3D distance,
 *    so flying high coarsens everything); far ground costs few triangles;
 *  - FRONT TO BACK: the picked nodes are sorted by distance before upload, so the nearest
 *    ground fills the depth buffer first and hidden ground fails the early depth test;
 *  - nothing allocated per frame (no garbage collection stalls).
 */
export class Terrain {
  readonly entity: Entity
  readonly material: ShaderMaterial
  private readonly mi: MeshInstance
  private readonly vb: VertexBuffer
  private readonly inst = new Float32Array(MAX_NODES * 4)
  private readonly picked = new Float32Array(MAX_NODES * 5)
  private readonly order = new Int32Array(MAX_NODES)
  private readonly minH: Float32Array[] = []
  private readonly maxH: Float32Array[] = []
  private readonly levels: number
  private readonly origin: number
  private readonly x0: number
  private readonly z0: number
  private readonly x1: number
  private readonly z1: number
  private readonly planes = new Float32Array(24)
  private readonly vp = new Mat4()
  private count = 0
  private cx = 0
  private cy = 0
  private cz = 0
  private agl2 = 0
  private near: number
  culled = 0
  /** nodes wholly past this (m, across the ground) are not drawn: the fog has them */
  maxDist = Infinity

  constructor(
    device: GraphicsDevice,
    layer: Layer,
    readonly info: TerrainInfo,
    readonly heights: Float32Array,
    tex: { height: Texture; albedo: Texture; surface: Texture; horA: Texture; horB: Texture },
    q: TerrainQuality,
  ) {
    const W = info.width, H = info.height
    this.near = q.near
    this.x0 = -(W - 1) / 2
    this.z0 = -(H - 1) / 2
    this.x1 = this.x0 + W - 1
    this.z1 = this.z0 + H - 1
    // the quadtree's root: the smallest power-of-two square of leaves round the map
    let size = LEAF, levels = 0
    while (size < Math.max(W, H)) { size *= 2; levels++ }
    this.levels = levels
    this.origin = -size / 2
    this.buildPyramid()

    // the patch: (N+1)² vertices, two triangles a quad, diagonals alternating (no grain)
    const N = q.gridN
    const pos = new Float32Array((N + 1) * (N + 1) * 3)
    for (let j = 0, k = 0; j <= N; j++) for (let i = 0; i <= N; i++, k += 3) { pos[k] = i; pos[k + 2] = j }
    const idx = new Uint16Array(N * N * 6)
    for (let j = 0, k = 0; j < N; j++) {
      for (let i = 0; i < N; i++, k += 6) {
        const a = j * (N + 1) + i, b = a + 1, c = a + N + 1, d = c + 1
        if ((i + j) & 1) { idx.set([a, c, d, a, d, b], k) } else { idx.set([a, c, b, b, c, d], k) }
      }
    }
    const mesh = new Mesh(device)
    mesh.setPositions(pos)
    mesh.setIndices(idx)
    mesh.update()

    this.material = new ShaderMaterial({
      uniqueName: 'terrain',
      vertexGLSL: TERRAIN_VS,
      fragmentGLSL: TERRAIN_FS,
      attributes: { vertex_position: SEMANTIC_POSITION, aNode: SEMANTIC_ATTR12 },
    })
    this.material.cull = CULLFACE_BACK
    const m = this.material
    m.setParameter('uHeight', tex.height)
    m.setParameter('uAlbedo', tex.albedo)
    m.setParameter('uSurface', tex.surface)
    m.setParameter('uHorA', tex.horA)
    m.setParameter('uHorB', tex.horB)
    m.setParameter('uGrid', [W, H, this.x0, this.z0])
    m.setParameter('uHorRange', [info.horizon.lo_deg, info.horizon.hi_deg])
    m.update()

    const fmt = new VertexFormat(device, [{ semantic: SEMANTIC_ATTR12, components: 4, type: TYPE_FLOAT32 }])
    this.vb = new VertexBuffer(device, fmt, MAX_NODES, { usage: BUFFER_DYNAMIC })
    this.entity = new Entity('terrain')
    this.mi = new MeshInstance(mesh, this.material, this.entity)
    this.mi.setInstancing(this.vb)
    this.mi.cull = false          // culled per node below, not as one box
    this.mi.instancingCount = 0
    this.mi.drawOrder = 1e9       // after the roads: the ground under them fails the depth test
    layer.addMeshInstances([this.mi])
    this.lodUniform(q.gridN)
  }

  private gridN = 32
  private lodUniform(n: number): void {
    this.gridN = n
    this.material.setParameter('uLod', [this.near, n, this.agl2, this.origin])
  }

  /** Height of the ground at (x, z), bilinear — the camera keeps above it. */
  heightAt(x: number, z: number): number {
    const W = this.info.width, H = this.info.height
    const gx = Math.min(Math.max(x - this.x0, 0), W - 1.001)
    const gz = Math.min(Math.max(z - this.z0, 0), H - 1.001)
    const i = Math.floor(gx), j = Math.floor(gz), tx = gx - i, tz = gz - j
    const h = this.heights, k = j * W + i
    return (h[k] * (1 - tx) + h[k + 1] * tx) * (1 - tz) + (h[k + W] * (1 - tx) + h[k + W + 1] * tx) * tz
  }

  /** min / max height of every node at every level: leaves from the grid, then upward. */
  private buildPyramid(): void {
    const W = this.info.width, H = this.info.height, n0 = 2 ** this.levels
    const mn = new Float32Array(n0 * n0).fill(Infinity), mx = new Float32Array(n0 * n0).fill(-Infinity)
    for (let z = 0; z < H; z++) {
      const nz = Math.floor((z + this.z0 - this.origin) / LEAF)
      for (let x = 0; x < W; x++) {
        const nx = Math.floor((x + this.x0 - this.origin) / LEAF), k = nz * n0 + nx, h = this.heights[z * W + x]
        if (h < mn[k]) mn[k] = h
        if (h > mx[k]) mx[k] = h
        // a sample on a leaf's edge belongs to both sides
        if (x > 0 && (x + this.x0 - this.origin) % LEAF === 0) {
          const k2 = k - 1
          if (h < mn[k2]) mn[k2] = h
          if (h > mx[k2]) mx[k2] = h
        }
        if (z > 0 && (z + this.z0 - this.origin) % LEAF === 0) {
          const k2 = k - n0
          if (h < mn[k2]) mn[k2] = h
          if (h > mx[k2]) mx[k2] = h
        }
      }
    }
    this.minH.push(mn); this.maxH.push(mx)
    for (let l = 1, n = n0 / 2; l <= this.levels; l++, n /= 2) {
      const pm = this.minH[l - 1], pM = this.maxH[l - 1], cm = new Float32Array(n * n), cM = new Float32Array(n * n)
      for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
        const a = (2 * j) * 2 * n + 2 * i, b = a + 2 * n
        cm[j * n + i] = Math.min(pm[a], pm[a + 1], pm[b], pm[b + 1])
        cM[j * n + i] = Math.max(pM[a], pM[a + 1], pM[b], pM[b + 1])
      }
      this.minH.push(cm); this.maxH.push(cM)
    }
  }

  /** Pick this frame's nodes for the camera and upload them nearest first. */
  update(camera: CameraComponent): void {
    const p = camera.entity.getPosition()
    this.cx = p.x; this.cy = p.y; this.cz = p.z
    const agl = Math.max(0, p.y - this.heightAt(p.x, p.z))
    this.agl2 = agl * agl
    this.vp.mul2(camera.projectionMatrix, camera.viewMatrix)
    this.frustumPlanes()
    this.count = 0
    this.culled = 0
    this.select(0, 0, this.levels)

    // nearest first (insertion sort: a few hundred nodes, already near-sorted, no allocation)
    const P = this.picked, ord = this.order, n = this.count
    for (let i = 0; i < n; i++) ord[i] = i
    for (let i = 1; i < n; i++) {
      const u = ord[i], key = P[u * 5 + 4]
      let j = i - 1
      while (j >= 0 && P[ord[j] * 5 + 4] > key) { ord[j + 1] = ord[j]; j-- }
      ord[j + 1] = u
    }
    const a = this.inst
    for (let i = 0; i < n; i++) {
      const o = ord[i] * 5
      a[i * 4] = P[o]; a[i * 4 + 1] = P[o + 1]; a[i * 4 + 2] = P[o + 2]; a[i * 4 + 3] = P[o + 3]
    }
    this.vb.setData(a)
    this.mi.instancingCount = n
    this.material.setParameter('uLod', [this.near, this.gridN, this.agl2, this.origin])
    this.material.setParameter('uCamPos', [p.x, p.y, p.z])
  }

  get nodes(): number { return this.count }

  private select(i: number, j: number, level: number): void {
    const size = LEAF * 2 ** level
    const x0 = this.origin + i * size, z0 = this.origin + j * size
    if (x0 > this.x1 || z0 > this.z1 || x0 + size < this.x0 || z0 + size < this.z0) return   // off the map
    const n = 2 ** (this.levels - level), k = j * n + i
    const y0 = this.minH[level][k] - 1, y1 = this.maxH[level][k] + 1
    if (!this.boxVisible(x0, y0, z0, x0 + size, y1, z0 + size)) { this.culled++; return }
    const dx = Math.max(x0 - this.cx, 0, this.cx - x0 - size), dz = Math.max(z0 - this.cz, 0, this.cz - z0 - size)
    const d = Math.sqrt(dx * dx + dz * dz + this.agl2)
    if (dx * dx + dz * dz > this.maxDist * this.maxDist) { this.culled++; return }   // (in the fog)
    if (level > 0 && d < this.near * 2 ** (level - 1)) {
      this.select(2 * i, 2 * j, level - 1); this.select(2 * i + 1, 2 * j, level - 1)
      this.select(2 * i, 2 * j + 1, level - 1); this.select(2 * i + 1, 2 * j + 1, level - 1)
      return
    }
    if (this.count >= MAX_NODES) return
    const o = this.count++ * 5, P = this.picked
    P[o] = x0; P[o + 1] = z0; P[o + 2] = size; P[o + 3] = level; P[o + 4] = d
  }

  /** The six planes of the view frustum from the view-projection matrix (Gribb–Hartmann). */
  private frustumPlanes(): void {
    const m = this.vp.data, pl = this.planes
    // m is column-major: row r, column c = m[c * 4 + r]
    const row = (r: number, c: number) => m[c * 4 + r]
    let o = 0
    for (const [r, s] of PLANE_ROWS) {
      pl[o] = row(3, 0) + s * row(r, 0)
      pl[o + 1] = row(3, 1) + s * row(r, 1)
      pl[o + 2] = row(3, 2) + s * row(r, 2)
      pl[o + 3] = row(3, 3) + s * row(r, 3)
      o += 4
    }
  }

  private boxVisible(x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): boolean {
    const pl = this.planes
    for (let o = 0; o < 24; o += 4) {
      const a = pl[o], b = pl[o + 1], c = pl[o + 2], d = pl[o + 3]
      // the box corner furthest along the plane's normal
      if (a * (a > 0 ? x1 : x0) + b * (b > 0 ? y1 : y0) + c * (c > 0 ? z1 : z0) + d < 0) return false
    }
    return true
  }
}
