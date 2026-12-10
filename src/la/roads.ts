import {
  BUFFER_STATIC, BoundingBox, CULLFACE_NONE, GraphNode, INDEXFORMAT_UINT32, IndexBuffer,
  Mesh, MeshInstance, PRIMITIVE_TRIANGLES, SEMANTIC_POSITION, SEMANTIC_TEXCOORD0, SEMANTIC_TEXCOORD1,
  SEMANTIC_TEXCOORD2, ShaderMaterial, TYPE_FLOAT32, Vec3, VertexBuffer, VertexFormat,
  type GraphicsDevice, type Layer,
} from 'playcanvas'
import { ROAD_FS, ROAD_VS } from './roadShaders'

interface Tile { vOffset: number; vCount: number; iOffset: number; iCount: number; min: number[]; max: number[] }
export interface RoadsInfo { stride: number; tiles: Tile[] }

/**
 * THE LA MAP'S PAVED ROADS (tools/la/la_roads.py): asphalt, junctions, kerbs, sidewalks — real geometry
 * in 256 m tiles, one mesh each, one material for all.
 *
 *  - FRUSTUM: PlayCanvas culls each tile by its box;
 *  - THE FOG: a tile wholly past the fog's end isn't drawn at all;
 *  - NEAREST FIRST: the tiles in view are drawn by distance, before the terrain (drawOrder) —
 *    the ground under them fails the depth test early;
 *  - the shader's costly part (parallax, its self-shadow) runs only within ~40 m (ROAD_FS).
 */
export class Roads {
  readonly material: ShaderMaterial
  private readonly mis: MeshInstance[] = []
  private readonly centres: Float32Array
  private readonly radii: Float32Array
  visible = 0

  constructor(device: GraphicsDevice, layer: Layer, info: RoadsInfo, blob: ArrayBuffer) {
    this.material = new ShaderMaterial({
      uniqueName: 'la-roads',
      vertexGLSL: ROAD_VS,
      fragmentGLSL: ROAD_FS,
      attributes: {
        vertex_position: SEMANTIC_POSITION, aUv: SEMANTIC_TEXCOORD0,
        aAttr: SEMANTIC_TEXCOORD1, aDir: SEMANTIC_TEXCOORD2,
      },
    })
    // the kerbs' faces are built both ways round (seen from the road and from the walk)
    this.material.cull = CULLFACE_NONE
    // a hair toward the eye: the far terrain's coarser patches never show through
    this.material.depthBias = -1
    this.material.slopeDepthBias = -1
    this.material.update()

    const fmt = new VertexFormat(device, [
      { semantic: SEMANTIC_POSITION, components: 3, type: TYPE_FLOAT32 },
      { semantic: SEMANTIC_TEXCOORD0, components: 2, type: TYPE_FLOAT32 },
      { semantic: SEMANTIC_TEXCOORD1, components: 4, type: TYPE_FLOAT32 },
      { semantic: SEMANTIC_TEXCOORD2, components: 2, type: TYPE_FLOAT32 },
    ])
    if (fmt.size !== info.stride * 4) throw new Error(`roads: vertex stride ${fmt.size} != ${info.stride * 4}`)
    const node = new GraphNode('roads')
    this.centres = new Float32Array(info.tiles.length * 3)
    this.radii = new Float32Array(info.tiles.length)
    info.tiles.forEach((t, i) => {
      const vb = new VertexBuffer(device, fmt, t.vCount, {
        usage: BUFFER_STATIC, data: blob.slice(t.vOffset, t.vOffset + t.vCount * info.stride * 4),
      })
      const ib = new IndexBuffer(device, INDEXFORMAT_UINT32, t.iCount, BUFFER_STATIC,
        blob.slice(t.iOffset, t.iOffset + t.iCount * 4))
      const mesh = new Mesh(device)
      mesh.vertexBuffer = vb
      mesh.indexBuffer[0] = ib
      mesh.primitive[0] = { type: PRIMITIVE_TRIANGLES, base: 0, baseVertex: 0, count: t.iCount, indexed: true }
      const c = new Vec3((t.min[0] + t.max[0]) / 2, (t.min[1] + t.max[1]) / 2, (t.min[2] + t.max[2]) / 2)
      const he = new Vec3((t.max[0] - t.min[0]) / 2, (t.max[1] - t.min[1]) / 2, (t.max[2] - t.min[2]) / 2)
      mesh.aabb = new BoundingBox(c, he)
      const mi = new MeshInstance(mesh, this.material, node)
      this.mis.push(mi)
      this.centres.set([c.x, c.y, c.z], i * 3)
      this.radii[i] = he.length()
    })
    layer.addMeshInstances(this.mis)
  }

  /** per frame: drop the tiles past the fog, order the rest nearest first (no allocation) */
  update(cam: Vec3, fogEnd: number): void {
    let n = 0
    for (let i = 0; i < this.mis.length; i++) {
      const dx = this.centres[i * 3] - cam.x, dy = this.centres[i * 3 + 1] - cam.y, dz = this.centres[i * 3 + 2] - cam.z
      const d = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - this.radii[i], 0)
      const mi = this.mis[i]
      mi.visible = d < fogEnd
      mi.drawOrder = d              // (the layer sorts opaque draws by drawOrder: nearest first)
      if (mi.visible) n++
    }
    this.visible = n
  }
}
