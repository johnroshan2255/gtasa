import {
  BUFFER_STATIC, BoundingBox, CULLFACE_BACK, GraphNode, INDEXFORMAT_UINT32, IndexBuffer,
  Mesh, MeshInstance, PRIMITIVE_TRIANGLES, SEMANTIC_NORMAL, SEMANTIC_POSITION, SEMANTIC_TEXCOORD0,
  SEMANTIC_TEXCOORD1, ShaderMaterial, TYPE_FLOAT32, Vec3, VertexBuffer, VertexFormat,
  type GraphicsDevice, type Layer,
} from 'playcanvas'
import { COMMON, LIGHT } from '../sandbox/shaders'

interface Tile { vOffset: number; vCount: number; iOffset: number; iCount: number; min: number[]; max: number[] }
export interface BuildingsInfo { stride: number; tiles: Tile[] }

const VS = /* glsl */ `
attribute vec3 vertex_position;
attribute vec3 vertex_normal;
attribute vec2 aUv;
attribute vec2 aKind;
uniform mat4 matrix_viewProjection;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec2 vUv;
varying vec2 vKind;
void main(void) {
  vWorld = vertex_position;
  vNormal = vertex_normal;
  vUv = aUv;
  vKind = aKind;
  gl_Position = matrix_viewProjection * vec4(vertex_position, 1.0);
}
`

/**
 * The buildings' surfaces (tools/la/la_buildings.py): stucco in LA's pale warm colours with windows by
 * storey, storefronts, metal siding, clay tile and shingle roofs, flat roofs of gravel and membrane.
 * Every pattern is a function of the wall's own (along, up) metres — windows line up with the storeys,
 * tiles run in courses down the slope — varied building by building by its tint; the fine grain comes
 * from the shared noise texture, warped so nothing repeats from one wall to the next.
 */
const FS = /* glsl */ `
${COMMON}
${LIGHT}
uniform sampler2D uGrit;
varying vec3 vWorld;
varying vec3 vNormal;
varying vec2 vUv;
varying vec2 vKind;

float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec3 srgb(vec3 c) { return pow(c / 255.0, vec3(2.2)); }

// LA's stucco: cream, sand, peach, pale pink, white, a pale sage now and then
vec3 stucco(float t) {
  vec3 a = srgb(vec3(232, 222, 198)), b = srgb(vec3(224, 204, 172)), c = srgb(vec3(234, 210, 190));
  vec3 d = srgb(vec3(240, 236, 228)), e = srgb(vec3(206, 212, 190)), f = srgb(vec3(228, 210, 186));
  float k = fract(t * 6.0);
  int i = int(floor(t * 6.0));
  vec3 p = i == 0 ? a : i == 1 ? b : i == 2 ? c : i == 3 ? d : i == 4 ? e : f;
  return p * (0.94 + 0.12 * k);
}

void main(void) {
  int kind = int(vKind.x + 0.5);
  float tint = vKind.y;
  vec3 n = normalize(vNormal);
  vec3 v = vWorld - uCamPos;
  float d = length(v);
  vec2 dp = vec2(length(dFdx(vUv)), length(dFdy(vUv)));
  float foot = max(dp.x, dp.y);
  float near = 1.0 - smoothstep(0.05, 0.3, foot);
  vec2 wq = vWorld.xz + 2.5 * vec2(sin(0.091 * vWorld.x + 0.067 * vWorld.z), sin(0.077 * vWorld.z - 0.113 * vWorld.x));
  vec4 gA = texture2D(uGrit, (wq + vWorld.yy * 0.61) / 2.3);
  vec4 gB = texture2D(uGrit, (wq + vWorld.yy * 0.37) / 9.0 + 0.3);
  vec3 alb;
  float gloss = 8.0, spec = 0.02, ao = 1.0;
  float u = vUv.x, y = vUv.y;
  // the ground's height under this wall is unknown here: storeys counted from each 3.3 m in world height
  if (kind == 0 || kind == 5 || kind == 4) {
    alb = kind == 4 ? mix(srgb(vec3(176, 178, 176)), srgb(vec3(150, 160, 168)), tint) : stucco(tint);
    alb *= 0.9 + 0.1 * gA.r + 0.06 * gB.a;
    // dirt washed down the walls from the sills and the roof line, darker at the foot
    alb *= 1.0 - 0.1 * smoothstep(0.6, 0.85, texture2D(uGrit, vec2(u / 1.7 + tint * 7.0, y / 14.0)).r);
    if (kind == 4) {
      float rib = abs(fract(u / 0.3) - 0.5);                     // corrugated siding
      alb *= 0.9 + 0.1 * smoothstep(0.1, 0.4, rib) * near + 0.05;
      spec = 0.05; gloss = 24.0;
    }
    float storey = 3.3;
    float fy = fract(y / storey), fl = floor(y / storey);
    float bay = kind == 5 ? 4.2 : mix(2.6, 3.6, fract(tint * 13.0));
    float fu = fract(u / bay), bu = floor(u / bay);
    // windows: one per bay and storey (some bays blank), a sill under each
    float hasW = step(0.28, hash2(vec2(bu, fl) + tint * 31.0));
    float wx = kind == 5 && fl < 0.5 ? 0.43 : 0.27, wy0 = kind == 5 && fl < 0.5 ? 0.06 : 0.3, wy1 = kind == 5 && fl < 0.5 ? 0.8 : 0.75;
    if (kind == 5 && fl < 0.5) hasW = 1.0;
    float win = hasW * step(abs(fu - 0.5), wx) * step(wy0, fy) * step(fy, wy1);
    if (kind == 4) win *= step(0.75, hash2(vec2(bu, 3.0)));     // (siding: a window here and there)
    if (win > 0.5 && foot < 1.2) {
      // glass: the sky's colour from above, dark inside, a frame round it
      float fr = min(min(fu - (0.5 - wx), (0.5 + wx) - fu) * bay, min(fy - wy0, wy1 - fy) * storey);
      vec3 glass = mix(srgb(vec3(44, 52, 60)), srgb(vec3(120, 140, 156)), 0.35 + 0.4 * gB.r);
      alb = mix(srgb(vec3(222, 220, 214)), glass, smoothstep(0.04, 0.07, fr));
      spec = 0.25; gloss = 60.0;
      ao *= 0.95;
    } else if (foot < 1.2) {
      float sill = hasW * step(abs(fu - 0.5), wx + 0.05) * step(abs(fy - (wy0 - 0.03)), 0.03);
      alb *= 1.0 - 0.18 * sill;
    }
  } else if (kind == 1) {
    // flat roofs: pale membrane or gravel, patched, AC units' stains
    vec3 base = mix(srgb(vec3(196, 194, 188)), srgb(vec3(150, 148, 144)), step(0.55, tint));
    alb = base * (0.86 + 0.14 * gA.r + 0.1 * gB.a);
    alb *= 1.0 - 0.15 * smoothstep(0.62, 0.8, texture2D(uGrit, wq / 17.0 + tint).a);
    spec = 0.03;
  } else if (kind == 2) {
    // clay tile: courses down the slope, each tile a barrel (light on top, dark in the channels)
    float c = fract(u / 0.24), r = fract(y / 0.32);
    float barrel = 0.75 + 0.25 * sin(c * 6.2831853);
    vec3 base = mix(srgb(vec3(178, 92, 58)), srgb(vec3(196, 120, 76)), fract(tint * 7.0));
    alb = base * mix(1.0, barrel * (0.92 + 0.08 * smoothstep(0.0, 0.15, r)), near) * (0.88 + 0.16 * gA.r);
    alb *= 1.0 - 0.14 * smoothstep(0.6, 0.85, gB.a);                                  // weathered, sun-bleached
    gloss = 12.0; spec = 0.03;
  } else if (kind == 3) {
    // asphalt shingles: rows staggered, grey to brown
    float r = floor(y / 0.25);
    float c = fract(u / 0.9 + 0.5 * mod(r, 2.0));
    vec3 base = mix(srgb(vec3(92, 90, 88)), srgb(vec3(112, 96, 82)), fract(tint * 5.0));
    float edge = smoothstep(0.0, 0.04, fract(y / 0.25)) * smoothstep(0.0, 0.02, min(c, 1.0 - c) * 0.9);
    alb = base * (0.8 + 0.25 * hash2(vec2(floor(u / 0.9 + 0.5 * mod(r, 2.0)), r))) * mix(1.0, 0.75 + 0.25 * edge, near) * (0.9 + 0.12 * gA.r);
  } else {
    alb = stucco(tint) * 0.92;                                                       // parapet caps
  }
  if (n.y < -0.5) { alb = stucco(tint) * 0.8; ao *= 0.55; }                          // soffits under the eaves
  float tl = treeLit(vWorld);
  vec3 col = shade(vWorld, alb, n, ao * mix(0.85, 1.0, tl), tl, gloss, spec);
  gl_FragColor = vec4(finishL(applyAir(col, vWorld)), 1.0);
}
`

/** The buildings in 256 m tiles, one mesh each, one material; tiles past the fog aren't drawn. */
export class Buildings {
  readonly material: ShaderMaterial
  private readonly mis: MeshInstance[] = []
  private readonly centres: Float32Array
  private readonly radii: Float32Array
  visible = 0

  constructor(device: GraphicsDevice, layer: Layer, info: BuildingsInfo, blob: ArrayBuffer) {
    this.material = new ShaderMaterial({
      uniqueName: 'la-buildings', vertexGLSL: VS, fragmentGLSL: FS,
      attributes: { vertex_position: SEMANTIC_POSITION, vertex_normal: SEMANTIC_NORMAL, aUv: SEMANTIC_TEXCOORD0, aKind: SEMANTIC_TEXCOORD1 },
    })
    this.material.cull = CULLFACE_BACK
    this.material.update()
    const fmt = new VertexFormat(device, [
      { semantic: SEMANTIC_POSITION, components: 3, type: TYPE_FLOAT32 },
      { semantic: SEMANTIC_NORMAL, components: 3, type: TYPE_FLOAT32 },
      { semantic: SEMANTIC_TEXCOORD0, components: 2, type: TYPE_FLOAT32 },
      { semantic: SEMANTIC_TEXCOORD1, components: 2, type: TYPE_FLOAT32 },
    ])
    if (fmt.size !== info.stride * 4) throw new Error(`buildings: vertex stride ${fmt.size} != ${info.stride * 4}`)
    const node = new GraphNode('buildings')
    this.centres = new Float32Array(info.tiles.length * 3)
    this.radii = new Float32Array(info.tiles.length)
    info.tiles.forEach((t, i) => {
      const vb = new VertexBuffer(device, fmt, t.vCount, { usage: BUFFER_STATIC, data: blob.slice(t.vOffset, t.vOffset + t.vCount * info.stride * 4) })
      const ib = new IndexBuffer(device, INDEXFORMAT_UINT32, t.iCount, BUFFER_STATIC, blob.slice(t.iOffset, t.iOffset + t.iCount * 4))
      const mesh = new Mesh(device)
      mesh.vertexBuffer = vb
      mesh.indexBuffer[0] = ib
      mesh.primitive[0] = { type: PRIMITIVE_TRIANGLES, base: 0, baseVertex: 0, count: t.iCount, indexed: true }
      const c = new Vec3((t.min[0] + t.max[0]) / 2, (t.min[1] + t.max[1]) / 2, (t.min[2] + t.max[2]) / 2)
      const he = new Vec3((t.max[0] - t.min[0]) / 2, (t.max[1] - t.min[1]) / 2, (t.max[2] - t.min[2]) / 2)
      mesh.aabb = new BoundingBox(c, he)
      this.mis.push(new MeshInstance(mesh, this.material, node))
      this.centres.set([c.x, c.y, c.z], i * 3)
      this.radii[i] = he.length()
    })
    layer.addMeshInstances(this.mis)
  }

  update(cam: Vec3, fogEnd: number): void {
    let n = 0
    for (let i = 0; i < this.mis.length; i++) {
      const dx = this.centres[i * 3] - cam.x, dy = this.centres[i * 3 + 1] - cam.y, dz = this.centres[i * 3 + 2] - cam.z
      const d = Math.max(Math.sqrt(dx * dx + dy * dy + dz * dz) - this.radii[i], 0)
      const mi = this.mis[i]
      mi.visible = d < fogEnd
      mi.drawOrder = d
      if (mi.visible) n++
    }
    this.visible = n
  }
}
