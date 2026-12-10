import {
  ADDRESS_CLAMP_TO_EDGE, ADDRESS_REPEAT, FILTER_LINEAR, FUNC_LESSEQUAL, GraphNode, GraphicsDevice, Mat4,
  Mesh, MeshInstance, PIXELFORMAT_RGBA16F, SEMANTIC_POSITION, ShaderMaterial, Texture,
  type CameraComponent, type Layer,
} from 'playcanvas'
import type { AtmosRequest, AtmosResult } from '../atmosphere.worker'
import AtmosWorker from '../atmosphere.worker?worker'
import { type Sky } from '../celestial'
import { SKY_FS, SKY_VS } from './shaders'

const LUT_W = 128, LUT_H = 72

/**
 * The sky: the atmosphere table (from the worker), the dome that draws it with the sun,
 * the moon and the stars, and the light the land gets from it all.
 *
 * The dome is one screen-covering triangle on the far plane in the Skybox layer, drawn
 * AFTER the opaque terrain with a less-or-equal depth test: it shades only the pixels the
 * ground left open.
 */
export class SkySystem {
  readonly lut: Texture
  readonly material: ShaderMaterial
  private readonly worker: Worker
  private busy = false
  private pending: AtmosRequest | null = null
  private nextId = 1
  /** the latest light values, applied to every material each frame */
  sunT = [1, 1, 1]
  moonT = [1, 1, 1]
  skyIrr = [0.2, 0.25, 0.3]
  horizon = [0.1, 0.12, 0.15]
  lutScale = 1
  ready = false
  private readonly inv = new Mat4()
  private readonly vp = new Mat4()

  constructor(device: GraphicsDevice, layer: Layer) {
    this.lut = new Texture(device, {
      name: 'sky-lut', width: LUT_W, height: LUT_H, format: PIXELFORMAT_RGBA16F, mipmaps: false,
      minFilter: FILTER_LINEAR, magFilter: FILTER_LINEAR,
      addressU: ADDRESS_REPEAT, addressV: ADDRESS_CLAMP_TO_EDGE,
    })
    this.material = new ShaderMaterial({
      uniqueName: 'sky', vertexGLSL: SKY_VS, fragmentGLSL: SKY_FS,
      attributes: { vertex_position: SEMANTIC_POSITION },
    })
    this.material.depthWrite = false
    this.material.depthFunc = FUNC_LESSEQUAL
    this.material.setParameter('uSkyLut', this.lut)
    this.material.update()
    const mesh = new Mesh(device)
    mesh.setPositions([-1, -1, 0, 3, -1, 0, -1, 3, 0])
    mesh.setIndices([0, 1, 2])
    mesh.update()
    const mi = new MeshInstance(mesh, this.material, new GraphNode('sky'))
    mi.cull = false
    layer.addMeshInstances([mi])

    this.worker = new AtmosWorker()
    this.worker.onmessage = (ev: MessageEvent<AtmosResult>) => {
      const r = ev.data
      const dst = this.lut.lock() as Uint16Array
      dst.set(r.lut)
      this.lut.unlock()
      this.lutScale = r.scale
      this.sunT = r.sunT; this.moonT = r.moonT; this.skyIrr = r.skyIrr; this.horizon = r.horizon
      this.ready = true
      this.busy = false
      if (this.pending) { this.post(this.pending); this.pending = null }
    }
  }

  /** Ask for the atmosphere at this sky; the newest request wins, one in flight at a time. */
  request(sky: Sky): void {
    const req: AtmosRequest = { id: this.nextId++, sun: sky.sun, moon: sky.moon, moonLit: sky.moonLit, w: LUT_W, h: LUT_H }
    if (this.busy) this.pending = req
    else this.post(req)
  }
  private post(req: AtmosRequest): void {
    this.busy = true
    this.worker.postMessage(req)
  }

  /** Per frame: the camera's inverse view-projection for the dome's view rays. */
  update(camera: CameraComponent, sky: Sky, time: number): void {
    this.vp.mul2(camera.projectionMatrix, camera.viewMatrix)
    this.inv.copy(this.vp).invert()
    const m = this.material, p = camera.entity.getPosition(), r = sky.starRot
    m.setParameter('uInvViewProj', this.inv.data)
    m.setParameter('uCamPos', [p.x, p.y, p.z])
    m.setParameter('uSunDir', sky.sun)
    m.setParameter('uSunT', this.sunT)
    m.setParameter('uMoonDir', sky.moon)
    m.setParameter('uMoonT', this.moonT)
    m.setParameter('uStarRow0', [r[0], r[1], r[2]])
    m.setParameter('uStarRow1', [r[3], r[4], r[5]])
    m.setParameter('uStarRow2', [r[6], r[7], r[8]])
    m.setParameter('uTime', time)
  }
}
