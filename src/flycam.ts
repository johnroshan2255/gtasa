import { Entity, Vec3, math } from 'playcanvas'

export const SPEEDS = [
  { name: 'walk', v: 4 }, { name: 'run', v: 12 }, { name: 'drive', v: 40 }, { name: 'fly', v: 220 },
]

/**
 * A free-flying camera, for a mouse and keyboard and for touch:
 *  - desktop: drag to look · WASD / arrows to move · Q / E down / up · shift ×5 · wheel sets speed;
 *  - touch (Touch.ts drives it): a joystick to move (analogue), drag anywhere else to look,
 *    hold ▲ / ▼ to rise / sink, the speed button cycles walk / run / drive / fly.
 * Never below the ground (eye height 1.7 m).
 */
export class FlyCam {
  yaw: number
  pitch: number
  speed = SPEEDS[2].v
  /** the joystick: x right, y forward, each −1 … 1 */
  readonly stick = { x: 0, y: 0 }
  /** −1 sinking, 0, 1 rising (touch buttons) */
  vertical = 0
  private readonly keys = new Set<string>()
  private readonly looking = new Map<number, { x: number; y: number }>()
  private readonly fwd = new Vec3()
  private readonly right = new Vec3()
  private readonly move = new Vec3()
  private readonly pos = new Vec3()
  onSpeed: (v: number) => void = () => {}

  constructor(readonly entity: Entity, canvas: HTMLCanvasElement, yaw: number, pitch: number) {
    this.yaw = yaw
    this.pitch = pitch
    // look: any pointer dragged on the canvas (a mouse, or each finger not on a control)
    canvas.addEventListener('pointerdown', (e) => {
      this.looking.set(e.pointerId, { x: e.clientX, y: e.clientY })
      canvas.setPointerCapture(e.pointerId)
    })
    const end = (e: PointerEvent) => { this.looking.delete(e.pointerId) }
    canvas.addEventListener('pointerup', end)
    canvas.addEventListener('pointercancel', end)
    canvas.addEventListener('pointermove', (e) => {
      const last = this.looking.get(e.pointerId)
      if (!last) return
      const k = e.pointerType === 'touch' ? 0.22 : 0.15
      this.look((e.clientX - last.x) * k, (e.clientY - last.y) * k)
      last.x = e.clientX; last.y = e.clientY
    })
    canvas.addEventListener('wheel', (e) => {
      this.setSpeed(this.speed * (e.deltaY > 0 ? 0.85 : 1.18))
      e.preventDefault()
    }, { passive: false })
    window.addEventListener('keydown', (e) => {
      if ((e.target as HTMLElement)?.tagName === 'INPUT') return
      this.keys.add(e.code)
    })
    window.addEventListener('keyup', (e) => this.keys.delete(e.code))
    window.addEventListener('blur', () => { this.keys.clear(); this.looking.clear(); this.stick.x = this.stick.y = 0; this.vertical = 0 })
  }

  look(dx: number, dy: number): void {
    this.yaw -= dx
    this.pitch = math.clamp(this.pitch - dy, -89, 89)
  }

  setSpeed(v: number): void {
    this.speed = math.clamp(v, 1, 2000)
    this.onSpeed(this.speed)
  }

  update(dt: number, groundAt: (x: number, z: number) => number): void {
    const k = this.keys
    this.entity.setLocalEulerAngles(this.pitch, this.yaw, 0)
    this.fwd.copy(this.entity.forward)
    this.right.copy(this.entity.right)
    this.move.set(0, 0, 0)
    let f = this.stick.y, r = this.stick.x, u = this.vertical
    if (k.has('KeyW') || k.has('ArrowUp')) f += 1
    if (k.has('KeyS') || k.has('ArrowDown')) f -= 1
    if (k.has('KeyD') || k.has('ArrowRight')) r += 1
    if (k.has('KeyA') || k.has('ArrowLeft')) r -= 1
    if (k.has('KeyE') || k.has('Space')) u += 1
    if (k.has('KeyQ') || k.has('KeyC')) u -= 1
    this.move.x = this.fwd.x * f + this.right.x * r
    this.move.y = this.fwd.y * f + this.right.y * r + u
    this.move.z = this.fwd.z * f + this.right.z * r
    const p = this.pos.copy(this.entity.getPosition())
    const len = this.move.length()
    if (len > 1e-3) {
      const fast = k.has('ShiftLeft') || k.has('ShiftRight') ? 5 : 1
      // analogue: a half-pushed stick moves at half speed; never faster than full
      this.move.mulScalar((this.speed * fast * dt) / Math.max(len, 1))
      p.add(this.move)
    }
    p.y = Math.max(p.y, groundAt(p.x, p.z) + 1.7)          // never under the ground
    this.entity.setPosition(p)
  }
}
