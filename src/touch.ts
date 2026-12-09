import { SPEEDS, type FlyCam } from './flycam'

/** a touch screen (or a pen): the on-screen controls are shown */
export const IS_TOUCH = typeof window !== 'undefined' &&
  (window.matchMedia('(pointer: coarse)').matches || navigator.maxTouchPoints > 0)

/**
 * THE TOUCH CONTROLS: a joystick bottom-left (move — analogue), ▲ / ▼ bottom-right (hold to rise
 * / sink), the speed button (walk · run · drive · fly); a finger anywhere else on the screen looks
 * (FlyCam). Each control keeps its own finger, so you can move, look and climb at once.
 * Shown on touch screens; `?touch=1` shows them anywhere.
 */
export function mountTouchControls(fly: FlyCam): void {
  const root = document.createElement('div')
  root.id = 'touch'
  root.innerHTML = `
    <div class="stick"><div class="knob"></div></div>
    <div class="side">
      <button class="speed" type="button">drive</button>
      <button class="up" type="button" aria-label="rise">▲</button>
      <button class="down" type="button" aria-label="sink">▼</button>
    </div>`
  document.body.appendChild(root)
  document.body.classList.add('touch')

  // ---- the joystick
  const stick = root.querySelector<HTMLDivElement>('.stick')!
  const knob = root.querySelector<HTMLDivElement>('.knob')!
  let sid = -1, cx = 0, cy = 0
  const R = () => stick.clientWidth * 0.42
  const setKnob = (x: number, y: number) => { knob.style.transform = `translate(${x}px, ${y}px)` }
  stick.addEventListener('pointerdown', (e) => {
    if (sid !== -1) return
    sid = e.pointerId
    stick.setPointerCapture(e.pointerId)
    const r = stick.getBoundingClientRect()
    cx = r.left + r.width / 2; cy = r.top + r.height / 2
    moveStick(e)
    e.preventDefault()
  })
  const moveStick = (e: PointerEvent) => {
    if (e.pointerId !== sid) return
    let dx = e.clientX - cx, dy = e.clientY - cy
    const rad = R(), l = Math.hypot(dx, dy)
    if (l > rad) { dx *= rad / l; dy *= rad / l }
    setKnob(dx, dy)
    // a small dead zone, then a curve: fine control near the middle
    const ax = dx / rad, ay = -dy / rad
    const m = Math.hypot(ax, ay), k = m < 0.12 ? 0 : ((m - 0.12) / 0.88) ** 1.4 / m
    fly.stick.x = ax * k
    fly.stick.y = ay * k
  }
  const endStick = (e: PointerEvent) => {
    if (e.pointerId !== sid) return
    sid = -1
    fly.stick.x = fly.stick.y = 0
    setKnob(0, 0)
  }
  stick.addEventListener('pointermove', moveStick)
  stick.addEventListener('pointerup', endStick)
  stick.addEventListener('pointercancel', endStick)

  // ---- rise / sink: held
  const hold = (el: HTMLElement, v: number) => {
    const on = (e: PointerEvent) => { el.setPointerCapture(e.pointerId); fly.vertical = v; el.classList.add('on'); e.preventDefault() }
    const off = () => { if (fly.vertical === v) fly.vertical = 0; el.classList.remove('on') }
    el.addEventListener('pointerdown', on)
    el.addEventListener('pointerup', off)
    el.addEventListener('pointercancel', off)
    el.addEventListener('contextmenu', (e) => e.preventDefault())
  }
  hold(root.querySelector('.up')!, 1)
  hold(root.querySelector('.down')!, -1)

  // ---- speed: cycles walk · run · drive · fly
  const sp = root.querySelector<HTMLButtonElement>('.speed')!
  let si = 2
  sp.addEventListener('click', () => {
    si = (si + 1) % SPEEDS.length
    fly.setSpeed(SPEEDS[si].v)
  })
  const prev = fly.onSpeed
  fly.onSpeed = (v) => {
    prev(v)
    let best = 0
    SPEEDS.forEach((s, i) => { if (Math.abs(Math.log(s.v / v)) < Math.abs(Math.log(SPEEDS[best].v / v))) best = i })
    si = best
    sp.textContent = SPEEDS[best].name
  }
  fly.setSpeed(fly.speed)
}
