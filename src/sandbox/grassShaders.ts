import { COMMON, LIGHT, NOISE } from './shaders'

/** THE GRASS (src/grass.ts): the glade — tufts of long thin blades arcing over and drooping, the
 *  ground's own colour deep at the root and light, warm at the tip, lit as one soft mound. */
export const GRASS_VS = /* glsl */ `
attribute vec4 aBlade;            // tuft x, z in the cell (0..1), its angle, its rank
attribute vec4 aShape;            // across (-1..1), t (0 root .. 1 tip), lean, random
attribute vec4 aCell;             // cell west x, north z, size, -
uniform mat4 matrix_viewProjection;
uniform highp sampler2D uHeight;
uniform sampler2D uVeg;
uniform vec4 uGrid;
uniform vec3 uCamPos;
uniform float uTime;
uniform vec4 uRing;               // inner, outer radius, its tufts a m², the grass's reach
varying vec3 vWorld;
varying vec4 vInfo;               // t, tall, lawn, the tuft's own random
varying vec3 vRootDir;            // the blade's way out (xz)
varying vec2 vRoot;
${NOISE}
float hAt(ivec2 p) { p = clamp(p, ivec2(0), ivec2(uGrid.xy) - 1); return texelFetch(uHeight, p, 0).r; }
float heightAt(vec2 xz) {
  vec2 g = xz - uGrid.zw; vec2 f = floor(g); vec2 t = g - f; ivec2 i = ivec2(f);
  float a = hAt(i), b = hAt(i + ivec2(1, 0)), c = hAt(i + ivec2(0, 1)), d = hAt(i + ivec2(1, 1));
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}
void main(void) {
  vec2 cell = aCell.xy;
  // the tuft, jittered a little further by its cell (no grid shows)
  float j0 = h12(cell * 0.37 + aBlade.w * 17.0), j1 = h12(cell * 0.71 + aBlade.w * 29.0 + 5.0);
  vec2 root = cell + clamp(aBlade.xy + (vec2(j0, j1) - 0.5) * 0.12, 0.0, 1.0) * aCell.z;
  float d = length(root - uCamPos.xz);
  vec4 veg = texture2D(uVeg, (root - uGrid.zw + 0.5) / uGrid.xy);
  // the tufts wanted a m² here: 16 near, thinning past 7 m — this ring's share of them
  float want = 24.0 * min(1.0, pow(8.0 / max(d, 0.1), 1.15));
  float keep = want / uRing.z;
  float alive = step(uRing.x, d) * step(d, uRing.y) * step(aBlade.w, keep) * step(h12(root * 1.31 + 0.5), veg.r > 0.04 ? 0.6 + veg.r * 1.5 : 0.0);
  float widen = clamp(sqrt(24.0 / max(want, 0.01)), 1.0, 5.5);
  float fade = 1.0 - smoothstep(uRing.w * 0.72, uRing.w, d);
  float tall = veg.g, lawn = veg.b;
  float tr = h12(root * 3.1);
  float hgt = mix(0.46, 0.78, j1) * (0.72 + 0.5 * aShape.w);
  hgt = mix(hgt, mix(0.9, 1.3, j0) * (0.8 + 0.3 * aShape.w), tall * step(0.35, tr));
  // the SEDGES: a dark, stiff, taller tuft here and there, standing out of the meadow
  float sedge = step(0.978, h12(root * 5.7 + 2.0)) * (1.0 - lawn) * (1.0 - smoothstep(35.0, 70.0, d));
  hgt *= 1.0 + 0.75 * sedge;
  hgt *= mix(1.0, 1.25, smoothstep(40.0, 110.0, d));                 // (the far blades stand a little taller: they are few)
  hgt = mix(hgt, 0.11 + 0.08 * aShape.w, lawn);
  hgt *= alive * mix(0.25, 1.0, fade);
  float t = aShape.y;
  float ang = aBlade.z + j0 * 6.2832;
  vec2 dir = vec2(cos(ang), sin(ang));
  vec2 side = vec2(-dir.y, dir.x);
  // thin blades narrowing to a soft point; the far ones wider (fewer of them, the same cover)
  float width = 0.046 * (0.75 + 0.5 * aShape.w) * widen * mix(1.0, 0.75, lawn) * (1.0 - 0.85 * pow(t, 1.2));
  // the wind: a slow sway and gusts running over the field
  float gust = smoothstep(0.45, 0.8, vn3(vec3(root * 0.03 - uTime * vec2(0.12, 0.05), 0.0)));
  vec2 wind = vec2(0.8, 0.35) * ((0.35 + 0.65 * sin(uTime * 1.5 + dot(root, vec2(0.21, 0.13)))) * 0.1 + gust * 0.3);
  // out along its way, leaning out as t^1.5, the tip arcing back down
  float droop = 0.12 + 0.32 * fract(aShape.w * 7.31 + j1);
  float out_ = (0.18 + 0.42 * aShape.z) * pow(t, 1.5) * (1.0 - 0.6 * sedge);
  vec2 base = root + dir * (0.02 + 0.08 * aShape.z);
  vec2 xz = base + side * aShape.x * width * 0.5 + dir * out_ * hgt + wind * t * t * hgt;
  float y = heightAt(root) - 0.03 + hgt * (t - droop * t * t) * (1.0 - 0.25 * t * dot(wind, wind));
  vWorld = vec3(xz.x, y, xz.y);
  vInfo = vec4(t, tall * step(0.35, tr), lawn, fract(j0 * 7.7 + j1 * 3.1));
  vRootDir = vec3(dir.x, sedge, dir.y);
  vRoot = root;
  gl_Position = matrix_viewProjection * vec4(vWorld, 1.0);
  if (hgt < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);      // (not grown: outside the view)
}
`

export const GRASS_FS = /* glsl */ `
${COMMON}
${LIGHT}
${NOISE}
uniform sampler2D uAlbedo;
uniform sampler2D uSurface;
varying vec3 vWorld;
varying vec4 vInfo;
varying vec3 vRootDir;
varying vec2 vRoot;
void main(void) {
  vec2 uv = (vRoot - uGrid.zw + 0.5) / uGrid.xy;
  vec3 ground = texture2D(uAlbedo, uv).rgb;
  vec4 s = texture2D(uSurface, uv);
  vec2 ne = s.rg * 2.0 - 1.0;
  vec3 gn = normalize(vec3(ne.x, sqrt(max(1.0 - dot(ne, ne), 0.0)), -ne.y));
  float t = vInfo.x, rv = vInfo.w;
  // THE GRASS IS THE GROUND GROWN UP (Overhill's way): every blade the colour of the ground it
  // stands on — the paint's olive, tan or lawn —, deeper and greener at the root, lighter and
  // YELLOWER at the tip (the reference: the lights go to yellow, the darks to green), a tuft a
  // little its own. The meadow, its floor and the land past the blades' reach are one colour.
  float sedge = vRootDir.y;
  // (the reference's grass: a deep, saturated olive in its depth, the lit tips a clean yellow-green)
  vec3 rootC = ground * vec3(0.4, 0.5, 0.28);
  vec3 midC = ground * vec3(0.9, 0.98, 0.72);
  vec3 tipC = ground * vec3(1.38, 1.46, 0.86);
  tipC = mix(tipC, tipC * vec3(1.14, 1.05, 0.86), vInfo.y * 0.6);                     // the tall seed heads paler
  float gh = smoothstep(0.0, 1.0, t);
  vec3 alb = gh < 0.5 ? mix(rootC, midC, gh * 2.0) : mix(midC, tipC, gh * 2.0 - 1.0);
  alb *= mix(vec3(0.72, 0.86, 0.72), vec3(1.18, 1.16, 0.94), rv);                         // tuft to tuft: deeper green … lighter, warmer
  alb = mix(alb, ground * vec3(0.38, 0.55, 0.34) * (0.6 + 0.9 * t), sedge * 0.85);
  // far off a tuft is a few pixels: its dark root would speckle the meadow — there it takes its mean colour
  float farK = smoothstep(22.0, 75.0, length(vWorld.xz - uCamPos.xz));
  alb = mix(alb, mix(midC, tipC, 0.35) * (0.84 + 0.28 * rv), farK * 0.75 * (1.0 - sedge));
  // a tuft lit as one soft mound: its blades' normals tilt outward up the blade, half back to the ground's
  vec3 rd = vec3(vRootDir.x, 0.0, vRootDir.z);
  vec3 n = normalize(mix(gn, normalize(gn + rd * 0.6 * t), 0.5));
  float ao = mix(mix(0.5, 0.85, farK), 1.0, smoothstep(0.0, 0.8, t)) * mix(1.0, s.b, 0.5);
  float tl = treeLit(vec3(vRoot.x, 0.0, vRoot.y));
  vec3 col = shade(vWorld, alb, n, ao * mix(0.75, 1.0, tl), tl * mix(mix(0.68, 0.9, farK), 1.0, smoothstep(0.0, 0.6, t)), 4.0, 0.02);
  // the velvet: tips glowing at grazing angles, and lit through against the sun
  vec3 V = normalize(uCamPos - vWorld);
  float back = pow(max(dot(-V, uSunDir), 0.0), 3.0);
  col += alb * (pow(1.0 - abs(dot(V, gn)), 2.0) * 0.12 * t * t) * uSunE * tl / PI;
  col += alb * uSunE * back * t * t * 0.35 * tl / PI;
  // the greens' law: green paint's blades green in their depth, yellow at the lit tips; straw paint's
  // blades straw; the lawn paler; the sedge a deeper green
  float warm = smoothstep(0.6, 1.5, ground.r / max(ground.g, 1e-3));
  float rMul = mix(mix(1.0, 1.4, warm), 0.95, vInfo.z) * mix(0.95, 1.06, rv) * (1.0 - 0.15 * sedge);
  float bMul = mix(mix(1.0, 2.6, warm), 2.4, vInfo.z);
  gLaw = vec3(0.85, rMul, bMul);
  gl_FragColor = vec4(finishL(applyAir(col, vWorld)), 1.0);
}
`
