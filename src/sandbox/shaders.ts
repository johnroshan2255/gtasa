/**
 * THE SANDBOX'S OWN COPY of src/shaders.ts (the terrain, the light, the air, the sky): the look is
 * worked out here against docs/reference/style/ — its grade, its pale sky and haze, the meadow's
 * ground — and nothing in the game changes.
 *
 * GLSL for the terrain and the sky (WebGL2; PlayCanvas's GLSL dialect: attribute / varying,
 * texture2D, gl_FragColor). Both shade in the same units as the atmosphere worker
 * (the sun's top-of-atmosphere illuminance = 1) and finish through the same exposure +
 * ACES tone map, so the land and the sky always match.
 */

const Q = typeof location !== 'undefined' ? new URLSearchParams(location.search) : new URLSearchParams()
/** A/B switches for measuring: ?pom=0 (no parallax anywhere), ?dirt=0 (no dirt shading) */
const DEFS = (Q.get('pom') === '0' ? '#define NO_POM\n' : '') + (Q.get('dirt') === '0' ? '#define NO_DIRT\n' : '')

export const COMMON = /* glsl */ `
${DEFS}
#define PI 3.14159265
uniform sampler2D uSkyLut;
uniform float uLutScale;        // the table stores radiance / scale
uniform float uExposure;
uniform float uNight;

// the sky-view table: world azimuth (clockwise from north) x elevation (finer at the horizon)
vec3 skyLut(vec3 d) {
  float u = atan(d.x, -d.z) / (2.0 * PI) + 0.5;
  float el = asin(clamp(d.y, -1.0, 1.0));
  float v = 0.5 + 0.5 * sign(el) * sqrt(abs(el) / (0.5 * PI));
  return texture2D(uSkyLut, vec2(u, v)).rgb * uLutScale;
}

// the look's haze: toward the horizon the air turns a pale milky blue-white (a clear summer day's
// distance, docs/reference/style/). The sky and the haze over the land both pass through it, so they
// still meet seamlessly at the map's edge.
vec3 smog(vec3 c, float dy) {
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  float k = (1.0 - smoothstep(0.0, 0.3, dy)) * 0.42 * (1.0 - uNight);
  return mix(c, l * vec3(0.94, 1.0, 1.07), k);
}

// THE LOOK (docs/reference/style/): a bright, painted midday — clean white light, rich saturated
// colour (green lawns, blue sky), soft shadows lifted toward a cool blue. It applies to everything
// (land, roads, plants, sky) alike.
float gAir = 0.0;               // how much of this pixel is air (applyAir): the sky's lift over the far land
// THE GREENS' LAW (the reference, measured off its grass, trees and bushes — display-referred):
// a green's hue is set by how light it is. Its darks are GREEN (red 0.45 of green), its mids
// yellow-green, its lights YELLOW (red = green) and paler (more blue). x: how far a pixel is held to
// the law (0: not a plant), y: its red's share (× the law's), z: its blue's.
vec3 gLaw = vec3(0.0, 1.0, 1.0);
vec3 finish(vec3 c) {
  c *= uExposure;
  float day = 1.0 - uNight;
  c *= mix(vec3(1.0), vec3(1.02, 1.0, 0.97), day);                 // a clean, faintly warm sun
  // night vision: the eye's rods see little colour and lean blue (the Purkinje shift)
  float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = mix(c, l * vec3(0.62, 0.78, 1.25), uNight * 0.7);
  c = (c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14);   // ACES (Narkowicz fit)
  c = clamp(c, 0.0, 1.0);
  // the grade (display-referred): richer colour, soft lifted shadows, creamy highlights
  // (the reference, measured: every green a YELLOW-green — hue 60–90° —, its darks deep, warm and the
  //  most saturated, its lights paler and yellower; no blue in the shade)
  c = mix(c, c * c * (3.0 - 2.0 * c), 0.22 * day);                 // a soft S: the darks down, the lights up
  float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = mix(vec3(y), c, 1.0 + 0.06 * day);
  c = clamp(c, 0.0, 1.0);
  vec3 highTint = vec3(1.0, 0.975, 0.9);
  c = mix(c, c * vec3(1.04, 1.0, 0.9), (1.0 - smoothstep(0.0, 0.35, y)) * day);      // warm darks
  c = mix(c, c * highTint, smoothstep(0.55, 1.0, y) * 0.4 * day);
  float lk = gLaw.x * day * (1.0 - gAir);
  if (lk > 0.0) {
    // (the reference, measured off its near grass: darks rgb(55, 65, 13), mids (103, 113, 33), lights
    //  (139, 143, 49) — here in LINEAR terms, as c is: red 0.73 · 0.84 · 0.94 of green, blue 0.08 · 0.09 ·
    //  0.11 at green 0.05 · 0.17 · 0.28; deep, saturated, never blue)
    float g = c.g;
    float rg = min(0.68 + 0.95 * g, 1.0) * gLaw.y;
    float bg = (0.07 + 0.15 * g) * gLaw.z;
    c.r = mix(c.r, g * rg, lk);
    c.b = mix(c.b, g * bg, lk);
  }
  return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
// THE REFERENCE'S AIR (display-referred): a pale, milky blue-white sky — its top rgb(180, 209, 229),
// its low band (202, 220, 232) — and the same paleness over the land the further off it is
vec3 skyLift(vec3 d) { return mix(d, vec3(0.83, 0.91, 0.96), 0.75 * (1.0 - uNight)); }
`

export const TERRAIN_VS = /* glsl */ `
attribute vec3 vertex_position;   // patch grid: x, z in 0..N
attribute vec4 aNode;             // node x0, z0, size (m), level

uniform mat4 matrix_viewProjection;
uniform highp sampler2D uHeight;  // R32F metres, one texel a metre
uniform vec4 uGrid;               // width, height, west x, north z
uniform vec4 uLod;                // near range, patch quads, camera height above ground squared, root origin
uniform vec3 uCamPos;

varying vec3 vWorld;

float hAt(ivec2 p) {
  p = clamp(p, ivec2(0), ivec2(uGrid.xy) - 1);
  return texelFetch(uHeight, p, 0).r;
}
float heightAt(vec2 xz) {
  vec2 g = xz - uGrid.zw;
  vec2 f = floor(g);
  vec2 t = g - f;
  ivec2 i = ivec2(f);
  float a = hAt(i), b = hAt(i + ivec2(1, 0)), c = hAt(i + ivec2(0, 1)), d = hAt(i + ivec2(1, 1));
  return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

// CDLOD geomorph: a level-L vertex its coarser parent lacks slides onto the parent's grid as
// the distance nears the end of L's range — patches meet their neighbours exactly, LOD
// changes never pop (overhill's Terrain.ts, the same three steps written out)
vec2 morphStep(vec2 xz, float dist, float L, float c) {
  float R = uLod.x * exp2(L);
  float m = clamp((dist - R * 0.62) / (R * 0.38), 0.0, 1.0);
  vec2 odd = step(vec2(0.25), fract((xz - uLod.w) / (2.0 * c)));
  return xz - odd * c * m;
}

void main(void) {
  float cell = aNode.z / uLod.y;
  vec2 xz = aNode.xy + vertex_position.xz * cell;
  vec2 d2 = xz - uCamPos.xz;
  float dist = sqrt(dot(d2, d2) + uLod.z);
  xz = morphStep(xz, dist, aNode.w, cell);
  xz = morphStep(xz, dist, aNode.w + 1.0, cell * 2.0);
  xz = morphStep(xz, dist, aNode.w + 2.0, cell * 4.0);
  xz = clamp(xz, uGrid.zw, uGrid.zw + uGrid.xy - 1.0);
  vWorld = vec3(xz.x, heightAt(xz), xz.y);
  gl_Position = matrix_viewProjection * vec4(vWorld, 1.0);
}
`

/**
 * THE LIGHT, shared by everything on the ground (terrain, dirt, roads): the sun and the moon,
 * each shadowed by the land's horizon toward it (baked) and by a surface's own relief
 * (`shadow`, from its parallax); the whole sky's light × occlusion; light bounced off the land;
 * a soft sheen. Then THE AIR: the low haze between the eye and the point (thinner with height)
 * and THE FOG — past uFog.x the far land fades into the sky's own colour at the horizon in that
 * direction, gone by uFog.y: the map's edge never shows, at any hour.
 */
export const LIGHT = /* glsl */ `
uniform sampler2D uHorA;       // horizon elevation N NE E SE
uniform sampler2D uHorB;       // horizon elevation S SW W NW
uniform vec4 uGrid;            // width, height, west x, north z
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunE;            // the sun's illuminance at the ground (after the air), RGB
uniform vec3 uMoonDir;
uniform vec3 uMoonE;
uniform vec3 uSkyIrr;          // the whole sky's irradiance on a flat surface
uniform vec2 uHorRange;        // degrees: stored 0 .. 1 maps to lo .. hi
uniform float uHaze;           // extinction of the low air, 1/m
uniform vec2 uFog;             // the fog: starts, whole (m)

vec2 mapUv(vec3 p) { return (p.xz - uGrid.zw + 0.5) / uGrid.xy; }
uniform sampler2D uTreeShadow;  // the plants' shadows on the ground (src/plants.ts TreeShadow)
float treeLit(vec3 p) { return 1.0 - texture2D(uTreeShadow, mapUv(p)).r; }

// soft terrain shadow: is the body above the land's horizon toward its azimuth?
float lit(vec2 uv, vec3 L) {
  float az = atan(L.x, -L.z);
  if (az < 0.0) az += 2.0 * PI;
  float f = az / (0.25 * PI);
  float i0 = floor(f);
  float t = f - i0;
  vec4 a = texture2D(uHorA, uv);
  vec4 b = texture2D(uHorB, uv);
  float hv[8];
  hv[0] = a.r; hv[1] = a.g; hv[2] = a.b; hv[3] = a.a;
  hv[4] = b.r; hv[5] = b.g; hv[6] = b.b; hv[7] = b.a;
  int k0 = int(i0) & 7;
  int k1 = (k0 + 1) & 7;
  float hz = mix(uHorRange.x, uHorRange.y, mix(hv[k0], hv[k1], t));
  float elev = degrees(asin(clamp(L.y, -1.0, 1.0)));
  return smoothstep(hz - 0.8, hz + 1.6, elev);
}

// a body's light on the surface: diffuse + a normalised Blinn-Phong sheen (gloss: exponent; spec: F0)
vec3 bodyLight(vec3 E, vec3 L, vec3 n, vec3 V, vec3 alb, float k, float gloss, float spec) {
  float nl = max(dot(n, L), 0.0) * k;
  vec3 h = normalize(L + V);
  float s = spec * (gloss + 8.0) / (8.0 * PI) * pow(max(dot(n, h), 0.0), gloss);
  return E * nl * (alb / PI + s);
}

vec3 shade(vec3 P, vec3 alb, vec3 n, float ao, float shadow, float gloss, float spec) {
  vec2 uv = mapUv(P);
  vec3 V = normalize(uCamPos - P);
  vec3 col = vec3(0.0);
  if (uSunDir.y > -0.05) col += bodyLight(uSunE, uSunDir, n, V, alb, lit(uv, uSunDir) * shadow, gloss, spec);
  if (uMoonDir.y > -0.05) col += bodyLight(uMoonE, uMoonDir, n, V, alb, lit(uv, uMoonDir) * shadow, gloss, spec);
  // sky light from above (less for faces turned away from the open sky), light bounced off the land
  vec3 direct = uSunE * max(uSunDir.y, 0.0) + uMoonE * max(uMoonDir.y, 0.0);
  // (the look: a fuller fill and a warm bounce, so the shade stays soft and coloured, never black)
  // (the reference's shade is a deep warm olive: the sky's blue fill taken most of the way to a warm white)
  vec3 skyI = mix(uSkyIrr, vec3(dot(uSkyIrr, vec3(0.2126, 0.7152, 0.0722))) * vec3(1.03, 1.0, 0.86), 0.55);
  vec3 amb = (skyI * (0.75 + 0.35 * n.y) + direct * vec3(0.24, 0.21, 0.14) * (1.0 - 0.6 * n.y)) * mix(1.0, ao, 0.9);
  return col + alb / PI * amb;
}

vec3 finishL(vec3 c) { vec3 d = finish(c); return mix(d, skyLift(d), gAir); }
vec3 applyAir(vec3 col, vec3 P) {
  vec3 v = P - uCamPos;
  float d = length(v);
  vec3 vd = v / max(d, 1e-3);
  // the air's colour along the view — the sky's, never from below the horizon
  vec3 airDir = normalize(vec3(vd.x, max(vd.y, 0.015), vd.z));
  vec3 air = smog(skyLut(airDir), airDir.y);                         // the look: a peach-gold haze
  // height haze: thins upward (scale height 600 m), integrated along the ray
  float H = 600.0;
  float y0 = max(uCamPos.y, 0.0), y1 = max(P.y, 0.0), dy = y1 - y0;
  float dens = abs(dy) < 0.5 ? exp(-y0 / H) : (exp(-y0 / H) - exp(-y1 / H)) * H / dy;
  float T = exp(-d * uHaze * dens);
  // the fog over the far land (a smooth ramp, eased at both ends)
  float f = smoothstep(uFog.x, uFog.y, d);
  T *= 1.0 - f * f * (3.0 - 2.0 * f) * 0.35 - f * 0.65;
  // THE MAP'S EDGE: the last 450 m of land fade into the same air, so the map never ends in a cut
  vec2 e = min(P.xz - uGrid.zw, uGrid.zw + uGrid.xy - 1.0 - P.xz);
  T *= smoothstep(0.0, 260.0, min(e.x, e.y));
  gAir = 1.0 - T;
  return col * T + air * (1.0 - T);
}
`

/** parallax occlusion: march the view ray down through a height field H(p) (m, over a plane)
 *  from TOP to BOT; returns the plane point it meets (p + V.xz·t) and, in hitT, its t.
 *  HEIGHT(p) must be defined before; derivatives are taken by the caller (textureGrad inside). */
export const POM = /* glsl */ `
vec2 pomMarch(vec2 p, vec3 V, float top, float bot, int steps, out float hitH) {
  float vy = min(V.y, -0.12);                  // (grazing: the shift capped — no smear to the horizon)
  vec2 dir = V.xz / -vy;                       // plane metres per metre of depth
  float t0 = top, t1 = bot;                    // ray height, descending
  float dt = (t0 - t1) / float(steps);
  float rh = t0;
  vec2 q = p - dir * t0;                       // where the ray enters the slab's top
  float h = HEIGHT(q), ph = h, prh = rh;
  vec2 pq = q;
  for (int i = 0; i < 32; i++) {
    if (i >= steps || rh <= h) break;
    pq = q; prh = rh; ph = h;
    rh -= dt;
    q += dir * dt;
    h = HEIGHT(q);
  }
  // refine between the last two samples (the line through both crossings)
  float a = prh - ph, b = rh - h;
  float w = a / max(a - b, 1e-5);
  q = mix(pq, q, clamp(w, 0.0, 1.0));
  hitH = mix(ph, h, clamp(w, 0.0, 1.0));
  return q;
}
// is the point at height h0 over q shadowed by the relief toward L? (soft: by how much it's under)
float pomShadow(vec2 q, float h0, vec3 L, float top) {
  if (L.y <= 0.02) return 1.0;
  vec2 dir = L.xz / L.y;
  float s = 1.0;
  float dh = max(top - h0, 0.0) / 6.0;
  for (int i = 1; i <= 6; i++) {
    float rh = h0 + dh * float(i);
    float hh = HEIGHT(q + dir * dh * float(i));
    s = min(s, 1.0 - clamp((hh - rh) * 40.0, 0.0, 1.0) * 0.6);
  }
  return s;
}
`

export const TERRAIN_FS = /* glsl */ `
${COMMON}
${LIGHT}
uniform sampler2D uAlbedo;     // sRGB, decoded by the GPU
uniform sampler2D uSurface;    // RG normal (east, north), B sky occlusion — baked in Blender
uniform sampler2D uDetail;     // tiling close-up grain: RG slope, B tone
uniform sampler2D uDirt;       // the dirt field: R metres to a dirt road / trail centre ÷ 12, G its half width ÷ 6
uniform sampler2D uGrit;       // R fbm, G stones (Worley), B cracks, A fbm
uniform sampler2D uVeg;        // the planting (tools/plant.py): R grass density, G tall, B lawn

varying vec3 vWorld;

// ---- THE DIRT (overhill's tracks): the ground's height over a dirt road — wheel ruts either side
// of a grassy crown, a trail's worn channel — plus the soil: clods and bedded stones
vec2 gDD = vec2(0.0), gDDx = vec2(0.0), gDDy = vec2(0.0);   // derivatives for the reads in loops
float dirtDist(vec2 xz, out float hw) {
  vec2 f = textureGrad(uDirt, (xz - uGrid.zw + 0.5) / uGrid.xy, gDDx, gDDy).rg;
  hw = f.g * 6.0;
  return f.r * 12.0;
}
float ruts(float d, float hw) {
  if (hw > 2.0) return -0.075 * exp(-pow((d - 0.95) / 0.3, 2.0)) + 0.02 * exp(-pow(d / 0.4, 2.0));
  return -0.035 * (1.0 - smoothstep(0.0, hw, d));
}
// THE WARPS (overhill's rockRelief / dirtRelief — the user: no repeated textures): every tiling texture's repeat
// (0.2 … 23 m) would come back tile after tile as a pattern. A slow field of sines at incommensurate frequencies (no
// fetch) shifts each read — neighbouring tiles a third of a tile apart, no two alike. B for the big tilings, S for
// the fine. (Their stretch stays under ~0.3: noise stays noise.)
vec2 warpB(vec2 p) {
  return 6.0 * vec2(sin(0.047 * p.x + 0.031 * p.y + 1.6 * sin(0.019 * p.y)), sin(0.041 * p.y - 0.053 * p.x + 1.3 * sin(0.023 * p.x)));
}
vec2 warpS(vec2 p) {
  return 2.5 * vec2(sin(0.091 * p.x + 0.067 * p.y), sin(0.077 * p.y - 0.113 * p.x)) + warpB(p) * 0.5;
}
float soil(vec2 xz) {
  xz += warpS(xz);
  vec4 g = textureGrad(uGrit, xz / 1.3, gDDx / 1.3, gDDy / 1.3);
  vec4 s = textureGrad(uGrit, xz / 4.0 + 0.31, gDDx / 4.0, gDDy / 4.0);
  float stone = 1.0 - smoothstep(0.1, 0.55, s.g);
  return (g.r - 0.5) * 0.035 + stone * stone * 0.022 * smoothstep(0.62, 0.85, g.a);
}
float dirtH(vec2 xz) { float hw; float d = dirtDist(xz, hw); return ruts(d, hw) + soil(xz); }
#define HEIGHT(q) dirtH(q)
${POM}

// ---- THE GROUND'S RELIEF (overhill's way — rockRelief.ts / dirtRelief.ts): the ground stays a smooth plane
// of triangles; NEAR the camera a height field in world space bends its light as if it were 3D — tussock swells
// (~3.4 m, ~10 cm), clods (~1.3 m, ~5 cm), small stones bedded in the earth — turned into the surface's true
// slope by the differences one pixel right and one up (Mikkelsen's surface gradient), with the hollows'
// occlusion. Each layer fades as it shrinks toward a pixel, the whole by ~0.2 m a pixel (a branch skips the
// reads beyond: the far land pays nothing). The reads warped (warpS): nothing repeats.
float gReliefH = 0.5;     // (this pixel's relief, 0 … 1: the colour darkens the hollows by it)
float gStoneW = 1.0;      // (where stones lie: the bare earth — in grass they'd show only as black specks)
float reliefH(vec2 q, float lodA, float lodB, float fine, float stoneK) {
  vec4 b = textureLod(uGrit, q / 3.4 + vec2(0.57, 0.29), max(lodB + 0.5, 0.0));
  float h = 0.1 * smoothstep(0.2, 0.8, b.r);
  if (fine > 0.0) {
    vec4 a = textureLod(uGrit, q / 1.3 + vec2(0.13, 0.71), max(lodA + 0.5, 0.0));
    float stone = (1.0 - smoothstep(0.08, 0.3, a.g)) * smoothstep(0.55, 0.75, a.a) * stoneK;
    h += fine * (0.05 * smoothstep(0.15, 0.85, a.r) + 0.03 * sqrt(stone));
  }
  return h;
}
vec3 groundRelief(vec3 p, vec3 N, float k, vec3 dpx, vec3 dpy, out float cav) {
  cav = 1.0;
  float px = max(length(dpx), length(dpy));
  float fade = k * (1.0 - smoothstep(0.07, 0.22, px));
  if (fade <= 0.02) return N;
  float lodA = log2(max(px * (512.0 / 1.3), 1e-4)), lodB = log2(max(px * (512.0 / 3.4), 1e-4));
  float fine = 1.0 - smoothstep(0.02, 0.06, px);
  float stoneK = (1.0 - smoothstep(0.006, 0.016, px)) * gStoneW;
  vec2 w = warpS(p.xz);
  float h0 = reliefH(p.xz + w, lodA, lodB, fine, stoneK);
  float hx = reliefH(p.xz + dpx.xz + w, lodA, lodB, fine, stoneK);
  float hy = reliefH(p.xz + dpy.xz + w, lodA, lodB, fine, stoneK);
  vec2 dB = vec2(hx - h0, hy - h0) * fade;
  vec3 R1 = cross(dpy, N), R2 = cross(N, dpx);
  float det = dot(dpx, R1);
  vec3 grad = sign(det) * (dB.x * R1 + dB.y * R2);
  gReliefH = mix(0.5, h0 / 0.16, fade);
  cav = mix(1.0, 0.88 + 0.12 * smoothstep(0.02, 0.1, h0), fade);
  return normalize(abs(det) * N - grad);
}

void main(void) {
  vec2 uv = mapUv(vWorld);
  vec4 albA = texture2D(uAlbedo, uv);
  vec3 alb = albA.rgb;
  float warm0 = smoothstep(0.6, 1.5, alb.r / max(alb.g, 1e-3));      // the paint: 0 green … 1 straw
  float lawK = 0.0;
  float concrete = 1.0 - albA.a;                    // the channel's and the city cuts' concrete
  vec4 s = texture2D(uSurface, uv);
  vec2 ne = s.rg * 2.0 - 1.0;
  vec3 n = normalize(vec3(ne.x, sqrt(max(1.0 - dot(ne, ne), 0.0)), -ne.y));
  float ao = s.b;

  vec3 v = vWorld - uCamPos;
  float d = length(v);
  vec3 V = v / max(d, 1e-3);
  vec2 dpx = dFdx(vWorld.xz), dpy = dFdy(vWorld.xz);
  gDDx = dpx / uGrid.xy; gDDy = dpy / uGrid.xy;
  float foot = max(length(dpx), length(dpy));      // metres of ground under this pixel
  float shadowB = 1.0;                              // the bare soil's own relief toward the light
  vec3 dpx3 = dFdx(vWorld), dpy3 = dFdy(vWorld);
  vec2 pB = vWorld.xz + warpB(vWorld.xz), pS = vWorld.xz + warpS(vWorld.xz);   // (the warped places: no repeat)

  // close-up grain at two scales, gone by ~400 m (a branch the whole far field skips)
  float fade = 1.0 - smoothstep(80.0, 420.0, d);
  float tone = 0.5;
  if (fade > 0.0) {
    vec4 g1 = texture2D(uDetail, pB / 11.0);
    vec4 g2 = texture2D(uDetail, pS / 2.3 + 0.37);
    float rough = 0.6 + 0.8 * smoothstep(0.75, 0.95, 1.0 - n.y);         // more on slopes
    // (the look: a soft painted grain, not gritty; concrete smoother still)
    vec2 dn = ((g1.rg * 2.0 - 1.0) * 0.34 + (g2.rg * 2.0 - 1.0) * 0.2) * fade * rough * (1.0 - 0.7 * concrete);
    n = normalize(n + vec3(dn.x, 0.0, dn.y));
    tone = g1.b * 0.55 + g2.b * 0.45;
    alb *= mix(1.0, 0.9 + 0.2 * tone, fade * (1.0 - 0.6 * concrete));
  }
  vec4 veg = texture2D(uVeg, uv);
  // ---- THE MEADOW'S TEXTURE (the reference: the grass reads as painted tufts far past the blades'
  // reach): clumps of lighter tips over darker gaps, broad drifts gone dry
  {
    float grassy0 = smoothstep(0.05, 0.5, veg.r) * (1.0 - concrete);
    // (two turned, unequal tilings multiplied out of step: the texture's own repeat never lines up into rows)
    vec2 rq = vec2(0.8 * pB.x - 0.6 * pB.y, 0.6 * pB.x + 0.8 * pB.y);
    vec4 m1 = texture2D(uGrit, pS / 2.7 + 0.21), m2 = texture2D(uGrit, rq / 9.5 + 0.57), m2b = texture2D(uGrit, pB / 15.7 + 0.13);
    m2.r = clamp(0.5 + (m2.r - 0.5) * 0.7 + (m2b.a - 0.5) * 0.7, 0.0, 1.0);
    float tuft = m1.a * 0.55 + m2.r * 0.45;
    // (the fine clumps only while a pixel is smaller than they are: no moiré far off)
    tuft = mix(m2.r, tuft, 1.0 - smoothstep(0.25, 0.9, foot));
    float mfade = 1.0 - smoothstep(300.0, 900.0, d);
    alb *= mix(1.0, 0.74 + 0.52 * smoothstep(0.3, 0.72, tuft), grassy0 * mfade * (1.0 - 0.85 * veg.b));   // (the mown lawn: an even green)
    alb *= mix(1.0, 0.95, grassy0);                       // a meadow shades itself: the blades' own mean tone
    lawK = grassy0;
  }
  // ---- CLOSE UP: the meadow's floor under the blades, the bare soil's pebbles (the grass reaches 140 m)
  float nearK = 1.0 - smoothstep(45.0, 85.0, d);
  if (nearK > 0.0 && concrete < 0.99) {
    vec4 g3 = texture2D(uGrit, pS / 0.45);
    vec4 g4 = texture2D(uGrit, pS / 1.9 + 0.13);
    float grassy = smoothstep(0.05, 0.5, veg.r) * (1.0 - concrete);
    // between the tufts: their roots in shade, old blades lying, the soil showing through here and there
    float clump = smoothstep(0.3, 0.75, g4.a * 0.6 + g3.r * 0.4);
    vec3 floorC = mix(alb * vec3(0.5, 0.6, 0.36), alb * vec3(0.95, 0.98, 0.8), clump);
    floorC = mix(floorC, vec3(0.3, 0.22, 0.13) * (0.8 + 0.4 * g3.a), smoothstep(0.72, 0.85, g4.r) * 0.5 * (1.0 - veg.b));
    alb = mix(alb, floorC, grassy * nearK);
    float bare = (1.0 - smoothstep(0.05, 0.4, veg.r)) * (1.0 - concrete) * nearK;
    vec2 bxz = vWorld.xz;
    vec2 dfe = texture2D(uDirt, uv).rg;
    float offTrack = smoothstep(dfe.g * 6.0 + 0.5, dfe.g * 6.0 + 2.0, dfe.r * 12.0);   // (the track has its own)
#ifndef NO_POM
    // on bare earth, close: the soil in 3D (parallax through the clods and stones, self-shadowed)
    if (bare * offTrack > 0.3 && foot < 0.05 && d < 30.0) {
      float hh;
      int steps = int(mix(8.0, 20.0, clamp(1.0 + V.y * 1.6, 0.0, 1.0)));
      bxz = pomMarch(vWorld.xz, V, 0.04, -0.06, steps, hh);
      shadowB = mix(1.0, pomShadow(bxz, hh, uSunDir.y > 0.0 ? uSunDir : uMoonDir, 0.04), bare * 0.7);
    }
#endif
    // the bare ground: soil with pebbles and grit, small stones lit on top and shading their foot
    if (bare > 0.01) {
      vec2 bw = bxz + warpS(bxz);
      vec4 sg = texture2D(uGrit, bw / 0.8 + 0.71);
      vec4 sf = texture2D(uGrit, bw / 0.22 + 0.3);
      float peb = (1.0 - smoothstep(0.06, 0.2, sg.g)) * smoothstep(0.45, 0.6, sg.a);
      float grit2 = (1.0 - smoothstep(0.05, 0.16, sf.g)) * 0.6;
      float pfoot = smoothstep(0.2, 0.3, sg.g) * (1.0 - smoothstep(0.3, 0.42, sg.g)) * smoothstep(0.45, 0.6, sg.a);
      vec3 stoneC = vec3(0.5, 0.46, 0.4) * (0.75 + 0.5 * sf.r);
      alb = mix(alb, alb * (0.85 + 0.3 * g3.r), bare);
      alb = mix(alb, stoneC, max(peb, grit2 * 0.6) * bare);
      ao *= 1.0 - 0.35 * pfoot * bare;
    }
  }
  // THE RELIEF: the meadow's floor, the bare earth and the track (beside their ruts), barely on the mown lawn
  {
    float rk = (1.0 - concrete) * mix(0.8, 0.25, veg.b);
    rk = mix(rk, 1.0, (1.0 - smoothstep(0.05, 0.4, veg.r)) * (1.0 - concrete));
    float cav;
    gStoneW = 1.0 - smoothstep(0.05, 0.4, veg.r);
    n = groundRelief(vWorld, n, rk, dpx3, dpy3, cav);
    ao *= cav;
    alb *= mix(1.0, 0.9 + 0.2 * gReliefH, rk * 0.5);
  }
  if (concrete > 0.01) {
    // poured panels: a joint every 6 m, faint stains along them
    vec2 pc = vWorld.xz / 6.0;
    vec2 fp = abs(fract(pc) - 0.5);
    float joint = (1.0 - smoothstep(0.47, 0.49, max(fp.x, fp.y))) ;
    alb *= mix(1.0, 1.0 - 0.18 * (1.0 - joint) * (1.0 - smoothstep(0.03, 0.1, foot)), concrete);
  }

  // ---- THE DIRT ROADS AND TRAILS
  float shadow = 1.0, gloss = mix(4.0, 12.0, concrete), spec = 0.025 * concrete;
  vec2 df = texture2D(uDirt, uv).rg;
  float dd = df.r * 12.0, dhw = df.g * 6.0;
#ifndef NO_DIRT
  if (dd < dhw + 3.5) {
    vec4 big = texture2D(uGrit, pB / 23.0);
    float edge = dhw + (big.r - 0.5) * 1.4 + (tone - 0.5) * 0.8;      // a ragged verge
    float onRoad = 1.0 - smoothstep(edge - 0.6, edge + 0.5, dd);
    float verge = (1.0 - smoothstep(edge, edge + 2.6, dd)) * (1.0 - onRoad);
    vec2 xz = vWorld.xz;
    float h = 0.0;
    // near: the ruts and stones in 3D (parallax, self-shadowed); farther: their light only (bump)
#ifndef NO_POM
    if (onRoad > 0.01 && foot < 0.06 && d < 45.0) {
      int steps = int(mix(10.0, 24.0, clamp(1.0 + V.y * 1.6, 0.0, 1.0)));
      xz = pomMarch(vWorld.xz, V, 0.04, -0.1, steps, h);
      shadow = mix(1.0, pomShadow(xz, h, uSunDir.y > 0.0 ? uSunDir : uMoonDir, 0.04), onRoad);
    }
#endif
    float hw;
    float dq = dirtDist(xz, hw);
    if (onRoad > 0.01 && foot < 0.25) {
      float e = 0.04;
      float h0 = dirtH(xz), hx = dirtH(xz + vec2(e, 0.0)), hz = dirtH(xz + vec2(0.0, e));
      float k = onRoad * (1.0 - smoothstep(0.08, 0.25, foot));
      n = normalize(n + vec3(-(hx - h0) / e, 0.0, -(hz - h0) / e) * k);
    }
    // the earth: Los Santos' pale dry dust, darker and finer in the ruts, pale stones, the crown grassier
    vec2 xw = xz + warpS(xz);
    vec4 gr = texture2D(uGrit, xw / 1.3);
    vec4 sg = texture2D(uGrit, xw / 4.0 + 0.31);
    float stone = (1.0 - smoothstep(0.1, 0.55, sg.g)) * smoothstep(0.62, 0.85, gr.a) * (1.0 - smoothstep(0.02, 0.08, foot));
    vec3 earth = vec3(0.4, 0.29, 0.17) * (0.84 + 0.24 * big.a + 0.14 * gr.r);   // the reference's brown track
    float rut = dhw > 2.0 ? exp(-pow((dq - 0.95) / 0.35, 2.0)) : (1.0 - smoothstep(0.0, dhw, dq)) * 0.6;
    earth *= 1.0 - 0.36 * rut;
    earth = mix(earth, vec3(0.5, 0.48, 0.44) * (0.85 + 0.3 * sg.a), stone * 0.8);
    float crown = dhw > 2.0 ? exp(-pow(dq / 0.45, 2.0)) * smoothstep(0.4, 0.62, big.g * 0.4 + gr.a * 0.6) : 0.0;
    earth = mix(earth, alb * 0.95, crown * 0.75);
    alb = mix(alb, earth, onRoad);
    lawK *= (1.0 - onRoad) * (1.0 - 0.6 * verge);
    alb = mix(alb, mix(alb, vec3(0.38, 0.27, 0.15), 0.5), verge);   // dusty, trodden verges
    ao *= 1.0 - 0.12 * rut * onRoad;
  }
#endif

  float tl = treeLit(vWorld);
  vec3 col = shade(vWorld, alb, n, ao * mix(0.8, 1.0, tl), shadow * shadowB * tl, gloss, spec);
  // (the grass's law: the meadow's floor and the land past the blades the blades' own colours)
  gLaw = vec3(0.85 * lawK, mix(mix(1.0, 1.4, warm0), 0.95, veg.b), mix(mix(1.0, 2.6, warm0), 2.4, veg.b));
  gl_FragColor = vec4(finishL(applyAir(col, vWorld)), 1.0);
}
`

export const SKY_VS = /* glsl */ `
attribute vec3 vertex_position;   // a triangle covering the screen, in clip space
varying vec2 vNdc;
void main(void) {
  vNdc = vertex_position.xy;
  gl_Position = vec4(vertex_position.xy, 1.0, 1.0);   // on the far plane: drawn only where nothing else is
}
`

export const SKY_FS = /* glsl */ `
${COMMON}
uniform mat4 uInvViewProj;
uniform vec3 uCamPos;
uniform vec3 uSunDir;
uniform vec3 uSunT;            // the air's transmittance toward the sun
uniform vec3 uMoonDir;
uniform vec3 uMoonT;
uniform vec3 uStarRow0;        // world -> equatorial (RA) frame, by rows
uniform vec3 uStarRow1;
uniform vec3 uStarRow2;
uniform float uTime;
varying vec2 vNdc;

float hash(vec3 p) {
  p = fract(p * 0.3183099 + 0.1);
  p *= 17.0;
  return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}
float vnoise(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(hash(i), hash(i + vec3(1, 0, 0)), f.x), mix(hash(i + vec3(0, 1, 0)), hash(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(hash(i + vec3(0, 0, 1)), hash(i + vec3(1, 0, 1)), f.x), mix(hash(i + vec3(0, 1, 1)), hash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}

// stars: one candidate per cell of a cube-mapped grid on the celestial sphere
vec3 stars(vec3 sd) {
  vec3 a = abs(sd);
  vec2 uv; float face;
  if (a.x > a.y && a.x > a.z) { uv = sd.yz / a.x; face = sd.x > 0.0 ? 0.0 : 1.0; }
  else if (a.y > a.z)         { uv = sd.xz / a.y; face = sd.y > 0.0 ? 2.0 : 3.0; }
  else                        { uv = sd.xy / a.z; face = sd.z > 0.0 ? 4.0 : 5.0; }
  vec2 g = uv * 150.0;
  vec2 cell = floor(g);
  float h = hash(vec3(cell, face * 31.0));
  if (h < 0.93) return vec3(0.0);
  vec2 pos = vec2(hash(vec3(cell, face + 7.1)), hash(vec3(cell, face + 13.7))) * 0.7 + 0.15;
  float px = max(fwidth(g.x), fwidth(g.y));
  float r = length(g - cell - pos) / max(px * 1.1, 0.02);
  float mag = pow((h - 0.93) / 0.07, 6.0) * 1.8 + 0.05;
  float tw = 0.75 + 0.25 * sin(uTime * (2.0 + 5.0 * hash(vec3(cell, face + 3.3))) + h * 60.0);
  float t = hash(vec3(cell, face + 21.0));
  vec3 tint = mix(vec3(0.70, 0.80, 1.00), vec3(1.00, 0.84, 0.62), t * t);
  return tint * mag * tw * exp(-r * r * 1.6);
}

void main(void) {
  vec4 p = uInvViewProj * vec4(vNdc, 1.0, 1.0);
  vec3 d = normalize(p.xyz / p.w - uCamPos);
  // below the horizon (past the map's edge) the land is lost in the fog: the very colour
  // the fogged land fades to (applyAir's air at its lowest), so the edge never shows
  vec3 sdir = normalize(vec3(d.x, max(d.y, 0.015), d.z));
  vec3 col = smog(skyLut(sdir), sdir.y);
  float above = smoothstep(-0.01, 0.06, d.y);

  // CLOUDS (the look: fair-weather cumulus, white tops, soft grey bellies): a layer at ~1.8 km,
  // drifting; thinner toward the horizon where the haze takes them
  if (d.y > 0.01) {
    vec2 cp = d.xz / (d.y + 0.08) * 1.6 + vec2(uTime * 0.0035, uTime * 0.0012);
    float f = 0.0, a = 0.55, fq = 1.0;
    for (int i = 0; i < 5; i++) { f += a * vnoise(vec3(cp * fq, float(i) * 3.1)); fq *= 2.07; a *= 0.5; }
    float cov = smoothstep(0.56, 0.78, f) * smoothstep(0.02, 0.2, d.y);
    if (cov > 0.0) {
      float thick = smoothstep(0.56, 0.95, f);
      float sunUp = max(uSunDir.y, 0.0);
      vec3 lit = uSunT * (0.25 + 0.75 * sunUp) * 0.33 + skyLut(vec3(0.0, 1.0, 0.0)) * 0.6;
      vec3 belly = lit * mix(1.0, 0.62, thick) * vec3(0.96, 0.98, 1.04);
      vec3 cc = mix(lit, belly, smoothstep(0.65, 0.9, f));
      col = mix(col, smog(cc, sdir.y), cov * 0.92 * (1.0 - uNight * 0.85));
    }
  }

  // the stars and the Milky Way, turning about the celestial pole; fainter through more air
  vec3 sd = vec3(dot(uStarRow0, d), dot(uStarRow1, d), dot(uStarRow2, d));
  float airmass = smoothstep(0.0, 0.25, d.y);
  vec3 night = stars(sd) * 6e-6;
  vec3 gp = normalize(vec3(-0.87, -0.2, 0.46));          // a galactic pole, in the RA frame
  float band = exp(-pow(dot(sd, gp), 2.0) / 0.012);
  night += band * (0.4 + 0.6 * vnoise(sd * 9.0)) * vnoise(sd * 3.0 + 4.0) * vec3(0.9, 0.95, 1.1) * 4e-7;
  col += night * airmass;

  // the moon: a sphere lit from the sun's side (its phase), maria and craters, earthshine
  float mr = 0.0105;
  vec3 mright = normalize(cross(uMoonDir, vec3(0.0, 1.0, 0.0)));
  vec3 mup = cross(mright, uMoonDir);
  vec2 mp = vec2(dot(d, mright), dot(d, mup)) / mr;
  float m2 = dot(mp, mp);
  float disc = (1.0 - smoothstep(0.92, 1.0, m2)) * step(0.0, dot(d, uMoonDir));
  if (disc > 0.0) {
    vec3 ns = mright * mp.x + mup * mp.y - uMoonDir * sqrt(max(1.0 - m2, 0.0));
    float phase = max(dot(ns, uSunDir), 0.0);
    vec3 q = vec3(mp * 2.2, 1.7);
    float maria = smoothstep(0.45, 0.7, vnoise(q * 1.3 + 2.0));
    float crater = vnoise(q * 7.0) * 0.25 + vnoise(q * 17.0) * 0.12;
    float alb = (0.95 - 0.38 * maria) * (0.82 + crater);
    float vis = mix(0.22, 1.0, uNight);                   // pale by day, bright by night
    vec3 moonL = vec3(1.0, 0.97, 0.92) * alb * (phase + 0.012) * (2.6 / uExposure) * vis * uMoonT;
    col = mix(col, col * mix(1.0, 0.15, uNight) + moonL, disc * above);
  }

  // the sun: a limb-darkened disc in the colour the air lets through
  float sr = 0.0075;
  float ca = dot(d, uSunDir);
  float ang = acos(clamp(ca, -1.0, 1.0));
  if (ang < sr * 1.4) {
    float x = clamp(ang / sr, 0.0, 1.0);
    float limb = 1.0 - 0.6 * (1.0 - sqrt(1.0 - x * x));
    float edge = 1.0 - smoothstep(0.92, 1.08, ang / sr);
    col += uSunT * 60.0 * limb * edge * above;
  }
  gl_FragColor = vec4(skyLift(finish(col)), 1.0);
}
`

/** small value noise for the plants and the grass (hash-based, no texture) */
export const NOISE = /* glsl */ `
float h13(vec3 p) { p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float vn3(vec3 x) {
  vec3 i = floor(x), f = fract(x);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h13(i), h13(i + vec3(1, 0, 0)), f.x), mix(h13(i + vec3(0, 1, 0)), h13(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(h13(i + vec3(0, 0, 1)), h13(i + vec3(1, 0, 1)), f.x), mix(h13(i + vec3(0, 1, 1)), h13(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float h12(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }
`
