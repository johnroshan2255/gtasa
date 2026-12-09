/**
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
  float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
  c = mix(vec3(y), c, 1.0 + 0.08 * day);
  c = clamp(c, 0.0, 1.0);
  vec3 shadowTint = vec3(0.22, 0.28, 0.4), highTint = vec3(1.0, 0.98, 0.93);
  c = mix(c, c * 0.92 + shadowTint * 0.08, (1.0 - smoothstep(0.0, 0.4, y)) * day);
  c = mix(c, c * highTint, smoothstep(0.6, 1.0, y) * 0.3 * day);
  return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(0.0031308, c));
}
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
  vec3 amb = (uSkyIrr * (0.75 + 0.35 * n.y) + direct * vec3(0.24, 0.21, 0.16) * (1.0 - 0.6 * n.y)) * mix(1.0, ao, 0.8);
  return col + alb / PI * amb;
}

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
  return col * T + air * (1.0 - T);
}
`

/** parallax occlusion: march the view ray down through a height field H(p) (m, over a plane)
 *  from TOP to BOT; returns the plane point it meets (p + V.xz·t) and, in hitT, its t.
 *  HEIGHT(p) must be defined before; derivatives are taken by the caller (textureGrad inside). */
const POM = /* glsl */ `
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
float soil(vec2 xz) {
  vec4 g = textureGrad(uGrit, xz / 1.3, gDDx / 1.3, gDDy / 1.3);
  vec4 s = textureGrad(uGrit, xz / 4.0 + 0.31, gDDx / 4.0, gDDy / 4.0);
  float stone = 1.0 - smoothstep(0.1, 0.55, s.g);
  return (g.r - 0.5) * 0.035 + stone * stone * 0.022 * smoothstep(0.62, 0.85, g.a);
}
float dirtH(vec2 xz) { float hw; float d = dirtDist(xz, hw); return ruts(d, hw) + soil(xz); }
#define HEIGHT(q) dirtH(q)
${POM}

void main(void) {
  vec2 uv = mapUv(vWorld);
  vec4 albA = texture2D(uAlbedo, uv);
  vec3 alb = albA.rgb;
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

  // close-up grain at two scales, gone by ~400 m (a branch the whole far field skips)
  float fade = 1.0 - smoothstep(80.0, 420.0, d);
  float tone = 0.5;
  if (fade > 0.0) {
    vec4 g1 = texture2D(uDetail, vWorld.xz / 11.0);
    vec4 g2 = texture2D(uDetail, vWorld.xz / 2.3 + 0.37);
    float rough = 0.6 + 0.8 * smoothstep(0.75, 0.95, 1.0 - n.y);         // more on slopes
    // (the look: a soft painted grain, not gritty; concrete smoother still)
    vec2 dn = ((g1.rg * 2.0 - 1.0) * 0.26 + (g2.rg * 2.0 - 1.0) * 0.12) * fade * rough * (1.0 - 0.7 * concrete);
    n = normalize(n + vec3(dn.x, 0.0, dn.y));
    tone = g1.b * 0.55 + g2.b * 0.45;
    alb *= mix(1.0, 0.9 + 0.2 * tone, fade * (1.0 - 0.6 * concrete));
  }
  // ---- CLOSE UP: the meadow's floor under the blades, the bare soil's pebbles (the grass reaches 70 m)
  vec4 veg = texture2D(uVeg, uv);
  float nearK = 1.0 - smoothstep(45.0, 85.0, d);
  if (nearK > 0.0 && concrete < 0.99) {
    vec4 g3 = texture2D(uGrit, vWorld.xz / 0.45);
    vec4 g4 = texture2D(uGrit, vWorld.xz / 1.9 + 0.13);
    float grassy = smoothstep(0.05, 0.5, veg.r) * (1.0 - concrete);
    // between the tufts: their roots in shade, old blades lying, the soil showing through here and there
    float clump = smoothstep(0.3, 0.75, g4.a * 0.6 + g3.r * 0.4);
    vec3 floorC = mix(alb * vec3(0.52, 0.6, 0.42), alb * vec3(0.95, 0.97, 0.85), clump);
    floorC = mix(floorC, vec3(0.3, 0.22, 0.13) * (0.8 + 0.4 * g3.a), smoothstep(0.72, 0.85, g4.r) * 0.5 * (1.0 - veg.b));
    alb = mix(alb, floorC, grassy * nearK);
    // the bare ground: soil with pebbles and grit, small stones lit on top and shading their foot
    float bare = (1.0 - smoothstep(0.05, 0.4, veg.r)) * (1.0 - concrete) * nearK;
    if (bare > 0.01) {
      vec4 sg = texture2D(uGrit, vWorld.xz / 0.8 + 0.71);
      vec4 sf = texture2D(uGrit, vWorld.xz / 0.22 + 0.3);
      float peb = (1.0 - smoothstep(0.06, 0.2, sg.g)) * smoothstep(0.45, 0.6, sg.a);
      float grit2 = (1.0 - smoothstep(0.05, 0.16, sf.g)) * 0.6;
      float pfoot = smoothstep(0.2, 0.3, sg.g) * (1.0 - smoothstep(0.3, 0.42, sg.g)) * smoothstep(0.45, 0.6, sg.a);
      vec3 stoneC = vec3(0.5, 0.46, 0.4) * (0.75 + 0.5 * sf.r);
      alb = mix(alb, alb * (0.85 + 0.3 * g3.r), bare);
      alb = mix(alb, stoneC, max(peb, grit2 * 0.6) * bare);
      ao *= 1.0 - 0.35 * pfoot * bare;
    }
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
    vec4 big = texture2D(uGrit, vWorld.xz / 23.0);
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
    vec4 gr = texture2D(uGrit, xz / 1.3);
    vec4 sg = texture2D(uGrit, xz / 4.0 + 0.31);
    float stone = (1.0 - smoothstep(0.1, 0.55, sg.g)) * smoothstep(0.62, 0.85, gr.a) * (1.0 - smoothstep(0.02, 0.08, foot));
    vec3 earth = vec3(0.56, 0.4, 0.24) * (0.88 + 0.2 * big.a + 0.12 * gr.r);   // pale warm LA dust
    float rut = dhw > 2.0 ? exp(-pow((dq - 0.95) / 0.35, 2.0)) : (1.0 - smoothstep(0.0, dhw, dq)) * 0.6;
    earth *= 1.0 - 0.18 * rut;
    earth = mix(earth, vec3(0.5, 0.48, 0.44) * (0.85 + 0.3 * sg.a), stone * 0.8);
    float crown = dhw > 2.0 ? exp(-pow(dq / 0.45, 2.0)) * smoothstep(0.4, 0.62, big.g * 0.4 + gr.a * 0.6) : 0.0;
    earth = mix(earth, alb * 0.95, crown * 0.75);
    alb = mix(alb, earth, onRoad);
    alb = mix(alb, mix(alb, vec3(0.5, 0.37, 0.22), 0.45), verge);   // dusty, trodden verges
    ao *= 1.0 - 0.12 * rut * onRoad;
  }
#endif

  float tl = treeLit(vWorld);
  vec3 col = shade(vWorld, alb, n, ao * mix(0.8, 1.0, tl), shadow * tl, gloss, spec);
  gl_FragColor = vec4(finish(applyAir(col, vWorld)), 1.0);
}
`

/** THE PAVED ROADS: real geometry (tools/build_roads.py) — asphalt, junctions, kerbs, sidewalks,
 *  medians, the gravel edges where there is no kerb. Vertex: world position, (u across, v along)
 *  in metres — or world xz on the junctions and corners —, (type, half width, flags, length),
 *  the road's direction in xz. */
export const ROAD_VS = /* glsl */ `
attribute vec3 vertex_position;
attribute vec2 aUv;
attribute vec4 aAttr;
attribute vec2 aDir;
uniform mat4 matrix_viewProjection;
varying vec3 vWorld;
varying vec2 vUv;
varying vec4 vAttr;
varying vec2 vDir;
void main(void) {
  vWorld = vertex_position;
  vUv = aUv;
  vAttr = aAttr;
  vDir = aDir;
  gl_Position = matrix_viewProjection * vec4(vertex_position, 1.0);
}
`

export const ROAD_FS = /* glsl */ `
${COMMON}
${LIGHT}
uniform sampler2D uGrit;
varying vec3 vWorld;
varying vec2 vUv;
varying vec4 vAttr;
varying vec2 vDir;

#define T_ROAD 0
#define T_JUNCTION 1
#define T_KERB 2
#define T_SIDEWALK 3
#define T_MEDIAN 4
#define T_EDGE 5
#define T_CONCRETE 6
#define T_TUNNEL 7
const float LANE = 3.1;

int gType = 0, gFlags = 0;
float gHw = 0.0, gLen = 0.0;
vec2 gDx = vec2(0.0), gDy = vec2(0.0);          // plane-coordinate derivatives (for textureGrad in loops)

float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec4 grit(vec2 p, float scale) { return textureGrad(uGrit, p / scale, gDx / scale, gDy / scale); }

// a band of width w round c; aa: its soft edge (m)
float band(float x, float c, float w, float aa) { return 1.0 - smoothstep(w * 0.5 - aa, w * 0.5 + aa, abs(x - c)); }
float dash(float v, float on, float period, float aa) {
  float ph = mod(v, period);
  return smoothstep(0.0, aa, ph) * (1.0 - smoothstep(on - aa, on + aa, ph));
}

// the painted lines on a ribbon of asphalt: x white, y yellow (coverage 0..1)
vec2 markings(vec2 p, float aa) {
  float u = p.x, v = p.y, hw = gHw;
  int lanes = gFlags >> 5;
  bool two = (gFlags & 1) != 0;
  float w = 0.0, y = 0.0;
  if (lanes >= 1 || !two) {
    if (two) {
      y = max(band(u, 0.17, 0.11, aa), band(u, -0.17, 0.11, aa));             // the double yellow
      for (int k = 1; k < 2; k++) {
        float o = float(k) * LANE;
        if (o < hw - 1.0) w = max(w, max(band(u, o, 0.12, aa), band(u, -o, 0.12, aa)) * dash(v, 3.0, 12.0, aa));
      }
      w = max(w, max(band(u, hw - 0.35, 0.12, aa), band(u, -hw + 0.35, 0.12, aa)));
    } else {
      for (int k = 1; k < 4; k++) {
        if (k >= lanes) break;
        w = max(w, band(u, -hw + float(k) * LANE, 0.12, aa) * dash(v, 3.0, 12.0, aa));
      }
      float inner = (gFlags & 8) != 0 ? 1.0 : (gFlags & 16) != 0 ? -1.0 : 0.0;
      float eY = inner != 0.0 ? band(u, inner * (hw - 0.3), 0.12, aa) : 0.0;
      float eW = inner != 0.0 ? band(u, -inner * (hw - 0.35), 0.15, aa)
                              : max(band(u, hw - 0.35, 0.15, aa), band(u, -hw + 0.35, 0.15, aa));
      y = max(y, eY); w = max(w, eW);
    }
  }
  // zebra crossings and stop lines at the city's junctions (right-hand traffic: the inbound half)
  float zs = (gFlags & 2) != 0 ? v : 1e3, ze = (gFlags & 4) != 0 ? gLen - v : 1e3;
  float z = min(zs, ze);
  if (z < 6.5) {
    float bars = band(fract((u + hw) / 1.1), 0.5, 0.5, aa / 1.1) * step(abs(u), hw - 0.5);
    float cross = band(z, 2.6, 3.0, aa) * bars;
    float side = zs < ze ? step(0.0, u) : step(u, 0.0);
    float stop = two && lanes >= 1 ? band(z, 4.9, 0.45, aa) * side * step(abs(u), hw - 0.4) : 0.0;
    w = max(w, max(cross, stop));
    y *= 1.0 - band(z, 2.6, 3.0, aa);
  }
  return vec2(w, y);
}

// the surface's relief (m, 0 = the mesh) at plane point p
float roadH(vec2 p) {
  if (gType == T_ROAD || gType == T_JUNCTION) {
    vec4 a = grit(p, 1.2);                                   // the aggregate: stones proud of the binder
    float st = 1.0 - a.g;
    float h = st * st * 0.007 + (grit(p, 3.1).r - 0.5) * 0.012;
    vec4 c = grit(p + 7.3, 4.5);
    float crk = c.b * smoothstep(0.66, 0.8, grit(p, 23.0).a);      // cracks, only where the road is old
    h -= crk * 0.02;
    if (gType == T_ROAD) { vec2 m = markings(p, 0.01); h += max(m.x, m.y) * 0.005; }
    return h;
  }
  if (gType == T_SIDEWALK || gType == T_MEDIAN) {
    // slabs: 1.5 m along, a joint down the middle of a wide walk; each slab a little tilted
    vec2 sp = vAttr.w > 0.0 ? vec2(abs(p.x) - gHw, p.y) : p;
    vec2 cell = floor(sp / 1.5);
    vec2 f = sp - cell * 1.5;
    float joint = min(min(f.x, 1.5 - f.x), min(f.y, 1.5 - f.y));
    float tilt = (hash2(cell) - 0.5) * 0.004 + dot(f - 0.75, vec2(hash2(cell + 3.1) - 0.5, hash2(cell + 7.7) - 0.5)) * 0.004;
    float g = (grit(p, 0.9).r - 0.5) * 0.002 + (1.0 - grit(p, 0.25).g) * 0.0015;
    return -0.012 * (1.0 - smoothstep(0.008, 0.022, joint)) + tilt + g;
  }
  return 0.0;
}
#define HEIGHT(q) roadH(q)
${POM}

void main(void) {
  gType = int(vAttr.x + 0.5);
  gHw = vAttr.y;
  gFlags = int(vAttr.z + 0.5);
  gLen = vAttr.w;
  bool ribbon = gLen > 0.0;
  vec2 T = normalize(vDir), N = vec2(-T.y, T.x);
  // plane coordinates: (across, along) on a ribbon, world xz on junctions and corners
  vec2 p0 = ribbon ? vUv : vWorld.xz;
  gDx = dFdx(p0); gDy = dFdy(p0);
  float foot = max(length(gDx), length(gDy));

  vec3 fn = normalize(cross(dFdx(vWorld), dFdy(vWorld)));
  vec3 v = vWorld - uCamPos;
  float d = length(v);
  vec3 V = v / max(d, 1e-3);
  if (dot(fn, V) > 0.0) fn = -fn;                            // (the kerbs are seen from either side)
  // (a junction plate on a hill is a curved membrane of 3 m triangles: shade it softly, not as facets)
  if (gType == T_JUNCTION && fn.y > 0.5) fn = normalize(mix(fn, vec3(0.0, 1.0, 0.0), 0.65));
  vec3 n = fn;

  // the view ray in plane coordinates
  vec3 Vp = ribbon ? vec3(dot(V.xz, N), V.y, dot(V.xz, T)) : V;
  vec3 Lsun = uSunDir.y > 0.0 ? uSunDir : uMoonDir;
  vec3 Lp = ribbon ? vec3(dot(Lsun.xz, N), Lsun.y, dot(Lsun.xz, T)) : Lsun;
  bool isFlat = gType != T_KERB && gType != T_EDGE && gType != T_CONCRETE && gType != T_TUNNEL && fn.y > 0.8;

  vec2 p = p0;
  float h = 0.0, shadow = 1.0;
#ifndef NO_POM
  if (isFlat && d < 40.0 && foot < 0.04) {
    int steps = int(mix(8.0, 24.0, clamp(1.0 + V.y * 1.6, 0.0, 1.0)));
    p = pomMarch(p0, Vp, 0.008, -0.022, steps, h);
    shadow = pomShadow(p, h, Lp, 0.008);
  }
#endif
  if (isFlat && foot < 0.2) {
    float e = 0.015;
    float h0 = roadH(p), hx = roadH(p + vec2(e, 0.0)), hz = roadH(p + vec2(0.0, e));
    vec2 g = vec2(hx - h0, hz - h0) / e * (1.0 - smoothstep(0.06, 0.2, foot));
    vec2 gw = ribbon ? g.x * N + g.y * T : g;                 // the slope back in world xz
    n = normalize(fn + vec3(-gw.x, 0.0, -gw.y));
  }

  // ---- colour
  vec3 alb;
  float gloss = 6.0, spec = 0.02, ao = 1.0;
  vec4 a = texture2D(uGrit, p / 1.2);
  vec4 big = texture2D(uGrit, p / 31.0 + 0.5);
  if (gType == T_ROAD || gType == T_JUNCTION) {
    // sun-bleached asphalt: lighter stones in a dark binder, oil down the lanes' middles, patches
    float stones = (1.0 - smoothstep(0.1, 0.6, a.g)) * (1.0 - smoothstep(0.03, 0.12, foot));
    // (the look: a clean, light blue-grey asphalt, its aggregate a soft speckle)
    // (the reference: a faded, rough, patchy asphalt — grey binder, its aggregate a coarse speckle,
    //  mottled by wear, darker repair patches, dust at the edges)
    vec4 mid = texture2D(uGrit, p / 6.5 + 0.17);
    alb = vec3(0.092, 0.094, 0.1) * (0.82 + 0.22 * big.a + 0.2 * mid.r) + vec3(0.05, 0.05, 0.048) * stones * (0.5 + 0.9 * a.a);
    alb += vec3(0.02, 0.019, 0.017) * smoothstep(0.55, 0.75, mid.a);                          // worn pale
    float patchy = smoothstep(0.6, 0.66, texture2D(uGrit, p / 47.0 + 0.2).a);
    alb *= 1.0 - 0.22 * patchy;                                                               // old repairs
    // patched: ragged blotches of newer, darker asphalt, a seam of tar round each
    float pn = texture2D(uGrit, p / 13.0 + 0.61).a * 0.75 + texture2D(uGrit, p / 3.1 + 0.2).r * 0.25;
    float rep = smoothstep(0.715, 0.725, pn);
    float seam = smoothstep(0.7, 0.715, pn) * (1.0 - rep);
    alb = mix(alb, vec3(0.068, 0.07, 0.075) * (0.9 + 0.2 * a.r), rep * 0.6);
    alb *= 1.0 - 0.35 * seam;
    if (ribbon) {
      float lanePos = fract((p.x + gHw) / LANE);
      alb *= 1.0 - 0.1 * exp(-pow((lanePos - 0.5) / 0.12, 2.0)) * (0.6 + 0.4 * big.r);    // the oil strip
      float aa = max(fwidth(p.x), fwidth(p.y)) * 0.75 + 0.004;
      vec2 m = markings(p, aa);
      float wear = 0.7 + 0.3 * smoothstep(0.3, 0.6, texture2D(uGrit, p / vec2(0.9, 2.5)).r);
      alb = mix(alb, vec3(0.78, 0.77, 0.72), m.x * wear);
      alb = mix(alb, vec3(0.8, 0.55, 0.1), m.y * wear);
      spec += 0.05 * max(m.x, m.y);
      float byKerb = smoothstep(gHw - 0.8, gHw, abs(p.x));
      ao *= 1.0 - 0.18 * byKerb;                                                    // by the kerb
      alb = mix(alb, vec3(0.2, 0.17, 0.13) * (0.8 + 0.4 * a.r), byKerb * 0.45 * smoothstep(0.35, 0.7, mid.g + 0.3)); // gutter dust
    }
    vec4 c = texture2D(uGrit, (p + 7.3) / 4.5);
    alb *= 1.0 - 0.2 * c.b * smoothstep(0.66, 0.8, texture2D(uGrit, p / 23.0).a) * (1.0 - smoothstep(0.02, 0.08, foot));
  } else if (gType == T_SIDEWALK) {
    // pale warm slabs, worn: mottled, stained, the joints filled with dirt, chips and grit
    vec4 st = texture2D(uGrit, p / 4.3 + 0.4), sf = texture2D(uGrit, p / 0.6 + 0.8);
    vec4 sb = texture2D(uGrit, p / 11.0 + 0.9);
    alb = vec3(0.42, 0.4, 0.36) * (0.8 + 0.16 * texture2D(uGrit, p / 0.9).r + 0.14 * big.a + 0.16 * st.r + 0.14 * sb.r);
    alb *= 1.0 - 0.3 * smoothstep(0.55, 0.85, st.a) * (0.6 + 0.4 * sf.r);              // stains
    alb *= 1.0 - 0.18 * smoothstep(0.5, 0.8, sb.a);                                     // weathering
    alb = mix(alb, vec3(0.32, 0.26, 0.19), 0.35 * smoothstep(0.7, 0.95, sb.g + 0.3 * sf.a)); // dust
    alb = mix(alb, vec3(0.3, 0.28, 0.25), (1.0 - smoothstep(0.03, 0.09, sf.g)) * 0.5 * (1.0 - smoothstep(0.02, 0.06, foot)));  // dark grit
    vec2 sp = ribbon ? vec2(abs(p.x) - gHw, p.y) : p;
    alb *= 0.92 + 0.16 * hash2(floor(sp / 1.5));                                      // slab to slab
    vec2 jf = sp - floor(sp / 1.5) * 1.5;
    float jd = min(min(jf.x, 1.5 - jf.x), min(jf.y, 1.5 - jf.y));
    float jn = 1.0 - smoothstep(0.01, 0.05 + 0.03 * sf.r, jd);
    alb = mix(alb, vec3(0.2, 0.16, 0.11), jn * 0.6 * (1.0 - smoothstep(0.03, 0.1, foot)));   // dirt in the joints
    ao *= 1.0 - 0.2 * jn;
    spec = 0.025; gloss = 10.0;
  } else if (gType == T_MEDIAN) {
    alb = vec3(0.46, 0.43, 0.37) * (0.9 + 0.2 * texture2D(uGrit, p / 1.7).r);
  } else if (gType == T_KERB) {
    // concrete kerbs: pale, dirtier toward the gutter
    vec2 kp = vec2(dot(vWorld.xz, vec2(0.7, 0.7)), vWorld.y);
    vec4 k1 = texture2D(uGrit, kp / 0.6), k2 = texture2D(uGrit, kp / 3.0 + 0.3);
    alb = vec3(0.55, 0.52, 0.46) * (0.78 + 0.2 * k1.r + 0.15 * k2.a);
    alb *= 1.0 - 0.25 * smoothstep(0.6, 0.8, k2.r);                                       // weathered streaks
    alb = mix(alb, vec3(0.25, 0.21, 0.16), (1.0 - smoothstep(0.05, 0.14, k1.g)) * 0.7);  // chips
    ao = 0.85;
  } else if (gType == T_TUNNEL) {
    alb = vec3(0.012, 0.011, 0.012);              // a tunnel's mouth: dark inside
    ao = 0.1;
  } else if (gType == T_CONCRETE) {
    // decks, barriers, columns: pale warm concrete, board lines and faint water stains down the faces
    float tri = texture2D(uGrit, (vWorld.xz + vWorld.yy * 0.7) / 3.0).r;
    alb = vec3(0.52, 0.49, 0.44) * (0.9 + 0.14 * tri);
    float streak = texture2D(uGrit, vec2(dot(vWorld.xz, vec2(0.71, 0.71)) / 0.8, vWorld.y / 9.0)).r;
    alb *= 1.0 - 0.12 * smoothstep(0.55, 0.8, streak) * step(fn.y, 0.5);
    gloss = 10.0; spec = 0.02;
    ao = fn.y < -0.5 ? 0.55 : 1.0;                     // the undersides: in the deck's own shade
  } else if (abs(fn.y) < 0.5) {
    // the face of a road's edge where the ground falls away: a retaining wall
    float tri = texture2D(uGrit, (vWorld.xz + vWorld.yy * 0.7) / 3.0).r;
    alb = vec3(0.52, 0.49, 0.44) * (0.88 + 0.14 * tri);
  } else {
    // where the asphalt ends without a kerb: a crumbled edge into gravel and dust
    alb = vec3(0.42, 0.34, 0.24) * (0.85 + 0.3 * texture2D(uGrit, vWorld.xz / 0.7).r);
  }
  float tl = treeLit(vWorld);
  vec3 col = shade(vWorld, alb, n, ao * mix(0.85, 1.0, tl), shadow * tl, gloss, spec);
  gl_FragColor = vec4(finish(applyAir(col, vWorld)), 1.0);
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
  gl_FragColor = vec4(finish(col), 1.0);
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
  float widen = clamp(sqrt(24.0 / max(want, 0.01)), 1.0, 3.0);
  float fade = 1.0 - smoothstep(uRing.w * 0.72, uRing.w, d);
  float tall = veg.g, lawn = veg.b;
  float tr = h12(root * 3.1);
  float hgt = mix(0.38, 0.62, j1) * (0.75 + 0.45 * aShape.w);
  hgt = mix(hgt, mix(0.8, 1.2, j0) * (0.8 + 0.3 * aShape.w), tall * step(0.35, tr));
  hgt = mix(hgt, 0.11 + 0.08 * aShape.w, lawn);
  hgt *= alive * mix(0.25, 1.0, fade);
  float t = aShape.y;
  float ang = aBlade.z + j0 * 6.2832;
  vec2 dir = vec2(cos(ang), sin(ang));
  vec2 side = vec2(-dir.y, dir.x);
  // thin blades narrowing to a soft point; the far ones wider (fewer of them, the same cover)
  float width = 0.05 * (0.75 + 0.5 * aShape.w) * widen * mix(1.0, 0.75, lawn) * (1.0 - 0.85 * pow(t, 1.2));
  // the wind: a slow sway and gusts running over the field
  float gust = smoothstep(0.45, 0.8, vn3(vec3(root * 0.03 - uTime * vec2(0.12, 0.05), 0.0)));
  vec2 wind = vec2(0.8, 0.35) * ((0.35 + 0.65 * sin(uTime * 1.5 + dot(root, vec2(0.21, 0.13)))) * 0.1 + gust * 0.3);
  // out along its way, leaning out as t^1.5, the tip arcing back down
  float droop = 0.12 + 0.32 * fract(aShape.w * 7.31 + j1);
  float out_ = (0.18 + 0.42 * aShape.z) * pow(t, 1.5);
  vec2 base = root + dir * (0.02 + 0.08 * aShape.z);
  vec2 xz = base + side * aShape.x * width * 0.5 + dir * out_ * hgt + wind * t * t * hgt;
  float y = heightAt(root) - 0.03 + hgt * (t - droop * t * t) * (1.0 - 0.25 * t * dot(wind, wind));
  vWorld = vec3(xz.x, y, xz.y);
  vInfo = vec4(t, tall * step(0.35, tr), lawn, fract(j0 * 7.7 + j1 * 3.1));
  vRootDir = vec3(dir.x, 0.0, dir.y);
  vRoot = root;
  gl_Position = matrix_viewProjection * vec4(vWorld, 1.0);
  if (hgt < 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);      // (not grown: outside the view)
}
`

export const GRASS_FS = /* glsl */ `
${COMMON}
${LIGHT}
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
  // the ground's colour grown up: how dry it is (its yellow) picks green or straw at the tips
  float dry = clamp((ground.r / max(ground.g, 1e-3) - 0.72) * 2.2, 0.0, 1.0);
  vec3 lime = vec3(0.26, 0.42, 0.055), straw = vec3(0.5, 0.44, 0.16), deep = vec3(0.035, 0.075, 0.015);
  vec3 tipC = mix(ground * 1.15, mix(lime, straw, clamp(dry + (rv - 0.5) * 0.6, 0.0, 1.0)), 0.55);
  tipC = mix(tipC, tipC * vec3(1.1, 1.06, 0.75), vInfo.y * 0.6);                    // the tall seed heads paler
  vec3 midC = mix(ground, tipC, 0.35) * 0.9;
  vec3 rootC = mix(deep, ground * 0.55, 0.45);
  float gh = smoothstep(0.0, 1.0, t);
  vec3 alb = gh < 0.5 ? mix(rootC, midC, gh * 2.0) : mix(midC, tipC, gh * 2.0 - 1.0);
  alb *= 0.86 + 0.28 * rv;
  alb = mix(alb, alb * vec3(0.85, 1.08, 0.8), vInfo.z * 0.5);                      // the lawns greener
  // a tuft lit as one soft mound: its blades' normals tilt outward up the blade, half back to the ground's
  vec3 n = normalize(mix(gn, normalize(gn + vRootDir * 0.6 * t), 0.5));
  float ao = mix(0.5, 1.0, smoothstep(0.0, 0.75, t)) * mix(1.0, s.b, 0.5);
  float tl = treeLit(vec3(vRoot.x, 0.0, vRoot.y));
  vec3 col = shade(vWorld, alb, n, ao * mix(0.75, 1.0, tl), tl, 4.0, 0.02);
  // the velvet: tips glowing at grazing angles, and lit through against the sun
  vec3 V = normalize(uCamPos - vWorld);
  float back = pow(max(dot(-V, uSunDir), 0.0), 3.0);
  col += alb * (pow(1.0 - abs(dot(V, gn)), 2.0) * 0.12 * t * t) * uSunE * tl / PI;
  col += alb * uSunE * back * t * t * 0.35 * tl / PI;
  gl_FragColor = vec4(finish(applyAir(col, vWorld)), 1.0);
}
`
