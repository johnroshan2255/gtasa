import { COMMON, LIGHT, POM } from '../sandbox/shaders'

/**
 * THE LA MAP'S PAVED ROADS (tools/la/la_roads.py): real geometry — asphalt, junction plates, kerbs,
 * sidewalks, medians, freeway decks and barriers. Vertex: world position, (u across, v along) in metres
 * — or world xz on the plates and corners —, (type, half width, flags, length), the road's direction.
 *
 * The sandbox's light, air and grade (../sandbox/shaders), and its way with texture: every tiling read is
 * shifted by a slow warp of the WORLD position (nothing repeats down a street), and the surface's relief —
 * the aggregate, the cracks, the slabs' joints — is parallax NEAR the camera only; the far road is flat
 * colour.
 *
 * flags: 1 two-way · 2 / 4 a junction at the start / end (crosswalk, limit line) · 8 / 16 the median on the
 * +u / −u side · lanes << 5 (per direction on a two-way road; all of a one-way's) · layout << 8 (1 parking
 * lanes at the kerbs, 2 a freeway's shoulders) · 1024 traffic runs against v.
 */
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

int gType = 0, gFlags = 0;
float gHw = 0.0, gLen = 0.0;
vec2 gDx = vec2(0.0), gDy = vec2(0.0);          // plane-coordinate derivatives (for textureGrad in loops)
vec2 gW = vec2(0.0);                             // this pixel's warp (m): every tiling read is shifted by it
bool gSlab = false;                              // a freeway's concrete pavement

float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
vec4 grit(vec2 p, float scale) { return textureGrad(uGrit, (p + gW) / scale, gDx / scale, gDy / scale); }
vec2 warpB(vec2 p) {
  return 6.0 * vec2(sin(0.047 * p.x + 0.031 * p.y + 1.6 * sin(0.019 * p.y)), sin(0.041 * p.y - 0.053 * p.x + 1.3 * sin(0.023 * p.x)));
}
vec2 warpS(vec2 p) {
  return 2.5 * vec2(sin(0.091 * p.x + 0.067 * p.y), sin(0.077 * p.y - 0.113 * p.x)) + warpB(p) * 0.5;
}

// a band of width w round c; aa: its soft edge (m)
float band(float x, float c, float w, float aa) { return 1.0 - smoothstep(w * 0.5 - aa, w * 0.5 + aa, abs(x - c)); }
float dash(float v, float on, float period, float aa) {
  float ph = mod(v, period);
  return smoothstep(0.0, aa, ph) * (1.0 - smoothstep(on - aa, on + aa, ph));
}

// THE LANES of a ribbon: where its travelled way begins and ends across (x: left edge, y: right edge, as u)
// and a lane's width (z) — from the half width, the lane count and the lay the builder gives
vec3 laneBox() {
  int lanes = (gFlags >> 5) & 7, lay = (gFlags >> 8) & 3;
  bool two = (gFlags & 1) != 0;
  float n = float(max(lanes, 1));
  if (two) {
    float park = lay == 1 ? min(2.3, gHw * 0.3) : 0.0;
    return vec3(-gHw + park, gHw - park, (gHw - park) / n);
  }
  float inner = (gFlags & 8) != 0 ? 1.0 : (gFlags & 16) != 0 ? -1.0 : ((gFlags & 1024) != 0 ? 1.0 : -1.0);
  float mIn = lay == 2 ? 1.2 : lay == 1 ? min(2.3, gHw * 0.3) : 0.7;
  float mOut = lay == 2 ? 2.4 : lay == 1 ? min(2.3, gHw * 0.3) : 1.0;
  float a = -gHw + (inner < 0.0 ? mIn : mOut), b = gHw - (inner < 0.0 ? mOut : mIn);
  return vec3(a, b, (b - a) / n);
}

// the painted lines on a ribbon of asphalt: x white, y yellow (coverage 0..1)
vec2 markings(vec2 p, float aa) {
  float u = p.x, v = p.y, hw = gHw;
  int lanes = (gFlags >> 5) & 7, lay = (gFlags >> 8) & 3;
  bool two = (gFlags & 1) != 0;
  float w = 0.0, y = 0.0;
  vec3 lb = laneBox();
  // at a junction: the lines stop short of the crosswalk
  float zs = (gFlags & 2) != 0 ? v : 1e3, ze = (gFlags & 4) != 0 ? gLen - v : 1e3;
  float z = min(zs, ze);
  float open = smoothstep(6.6, 6.9, z);
  if (lanes >= 1) {
    if (two) {
      y = max(band(u, 0.16, 0.1, aa), band(u, -0.16, 0.1, aa));                 // the double yellow
      for (int k = 1; k < 4; k++) {
        if (k >= lanes) break;
        float o = float(k) * lb.z;
        w = max(w, max(band(u, o, 0.11, aa), band(u, -o, 0.11, aa)) * dash(v, 3.0, 12.0, aa));
      }
    } else {
      for (int k = 1; k < 7; k++) {
        if (k >= lanes) break;
        w = max(w, band(u, lb.x + float(k) * lb.z, 0.11, aa) * dash(v, 3.0, 12.0, aa));
      }
      if (lay != 1) {
        // the edge lines: yellow on the driver's left (the median's side), white on the right
        float inner = (gFlags & 8) != 0 ? 1.0 : (gFlags & 16) != 0 ? -1.0 : ((gFlags & 1024) != 0 ? 1.0 : -1.0);
        float eIn = inner < 0.0 ? lb.x : lb.y, eOut = inner < 0.0 ? lb.y : lb.x;
        y = max(y, band(u, eIn, 0.11, aa));
        w = max(w, band(u, eOut, 0.12, aa));
      }
    }
    w *= open; y *= open;
  }
  // the crosswalk at a city junction (LA's: two white lines across), the limit line before it on the
  // side that arrives (right-hand traffic: +u is the right of +v)
  if (z < 6.6) {
    float inU = step(abs(u), hw - 0.25);
    float cross = max(band(z, 1.3, 0.3, aa), band(z, 4.3, 0.3, aa)) * inU;
    bool atStart = zs < ze;
    float arrive = two ? (atStart ? step(u, -0.2) : step(0.2, u))
                       : ((((gFlags & 1024) != 0) == atStart) ? 1.0 : 0.0);
    float stopL = lanes >= 1 || !two ? band(z, 5.6, 0.35, aa) * arrive * inU : 0.0;
    w = max(w, max(cross, stopL));
  }
  return vec2(w, y);
}

// the surface's relief (m, 0 = the mesh) at plane point p
float roadH(vec2 p) {
  if (gType == T_ROAD || gType == T_JUNCTION) {
    if (gSlab) {
      // a freeway's concrete: slabs 4.6 m long, a lane wide — joints sawn across and along, a broomed face
      vec3 lb = laneBox();
      float jx = abs(fract((p.x - lb.x) / lb.z + 0.5) - 0.5) * lb.z;
      float jy = abs(fract(p.y / 4.6 + 0.5) - 0.5) * 4.6;
      float j = min(jx, jy);
      return -0.006 * (1.0 - smoothstep(0.006, 0.02, j)) + (grit(p, 0.7).r - 0.5) * 0.003;
    }
    vec4 a = grit(p, 1.2);                                   // the aggregate: stones proud of the binder
    float st = 1.0 - a.g;
    float h = st * st * 0.007 + (grit(p, 3.1).r - 0.5) * 0.012;
    vec4 c = grit(p + 7.3, 4.5);
    float crk = c.b * smoothstep(0.66, 0.8, grit(p, 23.0).a);      // cracks, only where the road is old
    h -= crk * 0.02;
    if (gType == T_ROAD) { vec2 m = markings(p, 0.01); h += max(m.x, m.y) * 0.004; }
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
  gSlab = ribbon && gType == T_ROAD && ((gFlags >> 8) & 3) == 2;
  vec2 T = normalize(vDir), N = vec2(-T.y, T.x);
  // plane coordinates: (across, along) on a ribbon, world xz on junctions and corners
  vec2 p0 = ribbon ? vUv : vWorld.xz;
  gDx = dFdx(p0); gDy = dFdy(p0);
  gW = warpS(vWorld.xz);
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
  vec2 q = p + gW;                                           // (the warped place: no repeat down the street)
  vec4 a = texture2D(uGrit, q / 1.2);
  vec4 big = texture2D(uGrit, q / 31.0 + 0.5);
  if (gType == T_ROAD || gType == T_JUNCTION) {
    vec4 mid = texture2D(uGrit, q / 6.5 + 0.17);
    float near = 1.0 - smoothstep(0.03, 0.12, foot);
    if (gSlab) {
      // LA's freeways: pale concrete lanes, darker down the wheel paths, tar in the joints
      vec3 lb = laneBox();
      float lanePos = fract((p.x - lb.x) / lb.z);
      float inLanes = step(lb.x, p.x) * step(p.x, lb.y);
      alb = vec3(0.3, 0.29, 0.27) * (0.84 + 0.2 * big.a + 0.14 * mid.r);
      float wheel = exp(-pow((lanePos - 0.27) / 0.09, 2.0)) + exp(-pow((lanePos - 0.73) / 0.09, 2.0));
      alb *= 1.0 - 0.2 * wheel * inLanes * (0.6 + 0.4 * big.r);
      alb *= 1.0 - 0.1 * exp(-pow((lanePos - 0.5) / 0.07, 2.0)) * inLanes;                 // the oil drip line
      alb = mix(alb, vec3(0.16, 0.155, 0.15) * (0.85 + 0.3 * a.r), (1.0 - inLanes) * 0.75); // asphalt shoulders
      float jx = abs(fract((p.x - lb.x) / lb.z + 0.5) - 0.5) * lb.z;
      float jy = abs(fract(p.y / 4.6 + 0.5) - 0.5) * 4.6;
      float jn = (1.0 - smoothstep(0.012, 0.05, min(jx, jy))) * inLanes * (1.0 - smoothstep(0.04, 0.16, foot));
      alb = mix(alb, vec3(0.07, 0.068, 0.065), jn * 0.75);
      alb *= 1.0 - 0.12 * smoothstep(0.55, 0.8, mid.a);                                    // stains
      alb *= 0.93 + 0.14 * hash2(floor(vec2((p.x - lb.x) / lb.z, p.y / 4.6)));             // slab to slab
    } else {
      // sun-bleached asphalt: lighter stones in a dark binder, mottled by wear, darker repairs, cracks
      float stones = (1.0 - smoothstep(0.1, 0.6, a.g)) * near;
      alb = vec3(0.092, 0.094, 0.1) * (0.82 + 0.22 * big.a + 0.2 * mid.r) + vec3(0.05, 0.05, 0.048) * stones * (0.5 + 0.9 * a.a);
      alb += vec3(0.02, 0.019, 0.017) * smoothstep(0.55, 0.75, mid.a);                          // worn pale
      float patchy = smoothstep(0.6, 0.66, texture2D(uGrit, q / 47.0 + 0.2).a);
      alb *= 1.0 - 0.22 * patchy;                                                               // old repairs
      float pn = texture2D(uGrit, q / 13.0 + 0.61).a * 0.75 + texture2D(uGrit, q / 3.1 + 0.2).r * 0.25;
      float rep = smoothstep(0.715, 0.725, pn);
      float seam = smoothstep(0.7, 0.715, pn) * (1.0 - rep);
      alb = mix(alb, vec3(0.068, 0.07, 0.075) * (0.9 + 0.2 * a.r), rep * 0.6);
      alb *= 1.0 - 0.35 * seam;
      vec4 c = texture2D(uGrit, (q + 7.3) / 4.5);
      alb *= 1.0 - 0.2 * c.b * smoothstep(0.66, 0.8, texture2D(uGrit, q / 23.0).a) * (1.0 - smoothstep(0.02, 0.08, foot));
    }
    if (ribbon && gType == T_ROAD) {
      vec3 lb = laneBox();
      if (!gSlab) {
        float lanePos = fract((p.x - lb.x) / lb.z);
        float inLanes = step(lb.x, p.x) * step(p.x, lb.y);
        alb *= 1.0 - 0.1 * exp(-pow((lanePos - 0.5) / 0.12, 2.0)) * (0.6 + 0.4 * big.r) * inLanes;   // the oil strip
        float byKerb = smoothstep(gHw - 0.8, gHw, abs(p.x));
        ao *= 1.0 - 0.18 * byKerb;
        alb = mix(alb, vec3(0.2, 0.17, 0.13) * (0.8 + 0.4 * a.r), byKerb * 0.45 * smoothstep(0.35, 0.7, mid.g + 0.3)); // gutter dust
      }
      float aa = max(fwidth(p.x), fwidth(p.y)) * 0.75 + 0.004;
      vec2 m = markings(p, aa);
      // paint worn where the tyres run: thin, chipped
      float wear = 0.62 + 0.38 * smoothstep(0.3, 0.6, texture2D(uGrit, q / vec2(0.9, 2.5)).r);
      alb = mix(alb, vec3(0.78, 0.77, 0.72), m.x * wear);
      alb = mix(alb, vec3(0.8, 0.55, 0.1), m.y * wear);
      spec += 0.05 * max(m.x, m.y);
    }
  } else if (gType == T_SIDEWALK) {
    // pale warm slabs, worn: mottled, stained, the joints filled with dirt, chips and grit
    vec4 st = texture2D(uGrit, q / 4.3 + 0.4), sf = texture2D(uGrit, q / 0.6 + 0.8);
    vec4 sb = texture2D(uGrit, q / 11.0 + 0.9);
    alb = vec3(0.42, 0.4, 0.36) * (0.8 + 0.16 * texture2D(uGrit, q / 0.9).r + 0.14 * big.a + 0.16 * st.r + 0.14 * sb.r);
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
    alb = vec3(0.46, 0.43, 0.37) * (0.9 + 0.2 * texture2D(uGrit, q / 1.7).r);
    alb *= 1.0 - 0.15 * smoothstep(0.5, 0.8, texture2D(uGrit, q / 9.0 + 0.3).a);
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
    // decks, barriers, columns: pale warm concrete — form lines, water stains down the faces, soot under
    vec2 wq = vWorld.xz + gW;
    float tri = texture2D(uGrit, (wq + vWorld.yy * 0.7) / 3.0).r;
    alb = vec3(0.52, 0.49, 0.44) * (0.88 + 0.16 * tri);
    float streak = texture2D(uGrit, vec2(dot(wq, vec2(0.71, 0.71)) / 0.8, vWorld.y / 9.0)).r;
    float face = step(fn.y, 0.5) * step(-0.5, fn.y);
    alb *= 1.0 - 0.16 * smoothstep(0.5, 0.8, streak) * face;
    float form = abs(fract(vWorld.y / 1.2) - 0.5);                                    // the forms' lines
    alb *= 1.0 - 0.07 * (1.0 - smoothstep(0.0, 0.02, form)) * face * (1.0 - smoothstep(0.02, 0.08, foot));
    gloss = 10.0; spec = 0.02;
    ao = fn.y < -0.5 ? 0.5 : 1.0;                      // the undersides: in the deck's own shade
  } else if (abs(fn.y) < 0.5) {
    // the face of a road's edge where the ground falls away: a retaining wall
    float tri = texture2D(uGrit, (vWorld.xz + gW + vWorld.yy * 0.7) / 3.0).r;
    alb = vec3(0.52, 0.49, 0.44) * (0.88 + 0.14 * tri);
  } else {
    // where the asphalt ends without a kerb: a crumbled edge into gravel and dust
    alb = vec3(0.42, 0.34, 0.24) * (0.85 + 0.3 * texture2D(uGrit, (vWorld.xz + gW) / 0.7).r);
  }
  float tl = treeLit(vWorld);
  vec3 col = shade(vWorld, alb, n, ao * mix(0.85, 1.0, tl), shadow * tl, gloss, spec);
  gl_FragColor = vec4(finishL(applyAir(col, vWorld)), 1.0);
}
`
