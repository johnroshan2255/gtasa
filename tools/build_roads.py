#!/usr/bin/env python3
"""Los Santos' roads as real geometry on the bare terrain.

From the SA vehicle path nodes (data/roads/ls_roads.json):
  - the node graph is split into CHAINS between junctions (nodes where 3+ roads meet);
  - a chain with a parallel partner 6–26 m to one side is a ONE-WAY CARRIAGEWAY of a divided
    road (SA lays one node line per direction on boulevards and freeways): 2 lanes (3 on a
    freeway), the sidewalk on its outer side, half a raised median on its inner side;
    a chain without one is a TWO-WAY street: 4 lanes, double yellow, sidewalks both sides;
  - chains are smoothed (centripetal Catmull-Rom) and resampled by curvature (≤ 6 m apart);
  - each chain is trimmed back from its junctions far enough that neighbouring kerbs clear,
    and every junction gets an asphalt polygon with ROUNDED KERB CORNERS (quadratic curves
    between the kerb lines of angularly adjacent roads) and corner sidewalks;
  - cross-sections are real 3D: asphalt, a 15 cm kerb face, the sidewalk slab, an outer lip.

Heights follow R = the bare ground blurred over ~2.5 m (the road's own smooth profile); the
terrain under every road and sidewalk is carved to R − 0.12 m so it never pokes through.

DIRT (overhill's way): SA's low-traffic lanes up in the hills and the footpaths over open hill country
are not geometry — the ground is graded under them and public/terrain/dirt.png holds the distance to
the nearest one (R, 0…12 m) and its half width (G, 0…6 m); the terrain shader paints them.

Out: public/roads/roads.bin + roads.json  (tiles of 256 m: vertices + uint32 indices)
     public/terrain/dirt.png               the dirt field
     data/heightmap/ls_ground_u16.png       the graded, carved ground (meta["terrain"]["file"] → it)
Vertex: x y z | u v (metres: across, along — or world x z) | type hw flags len | dir x z
"""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
HM, OUT = ROOT / "data/heightmap", ROOT / "public/roads"
TILE = 256.0
KERB = 0.15            # kerb height (m)
LIP = 0.3              # outer edges drop this far below the road (hides seams)
CARVE = 0.12           # the ground sits this far under the road
SIDEWALK = 3.0
LANE = 3.1
T_ROAD, T_JUNCTION, T_KERB, T_SIDEWALK, T_MEDIAN, T_EDGE, T_CONCRETE, T_TUNNEL = 0, 1, 2, 3, 4, 5, 6, 7
TUNNEL = 5.0           # m of ground over a road (SA's node z under the bare earth): it runs in a tunnel
PORTAL = 5.5           # a tunnel's clear height at its portal
# ROADS AT SA's HEIGHTS (docs/PLAN_roads.md Phase A): every road follows its path nodes' z
ELEV_MIN = 1.0         # m above the bare ground: the road is off the ground (fill or structure)
DECK = 1.8             # a deck's depth under the road surface (slab + girder)
CLEAR = 5.5            # clearance from which a deck stands on columns (below it: walled fill)
PARAPET = 0.85         # the concrete barrier along a deck's edges
PIER_EVERY = 32.0      # m between columns along a deck
LOOP_FILL = 3500.0     # m²: a closed loop smaller than this is a cul-de-sac — paved all over
F_TWOWAY, F_XSTART, F_XEND, F_INNER_POS, F_INNER_NEG = 1, 2, 4, 8, 16
STRIDE = 11


class Ground:
    def __init__(self):
        meta = json.loads((HM / "ls_meta.json").read_text())
        t = meta["terrain"]
        bare = t.get("bare_file", t["file"])
        self.meta, self.t = meta, t
        self.bare_file = bare
        self.g = np.asarray(Image.open(HM / bare)).astype(np.float32) / 100 - t["offset_m"]
        self.H, self.W = self.g.shape
        self.R = ndi.gaussian_filter(self.g, 2.5)
        self.x0, self.z0 = -(self.W - 1) / 2, -(self.H - 1) / 2

    def sa_to_world(self, x, y):
        col = x - self.meta["world_x_west"]
        row = self.meta["world_y_north"] - y
        return col + self.x0, row + self.z0

    def r(self, x, z):
        """road surface height at world (x, z), arrays ok"""
        x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
        out = ndi.map_coordinates(self.R, [np.atleast_1d(z) - self.z0, np.atleast_1d(x) - self.x0],
                                  order=1, mode="nearest")
        return out.reshape(x.shape)


# ---------------------------------------------------------------- the graph and its chains
def load_graph(G: Ground, peds=False):
    """vehicle (or, peds=True, footpath) node graph: positions (world xz), adj[a][b] = (kind, traffic),
    and each node's height (SA's z: the road surface)"""
    segs = json.loads((ROOT / "data/roads/ls_roads.json").read_text())["seg"]
    ids, pos, hz = {}, [], []
    adj = defaultdict(dict)
    for xa, ya, za, xb, yb, zb, kind, traffic in segs:
        if (kind == 3) != peds:
            continue
        ks = []
        for x, y, z in ((xa, ya, za), (xb, yb, zb)):
            k = (round(x, 2), round(y, 2))
            if k not in ids:
                ids[k] = len(pos)
                pos.append(G.sa_to_world(x, y))
                hz.append(z)
            ks.append(ids[k])
        a, b = ks
        if a != b:
            adj[a][b] = (kind, traffic)
            adj[b][a] = (kind, traffic)
    return np.array(pos, np.float64), adj, np.array(hz, np.float64)


def chains_of(adj):
    seen, chains = set(), []
    def walk(a, b):
        path, kinds = [a, b], [adj[a][b]]
        seen.add((a, b)); seen.add((b, a))
        while len(adj[b]) == 2:
            nxt = [c for c in adj[b] if c != path[-2]]
            if not nxt:
                break
            c = nxt[0]
            if (b, c) in seen:
                break
            seen.add((b, c)); seen.add((c, b))
            kinds.append(adj[b][c])
            path.append(c)
            b = c
        ks = [k for k, _ in kinds]
        ts = [t for _, t in kinds]
        return path, max(set(ks), key=ks.count), float(np.mean([t > 0 for t in ts]))
    for a in adj:
        if len(adj[a]) != 2:
            for b in adj[a]:
                if (a, b) not in seen:
                    chains.append(walk(a, b))
    for a in adj:                           # loops with no junction at all
        for b in adj[a]:
            if (a, b) not in seen:
                chains.append(walk(a, b))
    return chains



# ---------------------------------------------------------------- dirt or paved
RELIEF_HILL = 9.0      # m of relief within 60 m: hill country
URBAN_MAX = 0.10       # share of the land within ~80 m that was buildings


class Country:
    """what the land is like round a point: how hilly (relief) and how built-up it was (the removed mask)"""
    def __init__(self, G: Ground):
        self.G = G
        self.relief = ndi.maximum_filter(G.g, 61) - ndi.minimum_filter(G.g, 61)
        rem = np.asarray(Image.open(HM / "ls_removed.png")) > 127
        sea = G.g < 0.2
        self.urban = ndi.uniform_filter(rem.astype(np.float32), 81)
        self.sea = sea

    def at(self, img, P):
        c = np.clip(np.round(P[:, 0] - self.G.x0).astype(int), 0, self.G.W - 1)
        r = np.clip(np.round(P[:, 1] - self.G.z0).astype(int), 0, self.G.H - 1)
        return img[r, c]

    def wild(self, P, relief=RELIEF_HILL, urban=URBAN_MAX):
        """share of the points of P in hill country with no buildings near"""
        return float(np.mean((self.at(self.relief, P) > relief) & (self.at(self.urban, P) < urban)
                             & ~self.at(self.sea, P)))


def classify(G: Ground, C: Country, pos, raw, ppos, praw):
    """DIRT ROADS: SA's low-traffic lanes (node flags' traffic level 1-3) up in the hills — a chain's
    median relief > 8 m within 60 m, few buildings round it (< 20 %), above the beach (> 9 m);
    TRAILS: footpath chains up in open hill country (no buildings, off the beach) ≥ 10 m from any road"""
    dirt = []
    for path, kind, low in raw:
        P = catmull(pos[path], 2.0)
        dirt.append(kind in (0, 2) and low >= 0.5
                    and np.median(C.at(C.relief, P)) > 8.0
                    and np.median(C.at(C.urban, P)) < 0.2
                    and np.median(C.at(G.g, P)) > 9.0)
    paved_pts = np.vstack([catmull(pos[path], 2.0) for (path, kind, low), d in zip(raw, dirt) if not d])
    tree = cKDTree(paved_pts)
    near_sea = ndi.distance_transform_edt(~C.sea) < 40
    trails = []
    for path, kind, low in praw:
        P = catmull(ppos[path], 2.0)
        if len(P) < 2 or arclen(P)[-1] < 12:
            continue
        ok = ((tree.query(P)[0] > 10.0) & (C.at(C.urban, P) < 0.1) & ~C.at(near_sea, P)
              & (C.at(G.g, P) > 6.0))
        if np.mean(ok) >= 0.7 and np.median(C.at(C.relief, P)) > 6.0:
            trails.append(P)
    return dirt, trails


# ---------------------------------------------------------------- curves
def catmull(P: np.ndarray, step=1.0) -> np.ndarray:
    """centripetal Catmull-Rom through P (n x 2), sampled about every `step` metres"""
    if len(P) < 3:
        n = max(2, int(np.linalg.norm(P[-1] - P[0]) / step) + 1)
        t = np.linspace(0, 1, n)[:, None]
        return P[0] * (1 - t) + P[-1] * t
    Q = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        t0 = 0.0
        t1 = t0 + max(np.linalg.norm(p1 - p0), 1e-3) ** 0.5
        t2 = t1 + max(np.linalg.norm(p2 - p1), 1e-3) ** 0.5
        t3 = t2 + max(np.linalg.norm(p3 - p2), 1e-3) ** 0.5
        n = max(2, int(np.linalg.norm(p2 - p1) / step) + 1)
        for t in np.linspace(t1, t2, n)[:-1 if i < len(Q) - 3 else None]:
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.array(out)


def arclen(P):
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def cut(P, s0, s1):
    """the part of polyline P between arc lengths s0 and s1"""
    s = arclen(P)
    keep = (s > s0) & (s < s1)
    a = np.array([np.interp(s0, s, P[:, 0]), np.interp(s0, s, P[:, 1])])
    b = np.array([np.interp(s1, s, P[:, 0]), np.interp(s1, s, P[:, 1])])
    return np.vstack([a, P[keep], b])


def decimate(P, max_gap=6.0, max_turn=math.radians(3), h=None, max_dev=0.04, index=False):
    """keep the fewest points of the (1 m) polyline P: a new one at least every max_gap metres,
    wherever it turns more than max_turn, and — given h, the road's height along P — wherever
    skipping on would leave the straight run off the height by more than max_dev (the ground
    never shows through between vertices)"""
    keep = [0]
    def tang(i):
        j0, j1 = max(i - 1, 0), min(i + 1, len(P) - 1)
        d = P[j1] - P[j0]
        return d / (np.linalg.norm(d) + 1e-9)
    t_last = tang(0)
    s = arclen(P)
    for i in range(1, len(P) - 1):
        k0 = keep[-1]
        split = s[i + 1] - s[k0] > max_gap or math.acos(np.clip(tang(i) @ t_last, -1, 1)) > max_turn
        if not split and h is not None and i + 1 - k0 > 1:
            # the chord from the last kept point to the next one, against the heights between
            w = (s[k0:i + 2] - s[k0]) / max(s[i + 1] - s[k0], 1e-6)
            split = np.max(np.abs(h[k0] + (h[i + 1] - h[k0]) * w - h[k0:i + 2])) > max_dev
        if split:
            keep.append(i); t_last = tang(i)
    keep.append(len(P) - 1)
    return np.array(keep) if index else P[keep]


def tangents(P):
    d = np.zeros_like(P)
    d[1:-1] = P[2:] - P[:-2]
    d[0], d[-1] = P[1] - P[0], P[-1] - P[-2]
    return d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-9)



# ---------------------------------------------------------------- grading and the dirt field
DIRT_HW, TRAIL_HW = 3.0, 1.1     # half widths of a dirt road and a trail (m)
FIELD_MAX = 12.0                 # the dirt field holds distances up to this (m)


def nearest_line(G: Ground, lines):
    """for every 1 m texel: the nearest centre-line point of `lines` ([(P n×2 world xz, hw, sigma)])
    — its distance (m), its profile height, its half width. The profile is the ground along the
    line smoothed over `sigma` metres of it (so a road climbs a hill in one even grade, level across)."""
    pts, hs, ws = [], [], []
    for line in lines:
        P, hw, sig = line[:3]
        prof = line[3] if len(line) > 3 else None           # an explicit height along P (SA's road)
        Q = catmull(P, 0.5) if len(P) > 1 else P
        if len(Q) < 2:
            continue
        if prof is not None:
            g = np.interp(arclen(Q) * arclen(P)[-1] / max(arclen(Q)[-1], 1e-6), arclen(P), prof)
        else:
            g = ndi.map_coordinates(G.g, [Q[:, 1] - G.z0, Q[:, 0] - G.x0], order=1, mode="nearest")
            if len(Q) > 8:
                g = ndi.gaussian_filter1d(g, sig / 0.5, mode="nearest")
        pts.append(Q); hs.append(g); ws.append(np.full(len(Q), hw))
    Q, hs, ws = np.vstack(pts), np.concatenate(hs), np.concatenate(ws)
    c = np.clip(np.round(Q[:, 0] - G.x0).astype(int), 0, G.W - 1)
    r = np.clip(np.round(Q[:, 1] - G.z0).astype(int), 0, G.H - 1)
    idx = np.full((G.H, G.W), -1, np.int64)
    idx[r, c] = np.arange(len(Q))
    _, (ri, ci) = ndi.distance_transform_edt(idx < 0, return_indices=True)
    k = idx[ri, ci]
    yy, xx = np.mgrid[0:G.H, 0:G.W]
    d = np.hypot(xx + G.x0 - Q[k, 0], yy + G.z0 - Q[k, 1]).astype(np.float32)
    return d, hs[k].astype(np.float32), ws[k].astype(np.float32)


def grade(G: Ground, lines, bank=6.0):
    """the ground under every line set to its profile across hw (+0.6 m), blended back to the land
    over `bank` metres — overhill's graded tracks (cut into a hillside, built up over a hollow)"""
    d, hp, hw = nearest_line(G, lines)
    # (a deep cut or a high fill gets a steep bank — a retaining wall — not a 6 m slope over everything)
    depth = ndi.gaussian_filter(np.abs(hp - G.g), 4.0)      # (smoothed: the bank changes gradually)
    bk = bank - (bank - 1.5) * np.clip((depth - 1.0) / 2.0, 0, 1)
    w = 1.0 - np.clip((d - hw - 0.6) / bk, 0, 1)
    w = w * w * (3 - 2 * w)
    G.g = np.where(w > 0, G.g * (1 - w) + hp * w, G.g).astype(np.float32)
    G.R = ndi.gaussian_filter(G.g, 1.2)



def grade_paved(G: Ground, strips, bank=6.0):
    """the ground under every paved road that lies on it: its WHOLE width (asphalt, sidewalks, +1 m)
    held at the road's own height — no neighbour's cutting may take it — and blended back to the land
    beyond over `bank` metres (steep, a retaining wall, where the cut or the fill is deep). Where two
    footprints overlap at different heights the lower one wins (the ground never comes up through a road)."""
    im = Image.new("F", (G.W, G.H), 1e4)
    dr = ImageDraw.Draw(im)
    for poly, y in sorted(strips, key=lambda t: -t[1]):
        dr.polygon([(float(x - G.x0), float(z - G.z0)) for x, z in poly], fill=float(y))
    hard = np.asarray(im)
    M = hard < 1e3
    d, (ri, ci) = ndi.distance_transform_edt(~M, return_indices=True)
    hp = hard[ri, ci]
    sdep = ndi.gaussian_filter(hp - G.g, 4.0)             # + the road is above the land (a fill), - cut
    depth = np.abs(sdep)
    bk_cut = bank - (bank - 2.5) * np.clip((depth - 1.0) / 2.0, 0, 1)    # a deep cut: a steep face
    bk_fill = np.clip(1.5 * depth, bank, 14.0)                            # a fill: an earth bank, 1 : 1.5
    bk = np.where(sdep > 0, bk_fill, bk_cut)
    w = 1.0 - np.clip(d / bk, 0, 1)
    w = w * w * (3 - 2 * w)
    blend = G.g * (1 - w) + hp * w
    # (the banks smoothed a little: a cutting's face reads as one slope, not a 1 m sawtooth)
    near = (d > 0) & (d < 14)
    blend = np.where(near, ndi.gaussian_filter(blend, 1.0), blend)
    G.g = np.where(M, hard, blend).astype(np.float32)
    G.R = ndi.gaussian_filter(G.g, 1.2)
    return M


def inside_poly(Q, P):
    """which points Q (m×2) lie inside the polygon P (n×2) — even-odd ray casting"""
    x, z = Q[:, 0][:, None], Q[:, 1][:, None]
    ax, az = P[:, 0][None, :], P[:, 1][None, :]
    bx, bz = np.roll(P[:, 0], -1)[None, :], np.roll(P[:, 1], -1)[None, :]
    cross = ((az > z) != (bz > z)) & (x < (bx - ax) * (z - az) / (bz - az + 1e-12) + ax)
    return (cross.sum(1) % 2) == 1


def seg_dist(Q, P):
    """each point of Q to the nearest edge of the closed polygon P"""
    A, B = P[None, :, :], np.roll(P, -1, 0)[None, :, :]
    d = B - A
    t = np.clip(np.sum((Q[:, None, :] - A) * d, 2) / (np.sum(d * d, 2) + 1e-12), 0, 1)
    return np.min(np.linalg.norm(Q[:, None, :] - (A + d * t[..., None]), axis=2), 1)


def densify(ring, step):
    """the closed ring with every edge longer than `step` cut into pieces"""
    out = []
    for a_, b_ in zip(ring, np.roll(ring, -1, 0)):
        n = max(1, int(math.ceil(np.linalg.norm(b_ - a_) / step)))
        out += [a_ + (b_ - a_) * k / n for k in range(n)]
    return np.array(out)


def plate(ring, step=3.0):
    """a junction plate's points and triangles: its ring plus interior points every `step` metres,
    Delaunay-triangulated and clipped to the ring — a smooth surface where the roads meet on a slope,
    never a fan of long thin triangles"""
    from scipy.spatial import Delaunay
    lo, hi = ring.min(0), ring.max(0)
    gx, gz = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    G_ = np.stack([gx.ravel(), gz.ravel()], 1)
    if len(G_):
        G_ = G_[inside_poly(G_, ring)]
        if len(G_):
            G_ = G_[seg_dist(G_, ring) > step * 0.45]
    pts = np.vstack([ring, G_]) if len(G_) else ring
    if len(pts) < 4:
        return pts, ear_clip(ring)
    try:
        D = Delaunay(pts)
    except Exception:
        return ring, ear_clip(ring)
    tri = D.simplices
    cen = pts[tri].mean(1)
    keep = inside_poly(cen, ring)
    # (and no triangle across a concave notch: every edge's midpoint inside too)
    for a_, b_ in ((0, 1), (1, 2), (2, 0)):
        mid = (pts[tri[:, a_]] + pts[tri[:, b_]]) / 2
        keep &= inside_poly(mid, ring) | (seg_dist(mid, ring) < 0.05)
    tri = tri[keep]
    if not len(tri):
        return ring, ear_clip(ring)
    return pts, [tuple(t) for t in tri]


def ear_clip(P):
    """triangles (index triples) of a simple polygon P (n×2), concave or not; a polygon that isn't
    simple (its edges crossing) gets the triangles it can and a fan for the rest"""
    n = len(P)
    idx = list(range(n))
    area = 0.5 * sum(P[i, 0] * P[(i + 1) % n, 1] - P[(i + 1) % n, 0] * P[i, 1] for i in range(n))
    if area < 0:
        idx.reverse()
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    def inside(p, a, b, c):
        return cross(a, b, p) >= 0 and cross(b, c, p) >= 0 and cross(c, a, p) >= 0
    tris, guard = [], 0
    while len(idx) > 3 and guard < 4 * n:
        guard += 1
        m = len(idx)
        for k in range(m):
            i0, i1, i2 = idx[k - 1], idx[k], idx[(k + 1) % m]
            a, b, c = P[i0], P[i1], P[i2]
            if cross(a, b, c) <= 1e-9:
                continue
            if any(inside(P[j], a, b, c) for j in idx if j not in (i0, i1, i2)):
                continue
            tris.append((i0, i1, i2))
            idx.pop(k)
            break
        else:
            break
    if len(idx) == 3:
        tris.append(tuple(idx))
    elif len(idx) > 3:
        tris += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
    return tris

# ---------------------------------------------------------------- heights from SA
def grade_limit(h, C, g=0.25):
    """h along a chain (points C, n×2) held to at most g rise per metre: the mean of the highest
    g-limited curve under h and the lowest one over it — unchanged where h is gentle already"""
    h = np.asarray(h, np.float64)
    if len(h) < 3:
        return h
    ds = np.maximum(np.linalg.norm(np.diff(C, axis=0), axis=1), 1e-3) * g
    lw, up = h.copy(), h.copy()
    for i in range(1, len(h)):
        lw[i] = min(lw[i], lw[i - 1] + ds[i - 1]); up[i] = max(up[i], up[i - 1] - ds[i - 1])
    for i in range(len(h) - 2, -1, -1):
        lw[i] = min(lw[i], lw[i + 1] + ds[i]); up[i] = max(up[i], up[i + 1] - ds[i])
    return (lw + up) / 2


def profile(G: Ground, C3, force=(), h=None):
    """C3 (n×3: x, z, SA node height) along a chain at ~1 m → (h, w): h the road's height from SA's
    nodes (lightly smoothed), w 0 where the road lies on the bare ground … 1 where it is off it
    (an embankment or a structure), eased over a few metres so the road never steps; h: heights
    worked out already (the junctions levelled), used as they are"""
    given = h is not None
    h = C3[:, 2].astype(np.float64) if h is None else np.asarray(h, np.float64)
    if len(h) > 8 and not given:
        h = ndi.gaussian_filter1d(h, 3.0, mode="nearest")
        # (SA links a few nodes nearly straight up or down — a ramp out of the river channel climbs 4 m
        # in 4 m: no road is that steep; where it is steeper than 25 % the climb is spread out)
        h = grade_limit(h, C3[:, :2], 0.25)
        h = grade_limit(ndi.gaussian_filter1d(h, 1.5, mode="nearest"), C3[:, :2], 0.25)
    g = ndi.map_coordinates(G.g, [C3[:, 1] - G.z0, C3[:, 0] - G.x0], order=1, mode="nearest")
    up = (h - g) > ELEV_MIN
    up = ndi.binary_opening(up, np.ones(7, bool))          # (under 7 m: a dip in the ground, not a deck)
    # (never more than CLEAR over the land: an EMBANKMENT — the ground is built up under it, earth banks
    # down to the land — not a walled structure; a bridge is what stands higher, or over another road)
    for i0, i1 in runs(up):
        if float(np.max(h[i0:i1] - g[i0:i1])) < CLEAR:
            up[i0:i1] = False
    for i in force:                                        # over another road: a structure, ±25 m
        up[max(i - 25, 0):i + 26] = True
    up = ndi.binary_dilation(up, np.ones(9, bool))         # the ramp down starts on the ground
    w = ndi.gaussian_filter1d(up.astype(np.float64), 2.5, mode="nearest") if len(h) > 1 else up * 1.0
    return h, np.clip((w - 0.05) / 0.9, 0, 1)


def simple(P):
    """does the closed polygon P (n×2) have no two edges crossing?"""
    n = len(P)
    A, B = P, np.roll(P, -1, 0)
    for i in range(n):
        for k in range(i + 2, n):
            if i == 0 and k == n - 1:
                continue
            if seg_cross(A[i], B[i], A[k], B[k]) is not None:
                return False
    return True


def seg_cross(p, p2, q, q2):
    """the parameters (t, u) where segments p→p2 and q→q2 cross, or None"""
    r, s_ = p2 - p, q2 - q
    den = r[0] * s_[1] - r[1] * s_[0]
    if abs(den) < 1e-9:
        return None
    d = q - p
    t = (d[0] * s_[1] - d[1] * s_[0]) / den
    u = (d[0] * r[1] - d[1] * r[0]) / den
    return (t, u) if 0 < t < 1 and 0 < u < 1 else None


def hull(P):
    """convex hull of points P (n×2), counter-clockwise (monotone chain)"""
    pts = sorted(set(map(tuple, np.round(P, 4))))
    if len(pts) < 3:
        return np.array(pts)
    def cr(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def grade_separations(curves3, tuns, step=3):
    """GRADE SEPARATION (PLAN_roads.md Phase A.3): every place two roads cross in plan with no shared
    node and more than 4 m apart in height. Returns, per chain, the sample indices where it is the
    UPPER road of such a crossing (it must stand on a structure there), and the count."""
    segs = []
    for ci, c in enumerate(curves3):
        idx = np.unique(np.r_[np.arange(0, len(c), step), len(c) - 1])
        for a, b in zip(idx[:-1], idx[1:]):
            segs.append((ci, a, b))
    S = np.array(segs)
    A = np.array([curves3[ci][a, :2] for ci, a, _ in segs])
    B = np.array([curves3[ci][b, :2] for ci, _, b in segs])
    tree = cKDTree((A + B) / 2)
    reach = float(np.max(np.linalg.norm(B - A, axis=1)))
    force = defaultdict(list)
    n = 0
    for i, k in tree.query_pairs(reach + 0.5):
        ci, ck = S[i, 0], S[k, 0]
        if ci == ck:
            continue
        x = seg_cross(A[i], B[i], A[k], B[k])
        if x is None:
            continue
        t, u = x
        hi = curves3[ci][S[i, 1], 2] * (1 - t) + curves3[ci][S[i, 2], 2] * t
        hk = curves3[ck][S[k, 1], 2] * (1 - u) + curves3[ck][S[k, 2], 2] * u
        if abs(hi - hk) <= 4.0:
            continue
        lo_c, lo_s = (ck, S[k, 1]) if hi > hk else (ci, S[i, 1])
        if tuns[lo_c][min(lo_s, len(tuns[lo_c]) - 1)]:
            continue                                          # the lower road is in a tunnel: no bridge
        n += 1
        if hi > hk:
            force[ci].append(int(round(S[i, 1] + (S[i, 2] - S[i, 1]) * t)))
        else:
            force[ck].append(int(round(S[k, 1] + (S[k, 2] - S[k, 1]) * u)))
    return force, n


def tunnel_mask(G: Ground, C3):
    """where a chain runs deep under the bare ground (more than TUNNEL m: under the airport terminal,
    under a plaza): no cutting, nothing drawn; it surfaces through a portal"""
    h = C3[:, 2].astype(np.float64)
    if len(h) > 8:
        h = ndi.gaussian_filter1d(h, 3.0, mode="nearest")
    g = ndi.map_coordinates(G.g, [C3[:, 1] - G.z0, C3[:, 0] - G.x0], order=1, mode="nearest")
    t = (g - h) > TUNNEL
    # (padded with its end values: a tunnel reaching a junction stays a tunnel right up to it)
    t = np.pad(t, 40, mode="edge")
    t = ndi.binary_opening(t, np.ones(9, bool))            # (a dip under 9 m long is not a tunnel)
    t = ndi.binary_closing(t, np.ones(61, bool))           # (nor is a gap under 60 m between two: no pits)
    t = t[40:-40]
    # a SHORT STEEP DROP into a tunnel (SA links the plaza straight down to the roads under the
    # terminal, 16 m in 16 m): no portal there, it would only dig a crater — the tunnel starts at the top
    sunk = (g - h) > 1.0
    for i0, i1 in runs(sunk & ~t):
        if i1 - i0 < 30 and ((i0 > 0 and t[i0 - 1]) or (i1 < len(t) and t[i1])):
            t[i0:i1] = True
    # (nor a few metres left over at a chain's end, between its junction and the tunnel: a stray stub)
    if t.any():
        for i0, i1 in runs(~t):
            if i1 - i0 < 30 and (i0 == 0 or i1 == len(t)):
                t[i0:i1] = True
    return t


def runs(mask):
    """[(i0, i1)] of the True runs of a 1D mask (i1 exclusive)"""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(np.int8))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ---------------------------------------------------------------- mesh writer
class MeshBuf:
    def __init__(self):
        self.v, self.i = [], []
        self.bury, self.buried = False, set()        # vertices underground (in a tunnel): dropped at the end

    def vert(self, x, y, z, u, v, typ, hw, flags, ln, dx, dz):
        self.v.append((x, y, z, u, v, typ, hw, flags, ln, dx, dz))
        if self.bury:
            self.buried.add(len(self.v) - 1)
        return len(self.v) - 1

    def tri(self, a, b, c):
        # wind every triangle to face up (or outward for walls: callers order those)
        self.i.append((a, b, c))

    def tri_up(self, a, b, c):
        va, vb, vc = self.v[a], self.v[b], self.v[c]
        cr = (vb[2] - va[2]) * (vc[0] - va[0]) - (vb[0] - va[0]) * (vc[2] - va[2])
        self.i.append((a, b, c) if cr > 0 else (a, c, b))


def strip(buf: MeshBuf, rows, close_up=True):
    """rows: list over samples of lists of vertex ids (same length); quads between rows"""
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for k in range(len(r0) - 1):
            a, b, c, d = r0[k], r0[k + 1], r1[k], r1[k + 1]
            if close_up:
                buf.tri_up(a, c, b); buf.tri_up(b, c, d)
            else:
                buf.tri(a, c, b); buf.tri(b, c, d)


def wall(buf: MeshBuf, rows):
    """vertical faces: each row = [bottom, top]; wound both ways would z-fight, so wind to face
    away from the road centre by the caller's ordering (rows given left-to-right as seen from it)"""
    for r0, r1 in zip(rows[:-1], rows[1:]):
        a, b, c, d = r0[0], r0[1], r1[0], r1[1]
        buf.tri(a, b, c); buf.tri(b, d, c)
        buf.tri(a, c, b); buf.tri(b, c, d)        # both faces: kerbs seen from either side


def both(buf: MeshBuf, rows):
    """quads between rows, seen from both sides (decks' undersides, barriers' tops)"""
    for r0, r1 in zip(rows[:-1], rows[1:]):
        for k in range(len(r0) - 1):
            a, b, c, d = r0[k], r0[k + 1], r1[k], r1[k + 1]
            buf.tri(a, c, b); buf.tri(b, c, d)
            buf.tri(a, b, c); buf.tri(b, d, c)


def box(buf: MeshBuf, c, t, a, b, y0, y1):
    """a concrete box: centre c (xz), unit direction t, half lengths a along t and b across, y0…y1"""
    n = np.array([-t[1], t[0]])
    P = [c + t * a + n * b, c - t * a + n * b, c - t * a - n * b, c + t * a - n * b]
    lo = [buf.vert(p[0], y0, p[1], p[0], p[1], T_CONCRETE, 0, 0, 0, 1, 0) for p in P]
    hi = [buf.vert(p[0], y1, p[1], p[0], p[1], T_CONCRETE, 0, 0, 0, 1, 0) for p in P]
    for k in range(4):
        wall(buf, [[lo[k], hi[k]], [lo[(k + 1) % 4], hi[(k + 1) % 4]]])
    both(buf, [[hi[0], hi[1]], [hi[3], hi[2]]])
    both(buf, [[lo[0], lo[1]], [lo[3], lo[2]]])


def column(buf: MeshBuf, c, r, y0, y1, sides=10):
    """a round column (a prism of `sides`), radius r, from y0 up to y1"""
    ring = [c + r * np.array([math.cos(a), math.sin(a)]) for a in np.linspace(0, 2 * math.pi, sides + 1)]
    rows = [[buf.vert(p[0], y0, p[1], p[0], p[1], T_CONCRETE, 0, 0, 0, 1, 0),
             buf.vert(p[0], y1, p[1], p[0], p[1], T_CONCRETE, 0, 0, 0, 1, 0)] for p in ring]
    for r0, r1 in zip(rows[:-1], rows[1:]):
        buf.tri(r0[0], r0[1], r1[0]); buf.tri(r0[1], r1[1], r1[0])
        buf.tri(r0[0], r1[0], r0[1]); buf.tri(r0[1], r1[0], r1[1])


# ---------------------------------------------------------------- build
def main():
    G = Ground()
    C = Country(G)
    pos, adj_all, posz = load_graph(G)
    raw_all = chains_of(adj_all)
    ppos, padj, _ = load_graph(G, peds=True)
    dirt, trails = classify(G, C, pos, raw_all, ppos, chains_of(padj))
    dirt = [d and arclen(pos[r[0]])[-1] >= 60 for r, d in zip(raw_all, dirt)]
    dirt_curves = [catmull(pos[r[0]], 1.0) for r, d in zip(raw_all, dirt) if d]
    raw = [r for r, d in zip(raw_all, dirt) if not d]
    adj = defaultdict(dict)                     # the paved network alone (its junctions' degrees)
    for path, kind, _ in raw:
        for a, b in zip(path[:-1], path[1:]):
            adj[a][b] = adj[b][a] = kind
    print(f"{len(pos)} nodes, {len(raw)} paved chains, {len(dirt_curves)} dirt roads "
          f"({sum(arclen(c)[-1] for c in dirt_curves) / 1000:.1f} km), {len(trails)} trails "
          f"({sum(arclen(t)[-1] for t in trails) / 1000:.1f} km)")

    # partners: parallel lines 6–26 m to one side = a divided road's other carriageway
    # (only at the same level: a ramp climbing past a freeway, or a road under a deck, is not a partner)
    mids, mz, dirs, owner = [], [], [], []
    for ci, (path, kind, _) in enumerate(raw):
        P, Z = pos[path], posz[path]
        for a, b, za, zb in zip(P[:-1], P[1:], Z[:-1], Z[1:]):
            d = b - a
            L = np.linalg.norm(d)
            if L > 0.5:
                mids.append((a + b) / 2); mz.append((za + zb) / 2); dirs.append(d / L); owner.append(ci)
    mids, mz, dirs, owner = np.array(mids), np.array(mz), np.array(dirs), np.array(owner)
    tree = cKDTree(mids)
    side_votes = defaultdict(list)
    for k, (m, u) in enumerate(zip(mids, dirs)):
        for j in tree.query_ball_point(m, 28):
            if owner[j] == owner[k] or abs(u @ dirs[j]) < 0.96 or abs(mz[j] - mz[k]) > 1.5:
                continue
            v = mids[j] - m
            lat = u[0] * v[1] - u[1] * v[0]          # + : partner on the left normal's side
            if abs(v @ u) < 14 and 6 < abs(lat) < 26:
                side_votes[owner[k]].append(lat)
                break

    # specs per chain
    specs = []
    for ci, (path, kind, low) in enumerate(raw):
        P = pos[path]
        nseg = max(1, len(P) - 1)
        votes = side_votes.get(ci, [])
        carriage = kind in (0, 1) and len(votes) >= 0.4 * nseg
        if kind == 2:
            hw, lanes, two, swp, swn, inner = 3.0, 0, True, 0.0, 0.0, 0
        elif carriage:
            lanes = 3 if kind == 1 else 2
            hw = lanes * LANE / 2
            lat = float(np.median(votes))
            med = float(np.clip(abs(lat) / 2 - hw, 0, 5))
            med = med if med >= 0.6 else 0.0
            outer = 0.0 if kind == 1 else SIDEWALK
            inner = 1 if lat > 0 else -1                 # normal side the partner is on
            swp, swn = (med, outer) if inner > 0 else (outer, med)
            two = False
        else:
            # SA's node lines carry no lane counts: a busy street (full traffic) is 2 + 2 lanes, a
            # quiet one (lower traffic: Grove Street, the side streets) 1 + 1
            two = True
            lanes = 2 if (kind == 1 or low < 0.5) else 1
            hw = 2 * LANE if lanes == 2 else 4.0
            swp = swn = 0.0 if kind == 1 else SIDEWALK
            inner = 0
        specs.append(dict(kind=kind, hw=hw, lanes=lanes, two=two, swp=swp, swn=swn, inner=inner,
                          path=path, fill=0))
    print(f"  carriageways: {sum(1 for x in specs if not x['two'])}, two-way: {sum(1 for x in specs if x['two'])}"
          f" ({sum(1 for x in specs if x['two'] and x['lanes'] == 1)} of them quiet, 1 + 1 lanes)")

    # smooth every chain in plan AND height (SA's node z), then work out its trim at each junction end
    curves3 = [catmull(np.column_stack([pos[s["path"]], posz[s["path"]]]), 1.0) for s in specs]
    curves = [c[:, :2] for c in curves3]
    tuns = [tunnel_mask(G, c) for c in curves3]
    print(f"  in tunnels: {sum(float(t.sum()) for t in tuns) / 1000:.1f} km")
    force, nsep = grade_separations(curves3, tuns)
    profs = [profile(G, c, force.get(ci, ())) for ci, c in enumerate(curves3)]
    print(f"  grade separations (one road over another): {nsep}")
    up_km = sum(float(np.sum(np.linalg.norm(np.diff(c, axis=0), axis=1) * (w[1:] > 0.5))) for c, (_, w) in zip(curves, profs)) / 1000
    print(f"  off the ground (fill or structure): {up_km:.1f} km")

    ends = defaultdict(list)                 # junction node -> [(chain, at_start)]
    for ci, s in enumerate(specs):
        a, b = s["path"][0], s["path"][-1]
        if len(adj[a]) >= 3: ends[a].append((ci, True))
        if len(adj[b]) >= 3: ends[b].append((ci, False))

    def out_dir(ci, at_start, dist=6.0):
        C = curves[ci] if at_start else curves[ci][::-1]
        s = arclen(C)
        p = np.array([np.interp(min(dist, s[-1]), s, C[:, 0]), np.interp(min(dist, s[-1]), s, C[:, 1])])
        d = p - C[0]
        return d / (np.linalg.norm(d) + 1e-9)

    trim = defaultdict(float)                # (chain, at_start) -> metres
    jinfo = {}
    for j, lst in ends.items():
        # (a road that goes underground from this node is no arm of its junction: the plaza roads over
        # the airport terminal leave the same nodes as the tunnels under them, side by side)
        lst = [(ci, st) for ci, st in lst if not (tuns[ci][:8] if st else tuns[ci][-8:]).any()]
        items = []
        for ci, st in lst:
            d = out_dir(ci, st)
            s = specs[ci]
            # sidewalk on the outgoing-left (+n) and -n sides, seen leaving the junction
            n_pos = s["swp"] if st else s["swn"]
            n_neg = s["swn"] if st else s["swp"]
            items.append(dict(ci=ci, st=st, d=d, ang=math.atan2(d[1], d[0]), hw=s["hw"],
                              swl=n_pos, swr=n_neg))
        items.sort(key=lambda it: it["ang"])
        m = len(items)
        for k in range(m):
            a, b = items[k], items[(k + 1) % m]
            th = (b["ang"] - a["ang"]) % (2 * math.pi)
            if m == 1:
                continue
            need = (a["hw"] + a["swl"] + b["hw"] + b["swr"]) / 2 / math.tan(max(min(th, math.pi * 0.95), 0.25) / 2)
            need = float(np.clip(need + 4.5, 5.0, 34.0))   # (+ the kerb corner's radius, ~7 m)
            for it in (a, b):
                key = (it["ci"], it["st"])
                trim[key] = max(trim[key], need)
        jinfo[j] = items

    # LEVEL JUNCTIONS: on a hill the streets reach a junction at different heights; a plate stretched
    # between them is a steep tent. A real hillside crossing is nearly level and the streets ramp into
    # it: every road's height is held within 6 % of the node's height across the junction, and within
    # 22 % beyond it, then it carries on as SA has it
    GJ_IN, GJ_OUT = 0.06, 0.22
    GMAX = 0.25
    Hs, at_end = {}, {}
    for j, items in jinfo.items():
        if len(items) < 2:
            continue
        Hs[j] = float(np.median([float(profs[it["ci"]][0][0 if it["st"] else -1]) for it in items]))
        for it in items:
            at_end[(it["ci"], it["st"])] = j
    # (the junction heights solved together: no street between two junctions climbs over 25 % — two
    # junctions close together are brought to nearly one height, never joined by a wall-steep stub)
    links = []
    for ci in range(len(curves3)):
        ja, jb = at_end.get((ci, True)), at_end.get((ci, False))
        if ja is None or jb is None or ja == jb:
            continue
        L = arclen(curves[ci])[-1]
        ta, tb = trim[(ci, True)], trim[(ci, False)]
        md = GJ_IN * min(ta + tb, L) + GMAX * max(L - ta - tb, 0.0)
        links.append((ja, jb, md))
    for _ in range(300):
        moved = 0
        for ja, jb, md in links:
            d = Hs[ja] - Hs[jb]
            if abs(d) > md + 1e-3:
                e = (abs(d) - md) / 2 * np.sign(d)
                Hs[ja] -= e; Hs[jb] += e
                moved += 1
        if not moved:
            break
    cons = defaultdict(list)                # chain -> [(junction height, distance from that end, its trim)]
    nlev = 0
    for j, items in jinfo.items():
        if j not in Hs:
            continue
        Hj = Hs[j]
        nlev += 1
        for it in items:
            ci = it["ci"]
            sc_ = arclen(curves[ci])
            cons[ci].append((Hj, sc_ if it["st"] else sc_[-1] - sc_, trim[(ci, it["st"])]))
    lo_b = [np.full(len(c), -np.inf) for c in curves3]
    hi_b = [np.full(len(c), np.inf) for c in curves3]
    for ci, cl in cons.items():
        L = arclen(curves[ci])[-1]
        gout = GJ_OUT
        if len(cl) >= 2:
            # (a street climbing steeper than that between two junctions keeps the grade it needs)
            (H1, _, t1), (H2, _, t2) = cl[0], cl[1]
            need = (abs(H1 - H2) - GJ_IN * (t1 + t2)) / max(L - t1 - t2, 1.0)
            gout = float(np.clip(need * 1.05, GJ_OUT, GMAX * 1.05))
        for Hj, sd, t in cl:
            f = GJ_IN * np.minimum(sd, t) + gout * np.maximum(sd - t, 0)
            hi_b[ci] = np.minimum(hi_b[ci], Hj + f)
            lo_b[ci] = np.maximum(lo_b[ci], Hj - f)
    nchg = 0
    for ci, c in enumerate(curves3):
        if not np.isfinite(lo_b[ci]).any() and not np.isfinite(hi_b[ci]).any():
            continue
        h0 = profs[ci][0]
        lo, hi = lo_b[ci], hi_b[ci]
        hn = np.where(lo > hi, (lo + hi) / 2, np.clip(h0, lo, hi))
        if np.abs(hn - h0).max() > 0.05:
            hn = grade_limit(hn, c[:, :2], GMAX * 1.05)
            if len(hn) > 6:
                hn = grade_limit(ndi.gaussian_filter1d(hn, 1.5, mode="nearest"), c[:, :2], GMAX * 1.05)
            profs[ci] = profile(G, c, force.get(ci, ()), h=hn)
            nchg += 1
    print(f"  junctions levelled: {nlev}, roads re-graded into them: {nchg}")
    _dbg = []
    for ci, c in enumerate(curves3):
        hh = profs[ci][0]
        if len(hh) > 3:
            gr = np.abs(np.diff(hh)) / np.maximum(np.linalg.norm(np.diff(c[:, :2], axis=0), axis=1), 1e-3)
            k = int(np.argmax(gr))
            _dbg.append((round(float(gr[k]), 2), ci, round(float(c[k, 0] - G.x0 + G.meta["world_x_west"])), round(float(G.meta["world_y_north"] - (c[k, 1] - G.z0))),
                         round(float(arclen(c[:, :2])[-1])), k, round(float(np.abs(np.diff(c[:, 2])).max() if False else 0), 2),
                         at_end.get((ci, True)) is not None, at_end.get((ci, False)) is not None, bool(tuns[ci].any())))
    _dbg.sort(reverse=True)
    (ROOT / "data/roads/grade_dbg.json").write_text(json.dumps([list(map(lambda v: v if not isinstance(v, (np.bool_,)) else bool(v), d)) for d in _dbg[:40]]))
    for j, items in jinfo.items():
        m = len(items)
        # on a hill the roads leave a junction at different heights: a plate between their trimmed ends
        # would be steep and folded — the ends are drawn in toward the node (they meet at its height)
        # until the plate is no steeper than 15 %
        if m >= 2:
            def end_at(it, t):
                C3 = curves3[it["ci"]] if it["st"] else curves3[it["ci"]][::-1]
                hh = profs[it["ci"]][0] if it["st"] else profs[it["ci"]][0][::-1]
                sa_ = arclen(C3[:, :2])
                t = min(t, sa_[-1])
                return (np.array([np.interp(t, sa_, C3[:, 0]), np.interp(t, sa_, C3[:, 1])]), float(np.interp(t, sa_, hh)))
            for _ in range(8):
                ends_ = [end_at(it, trim[(it["ci"], it["st"])]) for it in items]
                steep = max((abs(ha - hb) / (np.linalg.norm(pa - pb) + 1.0)
                             for a_i, (pa, ha) in enumerate(ends_) for (pb, hb) in ends_[a_i + 1:]), default=0.0)
                if steep <= 0.15:
                    break
                for it in items:
                    key = (it["ci"], it["st"])
                    trim[key] = max(trim[key] * 0.7, it["hw"] + 1.0)

    # CUL-DE-SACS: a small closed loop (Grove Street's) is paved all over, its inner sidewalk dropped
    for s, C, (h, w) in zip(specs, curves, profs):
        if s["path"][0] != s["path"][-1] or len(C) < 8 or w.max() > 0.5 or np.ptp(h) > 1.5:
            continue                                    # (a loop climbing a hill is a hairpin, not a cul-de-sac)
        area = 0.5 * float(np.sum(C[:-1, 0] * C[1:, 1] - C[1:, 0] * C[:-1, 1]))
        if abs(area) < LOOP_FILL:
            s["fill"] = 1 if area > 0 else -1               # the +n side is inside when the loop runs CCW in xz
            if s["fill"] > 0: s["swp"] = 0.0
            else: s["swn"] = 0.0
    print(f"  cul-de-sacs paved: {sum(1 for s in specs if s['fill'])}")

    # GRADE the ground under every road that lies on it (paved, dirt, trail) — level across, along
    # SA's own road height (paved) or an even climb (dirt); never under a deck or an embankment
    lines = []
    for c, sp, (h, w), tn in zip(curves, specs, profs, tuns):
        for i0, i1 in runs((w < 0.5) & ~tn):
            if i1 - i0 >= 2:
                lines.append((c[i0:i1], sp["hw"] + max(sp["swp"], sp["swn"]) + 0.5, 6.0, h[i0:i1]))
    lines += [(c, DIRT_HW, 8.0) for c in dirt_curves] + [(t, TRAIL_HW, 4.0) for t in trails]
    # SUNKEN PITS with no road into them (courtyards, parking ramps and light wells whose buildings are
    # gone): small and deep, they read as craters — filled level with the ground round them
    rim = ndi.grey_closing(G.g, size=(41, 41))
    pit = (rim - G.g) > 2.0                      # (the sea and the channel are far bigger than a pit)
    lab, n = ndi.label(pit)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    # (a pit is kept only if a road goes DOWN into it: a road lower than the pit's rim runs through it)
    roadh = Image.new("F", (G.W, G.H), 1e4)
    drm = ImageDraw.Draw(roadh)
    segs_h = []
    for line in lines:
        P, hw = line[0], line[1]
        hp = line[3] if len(line) > 3 else ndi.map_coordinates(G.g, [P[:, 1] - G.z0, P[:, 0] - G.x0], order=1)
        for k in range(0, len(P) - 1, 2):
            k2 = min(k + 2, len(P) - 1)
            segs_h.append((float(max(hp[k], hp[k2])), [(float(x - G.x0), float(z - G.z0)) for x, z in P[k:k2 + 1]], int(2 * hw + 4)))
    for hh, pts, wd in sorted(segs_h, key=lambda t: -t[0]):
        drm.line(pts, fill=hh, width=wd)
    roadh = np.asarray(roadh)
    served = np.unique(lab[roadh < rim - 1.5])
    small = (size < 4000); small[0] = False; small[served] = False
    # (only what a removed building left: a natural hollow in the hills stays as SA has it)
    rem = ndi.binary_dilation(np.asarray(Image.open(HM / "ls_removed.png")) > 127, iterations=3)
    bshare = np.bincount(lab.ravel(), weights=rem.ravel(), minlength=n + 1) / np.maximum(size, 1)
    # (or anywhere in the city: a block where buildings stood all round — not out in the hills)
    urban = ndi.uniform_filter(rem.astype(np.float32), 151) > 0.12
    ushare = np.bincount(lab.ravel(), weights=urban.ravel(), minlength=n + 1) / np.maximum(size, 1)
    small &= (bshare > 0.5) | (ushare > 0.5)
    fill = ndi.binary_dilation(small[lab], iterations=2)
    G.g = np.where(fill, np.maximum(G.g, ndi.gaussian_filter(rim, 2.0)), G.g).astype(np.float32)
    G.R = ndi.gaussian_filter(G.g, 1.2)
    print(f"  sunken pits filled: {int(small.sum())}")
    bare_g = G.g.copy()
    dirt_lines = [(c, DIRT_HW, 8.0) for c in dirt_curves] + [(t, TRAIL_HW, 4.0) for t in trails]
    if dirt_lines:
        grade(G, dirt_lines)
    strips = []
    for ci_, (c, sp, (h, w), tn) in enumerate(zip(curves, specs, profs, tuns)):
        T_ = tangents(c); N_ = np.stack([-T_[:, 1], T_[:, 0]], 1)
        lw, rw = sp["hw"] + sp["swp"] + 1.0, sp["hw"] + sp["swn"] + 1.0
        L_, R_ = c + N_ * lw, c - N_ * rw
        # (a "deck" under 2 m over the land is no bridge: the ground is built up under it — except over
        # the road it crosses, ±12 m, where the gap is the point)
        gl = ndi.map_coordinates(G.g, [c[:, 1] - G.z0, c[:, 0] - G.x0], order=1, mode="nearest")
        near_x = np.zeros(len(c), bool)
        for i in force.get(ci_, ()):
            near_x[max(i - 12, 0):i + 13] = True
        ok = ((w < 0.5) | (((h - gl) < 2.0) & ~near_x)) & ~tn
        for k in range(len(c) - 1):
            if ok[k] and ok[k + 1]:
                strips.append((np.array([L_[k], L_[k + 1], R_[k + 1], R_[k]]), float(min(h[k], h[k + 1]))))
    grade_paved(G, strips)
    # THE DIRT FIELD (overhill's road field): R the distance to the nearest dirt road / trail centre,
    # G its half width — the terrain shader paints the earth, the ruts and the verges from it
    if dirt_curves or trails:
        d, _, hw = nearest_line(G, [(c, DIRT_HW, 8.0) for c in dirt_curves] + [(t, TRAIL_HW, 4.0) for t in trails])
    else:
        d, hw = np.full((G.H, G.W), FIELD_MAX, np.float32), np.zeros((G.H, G.W), np.float32)
    field = np.zeros((G.H, G.W, 4), np.uint8)
    field[..., 0] = np.round(np.clip(d / FIELD_MAX, 0, 1) * 255)
    field[..., 1] = np.round(np.clip(hw / 6.0, 0, 1) * 255)
    field[..., 3] = 255
    Path(ROOT / "public/terrain").mkdir(parents=True, exist_ok=True)
    Image.fromarray(field).save(ROOT / "public/terrain/dirt.png")

    buf = MeshBuf()
    tris_by_tile = defaultdict(list)       # we tile at the end by triangle centroid
    footprint = []                          # polygons (world xz) for the carve
    piers = []                              # column candidates along the decks
    surfaces = []                           # every piece of road (polygon, its lowest height): no column through one

    # every road's asphalt in plan (which road, its height): a sidewalk or median strip that would
    # lie over ANOTHER road's asphalt at the same level is dropped there (clustered short chains)
    for ci in range(len(specs)):
        L = arclen(curves[ci])[-1]
        t0, t1 = trim.get((ci, True), 0.0), trim.get((ci, False), 0.0)
        if L - t0 - t1 < 1.0:
            # too short between its junctions: shrink the trims to leave a stub
            k = max(L - 1.0, 0) / max(t0 + t1, 1e-6)
            trim[(ci, True)], trim[(ci, False)] = t0 * k, t1 * k
    lab_img, hgt_img = Image.new("I", (G.W, G.H), -1), Image.new("F", (G.W, G.H), 0.0)
    dli, dlh = ImageDraw.Draw(lab_img), ImageDraw.Draw(hgt_img)
    swl_img, swh_img = Image.new("I", (G.W, G.H), 1 << 30), Image.new("F", (G.W, G.H), 0.0)   # sidewalks: lowest chain id
    dsl, dsh = ImageDraw.Draw(swl_img), ImageDraw.Draw(swh_img)
    sw_polys = []
    for ci, s in enumerate(specs):
        C = curves[ci]
        L = arclen(C)[-1]
        Pc = cut(C, trim.get((ci, True), 0.0), L - trim.get((ci, False), 0.0))
        if len(Pc) < 2:
            continue
        hC, wC = profs[ci]
        sc = np.clip(arclen(Pc) + trim.get((ci, True), 0.0), 0, L)
        wc, hc = np.interp(sc, arclen(C), wC), np.interp(sc, arclen(C), hC)
        yc = hc
        T = tangents(Pc); N = np.stack([-T[:, 1], T[:, 0]], 1)
        lt, rt = Pc + N * (s["hw"] - 0.3), Pc - N * (s["hw"] - 0.3)
        for k in range(0, len(Pc) - 1):
            pts = [(float(x - G.x0), float(z - G.z0)) for x, z in (lt[k], lt[k + 1], rt[k + 1], rt[k])]
            dli.polygon(pts, fill=ci); dlh.polygon(pts, fill=float(yc[k]))
        for sg, sw in ((1, s["swp"]), (-1, s["swn"])):
            if sw <= 0:
                continue
            a_, b_ = Pc + N * sg * (s["hw"] + 0.3), Pc + N * sg * (s["hw"] + sw)
            for k in range(0, len(Pc) - 1):
                sw_polys.append((ci, [(float(x - G.x0), float(z - G.z0)) for x, z in (a_[k], a_[k + 1], b_[k + 1], b_[k])], float(yc[k])))
    for ci_, pts, y_ in sorted(sw_polys, key=lambda t: -t[0]):   # (drawn high id first: the lowest id wins)
        dsl.polygon(pts, fill=ci_); dsh.polygon(pts, fill=y_)
    asph_lab, asph_h = np.asarray(lab_img), np.asarray(hgt_img)
    sw_lab, sw_h = np.asarray(swl_img), np.asarray(swh_img)

    def over_other(ci, q, y):
        c, r = int(round(q[0] - G.x0)), int(round(q[1] - G.z0))
        if not (0 <= r < G.H and 0 <= c < G.W):
            return False
        o = asph_lab[r, c]
        if o >= 0 and o != ci and abs(asph_h[r, c] - y) < CLEAR:      # (over it in the open: an overpass, kept)
            return True
        # (two roads' sidewalks on the same strip — a divided road whose halves differ in height: one is kept)
        o = sw_lab[r, c]
        return o < ci and abs(sw_h[r, c] - y) < CLEAR

    # ---------------- ribbons
    capped = dropped = portals = 0
    skirt = []                              # the feet of road edges and walls: they reach the ground at the end
    portal_at = []
    for ci, s in enumerate(specs):
        C = curves[ci]
        L = arclen(C)[-1]
        t0 = trim.get((ci, True), 0.0)
        t1 = trim.get((ci, False), 0.0)
        Pc = cut(C, t0, L - t1)
        # SA's height along the cut road, and how far it is off the ground (w)
        hC, wC = profs[ci]
        sc = np.clip(arclen(Pc) + t0, 0, L)
        Sc = arclen(C)
        wc, hc = np.interp(sc, Sc, wC), np.interp(sc, Sc, hC)
        yc = hc                     # SA's road height: the ground is graded to the road, never the reverse
        ki = decimate(Pc, h=yc, index=True)
        tfull = np.interp(sc, Sc, tuns[ci].astype(float)) > 0.5
        edge_i = np.flatnonzero(np.diff(tfull.astype(np.int8)) != 0)
        ki = np.unique(np.r_[ki, edge_i, edge_i + 1])           # (a row right at every tunnel mouth)
        P, wv, hv = Pc[ki], wc[ki], hc[ki]
        tv = tfull[ki]
        if len(P) < 2 or tv.all():
            continue
        T = tangents(P)
        N = np.stack([-T[:, 1], T[:, 0]], 1)       # the +n side
        sv = arclen(P)
        length = float(sv[-1])
        flags = (F_TWOWAY if s["two"] else 0) | (s["lanes"] << 5)
        if s["inner"] > 0: flags |= F_INNER_POS
        if s["inner"] < 0: flags |= F_INNER_NEG
        city = s["kind"] == 0
        if city and len(adj[s["path"][0]]) >= 3: flags |= F_XSTART
        if city and len(adj[s["path"][-1]]) >= 3: flags |= F_XEND
        hw = s["hw"]
        across = np.linspace(-hw, hw, max(2, int(math.ceil(2 * hw / 3.0))) + 1)
        # under the road: the ground (as graded) at the centre, the clearance, how deep the sides go
        gv = ndi.map_coordinates(G.g, [P[:, 1] - G.z0, P[:, 0] - G.x0], order=1, mode="nearest")
        clear = hv - gv
        onposts = (wv > 0.5) & (clear >= CLEAR)
        depth = np.where(clear < CLEAR, np.maximum(clear + 0.6, LIP), DECK)
        depth = LIP + wv * (depth - LIP)

        # how tightly it turns at every row (signed: + turns toward +n): the inside of a hairpin may
        # reach no further across than the turn's own radius, or the road folds over itself
        th = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
        kap = np.gradient(th, sv + 1e-6 * np.arange(len(sv))) if len(P) > 2 else np.zeros(len(P))
        kap = ndi.maximum_filter1d(np.abs(kap), 3) * np.sign(kap)
        rmax = 0.85 / np.maximum(np.abs(kap), 1e-4)

        def at(i, off, lift):
            if off * kap[i] > 0 and abs(off) > rmax[i]:
                off = math.copysign(rmax[i], off)
            x, z = P[i] + N[i] * off
            return x, hv[i] + lift, z           # level across, at SA's height

        def V(x, y, z, u, i, typ=T_KERB):
            return buf.vert(x, y, z, u, sv[i], typ, hw, flags, length, T[i, 0], T[i, 1])

        asphalt_rows, side_rows, rail_rows = [], {+1: [], -1: []}, {+1: [], -1: []}
        for i in range(len(P)):
            buf.bury = bool(tv[i])
            row = []
            for off in across:
                x, y, z = at(i, off, 0.0)
                row.append(V(x, y, z, off, i, T_ROAD))
            asphalt_rows.append(row)
            for sg in (+1, -1):
                sw = s["swp"] if sg > 0 else s["swn"]
                typ = T_SIDEWALK if (sw >= 2.0 or (s["inner"] != sg and sw > 0)) else T_MEDIAN
                ids = []
                e = hw * sg
                if sw > 0:
                    # (over another road's asphalt: this row's strip folds away to nothing)
                    yi = at(i, e, 0.0)[1]
                    gone = any(over_other(ci, P[i] + N[i] * (e + sg * f * sw), yi) for f in (0.3, 0.7, 1.0))
                    swi, kb = (0.0, 0.0) if gone else (sw, KERB)
                    dropped += gone
                    x, y, z = at(i, e, 0.0); ids.append(V(x, y - 0.02, z, e, i))
                    x, y, z = at(i, e, kb); ids.append(V(x, y, z, e, i))
                    ids.append(V(x, y, z, e, i, typ))
                    o = (hw + swi) * sg
                    x, y, z = at(i, o, kb); ids.append(V(x, y, z, o, i, typ))
                    ids.append(V(x, y, z, o, i))
                    x, y, z = at(i, o + 0.05 * sg, -depth[i] * (0.15 if gone else 1.0)); ids.append(V(x, y, z, o, i))
                    if not onposts[i]: skirt.append(ids[-1])
                    top = kb
                else:
                    o = e
                    x, y, z = at(i, e, 0.0); ids.append(V(x, y, z, e, i, T_EDGE))
                    x, y, z = at(i, e + 0.25 * sg, -depth[i]); ids.append(V(x, y, z, e, i, T_EDGE))
                    if not onposts[i]: skirt.append(ids[-1])
                    top = 0.0
                side_rows[sg].append(ids)
                # off the ground: a concrete barrier on the edge (its inner face, top, outer face to the deck's foot)
                if wv[i] > 0.02 and not (s["fill"] == sg):
                    x0, y0, z0 = at(i, o, top)
                    x1, _, z1 = at(i, o + 0.32 * sg, top)
                    yb = y0 + PARAPET * wv[i]
                    rail_rows[sg].append([buf.vert(x0, y0 - 0.01, z0, x0, z0, T_CONCRETE, 0, 0, 0, 1, 0),
                                          buf.vert(x0, yb, z0, x0, z0, T_CONCRETE, 0, 0, 0, 1, 0),
                                          buf.vert(x1, yb, z1, x1, z1, T_CONCRETE, 0, 0, 0, 1, 0),
                                          buf.vert(x1, y0 - depth[i] + 0.02, z1, x1, z1, T_CONCRETE, 0, 0, 0, 1, 0)])
                    if not onposts[i]: skirt.append(rail_rows[sg][-1][3])
                else:
                    rail_rows[sg].append(None)
        buf.bury = False
        strip(buf, asphalt_rows)
        # TUNNEL PORTALS: where the road goes under, a concrete headwall over a dark opening
        for i in range(len(P) - 1):
            if tv[i] == tv[i + 1]:
                continue
            j = i + 1 if tv[i + 1] else i                       # the first row under the ground
            # (the cover over the first 20 m inside: a tunnel that goes deep has a portal here)
            fi = ki[j]
            inside = np.arange(fi, min(fi + 20, len(Pc))) if tv[i + 1] else np.arange(max(fi - 19, 0), fi + 1)
            cover = ndi.map_coordinates(bare_g, [Pc[inside, 1] - G.z0, Pc[inside, 0] - G.x0], order=1) - hc[inside]
            if cover.max() < TUNNEL - 0.5:
                continue                                        # it goes under at grade (a hidden link): no portal
            hl, hr_ = hw + s["swp"] + 0.6, -(hw + s["swn"] + 0.6)
            gtop = max(float(np.max(ndi.map_coordinates(bare_g, [[P[j, 1] - G.z0], [P[j, 0] - G.x0]], order=1))),
                       hv[j] + PORTAL + 0.8)
            (xl, _, zl), (xr, _, zr) = at(j, hl, 0.0), at(j, hr_, 0.0)
            y0 = hv[j] - 0.3
            mk = lambda x, y, z, t: buf.vert(x, y, z, x, z, t, 0, 0, 0, 1, 0)
            wall(buf, [[mk(xl, y0, zl, T_TUNNEL), mk(xl, hv[j] + PORTAL, zl, T_TUNNEL)],
                       [mk(xr, y0, zr, T_TUNNEL), mk(xr, hv[j] + PORTAL, zr, T_TUNNEL)]])
            ex = T[j] * (0.8 if tv[i + 1] else -0.8)           # the headwall stands just outside the opening
            (xl2, zl2), (xr2, zr2) = (xl - ex[0], zl - ex[1]), (xr - ex[0], zr - ex[1])
            box(buf, P[j] - ex, T[j], 0.5, (hl - hr_) / 2 + 1.2, hv[j] + PORTAL, gtop)   # over the opening
            for sx, sz in ((xl2, zl2), (xr2, zr2)):            # its two jambs
                box(buf, np.array([sx, sz]), T[j], 0.5, 0.6, hv[j] - 0.3, gtop)
            portals += 1
            portal_at.append([round(float(P[j, 0] - G.x0 + G.meta["world_x_west"]), 1),
                              round(float(G.meta["world_y_north"] - (P[j, 1] - G.z0)), 1), round(float(hv[j]), 1),
                              round(float(math.degrees(math.atan2(-T[j, 0], -T[j, 1]))) % 360, 0) if tv[i + 1] else
                              round(float(math.degrees(math.atan2(T[j, 0], T[j, 1]))) % 360, 0)])
        for sg in (+1, -1):
            rows = side_rows[sg]
            if len(rows[0]) == 6:
                wall(buf, [[r[0], r[1]] for r in rows])          # kerb face
                strip(buf, [[r[2], r[3]] for r in rows])          # sidewalk / median top
                wall(buf, [[r[5], r[4]] for r in rows])           # outer face
            else:
                wall(buf, [[r[1], r[0]] for r in rows])
            rr = rail_rows[sg]
            for i0, i1 in runs([r is not None for r in rr]):
                if i1 - i0 < 2:
                    continue
                seg = rr[i0:i1]
                wall(buf, [[r[0], r[1]] for r in seg])            # the barrier's road face
                both(buf, [[r[1], r[2]] for r in seg])            # its top
                wall(buf, [[r[3], r[2]] for r in seg])            # the deck's outer face
        # the deck's underside where it stands clear of the ground
        for i0, i1 in runs(onposts):
            if i1 - i0 < 2:
                continue
            rows = []
            for i in range(i0, i1):
                xl, yl, zl = at(i, hw + s["swp"] + 0.32, 0.0)
                xr, yr, zr = at(i, -(hw + s["swn"] + 0.32), 0.0)
                rows.append([buf.vert(xl, yl - depth[i], zl, xl, zl, T_CONCRETE, 0, 0, 0, 1, 0),
                             buf.vert(xr, yr - depth[i], zr, xr, zr, T_CONCRETE, 0, 0, 0, 1, 0)])
            both(buf, rows)
        # columns under it, every PIER_EVERY metres (placed once the roads below are known)
        if onposts.any():
            sfull = arclen(Pc)
            okc = np.interp(sfull, sv, onposts.astype(float)) > 0.99
            for i0, i1 in runs(okc):
                for st in np.arange(sfull[i0] + 10.0, sfull[i1 - 1] - 6.0, PIER_EVERY):
                    piers.append(dict(P=Pc, s=sfull, at=float(st), lo=float(sfull[i0] + 4), hi=float(sfull[i1 - 1] - 4),
                                      sv=sv, yv=hv - depth, hw=hw + 0.5 * (s["swp"] + s["swn"])))
        # the ground is carved only under what lies on it
        left = P + N * (hw + s["swp"] + 0.3)
        right = P - N * (hw + s["swn"] + 0.3)
        ycen = hv
        for k in range(len(P) - 1):
            if tv[k] and tv[k + 1]:
                continue
            # (in pieces of ~2 m: one constant height over a long sloping quad would cut steps into the ground)
            nseg = max(1, int(math.ceil(np.linalg.norm(P[k + 1] - P[k]) / 2.0)))
            for q in range(nseg):
                f0, f1 = q / nseg, (q + 1) / nseg
                l0, l1 = left[k] + (left[k + 1] - left[k]) * f0, left[k] + (left[k + 1] - left[k]) * f1
                r0_, r1_ = right[k] + (right[k + 1] - right[k]) * f0, right[k] + (right[k + 1] - right[k]) * f1
                quad = np.array([l0, l1, r1_, r0_])
                yq = float(min(ycen[k] + (ycen[k + 1] - ycen[k]) * f0, ycen[k] + (ycen[k + 1] - ycen[k]) * f1))
                surfaces.append((quad, yq))
                if wv[k] < 0.5 and wv[k + 1] < 0.5:
                    footprint.append((quad, yq))
        # a deck that just stops in the air (SA's path ends there): closed with an end wall
        for i, node in ((0, s["path"][0]), (len(P) - 1, s["path"][-1])):
            if len(adj[node]) == 1 and wv[i] > 0.5:
                xl, yl, zl = at(i, hw + s["swp"] + 0.32, 0.0)
                xr, yr, zr = at(i, -(hw + s["swn"] + 0.32), 0.0)
                yt = PARAPET + (KERB if max(s["swp"], s["swn"]) > 0 else 0.0)
                wall(buf, [[buf.vert(xl, yl - depth[i], zl, xl, zl, T_CONCRETE, 0, 0, 0, 1, 0),
                            buf.vert(xl, yl + yt, zl, xl, zl, T_CONCRETE, 0, 0, 0, 1, 0)],
                           [buf.vert(xr, yr - depth[i], zr, xr, zr, T_CONCRETE, 0, 0, 0, 1, 0),
                            buf.vert(xr, yr + yt, zr, xr, zr, T_CONCRETE, 0, 0, 0, 1, 0)]])
                capped += 1
        # a cul-de-sac's middle: asphalt over the whole inside of the loop
        if s["fill"]:
            ring = P + N * s["fill"] * (hw - 0.4)
            if len(ring) > 3 and np.linalg.norm(ring[0] - ring[-1]) < 0.5:
                ring = ring[:-1]
            if len(ring) >= 3:
                yr = hv[:len(ring)]
                fpts, ftris = plate(ring)
                def fy_(q):
                    wq = 1.0 / (np.sum((ring - q) ** 2, 1) + 0.25)
                    return float(wq @ yr / wq.sum())
                fy = [fy_(q) for q in fpts]
                ids = [buf.vert(x, y + 0.012, z, x, z, T_JUNCTION, 0, 0, 0, 1, 0) for (x, z), y in zip(fpts, fy)]
                for a3, b3, c3 in ftris:
                    buf.tri_up(ids[a3], ids[b3], ids[c3])
                footprint.append((ring, float(yr.min())))

    # ---------------- junctions
    def end_points(it):
        """the trimmed road end: centre, its +n kerb point and -n kerb point, sidewalk outers"""
        ci, st = it["ci"], it["st"]
        C = curves[ci] if st else curves[ci][::-1]
        s = arclen(C)
        t = min(trim[(ci, st)], s[-1])
        p = np.array([np.interp(t, s, C[:, 0]), np.interp(t, s, C[:, 1])])
        q = np.array([np.interp(min(t + 1.0, s[-1]), s, C[:, 0]), np.interp(min(t + 1.0, s[-1]), s, C[:, 1])])
        d = q - p
        d /= np.linalg.norm(d) + 1e-9
        n = np.array([-d[1], d[0]])
        hw = it["hw"]
        hC, wC = profs[ci]
        if not st:
            hC, wC = hC[::-1], wC[::-1]
        w, h = float(np.interp(t, s, wC)), float(np.interp(t, s, hC))
        tn = tuns[ci] if st else tuns[ci][::-1]
        return dict(tun=bool(tn[min(int(round(t)), len(tn) - 1)]),p=p, d=d, n=n, L=p + n * hw, R=p - n * hw,
                    Lo=p + n * (hw + it["swl"]), Ro=p - n * (hw + it["swr"]),
                    w=w, h=h, y=h)

    def corner(a, da, b, db, steps=6):
        """rounded curve from a (line along da) to b (line along db): quadratic via their meet"""
        M = np.array([[da[0], -db[0]], [da[1], -db[1]]])
        if abs(np.linalg.det(M)) < 0.15:
            ctrl = (a + b) / 2
        else:
            s, _ = np.linalg.solve(M, b - a)
            ctrl = a + da * s
            if np.linalg.norm(ctrl - (a + b) / 2) > 1.5 * np.linalg.norm(b - a) + 2:
                ctrl = (a + b) / 2
        t = np.linspace(0, 1, steps + 1)[:, None]
        return (1 - t) ** 2 * a + 2 * (1 - t) * t * ctrl + t ** 2 * b

    nbad = 0
    report = {"raised_junctions": [], "hulled_junctions": []}
    jfill = []                                  # grounded junction plates: the ground is built up under them     # SA x, y, z of places worth a look
    def sa_of(p, y):
        return [round(float(p[0] - G.x0 + G.meta["world_x_west"]), 1), round(float(G.meta["world_y_north"] - (p[1] - G.z0)), 1), round(float(y), 1)]
    for j, items in jinfo.items():
        if len(items) < 2:
            continue
        E = [end_points(it) for it in items]
        J = pos[j]
        if sum(e["tun"] for e in E) * 2 >= len(E):
            continue                                        # under the ground: a tunnel's junction
        # off the ground (ramps meeting on a deck): each point takes its height from the road ends
        # round it (inverse-distance), so the junction meets every road exactly, sloped as they are
        # (on the ground if most of its roads are: a bridge leaving it starts at its edge, an abutment)
        ws_ = [e["w"] for e in E]
        wj = max(ws_) if sum(w_ < 0.5 for w_ in ws_) * 2 < len(ws_) else min(ws_)
        Pe = np.array([e["p"] for e in E]); Ye = np.array([e["y"] for e in E])
        report.setdefault("jdbg", []).append(sa_of(J, 0.0)[:2] + [round(float(v), 2) for v in Ye] + [round(float(trim[(it["ci"], it["st"])]), 1) for it in items] + [int(it["ci"]) for it in items])
        if Ye.max() - Ye.min() > 6.0:
            report.setdefault("skipped_levels", []).append(sa_of(J, float(Ye.mean())) + [round(float(np.ptp(Ye)), 1)])
            continue          # roads at different levels sharing a node (SA's ramp links): no flat plate between them
        EL = np.array([e["L"] for e in E]); ER = np.array([e["R"] for e in E])
        ED = ER - EL
        ED2 = np.sum(ED * ED, 1) + 1e-9
        # the plate is a PLANE through the road ends (flat: no crumpled facets on a hill), bent only near
        # each road's end edge to meet it exactly
        Pm = (EL + ER) / 2
        A_ = np.c_[Pm, np.ones(len(Pm))]
        if len(Pm) >= 3:
            coef = np.linalg.lstsq(A_, Ye, rcond=None)[0]
        else:
            dvec = Pm[1] - Pm[0]
            sl = (Ye[1] - Ye[0]) / (dvec @ dvec + 1e-9)
            coef = np.array([sl * dvec[0], sl * dvec[1], Ye[0] - sl * (dvec @ Pm[0])])
        res = Ye - A_ @ coef
        planar = False and float(np.abs(res).max()) < 0.4      # (the ends lie on one plane — a junction on a hillside)
        def yj(x, z):
            t = np.clip(np.sum(((x, z) - EL) * ED, 1) / ED2, 0, 1)
            d = np.sqrt(np.sum((EL + ED * t[:, None] - (x, z)) ** 2, 1))
            wgt = 1.0 / (d * d + 1e-4)
            if planar:
                near_ = float(np.clip(1.0 - d.min() / 8.0, 0, 1)) ** 2       # (1 at an edge, 0 in the middle)
                return float(coef[0] * x + coef[1] * z + coef[2] + near_ * (wgt @ res) / wgt.sum())
            return float(wgt @ Ye / wgt.sum())
        corners = []
        ring = []
        for k in range(len(items)):
            a, b = E[k], E[(k + 1) % len(items)]
            ring += [a["R"], a["L"]]
            kc = corner(a["L"], a["d"], b["R"], b["d"])
            ring += list(kc[1:-1])
            corners.append((k, a, b, kc))
        ring = np.array(ring)
        # (drop repeated points: ear clipping wants a clean ring)
        keep = [0] + [k for k in range(1, len(ring)) if np.linalg.norm(ring[k] - ring[k - 1]) > 0.05]
        ring = ring[keep]
        if len(ring) > 3 and np.linalg.norm(ring[0] - ring[-1]) < 0.05:
            ring = ring[:-1]
        if len(ring) < 3:
            continue
        good = simple(ring)
        if good:
            ring = densify(ring, 3.0)
        if not good:
            # the kerb corners cross (roads meeting at odd angles, or too close): a plain hull of
            # the road ends instead — never a polygon folded over itself
            nbad += 1
            report["hulled_junctions"].append(sa_of(J, G.r(J[0], J[1])))
            ring = hull(np.vstack([np.array([e["R"], e["L"]]) for e in E]))
            if len(ring) < 3:
                continue
            ring = densify(ring, 3.0)
        for k, a, b, kc in corners:
            it_a, it_b = items[k], items[(k + 1) % len(items)]
            # corner sidewalk (both roads must have one on these sides)
            side = good and it_a["swl"] > 0 and it_b["swr"] > 0
            if side:
                oc = corner(a["Lo"], a["d"], b["Ro"], b["d"])
                rows = []
                for (ix, iz), (ox, oz) in zip(kc, oc):
                    yi = yj(ix, iz); yo = yj(ox, oz)
                    rows.append([
                        buf.vert(ix, yi - 0.02, iz, ix, iz, T_KERB, 0, 0, 0, 1, 0),
                        buf.vert(ix, yi + KERB, iz, ix, iz, T_KERB, 0, 0, 0, 1, 0),
                        buf.vert(ix, yi + KERB, iz, ix, iz, T_SIDEWALK, 0, 0, 0, 1, 0),
                        buf.vert(ox, yo + KERB, oz, ox, oz, T_SIDEWALK, 0, 0, 0, 1, 0),
                        buf.vert(ox, yo + KERB, oz, ox, oz, T_KERB, 0, 0, 0, 1, 0),
                        buf.vert(ox, yo - LIP - wj * (DECK - LIP), oz, ox, oz, T_KERB, 0, 0, 0, 1, 0),
                    ])
                    skirt.append(rows[-1][5])
                wall(buf, [[r[0], r[1]] for r in rows])
                strip(buf, [[r[2], r[3]] for r in rows])
                wall(buf, [[r[5], r[4]] for r in rows])
                # (a quad per step round the corner, each at its own height)
                for q in range(len(kc) - 1):
                    cpoly = np.array([kc[q], kc[q + 1], oc[q + 1], oc[q]])
                    cy = min(yj(x, z) for x, z in cpoly)
                    surfaces.append((cpoly, cy))
                    if wj < 0.5:
                        footprint.append((cpoly, cy))
            if wj > 0.02 and good:
                # up on a deck: the barrier carries on round the corner, from one road's edge to the next
                edge, top = (oc, KERB) if side else (kc, 0.0)
                T = tangents(edge)
                Nn = np.stack([-T[:, 1], T[:, 0]], 1)
                cen = edge.mean(0)
                if np.mean(np.sum((edge - J) * Nn, 1)) < 0:
                    Nn = -Nn                                    # outward: away from the junction
                rr = []
                for (x0, z0), nn in zip(edge, Nn):
                    y0 = yj(x0, z0) + top
                    x1, z1 = x0 + nn[0] * 0.32, z0 + nn[1] * 0.32
                    rr.append([buf.vert(x0, y0 - 0.01, z0, x0, z0, T_CONCRETE, 0, 0, 0, 1, 0),
                               buf.vert(x0, y0 + PARAPET * wj, z0, x0, z0, T_CONCRETE, 0, 0, 0, 1, 0),
                               buf.vert(x1, y0 + PARAPET * wj, z1, x1, z1, T_CONCRETE, 0, 0, 0, 1, 0),
                               buf.vert(x1, y0 - top - DECK * wj, z1, x1, z1, T_CONCRETE, 0, 0, 0, 1, 0)])
                    skirt.append(rr[-1][3])
                wall(buf, [[r[0], r[1]] for r in rr])
                both(buf, [[r[1], r[2]] for r in rr])
                wall(buf, [[r[3], r[2]] for r in rr])
        if wj > 0.5:
            report["raised_junctions"].append(sa_of(J, yj(J[0], J[1])))
        lift = 0.015 * (j % 3 + 1)                          # a hair above the ribbons
        ppts, tris = plate(ring)
        # the plate's inside points relaxed to a smooth membrane over the ring (the ring holds the roads'
        # heights exactly): no bumps round each road's end, no crumpled facets on a hill
        py = np.array([yj(x, z) for x, z in ppts])
        nr = len(ring)
        if len(ppts) > nr and len(tris):
            T_ = np.array(tris)
            e_ = np.r_[T_[:, [0, 1]], T_[:, [1, 2]], T_[:, [2, 0]]]
            e_ = np.r_[e_, e_[:, ::-1]]
            deg = np.bincount(e_[:, 0], minlength=len(ppts)).astype(float)
            inner = (np.arange(len(ppts)) >= nr) & (deg > 0)
            for _ in range(150):
                avg = np.bincount(e_[:, 0], weights=py[e_[:, 1]], minlength=len(ppts)) / np.maximum(deg, 1)
                py = np.where(inner, avg, py)
        yjp = {(float(x), float(z)): float(v) for (x, z), v in zip(ppts, py)}
        ids = [buf.vert(x, py[k] + lift, z, x, z, T_JUNCTION, 0, 0, 0, 1, 0) for k, (x, z) in enumerate(ppts)]
        for a3, b3, c3 in tris:
            buf.tri_up(ids[a3], ids[b3], ids[c3])
        # (per triangle, each at its own height: one height for a whole sloped plate would carve a pit
        # under its upper side; the ring at its top height only fills the cracks between triangles)
        ptris = [(ppts[[a3, b3, c3]], float(min(py[a3], py[b3], py[c3]))) for a3, b3, c3 in tris]
        surfaces.append((ring, float(py[:len(ring)].max())))
        surfaces.extend(ptris)
        if wj < 0.5:
            footprint.append((ring, float(py[:len(ring)].max())))
            footprint.extend(ptris)
            jfill.extend(ptris)
        # its edges (down to the ground beside it, below) and, up on a deck, its underside
        lo = [buf.vert(x, yjp.get((float(x), float(z)), yj(x, z)) - max(LIP, DECK * wj), z, x, z,
                       T_CONCRETE if wj > 0.02 else T_EDGE, 0, 0, 0, 1, 0)
              for x, z in (ppts if wj > 0.02 else ring)]
        hi = [buf.vert(x, yj(x, z), z, x, z, T_CONCRETE if wj > 0.02 else T_EDGE, 0, 0, 0, 1, 0) for x, z in ring]
        skirt.extend(lo[:len(ring)])
        if wj > 0.02:
            for a3, b3, c3 in tris:
                buf.tri(lo[a3], lo[b3], lo[c3]); buf.tri(lo[a3], lo[c3], lo[b3])
        for k in range(len(ring)):
            wall(buf, [[lo[k], hi[k]], [lo[(k + 1) % len(ring)], hi[(k + 1) % len(ring)]]])
    print(f"junctions: {len(jinfo)}, {nbad} with crossing kerb corners (hulled), {len(report['raised_junctions'])} raised")
    report["portals"] = portal_at
    (ROOT / "data/roads/report.json").write_text(json.dumps(report, indent=1))

    # ---------------- what lies on the ground (the carve, and where no column may stand)
    mask = Image.new("L", (G.W, G.H), 0)
    dr = ImageDraw.Draw(mask)
    lowg = Image.new("F", (G.W, G.H), 1e4)              # the lowest road surface lying on the ground
    dg = ImageDraw.Draw(lowg)
    for poly, y in sorted(footprint, key=lambda t: -t[1]):
        pts = [(float(x - G.x0), float(z - G.z0)) for x, z in poly]
        if len(pts) >= 3:
            dr.polygon(pts, fill=255)
            dg.polygon(pts, fill=float(y))
    onground = ndi.binary_dilation(np.asarray(mask) > 0, iterations=1)
    lowg = ndi.grey_erosion(np.asarray(lowg), size=3)
    np.save(ROOT / "data/roads/debug_onground.npy", np.packbits(onground))
    # the lowest road surface over every texel (any level): a column may only rise through open air
    low = Image.new("F", (G.W, G.H), 1e4)
    dl = ImageDraw.Draw(low)
    for poly, y in sorted(surfaces, key=lambda t: -t[1]):
        pts = [(float(x - G.x0), float(z - G.z0)) for x, z in poly]
        if len(pts) >= 3:
            dl.polygon(pts, fill=float(y))
    low = ndi.grey_erosion(np.asarray(low), size=3)
    np.save(ROOT / "data/roads/covered.npy", np.packbits(low < 1e3))    # every road surface, any level (the planting keeps off)
    print(f"deck ends closed in the air: {capped}; sidewalk / median rows over another road dropped: {dropped}; tunnel portals: {portals}")

    # ---------------- columns under the decks: slid along the deck off any road below, else left out
    placed = skipped = 0
    for pr in piers:
        P, sfull = pr["P"], pr["s"]
        r = 1.6                                                  # (the widest, for the clear check)
        for off in [0, 2, -2, 4, -4, 6, -6, 8, -8, 10, -10]:
            st = pr["at"] + off
            if not pr["lo"] <= st <= pr["hi"]:
                continue
            c = np.array([np.interp(st, sfull, P[:, 0]), np.interp(st, sfull, P[:, 1])])
            cc, rr = int(round(c[0] - G.x0)), int(round(c[1] - G.z0))
            R = int(math.ceil(r + 1.5))
            top = float(np.interp(st, pr["sv"], pr["yv"]))
            win = (slice(max(rr - R, 0), rr + R + 1), slice(max(cc - R, 0), cc + R + 1))
            if onground[win].any() or (low[win] < top - 0.5).any():
                continue
            g0 = float(G.g[np.clip(rr, 0, G.H - 1), np.clip(cc, 0, G.W - 1)])
            if top - g0 < CLEAR - DECK - 0.5:
                break
            q = np.array([np.interp(st + 1, sfull, P[:, 0]), np.interp(st + 1, sfull, P[:, 1])]) - c
            t = q / (np.linalg.norm(q) + 1e-9)
            capd = min(1.4, 0.3 * (top - g0))
            r = float(np.clip(0.55 + 0.03 * (top - g0), 0.7, 1.5))  # thicker the taller
            column(buf, c, r, g0 - 0.6, top - capd + 0.05)
            box(buf, c, t, 0.9, min(pr["hw"] * 0.75, 7.0), top - capd, top + 0.02)   # the hammerhead cap
            placed += 1
            break
        else:
            skipped += 1
    print(f"columns: {placed} placed, {skipped} with no clear ground below")

    # ---------------- carve the ground under every road and sidewalk: just under the lowest surface there
    m = onground
    ground = np.where(m, np.minimum(G.g, np.minimum(lowg, G.R + 0.5) - CARVE), G.g)
    # the ground built up under every grounded junction plate (a hulled corner reaching out over a slope),
    # with an earth bank round it, 1 : 1.5 — never a plate standing on walls over the hillside
    jf = Image.new("F", (G.W, G.H), -1e4)
    dj = ImageDraw.Draw(jf)
    for tri_, y in sorted(jfill, key=lambda t: -t[1]):
        dj.polygon([(float(x - G.x0), float(z - G.z0)) for x, z in tri_], fill=float(y - CARVE))
    jf = np.asarray(jf).copy()
    for _ in range(14):
        jf = np.maximum(jf, ndi.grey_dilation(jf, size=3) - 0.67)
    ground = np.maximum(ground, jf)
    # and never above ANY road surface, at any level (a low ramp across a slope, a deck over a rise)
    ground = np.where(low < 1e3, np.minimum(ground, low - CARVE), ground).astype(np.float32)
    V = np.array(buf.v, np.float32)
    I = np.array(buf.i, np.uint32)
    # every road edge, kerb back and fill wall reaches down into the ground beside it (where the ground
    # falls away — a neighbour's cutting, a slope — it is a wall, never a hanging edge)
    if skirt:
        sk = np.unique(np.array(skirt))
        gk = ndi.map_coordinates(ground, [V[sk, 2] - G.z0, V[sk, 0] - G.x0], order=1, mode="nearest")
        reach = (V[sk, 1] - gk) < CLEAR + 1.0
        V[sk[reach], 1] = np.minimum(V[sk[reach], 1], gk[reach] - 0.3)
    if buf.buried:
        b = np.zeros(len(V), bool); b[list(buf.buried)] = True
        I = I[~b[I].all(1)]
    print(f"roads: {len(V)} vertices, {len(I)} triangles")

    # ---------------- tiles (by triangle centroid), each its own mesh for frustum culling
    cen = V[I][:, :, [0, 2]].mean(1)
    tk = np.floor(cen / TILE).astype(np.int64)
    key = tk[:, 0] * 100003 + tk[:, 1]
    order = np.argsort(key, kind="stable")
    OUT.mkdir(parents=True, exist_ok=True)
    blob, tiles = bytearray(), []
    for kv in np.unique(key):
        tri = I[order[key[order] == kv]]
        used, inv = np.unique(tri.ravel(), return_inverse=True)
        tv = V[used]
        ti = inv.reshape(-1, 3).astype(np.uint32)
        mn, mx = tv[:, :3].min(0), tv[:, :3].max(0)
        tiles.append(dict(vOffset=len(blob), vCount=int(len(tv)), iOffset=len(blob) + tv.nbytes,
                          iCount=int(ti.size), min=mn.round(2).tolist(), max=mx.round(2).tolist()))
        blob += tv.tobytes() + ti.tobytes()
    (OUT / "roads.bin").write_bytes(bytes(blob))
    (OUT / "roads.json").write_text(json.dumps({"stride": STRIDE, "tiles": tiles,
        "types": ["road", "junction", "kerb", "sidewalk", "median", "edge", "concrete", "tunnel"],
        "flags": {"twoway": 1, "xstart": 2, "xend": 4, "inner_pos": 8, "inner_neg": 16, "lanes_shift": 5}},
        separators=(",", ":")))
    print(f"{len(tiles)} tiles, {len(blob) / 1e6:.1f} MB")

    # the dirt: no carve (the earth IS the road) — the grade above already levelled it
    Image.fromarray(np.round((ground + G.t["offset_m"]) * 100).clip(0, 65535).astype(np.uint16)) \
        .save(HM / "ls_ground_u16.png")
    G.t["bare_file"] = G.bare_file
    G.t["file"] = "ls_ground_u16.png"
    G.meta["terrain"] = G.t
    (HM / "ls_meta.json").write_text(json.dumps(G.meta, indent=2) + "\n")
    print(f"carved {m.mean():.1%} of the map under roads")


if __name__ == "__main__":
    main()
