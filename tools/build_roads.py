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
T_ROAD, T_JUNCTION, T_KERB, T_SIDEWALK, T_MEDIAN, T_EDGE = 0, 1, 2, 3, 4, 5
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
    """vehicle (or, peds=True, footpath) node graph: positions (world xz) and adj[a][b] = (kind, traffic)"""
    segs = json.loads((ROOT / "data/roads/ls_roads.json").read_text())["seg"]
    ids, pos = {}, []
    adj = defaultdict(dict)
    for xa, ya, _, xb, yb, _, kind, traffic in segs:
        if (kind == 3) != peds:
            continue
        ks = []
        for x, y in ((xa, ya), (xb, yb)):
            k = (round(x, 2), round(y, 2))
            if k not in ids:
                ids[k] = len(pos)
                pos.append(G.sa_to_world(x, y))
            ks.append(ids[k])
        a, b = ks
        if a != b:
            adj[a][b] = (kind, traffic)
            adj[b][a] = (kind, traffic)
    return np.array(pos, np.float64), adj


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


def decimate(P, max_gap=6.0, max_turn=math.radians(3), h=None, max_dev=0.04):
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
    return P[keep]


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
    for P, hw, sig in lines:
        Q = catmull(P, 0.5) if len(P) > 1 else P
        if len(Q) < 2:
            continue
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
    w = 1.0 - np.clip((d - hw - 0.6) / bank, 0, 1)
    w = w * w * (3 - 2 * w)
    G.g = np.where(w > 0, G.g * (1 - w) + hp * w, G.g).astype(np.float32)
    G.R = ndi.gaussian_filter(G.g, 1.2)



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

# ---------------------------------------------------------------- mesh writer
class MeshBuf:
    def __init__(self):
        self.v, self.i = [], []

    def vert(self, x, y, z, u, v, typ, hw, flags, ln, dx, dz):
        self.v.append((x, y, z, u, v, typ, hw, flags, ln, dx, dz))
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


# ---------------------------------------------------------------- build
def main():
    G = Ground()
    C = Country(G)
    pos, adj_all = load_graph(G)
    raw_all = chains_of(adj_all)
    ppos, padj = load_graph(G, peds=True)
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
    mids, dirs, owner = [], [], []
    for ci, (path, kind, _) in enumerate(raw):
        P = pos[path]
        for a, b in zip(P[:-1], P[1:]):
            d = b - a
            L = np.linalg.norm(d)
            if L > 0.5:
                mids.append((a + b) / 2); dirs.append(d / L); owner.append(ci)
    mids, dirs, owner = np.array(mids), np.array(dirs), np.array(owner)
    tree = cKDTree(mids)
    side_votes = defaultdict(list)
    for k, (m, u) in enumerate(zip(mids, dirs)):
        for j in tree.query_ball_point(m, 28):
            if owner[j] == owner[k] or abs(u @ dirs[j]) < 0.96:
                continue
            v = mids[j] - m
            lat = u[0] * v[1] - u[1] * v[0]          # + : partner on the left normal's side
            if abs(v @ u) < 14 and 6 < abs(lat) < 26:
                side_votes[owner[k]].append(lat)
                break

    # specs per chain
    specs = []
    for ci, (path, kind, _) in enumerate(raw):
        P = pos[path]
        nseg = max(1, len(P) - 1)
        votes = side_votes.get(ci, [])
        carriage = kind in (0, 1) and len(votes) >= 0.4 * nseg
        if kind == 2:
            hw, lanes, two, swp, swn, inner = 3.0, 1, True, 0.0, 0.0, 0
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
            lanes, two = (2, True)
            hw = 2 * LANE
            swp = swn = 0.0 if kind == 1 else SIDEWALK
            inner = 0
        specs.append(dict(kind=kind, hw=hw, lanes=lanes, two=two, swp=swp, swn=swn, inner=inner,
                          path=path))
    print(f"  carriageways: {sum(1 for x in specs if not x['two'])}, two-way: {sum(1 for x in specs if x['two'])}")

    # smooth every chain, then work out its trim at each junction end
    curves = [catmull(pos[s["path"]], 1.0) for s in specs]

    # GRADE the ground under every road (paved, dirt, trail) — level across, an even climb along
    lines = [(c, sp["hw"] + max(sp["swp"], sp["swn"]) + 0.5, 6.0) for c, sp in zip(curves, specs)]
    lines += [(c, DIRT_HW, 8.0) for c in dirt_curves] + [(t, TRAIL_HW, 4.0) for t in trails]
    grade(G, lines)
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

    buf = MeshBuf()
    tris_by_tile = defaultdict(list)       # we tile at the end by triangle centroid
    footprint = []                          # polygons (world xz) for the carve

    # ---------------- ribbons
    for ci, s in enumerate(specs):
        C = curves[ci]
        L = arclen(C)[-1]
        t0 = trim.get((ci, True), 0.0)
        t1 = trim.get((ci, False), 0.0)
        if L - t0 - t1 < 1.0:
            # too short between its junctions: shrink the trims to leave a stub
            k = max(L - 1.0, 0) / max(t0 + t1, 1e-6)
            t0, t1 = t0 * k, t1 * k
            trim[(ci, True)], trim[(ci, False)] = t0, t1
        Pc = cut(C, t0, L - t1)
        P = decimate(Pc, h=G.r(Pc[:, 0], Pc[:, 1]))
        if len(P) < 2:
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

        def at(i, off, lift):
            x, z = P[i] + N[i] * off
            return x, float(G.r(x, z)) + lift, z

        asphalt_rows, side_rows = [], {+1: [], -1: []}
        for i in range(len(P)):
            row = []
            for off in across:
                x, y, z = at(i, off, 0.0)
                row.append(buf.vert(x, y, z, off, sv[i], T_ROAD, hw, flags, length, T[i, 0], T[i, 1]))
            asphalt_rows.append(row)
            for sg in (+1, -1):
                sw = s["swp"] if sg > 0 else s["swn"]
                typ = T_SIDEWALK if (sw >= 2.0 or (s["inner"] != sg and sw > 0)) else T_MEDIAN
                ids = []
                e = hw * sg
                if sw > 0:
                    x, y, z = at(i, e, 0.0); ids.append(buf.vert(x, y - 0.02, z, e, sv[i], T_KERB, hw, flags, length, T[i, 0], T[i, 1]))
                    x, y, z = at(i, e, KERB); ids.append(buf.vert(x, y, z, e, sv[i], T_KERB, hw, flags, length, T[i, 0], T[i, 1]))
                    ids.append(buf.vert(x, y, z, e, sv[i], typ, hw, flags, length, T[i, 0], T[i, 1]))
                    o = (hw + sw) * sg
                    x, y, z = at(i, o, KERB); ids.append(buf.vert(x, y, z, o, sv[i], typ, hw, flags, length, T[i, 0], T[i, 1]))
                    ids.append(buf.vert(x, y, z, o, sv[i], T_KERB, hw, flags, length, T[i, 0], T[i, 1]))
                    x, y, z = at(i, o + 0.05 * sg, -LIP); ids.append(buf.vert(x, y, z, o, sv[i], T_KERB, hw, flags, length, T[i, 0], T[i, 1]))
                else:
                    x, y, z = at(i, e, 0.0); ids.append(buf.vert(x, y, z, e, sv[i], T_EDGE, hw, flags, length, T[i, 0], T[i, 1]))
                    x, y, z = at(i, e + 0.25 * sg, -LIP); ids.append(buf.vert(x, y, z, e, sv[i], T_EDGE, hw, flags, length, T[i, 0], T[i, 1]))
                side_rows[sg].append(ids)
        strip(buf, asphalt_rows)
        for sg in (+1, -1):
            rows = side_rows[sg]
            if len(rows[0]) == 6:
                wall(buf, [[r[0], r[1]] for r in rows])          # kerb face
                strip(buf, [[r[2], r[3]] for r in rows])          # sidewalk / median top
                wall(buf, [[r[5], r[4]] for r in rows])           # outer face
            else:
                wall(buf, [[r[1], r[0]] for r in rows])
            ext = hw + (s["swp"] if sg > 0 else s["swn"])
        left = P + N * (hw + s["swp"] + 0.3)
        right = P - N * (hw + s["swn"] + 0.3)
        for k in range(len(P) - 1):
            footprint.append(np.array([left[k], left[k + 1], right[k + 1], right[k]]))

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
        return dict(p=p, d=d, n=n, L=p + n * hw, R=p - n * hw,
                    Lo=p + n * (hw + it["swl"]), Ro=p - n * (hw + it["swr"]))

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

    for j, items in jinfo.items():
        if len(items) < 2:
            continue
        E = [end_points(it) for it in items]
        J = pos[j]
        ring = []
        for k in range(len(items)):
            a, b = E[k], E[(k + 1) % len(items)]
            ring += [a["R"], a["L"]]
            kc = corner(a["L"], a["d"], b["R"], b["d"])
            ring += list(kc[1:-1])
            # corner sidewalk (both roads must have one on these sides)
            if items[k]["swl"] > 0 and items[(k + 1) % len(items)]["swr"] > 0:
                oc = corner(a["Lo"], a["d"], b["Ro"], b["d"])
                rows = []
                for (ix, iz), (ox, oz) in zip(kc, oc):
                    yi = float(G.r(ix, iz)); yo = float(G.r(ox, oz))
                    rows.append([
                        buf.vert(ix, yi - 0.02, iz, ix, iz, T_KERB, 0, 0, 0, 1, 0),
                        buf.vert(ix, yi + KERB, iz, ix, iz, T_KERB, 0, 0, 0, 1, 0),
                        buf.vert(ix, yi + KERB, iz, ix, iz, T_SIDEWALK, 0, 0, 0, 1, 0),
                        buf.vert(ox, yo + KERB, oz, ox, oz, T_SIDEWALK, 0, 0, 0, 1, 0),
                        buf.vert(ox, yo + KERB, oz, ox, oz, T_KERB, 0, 0, 0, 1, 0),
                        buf.vert(ox, yo - LIP, oz, ox, oz, T_KERB, 0, 0, 0, 1, 0),
                    ])
                wall(buf, [[r[0], r[1]] for r in rows])
                strip(buf, [[r[2], r[3]] for r in rows])
                wall(buf, [[r[5], r[4]] for r in rows])
                footprint.append(np.vstack([kc, oc[::-1]]))
        ring = np.array(ring)
        # (drop repeated points: ear clipping wants a clean ring)
        keep = [0] + [k for k in range(1, len(ring)) if np.linalg.norm(ring[k] - ring[k - 1]) > 0.05]
        ring = ring[keep]
        if len(ring) > 3 and np.linalg.norm(ring[0] - ring[-1]) < 0.05:
            ring = ring[:-1]
        if len(ring) < 3:
            continue
        lift = 0.015 * (j % 3 + 1)                          # a hair above the ribbons
        ids = [buf.vert(x, float(G.r(x, z)) + lift, z, x, z, T_JUNCTION, 0, 0, 0, 1, 0) for x, z in ring]
        for a, b, c in ear_clip(ring):
            buf.tri_up(ids[a], ids[b], ids[c])
        footprint.append(ring)

    V = np.array(buf.v, np.float32)
    I = np.array(buf.i, np.uint32)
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
        "types": ["road", "junction", "kerb", "sidewalk", "median", "edge"],
        "flags": {"twoway": 1, "xstart": 2, "xend": 4, "inner_pos": 8, "inner_neg": 16, "lanes_shift": 5}},
        separators=(",", ":")))
    print(f"{len(tiles)} tiles, {len(blob) / 1e6:.1f} MB")

    # ---------------- carve the ground under every road and sidewalk
    mask = Image.new("L", (G.W, G.H), 0)
    dr = ImageDraw.Draw(mask)
    for poly in footprint:
        pts = [(float(x - G.x0), float(z - G.z0)) for x, z in poly]
        if len(pts) >= 3:
            dr.polygon(pts, fill=255)
    m = ndi.binary_dilation(np.asarray(mask) > 0, iterations=1)
    ground = np.where(m, np.minimum(G.g, G.R - CARVE), G.g)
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
