"""THE LA MAP'S ROAD NETWORK (the library of tools/la/la_roads.py): THE LA MAP'S ROADS as real geometry on the lidar's bare earth, from OpenStreetMap (© OpenStreetMap
contributors, ODbL).

Los Santos' builder (tools/build_roads.py) is the model: its curves, its junction plates with rounded kerb
corners, its levelled junctions, its grading and carving, its decks, barriers and columns. Its helpers are
imported from it (it is not changed). What differs is where the roads come from: OSM says what SA's path
nodes left to be guessed —

  - CROSS-SECTIONS from the tags: lanes (or a default by class), one-way, parking lanes on city streets,
    shoulders on the freeways, sidewalks by class; a one-way carriageway with an anti-parallel partner beside
    it is half of a divided road: its sidewalk only on the outside, a raised median (or, on a freeway, a flat
    strip and one concrete barrier) on the inside;
  - HEIGHTS: the lidar's bare earth along the road (smoothed, its grade limited), and on a BRIDGE (bridge=yes,
    whose deck the bare earth doesn't have) a deck from abutment to abutment, raised wherever it must clear
    what passes under it (a road, the river channel, the railway), level by level (layer 1, then 2, 3);
  - JUNCTIONS: nodes shared by 3+ roads, CLUSTERED (a dual carriageway crossing another makes four nodes a
    few metres apart: one plate), each arm trimmed back until its kerb clears its neighbours' (measured on
    the curves themselves, not from an angle); MERGES and DIVERGES (a ramp leaving or joining a road that
    carries straight on) are no plate: the through road runs on unbroken and the ramp's ribbon is clipped
    against its edge right up to the nose.

Out: public/la/roads/roads.bin + roads.json (as Los Santos': tiles of 256 m, the same vertex)
     public/la/terrain/dirt.png             the trails' field (paths and tracks in the parks and hills)
     data/la/heightmap/la_ground_u16.png    the graded, carved ground (la_meta.json "file" → it)
     data/la/roads/covered.npy, surfaces.npz, report.json   (the planting, the checker)

    python3 tools/la/la_roads.py
"""
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geo  # noqa: E402
import osmdata  # noqa: E402
from build_roads import (  # noqa: E402  (Los Santos' builder: its helpers, unchanged)
    arclen, catmull, cut, decimate, tangents, grade, grade_paved, nearest_line,
    densify, plate, simple, hull, grade_limit, runs, seg_cross, MeshBuf, strip, wall, both, box, column,
    T_ROAD, T_JUNCTION, T_KERB, T_SIDEWALK, T_MEDIAN, T_EDGE, T_CONCRETE, STRIDE,
)

HM = geo.DATA / "heightmap"
OUT_R = geo.PUB / "roads"
OUT_T = geo.PUB / "terrain"
TILE = 256.0
KERB = 0.15
LIP = 0.3
CARVE = 0.12
DECK = 1.8
CLEAR = 5.5
PARAPET = 0.85
PIER_EVERY = 30.0
ROAD_CLEAR = 5.3 + DECK          # a deck's surface over a road under it
RAIL_CLEAR = 6.5 + DECK          # … over a railway
RIVER_CLEAR = 5.0 + DECK         # … over the river (the bare earth there: its water)
F_TWOWAY, F_XSTART, F_XEND, F_INNER_POS, F_INNER_NEG = 1, 2, 4, 8, 16
LAYOUT_PARK, LAYOUT_FREEWAY = 1, 2          # flags >> 8: where the edge lines sit (parking lanes / shoulders)
MARGIN = 6.0                     # m inside the map's edge: no road hangs past the land

# the classes drawn as paved roads, and what each is when its tags say little
#           lanes  lane w  parking  sidewalk  rank
CLASSES = {
    "motorway":       (3, 3.5, 0.0, 0.0, 9),
    "trunk":          (4, 3.5, 0.0, 3.0, 8),
    "primary":        (4, 3.4, 2.4, 3.0, 7),
    "secondary":      (4, 3.4, 2.4, 3.0, 6),
    "tertiary":       (2, 3.3, 2.4, 3.0, 5),
    "motorway_link":  (1, 3.5, 0.0, 0.0, 8),
    "trunk_link":     (1, 3.6, 0.0, 0.0, 7),
    "primary_link":   (1, 3.5, 0.0, 0.0, 6),
    "secondary_link": (1, 3.5, 0.0, 0.0, 5),
    "tertiary_link":  (1, 3.4, 0.0, 0.0, 4),
    "unclassified":   (2, 3.2, 2.2, 2.8, 3),
    "residential":    (2, 3.2, 2.2, 2.8, 3),
    "living_street":  (2, 3.0, 2.0, 2.4, 2),
    "service":        (2, 3.0, 0.0, 0.0, 1),
}
FREEWAY = {"motorway", "motorway_link", "trunk_link"}
TRAILS = {"path", "track", "footway", "bridleway", "cycleway", "steps"}


# ---------------------------------------------------------------- the ground
class LAGround:
    """the bare earth (la_terrain_u16.png) — the attributes Los Santos' grading helpers use"""
    def __init__(self):
        self.meta = json.loads((HM / "la_meta.json").read_text())
        t = self.meta["terrain"]
        self.t = t
        self.bare_file = t["bare_file"]
        self.g = np.asarray(Image.open(HM / self.bare_file)).astype(np.float32) / 100 - t["offset_m"]
        self.H, self.W = self.g.shape
        self.R = ndi.gaussian_filter(self.g, 2.5)
        self.x0, self.z0 = -(self.W - 1) / 2, -(self.H - 1) / 2

    def at(self, img, P):
        return ndi.map_coordinates(img, [np.asarray(P)[:, 1] - self.z0, np.asarray(P)[:, 0] - self.x0], order=1, mode="nearest")


# ---------------------------------------------------------------- what each way is
def feet(v):
    """an OSM width ('12', '12.5 m', '19\\'6"') in metres, or None"""
    if not v:
        return None
    m = re.match(r"^\s*(\d+)'\s*(\d+)?\"?\s*$", v)
    if m:
        return (int(m.group(1)) + (int(m.group(2) or 0)) / 12) * 0.3048
    m = re.match(r"^\s*([\d.]+)\s*(m)?\s*$", v)
    return float(m.group(1)) if m else None


def way_spec(t: dict):
    """the cross-section a way's tags describe (in its own direction), or None if it is no paved road"""
    hwy = t.get("highway")
    if hwy not in CLASSES or t.get("area") == "yes" or t.get("tunnel") == "building_passage":
        return None
    if hwy == "service" and not (t.get("service") == "alley" or (t.get("name") and t.get("service") is None)):
        return None                                        # (parking aisles, driveways, the unnamed drives round
                                                           #  lots and stations: part of their lots, paved with them)
    if t.get("access") in ("private", "no") and hwy == "service":
        return None
    n0, lw, park, side, rank = CLASSES[hwy]
    oneway = t.get("oneway") in ("yes", "1", "true") or hwy in ("motorway",) and t.get("oneway") != "no" \
        or t.get("junction") == "roundabout"
    try:
        lanes = int(t.get("lanes", "").split(";")[0])
    except ValueError:
        lanes = n0 if not oneway or hwy in FREEWAY else max(1, n0 // 2)
    lanes = int(np.clip(lanes, 1, 7))
    if hwy == "service":
        W = 4.5 if t.get("service") == "alley" else (3.6 if oneway else 5.5)
        park = 0.0
        lanes_m = 0
    else:
        if park and (lanes >= 6 or oneway and lanes >= 4):
            park = 0.0                                     # (a wide boulevard: no parking lane)
        W = lanes * lw + 2 * park
        if hwy == "motorway":
            W += (2.4 + 1.2) if oneway else 2 * 2.4        # shoulders (LA's: ~2.4 m outside, ~1.2 m inside)
        elif hwy in FREEWAY:
            W += 1.2 + 1.8
        lanes_m = lanes
    w_tag = feet(t.get("width"))
    if w_tag and 3.0 < w_tag < 40.0:
        W = w_tag
    # sidewalks: by class, unless the tags say none on a side
    sw = side
    sl = sr = sw
    s_all = t.get("sidewalk", t.get("sidewalk:both"))
    if s_all in ("no", "none"):
        sl = sr = 0.0
    if t.get("sidewalk:left") == "no" or s_all == "right":
        sl = 0.0
    if t.get("sidewalk:right") == "no" or s_all == "left":
        sr = 0.0
    if s_all in ("both", "separate", "yes") and side == 0.0 and hwy not in FREEWAY:
        sl = sr = 2.8
    if t.get("bridge") in ("yes", "viaduct") and hwy in FREEWAY:
        sl = sr = 0.0
    try:
        layer = int(t.get("layer", "1" if t.get("bridge") in ("yes", "viaduct") else "0"))
    except ValueError:
        layer = 0
    # markings: residential and service streets are unmarked (lanes 0); two-way streets carry the lanes per
    # direction; one-way roads all their lanes
    mark = 0 if hwy in ("residential", "unclassified", "living_street", "service") and not oneway else \
        (lanes_m if oneway else max(1, lanes_m // 2))
    layout = LAYOUT_FREEWAY if hwy == "motorway" else (LAYOUT_PARK if park > 0 else 0)
    return dict(cls=hwy, rank=rank, oneway=bool(oneway), hw=W / 2, swl=sl, swr=sr, lanes=int(mark),
                lw=lw, park=park, layout=layout, bridge=t.get("bridge") in ("yes", "viaduct"), layer=layer,
                tunnel=t.get("tunnel") == "yes", ring=t.get("junction") in ("roundabout", "circular"),
                name=t.get("name", t.get("ref", "")), freeway=hwy in FREEWAY)


# ---------------------------------------------------------------- the graph and its chains
def build_graph(osm, G):
    """the paved network: adj[a][b] = (way id, forward) for every link a → b between consecutive nodes"""
    specs, adj = {}, defaultdict(dict)
    lim_x, lim_z = G.W / 2 - MARGIN, G.H / 2 - MARGIN
    for wid, w in osm.ways.items():
        sp = way_spec(w.tags)
        if sp is None:
            continue
        inside = (np.abs(w.xz[:, 0]) < lim_x + 400) & (np.abs(w.xz[:, 1]) < lim_z + 400)
        if not inside.any():
            continue
        specs[wid] = sp
        for a, b in zip(w.refs[:-1], w.refs[1:]):
            if a != b:
                adj[a][b] = (wid, True)
                adj[b][a] = (wid, False)
    return specs, adj


def split_nodes(adj, specs, osm):
    """where chains break: dead ends, junctions (3+), and where the road's kind changes (a road becoming
    another class, or another width) — never where only the bridge flag changes (a deck mid-road)"""
    br = set()
    for a, nb in adj.items():
        if len(nb) != 2:
            br.add(a)
            continue
        (b1, (w1, _)), (b2, (w2, _)) = list(nb.items())
        s1, s2 = specs[w1], specs[w2]
        if s1["cls"] != s2["cls"] or abs(s1["hw"] - s2["hw"]) > 1.5 or s1["oneway"] != s2["oneway"] \
                or s1["lanes"] != s2["lanes"] or abs(s1["layer"] - s2["layer"]) > 0 and not (s1["bridge"] or s2["bridge"]):
            br.add(a)
    return br


def chains_of(adj, brk, through=None):
    """paths between break nodes; `through` {node: (b1, b2)}: at a merge node the through road's two
    links continue each other (the node is no break for them; the ramp ends there)"""
    through = through or {}
    seen, chains = set(), []

    def nxt(prev, b):
        if b in through:
            t1, t2 = through[b]
            return t2 if prev == t1 else (t1 if prev == t2 else None)
        if b in brk or len(adj[b]) != 2:
            return None
        c = [x for x in adj[b] if x != prev]
        return c[0] if c else None

    def walk(a, b):
        path = [a, b]
        seen.add((a, b)); seen.add((b, a))
        while True:
            c = nxt(path[-2], path[-1])
            if c is None or (path[-1], c) in seen:
                break
            seen.add((path[-1], c)); seen.add((c, path[-1]))
            path.append(c)
            if c == path[0]:
                break
        return path

    starts = [a for a in adj if a in brk or len(adj[a]) != 2]
    for a in starts:
        for b in adj[a]:
            if (a, b) in seen:
                continue
            if a in through and b in through[a]:
                continue                                   # (the through road is walked from its real ends)
            chains.append(walk(a, b))
    for a in adj:                                          # loops, and through roads with no break at all
        for b in adj[a]:
            if (a, b) not in seen:
                chains.append(walk(a, b))
    return chains


# ---------------------------------------------------------------- per chain: curve and its attributes
class Chain:
    pass


def make_chain(path, adj, specs, osm):
    c = Chain()
    c.path = path
    P = np.array([osm.nodes[n] for n in path])
    links = [adj[a][b] for a, b in zip(path[:-1], path[1:])]
    seg_len = np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 1e-6)
    C = catmull(P, 1.0)
    if len(C) < 2:
        return None
    # each curve sample's link — exactly: the curve passes through every node, and catmull() gives each
    # span int(length / step) points (+ the last node)
    if len(P) < 3:
        k = np.zeros(len(C), int)
    else:
        cnt = [max(2, int(L_ / 1.0) + 1) - 1 for L_ in np.linalg.norm(np.diff(P, axis=0), axis=1)]
        cnt[-1] += 1
        k = np.repeat(np.arange(len(cnt)), cnt)
        if len(k) != len(C):                               # (never, but the arc length is a safe fallback)
            sC, sP = arclen(C), np.concatenate([[0], np.cumsum(seg_len)])
            k = np.clip(np.searchsorted(sP, sC * sP[-1] / max(sC[-1], 1e-6), side="right") - 1, 0, len(links) - 1)
    k = np.clip(k, 0, len(links) - 1)
    c.C, c.links, c.k = C, links, k
    # the chain's own kind: its longest way's (lanes, markings and flags must be one per chain)
    lw = defaultdict(float)
    for (wid, _), L in zip(links, seg_len):
        lw[wid] += L
    main = max(lw, key=lw.get)
    c.main = main
    sp = specs[main]
    c.spec = sp
    fwd_main = np.mean([f for (w, f) in links if w == main]) > 0.5
    c.fwd = fwd_main                                       # the chain runs the way's direction
    n = len(C)
    # per sample: half width, sidewalks on the chain's +n / -n sides, bridge, layer
    hw = np.array([specs[links[i][0]]["hw"] for i in k])
    swp = np.empty(n); swn = np.empty(n)
    for j, i in enumerate(k):
        wid, f = links[i]
        s = specs[wid]
        # (+n is the RIGHT of travel here: x east, z south) — a way walked forwards has its right on +n
        swp[j], swn[j] = (s["swr"], s["swl"]) if f else (s["swl"], s["swr"])
    br = np.array([specs[links[i][0]]["bridge"] for i in k])
    c.tunnel = np.array([specs[links[i][0]]["tunnel"] for i in k])
    ly = np.array([specs[links[i][0]]["layer"] for i in k])
    # (changes along a chain eased over ~15 m: no step in a kerb)
    if n > 5:
        hw = ndi.gaussian_filter1d(hw, 5.0, mode="nearest")
        swp = ndi.gaussian_filter1d(swp, 3.0, mode="nearest")
        swn = ndi.gaussian_filter1d(swn, 3.0, mode="nearest")
    c.hw, c.swp, c.swn, c.bridge, c.layer = hw, swp, swn, br, ly
    c.oneway = sp["oneway"]
    c.med = np.zeros(n)                                    # the inner median's width (one-way, divided)
    c.med_side = 0
    c.barrier_mid = False
    return c


# ---------------------------------------------------------------- divided roads: partners and medians
def find_partners(chains):
    """a one-way chain with an anti-parallel one-way chain on its LEFT (the inside of a divided road,
    right-hand traffic) 4–40 m off: its median side and, per sample, the gap's half (the median it owns)"""
    pts, dirs, own, hts = [], [], [], []
    for ci, c in enumerate(chains):
        if not c.oneway:
            continue
        T = tangents(c.C) * (1 if c.fwd else -1)            # travel direction
        idx = np.arange(0, len(c.C), 2)
        pts.append(c.C[idx]); dirs.append(T[idx]); own.append(np.full(len(idx), ci)); hts.append(c.h[idx])
    if not pts:
        return
    pts, dirs, own, hts = np.vstack(pts), np.vstack(dirs), np.concatenate(own), np.concatenate(hts)
    tree = cKDTree(pts)
    for ci, c in enumerate(chains):
        if not c.oneway:
            continue
        T = tangents(c.C) * (1 if c.fwd else -1)
        N = np.stack([-T[:, 1], T[:, 0]], 1)                # +n of travel = its right
        lat = np.full(len(c.C), np.inf)
        cl = defaultdict(int)
        for i in range(len(c.C)):
            for j in tree.query_ball_point(c.C[i], 40.0):
                if own[j] == ci or dirs[j] @ T[i] > -0.9 or abs(hts[j] - c.h[i]) > 2.0:
                    continue
                v = pts[j] - c.C[i]
                l_ = -(v @ N[i])                            # + : on the left of travel
                if abs(v @ T[i]) < 6.0 and 3.0 < l_ < lat[i]:
                    lat[i] = l_
                    cl[own[j]] += 1
        ok = np.isfinite(lat)
        if ok.mean() < 0.35:
            continue
        # the gap's half less this carriageway's half width: the median strip it owns (gaps filled over
        # short stretches; none where the partner is far: a park between)
        half = np.where(ok, lat / 2 - c.hw, np.nan)
        s = np.arange(len(half))
        if ok.sum() >= 2:
            half = np.interp(s, s[ok], half[ok])
        half = ndi.gaussian_filter1d(np.clip(half, 0, 20), 4.0, mode="nearest")
        c.gap_half = half + c.hw                           # half the gap between the two centre lines
        c.med = np.where(half <= 7.0, np.clip(half - 0.05, 0, 7.0), 0.0)
        c.med[half < 0.35] = 0.0
        # (the left of travel is the chain's -n side if it runs the way's direction, else +n)
        c.med_side = -1 if c.fwd else 1
        if c.med_side < 0:
            c.swn = np.where(c.med > 0, c.med, 0.0)
        else:
            c.swp = np.where(c.med > 0, c.med, 0.0)
        partner = max(cl, key=cl.get) if cl else -1
        c.barrier_mid = c.spec["cls"] == "motorway" and ci < partner


# ---------------------------------------------------------------- heights
def ground_profile(G, c):
    """the road on the ground: the bare earth along it, smoothed (a road climbs in one even grade), its
    grade limited (12 % on city streets, 7 % on the freeways)"""
    g = G.at(G.g, c.C)
    h = ndi.gaussian_filter1d(g, 5.0 if c.spec["freeway"] else 3.0, mode="nearest") if len(g) > 6 else g
    lim = 0.07 if c.spec["freeway"] else 0.14
    return grade_limit(h, c.C, lim), g


# ---------------------------------------------------------------- junctions: clusters, trims, merges
def angle_of(d):
    return math.atan2(d[1], d[0])


def classify_merges(adj, specs, osm):
    """degree-3 nodes where a road carries straight on (its two links ~opposite) and the third leaves it at
    a narrow angle: a MERGE or DIVERGE (no plate). → {node: (through b1, through b2, branch b)}"""
    out = {}
    for a, nb in adj.items():
        if len(nb) != 3:
            continue
        pa = np.array(osm.nodes[a])
        items = []
        for b, (wid, f) in nb.items():
            # the direction out along the way, ~12 m (or to the next node)
            w = osm.ways[wid]
            i = w.refs.index(a) if a in w.refs else 0
            step = 1 if (w.refs[min(i + 1, len(w.refs) - 1)] == b) else -1
            q, acc, j = pa, 0.0, i
            while 0 <= j + step < len(w.refs) and acc < 12.0:
                j += step
                p2 = np.array(osm.nodes[w.refs[j]])
                acc += np.linalg.norm(p2 - q)
                q = p2
            d = q - pa
            items.append((b, d / (np.linalg.norm(d) + 1e-9), specs[wid]))
        best = None
        for x in range(3):
            for y in range(x + 1, 3):
                z = 3 - x - y
                straight = -(items[x][1] @ items[y][1])               # 1: exactly opposite
                br = max(items[z][1] @ items[x][1], items[z][1] @ items[y][1])   # the branch along one of them
                if straight > math.cos(math.radians(35)) and br > math.cos(math.radians(30)):
                    if best is None or straight > best[0]:
                        best = (straight, items[x][0], items[y][0], items[z][0])
        if best:
            sx = specs[adj[a][best[1]][0]]; sy = specs[adj[a][best[2]][0]]; sz = specs[adj[a][best[3]][0]]
            # (the through road is the bigger: a ramp is the branch off a freeway, never the reverse)
            # (a ramp: a link road, or anything leaving a freeway; city streets meeting at a narrow angle are
            #  a junction, plated like any other)
            ramp = sz["cls"].endswith("_link") or sx["freeway"] or sy["freeway"]
            if ramp and sz["rank"] <= max(sx["rank"], sy["rank"]) and sz["hw"] <= max(sx["hw"], sy["hw"]) + 0.5:
                out[a] = best[1:]
    return out
