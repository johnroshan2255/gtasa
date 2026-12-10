#!/usr/bin/env python3
"""THE LA MAP'S ROADS: OpenStreetMap's roads (© OpenStreetMap contributors, ODbL) built as real geometry on
the lidar's bare earth — asphalt, junction plates with rounded kerb corners, sidewalks, medians, freeway
barriers, bridge decks on columns, tunnel portals — and the ground graded and carved under them.

The network, the cross-sections and the merges: tools/la/roadnet.py. Los Santos' builder
(tools/build_roads.py, unchanged) lends its curve, plate, mesh and grading helpers and is the model for the
ribbons and plates. Here:

  1. HEIGHTS: a bridge's or tunnel's nodes solved as a membrane between its abutments; every chain's profile
     from the ground (bridged across what lies under a deck), grade-limited; then THE CLEARANCES — wherever
     one road's footprint lies over another's (or a railway, the river) the upper is lifted to clear it,
     and the lift spreads along the network at a road's grade through junctions and merges; the junctions
     levelled (each road eased into its junction's height); the profiles eased; repeated until settled;
  2. JUNCTIONS: nodes where 3+ roads meet CLUSTERED where a short link joins them (a divided road's crossing
     is four nodes: one plate); every arm trimmed back until its footprint clears every other arm's, then to
     where neighbouring kerb lines meet; arms that part side by side (a road dividing) run on together;
  3. SIDE BY SIDE: roads that run alongside at one level split the gap (the lesser yields; a ramp tapers
     into its freeway), then every ribbon's asphalt and sidewalk quads are RESOLVED polygon against polygon
     until no two overlap; the plates are their outlines less every ribbon and plate at their level;
  4. THE CHECK, exact: every surface built, as polygons with owners and heights; any two owners overlapping
     at less than an overpass's clearance is a collision. The build reports them (data/la/roads/report.json,
     with the steepest grades); there must be none.

    python3 tools/la/la_roads.py
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse import linalg as _spla  # noqa: F401  (sparse.linalg)
from scipy.spatial import cKDTree, Delaunay
import shapely
from shapely.geometry import LineString, Polygon, box as sbox
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import geo  # noqa: E402
import osmdata  # noqa: E402
from roadnet import (  # noqa: E402
    HM, OUT_R, OUT_T, TILE, KERB, LIP, CARVE, DECK, CLEAR, PARAPET, PIER_EVERY, ROAD_CLEAR, RAIL_CLEAR,
    RIVER_CLEAR, F_TWOWAY, F_XSTART, F_XEND, F_INNER_POS, F_INNER_NEG, MARGIN, LAGround, Chain, build_graph,
    split_nodes, chains_of, make_chain, find_partners, ground_profile, classify_merges,
)
from build_roads import (  # noqa: E402  (Los Santos' builder: its helpers, unchanged)
    arclen, cut, decimate, tangents, grade, grade_paved, nearest_line, densify, plate, simple, hull,
    grade_limit, runs, seg_cross, MeshBuf, strip, wall, both, box, column, FIELD_MAX,
    T_ROAD, T_JUNCTION, T_KERB, T_SIDEWALK, T_MEDIAN, T_EDGE, T_CONCRETE, T_TUNNEL, STRIDE,
)

DATA_R = geo.DATA / "roads"
TUNNEL_COVER = 4.0      # m of earth over a road at a mouth: a portal is built there
PORTAL = 5.5
TRAIL_HW = 1.1
CLUSTER_LINK = 32.0     # m: a chain this short between two junctions joins them into one
COLLIDE = 5.8           # m: two road surfaces closer than this one over the other collide (a deck's
                        #    1.8 m and 4 m of headroom)


# ================================================================ 1. heights
def solve_heights(G, osm, adj, specs):
    """THE DECKS' BASE: a node on the ground takes the bare earth; the nodes of a bridge or tunnel are solved
    as a membrane between them — a straight deck from abutment to abutment, a junction up on a structure
    held between all its approaches. → {node: h}"""
    def free_link(a, b):
        s = specs[adj[a][b][0]]
        return s["bridge"] or s["tunnel"]

    nodes = list(adj.keys())
    idx = {n: i for i, n in enumerate(nodes)}
    P = np.array([osm.nodes[n] for n in nodes])
    free = np.array([all(free_link(n, b) for b in adj[n]) for n in nodes])
    h = G.at(G.R, P).astype(np.float64)
    # (an ABUTMENT — a node where a bridge meets the road on the ground — stands at the edge of its fill: the
    #  ground right there is half the gap under the deck. Its height is the approach's, a few metres back)
    for n in nodes:
        fl = [free_link(n, b) for b in adj[n]]
        if any(fl) and not all(fl):
            qs = []
            for b, f in zip(adj[n], fl):
                if not f:
                    d = P[idx[b]] - P[idx[n]]
                    L_ = float(np.linalg.norm(d))
                    qs.append(P[idx[n]] + d / max(L_, 1e-6) * min(7.0, L_))
            h[idx[n]] = float(np.mean(G.at(G.R, np.array(qs))))
    rows, cols, ws = [], [], []
    for a in adj:
        for b in adj[a]:
            w = 1.0 / max(np.linalg.norm(P[idx[a]] - P[idx[b]]), 0.5)
            rows.append(idx[a]); cols.append(idx[b]); ws.append(w)
    Wm = sparse.csr_matrix((ws, (rows, cols)), shape=(len(nodes), len(nodes)))
    deg = np.asarray(Wm.sum(1)).ravel()
    fidx = np.flatnonzero(free & (deg > 0))
    if len(fidx):
        fixed = np.ones(len(nodes), bool); fixed[fidx] = False
        eps = 1e-5                                         # (a deck cut off from the ground rests on the earth)
        Lff = sparse.diags(deg[fidx] + eps) - Wm[fidx][:, fidx]
        rhs = Wm[fidx][:, np.flatnonzero(fixed)] @ h[fixed]
        h[fidx] = sparse.linalg.spsolve(Lff.tocsc(), rhs + eps * h[fidx])
    print(f"  heights: {len(fidx)} bridge / tunnel nodes solved between their abutments")
    return {n: float(h[idx[n]]) for n in nodes}


def chain_base(G, chains, specs, node_h):
    """every chain's base height: the ground's profile (smoothed along the road, its grade limited — the
    ground UNDER a bridge or over a tunnel is not the road's: bridged across before smoothing), and on a
    bridge or tunnel link the deck solved"""
    for c in chains:
        g = G.at(G.g, c.C).astype(np.float64)
        n = len(g)
        on = np.zeros(n, bool)
        deck = np.zeros(n)
        for j, li in enumerate(c.k):
            wid = c.links[li][0]
            if not (specs[wid]["bridge"] or specs[wid]["tunnel"]):
                continue
            a, b = c.plinks[li]
            pa, pb = c.pts[li], c.pts[li + 1]
            d = pb - pa
            t = float(np.clip((c.C[j] - pa) @ d / max(d @ d, 1e-9), 0, 1))
            deck[j] = node_h[a] * (1 - t) + node_h[b] * t
            on[j] = True
        gi = g.copy()
        if on.any() and not on.all():
            idx_ = np.arange(n)
            gi[on] = np.interp(idx_[on], idx_[~on], g[~on])
        elif on.all():
            gi = deck.copy()
        hg = ndi.gaussian_filter1d(gi, 5.0 if c.spec["freeway"] else 3.0, mode="nearest") if n > 6 else gi
        hg = grade_limit(hg, c.C, 0.07 if c.spec["freeway"] else 0.14 if c.spec["rank"] >= 5 else 0.24)
        h = np.where(on, deck, hg)
        if on.any() and n > 6:
            h = ndi.gaussian_filter1d(h, 2.0, mode="nearest")
        c.h, c.g, c.on = h, g, on
        c.base = h.copy()


def clearances(G, chains, merges, rails, rivers, quiet=False, plates=()):
    """EVERY ROAD OVER ANOTHER CLEARS IT — over its whole footprint, not its centre line alone. Wherever a
    bridge's footprint (or its approaches') lies over another road's, the upper must stand ROAD_CLEAR above
    the lower; over a railway RAIL_CLEAR, over the river RIVER_CLEAR. Each such requirement then spreads
    out along the network at the steepest grade a road may climb (6–8 %), THROUGH junctions and merges: the
    approaches become ramps — a fill, or a structure where it stands high — and nothing steps. Solved level
    by level: what a lower deck gains, the one over it gains too."""
    off = np.cumsum([0] + [len(c.C) for c in chains])
    N = int(off[-1])
    pts = np.vstack([c.C for c in chains])
    own = np.concatenate([np.full(len(c.C), ci) for ci, c in enumerate(chains)])
    tan = np.vstack([tangents(c.C) for c in chains])
    ext = np.concatenate([np.full(len(c.C), c.HW + max(float(np.max(c.swp_r)), float(np.max(c.swn_r)))) for c in chains])
    bridge = np.concatenate([c.bridge for c in chains])
    layer = np.concatenate([np.where(c.bridge, c.layer, 0) for c in chains])
    tunnel = np.concatenate([c.tunnel for c in chains])
    grade_c = np.array([0.055 if c.spec["cls"] == "motorway" else 0.065 if c.spec["freeway"] else 0.065 for c in chains])
    tree = cKDTree(pts)
    # the chains' end nodes (junctions, merges): two arms of one junction overlap there by design
    endpos = defaultdict(list)
    pathset = [set(n for n in c.path if n is not None) for c in chains]
    for ci, c in enumerate(chains):
        for n in (c.path[0], c.path[-1]):
            if n is not None:
                endpos[ci].append(np.array(pos_of(n)))
    # candidates: the bridges and their approaches (± 60 m along the chain)
    cand = np.zeros(N, bool)
    for ci, c in enumerate(chains):
        if c.bridge.any():
            cand[off[ci]:off[ci + 1]] = ndi.binary_dilation(c.bridge, np.ones(121, bool))
    I0 = np.flatnonzero(cand & ~tunnel)
    pairs = []                                   # (upper sample i, lower sample j)
    emax = float(ext.max())
    for s0 in range(0, len(I0), 4000):
        Ii = I0[s0:s0 + 4000]
        nb = tree.query_ball_point(pts[Ii], ext[Ii] + emax + 0.5)
        I = np.repeat(Ii, [len(x) for x in nb])
        J = np.concatenate([np.asarray(x, int) for x in nb]) if len(I) else np.zeros(0, int)
        k = (own[I] != own[J]) & ~tunnel[J]
        I, J = I[k], J[k]
        d = np.linalg.norm(pts[I] - pts[J], axis=1)
        k = (d < ext[I] + ext[J] + 0.5) & (np.abs(np.sum(tan[I] * tan[J], 1)) < 0.85)
        pairs.append(np.stack([I[k], J[k]], 1))
    pairs = np.vstack(pairs) if pairs else np.zeros((0, 2), int)
    # (not where the two are arms of one junction: within 55 m of an end node the other passes or ends at)
    by_cc = defaultdict(list)
    for r, (i, j) in enumerate(pairs):
        by_cc[(int(own[i]), int(own[j]))].append(r)
    groups = {}
    for (ca, cb), rs in by_cc.items():
        rs = np.array(rs)
        near_nodes = []
        for n in (chains[ca].path[0], chains[ca].path[-1]):
            if n is not None and (n in pathset[cb] or any(np.linalg.norm(np.array(pos_of(n)) - q) < 45 for q in endpos[cb])):
                near_nodes.append(np.array(pos_of(n)))
        for n in (chains[cb].path[0], chains[cb].path[-1]):
            if n is not None and n in pathset[ca]:
                near_nodes.append(np.array(pos_of(n)))
        if near_nodes:
            Q = np.array(near_nodes)
            dn = np.min(np.linalg.norm(pts[pairs[rs, 0]][:, None] - Q[None], axis=2), 1)
            rs = rs[dn > 55.0]
        if not len(rs):
            continue
        # (each place the two cross is its own event: a ramp may pass over a road here and under it there)
        ia_ = pairs[rs, 0]
        o_ = np.argsort(ia_, kind="stable")
        rs, ia_ = rs[o_], ia_[o_]
        cutp = np.flatnonzero(np.diff(ia_) > 30) + 1
        for e, part in enumerate(np.split(rs, cutp)):
            groups[(ca, cb, e)] = part
    # WHICH IS THE UPPER, per crossing: the one that is a bridge where they overlap; if both are, the higher
    # layer (OSM's layers compare only there, within one structure), else the higher as they stand; if neither
    # is tagged right there (the footprints are wider than the tagged span), the one whose bridge is nearer
    base = np.concatenate([c.h for c in chains])
    bidx = [np.flatnonzero(c.bridge) + off[ci] for ci, c in enumerate(chains)]

    def to_bridge(ci, ii):
        if not len(bidx[ci]):
            return 1e9
        return float(np.min(np.abs(bidx[ci][None, :] - ii[:, None])))
    events = defaultdict(list)                   # (chain, chain) sorted -> [(centre, the upper chain or None)]
    upper = {}
    for (ca, cb, e), rs in groups.items():
        ia, jb = pairs[rs, 0], pairs[rs, 1]
        cen = pts[ia].mean(0)
        key = (min(ca, cb), max(ca, cb))
        hit = [u for q, u in events[key] if np.linalg.norm(q - cen) < 45.0]
        if hit:
            upper[(ca, cb, e)] = hit[0]
            continue
        ba, bb = bool(bridge[ia].any()), bool(bridge[jb].any())
        if ba and bb:
            la, lb_ = int(layer[ia][bridge[ia]].max()), int(layer[jb][bridge[jb]].max())
            up = (ca if la > lb_ else cb) if la != lb_ else (ca if base[ia].mean() >= base[jb].mean() else cb)
        elif ba or bb:
            up = ca if ba else cb
        else:
            da, db = to_bridge(ca, ia), to_bridge(cb, jb)
            if min(da, db) > 45:
                up = None
            elif abs(da - db) > 5:
                up = ca if da < db else cb
            else:
                up = ca if base[ia].mean() >= base[jb].mean() else cb
        events[key].append((cen, up))
        upper[(ca, cb, e)] = up
    # the graph the requirements spread through: along each chain, and across junction and merge nodes
    hub = {}
    nbr = defaultdict(list)                      # sample -> [(sample, cost per metre of height)]
    for ci, c in enumerate(chains):
        for st, n in ((True, c.path[0]), (False, c.path[-1])):
            if n is not None:
                hub.setdefault(n, []).append(off[ci] if st else off[ci + 1] - 1)
    for ci, c in enumerate(chains):
        for n in c.path[1:-1]:
            if n in merges or n in hub:
                q = np.array(pos_of(n))
                hub.setdefault(n, []).append(off[ci] + int(np.argmin(np.sum((c.C - q) ** 2, 1))))
    for n, lst in hub.items():
        for a in lst:
            for b in lst:
                if a != b:
                    nbr[a].append((b, 0.0))
    seglen = [np.linalg.norm(np.diff(c.C, axis=0), axis=1) for c in chains]
    import heapq
    hmin = np.full(N, -np.inf)
    rail_pts = np.vstack([catmull_line(L) for L in rails]) if rails else np.zeros((0, 2))
    river_pts = np.vstack([catmull_line(L) for L in rivers]) if rivers else np.zeros((0, 2))
    fixed_lb = np.full(N, -np.inf)               # over the railway and the river (the bridges themselves)
    Ib = np.flatnonzero(bridge)
    for P_, clear, reach in ((rail_pts, RAIL_CLEAR, 3.0), (river_pts, RIVER_CLEAR, 14.0)):
        if len(P_) and len(Ib):
            d, k = cKDTree(P_).query(pts[Ib])
            m = d < ext[Ib] + reach
            fixed_lb[Ib[m]] = np.maximum(fixed_lb[Ib[m]], G.at(G.R, P_[k[m]]) + clear)
    # over a junction's plate (wider than its arms' footprints: the corners): a road passing over it that is
    # no arm of it clears the whole plate — `plates`: [(outline, height, its arms' chains)]
    plates = [pl for pl in plates if len(pl[0]) >= 3]
    gnd = np.concatenate([c.g for c in chains])
    Ip = np.flatnonzero(~tunnel & (cand | (base > gnd + 2.5)))       # (whatever stands off the ground)
    if plates and len(Ip):
        tp = STRtree([Polygon(pl[0]) for pl in plates])
        a_, b_ = tp.query(shapely.points(pts[Ip]), predicate="intersects")      # (its centre line over the plate;
        #  a road merely beside a plate, higher: the plate is cut back from under its edge, build_meshes)
        for i, k in zip(Ip[a_], b_):
            _, Hp, arms_ = plates[k]
            if int(own[i]) not in arms_ and base[i] > Hp + 2.0:
                fixed_lb[i] = max(fixed_lb[i], Hp + ROAD_CLEAR)
    nlift = 0
    for _pass in range(5):
        cur = np.maximum(base, hmin)
        lb = fixed_lb.copy()
        for (ca, cb, e), rs in groups.items():
            up = upper[(ca, cb, e)]
            if up is None:
                continue
            if up == ca:
                np.maximum.at(lb, pairs[rs, 0], cur[pairs[rs, 1]] + ROAD_CLEAR)
            else:                                    # (the other is over this one, here)
                np.maximum.at(lb, pairs[rs, 1], cur[pairs[rs, 0]] + ROAD_CLEAR)
        # spread: H(v) = max over requirements b of lb(b) - grade x distance(v, b), through the network
        H = lb.copy()
        heap = [(-H[i], int(i)) for i in np.flatnonzero(np.isfinite(lb) & (lb > cur + 0.02))]
        heapq.heapify(heap)
        while heap:
            negv, v = heapq.heappop(heap)
            val = -negv
            if val < H[v] - 1e-9:
                continue
            ci = int(own[v])
            g_ = grade_c[ci]
            for u in (v - 1, v + 1):
                if off[ci] <= u < off[ci + 1]:
                    nv = val - g_ * seglen[ci][min(u, v) - off[ci]]
                    if nv > H[u] + 1e-6 and nv > cur[u]:
                        H[u] = nv
                        heapq.heappush(heap, (-nv, u))
            for u, _ in nbr.get(v, ()):
                if val > H[u] + 1e-6 and val > cur[u]:
                    H[u] = val
                    heapq.heappush(heap, (-val, u))
        new = np.maximum(hmin, H)
        moved = float(np.max(np.where(np.isfinite(new), new - np.maximum(hmin, base), 0)))
        hmin = new
        nlift = int(np.sum(hmin > base + 0.05))
        if moved < 0.03:
            break
    for ci, c in enumerate(chains):
        hm = hmin[off[ci]:off[ci + 1]]
        h = np.maximum(c.h, hm)
        if len(h) > 6 and np.any(hm > c.h + 0.02):
            # (the ramps' crests and feet eased; the requirement itself is kept)
            h = np.maximum(np.maximum(ndi.gaussian_filter1d(h, 3.0, mode="nearest"), hm), c.h)
        c.hmin = np.maximum(hm, getattr(c, "hmin", -np.inf))
        c.h = h
    if quiet:
        return
    dbg = []
    for (ca, cb, e), rs in groups.items():
        if upper[(ca, cb, e)] == ca:
            i = pairs[rs, 0]
            lift = float(np.max(hmin[i] - base[i]))
            dbg.append((round(lift, 1), ca, cb, chains[ca].spec["cls"], chains[ca].spec["name"], chains[cb].spec["cls"],
                        chains[cb].spec["name"], np.round(pts[i].mean(0)).tolist(), bool(bridge[i].any()), bool(bridge[pairs[rs, 1]].any())))
    (DATA_R / "clear_dbg.json").write_text(json.dumps(sorted(dbg, reverse=True), indent=0))
    nb_ = sum(1 for v in upper.values() if v is None)
    print(f"  clearances: {len(groups)} overlaps of one road's footprint with another's, {nb_} pairs with no bridge "
          f"between them; {nlift} m of road lifted to clear what passes under")


def ease_profiles(chains):
    """every profile eased (no kink where a bridge's deck, a fill and the ground's own profile meet) — its
    ends, at their junctions, held; the clearances kept; where a lift ends against a lower profile, no step:
    the rise spread at a road's grade"""
    for c in chains:
        n = len(c.h)
        if n < 12:
            continue
        s_ = arclen(c.C)
        hs = ndi.gaussian_filter1d(c.h, 5.0 if c.spec["freeway"] else 3.0, mode="nearest")
        wgt = np.clip(np.minimum(s_, s_[-1] - s_) / 10.0, 0, 1)
        wgt = wgt * wgt * (3 - 2 * wgt)
        h = np.maximum(c.h + (hs - c.h) * wgt, c.hmin)
        ds = np.maximum(np.diff(s_), 1e-3) * (0.065 if c.spec["freeway"] else 0.075)
        for i in range(1, n):
            h[i] = max(h[i], h[i - 1] - ds[i - 1])
        for i in range(n - 2, -1, -1):
            h[i] = max(h[i], h[i + 1] - ds[i])
        c.h = h


def catmull_line(L):
    """a polyline's points every ~2 m"""
    s = arclen(L)
    t = np.arange(0, s[-1] + 1e-6, 2.0)
    return np.stack([np.interp(t, s, L[:, 0]), np.interp(t, s, L[:, 1])], 1)


def off_ground(chains):
    """per chain: w, 0 where the road lies on the ground … 1 where it stands off it (a deck, a walled fill);
    a rise of less than CLEAR with no bridge in it is an EMBANKMENT: the ground is built up under it"""
    for c in chains:
        h, g = c.h, c.g
        up = (h - g) > 1.0
        if len(up) > 8:
            up = ndi.binary_opening(up, np.ones(7, bool))
        for i0, i1 in runs(up):
            if float(np.max(h[i0:i1] - g[i0:i1])) < CLEAR and not c.bridge[i0:i1].any():
                up[i0:i1] = False
        up |= c.bridge & ((h - g) > 0.6)
        if len(up) > 10:
            up = ndi.binary_dilation(up, np.ones(9, bool))
        c.w = np.clip((ndi.gaussian_filter1d(up.astype(float), 2.5, mode="nearest") - 0.05) / 0.9, 0, 1) \
            if len(up) > 1 else up * 1.0
        c.free = up
        # (in a tunnel only where the hill stands a portal's height over the road: before that, an open cut)
        c.tun = c.tunnel & ((g - h) > TUNNEL_COVER)
        if len(c.tun) > 12:
            c.tun = ndi.binary_opening(c.tun, np.ones(9, bool))


def level(chains, clusters, trim, gores):
    """JUNCTIONS LEVELLED: the roads meeting at a junction reach it at one height (the median of what each
    would have; never lower than the clearances along its arms allow), junctions close together solved
    together (no street between two climbs over 25 %). Each road is then EASED into its junction's height
    over a long run (so it adds no more than ~5 % to a street's grade, ~3 % to a freeway's), held within 6 %
    of the junction's height across the junction itself. A ramp at a merge is eased to the road it joins."""
    GJ_IN, GMAX = 0.06, 0.25
    Hs, at_end = {}, {}
    for cid, J in clusters.items():
        hs = [float(chains[a.ci].h[0 if a.st else -1]) for a in J["arms"]]
        if len(hs) >= 2 and np.ptp(hs) < 6.0:
            Hs[cid] = float(np.median(hs))
            for a in J["arms"]:
                at_end[(a.ci, a.st)] = cid

    def reach(c, sd, t):
        g_ = 0.07 if c.spec["freeway"] else 0.09
        return GJ_IN * np.minimum(sd, t) + g_ * np.maximum(sd - t, 0)
    Hreq = defaultdict(lambda: -np.inf)
    for (ci, st), cid in at_end.items():
        c = chains[ci]
        if not np.isfinite(c.hmin).any():
            continue
        sc = arclen(c.C)
        sd = sc if st else sc[-1] - sc
        Hreq[cid] = max(Hreq[cid], float(np.max(c.hmin - reach(c, sd, trim[(ci, st)]))))
    for cid in Hs:
        Hs[cid] = max(Hs[cid], Hreq[cid])
    links = []
    for ci, c in enumerate(chains):
        ja, jb = at_end.get((ci, True)), at_end.get((ci, False))
        if ja is None or jb is None or ja == jb:
            continue
        L = arclen(c.C)[-1]
        ta, tb = trim[(ci, True)], trim[(ci, False)]
        links.append((ja, jb, GJ_IN * min(ta + tb, L) + GMAX * max(L - ta - tb, 0.0)))
    for _ in range(300):
        moved = 0
        for ja, jb, md in links:
            d = Hs[ja] - Hs[jb]
            if abs(d) > md + 1e-3:
                e = (abs(d) - md) / 2 * np.sign(d)
                Hs[ja] = max(Hs[ja] - e, Hreq[ja]); Hs[jb] = max(Hs[jb] + e, Hreq[jb])
                moved += 1
        if not moved:
            break
    cons = defaultdict(list)
    for (ci, st), cid in at_end.items():
        sc = arclen(chains[ci].C)
        cons[ci].append((Hs[cid], sc if st else sc[-1] - sc, trim[(ci, st)]))
    for g in gores:
        c, T = chains[g["ci"]], chains[g["tc"]]
        p0 = np.array(pos_of(g["node"]))
        Hm = float(T.h[int(np.argmin(np.linalg.norm(T.C - p0, axis=1)))])
        sc = arclen(c.C)
        cons[g["ci"]].append((Hm, sc if g["st"] else sc[-1] - sc, g["t"]))
    nchg = 0
    for ci, cl in cons.items():
        c = chains[ci]
        fw = c.spec["freeway"]
        L = float(arclen(c.C)[-1])
        h = c.h.astype(np.float64).copy()
        gs = 0.03 if fw else 0.05
        for Hj, sd, t in cl:
            delta = Hj - h[int(np.argmin(sd))]
            D = max(50.0 if fw else 25.0, 1.5 * abs(delta) / gs)
            D = min(D, L if len(cl) == 1 else 0.6 * L)
            u = np.clip(1.0 - sd / max(D, 1e-3), 0, 1)
            h = h + delta * u * u * (3 - 2 * u)
        lo, hi = np.full(len(h), -np.inf), np.full(len(h), np.inf)
        for Hj, sd, t in cl:
            f = reach(c, sd, t)
            hi = np.minimum(hi, Hj + f); lo = np.maximum(lo, Hj - f)
        # (a short street between two junctions far apart in height: where the corridors cross, their mean)
        hn = np.where(lo > hi, (lo + hi) / 2, np.clip(h, lo, hi))
        if np.abs(hn - c.h).max() > 0.02:
            if len(hn) > 6:
                hs_ = ndi.gaussian_filter1d(hn, 1.5, mode="nearest")
                hs_[0], hs_[-1] = hn[0], hn[-1]
                hn = hs_
            c.h = hn
            nchg += 1
    return nchg


# ================================================================ 2. junctions
class Arm:
    pass


def arm_of(c, ci, st):
    """a chain seen leaving its junction at its start (st) or end"""
    a = Arm()
    a.ci, a.st = ci, st
    a.C = c.C if st else c.C[::-1]
    a.s = arclen(a.C)
    a.L = float(a.s[-1])
    a.hw = c.HW
    a.swl = float(np.max(c.swp_r)) if st else float(np.max(c.swn_r))     # outgoing +n side
    a.swr = float(np.max(c.swn_r)) if st else float(np.max(c.swp_r))
    a.h = c.h if st else c.h[::-1]
    a.w = c.w if st else c.w[::-1]
    a.tun = c.tun if st else c.tun[::-1]
    a.free = c.spec["freeway"]
    a.rank = c.spec["rank"]
    return a


def pt(a, t):
    t = min(max(t, 0.0), a.L)
    return np.array([np.interp(t, a.s, a.C[:, 0]), np.interp(t, a.s, a.C[:, 1])])


def dir_at(a, t):
    p, q = pt(a, t), pt(a, min(t + 1.5, a.L))
    if np.linalg.norm(q - p) < 1e-6:
        p = pt(a, max(t - 1.5, 0))
        q = pt(a, t)
    d = q - p
    return d / (np.linalg.norm(d) + 1e-9)


def overlaps(a, ta, b, tb, margin, span=36.0):
    """does arm a's footprint beyond ta reach into arm b's beyond tb? (a's cross-sections tested against
    b's centre line: within b's half width + margin, and ahead of b's trimmed end)"""
    ts = np.arange(ta, min(ta + span, a.L - 0.5) + 1e-6, 1.0)
    if not len(ts):
        return False
    tb_end = min(tb + span + 10.0, b.L)
    sb = np.arange(tb, tb_end + 1e-6, 0.5)
    if len(sb) < 2:
        return False
    Qb = np.stack([np.interp(sb, b.s, b.C[:, 0]), np.interp(sb, b.s, b.C[:, 1])], 1)
    db = dir_at(b, tb)
    offs = np.linspace(-(a.hw + a.swr), a.hw + a.swl, 7)
    Wb = b.hw + max(b.swl, b.swr) + margin
    tr = cKDTree(Qb)
    for t in ts:
        p = pt(a, t)
        d = dir_at(a, t)
        n = np.array([-d[1], d[0]])
        Q = p + n * offs[:, None]
        dist, j = tr.query(Q)
        ahead = (j > 0) | ((Q - Qb[0]) @ db > 0)
        if np.any((dist < Wb) & ahead):
            return True
    return False


def fork(a, b, deg=26.0):
    """two arms that leave a junction SIDE BY SIDE — a road parting into its two carriageways, two ramps
    parting — under 26° apart over their first 30 m. Trimming them apart would take tens of metres of both
    (and leave a plate as long, between ends metres apart in height): they are left to run from the junction
    together, and where they overlap each is drawn back to their midline (squeeze, resolve) — one road that
    divides, as built. (On a hillside, up to 40°: two streets parting, one climbing, one falling, a wall
    growing between them — junctions() widens the angle where the trimmed ends would stand metres apart.)"""
    La, Lb = min(30.0, a.L * 0.8), min(30.0, b.L * 0.8)
    if min(La, Lb) < 12.0 or np.linalg.norm(pt(a, 0) - pt(b, 0)) > 14.0:
        return False
    da, db = pt(a, La) - pt(a, 0), pt(b, Lb) - pt(b, 0)
    return float(da @ db) / (np.linalg.norm(da) * np.linalg.norm(db) + 1e-9) > math.cos(math.radians(deg))


def junctions(G, chains, adj, merges):
    """the junction clusters: {cid: dict(nodes, centre, arms [(ci, st)])}, the trims {(ci, st): m}, and the
    chains folded into a junction"""
    ends = defaultdict(list)
    for ci, c in enumerate(chains):
        for st, n in ((True, c.path[0]), (False, c.path[-1])):
            if n is not None and n not in merges and len(adj[n]) >= 2:
                ends[n].append((ci, st))
    ends = {n: v for n, v in ends.items() if len(adj[n]) >= 3 or len(v) >= 2}
    # roads cut off at the map's edge whose ends overlap each other (their junction lies beyond it): trimmed
    # back like a junction's arms — with no plate
    cut_arms = [arm_of(c, ci, st) for ci, c in enumerate(chains)
                for st, n in ((True, c.path[0]), (False, c.path[-1])) if n is None]
    cut_pairs = []
    for i, a in enumerate(cut_arms):
        for b in cut_arms[i + 1:]:
            if np.linalg.norm(a.C[0] - b.C[0]) < 60 and (overlaps(a, 0, b, 0, 0.5) or overlaps(b, 0, a, 0, 0.5)):
                for x in (a, b):
                    key = ("cut", x.ci, x.st)
                    _POS[key] = (float(x.C[0, 0]), float(x.C[0, 1]))
                    ends[key] = [(x.ci, x.st)]
                cut_pairs.append((("cut", a.ci, a.st), ("cut", b.ci, b.st)))
    parent = {n: n for n in ends}

    def find(n):
        while parent[n] != n:
            parent[n] = parent[parent[n]]
            n = parent[n]
        return n

    members = {n: [n] for n in ends}

    def union(a, b, span=45.0):
        """join two junctions — unless the one they make would span more than `span` m (no chain of
        junctions joined link by link down a street)"""
        ra, rb = find(a), find(b)
        if ra == rb:
            return True
        Q = np.array([pos_of(n) for n in members[ra] + members[rb]])
        if np.max(np.linalg.norm(Q[:, None] - Q[None], axis=2)) > span:
            return False
        parent[ra] = rb
        members[rb] += members.pop(ra)
        return True

    for ci, c in enumerate(chains):
        a, b = c.path[0], c.path[-1]
        if a in ends and b in ends and a != b and arclen(c.C)[-1] < CLUSTER_LINK and abs(c.h[0] - c.h[-1]) < 2.5 \
                and not c.w.max() > 0.5 and not c.spec["ring"]:
            union(a, b)                        # (a roundabout's ring is a road: its junctions stay apart)
    for ka, kb in cut_pairs:
        union(ka, kb, 1e9)
    absorbed = set()
    for _ in range(14):
        groups = defaultdict(list)
        for n in ends:
            groups[find(n)].append(n)
        clusters, trim, merged = {}, {}, False
        for root, ns in groups.items():
            mset = set(ns)
            arms = []
            for n in ns:
                for ci, st in ends[n]:
                    c = chains[ci]
                    other = c.path[-1] if st else c.path[0]
                    if other in parent and find(other) == root and other in mset and arclen(c.C)[-1] < CLUSTER_LINK + 15:
                        absorbed.add(ci)
                        continue
                    if ci in absorbed:
                        continue
                    arms.append(arm_of(c, ci, st))
            if not arms:
                continue
            cen = np.mean([np.array(pos_of(n)) for n in ns], 0)
            for a in arms:
                trim[(a.ci, a.st)] = 1.0
            # trims: each pair of arms pushed back together until neither footprint reaches the other
            forks = {(x, y) for x in range(len(arms)) for y in range(x + 1, len(arms)) if fork(arms[x], arms[y])}
            for _try in range(2):
                for a in arms:
                    trim[(a.ci, a.st)] = 1.0
                for _it in range(200):
                    moved = False
                    for x in range(len(arms)):
                        for y in range(x + 1, len(arms)):
                            if (x, y) in forks:
                                continue
                            a, b = arms[x], arms[y]
                            m = 1.0 if (a.free and b.free) else 2.5
                            ka, kb = (a.ci, a.st), (b.ci, b.st)
                            # (capped: two arms running on side by side are no junction's business beyond
                            #  this — they are squeezed to meet at their midline, squeeze())
                            ca, cb = min(a.L - 1.0, cap(a)), min(b.L - 1.0, cap(b))
                            while (overlaps(a, trim[ka], b, trim[kb], m) or overlaps(b, trim[kb], a, trim[ka], m)) \
                                    and (trim[ka] < ca or trim[kb] < cb):
                                if trim[ka] < ca:
                                    trim[ka] += 0.5
                                if trim[kb] < cb:
                                    trim[kb] += 0.5
                                moved = True
                    if not moved:
                        break
                corner_trims(arms, trim, cen)
                # (the trimmed ends metres apart in height: no plate could join them — the pairs that part at a
                #  shallow angle run on together instead)
                ye = [float(np.interp(trim[(a.ci, a.st)], a.s, a.h)) for a in arms]
                wide = {(x, y) for x in range(len(arms)) for y in range(x + 1, len(arms))
                        if (x, y) not in forks and fork(arms[x], arms[y], 40.0)
                        and max(trim[(arms[x].ci, arms[x].st)], trim[(arms[y].ci, arms[y].st)]) > 12.0}
                if _try == 0 and len(arms) >= 2 and np.ptp(ye) > 3.5 and wide:
                    forks |= wide
                    continue
                break
            clusters[root] = dict(nodes=ns, centre=cen, arms=arms, edge=any(isinstance(n, tuple) for n in ns))
        # two plates that would overlap: one junction
        hulls = {}
        for root, J in clusters.items():
            if len(J["arms"]) >= 2:
                hulls[root] = plate_hull(J["arms"], trim)
        roots = list(hulls)
        if roots:
            cen_ = np.array([hulls[r].mean(0) for r in roots])
            rad_ = np.array([np.max(np.linalg.norm(hulls[r] - hulls[r].mean(0), axis=1)) for r in roots])
            tr_ = cKDTree(cen_)
            for i, k in tr_.query_pairs(float(2 * rad_.max()) + 1):
                if np.linalg.norm(cen_[i] - cen_[k]) < rad_[i] + rad_[k] and convex_overlap(hulls[roots[i]], hulls[roots[k]]):
                    hi_ = [float(np.median([chains[a.ci].h[0 if a.st else -1] for a in clusters[r]["arms"]])) for r in (roots[i], roots[k])]
                    if abs(hi_[0] - hi_[1]) < COLLIDE:
                        merged |= union(clusters[roots[i]]["nodes"][0], clusters[roots[k]]["nodes"][0], 75.0)
        # a chain whose two trims leave nothing between its junctions: folded into one junction
        for ci, c in enumerate(chains):
            if ci in absorbed:
                continue
            L = arclen(c.C)[-1]
            ta, tb = trim.get((ci, True), 0.0), trim.get((ci, False), 0.0)
            a, b = c.path[0], c.path[-1]
            if ta + tb > L - 2.0 and a in parent and b in parent and find(a) != find(b) \
                    and abs(c.h[0] - c.h[-1]) < 3.0 and L < 80:
                merged |= union(a, b, 60.0)
        if not merged:
            break
    return clusters, trim, absorbed


_POS = {}


def cap(a):
    return 70.0 if a.free else 40.0


def corner_trims(arms, trim, cen):
    """every kerb corner within its junction: two neighbouring arms' outer kerb lines meet at or behind both
    arms' trimmed ends (else the rounded corner swings back along an arm, over its sidewalk) — each arm
    trimmed back to where they meet"""
    if len(arms) < 2:
        return
    for _ in range(8):
        E = []
        for a in arms:
            t = trim[(a.ci, a.st)]
            p, d = pt(a, t), dir_at(a, t)
            n = np.array([-d[1], d[0]])
            E.append((a, p + n * (a.hw + a.swl), p - n * (a.hw + a.swr), d, p))
        order = np.argsort([math.atan2(e[4][1] - cen[1] + e[3][1] * 5, e[4][0] - cen[0] + e[3][0] * 5) for e in E])
        E = [E[k] for k in order]
        moved = False
        for k in range(len(E)):
            (a, Lo, _, da, _), (b, _, Ro, db, _) = E[k], E[(k + 1) % len(E)]
            if a is b:
                continue
            M = np.array([[da[0], -db[0]], [da[1], -db[1]]])
            if abs(np.linalg.det(M)) < 0.25:
                continue                                    # (near parallel, or straight across: no corner)
            sa, sb = np.linalg.solve(M, Ro - Lo)
            for arm, sv in ((a, sa), (b, sb)):
                key = (arm.ci, arm.st)
                top = min(arm.L - 1.0, cap(arm))
                if 0.3 < sv < 60 and trim[key] < top:
                    trim[key] = min(trim[key] + sv + 0.5, top)
                    moved = True
        if not moved:
            break


def plate_hull(arms, trim):
    """a junction's plate, roughly: the hull of its arms' trimmed ends (sidewalks included)"""
    pts = []
    for a in arms:
        t = trim[(a.ci, a.st)]
        p, d = pt(a, t), dir_at(a, t)
        n = np.array([-d[1], d[0]])
        pts += [p + n * (a.hw + a.swl), p - n * (a.hw + a.swr)]
    return hull(np.array(pts)) if len(pts) >= 3 else np.array(pts)


def convex_overlap(A, B, eps=0.3):
    """do two convex polygons overlap by more than eps (separating axes)?"""
    if len(A) < 3 or len(B) < 3:
        return False
    for P_ in (A, B):
        for p, q in zip(P_, np.roll(P_, -1, 0)):
            e = q - p
            n = np.array([-e[1], e[0]]) / (np.linalg.norm(e) + 1e-9)
            a, b = A @ n, B @ n
            if a.max() < b.min() + eps or b.max() < a.min() + eps:
                return False
    return True


def pos_of(n):
    return _POS[n]


# ================================================================ side by side: the squeeze
def squeeze(chains, cuts, yields=frozenset()):
    """ROADS SIDE BY SIDE MEET, NEVER OVERLAP: wherever two drawn ribbons at one level run roughly parallel
    closer than their footprints (asphalt + sidewalks) allow — a ramp alongside its freeway, a frontage road,
    an alley behind a street, OSM's carriageways drawn tight — the gap between their centre lines is split
    between them in proportion to their widths — unless one is the lesser road (a ramp beside its freeway, an
    alley beside a street): it yields, clipped against the other's edge, so a ramp tapers into its freeway
    exactly as a real one does (no gore to build). `yields`: (ramp, through road) pairs at merges — the ramp
    yields to the through road's asphalt alone (its sidewalk, if any, gives way over the ramp).
    Per drawn sample: how far each side may reach (m; negative: the ribbon starts beyond its centre line)."""
    pts, own, tan, hh, ep, en, rk = [], [], [], [], [], [], []
    for ci, (Pc, sc, t0, t1) in cuts.items():
        c = chains[ci]
        T = tangents(Pc)
        S = arclen(c.C)
        pts.append(Pc); own.append(np.full(len(Pc), ci)); tan.append(T)
        hh.append(np.interp(sc, S, c.h)); rk.append(np.full(len(Pc), c.spec["rank"]))
        ep.append(c.HW + np.interp(sc, S, c.swp_r)); en.append(c.HW + np.interp(sc, S, c.swn_r))
    off = np.cumsum([0] + [len(p) for p in pts])
    pts, own, tan, hh, ep, en, rk = map(np.concatenate, (pts, own, tan, hh, ep, en, rk))
    hwa = np.concatenate([np.full(off[k + 1] - off[k], chains[ci].HW) for k, ci in enumerate(cuts)])
    nrm = np.stack([-tan[:, 1], tan[:, 0]], 1)
    tree = cKDTree(pts)
    R = float(2 * max(ep.max(), en.max()) + 0.5)
    nsq = 0
    for k, ci in enumerate(cuts):
        i0, i1 = off[k], off[k + 1]
        lim = {+1: np.full(i1 - i0, 1e3), -1: np.full(i1 - i0, 1e3)}
        nb = tree.query_ball_point(pts[i0:i1], R)
        I = np.repeat(np.arange(i0, i1), [len(x) for x in nb])
        J = np.concatenate([np.asarray(x, int) for x in nb]) if len(I) else np.zeros(0, int)
        keep = own[J] != ci
        I, J = I[keep], J[keep]
        if not len(I):
            chains[ci].lim_c = lim
            continue
        par = np.abs(np.sum(tan[I] * tan[J], 1)) > 0.8
        lvl = np.abs(hh[I] - hh[J]) < COLLIDE
        v = pts[J] - pts[I]
        along = np.abs(np.sum(v * tan[I], 1))
        ok = par & lvl & (along < 2.5)
        I, J, v = I[ok], J[ok], v[ok]
        # (EXACTLY, across this road: where its cross-section line meets the other's centre line, and the
        #  other's half width as that line cuts it — wider by 1 / cos of the angle between the two)
        cs = np.sum(tan[I] * tan[J], 1)
        lat = -(v[:, 0] * tan[J][:, 1] - v[:, 1] * tan[J][:, 0]) / cs
        acs = np.abs(cs)
        sg = np.where(lat >= 0, 1, -1)
        ea = np.where(sg > 0, ep[I], en[I])
        # (the other's side that faces this one)
        face = np.sum((pts[I] - pts[J]) * nrm[J], 1) > 0
        eb = np.where(face, ep[J], en[J])
        oj = own[J]
        i_yield = np.array([(ci, o) in yields for o in oj], bool) if len(oj) else np.zeros(0, bool)
        o_yield = np.array([(o, ci) in yields for o in oj], bool) if len(oj) else np.zeros(0, bool)
        eb = np.where(i_yield, hwa[J], eb) / acs           # (yielding at a merge: to the asphalt alone)
        dl = np.abs(lat)
        # (a road lies on ONE side of the road beside it — where a ramp merges, where a road parts in two, the
        #  centre lines meet and the offset turns negative: the ribbon begins beyond its own centre line)
        for o in np.unique(oj):
            mo = oj == o
            side = 1 if float(np.sum(lat[mo])) >= 0 else -1
            sg[mo] = side
            dl[mo] = side * lat[mo]
        hit = dl < ea + eb + 0.1
        lesser = (rk[I] < rk[J]) | i_yield
        greater = ((rk[I] > rk[J]) | o_yield) & ~i_yield
        for s_ in (+1, -1):
            m = hit & (sg == s_) & ~greater
            if m.any():
                prop = dl[m] * ea[m] / (ea[m] + eb[m]) - 0.12
                allow = np.where(lesser[m], dl[m] - eb[m] - 0.12, prop)
                np.minimum.at(lim[s_], I[m] - i0, allow)
        for s_ in (+1, -1):
            L = lim[s_]
            if (L < 1e3).any():
                nsq += 1
                # (eased along the road: a ribbon narrows over metres, never in a step)
                L2 = ndi.minimum_filter1d(L, 5, mode="nearest")
                L2 = ndi.gaussian_filter1d(np.minimum(L2, 50.0), 1.5, mode="nearest")
                lim[s_] = np.minimum(L2, L)
        chains[ci].lim_c = lim
    print(f"  squeezed: {nsq} ribbon sides where roads run side by side")


def settle(r):
    """a ribbon's plan made consistent: a sliver of asphalt is no road (closed, on its far edge); a sidewalk
    only beside full asphalt, and none narrower than 0.4 m"""
    e, sw = r["e"], r["sw"]
    thin = e[1] + e[-1] < 1.0
    # (closed on the side that reaches farther: the edge away from whatever pressed it)
    new = thin & (e[1] + e[-1] != 0.02)
    far = e[1] >= e[-1]
    e1 = np.where(new & ~far, -e[-1] + 0.02, e[1])
    e[-1] = np.where(new & far, -e[1] + 0.02, e[-1])
    e[1] = e1
    for s_ in (1, -1):
        sw[s_] = np.where(thin, 0.0, sw[s_])
        sw[s_][sw[s_] < 0.4] = 0.0


def rib_quads(r):
    """a ribbon's plan as quads: [(segment, part, 4 points)] — part 0 its asphalt, ±1 a sidewalk"""
    P, N, e, sw, tv = r["P"], r["N"], r["e"], r["sw"], r["tv"]
    live = ~(tv[:-1] & tv[1:])
    seg, part, Q = [], [], []
    A = np.stack([P[:-1] + N[:-1] * e[1][:-1, None], P[1:] + N[1:] * e[1][1:, None],
                  P[1:] - N[1:] * e[-1][1:, None], P[:-1] - N[:-1] * e[-1][:-1, None]], 1)
    k = np.flatnonzero(live)
    seg.append(k); part.append(np.zeros(len(k), int)); Q.append(A[k])
    for s_ in (1, -1):
        b = sw[s_]
        k = np.flatnonzero(live & ((b[:-1] > 0.05) | (b[1:] > 0.05)))
        if len(k):
            B = np.stack([P[:-1] + N[:-1] * (s_ * e[s_][:-1, None]), P[1:] + N[1:] * (s_ * e[s_][1:, None]),
                          P[1:] + N[1:] * (s_ * (e[s_][1:] + b[1:]))[:, None],
                          P[:-1] + N[:-1] * (s_ * (e[s_][:-1] + b[:-1]))[:, None]], 1)
            seg.append(k); part.append(np.full(len(k), s_)); Q.append(B[k])
    return np.concatenate(seg), np.concatenate(part), np.concatenate(Q)


def resolve(ribs, yields, rounds=60, seam=0.05):
    """NO TWO RIBBONS OVERLAP — exactly. The squeeze and the trims work from centre lines and widths; this
    works on what will be built: every ribbon's asphalt and sidewalk quads, polygon against polygon. Where two
    roads' pieces at one level overlap by more than a seam:
      a sidewalk over another road's asphalt is dropped; of two sidewalks, the lesser road's;
      of two asphalts, the lesser road's (a ramp at its merge; else the lower class; equals share it) is
      drawn back on the side that faces the other, to where the other begins.
    Repeated until nothing overlaps (each round, only what the last one changed is tested again)."""
    for r in ribs.values():
        settle(r)
    ids = list(ribs)
    dirty = set(ids)
    nfix = 0
    for rnd in range(rounds):
        own, seg, part, Q, ys = [], [], [], [], []
        for ci in ids:
            r = ribs[ci]
            k, p, q = rib_quads(r)
            own.append(np.full(len(k), ci)); seg.append(k); part.append(p); Q.append(q)
            ys.append(np.minimum(r["hv"][k], r["hv"][k + 1]))
        own, seg, part, Q, ys = map(np.concatenate, (own, seg, part, Q, ys))
        geoms = shapely.polygons(Q)
        bad = ~shapely.is_valid(geoms)
        if bad.any():
            geoms[bad] = shapely.make_valid(geoms[bad])
        tree = STRtree(geoms)
        sel = np.flatnonzero(np.isin(own, list(dirty)))
        I, J = tree.query(geoms[sel], predicate="intersects")
        I = sel[I]
        # (one level: closer than COLLIDE — and a margin, the check samples the ribbons finer than this)
        m = (own[I] != own[J]) & (np.abs(ys[I] - ys[J]) < COLLIDE + 0.3)
        I, J = I[m], J[m]
        # (each pair once)
        lo_, hi_ = np.minimum(I, J), np.maximum(I, J)
        if len(lo_):
            u_ = np.unique(np.stack([lo_, hi_], 1), axis=0)
            I, J = u_[:, 0], u_[:, 1]
        inter = shapely.intersection(geoms[I], geoms[J])
        deep = ~shapely.is_empty(shapely.buffer(inter, -seam))
        I, J, inter = I[deep], J[deep], inter[deep]
        dirty = set()
        if not len(I):
            break

        def lateral(ci, k, pts_):
            """points' offsets across ribbon ci at its segment k (+: its +n side)"""
            r = ribs[ci]
            P, N = r["P"], r["N"]
            d = P[k + 1] - P[k]
            f = np.clip((pts_ - P[k]) @ d / max(d @ d, 1e-9), 0, 1)[:, None]
            Nf = N[k] + (N[k + 1] - N[k]) * f
            Nf /= np.linalg.norm(Nf, axis=1)[:, None] + 1e-9
            return np.sum((pts_ - (P[k] + d * f)) * Nf, 1)

        def draw_back(ci, k, geom, other_q, share):
            r = ribs[ci]
            e, sw = r["e"], r["sw"]
            V = shapely.get_coordinates(geom)
            if not len(V):
                return
            s_ = 1 if float(lateral(ci, k, other_q.mean(0)[None])[0]) >= 0 else -1
            edge = float(np.min(s_ * lateral(ci, k, V)))            # where the other begins, across this one
            for i in (k, k + 1):
                cur = float(e[s_][i])
                new = edge - seam * 0.6 if not share else cur - max((cur - edge) / 2, 0.0) - seam * 0.6
                if new + float(e[-s_][i]) < 1.0:
                    new = -float(e[-s_][i]) + 0.02                  # (nothing left: closed on its far edge)
                if new < cur - 1e-4:
                    e[s_][i] = new
                    sw[s_][i] = 0.0
                    dirty.add(ci)

        for i, j, g in zip(I, J, inter):
            ci, cj = int(own[i]), int(own[j])
            pi, pj = int(part[i]), int(part[j])
            ra, rb = ribs[ci]["rank"], ribs[cj]["rank"]
            if pi != 0 and pj != 0:                                   # two sidewalks: the lesser road's goes
                lose = (ci, i, pi) if (ra, -ci) < (rb, -cj) else (cj, j, pj)
                sw_ = ribs[lose[0]]["sw"][lose[2]]
                sw_[seg[lose[1]]] = sw_[seg[lose[1]] + 1] = 0.0
                dirty.add(lose[0])
            elif pi != 0 or pj != 0:                                  # a sidewalk over asphalt: dropped
                c_, q_, p_ = (ci, i, pi) if pi != 0 else (cj, j, pj)
                sw_ = ribs[c_]["sw"][p_]
                sw_[seg[q_]] = sw_[seg[q_] + 1] = 0.0
                dirty.add(c_)
            else:
                if (ci, cj) in yields or ((cj, ci) not in yields and ra < rb):
                    draw_back(ci, int(seg[i]), g, Q[j], False)
                elif (cj, ci) in yields or rb < ra:
                    draw_back(cj, int(seg[j]), g, Q[i], False)
                else:
                    draw_back(ci, int(seg[i]), g, Q[j], True)
                    draw_back(cj, int(seg[j]), g, Q[i], True)
            nfix += 1
        for ci in dirty:
            settle(ribs[ci])
        if not dirty:
            break
    print(f"  resolved: {nfix} overlaps of one ribbon's pieces with another's drawn back, in {rnd + 1} rounds"
          + ("" if not dirty else f" — {len(dirty)} ribbons still changing"))


# ================================================================ helpers for the meshes
def corner(a, da, b, db, steps=6):
    """a rounded kerb curve from a (along da) to b (along db): a quadratic through their meet"""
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


def plate_poly(poly, step=3.0):
    """a plate's points and triangles (a polygon, holes and all): its boundary every `step` m, points inside on
    a grid, Delaunay, the triangles inside it kept. → points (the boundary's first), triangles, and each
    boundary ring's indices"""
    poly = poly.simplify(0.03)
    rings = []
    for r in [poly.exterior] + list(poly.interiors):
        Q = np.array(r.coords)[:-1]
        keep = [0] + [k for k in range(1, len(Q)) if np.linalg.norm(Q[k] - Q[k - 1]) > 0.05]
        Q = Q[keep]
        if len(Q) >= 3:
            rings.append(densify(Q, step))
    if not rings:
        return np.zeros((0, 2)), [], []
    Bd = np.vstack(rings)
    ridx, o = [], 0
    for r in rings:
        ridx.append(np.arange(o, o + len(r))); o += len(r)
    lo, hi = Bd.min(0), Bd.max(0)
    gx, gz = np.meshgrid(np.arange(lo[0] + step / 2, hi[0], step), np.arange(lo[1] + step / 2, hi[1], step))
    Gp = np.stack([gx.ravel(), gz.ravel()], 1)
    if len(Gp):
        Gp = Gp[shapely.contains_xy(poly, Gp[:, 0], Gp[:, 1])]
    if len(Gp):
        Gp = Gp[shapely.distance(poly.boundary, shapely.points(Gp)) > step * 0.45]
    pts = np.vstack([Bd, Gp]) if len(Gp) else Bd
    try:
        tri = Delaunay(pts).simplices
    except Exception:
        return pts, [], ridx
    # (only the triangles wholly inside it: none across a notch a neighbouring road cut into it)
    fat = poly.buffer(0.04)
    shapely.prepare(fat)
    T3 = pts[tri]
    keep = shapely.contains(fat, shapely.polygons(np.concatenate([T3, T3[:, :1]], 1)))
    ar = 0.5 * np.abs((T3[:, 1, 0] - T3[:, 0, 0]) * (T3[:, 2, 1] - T3[:, 0, 1]) - (T3[:, 2, 0] - T3[:, 0, 0]) * (T3[:, 1, 1] - T3[:, 0, 1]))
    keep &= ar > 1e-4
    return pts, [tuple(t) for t in tri[keep]], ridx


# ================================================================ main
def main():
    G = LAGround()
    osm = osmdata.load()
    _POS.update(osm.nodes)
    specs, adj = build_graph(osm, G)
    merges = classify_merges(adj, specs, osm)
    brk = split_nodes(adj, specs, osm)
    paths = chains_of(adj, brk, {a: (m[0], m[1]) for a, m in merges.items()})
    chains = []
    for p in paths:
        c = make_chain(p, adj, specs, osm)
        if c is None:
            continue
        c.plinks = list(zip(p[:-1], p[1:]))
        c.pts = np.array([osm.nodes[n] for n in p])
        chains.append(c)
    # clipped to the map: a chain leaving it is cut where it leaves
    lim_x, lim_z = G.W / 2 - MARGIN, G.H / 2 - MARGIN
    kept = []
    for c in chains:
        inside = (np.abs(c.C[:, 0]) <= lim_x) & (np.abs(c.C[:, 1]) <= lim_z)
        if not inside.any():
            continue
        if inside.all():
            kept.append(c)
            continue
        for i0, i1 in runs(inside):
            if i1 - i0 < 6:
                continue
            d = Chain()
            d.__dict__.update(c.__dict__)
            for k_ in ("C", "k", "hw", "swp", "swn", "bridge", "layer", "med", "tunnel"):
                setattr(d, k_, getattr(c, k_)[i0:i1])
            d.path = list(c.path)
            if i0 > 0:
                d.path[0] = None
            if i1 < len(c.C):
                d.path[-1] = None
            kept.append(d)
    chains = kept
    km = sum(arclen(c.C)[-1] for c in chains) / 1000
    print(f"{len(specs)} OSM road ways, {len(chains)} chains ({km:.1f} km), {len(merges)} merges / diverges")

    # ---------------- 1. heights
    rails = [w.xz for w in osm.ways.values() if w.tags.get("railway") in ("rail", "light_rail")
             and w.tags.get("bridge") not in ("yes", "viaduct") and w.tags.get("tunnel") != "yes"]
    rivers = [w.xz for w in osm.ways.values() if w.tags.get("waterway") in ("river", "canal")]
    node_h = solve_heights(G, osm, adj, specs)
    chain_base(G, chains, specs, node_h)
    find_partners(chains)
    for c in chains:
        c.HW = float(np.median(c.hw))
        swp, swn = np.asarray(c.swp, float), np.asarray(c.swn, float)
        gap = getattr(c, "gap_half", None)
        if gap is not None and c.med_side != 0:
            # a divided road's carriageway: never wider than half the gap to its partner (they never overlap);
            # its median strip fills the rest of its half
            g = np.asarray(gap, float)
            close = g < c.HW + 7.0
            if close.mean() > 0.3:
                c.HW = float(min(c.HW, max(np.percentile(g[close], 10) - 0.08, 0.7 * c.HW)))
            med = np.where(g < c.HW + 7.0, np.clip(g - c.HW - 0.04, 0.0, 7.0), 0.0)
            med[med < 0.3] = 0.0
            if c.med_side < 0:
                swn = med
            else:
                swp = med
        c.swp_r, c.swn_r = swp, swn
        c.typ_p = T_MEDIAN if (c.med_side > 0) else T_SIDEWALK
        c.typ_n = T_MEDIAN if (c.med_side < 0) else T_SIDEWALK
        if c.spec["freeway"]:
            c.typ_p = c.typ_n = T_MEDIAN
    clearances(G, chains, merges, rails, rivers)
    off_ground(chains)
    # a road's sidewalk where it runs over another road's ground: decided later, row by row

    # ---------------- 2. junctions
    clusters, trim, absorbed = junctions(G, chains, adj, merges)
    # ramps at merges: run on to the node; the squeeze clips them against the through road
    gores = []
    through_of = {}
    for ci, c in enumerate(chains):
        for st, n in ((True, c.path[0]), (False, c.path[-1])):
            if n is None or n not in merges:
                continue
            through_of[(ci, st)] = n
    # the through road at each merge node: its chain (the one passing the node)
    passing = defaultdict(list)
    for ci, c in enumerate(chains):
        for n in c.path[1:-1]:
            if n in merges:
                passing[n].append(ci)
    for (ci, st), n in through_of.items():
        tc = [k for k in passing.get(n, []) if k != ci]
        if not tc:
            continue
        T = chains[tc[0]]
        a = arm_of(chains[ci], ci, st)
        p0 = np.array(osm.nodes[n])
        near = np.linalg.norm(T.C - p0, axis=1) < 60
        if near.sum() < 2:
            continue
        trim[(ci, st)] = 0.0
        gores.append(dict(ci=ci, st=st, tc=tc[0], node=n, t=min(30.0, a.L / 2)))

    # heights settled: the junctions levelled, then the clearances again (what a junction moved, the road
    # over it follows), twice; the clearances have the last word
    nchg = 0
    for _round in range(2):
        nchg = level(chains, clusters, trim, gores)
        plates = [(plate_hull(J["arms"], trim), float(np.median([chains[a.ci].h[0 if a.st else -1] for a in J["arms"]])),
                   {a.ci for a in J["arms"]}) for J in clusters.values() if len(J["arms"]) >= 2 and not J.get("edge")]
        clearances(G, chains, merges, rails, rivers, quiet=True, plates=plates)
    # the last passes: the profiles eased; what that raised, the roads over it clear again
    for _round in range(3):
        ease_profiles(chains)
        clearances(G, chains, merges, rails, rivers, quiet=True, plates=plates)
    off_ground(chains)
    print(f"  junctions: {len(clusters)} ({sum(1 for J in clusters.values() if len(J['nodes']) > 1)} clusters of "
          f"several nodes), {len(absorbed)} short links folded in, {len(gores)} merges clipped, {nchg} roads re-graded")

    import pickle
    DATA_R.mkdir(parents=True, exist_ok=True)
    with open(DATA_R / "chains.pkl", "wb") as f:   # (the planting reads it: street trees)
        pickle.dump([dict(C=c.C, h=c.h, g=c.g, bridge=c.bridge, layer=c.layer, cls=c.spec["cls"], name=c.spec["name"],
                          free=c.on, base=c.base, hmin=c.hmin, path=[str(n) for n in c.path], hw=c.HW, plinks=[(str(a), str(b)) for a, b in c.plinks],
                          k=c.k, swp=c.swp_r, swn=c.swn_r, w=c.w, tun=c.tun, oneway=c.oneway, rank=c.spec["rank"],
                          absorbed=ci in absorbed, trim=(trim.get((ci, True), 0.0), trim.get((ci, False), 0.0)))
                     for ci, c in enumerate(chains)], f)
    build_meshes(G, osm, chains, clusters, trim, absorbed, gores, adj, [])


# ================================================================ 3. meshes
def build_meshes(G, osm, chains, clusters, trim, absorbed, gores, adj, grade_x):
    buf = MeshBuf()
    footprint, surfaces, piers, skirt = [], [], [], []
    owners = []                  # (polygon, height, owner) for the check: every flat road surface
    report = {"grade_crossings_no_node": grade_x}
    bare_g = G.g.copy()

    # ---------------- the ground: graded under every road on it
    trails = []
    for w in osm.ways.values():
        t = w.tags
        if t.get("highway") in ("path", "track", "bridleway", "footway", "cycleway") and t.get("footway") not in \
                ("sidewalk", "crossing", "traffic_island") and t.get("surface", "dirt") in \
                ("dirt", "ground", "unpaved", "gravel", "compacted", "fine_gravel", "earth", "grass", "sand", "wood"):
            if t.get("highway") in ("footway", "cycleway") and "surface" not in t:
                continue
            P = w.xz
            if ((np.abs(P[:, 0]) < G.W / 2 - 2) & (np.abs(P[:, 1]) < G.H / 2 - 2)).sum() >= 2:
                trails.append(P)
    if trails:
        grade(G, [(t, TRAIL_HW, 4.0) for t in trails])
    strips = []
    for ci, c in enumerate(chains):
        if ci in absorbed:
            continue
        T_ = tangents(c.C); N_ = np.stack([-T_[:, 1], T_[:, 0]], 1)
        lw = c.HW + c.swp_r + 1.0
        rw = c.HW + c.swn_r + 1.0
        L_, R_ = c.C + N_ * lw[:, None], c.C - N_ * rw[:, None]
        ok = ((c.w < 0.5) | ((c.h - c.g) < 2.0)) & ~c.tun
        for k in range(len(c.C) - 1):
            if ok[k] and ok[k + 1]:
                strips.append((np.array([L_[k], L_[k + 1], R_[k + 1], R_[k]]), float(min(c.h[k], c.h[k + 1]))))
    for cid, J in clusters.items():
        if len(J["arms"]) < 2:
            continue
        pts = []
        hs = []
        for a in J["arms"]:
            t = trim[(a.ci, a.st)]
            p, d = pt(a, t), dir_at(a, t)
            n = np.array([-d[1], d[0]])
            pts += [p + n * (a.hw + a.swl + 1), p - n * (a.hw + a.swr + 1)]
            hs.append(float(np.interp(t, a.s, a.h)))
        if len(pts) >= 3 and not J.get("edge") and max(chains[a.ci].w[0 if a.st else -1] for a in J["arms"]) < 0.5:
            strips.append((hull(np.array(pts)), float(min(hs))))
    grade_paved(G, strips)
    field = np.zeros((G.H, G.W, 4), np.uint8)
    if trails:
        d, _, hwf = nearest_line(G, [(t, TRAIL_HW, 4.0) for t in trails])
    else:
        d, hwf = np.full((G.H, G.W), FIELD_MAX, np.float32), np.zeros((G.H, G.W), np.float32)
    field[..., 0] = np.round(np.clip(d / FIELD_MAX, 0, 1) * 255)
    field[..., 1] = np.round(np.clip(hwf / 6.0, 0, 1) * 255)
    field[..., 3] = 255
    OUT_T.mkdir(parents=True, exist_ok=True)
    Image.fromarray(field).save(OUT_T / "dirt.png")

    # ---------------- every road's asphalt in plan: a sidewalk over another road's asphalt is dropped
    lab_img, hgt_img = Image.new("I", (G.W, G.H), -1), Image.new("F", (G.W, G.H), 0.0)
    dli, dlh = ImageDraw.Draw(lab_img), ImageDraw.Draw(hgt_img)
    cuts = {}
    for ci, c in enumerate(chains):
        if ci in absorbed:
            continue
        L = arclen(c.C)[-1]
        t0, t1 = trim.get((ci, True), 0.0), trim.get((ci, False), 0.0)
        if L - t0 - t1 < 0.6:
            continue
        Pc = cut(c.C, t0, L - t1)
        sc = np.clip(arclen(Pc) + t0, 0, L)
        cuts[ci] = (Pc, sc, t0, t1)
    squeeze(chains, cuts, frozenset((g["ci"], g["tc"]) for g in gores))
    for ci, (Pc, sc, t0, t1) in cuts.items():
        c = chains[ci]
        hc = np.interp(sc, arclen(c.C), c.h)
        T = tangents(Pc); N = np.stack([-T[:, 1], T[:, 0]], 1)
        hi_, lo_ = np.minimum(c.HW, c.lim_c[1]) - 0.15, -np.minimum(c.HW, c.lim_c[-1]) + 0.15
        lt = Pc + N * np.maximum(hi_, lo_)[:, None]
        rt = Pc + N * np.minimum(hi_, lo_)[:, None]
        for k in range(len(Pc) - 1):
            q = [(float(x - G.x0), float(z - G.z0)) for x, z in (lt[k], lt[k + 1], rt[k + 1], rt[k])]
            dli.polygon(q, fill=ci); dlh.polygon(q, fill=float(hc[k]))
    gore_polys = []
    # the junction plates' area (a sidewalk is dropped over them too)
    asph_lab, asph_h = np.asarray(lab_img), np.asarray(hgt_img)

    def over_other(ci, q, y):
        c_, r = int(round(q[0] - G.x0)), int(round(q[1] - G.z0))
        if not (0 <= r < G.H and 0 <= c_ < G.W):
            return False
        o = asph_lab[r, c_]
        return o >= 0 and o != ci and abs(asph_h[r, c_] - y) < COLLIDE

    # ---------------- ribbons
    # (their plan first — every ribbon's asphalt and sidewalks, sample by sample — then RESOLVED exactly,
    #  polygon against polygon, until no two overlap; only then built)
    ribs = {}
    for ci, c in enumerate(chains):
        if ci not in cuts:
            continue
        Pc, sc, t0, t1 = cuts[ci]
        S = arclen(c.C)
        hc = np.interp(sc, S, c.h)
        wc = np.interp(sc, S, c.w)
        tfull = np.interp(sc, S, c.tun.astype(float)) > 0.5
        swpc, swnc = np.interp(sc, S, c.swp_r), np.interp(sc, S, c.swn_r)
        ki = decimate(Pc, h=hc, index=True)
        edge_i = np.flatnonzero(np.diff(tfull.astype(np.int8)) != 0)
        ki = np.unique(np.r_[ki, edge_i, edge_i + 1])
        P, wv, hv, tv = Pc[ki], wc[ki], hc[ki], tfull[ki]
        if len(P) < 2 or tv.all():
            continue
        limp, limn = c.lim_c[1][ki], c.lim_c[-1][ki]
        hi_, lo_ = np.minimum(c.HW, limp), -np.minimum(c.HW, limn)            # the asphalt: [lo, hi] across
        swp_v = np.where(hi_ >= c.HW - 0.01, np.minimum(swpc[ki], np.maximum(limp - hi_, 0.0)), 0.0)
        swn_v = np.where(-lo_ >= c.HW - 0.01, np.minimum(swnc[ki], np.maximum(limn + lo_, 0.0)), 0.0)
        T = tangents(P); N = np.stack([-T[:, 1], T[:, 0]], 1)
        ribs[ci] = dict(Pc=Pc, P=P, T=T, N=N, wv=wv, hv=hv, tv=tv, e={+1: hi_.copy(), -1: -lo_},
                        sw={+1: swp_v, -1: swn_v}, rank=c.spec["rank"])
    resolve(ribs, frozenset((g["ci"], g["tc"]) for g in gores))
    rib_poly, rib_line = {}, {}
    dropped = capped = portals = 0
    for ci, c in enumerate(chains):
        if ci not in ribs:
            continue
        r_ = ribs[ci]
        Pc, P, T, N, wv, hv, tv = (r_[k_] for k_ in ("Pc", "P", "T", "N", "wv", "hv", "tv"))
        ext = r_["e"]                                                          # (signed reach each side)
        swp_v, swn_v = r_["sw"][1], r_["sw"][-1]
        sv = arclen(P)
        length = float(sv[-1])
        sp = c.spec
        flags = (0 if c.oneway else F_TWOWAY) | (min(sp["lanes"], 7) << 5) | (sp["layout"] << 8)
        if c.oneway and not c.fwd: flags |= 1024             # (traffic runs against the ribbon's direction)
        if c.med_side > 0: flags |= F_INNER_POS
        if c.med_side < 0: flags |= F_INNER_NEG
        city = not sp["freeway"] and sp["cls"] != "service"
        jn_a = c.path[0] is not None and (ci, True) in trim and not (ci, True) in [(g["ci"], g["st"]) for g in gores]
        jn_b = c.path[-1] is not None and (ci, False) in trim and not (ci, False) in [(g["ci"], g["st"]) for g in gores]
        if city and jn_a and len(adj[c.path[0]]) >= 3: flags |= F_XSTART
        if city and jn_b and len(adj[c.path[-1]]) >= 3: flags |= F_XEND
        hw = c.HW
        across = np.linspace(-hw, hw, max(2, int(math.ceil(2 * hw / 3.0))) + 1)
        gv = G.at(G.g, P)
        clear = hv - gv
        onposts = (wv > 0.5) & (clear >= CLEAR)
        depth = np.where(clear < CLEAR, np.maximum(clear + 0.6, LIP), DECK)
        depth = LIP + wv * (depth - LIP)
        th = np.unwrap(np.arctan2(T[:, 1], T[:, 0]))
        kap = np.gradient(th, sv + 1e-6 * np.arange(len(sv))) if len(P) > 2 else np.zeros(len(P))
        kap = ndi.maximum_filter1d(np.abs(kap), 3) * np.sign(kap)
        rmax = 0.85 / np.maximum(np.abs(kap), 1e-4)

        def at(i, off, lift):
            if off * kap[i] > 0 and abs(off) > rmax[i]:
                off = math.copysign(rmax[i], off)
            x, z = P[i] + N[i] * off
            return x, hv[i] + lift, z

        def V(x, y, z, u, i, typ=T_KERB):
            return buf.vert(x, y, z, u, sv[i], typ, hw, flags, length, T[i, 0], T[i, 1])

        has = {+1: float(swp_v.max()) > 0.05, -1: float(swn_v.max()) > 0.05}
        typs = {+1: c.typ_p, -1: c.typ_n}
        flat_med = sp["freeway"]                     # (a freeway's median: a flat strip, no kerb)
        asphalt_rows, side_rows, rail_rows = [], {+1: [], -1: []}, {+1: [], -1: []}
        built = {+1: np.zeros(len(P)), -1: np.zeros(len(P))}
        nac = len(across)
        for i in range(len(P)):
            buf.bury = bool(tv[i])
            asphalt_rows.append([V(*at(i, off, 0.0), off, i, T_ROAD) for off in np.linspace(-ext[-1][i], ext[1][i], nac)])
            for sg in (+1, -1):
                sw = float(swp_v[i] if sg > 0 else swn_v[i])
                e = float(ext[sg][i]) * sg
                ids = []
                if has[sg]:
                    yi = at(i, e, 0.0)[1]
                    gone = sw < 0.05 or any(over_other(ci, P[i] + N[i] * (e + sg * f * sw), yi) for f in (0.3, 0.7, 1.0))
                    kb0 = 0.0 if flat_med and typs[sg] == T_MEDIAN else KERB
                    swi, kb = (0.0, 0.0) if gone else (sw, kb0)
                    built[sg][i] = swi
                    dropped += gone and sw >= 0.05
                    x, y, z = at(i, e, 0.0); ids.append(V(x, y - 0.02, z, e, i))
                    x, y, z = at(i, e, kb); ids.append(V(x, y, z, e, i))
                    ids.append(V(x, y, z, e, i, typs[sg]))
                    o = e + swi * sg
                    x, y, z = at(i, o, kb); ids.append(V(x, y, z, o, i, typs[sg]))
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
                # off the ground: a barrier on the edge; on a freeway's median: one barrier (one carriageway's)
                bar = wv[i] > 0.02
                if bar:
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
        # the median barrier of a divided freeway on the ground (on the median's far edge, one side's)
        if sp["freeway"] and c.barrier_mid and c.med_side != 0:
            sg = c.med_side
            rr = []
            for i in range(len(P)):
                sw = float(swp_v[i] if sg > 0 else swn_v[i])
                if sw < 0.2 or wv[i] > 0.02 or tv[i]:
                    rr.append(None); continue
                o = (float(ext[sg][i]) + sw) * sg
                x0, y0, z0 = at(i, o - 0.3 * sg, 0.0)
                x1, _, z1 = at(i, o + 0.3 * sg, 0.0)
                xm, _, zm = at(i, o, 0.0)
                rr.append([buf.vert(x0, y0 - 0.05, z0, x0, z0, T_CONCRETE, 0, 0, 0, 1, 0),
                           buf.vert(xm - (x1 - x0) * 0.25, y0 + 0.81, zm - (z1 - z0) * 0.25, xm, zm, T_CONCRETE, 0, 0, 0, 1, 0),
                           buf.vert(xm + (x1 - x0) * 0.25, y0 + 0.81, zm + (z1 - z0) * 0.25, xm, zm, T_CONCRETE, 0, 0, 0, 1, 0),
                           buf.vert(x1, y0 - 0.05, z1, x1, z1, T_CONCRETE, 0, 0, 0, 1, 0)])
            for i0, i1 in runs([r is not None for r in rr]):
                if i1 - i0 >= 2:
                    seg = rr[i0:i1]
                    wall(buf, [[r[0], r[1]] for r in seg]); both(buf, [[r[1], r[2]] for r in seg])
                    wall(buf, [[r[3], r[2]] for r in seg])
        # tunnel portals
        for i in range(len(P) - 1):
            if tv[i] == tv[i + 1]:
                continue
            j = i + 1 if tv[i + 1] else i
            gtop = float(G.at(bare_g, P[j][None])[0])
            if gtop - hv[j] < TUNNEL_COVER - 1.5:
                continue
            gtop = max(gtop, hv[j] + PORTAL + 0.8)
            hl, hr_ = float(ext[1][j] + swp_v[j]) + 0.6, -float(ext[-1][j] + swn_v[j] + 0.6)
            (xl, _, zl), (xr, _, zr) = at(j, hl, 0.0), at(j, hr_, 0.0)
            mk = lambda x, y, z, t: buf.vert(x, y, z, x, z, t, 0, 0, 0, 1, 0)
            wall(buf, [[mk(xl, hv[j] - 0.3, zl, T_TUNNEL), mk(xl, hv[j] + PORTAL, zl, T_TUNNEL)],
                       [mk(xr, hv[j] - 0.3, zr, T_TUNNEL), mk(xr, hv[j] + PORTAL, zr, T_TUNNEL)]])
            ex = T[j] * (0.8 if tv[i + 1] else -0.8)
            box(buf, P[j] - ex, T[j], 0.5, (hl - hr_) / 2 + 1.2, hv[j] + PORTAL, gtop)
            for sx, sz in ((xl - ex[0], zl - ex[1]), (xr - ex[0], zr - ex[1])):
                box(buf, np.array([sx, sz]), T[j], 0.5, 0.6, hv[j] - 0.3, gtop)
            portals += 1
        for sg in (+1, -1):
            rows = side_rows[sg]
            if len(rows[0]) == 6:
                wall(buf, [[r[0], r[1]] for r in rows])
                strip(buf, [[r[2], r[3]] for r in rows])
                wall(buf, [[r[5], r[4]] for r in rows])
            else:
                wall(buf, [[r[1], r[0]] for r in rows])
            rr = rail_rows[sg]
            for i0, i1 in runs([r is not None for r in rr]):
                if i1 - i0 < 2:
                    continue
                seg = rr[i0:i1]
                wall(buf, [[r[0], r[1]] for r in seg]); both(buf, [[r[1], r[2]] for r in seg])
                wall(buf, [[r[3], r[2]] for r in seg])
        for i0, i1 in runs(onposts):
            if i1 - i0 < 2:
                continue
            rows = []
            for i in range(i0, i1):
                xl, yl, zl = at(i, float(ext[1][i] + swp_v[i]) + 0.32, 0.0)
                xr, yr, zr = at(i, -float(ext[-1][i] + swn_v[i] + 0.32), 0.0)
                rows.append([buf.vert(xl, yl - depth[i], zl, xl, zl, T_CONCRETE, 0, 0, 0, 1, 0),
                             buf.vert(xr, yr - depth[i], zr, xr, zr, T_CONCRETE, 0, 0, 0, 1, 0)])
            both(buf, rows)
        if onposts.any():
            sfull = arclen(Pc)
            okc = np.interp(sfull, sv, onposts.astype(float)) > 0.99
            for i0, i1 in runs(okc):
                for st_ in np.arange(sfull[i0] + 10.0, sfull[i1 - 1] - 6.0, PIER_EVERY):
                    piers.append(dict(P=Pc, s=sfull, at=float(st_), lo=float(sfull[i0] + 4), hi=float(sfull[i1 - 1] - 4),
                                      sv=sv, yv=hv - depth, hw=0.5 * float(np.mean(ext[1] + ext[-1] + swp_v + swn_v))))
        left = P + N * (ext[1] + swp_v + 0.05)[:, None]
        right = P - N * (ext[-1] + swn_v + 0.05)[:, None]
        # (what was built, as a polygon: the plates keep clear of it)
        Lb, Rb = P + N * (ext[1] + built[1])[:, None], P - N * (ext[-1] + built[-1])[:, None]
        geoms = []
        for i0, i1 in runs(~tv):
            if i1 - i0 >= 2:
                for k in range(i0, i1 - 1):
                    geoms.append(Polygon([Lb[k], Lb[k + 1], Rb[k + 1], Rb[k]]))
        geoms = [g_.buffer(0) for g_ in geoms if g_.area > 1e-4]
        if geoms:
            rib_poly[ci] = shapely.union_all(geoms).buffer(0.01)
            rib_line[ci] = (P, hv)
        for k in range(len(P) - 1):
            if tv[k] and tv[k + 1]:
                continue
            nseg = max(1, int(math.ceil(np.linalg.norm(P[k + 1] - P[k]) / 2.0)))
            for q in range(nseg):
                f0, f1 = q / nseg, (q + 1) / nseg
                l0, l1 = left[k] + (left[k + 1] - left[k]) * f0, left[k] + (left[k + 1] - left[k]) * f1
                r0_, r1_ = right[k] + (right[k + 1] - right[k]) * f0, right[k] + (right[k + 1] - right[k]) * f1
                quad = np.array([l0, l1, r1_, r0_])
                yq = float(min(hv[k] + (hv[k + 1] - hv[k]) * f0, hv[k] + (hv[k + 1] - hv[k]) * f1))
                surfaces.append((quad, yq))
                if wv[k] < 0.5 and wv[k + 1] < 0.5:
                    footprint.append((quad, yq))
                # (the check: the asphalt and the sidewalks actually built — not the dropped strips)
                a0 = P[k] + (P[k + 1] - P[k]) * f0; a1 = P[k] + (P[k + 1] - P[k]) * f1
                n0 = N[k] + (N[k + 1] - N[k]) * f0; n1 = N[k] + (N[k + 1] - N[k]) * f1
                ex0 = {sg: ext[sg][k] + (ext[sg][k + 1] - ext[sg][k]) * f0 for sg in (1, -1)}
                ex1 = {sg: ext[sg][k] + (ext[sg][k + 1] - ext[sg][k]) * f1 for sg in (1, -1)}
                owners.append((np.array([a0 + n0 * ex0[1], a1 + n1 * ex1[1], a1 - n1 * ex1[-1], a0 - n0 * ex0[-1]]), yq, ("c", ci)))
                for sg in (+1, -1):
                    b0 = built[sg][k] + (built[sg][k + 1] - built[sg][k]) * f0
                    b1 = built[sg][k] + (built[sg][k + 1] - built[sg][k]) * f1
                    if b0 > 0.05 or b1 > 0.05:
                        owners.append((np.array([a0 + n0 * sg * ex0[sg], a1 + n1 * sg * ex1[sg], a1 + n1 * sg * (ex1[sg] + b1),
                                                 a0 + n0 * sg * (ex0[sg] + b0)]), yq + KERB, ("c", ci)))
        # a deck that stops in the air (a dead end, the map's edge): an end wall
        for i, node in ((0, c.path[0]), (len(P) - 1, c.path[-1])):
            if (node is None or len(adj[node]) == 1) and wv[i] > 0.5:
                xl, yl, zl = at(i, float(ext[1][i] + swp_v[i]) + 0.32, 0.0)
                xr, yr, zr = at(i, -float(ext[-1][i] + swn_v[i] + 0.32), 0.0)
                yt = PARAPET + KERB
                wall(buf, [[buf.vert(xl, yl - depth[i], zl, xl, zl, T_CONCRETE, 0, 0, 0, 1, 0),
                            buf.vert(xl, yl + yt, zl, xl, zl, T_CONCRETE, 0, 0, 0, 1, 0)],
                           [buf.vert(xr, yr - depth[i], zr, xr, zr, T_CONCRETE, 0, 0, 0, 1, 0),
                            buf.vert(xr, yr + yt, zr, xr, zr, T_CONCRETE, 0, 0, 0, 1, 0)]])
                capped += 1

    # ---------------- junction plates
    # A plate is its outline — the arms' trimmed ends joined by rounded kerb corners — LESS every ribbon and
    # every plate built before it at its level (polygon difference): it can overlap nothing, by construction.
    # The greater junctions are built first; the lesser give way.
    rib_ids = list(rib_poly.keys())
    rib_geoms = [rib_poly[k] for k in rib_ids]
    rtree = STRtree(rib_geoms) if rib_geoms else None
    mapbox = sbox(-G.W / 2 + 1.0, -G.H / 2 + 1.0, G.W / 2 - 1.0, G.H / 2 - 1.0)
    plate_geoms = []                            # (polygon, height) of what is built

    def rib_level(k, geom):
        """the height of ribbon k where it meets geom"""
        Pr, hr = rib_line[rib_ids[k]]
        q = np.array(geom.representative_point().coords[0])
        return float(hr[int(np.argmin(np.sum((Pr - q) ** 2, 1)))])

    def foreign(geom, hJ, min_area=0.05):
        """the ribbons and plates at this level that reach into geom"""
        out = []
        if rtree is not None:
            for k in rtree.query(geom):
                inter = rib_geoms[k].intersection(geom)
                if inter.area > min_area and abs(rib_level(k, inter) - hJ) < COLLIDE + 1.0:
                    out.append(rib_geoms[k])
        for pg, ph in plate_geoms:
            if abs(ph - hJ) < COLLIDE + 1.0 and pg.intersects(geom) and pg.intersection(geom).area > min_area:
                out.append(pg)
        return out

    nbad = nclip = 0
    jfill = []
    order_c = sorted(clusters, key=lambda cid: -max((a.rank for a in clusters[cid]["arms"]), default=0))
    for cid in order_c:
        J = clusters[cid]
        arms = J["arms"]
        if len(arms) < 2 or J.get("edge"):
            continue
        E = []
        for a in arms:
            t = trim[(a.ci, a.st)]
            p, d = pt(a, t), dir_at(a, t)
            n = np.array([-d[1], d[0]])
            c = chains[a.ci]
            lim = getattr(c, "lim_c", None)
            if lim is not None and a.ci in cuts:
                k_ = 0 if a.st else -1
                lL, lR = (lim[1][k_], lim[-1][k_]) if a.st else (lim[-1][k_], lim[1][k_])
            else:
                lL = lR = 1e3
            eL, eR = min(a.hw, lL), min(a.hw, lR)
            if eL + eR < 0.3:
                eL = eR = 0.15
            sL = a.swl if lL - eL >= a.swl - 0.01 else 0.0
            sR = a.swr if lR - eR >= a.swr - 0.01 else 0.0
            E.append(dict(p=p, d=d, n=n, L=p + n * eL, R=p - n * eR, Lo=p + n * (eL + sL),
                          Ro=p - n * (eR + sR), sL=sL, sR=sR, y=float(np.interp(t, a.s, a.h)), w=float(np.interp(t, a.s, a.w)),
                          tun=bool(a.tun[min(int(round(t)), len(a.tun) - 1)]), arm=a))
        if sum(e["tun"] for e in E) * 2 >= len(E):
            continue
        Ye = np.array([e["y"] for e in E])
        if np.ptp(Ye) > 6.0:
            report.setdefault("skipped_levels", []).append([round(float(v), 1) for v in np.mean([e["p"] for e in E], 0)])
            continue
        hJ = float(np.median(Ye))
        cen = np.mean([e["p"] for e in E], 0)
        order = np.argsort([math.atan2(e["p"][1] - cen[1] + e["d"][1] * 5, e["p"][0] - cen[0] + e["d"][0] * 5) for e in E])
        E = [E[k] for k in order]
        ws_ = [e["w"] for e in E]
        wj = max(ws_) if sum(w_ < 0.5 for w_ in ws_) * 2 < len(ws_) else min(ws_)
        EL = np.array([e["L"] for e in E]); ER = np.array([e["R"] for e in E])
        ED = ER - EL; ED2 = np.sum(ED * ED, 1) + 1e-9

        def yj(x, z):
            t = np.clip(np.sum(((x, z) - EL) * ED, 1) / ED2, 0, 1)
            dd = np.sqrt(np.sum((EL + ED * t[:, None] - (x, z)) ** 2, 1))
            wgt = 1.0 / (dd * dd + 1e-4)
            return float(wgt @ Ye / wgt.sum())
        corners, ring = [], []
        for k in range(len(E)):
            a, b = E[k], E[(k + 1) % len(E)]
            ring += [a["R"], a["L"]]
            kc = corner(a["L"], a["d"], b["R"], b["d"])
            ring += list(kc[1:-1])
            corners.append((k, a, b, kc))
        ring = np.array(ring)
        keep = [0] + [k for k in range(1, len(ring)) if np.linalg.norm(ring[k] - ring[k - 1]) > 0.05]
        ring = ring[keep]
        if len(ring) > 3 and np.linalg.norm(ring[0] - ring[-1]) < 0.05:
            ring = ring[:-1]
        if len(ring) < 3:
            continue
        good = simple(ring)
        if not good:
            nbad += 1
            ring = hull(np.vstack([np.array([e["R"], e["L"]]) for e in E]))
            if len(ring) < 3:
                continue
        raw = Polygon(ring).buffer(0).intersection(mapbox)
        if raw.is_empty:
            continue
        cutters = foreign(raw, hJ)
        poly = raw
        if cutters:
            poly = raw.difference(shapely.union_all(cutters).buffer(0.03))
            nclip += 1
        parts = [g for g in (poly.geoms if hasattr(poly, "geoms") else [poly])
                 if g.geom_type == "Polygon" and g.area > 0.8]
        # (only the parts that reach an arm's end: a sliver cut off beyond a foreign road is nothing)
        mouths = [LineString([e["L"], e["R"]]) for e in E]
        parts = [g for g in parts if any(g.distance(m) < 0.3 for m in mouths)]
        if not parts:
            continue
        # the corner sidewalks: where both arms have a walk, and nothing else lies there
        for k, a, b, kc in corners:
            side = good and a["sL"] > 0.5 and b["sR"] > 0.5
            oc = None
            if side:
                oc = corner(a["Lo"], a["d"], b["Ro"], b["d"])
                # (built as quads between the two curves: each one sound, and nothing else under any of them)
                qs_ = [Polygon([kc[q], kc[q + 1], oc[q + 1], oc[q]]) for q in range(len(kc) - 1)]
                cp = Polygon(np.vstack([kc, oc[::-1]]))
                if not cp.is_valid or not all(q_.is_valid for q_ in qs_) or cp.area < 0.2 or not cp.within(mapbox) \
                        or foreign(cp.buffer(-0.03), hJ, 0.005):
                    side = False                      # (a corner that folds over itself, or over a road: none)
            if side:
                rows = []
                for (ix, iz), (ox, oz) in zip(kc, oc):
                    yi, yo = yj(ix, iz), yj(ox, oz)
                    rows.append([buf.vert(ix, yi - 0.02, iz, ix, iz, T_KERB, 0, 0, 0, 1, 0),
                                 buf.vert(ix, yi + KERB, iz, ix, iz, T_KERB, 0, 0, 0, 1, 0),
                                 buf.vert(ix, yi + KERB, iz, ix, iz, T_SIDEWALK, 0, 0, 0, 1, 0),
                                 buf.vert(ox, yo + KERB, oz, ox, oz, T_SIDEWALK, 0, 0, 0, 1, 0),
                                 buf.vert(ox, yo + KERB, oz, ox, oz, T_KERB, 0, 0, 0, 1, 0),
                                 buf.vert(ox, yo - LIP - wj * (DECK - LIP), oz, ox, oz, T_KERB, 0, 0, 0, 1, 0)])
                    skirt.append(rows[-1][5])
                wall(buf, [[r[0], r[1]] for r in rows])
                strip(buf, [[r[2], r[3]] for r in rows])
                wall(buf, [[r[5], r[4]] for r in rows])
                for q in range(len(kc) - 1):
                    cpoly = np.array([kc[q], kc[q + 1], oc[q + 1], oc[q]])
                    cy = min(yj(x, z) for x, z in cpoly)
                    surfaces.append((cpoly, cy))
                    if wj < 0.5:
                        footprint.append((cpoly, cy))
                    owners.append((cpoly, cy, ("j", cid)))
                plate_geoms.append((cp, hJ))
            if wj > 0.02 and good and not cutters:
                edge, top = (oc, KERB) if side else (kc, 0.0)
                Tt = tangents(edge)
                Nn = np.stack([-Tt[:, 1], Tt[:, 0]], 1)
                if np.mean(np.sum((edge - cen) * Nn, 1)) < 0:
                    Nn = -Nn
                rr = []
                for (x0, z0), nn in zip(edge, Nn):
                    y0 = yj(x0, z0) + top
                    x1, z1 = x0 + nn[0] * 0.32, z0 + nn[1] * 0.32
                    rr.append([buf.vert(x0, y0 - 0.01, z0, x0, z0, T_CONCRETE, 0, 0, 0, 1, 0),
                               buf.vert(x0, y0 + PARAPET * wj, z0, x0, z0, T_CONCRETE, 0, 0, 0, 1, 0),
                               buf.vert(x1, y0 + PARAPET * wj, z1, x1, z1, T_CONCRETE, 0, 0, 0, 1, 0),
                               buf.vert(x1, y0 - top - DECK * wj, z1, x1, z1, T_CONCRETE, 0, 0, 0, 1, 0)])
                    skirt.append(rr[-1][3])
                wall(buf, [[r[0], r[1]] for r in rr]); both(buf, [[r[1], r[2]] for r in rr])
                wall(buf, [[r[3], r[2]] for r in rr])
        lift = 0.012 * (hash(str(cid)) % 3 + 1)
        typ_e = T_CONCRETE if wj > 0.02 else T_EDGE
        for part in parts:
            ppts, tris, rings = plate_poly(part)
            if not len(tris):
                continue
            py = np.array([yj(x, z) for x, z in ppts])
            nb = sum(len(r) for r in rings)                 # (the boundary's points come first)
            if len(ppts) > nb:
                T_ = np.array(tris)
                e_ = np.r_[T_[:, [0, 1]], T_[:, [1, 2]], T_[:, [2, 0]]]
                e_ = np.r_[e_, e_[:, ::-1]]
                deg = np.bincount(e_[:, 0], minlength=len(ppts)).astype(float)
                inner = (np.arange(len(ppts)) >= nb) & (deg > 0)
                for _ in range(150):
                    avg = np.bincount(e_[:, 0], weights=py[e_[:, 1]], minlength=len(ppts)) / np.maximum(deg, 1)
                    py = np.where(inner, avg, py)
            ids = [buf.vert(x, py[k] + lift, z, x, z, T_JUNCTION, 0, 0, 0, 1, 0) for k, (x, z) in enumerate(ppts)]
            for a3, b3, c3 in tris:
                buf.tri_up(ids[a3], ids[b3], ids[c3])
            ptris = [(ppts[[a3, b3, c3]], float(min(py[a3], py[b3], py[c3]))) for a3, b3, c3 in tris]
            surfaces.extend(ptris)
            owners.extend((p_, y_, ("j", cid)) for p_, y_ in ptris)
            if wj < 0.5:
                footprint.extend(ptris)
                jfill.extend(ptris)
            # its edges (down into the ground beside it) and, up on a deck, its underside
            lo = [buf.vert(x, py[k] - max(LIP, DECK * wj), z, x, z, typ_e, 0, 0, 0, 1, 0)
                  for k, (x, z) in enumerate(ppts if wj > 0.02 else ppts[:nb])]
            hi = [buf.vert(x, py[k], z, x, z, typ_e, 0, 0, 0, 1, 0) for k, (x, z) in enumerate(ppts[:nb])]
            skirt.extend(lo[:nb])
            if wj > 0.02:
                for a3, b3, c3 in tris:
                    buf.tri(lo[a3], lo[b3], lo[c3]); buf.tri(lo[a3], lo[c3], lo[b3])
            for r in rings:
                for k in range(len(r)):
                    k0, k1 = r[k], r[(k + 1) % len(r)]
                    wall(buf, [[lo[k0], hi[k0]], [lo[k1], hi[k1]]])
            plate_geoms.append((part, hJ))
    print(f"  plates: {len(set(id(p) for p, _ in plate_geoms))} pieces, {nbad} hulled, {nclip} clipped against a neighbour; "
          f"sidewalk rows over another road dropped: {dropped}; deck ends closed: {capped}; portals: {portals}")

    # ---------------- the carve, the columns
    mask = Image.new("L", (G.W, G.H), 0); dr = ImageDraw.Draw(mask)
    lowg = Image.new("F", (G.W, G.H), 1e4); dg = ImageDraw.Draw(lowg)
    for poly, y in sorted(footprint, key=lambda t: -t[1]):
        q = [(float(x - G.x0), float(z - G.z0)) for x, z in poly]
        if len(q) >= 3:
            dr.polygon(q, fill=255); dg.polygon(q, fill=float(y))
    onground = ndi.binary_dilation(np.asarray(mask) > 0, iterations=1)
    lowg = ndi.grey_erosion(np.asarray(lowg), size=3)
    low = Image.new("F", (G.W, G.H), 1e4); dl = ImageDraw.Draw(low)
    for poly, y in sorted(surfaces, key=lambda t: -t[1]):
        q = [(float(x - G.x0), float(z - G.z0)) for x, z in poly]
        if len(q) >= 3:
            dl.polygon(q, fill=float(y))
    low = ndi.grey_erosion(np.asarray(low), size=3)
    DATA_R.mkdir(parents=True, exist_ok=True)
    np.save(DATA_R / "covered.npy", np.packbits(low < 1e3))
    placed = skipped = 0
    for pr in piers:
        Pp, sfull = pr["P"], pr["s"]
        for off in [0, 2, -2, 4, -4, 6, -6, 8, -8, 10, -10]:
            st_ = pr["at"] + off
            if not pr["lo"] <= st_ <= pr["hi"]:
                continue
            cc_ = np.array([np.interp(st_, sfull, Pp[:, 0]), np.interp(st_, sfull, Pp[:, 1])])
            cc, rr_ = int(round(cc_[0] - G.x0)), int(round(cc_[1] - G.z0))
            R = 4
            top = float(np.interp(st_, pr["sv"], pr["yv"]))
            win = (slice(max(rr_ - R, 0), rr_ + R + 1), slice(max(cc - R, 0), cc + R + 1))
            if onground[win].any() or (low[win] < top - 0.5).any():
                continue
            g0 = float(G.g[np.clip(rr_, 0, G.H - 1), np.clip(cc, 0, G.W - 1)])
            if top - g0 < CLEAR - DECK - 0.5:
                break
            q = np.array([np.interp(st_ + 1, sfull, Pp[:, 0]), np.interp(st_ + 1, sfull, Pp[:, 1])]) - cc_
            t = q / (np.linalg.norm(q) + 1e-9)
            capd = min(1.4, 0.3 * (top - g0))
            r = float(np.clip(0.55 + 0.03 * (top - g0), 0.7, 1.5))
            column(buf, cc_, r, g0 - 0.6, top - capd + 0.05)
            box(buf, cc_, t, 0.9, min(pr["hw"] * 0.75, 7.0), top - capd, top + 0.02)
            placed += 1
            break
        else:
            skipped += 1
    print(f"  columns: {placed} placed, {skipped} with no clear ground below")
    ground = np.where(onground, np.minimum(G.g, np.minimum(lowg, G.R + 0.5) - CARVE), G.g)
    jf = Image.new("F", (G.W, G.H), -1e4); dj = ImageDraw.Draw(jf)
    for tri_, y in sorted(jfill, key=lambda t: -t[1]):
        dj.polygon([(float(x - G.x0), float(z - G.z0)) for x, z in tri_], fill=float(y - CARVE))
    jf = np.asarray(jf).copy()
    for _ in range(14):
        jf = np.maximum(jf, ndi.grey_dilation(jf, size=3) - 0.67)
    ground = np.maximum(ground, jf)
    ground = np.where(low < 1e3, np.minimum(ground, low - CARVE), ground).astype(np.float32)
    V = np.array(buf.v, np.float32)
    I = np.array(buf.i, np.uint32)
    if skirt:
        sk = np.unique(np.array(skirt))
        gk = ndi.map_coordinates(ground, [V[sk, 2] - G.z0, V[sk, 0] - G.x0], order=1, mode="nearest")
        reach = (V[sk, 1] - gk) < CLEAR + 1.0
        V[sk[reach], 1] = np.minimum(V[sk[reach], 1], gk[reach] - 0.3)
    if buf.buried:
        b = np.zeros(len(V), bool); b[list(buf.buried)] = True
        I = I[~b[I].all(1)]
    print(f"  roads: {len(V)} vertices, {len(I)} triangles")

    # ---------------- tiles
    cen = V[I][:, :, [0, 2]].mean(1)
    tk = np.floor(cen / TILE).astype(np.int64)
    key = tk[:, 0] * 100003 + tk[:, 1]
    order = np.argsort(key, kind="stable")
    OUT_R.mkdir(parents=True, exist_ok=True)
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
    (OUT_R / "roads.bin").write_bytes(bytes(blob))
    (OUT_R / "roads.json").write_text(json.dumps({"stride": STRIDE, "tiles": tiles,
        "types": ["road", "junction", "kerb", "sidewalk", "median", "edge", "concrete", "tunnel"],
        "flags": {"twoway": 1, "xstart": 2, "xend": 4, "inner_pos": 8, "inner_neg": 16, "lanes_shift": 5,
                  "layout_shift": 8, "reversed": 1024}}, separators=(",", ":")))
    print(f"  {len(tiles)} tiles, {len(blob) / 1e6:.1f} MB")
    Image.fromarray(np.round((ground + G.t["offset_m"]) * 100).clip(0, 65535).astype(np.uint16)) \
        .save(HM / "la_ground_u16.png")
    G.t["file"] = "la_ground_u16.png"
    G.meta["terrain"] = G.t
    (HM / "la_meta.json").write_text(json.dumps(G.meta, indent=2) + "\n")

    # ---------------- 4. the check
    report["collisions"] = check(G, owners, clusters, chains)
    # the grades: the steepest 20 m of each road, and how much steeper than the ground under it
    worst = {}
    for ci, c in enumerate(chains):
        if ci in absorbed or len(c.h) < 25:
            continue
        s_ = arclen(c.C)
        i = np.arange(len(s_)); j = np.searchsorted(s_, s_ + 20.0); ok = j < len(s_)
        gr = np.abs(c.h[j[ok]] - c.h[i[ok]]) / 20.0
        gg = np.abs(c.g[j[ok]] - c.g[i[ok]]) / 20.0
        k = int(np.argmax(gr - gg))
        key = "freeway" if c.spec["freeway"] else "street"
        ex = float(gr[k] - gg[k])
        if ex > worst.get(key, (-1,))[0]:
            worst[key] = (round(ex, 3), round(float(gr[k]), 3), c.spec["name"], np.round(c.C[k], 1).tolist())
    report["grade_over_ground_20m"] = worst
    print("  grades (the steepest 20 m beyond the ground's own): " +
          ", ".join(f"{k} {v[1] * 100:.1f} % ({v[0] * 100:+.1f})" for k, v in worst.items()))
    (DATA_R / "report.json").write_text(json.dumps(report, indent=1))
    import pickle
    with open(DATA_R / "owners.pkl", "wb") as f:
        pickle.dump([(p.astype(np.float32), y, o) for p, y, o in owners], f)


def check(G, owners, clusters, chains, seam=0.08):
    """THE CHECK, exact: every built road surface (a ribbon's asphalt and sidewalk quads, a plate's triangles
    and corner sidewalks) as a polygon with its owner (a chain, a junction) and height. Two owners' pieces
    overlapping in plan less than COLLIDE m apart in height — by more than a seam (a strip under 2 × `seam`
    wide: pieces that meet at an edge) — are a collision. → [dict(x, z, area m², a, b, dy)]"""
    polys, ys, own = [], [], []
    for q, y, o in owners:
        q = np.asarray(q, float)
        if len(q) >= 3:
            polys.append(q); ys.append(y); own.append(o)
    ids = {}
    oi = np.array([ids.setdefault(o, len(ids)) for o in own])
    names = list(ids)
    ys = np.array(ys)
    geoms = np.array([shapely.Polygon(q) for q in polys], dtype=object)
    bad = ~shapely.is_valid(geoms)
    if bad.any():
        geoms[bad] = shapely.make_valid(geoms[bad])
    tree = STRtree(geoms)
    I, J = tree.query(geoms, predicate="intersects")
    m = (I < J) & (oi[I] != oi[J]) & (np.abs(ys[I] - ys[J]) < COLLIDE)
    I, J = I[m], J[m]
    inter = shapely.intersection(geoms[I], geoms[J])
    core = shapely.area(shapely.buffer(inter, -seam))
    k = core > 0.004
    I, J, inter = I[k], J[k], inter[k]
    tot, where = defaultdict(float), {}
    for i, j, g in zip(I, J, inter):
        key = (names[oi[i]], names[oi[j]])
        a = float(g.area)
        tot[key] += a
        if key not in where or a > where[key][0]:
            c = g.centroid
            where[key] = (a, float(c.x), float(c.y), float(abs(ys[i] - ys[j])))
    out = [dict(x=round(where[k_][1], 1), z=round(where[k_][2], 1), area=round(v, 2), a=list(map(str, k_[0])),
                b=list(map(str, k_[1])), dy=round(where[k_][3], 2)) for k_, v in tot.items()]
    out.sort(key=lambda d: -d["area"])
    print(f"  CHECK (exact, {len(geoms)} pieces): {len(out)} collisions, {sum(d['area'] for d in out):.1f} m² in all"
          + (f"; largest {out[0]}" if out else ""))
    return out


if __name__ == "__main__":
    main()
