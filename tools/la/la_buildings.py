#!/usr/bin/env python3
"""THE LA MAP'S BUILDINGS: OpenStreetMap's footprints (© OpenStreetMap contributors, ODbL — most from LA
County's building import, with their measured heights) raised on the graded ground.

  houses            (house; residential under ~260 m²) on their footprint's fitted rectangle: stucco walls,
                    a hipped or gabled roof of clay tile or shingle, eaves 0.45 m out
  everything else   the footprint itself, walls to its height, a flat roof behind a parapet; shops and
                    offices with a storefront floor, industry in metal siding

Heights: the `height` tag (metres) or `building:levels` x 3.3, else by kind. A building stands from the
lowest ground under it (sunk 0.4 m) to that height over the highest. Footprints a road crosses at ground
level, roofs and canopies (building=roof) and anything under 6 m² are left out.

Vertex (float32 x 10): x y z, normal xyz, u v (metres: along the wall / up it; or world x z on a roof),
kind, tint. kinds: 0 stucco wall, 1 flat roof, 2 clay tile roof, 3 shingle roof, 4 metal wall,
5 storefront wall, 6 parapet cap.

In:  data/la/raw/osm.json, data/la/heightmap/la_meta.json + its ground, data/la/roads/covered.npy
Out: public/la/buildings/buildings.bin, buildings.json (256 m tiles: vertex and index ranges, boxes)

    python3 tools/la/la_buildings.py
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo  # noqa: E402
import osmdata  # noqa: E402

HM = geo.DATA / "heightmap"
OUT = geo.PUB / "buildings"
TILE = 256.0
STRIDE = 10
STOREY = 3.3
EAVE = 0.45
PARAPET = 0.7
W_STUCCO, R_FLAT, R_TILE, R_SHINGLE, W_METAL, W_SHOP, CAP = range(7)
rng = np.random.default_rng(2029)


def num(v):
    try:
        return float(str(v).split(";")[0].replace("m", "").strip())
    except (TypeError, ValueError):
        return None


class Buf:
    def __init__(self):
        self.v, self.i = [], []

    def quad(self, a, b, c, d, n, uv, kind, tint):
        """a b c d counter-clockwise seen from outside (n)"""
        o = len(self.v)
        for p, (u, v) in zip((a, b, c, d), uv):
            self.v.append((p[0], p[1], p[2], n[0], n[1], n[2], u, v, kind, tint))
        self.i += [o, o + 1, o + 2, o, o + 2, o + 3]

    def tri(self, a, b, c, n, uv, kind, tint):
        o = len(self.v)
        for p, (u, v) in zip((a, b, c), uv):
            self.v.append((p[0], p[1], p[2], n[0], n[1], n[2], u, v, kind, tint))
        self.i += [o, o + 1, o + 2]


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


def walls(buf, ring, y0, y1, kind, tint, outward=True):
    """walls round a ring (x, z), from y0 to y1 (per vertex arrays or numbers); faces out of a CCW-in-plan
    exterior ring (outward) or into an inner ring"""
    ring = np.asarray(ring, float)
    if np.allclose(ring[0], ring[-1]):
        ring = ring[:-1]
    # orientation: plan area > 0 means counter-clockwise in (x, z) seen from above with z south… we take the
    # outward normal from the signed area directly
    x, z = ring[:, 0], ring[:, 1]
    sa = 0.5 * np.sum(x * np.roll(z, -1) - np.roll(x, -1) * z)
    y0 = np.broadcast_to(np.asarray(y0, float), len(ring))
    y1 = np.broadcast_to(np.asarray(y1, float), len(ring))
    u = 0.0
    for k in range(len(ring)):
        p, q = ring[k], ring[(k + 1) % len(ring)]
        e = q - p
        L = float(np.linalg.norm(e))
        if L < 0.05:
            continue
        # (with x east and z south, a ring with sa > 0 runs clockwise seen from above: its outside is on the
        #  edge's left in (x, z) — normal (e.z, -e.x)… flipped for sa < 0)
        nx, nz = (e[1], -e[0]) if sa > 0 else (-e[1], e[0])
        if not outward:
            nx, nz = -nx, -nz
        n = unit((nx, 0.0, nz))
        a = (p[0], y0[k], p[1]); b = (q[0], y0[(k + 1) % len(ring)], q[1])
        c = (q[0], y1[(k + 1) % len(ring)], q[1]); d = (p[0], y1[k], p[1])
        uv = [(u, y0[k]), (u + L, y0[(k + 1) % len(ring)]), (u + L, y1[(k + 1) % len(ring)]), (u, y1[k])]
        # (wind so the face's front is n: a b c d is CCW seen from n when (b - a) x (d - a) points along n)
        f = np.cross(np.subtract(b, a), np.subtract(d, a))
        if np.dot(f, n) < 0:
            buf.quad(a, d, c, b, n, [uv[0], uv[3], uv[2], uv[1]], kind, tint)
        else:
            buf.quad(a, b, c, d, n, uv, kind, tint)
        u += L


def flat_roof(buf, poly, y, kind, tint):
    tris = shapely.constrained_delaunay_triangles(poly)
    for t in tris.geoms:
        P = np.array(t.exterior.coords)[:3]
        a, b, c = [(p[0], y, p[1]) for p in P]
        n = np.cross(np.subtract(b, a), np.subtract(c, a))
        uv = [(p[0], p[1]) for p in P]
        if n[1] < 0:
            buf.tri(a, c, b, (0.0, 1.0, 0.0), [uv[0], uv[2], uv[1]], kind, tint)
        else:
            buf.tri(a, b, c, (0.0, 1.0, 0.0), uv, kind, tint)


def face(buf, pts, kind, tint, up_hint=(0, 1, 0)):
    """a planar roof face (3 or 4 points, any order round it): wound to face up; uv along its eave / up it"""
    P = [np.asarray(p, float) for p in pts]
    n = unit(np.cross(P[1] - P[0], P[2] - P[0]))
    if n[1] < 0:
        P = P[::-1]
        n = -n
    e = unit(P[1] - P[0])
    s = unit(np.cross(n, e))
    uv = [(float((p - P[0]) @ e), float((p - P[0]) @ s)) for p in P]
    if len(P) == 3:
        buf.tri(*[tuple(p) for p in P], tuple(n), uv, kind, tint)
    else:
        buf.quad(*[tuple(p) for p in P], tuple(n), uv, kind, tint)


def house(buf, rect, y0, yw, tint, roof_kind, hip):
    """walls on a rectangle (4 corners, x z) from y0 (per corner) to yw, and a hipped or gabled roof"""
    R = np.asarray(rect, float)[:4]
    e0, e1 = R[1] - R[0], R[2] - R[1]
    if np.linalg.norm(e0) < np.linalg.norm(e1):          # (R[0] -> R[1] the long side)
        R = np.roll(R, -1, axis=0)
        e0, e1 = R[1] - R[0], R[2] - R[1]
    L, Wd = float(np.linalg.norm(e0)), float(np.linalg.norm(e1))
    ax, ay = e0 / L, e1 / Wd
    c = R.mean(0)
    pitch = math.tan(math.radians(rng.uniform(20, 27)))
    rise = pitch * (Wd / 2 + EAVE)
    walls(buf, R, y0, yw, W_STUCCO, tint)
    # the eaves' rectangle
    hl, hw = L / 2 + EAVE, Wd / 2 + EAVE
    E = [c - ax * hl - ay * hw, c + ax * hl - ay * hw, c + ax * hl + ay * hw, c - ax * hl + ay * hw]
    E3 = [(p[0], yw, p[1]) for p in E]
    yr = yw + rise
    if hip:
        rl = max(L / 2 - Wd / 2, 0.0)
        r0, r1 = c - ax * rl, c + ax * rl
        R0, R1 = (r0[0], yr, r0[1]), (r1[0], yr, r1[1])
        face(buf, [E3[0], E3[1], R1, R0], roof_kind, tint)        # long faces
        face(buf, [E3[2], E3[3], R0, R1], roof_kind, tint)
        face(buf, [E3[1], E3[2], R1], roof_kind, tint)            # hips
        face(buf, [E3[3], E3[0], R0], roof_kind, tint)
    else:
        r0, r1 = c - ax * hl, c + ax * hl
        R0, R1 = (r0[0], yr, r0[1]), (r1[0], yr, r1[1])
        face(buf, [E3[0], E3[1], R1, R0], roof_kind, tint)
        face(buf, [E3[2], E3[3], R0, R1], roof_kind, tint)
        # the gable ends: stucco triangles over the walls (at the walls' own ends, under the eaves)
        for p, q, sgn in ((R[0], R[3], -1), (R[1], R[2], 1)):
            m = (p + q) / 2
            tri = [(p[0], yw, p[1]), (q[0], yw, q[1]), (m[0], yw + pitch * Wd / 2, m[1])]
            n = unit((ax[0] * sgn, 0.0, ax[1] * sgn))
            P = [np.asarray(t_, float) for t_ in tri]
            f = np.cross(P[1] - P[0], P[2] - P[0])
            uv = [(0.0, yw), (Wd, yw), (Wd / 2, yw + pitch * Wd / 2)]
            if f @ n < 0:
                buf.tri(tri[0], tri[2], tri[1], tuple(n), [uv[0], uv[2], uv[1]], W_STUCCO, tint)
            else:
                buf.tri(*tri, tuple(n), uv, W_STUCCO, tint)
    # the soffit: the eaves' underside (a flat ring under the overhang, seen from the street)
    for k in range(4):
        a, b = E[k], E[(k + 1) % 4]
        p, q = R[k], R[(k + 1) % 4]
        quad = [(a[0], yw - 0.02, a[1]), (b[0], yw - 0.02, b[1]), (q[0], yw - 0.02, q[1]), (p[0], yw - 0.02, p[1])]
        P = [np.asarray(t_, float) for t_ in quad]
        f = np.cross(P[1] - P[0], P[3] - P[0])
        uv = [(0, 0), (1, 0), (1, 1), (0, 1)]
        if f[1] > 0:
            quad = quad[::-1]
        buf.quad(*quad, (0.0, -1.0, 0.0), uv, W_STUCCO, tint)
    return yr


def main() -> None:
    meta = json.loads((HM / "la_meta.json").read_text())
    t = meta["terrain"]
    g = np.asarray(Image.open(HM / t["file"])).astype(np.float32) / 100 - t["offset_m"]
    H, W = g.shape
    road = np.load(geo.DATA / "roads" / "covered.npy")
    road = np.unpackbits(road)[:H * W].reshape(H, W).astype(bool)
    road_core = ndi.binary_erosion(road, iterations=1)
    osm = osmdata.load()
    edge = shapely.box(-(W - 1) / 2 + 3, -(H - 1) / 2 + 3, (W - 1) / 2 - 3, (H - 1) / 2 - 3)
    gs = ndi.minimum_filter(g, 3)

    def ground_at(P):
        c, r = geo.world_to_grid(P[:, 0], P[:, 1])
        return ndi.map_coordinates(g, [r, c], order=1, mode="nearest"), ndi.map_coordinates(gs, [r, c], order=1, mode="nearest")

    tiles = {}
    n_house = n_flat = n_skip = n_edge = 0
    for tags, outer, inner in osm.areas(lambda t_: "building" in t_):
        b = tags.get("building")
        if b in ("roof", "no", "construction", "ruins") or tags.get("location") == "underground" or tags.get("layer", "0").startswith("-"):
            continue
        for k_, ring in enumerate(outer):
            if len(ring) < 4:
                continue
            holes = [r for r in inner if len(r) >= 4 and Polygon(ring).contains(Polygon(r).representative_point())]
            poly = Polygon(ring, holes).buffer(0)
            if poly.is_empty or poly.area < 6.0:
                continue
            if poly.geom_type != "Polygon":
                poly = max(poly.geoms, key=lambda p: p.area)
            if not edge.contains(poly):
                n_edge += 1
                continue
            # (a road through it at ground level: OSM's footprint and its road disagree — left out)
            minx, minz, maxx, maxz = poly.bounds
            c0, r0 = geo.world_to_grid(minx, minz); c1, r1 = geo.world_to_grid(maxx, maxz)
            c0, r0 = int(c0), int(r0)
            win = road_core[r0:int(r1) + 2, c0:int(c1) + 2]
            if win.size:
                im = Image.new("L", (win.shape[1], win.shape[0]), 0)
                cc, rr = geo.world_to_grid(ext0[:, 0], ext0[:, 1]) if (ext0 := np.array(poly.exterior.coords)) is not None else (0, 0)
                ImageDraw.Draw(im).polygon(list(zip((cc - c0).tolist(), (rr - r0).tolist())), fill=1)
                fm = np.asarray(im).astype(bool)
                if fm.any() and win[fm].mean() > 0.2:
                    n_skip += 1
                    continue
            poly = poly.simplify(0.15)
            A = poly.area
            hgt = num(tags.get("height"))
            lv = num(tags.get("building:levels"))
            if hgt is None or hgt < 2.0:
                if lv:
                    hgt = lv * STOREY + 0.8
                elif b in ("industrial", "warehouse", "factory"):
                    hgt = rng.uniform(6.5, 9.0)
                elif b in ("apartments",):
                    hgt = STOREY * (2 if A < 500 else 3 if A < 1200 else 4) + 0.8
                elif b in ("retail", "commercial"):
                    hgt = 4.8 if A < 1500 else 8.5
                elif b in ("school", "church", "hospital", "hotel"):
                    hgt = 9.0
                elif b in ("garage", "shed"):
                    hgt = 2.8
                else:
                    hgt = 4.2
            hgt = float(np.clip(hgt, 2.4, 160.0))
            ext = np.array(poly.exterior.coords)
            gv, gmin_v = ground_at(ext)
            g0, g1 = float(gmin_v.min()), float(gv.max())
            base = g0 - 0.4
            tint = float(rng.random())
            small = A < 260 and hgt < 9.5
            is_house = b in ("house", "detached", "bungalow") or (b in ("residential", "yes") and small)
            key = (int(math.floor(poly.centroid.x / TILE)), int(math.floor(poly.centroid.y / TILE)))
            buf = tiles.setdefault(key, Buf())
            mrr = poly.minimum_rotated_rectangle
            if is_house and mrr.area > 0 and A / mrr.area > 0.8:
                # (the measured height is to the roof's ridge: the walls a storey or two under it)
                rect = np.array(mrr.exterior.coords)[:4]
                rg, _ = ground_at(rect)
                wd = min(np.linalg.norm(rect[1] - rect[0]), np.linalg.norm(rect[2] - rect[1]))
                rise = math.tan(math.radians(23)) * (wd / 2 + EAVE)
                yw = g1 + max(hgt - rise, 2.7)
                roof = R_TILE if rng.random() < 0.62 else R_SHINGLE
                house(buf, rect, base, yw, tint, roof, rng.random() < 0.7)
                n_house += 1
            else:
                top = g1 + hgt
                industrial = b in ("industrial", "warehouse", "factory")
                shop = b in ("retail", "commercial", "supermarket", "office")
                wk = W_METAL if industrial else W_SHOP if shop else W_STUCCO
                para = PARAPET if A > 40 and not industrial else 0.0
                for r in [poly.exterior] + list(poly.interiors):
                    walls(buf, np.array(r.coords), base, top + para, wk, tint, outward=(r is poly.exterior))
                if para > 0:
                    inner_p = poly.buffer(-0.25, join_style="mitre")
                    if inner_p.is_empty or inner_p.geom_type != "Polygon":
                        flat_roof(buf, poly, top + para, R_FLAT, tint)
                    else:
                        flat_roof(buf, inner_p, top, R_FLAT, tint)
                        for r in [inner_p.exterior] + list(inner_p.interiors):
                            walls(buf, np.array(r.coords), top, top + para, W_STUCCO if wk != W_METAL else wk, tint,
                                  outward=(r is not inner_p.exterior))
                        cap = poly.difference(inner_p)
                        for cp in (cap.geoms if hasattr(cap, "geoms") else [cap]):
                            if cp.geom_type == "Polygon" and cp.area > 0.01:
                                flat_roof(buf, cp, top + para, CAP, tint)
                else:
                    flat_roof(buf, poly, top, R_FLAT, tint)
                n_flat += 1

    OUT.mkdir(parents=True, exist_ok=True)
    blob, info = bytearray(), []
    nv = ni = 0
    for key in sorted(tiles):
        b = tiles[key]
        if not b.i:
            continue
        V = np.array(b.v, np.float32)
        I = np.array(b.i, np.uint32)
        mn, mx = V[:, :3].min(0), V[:, :3].max(0)
        info.append(dict(vOffset=len(blob), vCount=int(len(V)), iOffset=len(blob) + V.nbytes, iCount=int(I.size),
                         min=mn.round(2).tolist(), max=mx.round(2).tolist()))
        blob += V.tobytes() + I.tobytes()
        nv += len(V); ni += I.size
    (OUT / "buildings.bin").write_bytes(bytes(blob))
    (OUT / "buildings.json").write_text(json.dumps(dict(stride=STRIDE, tiles=info,
        kinds=["stucco", "flat_roof", "tile_roof", "shingle_roof", "metal", "storefront", "cap"]), separators=(",", ":")))
    print(f"buildings: {n_house} houses, {n_flat} flat-roofed, {n_skip} left out over a road, {n_edge} past the map's edge; {nv} vertices, {ni // 3} triangles, "
          f"{len(info)} tiles, {len(blob) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
