#!/usr/bin/env python3
"""THE LA MAP'S PLANTING: where every tree, palm and bush stands (the grass grows from la_paint.py's map).

  street trees      along the streets with sidewalks, behind the walk, every 12–20 m both sides: a street is
                    a palm street (tall and short palms by turns) or a shade-tree street, by its name
  yards             trees, palms and bushes scattered through the blocks, off the buildings and the paving
  parks             shade trees in loose clumps on the lawns, none on the pitches
  the hills         scrub — bushes thick in the folds, oaks in the hollows, nothing on the bare steep faces
  OSM's own trees   natural=tree nodes

Nothing stands on a road, under a deck, in the river's channel or on a building.

In:  data/la/paint/cover.npz (la_paint.py), data/la/roads/chains.pkl (la_roads.py), the ground
Out: public/la/veg/plants.bin   float32 x, y, z, scale, rotation, kind, hue, 0  (kinds: 0 broadleaf, 1 palm,
                                2 bush, 3 tall palm), in 200 m tiles
     public/la/veg/plants.json  the tiles

    python3 tools/la/la_plant.py
"""
import json
import pickle
import sys
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo  # noqa: E402
import osmdata  # noqa: E402

HM = geo.DATA / "heightmap"
OUT_V = geo.PUB / "veg"
H, W = geo.HEIGHT, geo.WIDTH
TILE = 200.0
YARD, PAVED, LAWN, PITCH, HILL, WATER, SAND, PARKING, RAIL = range(9)
rng = np.random.default_rng(2028)


def noise(scale):
    k = int(max(1, min(scale // 3, 16)))
    n = ndi.gaussian_filter(rng.standard_normal((H // k + 2, W // k + 2)).astype(np.float32), scale / k)
    n = ndi.zoom(n, k, order=1)[:H, :W] if k > 1 else n[:H, :W]
    return np.clip(0.5 + 0.25 * n / (n.std() + 1e-6), 0, 1)


def scatter(mask, cell, prob):
    """one candidate per `cell` m square (jittered), kept where the mask is and by chance `prob` (a map or a
    number) → world x, z"""
    gx, gz = np.meshgrid(np.arange(0, W, cell), np.arange(0, H, cell))
    x = (gx + rng.random(gx.shape) * cell).ravel()
    z = (gz + rng.random(gz.shape) * cell).ravel()
    c, r = np.clip(x.astype(int), 0, W - 1), np.clip(z.astype(int), 0, H - 1)
    p = prob[r, c] if isinstance(prob, np.ndarray) else prob
    keep = mask[r, c] & (rng.random(len(x)) < p)
    return x[keep] - (W - 1) / 2, z[keep] - (H - 1) / 2


def main() -> None:
    meta = json.loads((HM / "la_meta.json").read_text())
    t = meta["terrain"]
    h = np.asarray(Image.open(HM / t["file"])).astype(np.float32) / 100 - t["offset_m"]
    cv = np.load(geo.DATA / "paint" / "cover.npz")
    cls, building, covered = cv["cls"], cv["building"], cv["covered"]
    slope = cv["slope"].astype(np.float32)
    bare = cv["bare"].astype(np.float32) / 255
    chains = pickle.load(open(geo.DATA / "roads" / "chains.pkl", "rb"))
    osm = osmdata.load()

    hard = ndi.binary_dilation(building, iterations=2) | ndi.binary_dilation(covered, iterations=2)
    free = ~hard & (slope < 38)
    # (a tree's crown wants room: farther from walls and roads than a bush)
    free_tree = ~ndi.binary_dilation(building, iterations=3) & ~ndi.binary_dilation(covered, iterations=3) & (slope < 34)
    n_a, n_b = noise(70), noise(22)
    recs = []                                   # x, z, kind, scale

    def put(x, z, kind, lo, hi, street=0.0):
        if len(x):
            k = np.full(len(x), kind) if np.isscalar(kind) else kind
            recs.append(np.stack([x, z, k, rng.uniform(lo, hi, len(x)), np.full(len(x), street)], 1))

    # ---- the hills: scrub in the folds, oaks in the hollows
    hill = cls == HILL
    fold = np.clip((ndi.gaussian_filter(h, 14.0) - h) / 3.0, 0, 1)
    thick = np.clip(0.25 + 0.9 * fold + (n_b - 0.5) * 1.2, 0.03, 1) * (1 - bare)
    put(*scatter(hill & free, 5.0, thick * 0.55), 2, 0.6, 1.5)
    put(*scatter(hill & free_tree, 11.0, np.clip(0.1 + 0.8 * fold + (n_a - 0.5) * 0.8, 0.02, 0.9) * (1 - bare)), 0, 0.8, 1.45)
    # ---- parks: shade trees in loose clumps
    put(*scatter((cls == LAWN) & free_tree, 12.0, np.clip((n_b - 0.42) * 3.5, 0, 0.9)), 0, 0.9, 1.5)
    put(*scatter((cls == LAWN) & free, 9.0, np.clip((n_b - 0.55) * 2.0, 0, 0.3)), 2, 0.6, 1.2)
    # ---- the yards
    yard = cls == YARD
    x, z = scatter(yard & free_tree, 13.0, 0.5)
    kind = rng.choice([0, 0, 0, 0, 1, 3], len(x))
    put(x, z, kind, 0.7, 1.25)
    put(*scatter(yard & free, 7.0, 0.3), 2, 0.5, 1.2)
    # ---- the paved lots' edges: a bush here and there
    put(*scatter(((cls == PAVED) | (cls == PARKING)) & free & ndi.binary_dilation(cls == YARD, iterations=3), 6.0, 0.25), 2, 0.6, 1.1)

    # ---- street trees: behind the walk, both sides
    for ci, c in enumerate(chains):
        if c["absorbed"] or c["cls"] not in ("residential", "tertiary", "secondary", "primary", "unclassified", "living_street"):
            continue
        C = c["C"]
        seg = np.linalg.norm(np.diff(C, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        if s[-1] < 30:
            continue
        T = np.gradient(C, axis=0)
        T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9
        Nn = np.stack([-T[:, 1], T[:, 0]], 1)
        hsh = (zlib.crc32(c["name"].encode()) % 1000) / 1000.0 if c["name"] else rng.random()
        palms = hsh < 0.34
        step = 15.0 if palms else 13.0
        for sg, sw in ((1, c["swp"]), (-1, c["swn"])):
            at = np.arange(c["trim"][0] + 9.0 + rng.random() * 6, s[-1] - c["trim"][1] - 8.0, step)
            at = at + rng.normal(0, 1.2, len(at))
            i = np.clip(np.searchsorted(s, at), 1, len(s) - 1)
            ok = (sw[i] > 1.0) & (c["w"][i] < 0.05) & ~c["tun"][i]
            off = c["hw"] + sw[i] + 2.1 + rng.random(len(i)) * 0.5
            P = C[i] + Nn[i] * (sg * off)[:, None]
            P = P[ok & (rng.random(len(i)) < 0.82)]
            if not len(P):
                continue
            if palms:
                k = np.where(np.arange(len(P)) % 3 == 1, 1, 3)
                put(P[:, 0], P[:, 1], k, 0.95, 1.3, 1.0)
            else:
                put(P[:, 0], P[:, 1], 0, 0.85, 1.3, 1.0)
    # ---- OSM's own trees
    tr = np.array([osm.nodes[i] for i, tg in osm.node_tags.items() if tg.get("natural") == "tree" and i in osm.nodes])
    if len(tr):
        put(tr[:, 0], tr[:, 1], 0, 0.9, 1.4, 1.0)

    P = np.vstack(recs).astype(np.float64)
    # on the map, on open ground (the street trees and OSM's are tested here too), not in the channel
    c_, r_ = np.round(P[:, 0] + (W - 1) / 2).astype(int), np.round(P[:, 1] + (H - 1) / 2).astype(int)
    ok = (c_ >= 4) & (c_ < W - 4) & (r_ >= 4) & (r_ < H - 4)
    P, c_, r_ = P[ok], c_[ok], r_[ok]
    # (a street tree stands close behind its walk: off the road and the buildings themselves, no more)
    solid = ndi.binary_dilation(building, iterations=1) | covered
    ok = np.where(P[:, 4] > 0.5, ~solid[r_, c_], ~hard[r_, c_]) & (cls[r_, c_] != WATER) & (cls[r_, c_] != RAIL) & (cls[r_, c_] != PITCH)
    P = P[ok]
    # no two trunks in one spot: a tree keeps 3.5 m from a tree, a bush 1.2 m from anything (a coarse grid)
    order = rng.permutation(len(P))
    P = P[order]
    is_tree = P[:, 2] != 2
    taken_t, taken_b = set(), set()
    keep = np.ones(len(P), bool)
    for i, (x, z, k, _, _s) in enumerate(P):
        if k != 2:
            key = (int(x // 3.5), int(z // 3.5))
            if key in taken_t:
                keep[i] = False
            taken_t.add(key)
        else:
            key = (int(x // 1.2), int(z // 1.2))
            if key in taken_b or (int(x // 3.5), int(z // 3.5)) in taken_t and rng.random() < 0.5:
                keep[i] = False
            taken_b.add(key)
    P = P[keep]
    x, z = P[:, 0], P[:, 1]
    y = ndi.map_coordinates(h, [z + (H - 1) / 2, x + (W - 1) / 2], order=1)
    hue = np.clip(rng.normal(0.5, 0.18, len(P)), 0, 1)
    out = np.stack([x, y, z, P[:, 3], rng.random(len(P)) * 2 * np.pi, P[:, 2], hue, np.zeros(len(P))], 1).astype(np.float32)
    ntx = int(np.ceil(W / TILE))
    key = np.floor((z + (H - 1) / 2) / TILE).astype(int) * ntx + np.floor((x + (W - 1) / 2) / TILE).astype(int)
    o = np.argsort(key, kind="stable")
    out, key = out[o], key[o]
    tiles = []
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        tiles.append([int(k % ntx), int(k // ntx), int(idx[0]), int(len(idx))])
    OUT_V.mkdir(parents=True, exist_ok=True)
    out.tofile(OUT_V / "plants.bin")
    kinds = {name: int((out[:, 5] == k).sum()) for k, name in enumerate(["broadleaf", "palm", "bush", "tall_palm"])}
    (OUT_V / "plants.json").write_text(json.dumps(dict(tile=TILE, ntx=ntx, count=len(out), kinds=kinds, tiles=tiles)))
    print(f"plants: {len(out)} {kinds} in {len(tiles)} tiles")


if __name__ == "__main__":
    main()
