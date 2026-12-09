#!/usr/bin/env python3
"""PLANT Los Santos: where the grass grows and where every tree, palm and bush stands, in the look
of docs/reference/style/ (a green, leafy midday LA: palms along the streets and over the yards,
round broadleaf trees, dark bushes along the lots, scrub and oaks on the hills).

In:  data/heightmap/<terrain file> (the graded ground), ls_removed.png (SA's building plots: kept
     clear — the buildings come later), data/roads/covered.npy (every road surface), public/terrain/
     albedo.png (A = 0 on concrete), public/terrain/dirt.png (the dirt roads and trails)
Out: public/terrain/veg.png  RGBA8 1 m: R grass density, G tall-grass share, B lawn (short, green)
     share, A 255 — row 0 = north, like the height grid
     public/veg/plants.bin   float32 records (x, y, z, scale, rotation, kind, hue, 0) in the game's
     world coordinates, sorted by 200 m tile; public/veg/plants.json: counts and each tile's range
Kinds: 0 broadleaf tree, 1 palm, 2 bush, 3 tall fan palm (the skyline palms)
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
HM = ROOT / "data/heightmap"
TILE = 200.0
rng = np.random.default_rng(11)


def noise(shape, scale, octaves=3):
    out = np.zeros(shape, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), max(scale / 2 ** o, 1.0))
        out += amp * n / (n.std() + 1e-6)
        tot += amp
        amp *= 0.5
    return np.clip(0.5 + 0.25 * out / tot, 0, 1)


def scatter(prob, spacing):
    """jittered-grid sampling: one candidate per spacing-sized cell, kept with the probability map's
    value there — (row, col) float positions, never two closer than ~spacing/3"""
    H, W = prob.shape
    gy, gx = np.mgrid[0:H:spacing, 0:W:spacing].astype(np.float32)
    gy = gy + rng.random(gy.shape, dtype=np.float32) * spacing * 0.8
    gx = gx + rng.random(gx.shape, dtype=np.float32) * spacing * 0.8
    gy, gx = gy.ravel(), gx.ravel()
    ok = (gy < H - 1) & (gx < W - 1)
    gy, gx = gy[ok], gx[ok]
    p = prob[gy.astype(int), gx.astype(int)]
    keep = rng.random(len(p)) < p
    return gy[keep], gx[keep]


def main() -> None:
    meta = json.loads((HM / "ls_meta.json").read_text())
    t = meta["terrain"]
    h = np.asarray(Image.open(HM / t["file"])).astype(np.float32) / 100 - t["offset_m"]
    H, W = h.shape
    gy_, gx_ = np.gradient(ndi.gaussian_filter(h, 1.5))
    slope = np.degrees(np.arctan(np.hypot(gx_, gy_)))
    lots = np.asarray(Image.open(HM / "ls_removed.png")) > 127
    covered = np.unpackbits(np.load(ROOT / "data/roads/covered.npy"))[: H * W].reshape(H, W).astype(bool)
    alb = np.asarray(Image.open(ROOT / "public/terrain/albedo.png"))
    concrete = alb[..., 3] < 128
    dirt = np.asarray(Image.open(ROOT / "public/terrain/dirt.png")).astype(np.float32)
    dd, dhw = dirt[..., 0] / 255 * 12.0, dirt[..., 1] / 255 * 6.0
    on_dirt = dd < dhw + 0.8

    town = np.clip((ndi.gaussian_filter(lots.astype(np.float32), 40) - 0.04) / 0.12, 0, 1)
    road_d = ndi.distance_transform_edt(~covered)            # metres to the nearest road surface
    lot_d = ndi.distance_transform_edt(~lots)                # metres to the nearest building plot
    dirt_d = np.maximum(dd - dhw, 0)
    land = (h > 0.6) & ~concrete & ~covered & ~on_dirt
    n_big, n_mid, n_fine = noise((H, W), 160), noise((H, W), 45), noise((H, W), 9, 2)

    # ---- THE GRASS (the near carpet the game grows round the camera)
    dens = land.astype(np.float32) * np.clip((road_d - 0.6) / 1.2, 0, 1)
    dens *= np.clip(1 - (slope - 34) / 10, 0.15, 1)          # thin on the steep cuts and earth slopes
    dens *= np.where(lots, 0.35, 1.0)                        # the plots: sparse dry stubble
    dens *= np.clip(dirt_d / 1.5, 0.2, 1)
    dens *= 0.75 + 0.25 * n_fine
    tall = np.clip((n_mid - 0.55) * 4, 0, 1) * (1 - 0.7 * town) + np.clip((n_fine - 0.7) * 5, 0, 1) * 0.5
    tall *= ~lots
    tall = np.maximum(tall, np.clip(1 - road_d / 3, 0, 1) * 0.0)
    lawn = np.clip((town - 0.25) * 2, 0, 1) * np.clip((n_mid - 0.35) * 4, 0, 1) * (slope < 10) * ~lots
    veg = np.stack([dens, np.clip(tall, 0, 1), lawn, np.ones_like(dens)], -1)
    Image.fromarray((veg * 255 + 0.5).clip(0, 255).astype(np.uint8), "RGBA").save(ROOT / "public/terrain/veg.png")

    # ---- TREES, PALMS AND BUSHES
    ok_tree = land & (road_d > 2.2) & (lot_d > 1.5) & (slope < 32) & (dirt_d > 2.0)
    recs = []

    def add(rows, cols, kind, smin, smax, hue_bias=0.0):
        if not len(rows):
            return
        sc = smin + (smax - smin) * rng.random(len(rows)) ** 1.5
        rot = rng.random(len(rows)) * 2 * np.pi
        hue = np.clip(rng.normal(0.5 + hue_bias, 0.18, len(rows)), 0, 1)
        recs.append(np.stack([cols, rows, np.full(len(rows), kind), sc, rot, hue], 1))
        print(f"    kind {kind}: {len(rows)}")

    # street palms: a row along the kerbs through the town (some streets lined, some not)
    street = ok_tree & (road_d > 2.2) & (road_d < 4.5) & (town > 0.2)
    print(f"  street band {street.mean():.2%}, yard band {(ok_tree & (lot_d < 16)).mean():.2%}, town {(town > 0.2).mean():.0%}")
    lined = np.clip((n_big - 0.3) * 4, 0, 1)
    r, c = scatter(street.astype(np.float32) * lined, 11)
    tallp = rng.random(len(r)) < 0.35
    add(r[~tallp], c[~tallp], 1, 0.85, 1.25)
    add(r[tallp], c[tallp], 3, 0.9, 1.3)
    # the yards: broadleaf shade trees and palms round the plots, in clumps
    yard = ok_tree & (lot_d < 16) & (town > 0.15) & (road_d > 4.5)
    clump = np.clip((n_mid - 0.38) * 3, 0, 1)
    r, c = scatter(yard.astype(np.float32) * (0.25 + 0.75 * clump), 6)
    palm = rng.random(len(r)) < 0.35
    add(r[~palm], c[~palm], 0, 0.75, 1.35)
    add(r[palm], c[palm], 1, 0.8, 1.2)
    # the hills and open land: oaks in groves, scattered singles
    wild = ok_tree & (town < 0.5)
    grove = np.clip((n_big - 0.5) * 4, 0, 1) * 0.55 + np.clip((n_mid - 0.62) * 5, 0, 1) * 0.35 + 0.03
    r, c = scatter(wild.astype(np.float32) * grove, 9)
    add(r, c, 0, 0.7, 1.4, -0.15)
    # parks and the open town ground: a few big trees
    r, c = scatter((ok_tree & (town >= 0.5) & (lot_d >= 16)).astype(np.float32) * 0.18, 18)
    add(r, c, 0, 1.0, 1.5)
    # BUSHES: along the plots' edges and the kerbs in town, scrub on the hills, round the groves
    ok_bush = land & (road_d > 1.6) & (lot_d > 0.8) & (slope < 38) & (dirt_d > 1.2)
    edge = ok_bush & (((lot_d < 4) & (town > 0.15)) | ((road_d < 4) & (town > 0.3)))
    r, c = scatter(edge.astype(np.float32) * (0.4 + 0.5 * clump), 4)
    add(r, c, 2, 0.6, 1.3)
    scrub = ok_bush & (town < 0.6)
    r, c = scatter(scrub.astype(np.float32) * (np.clip((n_mid - 0.45) * 3, 0, 1) * 0.6 + grove * 0.6), 6)
    add(r, c, 2, 0.5, 1.4, -0.1)

    P = np.vstack(recs)
    rows, cols = P[:, 1], P[:, 0]
    y = ndi.map_coordinates(h, [rows, cols], order=1)
    # world: the grid's centre is the origin, x east, z south
    x = cols - (W - 1) / 2
    z = rows - (H - 1) / 2
    out = np.stack([x, y, z, P[:, 3], P[:, 4], P[:, 2], P[:, 5], np.zeros(len(P))], 1).astype(np.float32)
    tx = np.floor((x + (W - 1) / 2) / TILE).astype(int)
    tz = np.floor((z + (H - 1) / 2) / TILE).astype(int)
    ntx = int(np.ceil(W / TILE))
    key = tz * ntx + tx
    o = np.argsort(key, kind="stable")
    out, key = out[o], key[o]
    tiles = []
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        tiles.append([int(k % ntx), int(k // ntx), int(idx[0]), int(len(idx))])
    (ROOT / "public/veg").mkdir(parents=True, exist_ok=True)
    out.tofile(ROOT / "public/veg/plants.bin")
    kinds = {name: int((out[:, 5] == k).sum()) for k, name in enumerate(["broadleaf", "palm", "bush", "tall_palm"])}
    (ROOT / "public/veg/plants.json").write_text(json.dumps(dict(tile=TILE, ntx=ntx, count=len(out), kinds=kinds, tiles=tiles)))
    print(f"plants: {len(out)}  {kinds}  in {len(tiles)} tiles; grass on {float((dens > 0.3).mean()):.0%} of the map")


if __name__ == "__main__":
    main()
