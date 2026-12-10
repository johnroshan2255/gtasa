#!/usr/bin/env python3
"""THE VEGETATION SANDBOX: a small ORIGINAL patch of ground (nothing from any map) to grow the
trees, palms, bushes and grass on and look at them — sandbox.html, src/sandbox/.

A 1024 m square of gently rolling meadow made from noise: a low rise in the north-east, a winding
two-rut dirt track across the middle, a mown lawn south of it, and the plants set out to be looked
at — a line of palms, a grove of broadleaf trees, a hedge line of bushes, singles in the long grass,
scrub on the rise.

Out (everything the game's loaders expect, under public/sandbox/):
  terrain/height.bin, terrain.json, albedo.png, surface.png, horizon_a.png, horizon_b.png,
  dirt.png, veg.png        veg/plants.bin, plants.json

    python3 tools/make_sandbox.py
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
OUT_T, OUT_V = ROOT / "public/sandbox/terrain", ROOT / "public/sandbox/veg"
N = 1024
OFFSET = 64.0
TILE = 200.0
LO, HI, HSTEP = -10.0, 60.0, 2
rng = np.random.default_rng(2026)
# THE PALETTE (sRGB): the ground's paint. Tuned until the game's own picture of each measures as the
# reference's does (docs/reference/style/): near grass ~rgb(84–108, 97–122, 25–38), dry grass
# ~(172, 148, 86), lawns ~(125, 127, 72), earth ~(150–190, 125–160, 70–110).
PAL = {
    "green": (82, 102, 38), "lime": (118, 132, 54), "straw": (172, 146, 92),
    "lawn": (120, 134, 66), "lawn2": (134, 144, 74),
    "earth": (164, 144, 116), "earth2": (142, 122, 98),
}


def noise(scale, octaves=3):
    out = np.zeros((N, N), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = ndi.gaussian_filter(rng.standard_normal((N, N)).astype(np.float32), max(scale / 2 ** o, 1.0))
        out += amp * n / (n.std() + 1e-6)
        tot += amp
        amp *= 0.5
    return np.clip(0.5 + 0.25 * out / tot, 0, 1)


def mix(a, b, t):
    t = np.asarray(t, np.float32)[..., None]
    return a * (1 - t) + b * t


def col(r, g, b):
    c = np.array([r, g, b], np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).reshape(1, 1, 3)


def main() -> None:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_V.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    X, Z = xx - (N - 1) / 2, yy - (N - 1) / 2          # world: x east, z south, the centre the origin

    # ---- the ground: rolling meadow, a rise to the north-east, small swells everywhere, gentler round the middle
    n_big, n_mid, n_fine, n_hue = noise(220), noise(45), noise(7, 2), noise(90, 2)
    h = 24.0 + (noise(170) - 0.5) * 9.0 + (noise(40) - 0.5) * 2.2 + (noise(13, 2) - 0.5) * 0.7
    h += 16.0 * np.exp(-(((X - 230) / 150) ** 2 + ((Z + 200) / 130) ** 2))
    mid = np.exp(-((X / 170) ** 2 + (Z / 150) ** 2))
    h = h * (1 - 0.6 * mid) + 24.0 * 0.6 * mid
    h = ndi.gaussian_filter(h, 2.0).astype(np.float32)

    def polyline_dist(px, pz):
        line = np.zeros((N, N), bool)
        line[np.clip(np.round(pz + (N - 1) / 2).astype(int), 0, N - 1), np.clip(np.round(px + (N - 1) / 2).astype(int), 0, N - 1)] = True
        return ndi.distance_transform_edt(~line).astype(np.float32)

    # ---- a dry gully north of the track: a winding cut ~2.5 m deep, bare earth on its banks and bed
    gz = np.arange(-470, -34.5, 0.5)
    gx = -150.0 + 42.0 * np.sin(gz / 64.0) + 14.0 * np.sin(gz / 23.0 + 0.7)
    gully_d = polyline_dist(gx, gz)
    gk = np.clip(1 - gully_d / 15.0, 0, 1)
    gk = gk * gk * (3 - 2 * gk)
    h = (h - 3.8 * gk * np.clip((-Z - 34) / 40, 0, 1)).astype(np.float32)

    # ---- the lawn: a mown plot south of the track, levelled — a low bank round it
    lawn_box = (np.abs(X + 40) < 55) & (np.abs(Z - 95) < 34)
    lawn = ndi.gaussian_filter(lawn_box.astype(np.float32), 2.5)
    pad = ndi.gaussian_filter(((np.abs(X + 40) < 58) & (np.abs(Z - 95) < 37)).astype(np.float32), 3.0)
    h = (h * (1 - pad) + float(h[lawn_box].mean() + 0.4) * pad).astype(np.float32)

    # ---- the dirt track: an S across the middle, west to east (its centre line every 0.5 m)
    tx = np.arange(-470, 470.5, 0.5)
    tz = 14.0 + 26.0 * np.sin(tx / 95.0) + 9.0 * np.sin(tx / 37.0 + 1.3)
    track_d = polyline_dist(tx, tz)
    HW = 2.6
    # (the ground level across the track, as a graded road's is)
    prof = ndi.gaussian_filter(h, 6.0)
    w = np.clip(1 - (track_d - HW) / 5.0, 0, 1)
    w = w * w * (3 - 2 * w)
    h = (h * (1 - w) + prof * w).astype(np.float32)
    dirt = np.zeros((N, N, 4), np.uint8)
    dirt[..., 0] = np.clip(track_d / 12.0 * 255 + 0.5, 0, 255)
    dirt[..., 1] = np.where(track_d < 12.0, HW / 6.0 * 255 + 0.5, 0)
    dirt[..., 3] = 255
    Image.fromarray(dirt, "RGBA").save(OUT_T / "dirt.png")

    gy, gx_ = np.gradient(ndi.gaussian_filter(h, 1.0))
    slope = np.degrees(np.arctan(np.hypot(gx_, gy)))
    hill = np.clip((h - 27) / 12, 0, 1)

    # ---- BARE EARTH: the gully, worn patches in the open, the steep banks
    n_yard, n_yard2 = noise(26, 2), noise(34, 2)
    bare = np.clip(1.25 - gully_d / 9.0, 0, 1) * np.clip((-Z - 40) / 30, 0, 1)
    bare = np.maximum(bare, np.clip((0.36 - n_yard2) * 9, 0, 1) * np.clip((n_fine - 0.3) * 3, 0, 1) * (1 - lawn))
    bare = np.maximum(bare, np.clip((slope - 16) / 10, 0, 1))
    bare = ndi.gaussian_filter(bare.astype(np.float32), 1.2)

    # ---- the ground's colour — the reference's palette, measured: every green a yellow-green (the
    # meadow a deep olive, its dry drifts tan, never a pure green), the earth a warm brown. The grass
    # takes THIS colour (the ground grown up), so the meadow, its floor and the land past it are one.
    n_drift = np.clip(0.5 + (noise(60, 3) - 0.5) * 1.5 + (noise(14, 2) - 0.5) * 0.7, 0, 1)
    green, limec, strawc = col(*PAL["green"]), col(*PAL["lime"]), col(*PAL["straw"])
    c = np.where(n_drift[..., None] < 0.5, mix(green, limec, np.clip(n_drift * 2.2 - 0.1, 0, 1)), mix(limec, strawc, np.clip(n_drift * 2.6 - 1.75, 0, 1)))
    c = mix(c, mix(col(*PAL["lawn"]), col(*PAL["lawn2"]), n_fine), lawn * 0.95)
    c = mix(c, mix(col(*PAL["earth"]), col(*PAL["earth2"]), n_mid), np.clip(bare * 1.3, 0, 1))
    c *= (0.95 + 0.1 * n_fine)[..., None]
    s = np.clip(c, 0, 1)
    s = np.where(s <= 0.0031308, s * 12.92, 1.055 * np.power(s, 1 / 2.4) - 0.055)
    rgba = np.concatenate([s * 255 + 0.5, np.full((N, N, 1), 255.0)], -1)
    Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").save(OUT_T / "albedo.png")

    # ---- the surface: the normal (east, north) and the sky's occlusion (hollows a little darker)
    dz, dx = np.gradient(h)                              # per row (south), per column (east)
    ln = np.sqrt(dx * dx + dz * dz + 1)
    ne, nn = -dx / ln, dz / ln
    ao = np.clip(1.0 - 0.06 * np.clip(ndi.gaussian_filter(h, 12.0) - h, 0, 4), 0.6, 1.0)
    surf = np.stack([ne * 0.5 + 0.5, nn * 0.5 + 0.5, ao, np.ones_like(ao)], -1)
    Image.fromarray((surf * 255 + 0.5).clip(0, 255).astype(np.uint8), "RGBA").save(OUT_T / "surface.png")

    # ---- the horizon maps (tools/horizon_maps.py's march, to 500 m)
    hs = ndi.zoom(ndi.gaussian_filter(h, HSTEP / 2), 1 / HSTEP, order=1)
    r0, c0 = np.mgrid[0:hs.shape[0], 0:hs.shape[1]].astype(np.float32)
    dists = np.unique(np.round(np.geomspace(HSTEP, 500.0, 40) / HSTEP, 2)) * HSTEP
    hor = np.zeros(hs.shape + (8,), np.uint8)
    for k in range(8):
        az = np.radians(45 * k)
        de, dn = np.sin(az), np.cos(az)
        best = np.full(hs.shape, -np.pi / 2, np.float32)
        for d in dists:
            smp = ndi.map_coordinates(hs, [r0 - dn * d / HSTEP, c0 + de * d / HSTEP], order=1, mode="nearest")
            best = np.maximum(best, np.arctan2(smp - hs, d))
        hor[..., k] = np.clip((np.degrees(best) - LO) / (HI - LO) * 255 + 0.5, 0, 255).astype(np.uint8)
    Image.fromarray(hor[..., :4], "RGBA").save(OUT_T / "horizon_a.png")
    Image.fromarray(hor[..., 4:], "RGBA").save(OUT_T / "horizon_b.png")

    # ---- the heights
    np.round((h + OFFSET) * 100).clip(0, 65535).astype("<u2").tofile(OUT_T / "height.bin")
    (OUT_T / "terrain.json").write_text(json.dumps({
        "width": N, "height": N, "metres_per_sample": 1.0, "offset_m": OFFSET,
        "min_m": round(float(h.min()), 2), "max_m": round(float(h.max()), 2),
        "horizon": {"step_m": HSTEP, "lo_deg": LO, "hi_deg": HI, "a": "N NE E SE", "b": "S SW W NW"},
        "surface": "R normal east, G normal north (n*0.5+0.5), B ambient occlusion",
        "what": "the vegetation sandbox: an original patch of meadow made from noise (tools/make_sandbox.py)",
    }, indent=2) + "\n")

    # ---- the grass: everywhere but the track; tall in drifts; short on the lawn
    dens = np.clip((track_d - HW + 0.4) / 1.4, 0.0, 1) * (0.78 + 0.22 * n_fine) * np.clip(1 - bare * 1.6, 0, 1)
    crown = np.exp(-(track_d / 0.5) ** 2) * 0.55                       # the grassy strip between the ruts
    dens = np.maximum(dens, crown)
    tall = np.clip((n_mid - 0.5) * 4, 0, 1) * 0.9 + np.clip((n_fine - 0.68) * 5, 0, 1) * 0.5
    tall = np.clip(tall, 0, 1) * (1 - lawn) * np.clip((track_d - HW) / 3, 0, 1)
    veg = np.stack([dens, tall, lawn, np.ones_like(dens)], -1)
    Image.fromarray((veg * 255 + 0.5).clip(0, 255).astype(np.uint8), "RGBA").save(OUT_T / "veg.png")

    # ---- the plants. Kinds: 0 broadleaf, 1 palm, 2 bush, 3 tall palm
    recs = []

    def put(x, z, kind, scale, hue=None):
        recs.append([x, z, kind, scale, rng.random() * 2 * np.pi, np.clip(rng.normal(0.5, 0.18), 0, 1) if hue is None else hue])

    track_z = lambda x: 14.0 + 26.0 * np.sin(x / 95.0) + 9.0 * np.sin(x / 37.0 + 1.3)
    # a line of palms along the track's north verge, short and tall by turns
    for i, x in enumerate(np.arange(-150, 151, 21.0)):
        put(x + rng.normal(0, 1.5), track_z(x) - 9.5 + rng.normal(0, 1.0), 3 if i % 3 == 1 else 1, rng.uniform(0.9, 1.25))
    # the lawn: a palm at each corner, two shade trees, a hedge of bushes along its north and east sides
    for sx, sz in ((-88, 66), (8, 66), (-88, 124), (8, 124)):
        put(sx, sz, 1, rng.uniform(0.85, 1.1))
    put(-62, 104, 0, 1.25); put(-14, 86, 0, 1.05)
    for x in np.arange(-92, 14, 2.6):
        put(x + rng.normal(0, 0.4), 58.5 + rng.normal(0, 0.5), 2, rng.uniform(0.7, 1.25))
    for z in np.arange(60, 130, 2.8):
        put(17.5 + rng.normal(0, 0.5), z + rng.normal(0, 0.4), 2, rng.uniform(0.7, 1.2))
    # a grove of broadleaf trees north of the track, bushes at its feet
    for _ in range(26):
        a, r = rng.random() * 6.283, 34 * np.sqrt(rng.random())
        put(60 + np.cos(a) * r * 1.4, -62 + np.sin(a) * r, 0, rng.uniform(0.8, 1.4))
    for _ in range(40):
        a, r = rng.random() * 6.283, 46 * np.sqrt(rng.random())
        put(60 + np.cos(a) * r * 1.4, -62 + np.sin(a) * r, 2, rng.uniform(0.6, 1.3))
    # singles and bushes through the long grass round the middle
    for _ in range(46):
        x, z = rng.uniform(-240, 240), rng.uniform(-240, 240)
        if abs(z - track_z(x)) > 7 and not (abs(x + 40) < 60 and abs(z - 95) < 40):
            put(x, z, 0 if rng.random() < 0.7 else 1, rng.uniform(0.75, 1.35))
    for _ in range(260):
        x, z = rng.uniform(-260, 260), rng.uniform(-260, 260)
        if abs(z - track_z(x)) > 4.5 and not (abs(x + 40) < 54 and abs(z - 95) < 33):
            put(x, z, 2, rng.uniform(0.5, 1.4))
    # the rest of the patch: scattered trees and scrub, thicker on the rise
    for _ in range(2600):
        x, z = rng.uniform(-500, 500), rng.uniform(-500, 500)
        if max(abs(x), abs(z)) < 250 or abs(z - track_z(x)) < 7:
            continue
        k = n_big[int(z + (N - 1) / 2), int(x + (N - 1) / 2)]
        if rng.random() < 0.25 + 1.2 * max(k - 0.45, 0):
            put(x, z, rng.choice([0, 0, 0, 2, 2, 1]), rng.uniform(0.7, 1.4))

    P = np.array(recs, np.float32)
    P = P[gully_d[np.clip((P[:, 1] + (N - 1) / 2).astype(int), 0, N - 1), np.clip((P[:, 0] + (N - 1) / 2).astype(int), 0, N - 1)] > 6.0]
    x, z = P[:, 0], P[:, 1]
    y = ndi.map_coordinates(h, [z + (N - 1) / 2, x + (N - 1) / 2], order=1)
    out = np.stack([x, y, z, P[:, 3], P[:, 4], P[:, 2], P[:, 5], np.zeros(len(P))], 1).astype(np.float32)
    ntx = int(np.ceil(N / TILE))
    key = np.floor((z + (N - 1) / 2) / TILE).astype(int) * ntx + np.floor((x + (N - 1) / 2) / TILE).astype(int)
    o = np.argsort(key, kind="stable")
    out, key = out[o], key[o]
    tiles = []
    for k in np.unique(key):
        idx = np.flatnonzero(key == k)
        tiles.append([int(k % ntx), int(k // ntx), int(idx[0]), int(len(idx))])
    out.tofile(OUT_V / "plants.bin")
    kinds = {name: int((out[:, 5] == k).sum()) for k, name in enumerate(["broadleaf", "palm", "bush", "tall_palm"])}
    (OUT_V / "plants.json").write_text(json.dumps(dict(tile=TILE, ntx=ntx, count=len(out), kinds=kinds, tiles=tiles)))
    print(f"sandbox: {N} m square, heights {h.min():.1f}..{h.max():.1f} m, plants {len(out)} {kinds}")


if __name__ == "__main__":
    main()
