#!/usr/bin/env python3
"""Horizon maps: for every 2 m texel, how high the surrounding terrain rises toward each
of 8 compass directions. The game shadows a point from the sun or moon when that body's
elevation is below the horizon toward its azimuth — soft terrain shadows at any time of
day with no shadow-map passes (the idea of overhill's horizon-march terrain shadow,
baked here once instead of re-marched as the sun moves).

In:  data/heightmap/ls_terrain_u16.png
Out: public/terrain/horizon_a.png  RGBA = directions N, NE, E, SE
     public/terrain/horizon_b.png  RGBA = directions S, SW, W, NW
     value = (elevation_deg - LO) / (HI - LO) * 255, elevation of the horizon above
     the texel (negative = the land falls away on that side)
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
# (TERRAIN_HM / TERRAIN_OUT / TERRAIN_META: another map's folders — tools/la/build_all.sh; unset: Los Santos')
HM = Path(os.environ.get("TERRAIN_HM", ROOT / "data/heightmap"))
OUT = Path(os.environ.get("TERRAIN_OUT", ROOT / "public/terrain"))
META = os.environ.get("TERRAIN_META", "ls_meta.json")
STEP = 2              # metres per horizon texel
MAX_DIST = 1600.0     # metres marched
LO, HI = -10.0, 60.0  # degrees stored


def main() -> None:
    meta = json.loads((HM / META).read_text())
    h = np.asarray(Image.open(HM / meta["terrain"]["file"])).astype(np.float32) / 100 - meta["terrain"]["offset_m"]
    hs = ndi.zoom(ndi.gaussian_filter(h, STEP / 2), 1 / STEP, order=1)
    rows, cols = hs.shape
    r0, c0 = np.mgrid[0:rows, 0:cols].astype(np.float32)
    dists = np.unique(np.round(np.geomspace(STEP, MAX_DIST, 72) / STEP, 2)) * STEP   # metres
    out = np.zeros((rows, cols, 8), np.uint8)
    # compass directions, clockwise from north: (east, north) unit steps
    for k in range(8):
        az = np.radians(45 * k)
        de, dn = np.sin(az), np.cos(az)
        best = np.full(hs.shape, -np.pi / 2, np.float32)
        for d in dists:
            # texel coords: column = east, row = south
            rr, cc = r0 - dn * d / STEP, c0 + de * d / STEP
            sample = ndi.map_coordinates(hs, [rr, cc], order=1, mode="nearest")
            best = np.maximum(best, np.arctan2(sample - hs, d))
        deg = np.degrees(best)
        out[..., k] = np.clip((deg - LO) / (HI - LO) * 255 + 0.5, 0, 255).astype(np.uint8)
        print(f"direction {45 * k:3d} deg done")
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out[..., :4], "RGBA").save(OUT / "horizon_a.png")
    Image.fromarray(out[..., 4:], "RGBA").save(OUT / "horizon_b.png")
    print("horizon maps", cols, "x", rows, "->", OUT)


if __name__ == "__main__":
    main()
