#!/usr/bin/env python3
"""Paint the bare terrain's base colour (albedo) at 1 m — natural ground only.

In:  data/heightmap/ls_terrain_u16.png
Out: public/terrain/albedo.png (sRGB, same size as the height grid, row 0 = north)

Dry California ground: golden dry grass and olive scrub in broad patches, bare earth
on steeper slopes, grey-brown rock on the steepest, pale sand low down near sea level,
darker damp silt below it.
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
HM = ROOT / "data/heightmap"
OUT = ROOT / "public/terrain"
rng = np.random.default_rng(7)


def noise(shape, scale, octaves=4):
    """Smooth value noise in 0..1, `scale` metres for the first octave."""
    out = np.zeros(shape, np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), max(scale / 2 ** o, 1.0))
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
    meta = json.loads((HM / "ls_meta.json").read_text())
    h = np.asarray(Image.open(HM / meta["terrain"]["file"])).astype(np.float32) / 100 - meta["terrain"]["offset_m"]
    H, W = h.shape
    gy, gx = np.gradient(ndi.gaussian_filter(h, 1.0))
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    n_big, n_mid, n_fine = noise((H, W), 180, 3), noise((H, W), 28, 3), noise((H, W), 4, 2)

    c = mix(col(176, 156, 106), col(150, 134, 90), n_mid)                      # dry grass
    hill = np.clip((h - 20) / 60, 0, 1)
    c = mix(c, col(96, 100, 64), np.clip((n_big - 0.5) * 4, 0, 1) * (0.3 + 0.6 * hill))   # scrub
    c = mix(c, col(118, 128, 76), np.clip((n_big - 0.66) * 6, 0, 1) * (h < 30) * 0.6)    # greener flats
    c = mix(c, col(154, 122, 88), np.clip((slope - 20) / 12, 0, 1))             # bare earth
    c = mix(c, col(128, 117, 106), np.clip((slope - 36) / 10, 0, 1) * (0.6 + 0.4 * n_fine))  # rock
    c = mix(c, mix(col(220, 202, 160), col(196, 178, 136), n_mid), np.clip(1 - (h - 2.5) / 3, 0, 1))  # sand
    c = mix(c, mix(col(150, 138, 108), col(92, 90, 78), n_mid), np.clip(-h / 6, 0, 1))   # damp silt
    c *= (0.94 + 0.12 * n_fine)[..., None]
    # less saturated and a touch darker: sun-bleached, dusty ground rather than golden
    grey = (c @ np.array([0.2126, 0.7152, 0.0722], np.float32))[..., None]
    c = (grey + (c - grey) * 0.72) * 0.86

    s = np.clip(c, 0, 1)
    s = np.where(s <= 0.0031308, s * 12.92, 1.055 * np.power(s, 1 / 2.4) - 0.055)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray((s * 255 + 0.5).astype(np.uint8)).save(OUT / "albedo.png")
    print("albedo", W, "x", H, "->", OUT / "albedo.png")


if __name__ == "__main__":
    main()
