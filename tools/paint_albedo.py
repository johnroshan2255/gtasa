#!/usr/bin/env python3
"""Paint the terrain's base colour (albedo) at 1 m, in the game's look (docs/reference/style/).

In:  data/heightmap/<terrain file> (the graded ground), ls_removed.png (where buildings stood)
Out: public/terrain/albedo.png  sRGB RGB + A (A = 0 on concrete: the channel's walls and bed and
     the city's sunken cuts; 255 on natural ground), same size as the height grid, row 0 = north

The look: a bright, painted midday Los Santos. Yellow-green dry grass, rich green lawns through
the town, olive scrub and bleached straw on the hills, warm earth on the slopes, pale rock and
sand, bare packed pads where SA's buildings stand, and smooth pale concrete wherever the city cut
into the ground (the LA-style river channel).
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
    n_big, n_mid, n_fine = noise((H, W), 220, 3), noise((H, W), 40, 3), noise((H, W), 6, 2)
    n_hue = noise((H, W), 90, 2)

    removed = np.asarray(Image.open(HM / "ls_removed.png")) > 127 if (HM / "ls_removed.png").exists() else np.zeros_like(h, bool)
    urban_f = ndi.gaussian_filter(removed.astype(np.float32), 40)            # how built-up round here
    town = np.clip((urban_f - 0.04) / 0.12, 0, 1)                            # 0 the open hills .. 1 the city
    hill = np.clip((h - 20) / 60, 0, 1)
    flat = np.clip(1 - (slope - 8) / 10, 0, 1)

    # THE LOOK (docs/reference/style/): a bright midday — yellow-green dry grass, rich green lawns
    # through the town, olive scrub and bleached straw on the hills, warm earth where it is bare
    c = mix(col(160, 154, 98), col(140, 146, 88), n_mid)                     # yellow-green dry grass
    c = mix(c, col(192, 178, 118), np.clip((n_hue - 0.58) * 5, 0, 1) * (0.35 + 0.4 * hill))   # bleached straw
    c = mix(c, col(108, 122, 68), np.clip((n_big - 0.5) * 4, 0, 1) * (0.3 + 0.5 * hill))      # olive scrub
    # lawns: broad and green in the town (watered yards, parks), patchy out of it
    n_yard, n_yard2 = noise((H, W), 26, 2), noise((H, W), 34, 2)
    lawn = np.clip((n_yard - 0.42 + 0.25 * town) * 4, 0, 1) * flat * (0.35 + 0.65 * town)
    c = mix(c, mix(col(86, 128, 62), col(106, 140, 68), n_fine), lawn * 0.85)
    c = mix(c, col(178, 170, 110), np.clip((n_yard2 - 0.64) * 6, 0, 1) * 0.55 * flat)          # dry, browned patches
    c = mix(c, col(150, 116, 76), np.clip((0.3 - n_yard2) * 7, 0, 1) * 0.4 * flat * (1 - town * 0.5))  # bare earth
    c = mix(c, col(160, 126, 86), np.clip((slope - 24) / 12, 0, 1))          # earth on the slopes
    c = mix(c, col(150, 138, 122), np.clip((slope - 38) / 10, 0, 1) * (0.6 + 0.4 * n_fine))   # pale rock
    c = mix(c, mix(col(234, 218, 176), col(220, 202, 158), n_mid), np.clip(1 - (h - 2.5) / 3, 0, 1))  # sand
    c = mix(c, mix(col(160, 150, 120), col(118, 114, 96), n_mid), np.clip(-h / 6, 0, 1))      # damp silt
    # THE BUILDING PLOTS (where SA's buildings stand — no buildings yet): bare packed pads, kept clear
    lot = ndi.gaussian_filter(removed.astype(np.float32), 0.8)
    c = mix(c, mix(col(158, 146, 112), col(146, 138, 100), n_fine), np.clip(lot * 1.3, 0, 1) * 0.6)
    c *= (0.96 + 0.08 * n_fine)[..., None]

    # CONCRETE: where the city cut into the ground — the river channel (walls and bed), sunken
    # ramps and cuttings: more than 2.5 m under the rim round it, in the built-up flat land
    rim = ndi.grey_closing(h, size=(41, 41))
    urban = ndi.uniform_filter(removed.astype(np.float32), 121) > 0.12
    cut = ((rim - h) > 2.5) & urban & (h > -0.5)
    cut = ndi.binary_opening(cut, iterations=1)
    lab, n = ndi.label(cut)                                    # only the big ones: the channel, cuttings
    size = np.bincount(lab.ravel(), minlength=n + 1); size[0] = 0
    cut = size[lab] >= 2500
    # ...and the road cuttings: wherever the roads' grading cut the ground more than 1.5 m,
    # its steep banks are concrete retaining walls
    bare_f = meta["terrain"].get("bare_file")
    if bare_f and bare_f != meta["terrain"]["file"]:
        bare = np.asarray(Image.open(HM / bare_f)).astype(np.float32) / 100 - meta["terrain"]["offset_m"]
        # (a cutting only — where the ground was taken DOWN: a fill built up under a road is an earth bank)
        cut |= ndi.binary_dilation((bare - h) > 1.5, iterations=2) & (slope > 25) & (h > -0.5) & ~((h - bare) > 0.5)
    cut = ndi.binary_dilation(cut, iterations=2) & (slope > 12) | (ndi.binary_dilation(cut, iterations=1) & cut)
    conc = ndi.gaussian_filter(cut.astype(np.float32), 0.7)
    concrete = mix(col(204, 198, 184), col(186, 180, 166), n_mid)
    c = mix(c, concrete, np.clip(conc * 1.6, 0, 1))
    print(f"concrete cuts: {cut.mean():.2%} of the map")

    s = np.clip(c, 0, 1)
    s = np.where(s <= 0.0031308, s * 12.92, 1.055 * np.power(s, 1 / 2.4) - 0.055)
    rgba = np.concatenate([s * 255 + 0.5, (255 * (1 - np.clip(conc * 1.6, 0, 1)))[..., None]], -1)
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").save(OUT / "albedo.png")
    print("albedo", W, "x", H, "->", OUT / "albedo.png")


if __name__ == "__main__":
    main()
