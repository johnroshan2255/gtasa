#!/usr/bin/env python3
"""THE LA MAP'S PAINT: what the ground is, metre by metre — from OpenStreetMap's land use (© OpenStreetMap
contributors, ODbL), the lidar's slopes and the roads built — painted in the sandbox's palette
(tools/make_sandbox.py: every green a yellow-green, the earth a warm brown), and the planting map the grass
grows from.

  the hills (scrub, the nature reserve, woods)   a dry meadow: olive, lime and straw drifts, bare earth on
                                                  the steep faces and in worn patches, long grass in drifts
  parks, greens, gardens                          lawn, mown on the pitches
  the blocks (everything else in the city)        yards: lawn, dry grass and bare pads, patch by patch
  industry, retail, the rail yards, parking       paved: concrete and asphalt lots (A = 0: the shader's
                                                  poured panels), ballast under the tracks
  the river                                       its concrete channel, a dark thread of water down the bed
  building footprints                             a concrete pad (the building stands on it)

In:  data/la/heightmap/la_ground_u16.png (the roads' ground), data/la/roads/covered.npy (tools/la/la_roads.py)
Out: data/la/heightmap/la_final_u16.png   the ground, the river's channel smoothed (la_meta.json names it)
     public/la/terrain/albedo.png   sRGB; A = 0 where the ground is concrete
     public/la/terrain/veg.png      R grass density, G tall, B lawn
     data/la/paint/cover.npz        the classes and masks the planting and the buildings read

    python3 tools/la/la_paint.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo  # noqa: E402
import osmdata  # noqa: E402

HM = geo.DATA / "heightmap"
OUT_T = geo.PUB / "terrain"
OUT_D = geo.DATA / "paint"
H, W = geo.HEIGHT, geo.WIDTH
rng = np.random.default_rng(2027)

# classes
YARD, PAVED, LAWN, PITCH, HILL, WATER, SAND, PARKING, RAIL = range(9)
# THE PALETTE (sRGB) — the sandbox's, and the city's hard ground
PAL = {
    "green": (82, 102, 38), "lime": (118, 132, 54), "straw": (172, 146, 92),
    "lawn": (120, 134, 66), "lawn2": (134, 144, 74), "earth": (164, 144, 116), "earth2": (142, 122, 98),
    "chaparral": (70, 86, 40),
    "concrete": (176, 171, 160), "concrete2": (156, 152, 144), "asphalt": (92, 92, 96), "asphalt2": (112, 110, 108),
    "ballast": (128, 116, 102), "water": (58, 70, 60), "pad": (150, 146, 138), "sand": (186, 168, 132),
}


def noise(scale, octaves=3):
    out = np.zeros((H, W), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        s = max(scale / 2 ** o, 1.0)
        # (a coarse field blurred small, then enlarged: the same statistics, a tenth of the time)
        k = int(max(1, min(s // 3, 16)))
        n = rng.standard_normal((H // k + 2, W // k + 2)).astype(np.float32)
        n = ndi.gaussian_filter(n, s / k)
        if k > 1:
            n = ndi.zoom(n, k, order=1)
        n = n[:H, :W]
        out += amp * n / (n.std() + 1e-6)
        tot += amp
        amp *= 0.5
    return np.clip(0.5 + 0.25 * out / tot, 0, 1)


def col(name):
    c = np.array(PAL[name], np.float32) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).reshape(1, 1, 3)


def mix(a, b, t):
    t = np.asarray(t, np.float32)[..., None]
    return a * (1 - t) + b * t


def lines_mask(lines, width):
    im = Image.new("L", (W, H), 0)
    dr = ImageDraw.Draw(im)
    for P in lines:
        c, r = geo.world_to_grid(P[:, 0], P[:, 1])
        dr.line(list(zip(c.tolist(), r.tolist())), fill=255, width=int(width))
    return np.asarray(im) > 0


def main() -> None:
    meta = json.loads((HM / "la_meta.json").read_text())
    t = meta["terrain"]
    # (the roads' ground — la_roads.py writes it each build; this step writes its own from it, so it can run
    #  again without smoothing twice)
    src = "la_ground_u16.png" if (HM / "la_ground_u16.png").exists() else t["bare_file"]
    h = np.asarray(Image.open(HM / src)).astype(np.float32) / 100 - t["offset_m"]
    bare = np.asarray(Image.open(HM / t["bare_file"])).astype(np.float32) / 100 - t["offset_m"]
    osm = osmdata.load()
    cov_f = geo.DATA / "roads" / "covered.npy"
    covered = np.unpackbits(np.load(cov_f))[:H * W].reshape(H, W).astype(bool) if cov_f.exists() else np.zeros((H, W), bool)

    def area(pred):
        return osmdata.raster_polys([(o, i) for _, o, i in osm.areas(pred)]) > 0.5

    # ---- what the ground is
    cls = np.full((H, W), YARD, np.uint8)
    paved = area(lambda t_: t_.get("landuse") in ("industrial", "retail", "commercial", "railway", "brownfield",
                                                  "construction", "commercial;residential")
                 or t_.get("amenity") in ("school", "fuel", "prison", "towing") or t_.get("leisure") in ("stadium", "sports_centre"))
    cls[paved] = PAVED
    lawn = area(lambda t_: t_.get("leisure") in ("park", "garden", "playground") or t_.get("landuse") in
                ("grass", "village_green", "greenfield", "religious") or t_.get("natural") == "grass")
    cls[lawn] = LAWN
    hill = area(lambda t_: t_.get("natural") in ("scrub", "wood", "wetland") or t_.get("leisure") in
                ("nature_reserve", "disc_golf_course"))
    cls[hill] = HILL
    cls[area(lambda t_: t_.get("leisure") in ("pitch", "track"))] = PITCH
    cls[area(lambda t_: t_.get("natural") == "sand")] = SAND
    cls[area(lambda t_: t_.get("amenity") == "parking")] = PARKING
    # (the hills the map leaves untagged: steep open ground beside tagged hill is hill too)
    gy, gx = np.gradient(ndi.gaussian_filter(bare, 2.0))
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    steep = ndi.binary_opening(slope > 14, iterations=2)
    grow = ndi.binary_dilation(cls == HILL, iterations=40) & steep & (cls == YARD)
    cls[grow] = HILL
    # the river: OSM's water, and its channel as the lidar has it — the bed and the walls down from the banks
    water = area(lambda t_: t_.get("natural") == "water" or t_.get("waterway") in ("riverbank", "dock"))
    rivers = [w.xz for w in osm.ways.values() if w.tags.get("waterway") in ("river", "canal", "stream")
              and w.tags.get("tunnel") is None]
    river_line = lines_mask(rivers, 3)
    d_river = ndi.distance_transform_edt(~river_line).astype(np.float32)
    bank = ndi.maximum_filter(ndi.gaussian_filter(bare, 3.0), size=151)       # the banks' height round a point
    channel = (water | ((d_river < 75) & (bare < bank - 2.5))) & (d_river < 110)
    channel = ndi.binary_closing(channel, iterations=3) | water
    cls[channel] = WATER
    rails = [w.xz for w in osm.ways.values() if w.tags.get("railway") in ("rail", "light_rail")
             and w.tags.get("tunnel") is None and w.tags.get("bridge") is None]
    rail = lines_mask(rails, 5)
    cls[rail & (cls != WATER)] = RAIL
    building = area(lambda t_: "building" in t_ and t_.get("building") not in ("roof", "no") and t_.get("location") != "underground")

    # ---- the channel's concrete as poured: the lidar's noise over its walls and bed smoothed away (not under
    # a road or within 3 m of one: the roads were built on the ground as it was)
    chm = (cls == WATER) & ~ndi.binary_dilation(covered, iterations=3)
    k = ndi.gaussian_filter(chm.astype(np.float32), 2.0) * chm
    if k.any():
        hs = ndi.gaussian_filter(h, 2.5)
        h2 = (h * (1 - k) + hs * k).astype(np.float32)
        h = h2
    Image.fromarray(np.round((h + t["offset_m"]) * 100).clip(0, 65535).astype(np.uint16)).save(HM / "la_final_u16.png")
    t["file"] = "la_final_u16.png"
    meta["terrain"] = t
    (HM / "la_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    # ---- the paint
    n_big, n_mid, n_fine, n_drift = noise(220), noise(45), noise(7, 2), noise(60, 3)
    n_yard, n_lot = noise(11, 2), noise(26, 2)
    drift = np.clip(0.5 + (n_drift - 0.5) * 1.5 + (noise(14, 2) - 0.5) * 0.7, 0, 1)
    # the hills: the sandbox's meadow gone drier — olive hollows, lime slopes, straw on the sunny faces, dark
    # chaparral in the folds, the steep faces and worn patches bare
    south = np.clip(gy / 0.35, -1, 1) * 0.5 + 0.5                  # (rows run south: a south face falls with z)
    dry = np.clip(drift * 0.75 + 0.25 * south + 0.12, 0, 1)
    meadow = np.where(dry[..., None] < 0.5, mix(col("green"), col("lime"), np.clip(dry * 2.2 - 0.1, 0, 1)),
                      mix(col("lime"), col("straw"), np.clip(dry * 2.6 - 1.35, 0, 1)))
    fold = np.clip((ndi.gaussian_filter(bare, 14.0) - bare) / 3.0, 0, 1)        # hollows: thicker, darker growth
    meadow = mix(meadow, col("chaparral"), np.clip(fold * 1.2 + (n_mid - 0.62) * 3, 0, 0.8))
    worn = np.clip((0.36 - n_lot) * 9, 0, 1) * np.clip((n_fine - 0.3) * 3, 0, 1)
    bare_k = np.maximum(worn, np.clip((slope - 30) / 9, 0, 1))
    earth = mix(col("earth"), col("earth2"), n_mid)
    c = mix(meadow, earth, np.clip(bare_k * 1.3, 0, 1))
    dens = np.clip(1 - bare_k * 1.6, 0, 1) * (0.78 + 0.22 * n_fine)
    tall = np.clip((n_mid - 0.5) * 4, 0, 1) * 0.9 + np.clip((n_fine - 0.68) * 5, 0, 1) * 0.5
    lawn_v = np.zeros((H, W), np.float32)
    alpha = np.ones((H, W), np.float32)

    def put(m, colour, d=None, tl=None, lw=None, a=None):
        nonlocal c, dens, tall, lawn_v, alpha
        k = m[..., None] if m.dtype == bool else m[..., None].astype(np.float32)
        c = np.where(k, colour, c) if m.dtype == bool else c * (1 - k) + colour * k
        for arr, v in ((dens, d), (tall, tl), (lawn_v, lw), (alpha, a)):
            if v is not None:
                arr[...] = np.where(m, v, arr) if m.dtype == bool else arr * (1 - m) + v * m

    lawn_c = mix(col("lawn"), col("lawn2"), n_fine)
    put(cls == LAWN, lawn_c, 1.0, 0.0, 1.0)
    put(cls == PITCH, mix(col("lawn"), col("lawn2"), 0.5 + 0.5 * np.sin(np.arange(W)[None, :] / 5.0 * np.pi) * 0.4), 1.0, 0.0, 1.0)
    put(cls == SAND, col("sand") * (0.92 + 0.16 * n_fine)[..., None], 0.0, 0.0, 0.0)
    # the yards: lawn, dry grass, bare pads — patch by patch (no lot lines to go by: a ~11 m patchwork)
    y_lawn = n_yard > 0.52
    y_dry = (n_yard <= 0.52) & (n_yard > 0.4)
    yard_c = np.where(y_lawn[..., None], lawn_c, np.where(y_dry[..., None], mix(col("lime"), col("straw"), np.clip(n_lot * 1.4 - 0.2, 0, 1)), earth))
    yard = cls == YARD
    put(yard, yard_c, np.where(y_lawn, 1.0, np.where(y_dry, 0.7, 0.0)), 0.0, np.where(y_lawn, 1.0, 0.0))
    # paved ground: lots of concrete and asphalt, block by block
    lot = np.where((n_lot > 0.5)[..., None], mix(col("concrete"), col("concrete2"), n_mid), mix(col("asphalt"), col("asphalt2"), n_mid))
    lot = lot * (0.94 + 0.12 * n_fine)[..., None]
    put(cls == PAVED, lot, 0.0, 0.0, 0.0, 0.0)
    put(cls == PARKING, mix(col("asphalt"), col("asphalt2"), n_mid) * (0.94 + 0.12 * n_fine)[..., None], 0.0, 0.0, 0.0, 0.0)
    put(cls == RAIL, col("ballast") * (0.9 + 0.2 * n_fine)[..., None], 0.0, 0.0, 0.0)
    # the channel: pale concrete, stained down the walls; a dark thread of water along the bed's middle
    stain = np.clip((slope - 12) / 25, 0, 1) * 0.12 + (n_mid - 0.5) * 0.1
    ch_c = mix(col("concrete"), col("concrete2"), n_big) * (1 - stain)[..., None]
    put(cls == WATER, ch_c, 0.0, 0.0, 0.0, 0.0)
    # the low-flow channel: a thread of water down the bed's deepest line (the river's own line), 4–7 m wide
    wet = (cls == WATER) & (d_river < 2.0 + 1.5 * n_mid) & ~covered
    put(ndi.gaussian_filter(wet.astype(np.float32), 0.8), col("water"))
    # the buildings' pads, and under every road: bare, hard ground (the plants keep off both)
    put(building, col("pad") * (0.95 + 0.1 * n_fine)[..., None], 0.0, 0.0, 0.0, 0.0)
    road_near = ndi.binary_dilation(covered, iterations=1)
    put(road_near & (alpha > 0.5), mix(col("earth2"), col("asphalt2"), 0.5), 0.0, 0.0, 0.0)
    verge = ndi.gaussian_filter(road_near.astype(np.float32), 1.2) * (cls == HILL)
    c = mix(c, earth, np.clip(verge * 1.5, 0, 0.8))
    dens *= np.clip(1 - verge * 2.0, 0, 1)

    c *= (0.95 + 0.1 * n_fine)[..., None]
    s = np.clip(c, 0, 1)
    s = np.where(s <= 0.0031308, s * 12.92, 1.055 * np.power(s, 1 / 2.4) - 0.055)
    rgba = np.concatenate([s * 255 + 0.5, (alpha * 255)[..., None]], -1)
    OUT_T.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba.clip(0, 255).astype(np.uint8), "RGBA").save(OUT_T / "albedo.png")
    tall = np.clip(tall, 0, 1) * (cls == HILL)
    veg = np.stack([np.clip(dens, 0, 1), tall, lawn_v, np.ones_like(dens)], -1)
    Image.fromarray((veg * 255 + 0.5).clip(0, 255).astype(np.uint8), "RGBA").save(OUT_T / "veg.png")
    OUT_D.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_D / "cover.npz", cls=cls, building=building, covered=covered, slope=slope.astype(np.float16),
                        dens=(dens * 255).astype(np.uint8), bare=(bare_k * 255).astype(np.uint8))
    names = ["yard", "paved", "lawn", "pitch", "hill", "channel", "sand", "parking", "rail"]
    share = {n: round(float((cls == k).mean()) * 100, 1) for k, n in enumerate(names)}
    print(f"paint: {W} x {H}; % of the map: {share}; buildings {building.mean() * 100:.1f} %, roads {covered.mean() * 100:.1f} %")


if __name__ == "__main__":
    main()
