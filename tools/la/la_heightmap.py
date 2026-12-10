#!/usr/bin/env python3
"""THE LA MAP'S BARE EARTH: the 1 m lidar DEM (tools/la/fetch_dem.py) cut to the box.

USGS's 1 m DEM is already BARE EARTH: the lidar's ground returns only, buildings and bridge decks taken out
(the ground under a deck interpolated), the river's water flattened. Earth fills under freeway ramps and the
channel's sloped concrete walls are ground, so they stay. Nothing else is done to it here; the roads grade it
(tools/la/la_roads.py).

Out: data/la/heightmap/la_terrain_u16.png  uint16, (metres + offset) * 100, row 0 = north
     data/la/heightmap/la_dem_apron.npy     float32 metres, the box + 200 m all round (the horizon maps'
                                             and the far ring's look beyond the edge)
     data/la/heightmap/la_meta.json         as Los Santos' ls_meta.json (the shared tools read it)

    python3 tools/la/la_heightmap.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo  # noqa: E402

OFFSET = 0.0          # (heights here are 80–250 m above sea level: no offset needed)


def main() -> None:
    a = json.loads((geo.RAW / "dem_apron.json").read_text())
    tmp = geo.RAW / "dem_apron.bin"
    subprocess.run(["gdal_translate", "-q", "-of", "ENVI", str(geo.RAW / "dem_apron.tif"), str(tmp)], check=True)
    d = np.fromfile(tmp, np.float32).reshape(a["height"], a["width"])
    for f in (tmp, tmp.with_suffix(".hdr"), Path(str(tmp) + ".aux.xml")):
        f.unlink(missing_ok=True)
    bad = d < -100
    if bad.any():
        from scipy import ndimage as ndi
        _, (ri, ci) = ndi.distance_transform_edt(bad, return_indices=True)
        d = d[ri, ci]
        print(f"filled {int(bad.sum())} empty samples from their neighbours")
    A = a["apron"]
    h = d[A:A + geo.HEIGHT, A:A + geo.WIDTH]
    out = geo.DATA / "heightmap"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "la_dem_apron.npy", d.astype(np.float32))
    Image.fromarray(np.round((h + OFFSET) * 100).clip(0, 65535).astype(np.uint16)).save(out / "la_terrain_u16.png")
    m = geo.meta()
    m.update({
        "source": "USGS 3DEP 1 m lidar DEM (bare earth, public domain); " + ", ".join(a["tiles"]),
        "row0": "north", "apron_m": A,
        "terrain": {"file": "la_terrain_u16.png", "bare_file": "la_terrain_u16.png",
                    "encoding": "uint16, (metres + offset) * 100", "offset_m": OFFSET,
                    "min_m": round(float(h.min()), 2), "max_m": round(float(h.max()), 2),
                    "what": "bare earth (lidar ground returns): buildings and bridge decks removed"},
    })
    (out / "la_meta.json").write_text(json.dumps(m, indent=2) + "\n")
    print(f"la terrain {geo.WIDTH} x {geo.HEIGHT}, {h.min():.1f} .. {h.max():.1f} m")


if __name__ == "__main__":
    main()
