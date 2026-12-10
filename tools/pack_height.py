#!/usr/bin/env python3
"""Write the game's height grid and terrain description.

Out: public/terrain/height.bin    uint16 little endian, row 0 = north, metres = v / 100 - offset
     public/terrain/terrain.json  sizes, offset, height range, where the grid sits in SA
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
# (TERRAIN_HM / TERRAIN_OUT / TERRAIN_META: another map's folders — tools/la/build_all.sh; unset: Los Santos')
HM = Path(os.environ.get("TERRAIN_HM", ROOT / "data/heightmap"))
OUT = Path(os.environ.get("TERRAIN_OUT", ROOT / "public/terrain"))
META = os.environ.get("TERRAIN_META", "ls_meta.json")


def main() -> None:
    meta = json.loads((HM / META).read_text())
    t = meta["terrain"]
    hb = np.asarray(Image.open(HM / t["file"])).astype("<u2")
    OUT.mkdir(parents=True, exist_ok=True)
    hb.tofile(OUT / "height.bin")
    (OUT / "terrain.json").write_text(json.dumps({
        "width": int(hb.shape[1]), "height": int(hb.shape[0]), "metres_per_sample": 1.0,
        "offset_m": t["offset_m"], "min_m": t["min_m"], "max_m": t["max_m"],
        "sa_world_x_west": meta.get("world_x_west", 0), "sa_world_y_north": meta.get("world_y_north", 0),
        "horizon": {"step_m": 2, "lo_deg": -10.0, "hi_deg": 60.0,
                    "a": "N NE E SE", "b": "S SW W NW"},
        "surface": "R normal east, G normal north (n*0.5+0.5), B ambient occlusion",
    }, indent=2) + "\n")
    print("height.bin", hb.shape[1], "x", hb.shape[0])


if __name__ == "__main__":
    main()
