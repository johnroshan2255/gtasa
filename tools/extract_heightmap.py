#!/usr/bin/env python3
"""Cut Los Santos (the first city) out of MapAndreas' SAfull.hmap.

SAfull.hmap: 6000x6000 little-endian uint16, row 0 = world y +3000, col 0 = world x -3000,
value / 100 = height in metres (highest collision surface: ground, roofs and bridges).
Source: https://github.com/philip1337/samp-plugin-mapandreas (heightmaps/SAfull.hmap)

Writes data/heightmap/ls_raw_u16.png (metres * 100) and ls_meta.json.

    python3 tools/extract_heightmap.py /path/to/SAfull.hmap
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# The game's own "Los Santos" city zone (world units = metres).
LS_X0, LS_X1 = 44, 2997      # west .. east
LS_Y0, LS_Y1 = -2892, -768   # south .. north

OUT = Path(__file__).resolve().parent.parent / "data" / "heightmap"


def main(hmap_path: str) -> None:
    raw = np.fromfile(hmap_path, dtype="<u2")
    if raw.size != 6000 * 6000:
        sys.exit(f"{hmap_path}: expected 6000x6000 uint16, got {raw.size} values")
    hm = raw.reshape(6000, 6000)
    rows = slice(3000 - LS_Y1, 3000 - LS_Y0)   # north edge first
    cols = slice(LS_X0 + 3000, LS_X1 + 3000)
    ls = hm[rows, cols]
    OUT.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ls).save(OUT / "ls_raw_u16.png")
    meta = {
        "source": "MapAndreas SAfull.hmap (highest collision surface)",
        "encoding": "uint16, metres * 100",
        "width": int(ls.shape[1]), "height": int(ls.shape[0]),
        "metres_per_sample": 1.0,
        "world_x_west": LS_X0, "world_x_east": LS_X1,
        "world_y_north": LS_Y1, "world_y_south": LS_Y0,
        "row0": "north", "min_m": float(ls.min()) / 100, "max_m": float(ls.max()) / 100,
    }
    (OUT / "ls_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
