#!/usr/bin/env python3
"""Los Santos road + footpath segments from the SA path nodes (NODES0-63.DAT).

Input: data/nodes.json of https://github.com/itsneufox/neufox-node-viewer
       ({"v": [[x, y, z, area, flags, [links]]...], "p": [[x, y, z, area, [links]]...]}).
Output: data/roads/ls_roads.json — {"seg": [[x1, y1, z1, x2, y2, z2, kind, traffic], ...]},
        kind 0 = road, 1 = highway, 2 = emergency-only / parking lane, 3 = footpath;
        traffic = the node flags' bits 4-5 (0 full … 3 low; the larger of the two ends; 0 on footpaths).
Boat lanes are dropped. Each undirected link is kept once.

    python3 tools/roads_from_nodes.py /path/to/neufox/data/nodes.json
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
META = json.loads((ROOT / "data/heightmap/ls_meta.json").read_text())
X0, X1 = META["world_x_west"], META["world_x_east"]
Y0, Y1 = META["world_y_south"], META["world_y_north"]
PAD = -40  # only nodes inside the map, 40 m clear of its edge (no road hangs past the land)

FLAG_BOAT, FLAG_EMERGENCY, FLAG_HIGHWAY, FLAG_PARKING = 1 << 7, 1 << 8, 1 << 13, 1 << 21


def inside(n) -> bool:
    return X0 - PAD <= n[0] <= X1 + PAD and Y0 - PAD <= n[1] <= Y1 + PAD


def main(path: str) -> None:
    data = json.loads(Path(path).read_text())
    seg = []
    for i, n in enumerate(data["v"]):
        flags = n[4]
        if not inside(n) or flags & FLAG_BOAT:
            continue
        kind = 1 if flags & FLAG_HIGHWAY else 2 if flags & (FLAG_EMERGENCY | FLAG_PARKING) else 0
        for j in n[5]:
            m = data["v"][j]
            if j > i or i not in data["v"][j][5]:   # once per pair (or one-way link)
                if not m[4] & FLAG_BOAT:
                    traffic = max((n[4] >> 4) & 3, (m[4] >> 4) & 3)
                    seg.append([n[0], n[1], n[2], m[0], m[1], m[2], kind, traffic])
    for i, n in enumerate(data["p"]):
        if not inside(n):
            continue
        for j in n[4]:
            if j > i or i not in data["p"][j][4]:
                m = data["p"][j]
                seg.append([n[0], n[1], n[2], m[0], m[1], m[2], 3, 0])
    out = ROOT / "data/roads/ls_roads.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": "GTA SA NODES*.DAT via neufox-node-viewer data/nodes.json",
                               "kinds": ["road", "highway", "emergency/parking", "footpath"],
                               "seg": seg}, separators=(",", ":")))
    counts = [sum(1 for s in seg if s[6] == k) for k in range(4)]
    print(f"{len(seg)} segments (road, highway, emergency/parking, footpath) = {counts}")


if __name__ == "__main__":
    main(sys.argv[1])
