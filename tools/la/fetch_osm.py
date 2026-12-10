#!/usr/bin/env python3
"""FETCH the box's OpenStreetMap data (© OpenStreetMap contributors, ODbL) from the main OSM API's /map
call, in tiles (each well under its 50 000-node limit), once: every tile is cached in data/la/raw/osm_tiles/.
Merged into data/la/raw/osm.json:

  {"nodes": {id: [lon, lat, {tags}?]}, "ways": {id: [[node ids], {tags}]},
   "relations": {id: [[[type, ref, role], ...], {tags}]}}

The /map call returns every way with a node in the tile, complete (all its nodes), so ways crossing tile
edges arrive whole; the merge keeps one of each.

    python3 tools/la/fetch_osm.py
"""
import json
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import geo  # noqa: E402

PAD = 350.0                   # metres round the box: roads and plots that reach in from outside
TILE_DEG = 0.008
API = "https://api.openstreetmap.org/api/0.6/map?bbox={w:.6f},{s:.6f},{e:.6f},{n:.6f}"


def fetch(w, s, e, n, out):
    if out.exists() and out.stat().st_size > 100:
        return out.read_bytes()
    for attempt in range(5):
        r = subprocess.run(["curl", "-sS", "--fail", "--max-time", "300", "-A", "terrain-build-tool/1.0",
                            "-o", str(out), API.format(w=w, s=s, e=e, n=n)], capture_output=True)
        if r.returncode == 0:
            return out.read_bytes()
        print("  retry:", r.stderr.decode()[:200])
        time.sleep(5 + 10 * attempt)
    raise RuntimeError(f"failed {out.name}")


def main() -> None:
    s, w, n, e = geo.bbox_lonlat(PAD)
    tiles = geo.RAW / "osm_tiles"
    tiles.mkdir(parents=True, exist_ok=True)
    nodes, ways, rels = {}, {}, {}
    los = np.arange(w, e, TILE_DEG)
    las = np.arange(s, n, TILE_DEG)
    k = 0
    for la in las:
        for lo in los:
            k += 1
            t = (lo, la, min(lo + TILE_DEG, e), min(la + TILE_DEG, n))
            out = tiles / f"t_{lo:.4f}_{la:.4f}.osm"
            raw = fetch(*t, out)
            root = ET.fromstring(raw)
            for el in root:
                tags = {c.get("k"): c.get("v") for c in el if c.tag == "tag"}
                if el.tag == "node":
                    v = [float(el.get("lon")), float(el.get("lat"))]
                    if tags:
                        v.append(tags)
                    nodes[el.get("id")] = v
                elif el.tag == "way":
                    ways[el.get("id")] = [[c.get("ref") for c in el if c.tag == "nd"], tags]
                elif el.tag == "relation":
                    rels[el.get("id")] = [[[c.get("type"), c.get("ref"), c.get("role")] for c in el if c.tag == "member"], tags]
            print(f"tile {k}/{len(los) * len(las)}: {len(nodes)} nodes, {len(ways)} ways, {len(rels)} relations")
    (geo.RAW / "osm.json").write_text(json.dumps({"nodes": nodes, "ways": ways, "relations": rels}))
    print(f"osm: {len(nodes)} nodes, {len(ways)} ways, {len(rels)} relations")


if __name__ == "__main__":
    main()
