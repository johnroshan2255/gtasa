"""THE BOX'S OSM DATA (data/la/raw/osm.json, tools/la/fetch_osm.py) in the game's world coordinates.

  load()            -> Osm: .ways {id: Way}, .nodes {id: (x, z)}, .node_tags {id: tags}
  Way               .id, .refs (node ids), .tags, .xz (n x 2 world metres: x east, z south), .closed
  Osm.areas(pred)   closed ways and multipolygon relations whose tags pass pred, as outer / inner rings
"""
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo  # noqa: E402


@dataclass
class Way:
    id: str
    refs: list
    tags: dict
    xz: np.ndarray

    @property
    def closed(self) -> bool:
        return len(self.refs) > 3 and self.refs[0] == self.refs[-1]


class Osm:
    def __init__(self, raw: dict):
        ids = list(raw["nodes"].keys())
        ll = np.array([raw["nodes"][i][:2] for i in ids], float)
        x, z = geo.lonlat_to_world(ll[:, 0], ll[:, 1])
        self.nodes = {i: (float(a), float(b)) for i, a, b in zip(ids, x, z)}
        self.node_tags = {i: v[2] for i, v in raw["nodes"].items() if len(v) > 2}
        self.ways = {}
        for wid, (refs, tags) in raw["ways"].items():
            if all(r in self.nodes for r in refs) and len(refs) >= 2:
                self.ways[wid] = Way(wid, refs, tags, np.array([self.nodes[r] for r in refs]))
        self.relations = raw["relations"]

    def areas(self, pred):
        """[(tags, [outer rings], [inner rings])] for closed ways and multipolygons passing pred(tags)"""
        out = []
        for w in self.ways.values():
            if w.closed and pred(w.tags):
                out.append((w.tags, [w.xz], []))
        for rid, (members, tags) in self.relations.items():
            if tags.get("type") != "multipolygon" or not pred(tags):
                continue
            outer = [self.ways[m[1]] for m in members if m[0] == "way" and m[2] in ("outer", "") and m[1] in self.ways]
            inner = [self.ways[m[1]] for m in members if m[0] == "way" and m[2] == "inner" and m[1] in self.ways]
            out.append((tags, stitch(outer), stitch(inner)))
        return out


def stitch(ways):
    """join open ways end to end into closed rings (a multipolygon's pieces)"""
    segs = [list(w.refs) for w in ways]
    coords = {}
    for w in ways:
        for r, p in zip(w.refs, w.xz):
            coords[r] = p
    rings = []
    while segs:
        cur = segs.pop(0)
        changed = True
        while cur[0] != cur[-1] and changed:
            changed = False
            for i, s in enumerate(segs):
                if s[0] == cur[-1]:
                    cur += s[1:]
                elif s[-1] == cur[-1]:
                    cur += s[::-1][1:]
                elif s[-1] == cur[0]:
                    cur = s[:-1] + cur
                elif s[0] == cur[0]:
                    cur = s[::-1][:-1] + cur
                else:
                    continue
                segs.pop(i)
                changed = True
                break
        if len(cur) >= 4:
            rings.append(np.array([coords[r] for r in cur]))
    return rings


def load() -> Osm:
    return Osm(json.loads((geo.RAW / "osm.json").read_text()))


def raster_polys(polys, value=1.0, shape=None, out=None):
    """rasterise [(outer rings, inner rings)] onto the map grid (1 m) -> float32 mask"""
    from PIL import Image, ImageDraw
    H, W = shape or (geo.HEIGHT, geo.WIDTH)
    im = Image.new("F", (W, H), 0.0)
    dr = ImageDraw.Draw(im)
    for outer, inner in polys:
        for r in outer:
            c, rr = geo.world_to_grid(r[:, 0], r[:, 1])
            dr.polygon(list(zip(c, rr)), fill=float(value))
        for r in inner:
            c, rr = geo.world_to_grid(r[:, 0], r[:, 1])
            dr.polygon(list(zip(c, rr)), fill=0.0)
    m = np.asarray(im, np.float32)
    return m if out is None else np.maximum(out, m)
