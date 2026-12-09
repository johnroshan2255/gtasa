"""CHECK THE ROADS against the ground the game draws — every road, every junction, the whole map.

    .venv/Scripts/python.exe tools/check_roads.py [--top 30]

Reads public/roads/roads.bin (+ .json) and data/heightmap/ls_ground_u16.png (the ground after the carve)
and finds, in 40 m cells (SA coordinates, for tools/shots.mjs):

  poke    the ground comes up through a road, junction or sidewalk surface
  gap     the ground falls away beside a road (0.5–5 m) and no wall goes down to it: a hanging edge
  spike   a road surface triangle steeper than 30° or longer than 80 m (a fold, a stray triangle)
  steep   a junction plate tilted over ~18 %, or a road over 30 % (a tent where streets meet on a hill)
  clash   two road surfaces over each other 0.1–2.5 m apart (one sticks through the other)

Writes data/roads/check.json (every cell, worst first) and prints a summary. 0 everywhere = clean.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parent.parent
HM, OUT = ROOT / "data/heightmap", ROOT / "public/roads"
SURF = (0, 1, 3, 4)            # road, junction, sidewalk, median: what you drive / walk on
CELL = 40


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    meta = json.loads((HM / "ls_meta.json").read_text())
    t = meta["terrain"]
    g = np.asarray(Image.open(HM / t["file"])).astype(np.float32) / 100 - t["offset_m"]
    H, W = g.shape
    x0, z0 = -(W - 1) / 2, -(H - 1) / 2
    J = json.loads((OUT / "roads.json").read_text())
    blob = (OUT / "roads.bin").read_bytes()
    S = J["stride"]
    Vs, Is, base = [], [], 0
    for tl in J["tiles"]:
        v = np.frombuffer(blob, np.float32, tl["vCount"] * S, tl["vOffset"]).reshape(-1, S)
        i = np.frombuffer(blob, np.uint32, tl["iCount"], tl["iOffset"]).reshape(-1, 3)
        Vs.append(v); Is.append(i + base); base += len(v)
    V, I = np.vstack(Vs), np.vstack(Is)
    typ = np.round(V[:, 5]).astype(int)

    def ground(x, z):
        return ndi.map_coordinates(g, [np.asarray(z) - z0, np.asarray(x) - x0], order=1, mode="nearest")

    A, B, C = V[I[:, 0], :3], V[I[:, 1], :3], V[I[:, 2], :3]
    nrm = np.cross(B - A, C - A)
    ln = np.linalg.norm(nrm, axis=1) + 1e-12
    ny = np.abs(nrm[:, 1]) / ln
    tt = typ[I[:, 0]]
    surf = np.isin(tt, SURF) & np.isin(typ[I[:, 1]], SURF) & np.isin(typ[I[:, 2]], SURF) & (ny > 0.2)
    wallt = ny < 0.35                                        # walls, kerb faces, skirts, barrier faces

    cells = {}

    def add(kind, x, z, val=1.0):
        cx = np.floor((x - x0 + meta["world_x_west"]) / CELL).astype(int)
        cy = np.floor((meta["world_y_north"] - (z - z0)) / CELL).astype(int)
        for a_, b_, v_ in zip(np.atleast_1d(cx), np.atleast_1d(cy), np.broadcast_to(val, np.shape(np.atleast_1d(cx)))):
            c = cells.setdefault((int(a_), int(b_)), dict(poke=0, gap=0, spike=0, clash=0, steep=0, worst=0.0))
            c[kind] += 1
            c["worst"] = max(c["worst"], float(v_))

    # every surface triangle sampled densely (~2 points per m²): heights per 1 m texel
    T = I[surf]
    a3, b3, c3 = V[T[:, 0], :3], V[T[:, 1], :3], V[T[:, 2], :3]
    area = 0.5 * np.linalg.norm(np.cross(b3 - a3, c3 - a3), axis=1)
    nsub = np.clip(np.ceil(np.sqrt(area * 2.0)), 1, 200).astype(int)
    # which road each triangle belongs to (a ribbon's length and width; junction plates and fills: 0)
    cid = np.round(V[T[:, 0], 8] * 10) + np.round(V[T[:, 0], 6] * 100) * 1e6
    pts, pid = [], []
    for n in np.unique(nsub):
        k = nsub == n
        u, v = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
        m = (u + v) <= n
        u, v = (u[m] + 1 / 3) / (n + 1), (v[m] + 1 / 3) / (n + 1)
        P = a3[k, None, :] + (b3 - a3)[k, None, :] * u[None, :, None] + (c3 - a3)[k, None, :] * v[None, :, None]
        pts.append(P.reshape(-1, 3)); pid.append(np.repeat(cid[k], P.shape[1]))
    P, pid = np.vstack(pts), np.concatenate(pid)
    # POKE: the ground over a road surface
    d = ground(P[:, 0], P[:, 2]) - P[:, 1]
    bad = d > 0.05
    add("poke", P[bad, 0], P[bad, 2], d[bad])

    # SPIKE: steep or huge surface triangles
    edge = np.maximum.reduce([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)])
    tarea = 0.5 * ln
    sp = surf & (((ny < 0.866) & (tarea > 1.0)) | (edge > 80))     # (a sliver at a hairpin's inside apex: not seen)
    np.save(ROOT / "data/roads/check_pts.npy", np.vstack([P[(ground(P[:, 0], P[:, 2]) - P[:, 1]) > 0.05]]))
    cen = (A + B + C) / 3
    add("spike", cen[sp, 0], cen[sp, 2], 1.0)
    # STEEP: a junction plate tilted more than ~18 % (a tent where streets meet on a hill), or a road
    # steeper than 30 %
    jt = typ[I[:, 0]]
    st_ = surf & (tarea > 0.5) & (((jt == 1) & (ny < 0.984)) | ((jt == 0) & (ny < 0.958)))
    add("steep", cen[st_, 0], cen[st_, 2], 1.0)

    # the lowest and highest road surface over each texel
    cc = np.clip(np.round(P[:, 0] - x0).astype(int), 0, W - 1)
    rr = np.clip(np.round(P[:, 2] - z0).astype(int), 0, H - 1)
    flat = rr * W + cc
    lo = np.full(H * W, 1e4, np.float32); np.minimum.at(lo, flat, P[:, 1])
    hi = np.full(H * W, -1e4, np.float32); np.maximum.at(hi, flat, P[:, 1])
    lo, hi = lo.reshape(H, W), hi.reshape(H, W)
    on = lo < 1e3
    # CLASH: two surfaces over the same texel 0.3–2.5 m apart (one pokes through the other; a kerb
    # is 0.15, a junction plate sits 0.05 over its road ends)
    # (one height per road per texel: a steep road spans more than 0.3 m within one texel by itself)
    key = flat.astype(np.int64) * 0 + flat
    pairs, inv = np.unique(np.stack([key, pid.astype(np.int64)], 1), axis=0, return_inverse=True)
    inv = inv.ravel()
    my = np.bincount(inv, weights=P[:, 1]) / np.bincount(inv)
    plo = np.full(H * W, 1e4, np.float32); np.minimum.at(plo, pairs[:, 0], my)
    phi = np.full(H * W, -1e4, np.float32); np.maximum.at(phi, pairs[:, 0], my)
    dy = (phi - plo).reshape(H, W)
    dy = np.where(on, dy, 0)
    rr, cc = np.nonzero((dy > 0.3) & (dy < 2.5))
    add("clash", cc + x0, rr + z0, dy[rr, cc])
    # GAP: the foot of a wall (a road's edge face, a kerb back, a fill wall) left hanging over the ground
    # (0.3–3.5 m: a deck on columns stands higher, on purpose)
    WT = I[wallt]
    ys3 = V[WT, 1]
    k = np.argmin(ys3, axis=1)
    foot = WT[np.arange(len(WT)), k]
    foot = np.unique(foot)
    d = V[foot, 1] - ground(V[foot, 0], V[foot, 2])
    # (a kerb face stands on its road: a foot with a road surface beside it at its own height is no gap)
    lo3, hi3 = ndi.grey_erosion(lo, size=3), ndi.grey_dilation(hi, size=3)
    fc = np.clip(np.round(V[foot, 0] - x0).astype(int), 0, W - 1)
    fr = np.clip(np.round(V[foot, 2] - z0).astype(int), 0, H - 1)
    covered = (lo3[fr, fc] <= V[foot, 1] + 0.4) & (hi3[fr, fc] >= V[foot, 1] - 0.4)
    lim = np.where(typ[foot] == 6, 2.0, 3.5)            # (a deck's side over a slope may stand 2 m+ clear)
    bad = (d > 0.3) & (d < lim) & ~covered
    add("gap", V[foot[bad], 0], V[foot[bad], 2], d[bad])

    keys = ["poke", "gap", "spike", "clash", "steep"]
    tot = {k: sum(c[k] for c in cells.values()) for k in keys}
    ncell = {k: sum(1 for c in cells.values() if c[k] >= (3 if k in ("poke", "clash", "gap", "steep") else 1)) for k in keys}
    rows = sorted(([k[0] * CELL + CELL / 2, k[1] * CELL + CELL / 2, v] for k, v in cells.items()),
                  key=lambda r: -(r[2]["poke"] + r[2]["gap"] + 5 * r[2]["spike"] + r[2]["clash"] + 3 * r[2]["steep"]))
    (ROOT / "data/roads/check.json").write_text(json.dumps(
        [dict(sa=[r[0], r[1]], **r[2]) for r in rows], indent=0))
    print("road check — texels / triangles:", ", ".join(f"{k} {tot[k]}" for k in keys))
    print("cells (40 m) with a problem:   ", ", ".join(f"{k} {ncell[k]}" for k in keys))
    for x, y, c in rows[:a.top]:
        print(f"  SA {x:7.0f} {y:7.0f}  poke {c['poke']:4d} gap {c['gap']:4d} spike {c['spike']:3d} clash {c['clash']:4d} steep {c['steep']:3d}  worst {c['worst']:.1f} m")


if __name__ == "__main__":
    main()
