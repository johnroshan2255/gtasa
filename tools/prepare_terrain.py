#!/usr/bin/env python3
"""Bare-earth Los Santos terrain from the raw surface (no buildings, bridges or water).

The MapAndreas heights are the HIGHEST collision surface: roofs, bridges, freeway decks
and the ground all in one. Shape alone can't tell a roof from a hill (both have sheer
drops), but CONNECTIVITY can: the ground is one surface you can walk over in small
steps, a roof is cut off from it by walls.

  1. seeds: points on the local lower envelope (a 141 m grey opening) - surely ground;
  2. raised freeway decks are cut out (road path nodes with a drop of more than 3 m on
     both sides), so the ground can't climb their ramps onto them;
  3. the ground grows from the seeds to every neighbour within MAX_STEP metres
     (a graph of 1 m steps, connected components) - over curbs and up hillsides,
     never up a wall;
  4. everything not reached (roofs, decks, bridges, piers) is refilled from the ground
     around it by membrane interpolation; then narrow raised leftovers that stand beside a
     wall (embankments and parking decks reached up a ramp) go the same way;
  5. the sea floor (height 0 in the data) gets a seabed sloping away from the shore,
     and small collision holes are filled.

Out: data/heightmap/ls_terrain_u16.png  uint16, (metres + 64) * 100, row 0 = north
     data/heightmap/ls_removed.png      what was taken out (white), for checking
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
HM = ROOT / "data/heightmap"
OFFSET = 64.0
WATER_MIN_PX = 500     # zero-height regions this big are sea / dock basins, smaller are holes
ENVELOPE = 141         # metres: the lower envelope's window (wider than any LS building)
SEED_TOL = 0.75        # metres above the envelope that still counts as surely ground
MAX_STEP = 1.2         # metres between 1 m neighbours the ground can step (~50 degrees)
DECK_RISE = 3.0        # a road this far above the ground on both sides is a deck / bridge
DECK_W = {0: 16, 1: 24, 2: 12}   # metres cut either side of a deck's centre line, by kind
WALL_STEP = 2.5        # metres between 1 m neighbours: a man-made wall, not a hillside


def membrane_fill(h: np.ndarray, hole: np.ndarray, iters: int = 120) -> np.ndarray:
    """Fill `hole` from its rim by Laplace interpolation (a soap film over the gap), solved
    coarse to fine: a 1/32 grid first, each finer level starting from the coarser answer."""
    k = np.array([[0, .25, 0], [.25, 0, .25], [0, .25, 0]], np.float32)

    def solve(hh, hl, guess, n):
        out = np.where(hl, guess, hh)
        for _ in range(n):
            out = np.where(hl, ndi.convolve(out, k, mode="nearest"), hh)
        return out

    levels = [(h.astype(np.float32), hole)]
    while min(levels[-1][0].shape) > 64:
        hh, hl = levels[-1]
        H2, W2 = hh.shape[0] // 2 * 2, hh.shape[1] // 2 * 2
        known = (~hl[:H2, :W2]).reshape(H2 // 2, 2, W2 // 2, 2)
        vals = np.where(hl, 0, hh)[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2)
        cnt = known.sum((1, 3))
        levels.append((vals.sum((1, 3)) / np.maximum(cnt, 1), cnt == 0))
    guess = None
    for hh, hl in reversed(levels):
        if guess is None:
            guess = np.full(hh.shape, float(hh[~hl].mean()) if (~hl).any() else 0.0, np.float32)
        else:
            up = np.repeat(np.repeat(guess, 2, 0), 2, 1)
            g = np.empty(hh.shape, np.float32)
            g[:up.shape[0], :up.shape[1]] = up[:hh.shape[0], :hh.shape[1]]
            g[up.shape[0]:, :] = g[up.shape[0] - 1:up.shape[0], :]
            g[:, up.shape[1]:] = g[:, up.shape[1] - 1:up.shape[1]]
            guess = g
        guess = solve(hh, hl, guess, iters)
    return guess


def ground_components(h: np.ndarray, blocked: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    H, W = h.shape
    idx = np.arange(H * W).reshape(H, W)
    rows, cols = [], []
    for a, b, ha, hb, ba, bb in (
        (idx[:, :-1], idx[:, 1:], h[:, :-1], h[:, 1:], blocked[:, :-1], blocked[:, 1:]),
        (idx[:-1, :], idx[1:, :], h[:-1, :], h[1:, :], blocked[:-1, :], blocked[1:, :]),
    ):
        ok = (np.abs(ha - hb) <= MAX_STEP) & ~ba & ~bb
        rows.append(a[ok]); cols.append(b[ok])
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(r.size, np.int8), (r, c)), shape=(H * W, H * W))
    n, lab = connected_components(g, directed=False)
    lab = lab.reshape(H, W)
    # a component is ground if a fair share of it is seed (a roof has none, or a sliver)
    seed_n = np.bincount(lab[seeds], minlength=n)
    size = np.bincount(lab.ravel(), minlength=n)
    is_ground = (seed_n >= 50) | ((seed_n > 0) & (seed_n >= 0.2 * size))
    return is_ground[lab] & ~blocked


def main() -> None:
    meta = json.loads((HM / "ls_meta.json").read_text())
    raw = np.asarray(Image.open(HM / "ls_raw_u16.png")).astype(np.float32) / 100.0
    H, W = raw.shape

    zero = raw <= 0.01
    lab, n = ndi.label(zero)
    size = ndi.sum(zero, lab, np.arange(1, n + 1))
    is_sea = np.zeros(n + 1, bool)
    is_sea[1:] = size >= WATER_MIN_PX
    sea, hole = is_sea[lab], zero & ~is_sea[lab]

    h = np.minimum(raw, ndi.grey_opening(raw, size=(5, 5)))     # poles, palms, signs
    h = np.where(sea, 0.0, h)
    env = ndi.grey_opening(h, size=(ENVELOPE, ENVELOPE))

    # raised decks from the path nodes
    deck = Image.new("L", (W, H), 0)
    roads = ROOT / "data/roads/ls_roads.json"
    n_deck = 0
    if roads.exists():
        d = ImageDraw.Draw(deck)
        x0, y1 = meta["world_x_west"], meta["world_y_north"]
        for xa, ya, za, xb, yb, zb, kind, *_ in json.loads(roads.read_text())["seg"]:
            if kind == 3:
                continue
            pa, pb = (xa - x0, y1 - ya), (xb - x0, y1 - yb)
            L = float(np.hypot(pb[0] - pa[0], pb[1] - pa[1]))
            if L < 1e-3:
                continue
            nx, ny = -(pb[1] - pa[1]) / L, (pb[0] - pa[0]) / L      # the road's side direction
            off = DECK_W[kind] / 2 + 10                             # look past the deck's edge
            def drop(px, py, z):
                lo = []
                for s_ in (1, -1):
                    qx, qy = int(round(px + s_ * nx * off)), int(round(py + s_ * ny * off))
                    if not (0 <= qx < W and 0 <= qy < H):
                        return False
                    lo.append(z - h[qy, qx])
                return min(lo) > DECK_RISE                          # a drop on BOTH sides
            if drop(pa[0], pa[1], za) and drop(pb[0], pb[1], zb):
                d.line([pa, pb], fill=255, width=DECK_W[kind])
                n_deck += 1
    deck = np.asarray(deck) > 0

    blocked = hole | deck
    seeds = ((h - env) < SEED_TOL) & ~blocked & ~sea
    ground = ground_components(h, blocked, seeds) | sea
    removed = ndi.binary_dilation(~ground, iterations=2) & ~sea   # take the walls' feet too
    print(f"decks cut: {n_deck} segments | removed {removed[~sea].mean():.1%} of land")

    bare = membrane_fill(np.where(removed, 0, h), removed)

    # second pass: narrow walled leftovers the growth reached up a ramp (freeway embankments,
    # parking decks): raised over a 61 m lower envelope AND beside a wall (a >2.5 m step
    # between 1 m neighbours). Smooth natural ridges have no walls by them and are kept.
    for _ in range(2):
        jump = np.zeros_like(bare)
        for axis in (0, 1):
            for s_ in (1, -1):
                jump = np.maximum(jump, np.abs(bare - np.roll(bare, s_, axis=axis)))
        walls = ndi.binary_dilation(jump > WALL_STEP, iterations=25)
        extra = ((bare - ndi.grey_opening(bare, size=(61, 61))) > 3.0) & walls & ~sea
        extra = ndi.binary_dilation(extra, iterations=2) & ~sea
        print(f"  walled leftovers removed: {extra[~sea].mean():.1%} of land")
        removed |= extra
        # small specks of kept ground inside a removed area would pin the fill into a cone
        kept_lab, nk = ndi.label(~removed & ~sea)
        ksize = np.bincount(kept_lab.ravel(), minlength=nk + 1)
        removed |= (ksize[kept_lab] < 2000) & (kept_lab > 0)
        bare = membrane_fill(np.where(removed, 0, h), removed)
    # seabed: 0.12 m down per metre from shore, at most 40 m
    dist = ndi.distance_transform_edt(sea)
    bed = ndi.gaussian_filter(-np.minimum(dist * 0.12, 40.0) - 0.6, 12)
    bare = np.where(sea, np.minimum(bed, -0.6 - dist * 0.02), bare)
    # leftover pins (roof scraps at a fill's rim): pull anything well above its 9 m
    # neighbourhood's median back down to it, twice
    for _ in range(2):
        med = ndi.median_filter(bare, size=9)
        bare = np.where(bare - med > 1.5, med, bare)
    bare = ndi.gaussian_filter(bare, 0.8)     # soften 1 m stair-steps and fill seams

    Image.fromarray(np.round((bare + OFFSET) * 100).clip(0, 65535).astype(np.uint16)) \
        .save(HM / "ls_terrain_u16.png")
    Image.fromarray((removed * 255).astype(np.uint8)).save(HM / "ls_removed.png")
    meta.pop("masks", None)
    meta["terrain"] = {"file": "ls_terrain_u16.png", "encoding": "uint16, (metres + 64) * 100",
                       "offset_m": OFFSET, "min_m": round(float(bare.min()), 2),
                       "max_m": round(float(bare.max()), 2),
                       "what": "bare earth: buildings, bridges, decks and piers removed; seabed added"}
    (HM / "ls_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"terrain {bare.min():.1f} .. {bare.max():.1f} m")


if __name__ == "__main__":
    main()
