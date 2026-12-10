"""THE LA MAP'S PLACE ON EARTH, shared by every tools/la/ step.

The map is a 3.5 x 2.7 km box of real Los Angeles at 1 m, in UTM zone 11N metres (NAD83, EPSG:26911:
the frame USGS's 1 m lidar DEM tiles are in; OSM's WGS84 lat/lon are taken as NAD83, under a metre apart
here). Grid row 0 = north, column 0 = west, a sample per metre, sample centres on whole metres.

Game world (as the SA map's): x east, z south, the box's centre at the origin.

The projection is the Krueger series (as in pyproj's tmerc), good to well under a millimetre this close
to the zone's meridian: no geo libraries needed. Rasters go through GDAL's command-line tools.
"""
import json
import math
import time
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/la/raw"
DATA = ROOT / "data/la"
PUB = ROOT / "public/la"

# THE BOX (UTM 11N metres): the LA River's concrete channel through Lincoln Heights and Cypress Park,
# the Elysian Park hills and Chavez Ravine to the west, the I-5 / SR-110 / SR-2 decks, small-lot houses
# on both banks, downtown's towers just off the south-west corner.
W_E, N_N = 384600.0, 3772500.0          # the north-west corner (the first sample's centre)
WIDTH, HEIGHT = 3500, 2700               # samples (m): east, south
EPSG = 26911

A_WGS, F_WGS = 6378137.0, 1 / 298.257222101   # GRS80 (NAD83)
K0, LON0, FE = 0.9996, -117.0, 500000.0


def _tm_consts():
    n = F_WGS / (2 - F_WGS)
    A = A_WGS / (1 + n) * (1 + n * n / 4 + n ** 4 / 64)
    al = [n / 2 - 2 * n * n / 3 + 5 * n ** 3 / 16, 13 * n * n / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240]
    be = [n / 2 - 2 * n * n / 3 + 37 * n ** 3 / 96, n * n / 48 + n ** 3 / 15, 17 * n ** 3 / 480]
    de = [2 * n - 2 * n * n / 3 - 2 * n ** 3, 7 * n * n / 3 - 8 * n ** 3 / 5, 56 * n ** 3 / 15]
    return n, A, al, be, de


def lonlat_to_utm(lon, lat):
    """lon, lat (degrees, arrays) -> easting, northing (UTM 11N metres)"""
    n, A, al, _, _ = _tm_consts()
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    dl = lon - math.radians(LON0)
    k = 2 * math.sqrt(n) / (1 + n)
    t = np.sinh(np.arctanh(np.sin(lat)) - k * np.arctanh(k * np.sin(lat)))
    xi, eta = np.arctan2(t, np.cos(dl)), np.arctanh(np.sin(dl) / np.sqrt(1 + t * t))
    E = eta.copy()
    N = xi.copy()
    for j in range(3):
        E += al[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta)
        N += al[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta)
    return FE + K0 * A * E, K0 * A * N


def utm_to_lonlat(e, nn):
    """easting, northing -> lon, lat (degrees)"""
    n, A, _, be, de = _tm_consts()
    xi = np.asarray(nn, float) / (K0 * A)
    eta = (np.asarray(e, float) - FE) / (K0 * A)
    x, y = xi.copy(), eta.copy()
    for j in range(3):
        x -= be[j] * np.sin(2 * (j + 1) * xi) * np.cosh(2 * (j + 1) * eta)
        y -= be[j] * np.cos(2 * (j + 1) * xi) * np.sinh(2 * (j + 1) * eta)
    chi = np.arcsin(np.sin(x) / np.cosh(y))
    lat = chi.copy()
    for j in range(3):
        lat += de[j] * np.sin(2 * (j + 1) * chi)
    lon = math.radians(LON0) + np.arctan2(np.sinh(y), np.cos(x))
    return np.degrees(lon), np.degrees(lat)


def utm_to_world(e, nn):
    """UTM -> the game's world x (east), z (south), the box's centre the origin"""
    x = np.asarray(e, float) - W_E - (WIDTH - 1) / 2
    z = N_N - np.asarray(nn, float) - (HEIGHT - 1) / 2
    return x, z


def world_to_grid(x, z):
    """world x, z -> grid column, row (float)"""
    return np.asarray(x, float) + (WIDTH - 1) / 2, np.asarray(z, float) + (HEIGHT - 1) / 2


def lonlat_to_world(lon, lat):
    return utm_to_world(*lonlat_to_utm(lon, lat))


def bbox_lonlat(pad=0.0):
    """the box (+ pad metres round it) as south, west, north, east degrees"""
    es = [W_E - 0.5 - pad, W_E + WIDTH - 0.5 + pad]
    ns = [N_N + 0.5 + pad, N_N - HEIGHT + 0.5 - pad]
    lo, la = utm_to_lonlat(np.array([es[0], es[1], es[0], es[1]]), np.array([ns[0], ns[0], ns[1], ns[1]]))
    return float(la.min()), float(lo.min()), float(la.max()), float(lo.max())


def overpass(query: str, out: Path) -> dict:
    """run an Overpass query once (cached in out). Through curl: it carries its own certificates on every
    system, where some Pythons have none."""
    if out.exists():
        return json.loads(out.read_text())
    urls = ["https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    last = None
    for attempt in range(6):
        r = subprocess.run(["curl", "-sS", "--fail", "--max-time", "400", "-A", "terrain-build-tool/1.0",
                            "--data-urlencode", "data@-", "-o", str(tmp), urls[attempt % len(urls)]],
                           input=query.encode(), capture_output=True)
        if r.returncode == 0:
            try:
                d = json.loads(tmp.read_text())
                tmp.replace(out)
                return d
            except ValueError as e:
                last = e
        else:
            last = r.stderr.decode()[:300]
        time.sleep(10 + 10 * attempt)    # (busy servers: wait and try the other)
    raise RuntimeError(f"overpass failed: {last}")


def meta() -> dict:
    return {
        "width": WIDTH, "height": HEIGHT, "metres_per_sample": 1.0,
        "utm_zone": "11N", "epsg": EPSG, "utm_west_e": W_E, "utm_north_n": N_N,
        "bbox_lonlat_swne": bbox_lonlat(),
    }


if __name__ == "__main__":
    # self-test: a round trip, and a known point (Los Angeles City Hall ~ 34.05349, -118.24284)
    e, nn = lonlat_to_utm(-118.24284, 34.05349)
    lo, la = utm_to_lonlat(e, nn)
    print(f"city hall utm {float(e):.2f} {float(nn):.2f}; back {float(lo):.7f} {float(la):.7f}")
    print("box (s, w, n, e):", bbox_lonlat())
