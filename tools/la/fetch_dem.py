#!/usr/bin/env python3
"""FETCH the box's bare-earth heights: USGS 3DEP 1 m lidar DEM (public domain), the tiles found through
The National Map's API, read straight off the cloud by GDAL (/vsicurl/: only the box's window travels),
warped onto the map's grid (UTM 11N, 1 m, sample centres on whole metres) with a 200 m apron round it
for the horizon maps and the grading's look-around.

Out: data/la/raw/dem_apron.tif (float32 metres, NAVD88), data/la/raw/dem_apron.json (its grid)

Needs GDAL's command-line tools (gdalwarp).

    python3 tools/la/fetch_dem.py
"""
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geo  # noqa: E402

APRON = 200
API = ("https://tnmaccess.nationalmap.gov/api/v1/products?datasets=Digital%20Elevation%20Model%20(DEM)%201%20meter"
       "&bbox={w},{s},{e},{n}&outputFormat=JSON&max=50")


def main() -> None:
    s, w, n, e = geo.bbox_lonlat(APRON + 50)
    r = subprocess.run(["curl", "-sS", "--fail", "--max-time", "120", "-A", "terrain-build-tool/1.0",
                        API.format(w=w, s=s, e=e, n=n)], capture_output=True, check=True)
    items = json.loads(r.stdout)["items"]
    # the newest survey per tile (the 2025 B23 project over the 2016 one)
    best = {}
    for it in items:
        key = re.search(r"x\d+y\d+", it["title"]).group(0)
        if key not in best or it.get("publicationDate", "") > best[key].get("publicationDate", ""):
            best[key] = it
    urls = ["/vsicurl/" + it["downloadURL"] for it in best.values()]
    print("tiles:", *[u.rsplit("/", 1)[1] for u in urls], sep="\n  ")
    out = geo.RAW / "dem_apron.tif"
    x0, x1 = geo.W_E - 0.5 - APRON, geo.W_E + geo.WIDTH - 0.5 + APRON
    y1, y0 = geo.N_N + 0.5 + APRON, geo.N_N - geo.HEIGHT + 0.5 - APRON
    subprocess.run(["gdalwarp", "-overwrite", "-t_srs", f"EPSG:{geo.EPSG}", "-te", str(x0), str(y0), str(x1), str(y1),
                    "-tr", "1", "1", "-r", "bilinear", "-ot", "Float32", "-dstnodata", "-9999",
                    "-co", "COMPRESS=DEFLATE", "-co", "TILED=YES",
                    "--config", "GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR", "--config", "CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif",
                    *urls, str(out)], check=True)
    (geo.RAW / "dem_apron.json").write_text(json.dumps({
        "apron": APRON, "width": geo.WIDTH + 2 * APRON, "height": geo.HEIGHT + 2 * APRON,
        "tiles": [it["title"] for it in best.values()], "source": "USGS 3DEP 1 m DEM (public domain)",
    }, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
