# Plan: a new map from real Los Angeles, with the sandbox's look

Status (2026-12-10): a plan, nothing built yet.

## 1. Why

The current map is GTA San Andreas' Los Santos: its ground is cut from the game's collision heightmap
(`extract_heightmap.py`, MapAndreas' `SAfull.hmap`) and its roads come from the game's path nodes
(`roads_from_nodes.py`). The new look (the sandbox's colours, grass, trees, palms and the overhill-style
close-up relief) goes on a map built from **real Los Angeles** instead: public elevation data and
OpenStreetMap. It keeps the feel of the reference (`docs/reference/style/grove_cul_de_sac.png`: a concrete
river channel, freeways on decks, small stucco houses, downtown towers behind) and owes nothing to the game.

The SA map and its tools stay in the repository untouched until the new map replaces it (milestone 6).
The roads already built for it (`build_roads.py`, `public/roads/`) are not edited: the new map gets its own
road tools.

## 2. The area

The same size as today's grid, **3.5 × 2.7 km at 1 m**, so the engine's limits, LOD ranges and memory
stay as measured. The box (WGS84, projected to UTM 11N metres):

| | |
|---|---|
| west, east | −118.2560°, −118.2180° (≈ 3.5 km) |
| south, north | 34.0600°, 34.0843° (≈ 2.7 km) |
| what's in it | the **LA River's concrete channel** (Frogtown, Cypress Park, Lincoln Heights), the **Elysian Park hills** and Chavez Ravine, the **I‑5 / SR‑110 / SR‑2 interchanges** on decks, rail yards, small-lot houses on both banks, downtown's towers just south of the edge |

Milestone 0 renders the OSM roads and the DEM's hillshade over this box first, so the box can be moved
before anything is built on it.

## 3. The data

| what | source | licence |
|---|---|---|
| bare-earth heights | USGS 3DEP **1 m lidar DEM** (LA County is covered); fallback the 1/3″ (~10 m) seamless DEM | public domain |
| roads, rail, waterways, land use, parks, trees, building footprints | **OpenStreetMap** (Overpass API for the box, or the Geofabrik SoCal extract) | ODbL: "© OpenStreetMap contributors" shown in the HUD and README |
| building heights (optional) | LA County LARIAC building outlines with heights | public |

Raw downloads go under `data/la/raw/` (git-ignored); every derived file is rebuilt by the tools.

## 4. The pipeline (new tools in `tools/la/`, same outputs as today)

| step | tool | out |
|---|---|---|
| fetch | `fetch_dem.py`, `fetch_osm.py` | `data/la/raw/*.tif`, `data/la/raw/osm.json` |
| heights | `la_heightmap.py`: mosaic, reproject to UTM 11N, resample to 1 m, crop | `data/la/heightmap/la_terrain_u16.png`, `la_meta.json` |
| roads | `la_roads.py`: OSM ways → chains with class, lanes, width, one-way, `bridge` / `tunnel` / `layer` | `data/la/roads/la_roads.json` |
| road geometry | `la_build_roads.py` (its own builder, written for OSM's tags, borrowing `build_roads.py`'s junction and grading methods by copy) | graded ground, `public/la/roads/*` |
| paint | `la_paint.py`: land use → the sandbox palette (residential lawns, park meadow, dry scrub on the hills, bare pads in yards, concrete channel) | `public/la/terrain/albedo.png` |
| light | `horizon_maps.py`, `blender_bake.py`, `pack_height.py`, pointed at `data/la/` by an argument | `public/la/terrain/*` |
| plants | `la_plant.py`: grass from land use; OSM `natural=tree` points; street palms along residential streets; oaks and scrub on the hills | `public/la/terrain/veg.png`, `public/la/veg/*` |
| buildings | `la_buildings.py` (milestone 5) | `public/la/buildings/*` |

`tools/la/build_all.sh` runs them in order.

## 5. The look: one source

`src/sandbox/` is where the look is worked out and stays the reference. The new map's client is
`la.html` + `src/la/`, starting as a copy of the sandbox's terrain, grass, plants, leaves, noise and
shaders (the colour law in `finish()` is fitted in linear terms; the gradient-noise textures; the warped
lookups; `groundRelief`). Once both agree, the shared parts move to one module both import.

## 6. Milestones

**M0: does the look hold up on a full-size real map?** (the first thing built)
DEM and OSM for the box, terrain at 1 m, the land-use paint, the sandbox's terrain shader, grass and
plants, the roads as flat painted ribbons on the ground (no decks yet). Checked with `sandbox_shots.mjs`-style
screenshots measured against the reference, the same as the sandbox:
- no visible repetition from 10 m to 500 m (the autocorrelation check: no off-centre peak over 0.15);
- near grass within ~10 % of the reference's rgb(103, 113, 33); the river channel concrete pale and even;
- the relief reads 3D up close at noon and late afternoon, and far pixels skip it;
- the GPU frame time measured with `tools/perf.mjs` against the SA map's (the same grid size).

**M1: terrain proper.** Bare earth from the lidar (buildings already removed in the DEM; bridge decks
masked out by OSM `bridge=yes`), the channel's walls and bed as concrete (A = 0 in the albedo), the
horizon maps and the Blender bake.

**M2: roads.** Cross-sections from OSM (lanes × 3.5 m or `width`, sidewalks on `residential` / `tertiary`
and up, kerbs, medians on dual carriageways). Grade separation from `bridge` / `layer`: decks at
`layer × 6.5 m` over the ground, eased to the ground at each end, columns and barriers. Junction plates
and grading as in PLAN_roads.md. `tools/check_roads.py`'s checks ported to the new roads.

**M3: road, concrete and kerb shaders** in the overhill relief style: asphalt aggregate and patches,
hairline cracks, lane paint worn at the edges; concrete with joints, trowel marks and stains; every lookup
warped, the relief near-only.

**M4: vegetation.** Grass by land use, street palms, yard trees and hedges along the lots, hill scrub,
kept off roads and footprints.

**M5: buildings.** Footprints extruded to height (OSM `height` / `building:levels`, LARIAC, or 1–2 storeys
for houses): stucco walls, tile or shingle roofs, fences and driveways from the lot lines. Instanced by
kind, LOD by distance.

**M6: the switch.** `index.html` loads the LA map; the camera starts on a residential street on the river's
east bank, looking west over the channel to the freeway and downtown. The SA map's files are removed then,
when you say so.

## 7. Risks

- **3DEP coverage at 1 m** for the whole box: if a tile is missing, that part falls back to 10 m,
  upsampled and smoothed (the hills read fine at 10 m; the channel's walls come from OSM, not the DEM).
- **OSM bridge and layer tags** decide every grade separation; missing tags show up as roads crossing at
  one level, which `check_roads.py`'s crossing check finds and lists to fix by hand.
- **Size:** 9.45 M samples, the same as today; the plants' count rises with the residential lots, so the
  plant tiles get the same distance culling as the sandbox's.
