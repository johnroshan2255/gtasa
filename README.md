# Los Santos terrain

The ground of GTA San Andreas' first city, Los Santos, as a PlayCanvas terrain with its road
network and a full day–night cycle: a physical sky, the sun, the moon with its phases, stars
turning about the pole, fog over the far land. No buildings, water, trees or grass.

```sh
npm install
npm run dev          # http://localhost:5400
npm run dev:lan      # the same, open to the network: http://<this Mac's Wi-Fi IP>:5400 on a phone
```

Controls —
desktop: drag to look · WASD / arrows move · Q E (or C / space) down / up · shift ×5 · wheel sets speed · F3 stats;
touch (phones, tablets; `?touch=1` anywhere): the joystick bottom-left moves (analogue), a finger
anywhere else looks, hold ▲ / ▼ to rise / sink, the speed button cycles walk · run · drive · fly.
The time bar and ❚❚ / 1× / 60× / 600× / 3600× set the hour and the clock's speed. The HUD moves to
the top on touch screens; the layout keeps clear of notches (safe areas), no pinch-zoom.

## The look

The target: **SA's real Los Santos map (terrain and roads exactly where the game has them) in a
different style**, the bright, painted look of the images in `docs/reference/style/` (the
Grove Street cul-de-sac by the concrete river channel, the freeway and downtown behind: clear blue
sky, green lawns among yellow-green dry grass, a light haze). The current palette: golden
dry grass with olive, pale and burnt-orange patches (`paint_albedo.py`), pale concrete wherever the
city cut into the ground (the river channel, sunken ramps: the albedo's alpha), light blue-grey
asphalt, pale warm sidewalks and concrete decks. `finish()` in `src/shaders.ts` adds a warm white
balance, a soft grade with violet shadows and cream highlights, and `smog()`, a peach-cream haze
toward the horizon shared by the sky and the land's air. Trees, grass and buildings are not in it yet.

## Windows

- Python: a venv on Blender's bundled Python. Create it with
  `"C:/Program Files/Blender Foundation/Blender 5.2/5.2/python/bin/python.exe" -m venv --system-site-packages .venv`,
  then `.venv/Scripts/python.exe -m pip install pillow scipy`. Run the tools with `.venv/Scripts/python.exe tools/….py`.
- The Blender bake picks Metal, OptiX, CUDA, HIP or oneAPI, whichever the machine has (OptiX: ~20 s).
- Screenshots: `node tools/shots.mjs <outdir> <hour> ref grove channel stack …` (places in SA coordinates,
  `PUPPETEER=<folder where puppeteer-core is installed>`).

## Checks

`tools/build_roads.py` prints its counts: grade separations, junctions hulled because their kerb
corners crossed, deck ends closed in the air, sidewalk rows dropped over another road, and columns
placed or dropped. It also writes `data/roads/report.json` (SA x, y, z of the raised and hulled
junctions). `node tools/shots.mjs <dir> <hour> 1500,-2320,40,0,-25` shoots any SA place inline
(x, y, height above ground, yaw, pitch).

## What's where

| path | what |
|---|---|
| `data/heightmap/ls_raw_u16.png` | Los Santos and the land round it, cut from MapAndreas' `SAfull.hmap` (highest collision surface, roofs included). uint16, metres × 100, 3500 × 2700 at 1 m, row 0 = north. SA world x −500…3000, y −3000…−300: the game's own "Los Santos" zone (x 44…2997, y −2892…−768) with SA's real land north to the river, west into Flint County, and east and south to SA's own edge (the sea). The last 450 m fade into the haze, and roads stop 40 m inside the edge. |
| `data/heightmap/ls_terrain_u16.png` | the bare-earth terrain: buildings, bridges, freeway decks and piers removed, a seabed added. uint16, (metres + 64) × 100. |
| `data/heightmap/ls_removed.png` | what the bare-earth step took out (white), for checking. |
| `data/roads/ls_roads.json` | road / path-node segments (from SA's `NODES*.DAT`) with each one's kind and **traffic level** (node flags bits 4–5). |
| `data/heightmap/ls_ground_u16.png` | the bare earth **graded under every road** (level across, an even climb) and carved under the asphalt — what the game draws. |
| `public/roads/` | the paved roads' geometry: `roads.bin` (90 tiles of 256 m) + `roads.json`. |
| `public/terrain/dirt.png` | the dirt field: distance to the nearest dirt road / trail (R) and its half width (G). |
| `public/terrain/` | what the game loads: `height.bin`, `albedo.png`, `surface.png` (Blender bake), `horizon_a/b.png`, `terrain.json`. |
| `tools/` | the pipeline (below) |
| `src/` | the game: `terrain.ts` (CDLOD), `sky.ts` + `atmosphere.worker.ts` (the sky), `celestial.ts` (sun, moon, stars), `shaders.ts`, `detail.ts`, `flycam.ts`, `main.ts` |

## The pipeline — `sh tools/build_all.sh [SAfull.hmap] [nodes.json]`

1. `extract_heightmap.py` — crop Los Santos out of `SAfull.hmap`
   ([philip1337/samp-plugin-mapandreas](https://github.com/philip1337/samp-plugin-mapandreas), `heightmaps/`).
2. `roads_from_nodes.py` — road segments from the node viewer's `data/nodes.json`
   ([itsneufox/neufox-node-viewer](https://github.com/itsneufox/neufox-node-viewer)).
3. `prepare_terrain.py` — **bare earth**. Shape alone can't tell a roof from a hill (the hills have
   as many sheer drops as the city), but connectivity can: the ground grows from points on the
   141 m lower envelope to every 1 m neighbour within a 1.2 m step, so it climbs hillsides but
   never a wall. Raised road decks are cut first (a drop of > 3 m on both sides of a road node).
   Everything not reached is refilled by a coarse-to-fine Laplace fill. A second pass removes
   narrow walled leftovers reached up a ramp (embankments, parking decks). The sea floor gets a
   seabed. The highest bare ground is 132 m (the raw data's 329 m was a downtown tower).
4. `paint_albedo.py` — natural ground colour by height, slope and noise.
5. `horizon_maps.py` — for every 2 m texel, how high the land rises toward 8 compass directions
   (marched to 1.6 km).
6. `blender_bake.py` — **Blender hand-bake** (Cycles on the GPU): builds the full 1 m mesh
   (6.3 M quads) and bakes object-space normals and sky occlusion (AO, 80 m) into `surface.png`.
   `--save-blend` keeps the scene to open and tweak by hand.
7. `pack_height.py` — `height.bin` + `terrain.json`.

(`build_roads.py` runs between 3 and 4 — see below.)

## The roads — `tools/build_roads.py`

From SA's vehicle path nodes and pedestrian paths:

- **Paved** (most of the network): chains between junctions, smoothed (centripetal Catmull-Rom).
  A chain with a parallel partner 6–26 m away is one carriageway of a divided road (SA lays one
  node line per direction): 2 lanes (3 on a freeway), a sidewalk outside, half a raised median
  inside. Otherwise it's a two-way street: 4 lanes, a double yellow, sidewalks on both sides.
  The cross-section is real 3D: asphalt, a 15 cm kerb face, the slab. Each junction is one
  polygon, ear-clipped, with **rounded kerb corners** (~7 m) and corner sidewalks; city
  junctions get zebra crossings and stop lines (right-hand traffic). Points are kept where the
  road turns or its height bends, so the ground never shows between vertices.
- **Dirt roads** (SA's low-traffic lanes up in the hills — Verdant Bluffs' switchbacks, the Las
  Colinas hill lanes, Glen Park) and **trails** (footpaths over open hill country, ≥ 10 m from
  any road). These are overhill's tracks: not geometry, but a distance field the terrain shader
  paints. You get pale LA dust with ragged verges, two wheel ruts and a grassy crown, bedded
  stones and clods.
- The ground under **every** road is **graded** along a smoothed height profile (level across, cut
  into a hillside or built up over a hollow, blended back over a 6 m bank), then carved 12 cm under
  the asphalt.

The shaders (`src/shaders.ts`) share one light (the sun and moon with horizon shadows, the
sky, the bounce) and one air (haze + fog). Near the camera the surfaces are **3D**: parallax
occlusion mapping with self-shadowing. That covers the asphalt's aggregate, cracks and raised
paint, the sidewalk slabs' joints, and the dirt's ruts and stones (within ~40–45 m). Further out
they're bump-lit, and far away they're plain colour. The textures are procedural
(`grit.ts`, made at boot).

**Fog**: from 500 m the land fades into the sky's own horizon colour in that direction, gone by
2.4 km. Below the horizon the sky is that same colour, so the map's edge never shows. Nothing
past 2.4 km is drawn: terrain nodes and road tiles are culled, and the camera's far plane is there.

## How it renders

- **Sky** (`atmosphere.worker.ts`): single scattering through Rayleigh air, Mie haze (×2.2 for
  LA smog) and ozone, lit by the sun and by the moon. There's also a multiple-scattering
  approximation that keeps the Earth's shadow at dusk deep blue rather than black. It's
  ray-marched in a Web Worker into a 128 × 72 sky-view table (more rows near the horizon). The
  table is scaled to its brightest value, because half floats can't hold night's 1e-8 radiance.
  The sky dome, the terrain's haze and its ambient light all read that one table.
- **Sun, moon, stars** (`celestial.ts`): local solar time at 34° N from the June solstice. The moon
  starts waxing gibbous and goes round its phases (29.5 days). The stars and a faint Milky Way turn
  about the celestial pole by sidereal time. The moon is a lit sphere, so its phase and the
  terminator are correct, and it has maria and earthshine.
- **Terrain light**: the baked normals; the sun and the moon each shadowed by the horizon maps
  (a soft edge, any hour, no shadow-map pass); sky light × baked AO; light bounced off the land;
  height fog (scale height 600 m) coloured from the sky table; close-up grain fading out by 400 m.
- **Exposure**: automatic, on what the land reflects, held down by the sky's brightness at dusk
  and capped at night. Night shifts toward blue (the Purkinje shift). ACES tone map.

## Culling and optimization — checked against PlayCanvas' docs and overhill

From the PlayCanvas manual (optimization guidelines, multi-draw, instancing, indirect drawing,
shadows, device pixel ratio, texture compression) and overhill (`docs/ARCHITECTURE.md`,
`docs/PERF.md`, `src/oth/Terrain.ts`):

| technique | here |
|---|---|
| Few draw calls (PlayCanvas: 100–200 on low-end phones) | **The whole map is one instanced draw** (CDLOD, as overhill's terrain); the sky is one triangle. |
| Frustum culling | **Per quadtree node** against the six planes, boxes from a min/max height pyramid; a culled node skips its subtree. The mesh instance's own box cull is off (`cull = false`), as PlayCanvas advises when it can't win. |
| LOD | **CDLOD** with per-vertex geomorphing over 3 levels (no pops, no cracks); 3D distance, so flying high coarsens everything. 1 m cells within 160 m, doubling each range. |
| Overdraw / early-z | **Nodes drawn nearest first** (overhill's sort) so hidden ground fails the depth test; the **sky drawn after** the terrain on the far plane with `LESSEQUAL`: only open pixels shade it. |
| Shader LOD by distance (overhill PERF phase 2) | Close-up grain is a branch the far field skips. |
| No garbage in hot paths (PlayCanvas guideline, overhill) | Selection, sort and upload reuse typed arrays; nothing is allocated a frame. |
| Shadows (PlayCanvas: shadow casting is expensive) | **No shadow-map passes**: baked horizon maps (overhill's terrain shadow is a horizon march too). |
| Dynamic lights | None: the sun and the moon are shader uniforms. |
| Back-face culling | On. |
| Device pixel ratio (PlayCanvas `maxPixelRatio`) | Capped at 1.5. |
| Shader count | Two shaders in total. |
| Heavy work off the main thread | The atmosphere in a Web Worker; newest request wins, one in flight. |
| PlayCanvas release build in dev (overhill) | `vite.config.ts` aliases the release build (`PCDEBUG=1` for the debug one). |
| Texture mipmaps + anisotropy | Mipmaps on all; anisotropy 8. |
| Road tiles | 90 meshes of 256 m: PlayCanvas' frustum cull by box; tiles past the fog hidden; the rest drawn **nearest first, before the terrain** (manual draw order) — the ground under the roads fails early-z. |
| Fog culling | Terrain nodes and road tiles past the fog's end (2.4 km) skipped; far plane 3 km. |
| Shader LOD (roads, dirt) | Parallax only within ~40 m (and only where a pixel is < 4–6 cm of ground), bump to ~150 m, colour beyond. |
| Phones | Pixel ratio capped at 1.25 on touch screens (1.5 on desktop). |
| **Not used** — batching | Nothing to batch: one terrain draw, 90 road tiles. |
| **Not used** — multi-draw / indirect (WebGPU) | Instancing already gives one draw. Indirect GPU culling would only pay with many objects. |
| **Not used** — occlusion culling (overhill's hills horizon) | Los Santos is a flat basin with low hills. Ridges hide little, and early-z already drops what they hide. Worth adding with trees or buildings. |
| **Not yet** — texture compression (Basis / KTX2) | ~12 MB of PNG + 12.5 MB of heights to download; VRAM ~110 MB. KTX2 would cut both — the next step for phones. |

Measured (Apple M4, Chrome, WebGL2 on Metal, uncapped, 1920 × 1080, time at 600×):
~350–380 fps (median 2.2 ms a frame) with ~120 nodes on screen.

## Sources and rights

The heights come from Rockstar's GTA San Andreas, via the SA-MP community's MapAndreas
heightmap. The road nodes come from the game's `NODES*.DAT`, via the neufox node viewer (its code
is AGPL-3.0; only its extracted data was used). This is fine for your own tools and study; don't
redistribute it as your own map.
