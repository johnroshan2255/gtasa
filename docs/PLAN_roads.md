# Plan: roads at their real heights — bridges, overpasses, interchanges

Status (2026-12-09, later): **Phase A built** in `tools/build_roads.py`. Every road follows SA's node z;
off the ground it is a deck (concrete barriers, an underside, columns with hammerhead caps slid clear of
the roads below) or, under 5.5 m of clearance, walled fill. Grading and carving happen only where a road
lies on the ground. Junctions on decks are level, carriageways pair only at the same height, and small
closed loops (Grove Street's cul-de-sac) are paved over. Measured: 10.8 km off the ground, 163 columns
placed, 60 dropped (no clear ground). TUNNELS: where SA's node z is more than 5 m under the bare
earth (the roads under the airport terminal, freeway tunnels) the road is underground: nothing is drawn
or graded there, a portal (headwall over a dark opening) stands where it goes under, and short steep
drops into a tunnel are hidden whole (no crater). Tunnel arms are no part of a surface junction. Small
sunken pits no road descends into (lost courtyards, light wells) are filled level. GRADING: the
ground is graded to the roads (a road's full width held at its height, lowest wins where they
overlap); fills under CLEAR are earth embankments (bank 1 : 1.5, painted as earth), cuttings get
steep concrete-painted faces; every surface (road quads in ~2 m pieces, junction triangles, corner
quads) carves at its own height, never one height for a sloped polygon. Junction plates are a
membrane relaxed inside a ring that holds the roads' heights; a junction is on the ground unless
most of its roads are decks, and the ground is built up under grounded plates. CHECKER:
`tools/check_roads.py` reports, per 40 m cell, poke-through, wall gaps, spikes and clashing
surfaces (writes data/roads/check.json). Still to do: Phase B cross-sections, and the Blender
structures in PLAN_overpasses.md.
Earlier status: a plan, nothing built yet (2026-12-09). The structures' build plan (Python decides,
**Blender makes** the decks, piers and walls, the game draws them) is in
**[PLAN_overpasses.md](PLAN_overpasses.md)**. Follows the first road build
(`tools/build_roads.py`, commit 68e5ac8), which laid every road on the ground.

## 1. What's wrong now

The user, looking at the first build: *"lot of roads and paths are clashed and clustered and collide
together … lot of the roads are on bridges like in Los Santos."*

Every road was laid **on the bare ground**: the bare-earth step removed the decks, and the road
builder put each road on that ground (`Ground.r`) and **threw away SA's node heights**. Los Santos
has a lot of elevated road: freeways, stacked interchanges, ramps, overpasses over city streets,
bridges over the river channel and the railway. Flattened, they:

- **cut through each other**: roads that pass over or under each other meet in one plane;
  asphalt, kerbs and sidewalks interpenetrate and flicker;
- **fight over the ground**: each road grades the ground to its own profile, so where a freeway
  crosses a street both level the same spot, leaving steps and ground through the asphalt;
- **cluster at interchanges**: ramps running beside a freeway are taken for its other
  carriageway (the "partner 6–26 m away" rule), given medians and sidewalks, and joined into
  junction polygons they never touch in SA.

## 2. What the data says (measured 2026-12-09)

From `data/roads/ls_roads.json` (SA path nodes), the bare earth and the raw heightmap
(`ls_raw_u16.png`, MapAndreas' highest surface, decks included):

| | |
|---|---|
| **SA node z on ground-level roads** | within **0.04 m** of the bare ground (median): node z *is* the road surface |
| vehicle road in the map | 89 km (6 335 segments) |
| **elevated > 3 m above the bare ground** | **8.5 km (10 %)**: 29 % of the freeways (2.1 of 7.2 km), 8 % of other roads (6.4 km: ramps, overpasses, bridges) |
| how high | p90 **29.6 m**, max **37.6 m** above the ground (the stacked interchange's top level) |
| node z vs the raw heightmap on elevated roads | agree within 1.5 m for **94 %**: the decks are in the heightmap too, a second source to check against |
| **segment pairs crossing in plan with no shared node** | **140**, of which **139** are more than 4 m apart in height: **grade separations**, every one flattened into a collision now |
| near-duplicate parallel lane lines (same level, 0.5–4.5 m apart) | only **6**: duplicates are not the main problem |
| **deck widths visible in the raw heightmap** | under **432** elevated segments: median **20.5 m** (p10 13.5, p90 36: twin decks merged). The decks are sized from these |
| **the river channel** | kept by the bare earth: two reaches in the east, 372 × 108 m and 298 × 42 m, 5.5–8.4 m deep. Its bridges come out of the structure rule |

So the information is all there, and reliable: **use node z.**

## 3. The plan, in order

### Phase A: roads at SA's heights (fixes most of what's seen)

1. **Profile from node z.** Each chain's height is its nodes' z, resampled to 1 m (Catmull-Rom),
   smoothed lightly along the road (σ ≈ 4 m) and limited to a realistic grade (≤ 7 % on
   freeways, ≤ 12 % on streets) and vertical curve. On ground-level roads use
   `max(node z, ground)` near the ground so a road never dives under it.
2. **Classify every 1 m of every chain** by its height above the bare ground, with hysteresis
   so it doesn't flicker:
   - `< 0.8 m`: **at grade**, as now (graded ground, carved under the asphalt);
   - `0.8–5 m`: **embankment**: the ground built up under the road, with retaining walls where
     the bank would run into something (see §4.5);
   - `> 5 m` (or anywhere it passes over another road or a gap): **structure**, a bridge deck
     on piers (§4).
3. **Grade separation.** Two chains crossing in plan with no shared node and more than 4 m
   apart never get a junction and never grade the ground against each other. The lower one
   behaves as at grade; the upper one is forced to *structure* across the crossing, ±25 m.
4. **Junctions only where roads meet.** A junction polygon only at a shared node with all arms at
   the same height (±0.5 m). Elevated junctions (ramp splits, merges) are built as **gores**
   (one deck widening and splitting, §4.4), not ground polygons.
5. **Grading only under at-grade and embankment roads.** Nothing levels or carves the ground
   under a deck; the ground below stays as the bare earth has it.

### Phase B: the right cross-section for each road

1. **Ramps are ramps.** A chain is a ramp if it links a freeway (highway flag) to a street,
   or to another freeway at a different level, or if it is one-way, short and climbing. It gets
   1 lane (2 if long), a 1.2 m shoulder, barriers, and never a sidewalk or a median.
2. **Freeway carriageways** pair only with a partner that has **the same highway flag, the
   same direction and the same height (±1.5 m)**; ramps are never partners. Freeway: 3–4 lanes +
   shoulders + a concrete median barrier (when the partner runs alongside) or an outer
   barrier (when it's on its own deck).
3. **Duplicate lane lines** (the 6 pairs): merged into one wider road.
4. **Parking / emergency lanes** that run inside another road's footprint are dropped.

### Phase C: the overlap check (the harness that says it's done)

`tools/check_roads.py`, run after every build:

- **every pair of road pieces** (ribbon segments, junctions, decks, piers) tested for overlap in plan
  **at the same level** (vertical gap < 4.5 m clearance). Each overlap is listed with its place
  and kinds, with the count printed (the build's pass mark: **0**);
- **clearances**: under every deck over a road, ≥ 5.0 m; over a footpath, ≥ 2.7 m;
- **piers**: none standing on a carriageway or in a junction (§4.3);
- **heights**: decks vs the raw heightmap's surface (the 94 % agreement), with outliers listed;
- **pictures**: a top-down map coloured by level and with every conflict ringed, and
  headless-Chrome shots of a fixed list of places (§6).

## 4. The overpasses: how to build them properly

(The build itself, step by step with Blender: [PLAN_overpasses.md](PLAN_overpasses.md).)

Some of these structures are **30–38 m tall, higher than most of the buildings that stood
round them**. A freeway stack at that height is a landmark seen from across the basin, so it
has to read as real engineering: deep girders, massive columns, shadows on the city below.
These are **our own structures**, designed from how real ones are built, not copies of the
game's models.

### 4.1 The deck

- **Cross-section swept along the road's spline** (the same curve and profile as the road):
  - the **road slab**: the asphalt surface (the existing road shader: markings, parallax up close);
  - **parapets**: a concrete jersey barrier 0.85 m high either side (a slanted "F-shape" face
    toward the road, plain outside, a coping on top), with a drip groove under the outer edge;
  - the **girder** under it, its **depth from the span**: ≈ span / 18 (a 36 m span → 2.0 m deep).
    A box girder (smooth, sloped webs, soffit flat) on freeways and stacks; on short city
    overpasses, a slab on rows of I-girders (their lines visible from below).
  - the **deck overhangs** the girder by ~1.5 m each side, so its edge throws a sharp shadow line.
- **Superelevation**: on curves the deck banks (up to 6 %), rotating the whole section about its
  centre line, the way real ramps lean.
- **Expansion joints** across the deck every few spans (a steel strip in the asphalt, a gap in
  the parapet), the deck's surface broken into a pour per span.

### 4.2 The supports, chosen by height and by what's underneath

| situation | support |
|---|---|
| deck ≤ 12 m, open ground below | **single round column** (Ø 1.2–1.8 m), a flared **hammerhead cap** under the girder |
| deck 12–40 m (the stacks) | **tall column** whose size grows with height (Ø 2.0 m at 20 m → 2.8 m at 38 m, or a 2.4 × 3.6 m rounded rectangle), a hammerhead cap; seen from below they read as the forest of columns a stack is |
| a road below where the column would land | a **straddle bent**: two columns either side of the road below, a deep **cap beam** spanning across it, the deck sitting on the beam |
| several decks above one another | **stacked bents**: a lower deck's cap beam, the column carrying on through to the upper deck, or a **C-bent** (outrigger) reaching round a lower deck |
| a wide freeway (both carriageways on one deck) | a **multi-column bent**: 2–3 columns on one long cap |
| the river channel | a longer span (girder deeper), the piers on its banks, never in the bed |

**Spacing**: 30–40 m along the deck (24 m on tight curves), shifted to clear what lies below.
Every pier stands on a **footing** (a short wider plinth at the ground, partly sunk).

### 4.3 Placing the piers: the hard part

For each deck, walk its length proposing a pier every ~35 m. At each proposal:

1. Find what's underneath (at-grade road footprints, junctions, lower decks, their clearance
   envelopes).
2. If it's clear, place a column. If not, slide it along the deck (±8 m) to a clear spot.
   If none, use a straddle bent spanning the obstruction, or a C-bent round a lower deck.
3. Spans may not exceed ~45 m. If no support fits, the girder deepens over that span (a real
   design would too).
4. The ends: an **abutment** where the deck meets an embankment or a hillside (a concrete wall
   with wing walls).

### 4.4 Ramps splitting and merging in the air (gores)

Where a ramp leaves a freeway deck, the deck **widens** over ~60–100 m, then splits into two
decks along the gore. That's one cross-section swept with a growing width, then two, the
painted chevrons in the gore's tip. The supports under the widening use multi-column bents.

### 4.5 Embankments and walls (the low parts: 0.8–5 m)

Approaches don't start as bridges. The ground is **built up** under the road (the grading
step, now with the road's real profile) with 1 : 2 side slopes. Where a slope would run onto
another road or past the road's corridor, it becomes a **retaining wall**: vertical concrete
panels with a cap, as on LA's freeways. Then the abutment, then the deck.

### 4.6 How it looks

- **Concrete** shader: pale warm grey, board-form or panel joints, water stains running down
  from the drip edges and the parapets' joints, darker grime at the footings. Projected
  **three ways** (triplanar) so nothing stretches on a 38 m column.
- **Underneath is dark.** The soffits and the ground under the decks get less sky; the deck
  edge throws a crisp shadow line.
- **Shadows on the ground**: the decks are the first thing in this world that casts a shadow
  besides the hills, and a stack at 38 m throws long shadows across the city at sunset. The
  plan: no shadow-map pass. Instead, a **deck height texture** (2 m texels: the deck's
  underside height, 0 where none), and both the terrain and road shaders march a few steps
  toward the sun (and moon) through it, like the horizon shadows. The same texture gives the
  **occlusion under the decks** (baked: how much sky each point under a bridge sees).
- **The decks' own undersides** are lit by the light bounced up off the ground (warm on a sunny
  day), not left black.

### 4.7 Cost and culling

- Decks swept into the same 256 m road tiles (frustum- and fog-culled, nearest first);
  columns and caps **instanced** (one draw call per kind of support for the whole map).
- A tall structure shows from far away: the deck's own LOD (far tiles: parapets and girder
  without their small detail; the road surface without parallax, as now).
- The deck shadow march: ~4–6 texture reads a pixel, only where the deck height texture says
  a deck is within reach (a cheap early-out elsewhere).

## 5. Pipeline changes

```
prepare_terrain.py   (bare earth, as now: decks removed from the ground)
build_roads.py       profile from node z → classify (at grade / embankment / structure)
                     → grade-separation pairs → cross-sections → decks, piers (placed), walls
                     → junctions only at grade → graded + carved ground, deck height texture
check_roads.py       overlaps (0), clearances, piers, heights vs the raw heightmap, pictures
paint_albedo.py, horizon_maps.py, blender_bake.py, pack_height.py   (as now)
```

The Blender bake can also bake the **occlusion under the decks** (the deck meshes added to
the bake scene as occluders), so the darkness under a stack is real AO.

## 6. Places to check every time (screenshots)

- the big **freeway stack** north of downtown (the 30–38 m levels);
- the **freeway along the east side** and its ramps;
- a **city street under an overpass** (the clearance, the columns beside the street, the shadow);
- the **river channel**: its concrete walls and bed, and its bridges;
- the freeways and the streets **at night** (the lights' pools);
- a **ramp leaving a deck** (the gore);
- the **flat city grid** (nothing broken by the change);
- the dirt roads (Verdant Bluffs) and the trails (unchanged).

At noon, at sunset (the long shadows of the stack) and at night, from a car's height, from the
sidewalk under a deck, and from the air.

## 7. Decisions (made)

All taken; see [PLAN_overpasses.md §8](PLAN_overpasses.md): SA's positions and heights; deck
widths measured from the raw heightmap (432 segments, median 20.5 m); our own structure designs;
the river channel kept with concrete walls and bed (dry); no railway yet (no track data); LA's
freeway and street lights at night from a baked light texture; no sign gantries or sound walls.

## 8. Order of work

1. Phase A (heights, classification, grade separation) and the Phase C checker's overlap count:
   **the clashes gone**, even before any structure is drawn (decks drawn as plain slabs).
2. §4.1 decks + §4.2/4.3 piers: the overpasses standing.
3. Phase B cross-sections (ramps, freeways, gores §4.4), §4.5 walls and embankments.
4. §4.6 the look: concrete, under-deck darkness, deck shadows; §4.7 the costs measured.
5. The §6 shots, the checker at 0, then hand over.
