# Plan: building the overpasses (with Blender)

Status: **a plan, nothing built yet** (2026-12-09). The user: *"we don't need actual buildings yet
but need the actual overpass and all … make a proper plan … you can use Blender to make those."*

This is the build plan for `PLAN_roads.md` §4 (the structures). `PLAN_roads.md` covers why the roads
clash and the road-side work (heights from SA's nodes, at grade / embankment / structure, grade
separation, ramps, the overlap checker). This file covers **how the overpasses get made**: what
Python decides, what Blender builds, what the game loads, and how each step is checked.

Every choice is made (§8). What's to build (measured, `PLAN_roads.md` §2):
- **8.5 km of elevated road**: 2.1 km of freeway, 6.4 km of ramps, overpasses and bridges;
- up to **37.6 m** high (the stacked interchange; p90 29.6 m);
- **139 grade separations** (one road over another).

No buildings. These are **our own structures**, designed the way Los Angeles' freeways are built
(Caltrans practice: cast-in-place concrete box girders on column bents, F-shape barriers,
retaining walls), not copies of the game's models.

---

## 1. Who does what

| step | tool | does |
|---|---|---|
| **decide** | `tools/build_roads.py` (Python) | every road's height from SA's nodes, its class per metre (at grade / embankment / structure), the cross-sections, **where every pier goes** (clear of what's below), the girder depth per span, the abutments; writes `data/structures/structures.json` |
| **make** | `tools/blender_structures.py` (Blender 5.2, headless) | **sweeps** each deck's cross-section along its path (Geometry Nodes: *Curve to Mesh*); builds the **kit** (columns, caps, bents, footings, abutments, joints) with bevels; **bakes** the structures' occlusion; exports GLB tiles + the kit |
| **bake the ground** | `tools/blender_bake.py` (as now) | the terrain's normals and AO, **with the decks in the scene as occluders**: the ground under a deck is dark in the AO |
| **shadow data** | `build_roads.py` | the **deck height texture** (2 m: each deck's underside and top) for the moving sun's shadows |
| **check** | `tools/check_roads.py` + overhill-style mesh checks | overlaps (target 0), clearances, piers off the roads, coplanar faces, inside-out faces, heights against the raw heightmap |
| **draw** | `src/structures.ts` (PlayCanvas) | loads the GLB tiles and the kit; one concrete shader (the shared light, the fog); the kit **instanced**; frustum, fog and distance culling, a far LOD |

**The split:** Python decides *where*; Blender decides *what it looks like*. The asphalt on top
stays in `roads.bin` (its shader has the markings and the near-camera 3D). Blender makes
everything under and beside the road surface, so the two never fight over one surface.

---

## 2. What Python decides (`build_roads.py` → `structures.json`)

### 2.0 Deck widths from the game

For every structure station, the raw heightmap is read across the road: the run of 0.5 m
samples within 1.2 m of the deck's height through the node is the deck's surface. Its width
there (where the heightmap shows it, 432 segments) sets the deck's, floored by the lanes'
width and smoothed (decision 2).

### 2.1 Structure runs

After the road heights and classes (`PLAN_roads.md` Phase A), every stretch classed
**structure** becomes a **run**: a polyline at 1 m with, per point,

- position (x, z), **deck height** (the road surface from SA's node z, smoothed, grade-limited);
- **superelevation** (the bank on curves, ≤ 6 %, from the curvature and the design speed);
- the **widths**: the asphalt's half width either side (lanes + shoulders, + a sidewalk on city
  overpasses), where each **parapet** stands;
- the **girder**: box (freeways, ramps, stacks) or I-girder (short city overpasses), its depth
  from the span (≈ span / 18, 1.2–2.6 m), its bottom width;
- the run's **ends**: an **abutment** (meets an embankment or a hillside) or a **link** (carries on
  into an elevated junction, a gore, or another run).

### 2.2 Elevated junctions and gores

Where a ramp leaves (or joins) a freeway deck, the run **widens** over 60–100 m and **splits** in
two. Python writes the gore as one run whose width grows, then two runs, with a **gore plate**
(the triangle between them, its chevrons painted in `roads.bin`'s asphalt).

### 2.3 Piers: placed in Python, checked against everything below

Along each run, walk its length proposing a pier every ~35 m (24 m on tight curves; never within
6 m of an abutment). For each proposal:

1. **What's underneath**: a raster of everything at lower levels (at-grade road footprints with
   a 1.5 m margin, junctions, lower decks with their own clearance envelopes, footpaths, the
   river channel's walls and bed).
2. **A column fits** (clear disc of the column's radius + 0.5 m): place it.
3. Not clear: **slide** ±8 m along the run in 1 m steps.
4. Still not clear: a **straddle bent**. Two columns, either side of what's below, as close as
   they can stand, with a **cap beam** across (its depth grows with its span: span / 10).
5. Below another deck (stacks): a **C-bent** (outrigger) reaching round the lower deck, or the
   column passing **through a gap** between twin decks.
6. Never a span over 45 m without support. Where no support can stand, the girder **deepens**
   over that span (span / 15) and the run is flagged for a look.

Each pier is written as: kind (column / straddle / C-bent / multi-column), the base points on the
ground (the final graded ground's height), the cap's height and size, the deck's direction.
**Column size grows with height**: Ø 1.2 m at 6 m, 1.8 m at 15 m, 2.4 m at 25 m, 2.8 m at 38 m,
or rounded rectangles (2.4 × 3.6 m) on the tallest. A tall stack is meant to read as massive.

### 2.4 Embankments and retaining walls (0.8–5 m)

Approaches are **retained fill**, as on LA freeways: vertical concrete wall panels either side,
from the parapet down to the bare ground (− 0.5 m), the ground inside raised to the road. No
spreading slopes running onto the streets beside. Python writes the wall lines; Blender sweeps the
wall's section along them.

### 2.5 The deck height texture

A 2 m texture over the map (R/G: each deck's **underside** and **top** height; B: the **local
maximum** top within 250 m, for a quick early-out; A: the **sky occlusion under the decks**). The
terrain and road shaders march toward the sun through it (shadows) and read A (darkness
underneath) (§5.2).

---

## 3. What Blender makes (`tools/blender_structures.py`)

Run headless like the terrain bake:
`blender -b --factory-startup -P tools/blender_structures.py -- [--preview] [--save-blend]`.
It follows overhill's `assetkit.py` conventions: bmesh primitives with bevels, **every closed
piece wound outward**, **coplanar faces held apart**, materials baked into one atlas, a far LOD by
decimation, preview renders, GLB export.

### 3.1 The deck sweeps (Geometry Nodes)

Each run becomes a **curve** (its 1 m points as a poly spline, each point's **tilt** = the
superelevation). A Geometry Nodes tree:

1. **Resample by length** (every 2 m on curves, 6 m on straights) → **Curve to Mesh** with the
   **profile curve**. The profile is the deck's cross-section, drawn once in Blender per type:
   - **F-shape barrier** either side (0.85 m: the road-side face in its three slopes, a 0.15 m
     top, the plain outer face);
   - the **deck edge fascia** and its **drip groove**;
   - the **overhang** (1.5 m) to the girder;
   - the **box girder** (webs sloping in, a flat soffit), or **I-girder rows** (4–6 girders under
     the slab, their bottom flanges);
   - **no top face**: the road surface is `roads.bin`'s asphalt; the barrier's foot meets it.
2. The profile's width and depth come from the run's per-point attributes (instance scale on the
   profile's points). A gore widens smoothly, and a deeper girder over a long span grows into it.
3. **UVs in metres**: U round the section, V along the run. Concrete detail never stretches,
   whatever the run's length.
4. **Expansion joints** every few spans: a gap in the barrier, a steel strip (the strip in the
   asphalt is painted by the road shader at the same stations).

### 3.2 The kit (modelled once, instanced)

| piece | variants |
|---|---|
| **column** | round Ø 1.2 / 1.8 / 2.4 / 2.8 m, rounded-rectangle 2.4 × 3.6 m; a unit height with the shaft's texture in world metres (the shader's triplanar concrete), so one mesh serves any height |
| **hammerhead cap** | S / M / L (under a 1-lane ramp, a 2–3-lane deck, a 4-lane deck), tapered, bevelled |
| **cap beam** (straddle / multi-column) | a unit length scaled along its span, with chamfered bottom edges |
| **C-bent** (outrigger) | the column, a deep arm reaching sideways, the cap |
| **footing** | a plinth 0.6 m proud of the ground, partly buried |
| **abutment** | the wall under the deck's end, with wing walls angled back into the fill |
| **wall panel** | the retaining wall's panels (the joints every 3 m, a cap on top), swept like the decks |
| **light standard** | the freeway davit pole (~12 m, its base plate on the barrier), the street's cobra-head pole (~9 m, on the sidewalk), each with its lamp head (the glow's emissive part) |

Everything is bevelled (2–4 cm on concrete edges) so the low sun catches the arrises. That,
more than anything, makes concrete read as real.

### 3.3 Materials and bakes

- **Concrete**: one material family, pale warm grey. Panel joints and form-tie holes on the
  columns' shafts, **water stains** running down from the drip edges and the barrier joints,
  darker grime at the footings, efflorescence (pale streaks) on the walls. Baked into **one
  atlas** (colour + tangent normals, 2 K, webp) as overhill's `assetkit.bake` does, read in the
  game **triplanar for shafts and walls** (overhill's rule: nothing stretched).
- **Occlusion of the structures** (Cycles, GPU): the decks' undersides under one another, the
  column tops under the decks, the soffit between the girders. Baked to a **colour attribute**
  (per vertex, nothing to download beyond the mesh), on a mesh subdivided enough under the
  decks to carry it.
- **The ground under the decks**: `blender_bake.py` loads the deck meshes as **occluders** for
  the terrain's AO bake. The ground under a stack comes out darker, the way it is.

### 3.4 Checks inside Blender (before export)

- **Coplanar faces** (overhill's `separate_coplanar`, `drop_covered`): none left (the barrier's
  foot against the asphalt is held 4 mm apart);
- **Inside out**: every closed piece wound outward (overhill's rule);
- **Preview renders** (Eevee, the baked atlas) of a fixed set of shots (§6): the stack from
  below and from the air, a straddle bent over a street, a gore. Written to `bake/preview/`
  for a look before the game is run.

### 3.5 Export

- **GLB tiles**: the swept decks and walls split into the same **256 m tiles** as `roads.bin`
  (each tile its own mesh: frustum-culled), with POSITION, NORMAL, TEXCOORD_0 (metres),
  TEXCOORD_1 (the atlas), COLOR_0 (the occlusion);
- **a far LOD per tile** (decimated: no drip grooves or barrier chamfers, soffits flat);
- **the kit**: one GLB, every piece and its far LOD;
- **the placements**: `public/structures/piers.json` (piece, position, rotation, scale), read by
  the game to fill one instancing buffer per piece.

No Draco (it needs a decoder in the page). The files are plain and gzipped by the server.

---

## 4. The game (`src/structures.ts`)

- Loads the tiles and the kit (`container` assets). Their materials are replaced with **one
  concrete ShaderMaterial** that uses the shared `LIGHT` chunk: the sun and moon with horizon
  shadows, the sky, the bounce, the haze and the fog. The structures sit in the same world as the
  ground.
- **Instancing**: one draw call per kit piece for the whole map (~240 piers ≈ 6–10 draws).
- **Culling**:
  - frustum per tile;
  - tiles and piers past the fog's end skipped;
  - the far LOD beyond ~600 m;
  - drawn **nearest first, before the terrain** (the existing manual draw order): the city
    hidden under a stack fails the depth test early.
- **Shadows**:
  - the **deck height texture** march in the terrain, road and structure shaders (4–6 reads,
    only where a deck is within reach (B channel), else skipped);
  - the decks' **own** undersides lit by light bounced up off the ground (warm on a sunny day),
    not black;
  - the columns shadowed by the decks above them through the same texture.
- **The fly camera**: never inside a structure (its ground clamp also reads the deck height
  texture).

---

## 5. How it should look

### 5.1 The reference

LA's freeways. The 4-level-stack-like interchange: four decks on one forest of columns, each
deck's soffit in the shade of the next. Long sweeping ramps on single columns. City streets
passing under in deep shadow lines. Retaining walls of grey panels on the approaches. The F-shape
barriers' clean line against the sky.

### 5.2 The details that make it read as real

- **Bevelled edges** catching the light (§3.2);
- the **deck edge's shadow line** on the girder below the overhang;
- **dark undersides** with a warm bounce (§4), the AO bake under stacks (§3.3);
- **long shadows** of a 38 m stack across the city at sunset (the deck height march);
- **water stains** from drip edges and joints, **grime** at the footings;
- the **expansion joints** breaking the barrier's line every few spans;
- **superelevation**: the ramps lean into their curves;
- at night: the freeways' sodium-orange pools along the decks and the white street lights below,
  the undersides lit only by what spills from them; the moon on the barriers' tops.

---

## 6. Checks (each build) and the shots

**The numbers** (`check_roads.py`, plus the Blender checks):

| check | pass mark |
|---|---|
| road pieces overlapping at the same level | **0** |
| clearance under a deck over a road | ≥ **5.0 m** everywhere (over a footpath ≥ 2.7 m) |
| piers standing on a carriageway, junction or footpath | **0** |
| spans over 45 m without support | listed, each looked at |
| deck heights vs the raw heightmap's surface | ≥ 94 % within 1.5 m (as measured); outliers listed |
| coplanar / inside-out faces in the GLBs | **0** |
| deck widths vs the raw heightmap's (where it shows them) | within 1.5 m at ≥ 90 % of the stations |
| lamps (night) | none standing in a carriageway; their pools on the roads they light |
| frame cost (uncapped 1080p, interleaved A/B with the structures off) | stated per view; phones at 60 fps |

**The shots** (headless Chrome, noon / sunset / night, plus Blender previews):
1. the stacked interchange from below (a street under it), from a deck, from the air;
2. a city street under an overpass (the clearance, the columns, the shadow line);
3. the east-side freeway and its ramps;
4. a ramp leaving a deck (the gore);
5. an approach: at grade → retaining walls → abutment → deck;
6. the river channel: its concrete walls and bed, its bridges;
7. the freeways and the streets at night (the lights' pools);
8. the flat grid and the dirt roads (unchanged).

---

## 7. Order of work

1. **`PLAN_roads.md` Phase A + the overlap checker**: roads at SA's heights, grade separation,
   junctions only at grade. Decks drawn as **plain slabs** from Python first, so the clashes are
   gone and the checker reads 0 before Blender is involved.
2. **Piers placed** (§2.3), drawn as plain boxes: the clearance and pier checks pass.
3. **Blender: the deck sweeps** (§3.1) with the profile types, exported and drawn with the
   concrete shader. The plain slabs replaced.
4. **Blender: the kit** (§3.2), instanced in the game, replacing the boxes.
5. **Walls and abutments** (§2.4, §3.2), **gores** (§2.2).
6. **The look**: the atlas bake, the AO (structures + the ground under them), the deck height
   texture and its shadows (§3.3, §4).
7. **The river channel's concrete** (decision 4) and **the lights** (decision 6): the kit's
   poles, the night-light texture.
8. **Costs** measured (§6) and the far LOD tuned. The phone profile.
9. The **shots** (§6), the checker at 0, `README.md` updated, hand-over.

---

## 8. Decisions (made: no open questions)

1. **Positions and heights: SA's.** Every deck follows SA's path nodes (x, y, **z**). These are
   the road surface itself (within 0.04 m on the ground, 94 % within 1.5 m of the raw
   heightmap's decks).
2. **Deck widths: the game's, measured.** The raw heightmap shows the deck's surface under 432 of
   the elevated road segments. Its width across each station (the run of 0.5 m samples within
   1.2 m of the node height) sets the deck's width there: median **20.5 m**, p10 13.5 m, p90
   36 m (twin decks merged). Elsewhere, and as the floor, the width comes from the lanes
   (`PLAN_roads.md` Phase B). A measured width that is noise (a jump of > 4 m in 10 m) is
   smoothed out. **Twin decks** (both carriageways side by side) stay **two decks** with a gap
   when the heightmap shows one, one wide deck when it doesn't.
3. **The structures' design: ours**, after Caltrans practice (box girders, column bents, F-shape
   barriers, panel walls), not the game's models.
4. **The river channel stays and gets its concrete.** The bare earth kept it (two reaches in the
   east, 372 × 108 m and 298 × 42 m, 5.5–8.4 m deep). Its bridges come from the structure rule
   like any other. Its **walls** become swept concrete walls (the retaining wall's section,
   sloped 1 : 1 as LA's channel is, from Blender), its **bed** painted concrete with a low-flow
   groove down the middle (`paint_albedo.py`, a channel mask). It stays **dry**: no water.
5. **No railway in this plan.** SA's tracks aren't in the path nodes (they're in `tracks*.dat`,
   which we don't have here). The deck sweep and the pier placer take a rail profile later
   without change.
6. **Lights: yes, built last** (§7 step 7). LA's freeway **light standards** (single davit
   poles, ~12 m, every ~45 m along the freeway decks' and ramps' barriers) and **cobra-head
   street lights** along the city streets' sidewalks (every ~35 m, alternating sides), in the
   Blender kit, instanced. At night their heads glow sodium orange (freeways) and white-LED
   (streets). Their **pools of light** come from a baked **night-light texture** (2 m: the
   summed light of every lamp on the ground, the roads and the deck tops), read by the shaders
   when the sun is down. No dynamic lights, no cost by day.
7. **No sign gantries, no sound walls.** Gantries need sign faces (text, shields) that would
   either be blank or copy the game's. Sound walls are wall-high slabs along the freeway that
   would read as the buildings we're leaving out.
