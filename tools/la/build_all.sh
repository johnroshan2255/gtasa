#!/bin/sh
# Rebuild the LA map from the raw downloads, in order.
#   sh tools/la/build_all.sh [fetch]      "fetch": download the lidar DEM and the OSM box first
# Python: PY=/path/to/python3 (needs numpy, scipy, Pillow, shapely). Blender: BLENDER=/path/to/blender.
set -e
cd "$(dirname "$0")/../.."
PY=${PY:-python3}
BLENDER=${BLENDER:-blender}
if [ "$1" = "fetch" ]; then
  "$PY" tools/la/fetch_dem.py                 # USGS 3DEP 1 m lidar -> data/la/raw/dem_apron.tif
  "$PY" tools/la/fetch_osm.py                 # OpenStreetMap -> data/la/raw/osm.json
fi
"$PY" tools/la/la_heightmap.py                # bare earth -> data/la/heightmap/la_terrain_u16.png, la_meta.json
"$PY" tools/la/la_roads.py                    # roads (built, graded, carved, checked) -> la_ground_u16.png,
                                              #   public/la/roads/*, public/la/terrain/dirt.png
"$PY" tools/la/la_paint.py                    # land use -> public/la/terrain/albedo.png, veg.png
"$PY" tools/la/la_buildings.py                # footprints -> public/la/buildings/*
"$PY" tools/la/la_plant.py                    # trees, palms, bushes -> public/la/veg/*
export TERRAIN_HM=data/la/heightmap TERRAIN_OUT=public/la/terrain TERRAIN_META=la_meta.json
"$PY" tools/horizon_maps.py                   # -> public/la/terrain/horizon_a/b.png
"$BLENDER" -b --factory-startup -P tools/blender_bake.py -- --samples 64   # -> public/la/terrain/surface.png
"$PY" tools/pack_height.py                    # -> public/la/terrain/height.bin, terrain.json
