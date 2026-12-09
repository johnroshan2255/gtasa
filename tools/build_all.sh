#!/bin/sh
# Rebuild every terrain file from the raw heightmap, in order.
#   sh tools/build_all.sh [/path/to/SAfull.hmap] [/path/to/neufox nodes.json]
# The first two steps run only when their source files are given; their outputs are kept in data/.
set -e
cd "$(dirname "$0")/.."
BLENDER=${BLENDER:-blender}
[ -n "$1" ] && python3 tools/extract_heightmap.py "$1"          # SAfull.hmap -> data/heightmap/ls_raw_u16.png
[ -n "$2" ] && python3 tools/roads_from_nodes.py "$2"           # path nodes -> data/roads/ls_roads.json
python3 tools/prepare_terrain.py                                # bare earth -> ls_terrain_u16.png
python3 tools/build_roads.py                                    # roads (graded, carved) -> ls_ground_u16.png,
                                                                #   public/roads/*, public/terrain/dirt.png
python3 tools/paint_albedo.py                                   # -> public/terrain/albedo.png
python3 tools/horizon_maps.py                                   # -> public/terrain/horizon_a/b.png
"$BLENDER" -b --factory-startup -P tools/blender_bake.py -- --samples 64   # -> public/terrain/surface.png
python3 tools/pack_height.py                                    # -> public/terrain/height.bin, terrain.json
