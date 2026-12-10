"""Hand-bake the terrain's time-independent surface in Blender (Cycles, GPU).

Builds the bare terrain mesh (one vertex per 1 m grid sample) and bakes:
  - NORMAL (object space): the ground's shape for per-pixel lighting, any sun/moon angle
  - AO: how much open sky each point sees (valleys, gullies and foot-of-slope darkening)
Packed into public/terrain/surface.png:  R = normal east, G = normal north (x*0.5+0.5),
B = ambient occlusion, A = 255. Row 0 = north.

    blender -b --factory-startup -P tools/blender_bake.py -- [--step N] [--samples S] [--save-blend]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
# (TERRAIN_HM / TERRAIN_OUT / TERRAIN_META: another map's folders — tools/la/build_all.sh; unset: Los Santos')
HM = Path(os.environ.get("TERRAIN_HM", ROOT / "data/heightmap"))
OUT = Path(os.environ.get("TERRAIN_OUT", ROOT / "public/terrain"))
META = os.environ.get("TERRAIN_META", "ls_meta.json")
AO_DISTANCE = 80.0     # metres an occluder still counts


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--save-blend", action="store_true")
    return p.parse_args(argv)


def read_png16(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path))
    img.colorspace_settings.name = "Non-Color"
    w, h = img.size
    px = np.empty(w * h * img.channels, np.float32)
    img.pixels.foreach_get(px)
    a = px.reshape(h, w, img.channels)[::-1, :, 0] * 65535.0   # top row first, stored uint16
    bpy.data.images.remove(img)
    return a


def build_mesh(h: np.ndarray, step: int):
    """Vertices at the grid samples: x east, y north, z up (metres)."""
    H, W = h.shape
    hs = h[::step, ::step]
    rows, cols = hs.shape
    xs = np.arange(cols, dtype=np.float32) * step - (W - 1) / 2
    ys = (H - 1) / 2 - np.arange(rows, dtype=np.float32) * step
    X, Y = np.meshgrid(xs, ys)
    co = np.stack([X, Y, hs], -1).reshape(-1).astype(np.float32)
    i = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    loops = np.stack([a, d, c, b], -1).ravel()            # counter-clockwise seen from above
    nq = a.size
    me = bpy.data.meshes.new("terrain")
    me.vertices.add(rows * cols)
    me.vertices.foreach_set("co", co)
    me.loops.add(nq * 4)
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(nq)
    me.polygons.foreach_set("loop_start", np.arange(0, nq * 4, 4, dtype=np.int32))
    # UV: vertex (r, c) sits at the centre of texel (r, c) of a cols x rows image
    u = (np.arange(cols, dtype=np.float32) + 0.5) / cols
    v = 1.0 - (np.arange(rows, dtype=np.float32) + 0.5) / rows
    U, V = np.meshgrid(u, v)
    uv = me.uv_layers.new(name="UVMap")
    uv.data.foreach_set("uv", np.stack([U, V], -1).reshape(-1, 2)[loops].ravel())
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(nq, bool))
    ob = bpy.data.objects.new("terrain", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob, cols, rows


def setup(samples: int):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    # the first GPU backend this machine has: Metal (Mac), OptiX / CUDA (NVIDIA), HIP (AMD), oneAPI (Intel)
    kind = None
    for k in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = k
        except TypeError:
            continue
        prefs.get_devices()
        if any(d.type == k for d in prefs.devices):
            kind = k
            break
    for dev in prefs.devices:
        dev.use = dev.type == kind
    sc.cycles.device = "GPU" if kind else "CPU"
    print("cycles device:", kind or "CPU")
    sc.cycles.samples = samples
    sc.world = bpy.data.worlds.new("w")
    sc.world.light_settings.distance = AO_DISTANCE


def bake(ob, kind: str, cols: int, rows: int) -> np.ndarray:
    img = bpy.data.images.new(kind, cols, rows, float_buffer=True, alpha=False)
    img.colorspace_settings.name = "Non-Color"
    nt = ob.active_material.node_tree
    node = nt.nodes.get("bake_target") or nt.nodes.new("ShaderNodeTexImage")
    node.name = "bake_target"
    node.image = img
    nt.nodes.active = node
    if kind == "NORMAL":
        bpy.ops.object.bake(type="NORMAL", normal_space="OBJECT", margin=2, use_clear=True)
    else:
        bpy.ops.object.bake(type="AO", margin=2, use_clear=True)
    px = np.empty(cols * rows * 4, np.float32)
    img.pixels.foreach_get(px)
    return px.reshape(rows, cols, 4)[::-1, :, :3].copy()   # top row first


def save_png(rgba8: np.ndarray, path: Path) -> None:
    h, w, _ = rgba8.shape
    img = bpy.data.images.new(path.stem, w, h, alpha=True)
    img.colorspace_settings.name = "Non-Color"
    img.pixels.foreach_set((rgba8[::-1].astype(np.float32) / 255).ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def main():
    a = args()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup(a.samples)
    meta = json.loads((HM / META).read_text())
    h = read_png16(HM / meta["terrain"]["file"]) / 100.0 - meta["terrain"]["offset_m"]
    ob, cols, rows = build_mesh(h, a.step)
    print(f"mesh {cols} x {rows} vertices, {len(ob.data.polygons)} quads")
    mat = bpy.data.materials.new("terrain")
    ob.data.materials.append(mat)
    if not mat.node_tree:            # (Blender < 5 makes materials without a node tree)
        mat.use_nodes = True
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)

    nrm = bake(ob, "NORMAL", cols, rows)
    print("normal baked")
    ao = bake(ob, "AO", cols, rows)[..., 0]
    print("ao baked, mean", float(ao.mean()))

    rgba = np.empty((rows, cols, 4), np.uint8)
    rgba[..., 0] = np.clip(nrm[..., 0] * 255 + 0.5, 0, 255)   # object-space normal, already 0..1
    rgba[..., 1] = np.clip(nrm[..., 1] * 255 + 0.5, 0, 255)
    rgba[..., 2] = np.clip(ao * 255 + 0.5, 0, 255)
    rgba[..., 3] = 255
    OUT.mkdir(parents=True, exist_ok=True)
    name = "surface.png" if a.step == 1 else f"surface_step{a.step}.png"
    save_png(rgba, OUT / name)
    print("wrote", OUT / name)
    if a.save_blend:
        (ROOT / "bake").mkdir(exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "bake/terrain_bake.blend"), compress=True)


main()
