"""Fast clay look-dev: load cached part meshes and render them from a few cameras.

usage: python clay.py cache_dir out_dir [--cams front,side,back,q3,face] [--size 400] [--samples 24]
"""
import argparse
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "03_character"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import mk  # noqa: E402
sys.path.insert(0, str(HERE))

sk = mk.sk
CAMS = {
    "front": ((0, -6.2, 1.05), (0, 0, 1.02), 21),
    "q3": ((3.3, -5.2, 1.1), (0, 0, 1.02), 21),
    "side": ((6.2, 0, 1.05), (0, 0, 1.02), 21),
    "back": ((0, 6.2, 1.1), (0, 0, 1.02), 21),
    "face": ((0.35, -1.6, 1.86), (0, -0.05, 1.78), 15),
    "face_side": ((1.6, -0.25, 1.82), (0, -0.05, 1.79), 15),
    "torso": ((0.6, -2.6, 1.45), (0, 0, 1.35), 22),
}
ap = argparse.ArgumentParser()
ap.add_argument("cache")
ap.add_argument("out")
ap.add_argument("--cams", default="front,q3,side,back")
ap.add_argument("--size", type=int, default=400)
ap.add_argument("--samples", type=int, default=24)
ap.add_argument("--only", default="")
a = ap.parse_args()
sk.reset_scene()
sk.world_soft(0.15, "#c8ccd2")
clay = sk.mat_simple("clay", "#b9b2aa", 0.85)
import curves  # noqa: E402
hm = sk.mat_simple("hairclay", "#2a2522", 0.5)
for p in sorted(Path(a.cache).glob("hair_*.npz")):
    d = np.load(p)
    curves.strands(p.stem, d["pts"], d["radius"], hm)
for p in sorted(Path(a.cache).glob("*.npz")):
    if p.stem.startswith("hair_") or p.stem.endswith("_sdf"):
        continue
    if a.only and p.stem not in a.only.split(","):
        continue
    d = np.load(p)
    if "v" not in d or len(d["v"]) == 0:
        continue
    sk.assign(mk.mesh_obj(p.stem, d["v"], d["f"]), clay)
import head  # noqa: E402
eyemat = sk.mat_simple("eye", "#5a4a2a", 0.25)
for c in head.eyes():
    bpy.ops.mesh.primitive_uv_sphere_add(radius=head.EYE_R, location=c, segments=48, ring_count=24)
    bpy.ops.object.shade_smooth()
    sk.assign(bpy.context.active_object, eyemat)
sk.area_light("Key", (-2.5, -3.0, 3.2), (0, 0, 1.2), 2.0, 350, (1, 0.97, 0.92))
sk.area_light("Fill", (3.0, -2.0, 1.4), (0, 0, 1.2), 2.5, 90)
sk.area_light("Rim", (1.0, 3.5, 2.5), (0, 0, 1.4), 1.0, 200)
bpy.ops.mesh.primitive_plane_add(size=20)
sk.assign(bpy.context.active_object, sk.mat_simple("floor", "#8d9096", 0.9))
spec = {"cameras": {}}
for c in a.cams.split(","):
    pos, tgt, fov = CAMS[c]
    spec["cameras"][c] = {"position": pos, "target": tgt, "fov_deg": fov}
w = a.size
sk.render_all(spec, Path(a.out), samples=a.samples, size=(int(w * 0.75), w))
