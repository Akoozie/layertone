"""Render extra look-dev cameras from a saved scene.blend.
usage: python look.py scene.blend out_dir name:px,py,pz:tx,ty,tz:fov [...] [--samples N] [--size W,H]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "production"))
import bpy  # noqa: E402
import studio_kit as sk  # noqa: E402

args = sys.argv[1:]
samples, size = 32, (500, 500)
if "--samples" in args:
    i = args.index("--samples"); samples = int(args[i + 1]); del args[i:i + 2]
if "--size" in args:
    i = args.index("--size"); size = tuple(int(v) for v in args[i + 1].split(",")); del args[i:i + 2]
bpy.ops.wm.open_mainfile(filepath=args[0])
out = Path(args[1])
cams = {}
for c in args[2:]:
    n, p, t, fov = c.split(":")
    cams[n] = {"position": [float(v) for v in p.split(",")], "target": [float(v) for v in t.split(",")],
               "fov_deg": float(fov)}
sk.render_all({"cameras": cams}, out, samples=samples, size=size)
