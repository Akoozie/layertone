"""Quick head-only look-dev render: front + 3/4 close-ups at low samples.

usage: python face_lookdev.py out_dir [--samples 48] [--rebuild]
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import mk  # noqa: E402
import head  # noqa: E402
import skin  # noqa: E402
sk = mk.sk

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--samples", type=int, default=48)
ap.add_argument("--size", type=int, default=520)
ap.add_argument("--clay", action="store_true")
ap.add_argument("--voxel", type=float, default=0.001)
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

t = time.time()
f = head.build(a.voxel)
v, fa = f.mesh()
print("head mesh", len(v), round(time.time() - t, 1))

sk.reset_scene()
mk.world_hdri(mk.ASSETS / "studio_small_09_2k.hdr", strength=0.6, rotate_deg=30, background="#5f7f86", bg_strength=1.0)
ob = mk.mesh_obj("Head", v, fa, colors=skin.head_colors(v))
sk.assign(ob, sk.mat_simple("Clay", "#b9b2aa", 0.95) if a.clay else mk.mat_skin())
gaze_target = np.array([0.35, -1.6, 1.0])
iris = mk.mat_eye("Iris")
cor = mk.mat_cornea()
for s, c in zip((-1, 1), head.eye_centres()):
    g = gaze_target - c
    mk.eye(f"Eye{s}", c, head.EYE_R, g / np.linalg.norm(g), iris, cor)
sk.area_light("Key", (-0.9, -1.0, 1.6), (0, 0, 1.0), 0.8, 60.0, (1.0, 0.93, 0.86))
sk.area_light("Rim", (0.6, 0.9, 1.4), (0, 0, 1.0), 0.3, 50.0, (0.85, 0.92, 1.0), spread_deg=60)
spec = {"cameras": {
    "front": {"position": [0.0, -0.9, 1.0], "target": [0, 0, 0.99], "fov_deg": 17},
    "three_q": {"position": [0.55, -0.72, 1.03], "target": [0, 0, 0.985], "fov_deg": 17},
    "profile": {"position": [0.9, -0.02, 1.0], "target": [0, 0, 0.99], "fov_deg": 17},
}}
sk.render_all(spec, OUT, samples=a.samples, size=(a.size, a.size))
