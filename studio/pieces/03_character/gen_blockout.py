"""Pre-production: write blockout.json (three.js clay masses) from the pose skeleton.

The parts are the same masses the SDF build starts from, so draft and render line up.
usage: python gen_blockout.py   (rewrites blockout.json parts, keeps production/cameras)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import head  # noqa: E402
from pose import J  # noqa: E402


def cyl(name, a, b, r, r2, mat):
    a, b = np.array(a), np.array(b)
    d = b - a
    L = float(np.linalg.norm(d))
    d /= L
    # rotation taking +Z to d, as XYZ Euler (rotate about X then Y)
    rx = -math.degrees(math.asin(max(-1, min(1, d[1]))))
    ry = math.degrees(math.atan2(d[0], d[2]))
    return {"name": name, "kind": "cylinder", "radius": r, "radius_top": r2, "height": L,
            "position": list((a + b) / 2), "rotation_deg": [rx, ry, 0], "material": mat}


def sph(name, c, r, mat, scale=None):
    p = {"name": name, "kind": "sphere", "radius": 1.0 if scale else r, "position": list(map(float, c)), "material": mat}
    if scale:
        p["scale"] = list(scale)
    return p


parts = [sph("cranium", head.HC, head.CRANIUM_R, "skin"),
         sph("face", (0, -0.03, 0.975), 1, "skin", (0.097, 0.085, 0.092)),
         sph("eye_r", head.eye_centres()[0], head.EYE_R, "eye"), sph("eye_l", head.eye_centres()[1], head.EYE_R, "eye"),
         sph("bun_r", (-0.07, 0.03, 1.122), 0.045, "hair"), sph("bun_l", (0.07, 0.03, 1.122), 0.045, "hair"),
         sph("chest", (0, 0.008, 0.715), 1, "hoodie", (0.135, 0.098, 0.12)),
         sph("belly", (0, 0, 0.615), 1, "hoodie", (0.132, 0.104, 0.105)),
         sph("pelvis", (0, 0.008, 0.535), 1, "shorts", (0.118, 0.092, 0.07))]
for s in ("l", "r"):
    parts += [cyl("upper_arm_" + s, J["shoulder_" + s], J["elbow_" + s], 0.052, 0.045, "hoodie"),
              cyl("forearm_" + s, J["elbow_" + s], J["wrist_" + s], 0.045, 0.041, "hoodie"),
              sph("hand_" + s, J["wrist_" + s] + (np.array([0, 0, 0.05]) if s == "r" else np.array([0, -0.01, -0.05])),
                  1, "skin", (0.03, 0.015, 0.05)),
              cyl("thigh_" + s, J["hip_" + s], J["knee_" + s], 0.06, 0.04, "shorts"),
              cyl("shin_" + s, J["knee_" + s], J["ankle_" + s], 0.035, 0.027, "socks"),
              sph("shoe_" + s, (J["ankle_" + s][0], J["ankle_" + s][1] - 0.045, 0.035), 1, "shoe", (0.045, 0.095, 0.035))]
spec = json.loads((HERE / "blockout.json").read_text())
spec["parts"] = parts
(HERE / "blockout.json").write_text(json.dumps(spec, indent=1))
print(len(parts), "parts")
