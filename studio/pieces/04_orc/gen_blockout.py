"""Write the three.js pre-production draft (blockout.json parts) from the shared skeleton."""
import json
import math
from pathlib import Path

import numpy as np

from pose import J

HERE = Path(__file__).resolve().parent


def cyl(name, a, b, r, r2, mat):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    d /= L
    rx = math.degrees(math.atan2(-d[1], d[2]) if abs(d[0]) < 0.999 else 0)
    ry = math.degrees(math.asin(d[0]))
    return {"name": name, "kind": "cylinder", "radius": r, "radius_top": r2, "height": L,
            "position": list((a + b) / 2), "rotation_deg": [rx, ry, 0], "material": mat}


def sph(name, c, r, mat, scale=None):
    p = {"name": name, "kind": "sphere", "radius": 1.0 if scale else r, "position": list(map(float, c)), "material": mat}
    if scale:
        p["scale"] = list(scale)
    return p


def box(name, c, size, mat, rot=(0, 0, 0)):
    return {"name": name, "kind": "box", "size": list(size), "position": list(map(float, c)), "rotation_deg": list(rot),
            "material": mat}


H = J["head"]
parts = [sph("cranium", H + (0, 0.025, 0.018), 1, "skin", (0.09, 0.106, 0.1)),
         sph("jaw", H + (0, -0.05, -0.1), 1, "hair", (0.085, 0.07, 0.06)),
         sph("bun", H + (0, 0.035, 0.138), 0.03, "hair"),
         cyl("neck", (0, 0.03, 1.56), (0, 0.0, 1.76), 0.092, 0.078, "skin"),
         sph("chest", (0, 0.015, 1.43), 1, "skin", (0.2, 0.17, 0.205)),
         sph("waist", (0, 0, 1.2), 1, "skin", (0.168, 0.124, 0.17)),
         sph("pelvis", (0, 0.015, 1.03), 1, "leather", (0.18, 0.135, 0.12)),
         box("belt", (0, -0.0, 1.115), (0.37, 0.28, 0.06), "strap"),
         box("strap", (0.0, -0.17, 1.4), (0.07, 0.02, 0.62), "strap", (0, -54.8, 0)),
         sph("pauldron", J["shoulder_r"] + (-0.03, 0, 0.0), 0.13, "metal", )]
for s in ("l", "r"):
    parts += [cyl("upper_arm_" + s, J["shoulder_" + s], J["elbow_" + s], 0.08, 0.06, "skin"),
              sph("delt_" + s, J["shoulder_" + s] + (0.03 * (1 if s == "l" else -1), 0, -0.02), 0.095, "skin"),
              cyl("forearm_" + s, J["elbow_" + s], J["wrist_" + s], 0.062, 0.05, "strap"),
              sph("hand_" + s, J["wrist_" + s] + (np.array([0.05, -0.06, -0.03]) * (1 if s == "l" else (-1, 1, 1))), 1, "skin",
                  (0.05, 0.03, 0.09)),
              cyl("thigh_" + s, J["hip_" + s], J["knee_" + s], 0.12, 0.08, "leather"),
              sph("kneeplate_" + s, J["knee_" + s] + (0, -0.075, 0), 0.06, "metal"),
              cyl("shin_" + s, J["knee_" + s], J["ankle_" + s] + (0, 0, 0.3), 0.08, 0.075, "leather"),
              cyl("boot_" + s, J["ankle_" + s] + (0, 0, 0.32), J["ankle_" + s] + (0, 0, 0.0), 0.085, 0.075, "boot"),
              box("foot_" + s, (J["ankle_" + s][0], -0.06, 0.04), (0.13, 0.3, 0.08), "boot")]
spec = json.loads((HERE / "blockout.json").read_text())
spec["parts"] = parts
(HERE / "blockout.json").write_text(json.dumps(spec, indent=1))
print(len(parts), "parts")
