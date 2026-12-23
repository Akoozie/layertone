"""Skeleton of the orc in a relaxed A-pose (metres, Z up, he faces -Y).

Shared by the three.js draft (gen_blockout.py) and every production module, so the
draft and the final line up. x < 0 is his right side (the pauldron side)."""
import math

import numpy as np

H = 2.0                      # standing height to the top of the skull (topknot adds ~8 cm)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _arm(side):
    s = 1 if side == "l" else -1
    S = np.array([s * 0.265, 0.005, 1.585])
    d1 = unit((s * math.sin(math.radians(31)), -0.06, -math.cos(math.radians(31))))
    E = S + 0.355 * d1
    d2 = unit((s * math.sin(math.radians(27)), -0.42, -math.cos(math.radians(27))))
    W = E + 0.30 * d2
    return S, E, W


J = {
    "head": np.array([0.0, -0.035, 1.835]),      # centre of the cranium
    "chin": np.array([0.0, -0.125, 1.705]),
    "neck": np.array([0.0, 0.0, 1.69]),
    "chest": np.array([0.0, -0.02, 1.43]),
    "navel": np.array([0.0, -0.11, 1.14]),
    "pelvis": np.array([0.0, 0.0, 1.03]),
}
for side in ("l", "r"):
    s = 1 if side == "l" else -1
    J["shoulder_" + side], J["elbow_" + side], J["wrist_" + side] = _arm(side)
    J["hip_" + side] = np.array([s * 0.115, 0.0, 0.99])
    J["knee_" + side] = np.array([s * 0.15, -0.02, 0.55])
    J["ankle_" + side] = np.array([s * 0.165, 0.02, 0.10])
    J["toe_" + side] = np.array([s * 0.19, -0.19, 0.03])


def limb_frame(a, b, front=(0, -1, 0)):
    """Columns: x = side, y = front (toward `front`, made perpendicular), z = along a->b."""
    z = unit(np.asarray(b) - np.asarray(a))
    f = np.asarray(front, float)
    y = unit(f - (f @ z) * z)
    x = np.cross(y, z)
    return np.stack([x, y, z], axis=1)
