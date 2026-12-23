"""The character's posed skeleton (world metres, Z up, facing -Y). One source of truth for
the three.js blockout and the Blender build.

Pose: weight on her left leg (+X), right foot turned out, right hand up in a wave
beside the head, left arm hanging relaxed, head tilted toward the wave.
"""
import numpy as np

J = {k: np.array(v, float) for k, v in {
    "pelvis": (0.0, 0.0, 0.55),
    "hip_l": (0.066, 0.0, 0.562), "hip_r": (-0.066, 0.0, 0.533),
    "knee_l": (0.074, -0.012, 0.31), "knee_r": (-0.09, -0.052, 0.298),
    "ankle_l": (0.078, 0.012, 0.078), "ankle_r": (-0.106, 0.004, 0.078),
    "belly": (0.0, -0.004, 0.625), "chest": (0.0, 0.006, 0.715),
    "shoulder_l": (0.112, 0.012, 0.783), "shoulder_r": (-0.112, 0.012, 0.806),
    "elbow_l": (0.162, 0.026, 0.652), "elbow_r": (-0.252, 0.004, 0.742),
    "wrist_l": (0.184, 0.004, 0.528), "wrist_r": (-0.272, -0.03, 0.892),
    "neck": (0.0, 0.01, 0.83),
}.items()}

# head rotation about the neck pivot (deg, XYZ): chin a touch down, tilt toward the wave, turn to camera
HEAD_ROT = (-3.0, -11.0, 9.0)

# feet: (ankle, toe direction in XY, deg of outward turn)
FEET = {"l": ("ankle_l", 8.0), "r": ("ankle_r", -25.0)}


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def hand_frame(side):
    """Columns: x = thumb side, y = palm normal, z = along the fingers."""
    if side == "r":   # waving: fingers up and a bit out, palm to the viewer, thumb toward the face
        z = unit((-0.18, -0.12, 1.0))
        y = unit((0.05, -1.0, 0.1))
        x = unit(np.cross(y, z))
        x = -x if x[0] < 0 else x            # thumb toward +X (the face)
        y = unit(np.cross(z, x)) * np.sign(np.dot(np.cross(z, x), y))
        return np.stack([x, y, z], 1)
    z = unit((0.06, -0.18, -1.0))           # hanging, fingers down and a little forward
    y = unit((-1.0, 0.0, -0.05))            # palm toward the thigh
    x = unit(np.cross(y, z))
    x = -x if x[1] > 0 else x                # thumb forward (-Y)
    y = unit(np.cross(z, x)) * np.sign(np.dot(np.cross(z, x), y))
    return np.stack([x, y, z], 1)
