"""The orc's head: skull, heavy brow knotted in a scowl, deep-set squinting eyes with
thick lids, broad flat nose, underbite jaw with a thick lower lip, pointed swept ears.

All in head-local coordinates (origin = J['head'], facing -Y, Z up), then offset to world.
Eyeballs and tusks are separate meshes (build.py gives them their own materials).
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "03_character"))
from sdf import Field, custom, ellipsoid, round_box, round_cone, smax, sphere  # noqa: E402

import relief  # noqa: E402
from anatomy import rot  # noqa: E402
from pose import J, unit  # noqa: E402

O = J["head"]
EYE_R = 0.0128
EYES = [np.array([s * 0.0365, -0.098, -0.021]) for s in (-1, 1)]


def W(p):
    return O + np.asarray(p, float)


def squash(prim_fn_local, lo, hi, scale):
    """Prim evaluated in a space scaled per axis (scale > 1 stretches), world-anchored at O."""
    sx, sy, sz = scale

    def fn(X, Y, Z):
        return prim_fn_local((X - O[0]) / sx, (Y - O[1]) / sy, (Z - O[2]) / sz) * min(scale)
    return custom(fn, W(lo), W(hi))


def lid(c, r, upper, line, side):
    """Shell around an eyeball, kept only above (upper) / below the lid line z = line(x)."""
    c = W(c)

    def fn(X, Y, Z):
        dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
        d = np.sqrt(dx * dx + dy * dy + dz * dz)
        shell = np.maximum(d - (r + 0.0024), -(d - (r + 0.0004)))
        zl = line(dx * side)
        cut = (zl - dz) if upper else (dz - zl)           # >0 outside the kept part
        front = dy - 0.006                                  # keep only the front of the ball
        return smax(smax(shell, cut, 0.0015), front, 0.004)
    return custom(fn, c - r - 0.01, c + r + 0.01)


def face_strokes():
    """His face as brush strokes in head-local (x, z); amplitudes in metres toward the viewer."""
    St = relief.Stroke
    L = [  # his left side (x > 0); mirrored below
        St([(0.0, -0.021)], -0.0, 0.01),
        St([(0.036, -0.021)], -0.012, 0.016, 0.012),                                  # eye socket
        St([(0.006, -0.015), (0.03, 0.003), (0.056, 0.017), (0.078, 0.012)],
           [0.011, 0.024, 0.025, 0.013], [0.009, 0.011, 0.011, 0.009]),               # brow ridge, inner end down
        St([(0.014, 0.012), (0.045, 0.028)], 0.004, 0.012),                              # brow muscle mass
        St([(0.04, -0.046), (0.062, -0.04), (0.08, -0.03)], [0.012, 0.014, 0.006], 0.012),   # cheekbone
        St([(0.022, -0.036), (0.04, -0.039), (0.058, -0.034)], -0.0035, 0.0035),         # tear trough
        St([(0.024, -0.03), (0.05, -0.032)], 0.0035, 0.006),                             # lower lid bag
        St([(0.031, -0.066)], 0.014, 0.012, 0.0095),                                     # nostril wing
        St([(0.03, -0.054), (0.036, -0.064), (0.031, -0.075)], -0.0035, 0.0028),          # alar crease
        St([(0.03, -0.06), (0.044, -0.08), (0.052, -0.104)], [-0.004, -0.007, -0.004], 0.0035),  # nasolabial fold
        St([(0.042, -0.06), (0.056, -0.08), (0.062, -0.1)], [0.004, 0.008, 0.004], 0.01),  # cheek fat beside it
        St([(0.042, -0.085), (0.05, -0.105)], 0.008, 0.012),                             # muzzle over the tusk root
        St([(0.012, 0.03), (0.035, 0.034), (0.055, 0.03)], -0.0011, 0.0022),            # forehead wrinkles
        St([(0.008, 0.046), (0.03, 0.05), (0.05, 0.047)], -0.001, 0.0022),
        St([(0.015, 0.062), (0.035, 0.064)], -0.0008, 0.0022),
        St([(0.05, -0.105)], -0.005, 0.004),                                             # mouth corner
    ]
    C = [  # centre line
        St([(0.0, -0.002)], 0.004, 0.011, 0.012),
        St([(0.0, 0.045)], 0.009, 0.06, 0.03),                                          # forehead fill                                        # glabella knot
        St([(0.0, -0.014), (0.0, -0.035), (0.0, -0.054)], [0.011, 0.014, 0.017], [0.013, 0.017, 0.02]),  # nose bridge
        St([(0.0, -0.064)], 0.012, 0.016, 0.012),                                        # nose tip
        St([(0.0, -0.088)], 0.012, 0.04, 0.016),                                         # muzzle / upper lip
        St([(-0.002, -0.08), (0.0, -0.093)], -0.0025, 0.0035),                           # philtrum groove
        St([(-0.05, -0.101), (-0.02, -0.0995), (0.0, -0.1), (0.02, -0.0995), (0.05, -0.101)], -0.011, 0.0026),  # mouth line
        St([(-0.044, -0.109), (0.0, -0.11), (0.044, -0.109)], [0.021, 0.027, 0.021], 0.0085),   # thick lower lip
        St([(-0.03, -0.121), (0.03, -0.121)], -0.004, 0.0045),                           # under-lip groove
        St([(0.0, -0.137)], 0.026, 0.036, 0.018),                                         # chin
    ]
    return relief.mirror(L) + C


def _base_front(X, Z):
    """Smooth front of the face before detail: a half-ellipsoid, flattened across the front."""
    rx, ry, rz, zc = 0.096, 0.112, 0.155, -0.04
    rx = rx * (1 - 0.22 * np.clip(-(Z + 0.05) / 0.1, 0, 1))        # narrower toward the jaw
    q = 1 - (X / rx) ** 2 - ((Z - zc) / rz) ** 2
    return np.where(q > 0, 0.005 - ry * np.sqrt(np.clip(q, 0, 1)) ** 0.85, 0.005 + 0.4 * (-q))


def build(voxel=0.0008):
    f = Field(W((-0.165, -0.2, -0.19)), W((0.165, 0.175, 0.15)), voxel)
    A = lambda p, k: f.add(p, k)          # noqa: E731
    S = lambda p, k: f.sub(p, k)          # noqa: E731
    # ---- skull, neck, jaw masses
    A(ellipsoid(W((0, 0.025, 0.018)), (0.089, 0.106, 0.1)), 0)
    A(round_cone(W((0, 0.045, -0.07)), W((0, 0.05, -0.17)), 0.062, 0.08), 0.03)            # neck stump
    A(round_box(W((0, -0.05, -0.115)), (0.086, 0.064, 0.026), 0.024, rot(-8, 0, 0)), 0.03)   # jaw
    for s in (-1, 1):
        A(ellipsoid(W((s * 0.072, -0.01, -0.07)), (0.018, 0.035, 0.04), rot(10, 0, 0)), 0.03)   # masseter
    # ---- the sculpted front: depth map from strokes, bounded by a head-sized ellipsoid
    strokes = face_strokes()
    bound = ellipsoid(W((0, -0.01, -0.05)), (0.094, 0.14, 0.13))

    def face(X, Y, Z):
        xs, zs = X[:, :1, :] - O[0], Z[:, :1, :] - O[2]
        ys = relief.depth_map(xs, zs, _base_front, strokes) + O[1]
        d = ys - Y
        return smax(d * 0.8, bound(X, Y, Z), 0.012)
    A(custom(face, W((-0.11, -0.2, -0.19)), W((0.11, 0.06, 0.12))), 0.025)
    # ---- eyes: clear the ball, add thick lids
    for c, s in zip(EYES, (-1, 1)):
        S(sphere(W(c), EYE_R + 0.0008), 0.002)
        up = lambda x: 0.0024 + 0.1 * x - 2.6 * x * x          # noqa: E731   lid line, x outward
        lo_ = lambda x: -0.0038 + 0.03 * x + 2.4 * x * x         # noqa: E731
        A(lid(c, EYE_R, True, up, s), 0.002)
        A(lid(c, EYE_R, False, lo_, s), 0.0018)
    # ---- nostrils
    for s in (-1, 1):
        S(ellipsoid(W((s * 0.0115, -0.133, -0.074)), (0.0055, 0.007, 0.0038), rot(0, 0, s * 25)), 0.003)
    # ---- ears: flat leaves, swept back and up to a point, with a hollow
    for s in (-1, 1):
        base, tip = np.array([s * 0.09, 0.005, -0.03]), np.array([s * 0.118, 0.05, 0.03])
        ax = unit(tip - base)
        n = unit(np.cross(ax, (0, 0, 1)) * s)
        R = np.stack([n, unit(np.cross(ax, n)), ax], 1)
        L = np.linalg.norm(tip - base)

        def leaf(X, Y, Z, R=R, base=base, L=L, inner=False):
            p = np.stack([X - O[0] - base[0], Y - O[1] - base[1], Z - O[2] - base[2]], -1)
            lx, ly, lz = p @ R[:, 0], p @ R[:, 1], p @ R[:, 2]
            t = np.clip(lz / L, 0, 1)
            w = 0.026 * np.sqrt(np.maximum(t, 0.02)) * (1 - t) ** 0.8 + 0.002
            th = 0.009 if not inner else 0.004
            ox = (0.0055 if inner else 0.0)
            d_plane = np.abs(lx - ox) - th
            d_w = np.abs(ly) - (w if not inner else w * 0.62)
            d_l = np.maximum(-lz + (0.012 if inner else -0.004), lz - L * (0.86 if inner else 1.0))
            return np.maximum(np.maximum(d_plane, d_w), d_l)
        lo, hi = O + np.minimum(base, tip) - 0.04, O + np.maximum(base, tip) + 0.04
        A(custom(leaf, lo, hi), 0.008)
        f.sub(custom(lambda X, Y, Z, leaf=leaf: leaf(X, Y, Z, inner=True), lo, hi), 0.003)
    return f


def eyes():
    return [W(c) for c in EYES]


def tusk_curves():
    """Centre lines (points, radii) of the two lower tusks, rising from the lower lip."""
    out = []
    for s in (-1, 1):
        b = np.array([s * 0.036, -0.12, -0.118])
        pts = [b, b + (s * 0.003, -0.01, 0.015), b + (s * 0.002, -0.013, 0.029), b + (s * 0.006, -0.009, 0.04)]
        out.append((np.array([W(p) for p in pts]), [0.0095, 0.0085, 0.0062, 0.0028]))
    return out
