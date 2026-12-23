"""The orc's body as anatomical SDF masses: neck, torso muscles, arms, hands, legs.

Each muscle is its own primitive (pecs, six abdominal blocks, obliques, serratus, lats,
traps, three-headed deltoids, biceps, triceps, forearm flexors/extensors) blended with a
small radius so borders stay readable, like the forms a sculptor blocks in before detail.
`torso_prims()` is used both to mesh the body and to rebuild its distance field inside
the gear grids (gear.py), so straps and armour sit on the real surface.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "03_character"))
from sdf import Field, custom, ellipsoid, round_box, round_cone, sphere  # noqa: E402

from pose import J, limb_frame, unit  # noqa: E402


def rot(ax_deg=0.0, ay_deg=0.0, az_deg=0.0):
    x, y, z = (math.radians(d) for d in (ax_deg, ay_deg, az_deg))
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def placed(prim, R, origin, scale=1.0):
    """Evaluate a prim defined in a local frame (R columns = local axes in world), scaled."""
    R, o = np.asarray(R), np.asarray(origin)

    def fn(X, Y, Z):
        dx, dy, dz = X - o[0], Y - o[1], Z - o[2]
        lx = (dx * R[0, 0] + dy * R[1, 0] + dz * R[2, 0]) / scale
        ly = (dx * R[0, 1] + dy * R[1, 1] + dz * R[2, 1]) / scale
        lz = (dx * R[0, 2] + dy * R[1, 2] + dz * R[2, 2]) / scale
        return prim(lx, ly, lz) * scale
    c = np.array([[x, y, z] for x in (prim.lo[0], prim.hi[0]) for y in (prim.lo[1], prim.hi[1])
                  for z in (prim.lo[2], prim.hi[2])]) * scale
    w = c @ R.T + o
    return custom(fn, w.min(0), w.max(0))


# ------------------------------------------------------------------ torso + arms
def _arm_prims(side):
    s = 1 if side == "l" else -1
    S, E, W = J["shoulder_" + side], J["elbow_" + side], J["wrist_" + side]
    Fu = limb_frame(S, E)
    Ff = limb_frame(E, W)
    # make local x point outward (away from the body) on both sides
    if Fu[0, 0] * s < 0:
        Fu = Fu * np.array([-1, 1, 1])
    if Ff[0, 0] * s < 0:
        Ff = Ff * np.array([-1, 1, 1])
    Lu = np.linalg.norm(E - S)
    Lf = np.linalg.norm(W - E)

    def U(x, y, t):          # point on the upper arm: x out, y front, t fraction along
        return S + Fu @ np.array([x, y, t * Lu])

    def Fo(x, y, t):
        return E + Ff @ np.array([x, y, t * Lf])

    P = []
    P.append((round_cone(S + (0, 0, 0.01), E, 0.072, 0.056), 0.04))                   # humerus core
    # deltoid: lateral, anterior, posterior heads, wrapping the shoulder cap
    P.append((ellipsoid(U(0.03, 0.0, 0.13), (0.085, 0.092, 0.14), Fu), 0.06))
    P.append((ellipsoid(U(0.005, -0.055, 0.12), (0.06, 0.055, 0.13), Fu @ rot(-10, 0, 0)), 0.035))
    P.append((ellipsoid(U(0.01, 0.06, 0.13), (0.06, 0.055, 0.13), Fu @ rot(10, 0, 0)), 0.035))
    P.append((ellipsoid(U(-0.01, -0.04, 0.56), (0.055, 0.055, 0.15), Fu), 0.022))       # biceps
    P.append((ellipsoid(U(0.0, 0.045, 0.48), (0.06, 0.056, 0.17), Fu @ rot(-4, 0, 0)), 0.022))  # triceps
    P.append((ellipsoid(U(0.04, 0.035, 0.42), (0.03, 0.04, 0.12), Fu), 0.014))           # triceps lateral head
    P.append((ellipsoid(U(0.045, -0.01, 0.78), (0.03, 0.035, 0.07), Fu), 0.014))         # brachialis
    # forearm
    P.append((round_cone(E, W, 0.068, 0.05), 0.025))
    P.append((sphere(E + Ff @ np.array([0.0, 0.035, -0.005]), 0.035), 0.02))             # elbow point
    P.append((ellipsoid(Fo(0.032, -0.02, 0.22), (0.054, 0.054, 0.15), Ff @ rot(0, 8, 0)), 0.022))  # brachioradialis
    P.append((ellipsoid(Fo(-0.028, -0.025, 0.3), (0.042, 0.042, 0.16), Ff), 0.016))      # flexors
    P.append((ellipsoid(Fo(0.01, 0.032, 0.3), (0.043, 0.036, 0.17), Ff), 0.016))           # extensors
    return P


def _sstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def pec_plate():
    """Pectorals as a thickness map laid on the ribcage: smooth into the clavicle at the top,
    a defined lower border rising from the sternum to the armpit, a groove at the sternum."""
    rib = ellipsoid((0, 0.015, 1.425), (0.214, 0.17, 0.205))

    def fn(X, Y, Z):
        ax = np.abs(X)
        z_low = 1.392 + 0.55 * np.maximum(ax - 0.015, 0) ** 1.25
        t = 0.027 * _sstep((Z - z_low) / 0.01 + 0.5) * _sstep((1.6 - Z) / 0.075) \
            * _sstep((ax - 0.006) / 0.014) * _sstep((0.245 - ax) / 0.08) \
            * (0.8 + 0.2 * np.exp(-((Z - 1.45) / 0.05) ** 2)) * _sstep((-Y - 0.0) / 0.06)
        return rib(X, Y, Z) - t
    return custom(fn, (-0.25, -0.24, 1.3), (0.25, 0.0, 1.66))


def torso_prims():
    """List of (prim, k, op) for neck, torso and both arms. op: 'add' | 'sub'."""
    P = []

    def add(p, k):
        P.append((p, k, "add"))

    def sub(p, k):
        P.append((p, k, "sub"))

    add(ellipsoid((0, 0.015, 1.425), (0.214, 0.17, 0.205)), 0.0)                           # ribcage
    add(ellipsoid((0, 0.0, 1.2), (0.152, 0.122, 0.17)), 0.09)                             # waist
    add(ellipsoid((0, 0.015, 1.04), (0.166, 0.13, 0.12)), 0.07)                           # pelvis
    add(ellipsoid((0, 0.055, 1.5), (0.2, 0.125, 0.14)), 0.06)                              # upper back
    add(round_cone((0, 0.03, 1.56), (0, 0.005, 1.78), 0.105, 0.088), 0.05)                  # neck
    for s in (-1, 1):
        # trapezius: neck to shoulder slope, and the back sheet
        add(round_cone((s * 0.04, 0.035, 1.74), (s * 0.205, 0.02, 1.625), 0.066, 0.05), 0.07)
        add(ellipsoid((s * 0.075, 0.095, 1.55), (0.11, 0.055, 0.13), rot(0, s * 20, 0)), 0.05)
        # sternocleidomastoid
        add(round_cone((s * 0.062, 0.02, 1.775), (s * 0.03, -0.07, 1.625), 0.018, 0.013), 0.03)
        # pectoralis major: thick slab, outer edge higher, defined lower border
        add(ellipsoid((s * 0.15, -0.09, 1.49), (0.06, 0.04, 0.05), rot(0, -s * 30, 0)), 0.04)   # pec into the armpit
        # abdominals: three rows + lower block, barely proud of the waist
        for i, (z, hx, hz) in enumerate(((1.335, 0.04, 0.033), (1.26, 0.041, 0.033), (1.186, 0.04, 0.033),
                                         (1.108, 0.036, 0.038))):
            add(round_box((s * 0.043, -0.104 + i * 0.002, z), (hx, 0.02, hz), 0.018, rot(0, 0, s * 3)), 0.014)
        add(ellipsoid((s * 0.1, -0.05, 1.19), (0.04, 0.06, 0.08), rot(0, s * 10, 0)), 0.07)     # obliques
        add(ellipsoid((s * 0.168, 0.055, 1.44), (0.065, 0.08, 0.13), rot(0, -s * 20, 0)), 0.06)     # lats
        add(round_cone((s * 0.036, 0.1, 1.08), (s * 0.034, 0.11, 1.45), 0.034, 0.028), 0.03)      # erectors
        add(ellipsoid((s * 0.105, 0.125, 1.48), (0.08, 0.045, 0.085), rot(0, s * 10, 0)), 0.04)      # scapula / infraspinatus
        for p, k in _arm_prims("l" if s > 0 else "r"):
            add(p, k)
    add(pec_plate(), 0.006)
    sub(round_cone((0, -0.133, 1.37), (0, -0.131, 1.08), 0.004, 0.004), 0.012)                   # linea alba
    sub(round_cone((0, 0.162, 1.1), (0, 0.168, 1.52), 0.01, 0.008), 0.016)                       # spine groove
    sub(ellipsoid((0, -0.124, 1.13), (0.006, 0.006, 0.009)), 0.004)                              # navel
    return P


def apply(f, prims):
    for p, k, op in prims:
        (f.add if op == "add" else f.sub)(p, k)
    return f


TORSO_BOX = ((-0.62, -0.42, 0.96), (0.62, 0.22, 1.8))


def build_torso(voxel=0.002):
    f = Field(*TORSO_BOX, voxel)
    return apply(f, torso_prims())


# ------------------------------------------------------------------ hands
FINGERS = {  # name: (knuckle x, knuckle z, length scale, base radius, spread deg)
    "index": (0.0205, 0.060, 1.00, 0.0098, 7.0),
    "middle": (0.0068, 0.063, 1.05, 0.0101, 1.0),
    "ring": (-0.0068, 0.0605, 0.98, 0.0097, -5.0),
    "pinky": (-0.0195, 0.0555, 0.80, 0.0088, -13.0),
}
SEGS = (0.024, 0.0165, 0.0135)
HAND_SCALE = 2.15


def _finger_points(base, spread, curls, scale):
    pts = [np.array(base)]
    d = np.array([math.sin(math.radians(spread)), 0.0, math.cos(math.radians(spread))])
    bend = 0.0
    for L, c in zip(SEGS, curls):
        bend += math.radians(c)
        dd = np.array([d[0] * math.cos(bend), math.sin(bend), d[2] * math.cos(bend)])
        pts.append(pts[-1] + dd / np.linalg.norm(dd) * L * scale)
    return pts


def hand_prims(curl, thumb_curl):
    """Canonical hand (palm normal +Y, fingers +Z, thumb +X), Juni's design made broader."""
    P = []
    P.append((round_cone((0, 0.001, -0.05), (0, 0.0, 0.004), 0.019, 0.0195), 0.012))
    P.append((round_box((0.0, 0.0005, 0.03), (0.032, 0.0135, 0.032), 0.011), 0.012))
    P.append((ellipsoid((0.017, 0.007, 0.018), (0.014, 0.011, 0.02)), 0.01))
    P.append((ellipsoid((-0.017, 0.006, 0.025), (0.012, 0.009, 0.024)), 0.01))
    tips = {}
    for name, (x, z, sc, r0, spread) in FINGERS.items():
        pts = _finger_points((x, -0.001, z), spread, curl[name], sc)
        radii = [r0, r0 * 0.88, r0 * 0.8, r0 * 0.74]
        for i in range(3):
            P.append((round_cone(pts[i], pts[i + 1], radii[i], radii[i + 1]), 0.006 if i == 0 else 0.0026))
        for i in (1, 2):                                   # knuckle bumps on the back (-Y)
            P.append((sphere(pts[i] - np.array([0, radii[i] * 0.35, 0]), radii[i] * 0.92), 0.003))
        P.append((sphere(pts[3] - unit(pts[3] - pts[2]) * radii[3] * 0.2, radii[3] * 1.02), 0.002))
        tips[name] = (pts, radii)
    tb = np.array([0.021, 0.006, 0.019])
    a0 = math.radians(thumb_curl)
    d1 = unit((0.75, 0.35 + 0.4 * math.sin(a0), 0.65))
    d2 = unit(d1 + np.array([-0.25, 0.45, 0.35]) * (0.4 + math.sin(a0)))
    t1 = tb + d1 * 0.028
    t2 = t1 + d2 * 0.021
    t3 = t2 + unit(d2 + np.array([-0.15, 0.3, 0.2])) * 0.017
    for a, b, ra, rb, k in ((tb, t1, 0.0115, 0.0093, 0.009), (t1, t2, 0.0093, 0.0082, 0.003), (t2, t3, 0.0082, 0.007, 0.0025)):
        P.append((round_cone(a, b, ra, rb), k))
    tips["thumb"] = ([tb, t1, t2, t3], [0.0115, 0.0093, 0.0082, 0.007])
    return P, tips


HAND_POSE = dict(curl={"index": (8, 12, 8), "middle": (10, 16, 10), "ring": (14, 20, 12), "pinky": (18, 24, 14)},
                 thumb_curl=4)


def hand_frame(side):
    """Columns: x = thumb side, y = palm normal, z = fingers. Palms open forward and a bit up."""
    s = 1 if side == "l" else -1
    E, W = J["elbow_" + side], J["wrist_" + side]
    z = unit(unit(W - E) + np.array([s * 0.15, -0.25, 0.1]))
    y = unit(np.array([s * 0.25, -0.75, 0.6]))            # palm faces forward-up-out
    y = unit(y - (y @ z) * z)
    x = np.cross(y, z)
    if x[0] * s > 0:                                     # thumb points outward from the body? flip so thumb is forward/out
        pass
    return np.stack([x, y, z], axis=1)


def build_hand(side, voxel=0.0008):
    R = hand_frame(side)
    # the canonical hand is right-handed (thumb +X); mirror for the other side
    if side == "r":
        R = R @ np.diag([-1, 1, 1])
    o = J["wrist_" + side] - unit(J["wrist_" + side] - J["elbow_" + side]) * 0.02
    prims, tips = hand_prims(**HAND_POSE)
    pl = [(placed(p, R, o, HAND_SCALE), k * HAND_SCALE) for p, k in prims]
    lo = np.min([p.lo for p, _ in pl], 0) - 0.02
    hi = np.max([p.hi for p, _ in pl], 0) + 0.02
    f = Field(lo, hi, voxel)
    for p, k in pl:
        f.add(p, k)
    nails = []
    for name, (pts, radii) in tips.items():
        a, b = pts[-2], pts[-1]
        d = unit(b - a)
        c = b - d * radii[-1] * 0.9 - np.array([0, radii[-1] * 0.75, 0])
        nails.append((c * HAND_SCALE) @ R.T + o)
    return f, np.array(nails)


# ------------------------------------------------------------------ legs (gear.py dresses them)
def leg_prims(side):
    s = 1 if side == "l" else -1
    Hh, K, A = J["hip_" + side], J["knee_" + side], J["ankle_" + side]
    Ft = limb_frame(Hh, K)
    Fs = limb_frame(K, A)
    P = [(round_cone(Hh + (s * 0.01, 0, 0.03), K, 0.105, 0.065), 0.04),
         (ellipsoid(Hh + Ft @ np.array([s * 0.01, -0.03, 0.22]), (0.08, 0.075, 0.19), Ft), 0.04),   # quads
         (ellipsoid(Hh + Ft @ np.array([0, 0.04, 0.2]), (0.075, 0.07, 0.18), Ft), 0.04),            # hamstrings
         (round_cone(K, A, 0.062, 0.04), 0.03),
         (ellipsoid(K + Fs @ np.array([0, 0.035, 0.13]), (0.055, 0.05, 0.12), Fs), 0.03),           # calf
         (sphere(K + (0, -0.03, 0), 0.05), 0.03)]                                                     # knee
    return P
