"""Body parts as SDF fields: hands, legs, hoodie, shorts, socks, sneakers, hair.

Each builder returns a Field; character.py meshes them and caches the arrays.
"""
import math

import numpy as np

import head
import sdf
from pose import FEET, HEAD_ROT, J, hand_frame, unit
from sdf import Field, custom, ellipsoid, round_box, round_cone, sphere, torus

RNG = np.random.default_rng(7)


# ------------------------------------------------------------------ helpers
def _wave_noise(n, scale, amp, seed):
    """Sum of random plane waves: a cheap smooth 3D noise (metres in, metres out)."""
    r = np.random.default_rng(seed)
    dirs = r.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    freqs = (2 * math.pi / scale) * r.uniform(0.6, 1.6, n)
    phase = r.uniform(0, 2 * math.pi, n)
    amps = amp * r.uniform(0.5, 1.0, n) / math.sqrt(n)

    def fn(X, Y, Z):
        out = np.zeros_like(X)
        for d, f, p, a in zip(dirs, freqs, phase, amps):
            out += a * np.sin(f * (X * d[0] + Y * d[1] + Z * d[2]) + p)
        return out
    return fn


def _seg_coord(X, Y, Z, a, b):
    """Parameter t along segment a->b and radial distance from it."""
    a, b = np.asarray(a), np.asarray(b)
    ab = b - a
    L2 = ab @ ab
    px, py, pz = X - a[0], Y - a[1], Z - a[2]
    t = (px * ab[0] + py * ab[1] + pz * ab[2]) / L2
    return t


def head_rot():
    x, y, z = (math.radians(d) for d in HEAD_ROT)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


# ------------------------------------------------------------------ hands
FINGERS = {  # name: (knuckle x, knuckle z, length scale, base radius, spread deg)
    "index": (0.0205, 0.060, 1.00, 0.0089, 6.0),
    "middle": (0.0068, 0.063, 1.06, 0.0091, 1.0),
    "ring": (-0.0068, 0.0605, 0.98, 0.0087, -4.0),
    "pinky": (-0.0195, 0.0555, 0.80, 0.0078, -11.0),
}
SEGS = (0.024, 0.0165, 0.0135)


def _finger_points(base, spread, curls, scale):
    """Knuckle -> tip polyline in canonical hand space (palm +Y, fingers +Z, thumb +X)."""
    pts = [np.array(base)]
    d = np.array([math.sin(math.radians(spread)), 0.0, math.cos(math.radians(spread))])
    bend = 0.0
    for L, c in zip(SEGS, curls):
        bend += math.radians(c)
        # curl rotates the direction toward the palm (+Y) about the knuckle axis
        dd = np.array([d[0] * math.cos(bend), math.sin(bend), d[2] * math.cos(bend)])
        pts.append(pts[-1] + dd / np.linalg.norm(dd) * L * scale)
    return pts


def hand_prims(curl, thumb_curl, spread_mul=1.0):
    """Canonical (local) prims of one hand. curl: dict finger -> 3 joint angles (deg)."""
    P = []
    P.append((round_cone((0, 0.001, -0.05), (0, 0.0, 0.004), 0.0175, 0.0185), 0.012))         # wrist
    P.append((round_box((0.0, 0.0005, 0.03), (0.0305, 0.0125, 0.032), 0.011), 0.012))        # palm
    P.append((ellipsoid((0.016, 0.006, 0.018), (0.013, 0.010, 0.02), (0, 0, 0)), 0.01))      # thenar pad
    P.append((ellipsoid((-0.016, 0.006, 0.025), (0.011, 0.008, 0.024)), 0.01))               # outer pad
    tips = {}
    for name, (x, z, sc, r0, spread) in FINGERS.items():
        pts = _finger_points((x, -0.001, z), spread * spread_mul, curl[name], sc)
        radii = [r0, r0 * 0.9, r0 * 0.82, r0 * 0.76]
        for i in range(3):
            P.append((round_cone(pts[i], pts[i + 1], radii[i], radii[i + 1]), 0.006 if i == 0 else 0.0028))
        P.append((sphere(pts[3] - unit(pts[3] - pts[2]) * radii[3] * 0.2, radii[3] * 1.02), 0.002))
        tips[name] = (pts, radii)
    # thumb: from the base of the palm, out to +X and forward
    tb = np.array([0.021, 0.006, 0.019])
    a0 = math.radians(thumb_curl)
    d1 = unit((0.75, 0.35 + 0.4 * math.sin(a0), 0.65))
    d2 = unit(d1 + np.array([-0.25, 0.45, 0.35]) * (0.4 + math.sin(a0)))
    t1 = tb + d1 * 0.027
    t2 = t1 + d2 * 0.021
    t3 = t2 + unit(d2 + np.array([-0.15, 0.3, 0.2])) * 0.016
    P.append((round_cone(tb, t1, 0.0105, 0.0085), 0.009))
    P.append((round_cone(t1, t2, 0.0085, 0.0074), 0.003))
    P.append((round_cone(t2, t3, 0.0074, 0.0064), 0.0025))
    tips["thumb"] = ([tb, t1, t2, t3], [0.0105, 0.0085, 0.0074, 0.0064])
    return P, tips


def _place(prim, R, origin):
    """Wrap a canonical prim so it is evaluated in a placed (rotated, maybe mirrored) frame."""
    R = np.asarray(R)
    o = np.asarray(origin)

    def fn(X, Y, Z):
        dx, dy, dz = X - o[0], Y - o[1], Z - o[2]
        lx = dx * R[0, 0] + dy * R[1, 0] + dz * R[2, 0]
        ly = dx * R[0, 1] + dy * R[1, 1] + dz * R[2, 1]
        lz = dx * R[0, 2] + dy * R[1, 2] + dz * R[2, 2]
        return prim(lx, ly, lz)
    corners = np.array([[x, y, z] for x in (prim.lo[0], prim.hi[0]) for y in (prim.lo[1], prim.hi[1])
                        for z in (prim.lo[2], prim.hi[2])])
    w = corners @ R.T + o
    return custom(fn, w.min(0), w.max(0))


HAND_POSES = {
    "r": dict(curl={"index": (4, 6, 4), "middle": (5, 7, 5), "ring": (8, 9, 6), "pinky": (12, 12, 8)},
              thumb_curl=5, spread_mul=1.6),
    "l": dict(curl={"index": (10, 15, 8), "middle": (18, 25, 12), "ring": (26, 35, 16), "pinky": (34, 45, 20)},
              thumb_curl=14, spread_mul=0.45),
}


def build_hand(side, voxel=0.0006):
    R = hand_frame(side)
    o = J["wrist_" + side]
    prims, tips = hand_prims(**HAND_POSES[side])
    placed = [(_place(p, R, o), k) for p, k in prims]
    lo = np.min([p.lo for p, _ in placed], 0) - 0.01
    hi = np.max([p.hi for p, _ in placed], 0) + 0.01
    f = Field(lo, hi, voxel)
    for p, k in placed:
        f.add(p, k)
    # knuckle creases on the back of the fingers (-Y side) and nail beds, via small subtractions
    for name, (pts, radii) in tips.items():
        if name == "thumb":
            continue
        for i in (1, 2):
            c = pts[i] - np.array([0, radii[i] * 0.95, 0])
            f.sub(_place(sphere(c, radii[i] * 0.22), R, o), k=0.0015)
    nails = []
    for name, (pts, radii) in tips.items():
        a, b = pts[-2], pts[-1]
        d = unit(b - a)
        c = b - d * radii[-1] * 0.9 - np.array([0, radii[-1] * 0.75, 0])
        nails.append(c @ R.T + o)
    return f, np.array(nails)


# ------------------------------------------------------------------ legs
def build_legs(voxel=0.0012):
    f = Field((-0.17, -0.12, 0.03), (0.15, 0.08, 0.47), voxel)
    for s in ("l", "r"):
        hip, knee, ank = J["hip_" + s], J["knee_" + s], J["ankle_" + s]
        f.add(round_cone(hip, knee, 0.05, 0.037), k=0.01)
        f.add(sphere(knee + np.array([0, -0.002, 0]), 0.0345), k=0.014)
        f.add(round_cone(knee, ank, 0.035, 0.024), k=0.01)
        calf = knee + (ank - knee) * 0.3 + np.array([0, 0.012, 0])
        f.add(ellipsoid(calf, (0.034, 0.032, 0.06)), k=0.03)
        f.add(sphere(knee + np.array([0, -0.024, 0.004]), 0.012), k=0.012)  # kneecap
    return f


def build_socks(voxel=0.0012):
    f = Field((-0.17, -0.12, 0.03), (0.15, 0.08, 0.27), voxel)
    for s in ("l", "r"):
        knee, ank = J["knee_" + s], J["ankle_" + s]
        top = knee + (ank - knee) * 0.32
        f.add(round_cone(top, ank - np.array([0, 0, 0.02]), 0.0365, 0.0275), k=0.01)
        calf = knee + (ank - knee) * 0.3 + np.array([0, 0.012, 0])
        f.add(ellipsoid(calf, (0.0355, 0.0335, 0.06)), k=0.03)
        f.add(torus(top, 0.034, 0.0045, frame_of(knee - ank)), k=0.004)  # ribbed cuff roll
        f.intersect(sdf.halfspace((0, 0, top[2] + 0.004), (0, 0, 1)), k=0.002)
    return f


def frame_of(axis):
    return sdf.frame(axis)


# ------------------------------------------------------------------ sneakers
def build_shoes(voxel=0.001):
    """Chunky kid sneakers: pill-shaped cupsole with a toe bumper, lofted upper, padded collar."""
    f_up = Field((-0.2, -0.17, -0.005), (0.16, 0.1, 0.13), voxel)
    f_sole = Field((-0.2, -0.17, -0.005), (0.16, 0.1, 0.06), voxel)
    laces = []
    for s, (jn, turn) in FEET.items():
        ank = J[jn]
        a = math.radians(-90 + turn)
        fwd = np.array([math.cos(a), math.sin(a), 0.0])
        side = np.array([-fwd[1], fwd[0], 0.0])
        heel_c = np.array([ank[0], ank[1], 0.0]) - fwd * 0.012
        toe_c = heel_c + fwd * 0.118
        up = np.array([0, 0, 1.0])
        # cupsole: footprint pill (heel r 31 mm, toe r 35 mm), 24 mm tall, slightly sloped walls
        pill = round_cone(heel_c + up * 0.012, toe_c + up * 0.012, 0.031, 0.035)
        slab = custom(lambda X, Y, Z: np.abs(Z - 0.0125) - 0.0125, heel_c - 0.1, heel_c + 0.2)
        f_sole.add(custom(lambda X, Y, Z, p=pill, q=slab: sdf.smax(p(X, Y, Z), q(X, Y, Z), 0.006),
                          np.minimum(heel_c, toe_c) - 0.05, np.maximum(heel_c, toe_c) + 0.05))
        f_sole.add(ellipsoid(toe_c + fwd * 0.006 + up * 0.022, (0.031, 0.016, 0.026), np.stack([side, up, fwd], 1)), k=0.008)
        for z in (0.007,):
            f_sole.sub(custom(lambda X, Y, Z, z=z: np.abs(Z - z) - 0.0009, heel_c - 0.1, heel_c + 0.2), k=0.0012)
        # upper: heel counter, quarter, vamp, toe box
        Rf = np.stack([side, up, fwd], 1)   # local x = side, y = up, z = along the foot
        f_up.add(ellipsoid(heel_c + up * 0.05 + fwd * 0.004, (0.029, 0.047, 0.034), Rf), k=0.0)
        f_up.add(ellipsoid(heel_c + up * 0.042 + fwd * 0.055, (0.031, 0.04, 0.06), Rf), k=0.03)
        f_up.add(ellipsoid(toe_c + up * 0.03 - fwd * 0.004, (0.032, 0.026, 0.04), Rf), k=0.03)
        collar_c = np.array([ank[0], ank[1], 0.092]) - fwd * 0.006
        f_up.add(torus(collar_c, 0.0275, 0.0058, sdf.frame((0.0, 0.18, 1.0))), k=0.016)        # padded collar
        f_up.sub(round_cone(collar_c - up * 0.04, collar_c + up * 0.05, 0.026, 0.027), k=0.006)
        f_up.add(ellipsoid(collar_c + fwd * 0.03 + up * 0.002, (0.019, 0.01, 0.03),
                           np.stack([side, unit(up - fwd * 0.6), unit(fwd + up * 0.6)], 1)), k=0.008)  # tongue
        f_up.intersect(sdf.halfspace((0, 0, 0.021), (0, 0, -1)), k=0.0)
        for i in range(4):
            p = heel_c + fwd * (0.052 + i * 0.016)
            zt = 0.09 - i * 0.0078
            laces.append([p - side * 0.017 + up * (zt - 0.003), p + up * (zt + 0.0035),
                          p + side * 0.017 + up * (zt - 0.003)])
    return f_up, f_sole, laces


# ------------------------------------------------------------------ shorts
def build_shorts(voxel=0.0015):
    f = Field((-0.18, -0.12, 0.34), (0.17, 0.12, 0.6), voxel)
    f.add(ellipsoid((0, 0.008, 0.535), (0.118, 0.092, 0.07)), k=0.0)
    for s in ("l", "r"):
        hip, knee = J["hip_" + s], J["knee_" + s]
        end = hip + (knee - hip) * 0.62
        f.add(round_cone(hip - np.array([0, 0, 0.005]), end, 0.061, 0.059), k=0.04)
        # rolled hem: torus at the end of each leg
        f.add(torus(end, 0.058, 0.0075, frame_of(knee - hip)), k=0.005)
        f.sub(halfplane_below(end, knee - hip), k=0.003)
    f.displace(_wave_noise(14, 0.06, 0.0018, 3))
    for s in ("l", "r"):   # outer side seams and a front fly seam
        hip, knee = J["hip_" + s], J["knee_" + s]
        sg = np.sign(hip[0])
        a, b = hip + np.array([sg * 0.06, 0, 0.03]), hip + (knee - hip) * 0.6 + np.array([sg * 0.058, 0, 0])
        f.sub(round_cone(a, b, 0.0011, 0.0011), k=0.0016)
    f.sub(round_cone((0.01, -0.092, 0.565), (0.0, -0.09, 0.505), 0.001, 0.001), k=0.0015)
    return f


def halfplane_below(p, axis):
    """Region beyond p along axis (to cut a tube end square)."""
    n = unit(axis)
    p = np.asarray(p)
    return custom(lambda X, Y, Z: -((X - p[0]) * n[0] + (Y - p[1]) * n[1] + (Z - p[2]) * n[2] - 0.003),
                  p - 0.1, p + 0.1)


# ------------------------------------------------------------------ hoodie
def _rib(axis_c, axis, n, amp):
    """Rib-knit grooves running along `axis` (n ribs around the circumference)."""
    R = sdf.frame(axis)
    c = np.asarray(axis_c)

    def fn(X, Y, Z):
        dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
        lx = dx * R[0, 0] + dy * R[1, 0] + dz * R[2, 0]
        ly = dx * R[0, 1] + dy * R[1, 1] + dz * R[2, 1]
        return amp * np.sin(np.arctan2(ly, lx) * n)
    return fn


def build_hoodie(voxel=0.0015):
    f = Field((-0.36, -0.15, 0.47), (0.28, 0.2, 0.94), voxel)
    f.add(ellipsoid((0, 0.008, 0.715), (0.135, 0.098, 0.12)), k=0.0)                 # chest
    f.add(ellipsoid((0, 0.0, 0.615), (0.134, 0.106, 0.105)), k=0.05)                 # belly, roomy
    f.add(ellipsoid((0, 0.004, 0.535), (0.143, 0.111, 0.075)), k=0.04)               # hem area clears the shorts
    for s in ("l", "r"):
        sh, el, wr = J["shoulder_" + s], J["elbow_" + s], J["wrist_" + s]
        f.add(sphere(sh, 0.058), k=0.04)
        f.add(round_cone(sh, el, 0.052, 0.045), k=0.03)
        f.add(sphere(el, 0.046), k=0.02)
        cuff = wr + unit(el - wr) * 0.034
        f.add(round_cone(el, cuff, 0.045, 0.04), k=0.02)
        f.add(round_cone(cuff, wr + unit(wr - el) * 0.003, 0.0265, 0.0255), k=0.01)  # 3.5 cm ribbed cuff
    # collar roll + folded-down hood: a cup-shaped double layer lying on the upper back
    f.add(torus((0, 0.016, 0.826), 0.056, 0.019, (12, 0, 0)), k=0.03)
    # folded-down hood: a thick U-shaped roll from the eyelets, over the shoulders, down the back
    u = [(0.045, -0.062, 0.808), (0.07, -0.02, 0.83), (0.083, 0.035, 0.822), (0.078, 0.085, 0.79),
         (0.058, 0.118, 0.738), (0.03, 0.134, 0.69), (0.0, 0.138, 0.675)]
    path = [np.array(p) for p in u] + [np.array((-p[0], p[1], p[2])) for p in reversed(u[:-1])]
    radii = [0.014, 0.018, 0.021, 0.022, 0.021, 0.02, 0.02, 0.02, 0.021, 0.022, 0.021, 0.018, 0.014]
    for i in range(len(path) - 1):
        f.add(round_cone(path[i], path[i + 1], radii[i], radii[i + 1]), k=0.012)
    f.add(ellipsoid((0, 0.098, 0.755), (0.07, 0.03, 0.06), (-20, 0, 0)), k=0.03)     # hood fabric inside the U
    for i in range(len(path) - 1):    # fold line along the top of the roll
        a_, b_ = path[i] + np.array([0, 0, radii[i] * 0.9]), path[i + 1] + np.array([0, 0, radii[i + 1] * 0.9])
        f.sub(round_cone(a_, b_, 0.0013, 0.0013), k=0.003)
    f.sub(round_cone((0, 0.012, 0.79), (0, 0.004, 0.95), 0.0485, 0.0485), k=0.008)    # neck hole
    # hem cut + 4 cm ribbed band, slightly pinched in
    f.intersect(sdf.halfspace((0, 0, 0.5), (0, 0, -1)), k=0.004)
    band = lambda X, Y, Z: np.clip(1 - np.abs(Z - 0.52) / 0.02, 0, 1) ** 0.3
    f.displace(lambda X, Y, Z: band(X, Y, Z) * (0.0025 + 0.0006 * np.sin(np.arctan2(Y, X) * 110)),
               region=((-0.15, -0.15, 0.49), (0.15, 0.15, 0.545)))
    # kangaroo pocket: raised 3.5 mm panel with slanted side openings
    def pocket(X, Y, Z):
        w = 0.078 - (Z - 0.555) * 0.4
        panel = np.maximum(np.maximum(np.abs(X) - w, np.abs(Z - 0.6) - 0.045),
                           ellipsoid((0, 0.0, 0.615), (0.1375, 0.1095, 0.1085))(X, Y, Z))
        return panel
    f.add(custom(pocket, (-0.12, -0.13, 0.54), (0.12, -0.02, 0.66)), k=0.0015)
    for sg in (-1, 1):
        for i in range(6):
            z0 = 0.575 + i * 0.01
            x0 = sg * (0.078 - (z0 - 0.555) * 0.4 - 0.0045)
            x1 = sg * (0.078 - (z0 + 0.01 - 0.555) * 0.4 - 0.0045)
            f.sub(round_cone((x0, -0.112 + abs(x0) * 0.25, z0), (x1, -0.112 + abs(x1) * 0.25, z0 + 0.01),
                             0.0012, 0.0012), k=0.0015)
    # folds: soft drape on the body, a few vertical folds above the hem
    f.displace(_wave_noise(14, 0.14, 0.0011, 11))
    for xs in (-0.06, 0.035, 0.09):   # three soft folds gathering above the hem band
        f.sub(ellipsoid((xs, -0.112, 0.565), (0.006, 0.012, 0.03), (0, 0, 0)), k=0.012)
    for s in ("l", "r"):
        sh, el, wr = J["shoulder_" + s], J["elbow_" + s], J["wrist_" + s]
        crook = unit(unit(sh - el) + unit(wr - el))
        noise = _wave_noise(10, 0.06, 0.0022, 20 + int(sh[0] > 0))

        def sleeve_folds(X, Y, Z, el=el, wr=wr, sh=sh, crook=crook, noise=noise):
            t1 = _seg_coord(X, Y, Z, el, wr)
            t2 = _seg_coord(X, Y, Z, sh, el)
            dot = (X - el[0]) * crook[0] + (Y - el[1]) * crook[1] + (Z - el[2]) * crook[2]
            inner = np.clip(dot / 0.035 + 0.3, 0, 1)
            near = np.exp(-((np.sqrt((X - el[0]) ** 2 + (Y - el[1]) ** 2 + (Z - el[2]) ** 2)) / 0.06) ** 2)
            rings = 0.0032 * inner * near * np.sin(np.where(dot > 0, t1, -t2) * 38.0)
            return rings + noise(X, Y, Z) * np.clip(1.2 - near, 0, 1)
        lo = np.minimum(np.minimum(sh, el), wr) - 0.07
        hi = np.maximum(np.maximum(sh, el), wr) + 0.07
        f.displace(sleeve_folds, region=(lo, hi))
        cuff = wr + unit(el - wr) * 0.034
        f.displace(_rib(wr, wr - el, 40, 0.0005),
                   region=(np.minimum(cuff, wr) - 0.03, np.maximum(cuff, wr) + 0.03))
    return f


def star_points(c, normal, r_out, r_in, n=5):
    up = np.array([0, 0, 1.0])
    x = unit(np.cross(up, normal))
    y = unit(np.cross(normal, x))
    pts = []
    for i in range(2 * n):
        r = r_out if i % 2 == 0 else r_in
        a = math.pi / 2 + i * math.pi / n
        pts.append(c + x * r * math.cos(a) + y * r * math.sin(a))
    return pts


# ------------------------------------------------------------------ hair (untilted head frame)
_BUN_DIRS = [unit(np.array((s * 0.07, 0.018, 0.102))) for s in (-1, 1)]
BUNS = [head.HC + d * (head.CRANIUM_R + 0.05) for d in _BUN_DIRS]
BUN_R = 0.043


def _lock(f, path, widths, thick, k=0.004):
    """A broad, flat lock of hair: flattened ellipsoids along a path, thin along the skull normal."""
    path = np.asarray(path)
    for i in range(len(path)):
        a = path[max(i - 1, 0)]
        b = path[min(i + 1, len(path) - 1)]
        along = unit(b - a)
        nrm = unit(path[i] - head.HC)
        across = unit(np.cross(nrm, along))
        nrm = unit(np.cross(along, across))
        step = np.linalg.norm(b - a) / (2 if 0 < i < len(path) - 1 else 1)
        Rm = np.stack([across, nrm, along], 1)
        f.add(ellipsoid(path[i], (widths[i], thick[i], max(step * 0.9, 0.004)), Rm), k=k)


def build_hair(voxel=0.0009):
    f = Field((-0.18, -0.15, 0.86), (0.18, 0.17, 1.24), voxel)
    HC, R = head.HC, head.CRANIUM_R

    def on_skull(az, el, lift):
        d = np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
        return HC + d * (R + lift)
    f.add(sphere(HC + np.array([0, 0.004, 0.004]), R + 0.0075), k=0.0)
    face = ellipsoid((0, -0.118, 0.955), (0.112, 0.09, 0.104))
    f.sub(face, k=0.012)
    for s in (-1, 1):
        f.sub(ellipsoid((s * 0.12, 0.018, 0.965), (0.04, 0.034, 0.045)), k=0.012)
    f.sub(ellipsoid((0, 0.08, 0.882), (0.078, 0.06, 0.045)), k=0.02)
    # a few wide, shallow clump channels sweeping up into the buns (no thin slits)
    rng = np.random.default_rng(5)
    for i in range(22):
        th = rng.uniform(-0.9, 0.9) if i < 8 else rng.uniform(1.3, 4.98)
        el = 0.25 + 0.2 * rng.uniform() if i < 8 else -0.3 + 0.3 * rng.uniform()
        start = HC + unit((math.sin(th) * 1.05, -math.cos(th) * 0.9, el)) * (R + 0.008)
        bun = BUNS[0] if start[0] < 0 else BUNS[1]
        pts = [HC + unit(start * (1 - t) + bun * t - HC) * (R + 0.0125) for t in np.linspace(0, 0.75, 7)]
        for j in range(len(pts) - 1):
            f.sub(round_cone(pts[j], pts[j + 1], 0.0042, 0.0042), k=0.006)
    # fringe: five broad flat locks from a side part, overlapping down to her right brow
    for i in range(5):
        a0, a1 = 0.34 - 0.07 * i, 0.05 - 0.13 * i
        e0, e1 = 0.98 - 0.05 * i, 0.30 + 0.02 * i
        n = 9
        path, widths, thick = [], [], []
        for t in np.linspace(0, 1, n):
            tt = t ** 0.85
            path.append(on_skull(a0 + (a1 - a0) * tt, e0 + (e1 - e0) * t, 0.006 + 0.006 * math.sin(math.pi * t) - 0.002 * i * t))
            widths.append(0.019 * (1 - t) ** 0.6 + 0.003)
            thick.append(0.0055 * (1 - 0.6 * t) + 0.0015)
        _lock(f, path, widths, thick, k=0.0035)
    # loose locks in front of the ears: one smooth S-curve each
    for s in (-1, 1):
        path = [np.array((s * 0.097, -0.035, 1.035)), np.array((s * 0.107, -0.047, 1.0)),
                np.array((s * 0.103, -0.054, 0.965)), np.array((s * 0.106, -0.058, 0.935)),
                np.array((s * 0.1, -0.064, 0.915))]
        widths = [0.009, 0.0085, 0.007, 0.005, 0.0025]
        thick = [0.0045, 0.0045, 0.004, 0.0032, 0.002]
        _lock(f, path, widths, thick, k=0.003)
    # buns: a gathered neck, then a rope of hair coiled 2.5 turns into a dome
    for d, b in zip(_BUN_DIRS, BUNS):
        f.add(round_cone(HC + d * (R + 0.002), HC + d * (R + 0.022), 0.03, 0.026), k=0.01)
        Rm = sdf.frame(d)
        f.add(sphere(b, BUN_R * 0.62), k=0.01)
        pts, radii = [], []
        for t in np.linspace(0, 1, 60):
            ang = t * 2.5 * 2 * math.pi
            rad = BUN_R * (0.72 - 0.62 * t)
            h = BUN_R * (-0.35 + 0.95 * math.sin(t * math.pi / 2))
            lp = np.array([rad * math.cos(ang), rad * math.sin(ang), h])
            pts.append(b + Rm @ lp)
            radii.append(BUN_R * (0.36 - 0.12 * t))
        for j in range(len(pts) - 1):
            f.add(round_cone(pts[j], pts[j + 1], radii[j], radii[j + 1]), k=0.003)
    return f


def bun_ties():
    """Hair-tie ring centres/axes/radius where each bun meets the head (untilted frame)."""
    out = []
    for d, b in zip(_BUN_DIRS, BUNS):
        c = head.HC + d * (head.CRANIUM_R + 0.017)
        out.append((c, d))
    return out
