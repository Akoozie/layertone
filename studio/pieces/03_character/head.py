"""Head of the character: skull, face masses, eye sockets + lids, nose, mouth, ears, neck.

Everything is in world metres with the character facing -Y, built untilted; the
build rotates head, eyes, brows and hair together about the neck pivot afterwards.
"""
import math

import numpy as np

import sdf
from sdf import Field, custom, ellipsoid, round_cone, sphere

# ------------------------------------------------------------------ layout
HC = np.array([0.0, 0.012, 1.02])       # cranium centre
CRANIUM_R = 0.118
EYE_R = 0.026
EYE_SEP = 0.047                          # half distance between eye centres
EYE_Z = 0.988
EYE_Y = -0.0835
EYE_YAW = 7.0                            # deg, eyes face slightly outward
LID_T = 0.0052                           # lid thickness
UPPER_OPEN = 47.0                        # deg above the eye axis
LOWER_OPEN = 31.0                        # deg below
LID_INSET = 0.0016                      # pulls the eye corners in (narrower opening)
LID_TILT = 3.0                           # deg, outer corner up
NECK_PIVOT = np.array([0.0, 0.01, 0.885])
MOUTH_Z = 0.932
MOUTH_SURF = -0.115
MOUTH_W = 0.026


def eye_centres():
    return [np.array([s * EYE_SEP, EYE_Y, EYE_Z]) for s in (-1, 1)]


def eye_axis(side):
    """Unit forward axis of the right (-1) or left (+1) eye socket (not the gaze)."""
    a = math.radians(EYE_YAW) * side
    return np.array([math.sin(a), -math.cos(a), 0.0])


def _lid_prim(c, side, cut=False):
    """Eyelid shell around one eye: sphere of R + LID_T with an almond wedge cut out in front."""
    fwd = eye_axis(side)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    # tilt the lid hinge about the forward axis: outer corner (away from nose) up
    t = math.radians(LID_TILT) * (-side)
    hinge = right * math.cos(t) + up * math.sin(t)
    upv = np.cross(hinge, fwd)
    upv /= np.linalg.norm(upv)
    if upv[2] < 0:
        upv = -upv
    tu, tl = math.radians(UPPER_OPEN), math.radians(LOWER_OPEN)
    n_u = upv * math.cos(tu) - fwd * math.sin(tu)     # + above the upper lid line
    n_l = -upv * math.cos(tl) - fwd * math.sin(tl)    # + below the lower lid line
    R = EYE_R + LID_T
    k = 0.0018
    # eye corners: where both lid planes meet; the face cut must not reach past them
    A = np.array([[math.cos(tu), -math.sin(tu)], [-math.cos(tl), -math.sin(tl)]])
    uc, fc = np.linalg.solve(A, [-LID_INSET, -LID_INSET * 0.8])
    rc = math.sqrt(max(R * R - fc * fc - uc * uc, 0.0)) + 0.0006

    def fn(X, Y, Z):
        qx, qy, qz = X - c[0], Y - c[1], Z - c[2]
        shell = np.sqrt(qx * qx + qy * qy + qz * qz) - R
        du = qx * n_u[0] + qy * n_u[1] + qz * n_u[2] + LID_INSET
        dl = qx * n_l[0] + qy * n_l[1] + qz * n_l[2] + LID_INSET * 0.8
        opening = sdf.smax(du, dl, k)
        if cut:   # the opening wedge itself, out to R + 12 mm: carved out of the face
            r2 = qx * qx + qy * qy + qz * qz
            along = qx * fwd[0] + qy * fwd[1] + qz * fwd[2]
            rho = np.sqrt(np.maximum(r2 - along * along, 0.0)) - rc
            return sdf.smax(sdf.smax(opening, np.sqrt(r2) - (R + 0.007), k), rho, 0.002)
        return sdf.smax(shell, -opening, k)
    ext = R + (0.007 if cut else 0.0)
    return custom(fn, c - ext, c + ext)


def build(voxel=0.001):
    f = Field((-0.16, -0.16, 0.78), (0.16, 0.15, 1.16), voxel)
    # --- masses
    f.add(sphere(HC, CRANIUM_R))
    f.add(ellipsoid((0, -0.03, 0.975), (0.097, 0.085, 0.092)), k=0.04)           # face block
    for s in (-1, 1):
        f.add(ellipsoid((s * 0.053, -0.07, 0.958), (0.046, 0.038, 0.039)), k=0.035)  # cheeks, pushed up by the smile
    f.add(ellipsoid((0, -0.055, 0.918), (0.052, 0.046, 0.034)), k=0.035)         # jaw
    f.add(ellipsoid((0, -0.078, 0.903), (0.019, 0.017, 0.015)), k=0.02)          # chin
    f.add(round_cone((0, 0.016, 0.80), (0, 0.004, 0.93), 0.05, 0.044), k=0.04)   # neck, flaring into the collar
    # brow ridge, very soft
    for s in (-1, 1):
        f.add(ellipsoid((s * 0.04, -0.09, 1.02), (0.03, 0.014, 0.012), (0, 0, s * 10)), k=0.02)
    # --- eyes: socket then lids
    for s, c in zip((-1, 1), eye_centres()):
        f.sub(sphere(c, EYE_R + LID_T + 0.0008), k=0.004)
        f.sub(_lid_prim(c, s, cut=True), k=0.003)
    for s, c in zip((-1, 1), eye_centres()):
        f.add(_lid_prim(c, s), k=0.006)
    for s in (-1, 1):
        crease = lid_edge(s, True, 16, out=1.0)
        cc = eye_centres()[0 if s < 0 else 1]
        crease = cc + (crease - cc) * 1.18 + np.array([0, 0, 0.0035])
        for i in range(2, len(crease) - 3):
            f.sub(round_cone(crease[i], crease[i + 1], 0.0009, 0.0009), k=0.0022)
    # --- nose: small button with a soft bridge and nostril wings
    f.add(ellipsoid((0, -0.112, 0.962), (0.0125, 0.012, 0.011)), k=0.012)
    f.add(ellipsoid((0, -0.104, 0.978), (0.006, 0.008, 0.016)), k=0.012)
    for s in (-1, 1):
        f.add(ellipsoid((s * 0.009, -0.106, 0.958), (0.0065, 0.006, 0.0055)), k=0.006)
        f.sub(ellipsoid((s * 0.0062, -0.1145, 0.9535), (0.0022, 0.003, 0.0014), (0, 0, s * 25)), k=0.0025)
    # --- mouth: open friendly smile (D shape), lips rounded by the smooth cut
    surf = probe_front(f, 0.0, MOUTH_Z)
    global MOUTH_SURF
    MOUTH_SURF = surf
    f.add(ellipsoid((0, surf + 0.0010, MOUTH_Z + 0.0062), (0.021, 0.0042, 0.0034)), k=0.005)   # upper lip
    for s_ in (-1, 1):   # cupid's bow
        f.add(ellipsoid((s_ * 0.0045, surf + 0.0003, MOUTH_Z + 0.0068), (0.0055, 0.0032, 0.0026)), k=0.003)
    f.add(ellipsoid((0, surf + 0.0018, MOUTH_Z - 0.0162), (0.017, 0.0055, 0.0046)), k=0.006)  # lower lip, fuller
    f.sub(custom(lambda X, Y, Z: mouth_cavity(X, Y, Z, surf), (-0.035, surf - 0.02, MOUTH_Z - 0.025),
                 (0.035, surf + 0.03, MOUTH_Z + 0.022)), k=0.0025)
    # --- ears: shell, helix rim, bowl, lobe; lying back along the skull
    for s_ in (-1, 1):
        rot = (0, s_ * -12, s_ * -22)
        c = np.array([s_ * 0.111, 0.024, 0.984])
        f.add(ellipsoid(c, (0.009, 0.021, 0.028), rot), k=0.014)
        f.add(ellipsoid(c + np.array([s_ * 0.003, 0.003, 0.004]), (0.008, 0.02, 0.026), rot), k=0.003)
        f.sub(ellipsoid(c + np.array([s_ * 0.008, -0.001, 0.002]), (0.0055, 0.0135, 0.0185), rot), k=0.004)
        f.add(ellipsoid(c + np.array([s_ * 0.004, -0.004, -0.004]), (0.004, 0.008, 0.011), rot), k=0.004)  # antihelix
        f.add(ellipsoid(c + np.array([s_ * 0.001, -0.006, -0.024]), (0.006, 0.008, 0.008), rot), k=0.006)  # lobe
    return f


def probe_front(f, x, z, y0=-0.16, y1=0.05):
    """World y of the first surface hit marching from the front (-Y) at (x, z)."""
    ys = np.arange(y0, y1, f.voxel * 0.5)
    P = np.stack([np.full_like(ys, x), ys, np.full_like(ys, z)], 1)
    d = f.sample(P)
    i = int(np.argmax(d < 0))
    return float(ys[i])


def _lid_basis(side):
    fwd = eye_axis(side)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    t = math.radians(LID_TILT) * (-side)
    hinge = right * math.cos(t) + up * math.sin(t)
    upv = np.cross(hinge, fwd)
    upv /= np.linalg.norm(upv)
    if upv[2] < 0:
        upv = -upv
    tu, tl = math.radians(UPPER_OPEN), math.radians(LOWER_OPEN)
    n_u = upv * math.cos(tu) - fwd * math.sin(tu)
    n_l = -upv * math.cos(tl) - fwd * math.sin(tl)
    return fwd, hinge, n_u, n_l


def lid_edge(side, upper=True, n=40, out=1.0):
    """Polyline along the upper (or lower) lid edge of one eye, corner to corner."""
    c = eye_centres()[0 if side < 0 else 1]
    fwd, hinge, n_u, n_l = _lid_basis(side)
    Rl = (EYE_R + LID_T) * out
    nm, other, I, Io = (n_u, n_l, LID_INSET, LID_INSET * 0.8) if upper else (n_l, n_u, LID_INSET * 0.8, LID_INSET)
    w = np.cross(nm, hinge)
    w /= np.linalg.norm(w)
    if w @ fwd < 0:
        w = -w
    rho = math.sqrt(Rl * Rl - I * I)
    pts = []
    for th in np.linspace(0.0, math.pi, 400):
        q = -I * nm + rho * (math.cos(th) * hinge + math.sin(th) * w)
        if q @ other + Io <= 0:
            pts.append(c + q)
    pts = np.array(pts)
    idx = np.linspace(0, len(pts) - 1, n).round().astype(int)
    pts = pts[idx]
    if np.sign(pts[-1][0] - pts[0][0]) != side:   # order inner -> outer corner
        pts = pts[::-1]
    return pts


def features(f):
    """Brow and lash polylines (untilted head frame) with per-point radii."""
    out = {}
    for s in (-1, 1):
        pts, rad = [], []
        for t in np.linspace(0, 1, 14):
            x = s * (0.017 + 0.05 * t)
            z = 1.034 + 0.008 * math.sin(math.pi * (0.15 + 0.85 * t)) - 0.003 * t + (0.002 if s > 0 else 0.0) * math.sin(math.pi * t)
            y = probe_front(f, x, z) - 0.0006
            pts.append((x, y, z))
            rad.append(0.0052 * (1 - 0.72 * t) + 0.0008 * math.sin(math.pi * t))
        out[f"brow{s}"] = (np.array(pts), np.array(rad))
        up = lid_edge(s, True, 30, out=1.012)
        rad = 0.0009 + 0.0011 * np.linspace(0, 1, len(up)) ** 1.5
        rad[:3] *= np.array([0.4, 0.65, 0.85])
        flick = up[-1] + (up[-1] - up[-3]) * 1.6 + np.array([0, 0, 0.0015])
        out[f"lash{s}"] = (np.vstack([up, flick]), np.append(rad, 0.0002))
        lo = lid_edge(s, False, 24, out=1.006)
        out[f"lowlash{s}"] = (lo, 0.00035 * np.sin(np.linspace(0.3, 2.8, len(lo))) + 0.0001)
    return out


def mouth_lines(x):
    """Upper and lower lip lines (z) of the open smile at x; they meet at the corners."""
    return MOUTH_Z + 0.0035 + 9.0 * x * x, MOUTH_Z - 0.0135 + 34.2 * x * x


def mouth_cavity(X, Y, Z, surf):
    zu, zl = mouth_lines(X)
    dz = np.maximum(Z - zu, zl - Z) * 0.8
    dx = np.abs(X) - (MOUTH_W + 0.001)
    return sdf.smax(sdf.smax(dz, dx, 0.003), Y - (surf + 0.017), 0.004)


def mouth_parts(surf, voxel=0.0004):
    """Upper teeth and tongue fields, sitting inside the cavity."""
    teeth = Field((-0.035, surf - 0.01, MOUTH_Z - 0.02), (0.035, surf + 0.03, MOUTH_Z + 0.02), voxel)
    teeth.add(ellipsoid((0, surf + 0.0128, MOUTH_Z + 0.0035), (0.0225, 0.0122, 0.0062)))
    teeth.intersect(sdf.halfspace((0, 0, MOUTH_Z - 0.0012), (0, 0, -1)), k=0.0008)
    tongue = Field((-0.035, surf - 0.01, MOUTH_Z - 0.03), (0.035, surf + 0.035, MOUTH_Z + 0.01), voxel)
    tongue.add(ellipsoid((0, surf + 0.017, MOUTH_Z - 0.0125), (0.0165, 0.013, 0.005)))
    tongue.sub(ellipsoid((0, surf + 0.012, MOUTH_Z - 0.0075), (0.0015, 0.008, 0.0012)), k=0.002)
    return teeth, tongue
