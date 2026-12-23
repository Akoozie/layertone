"""Clothes and armour, built on the body's own distance field so they sit on its surface.

Each piece = a shell of the body field (between two offsets) intersected with a region
(a slab, a sphere, a band along a limb), all in SDF, then meshed. Pieces: leather pants
with folds, boots with soles and cuffs, belt and buckle, chest strap with buckle and
shoulder boss, layered pauldron on his right shoulder, bracers, knee plates, rivets.
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "03_character"))
from sdf import Field, custom, ellipsoid, round_box, round_cone, smax, smin, sphere, torus  # noqa: E402

import anatomy  # noqa: E402
from anatomy import leg_prims, rot  # noqa: E402
from pose import J, limb_frame, unit  # noqa: E402

RNG = np.random.default_rng(5)


def wave_noise(n, scale, amp, seed, aniso=(1, 1, 1)):
    r = np.random.default_rng(seed)
    dirs = r.normal(size=(n, 3)) * np.asarray(aniso, float)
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


def body_field(lo, hi, voxel, legs=False):
    f = Field(lo, hi, voxel)
    anatomy.apply(f, anatomy.torso_prims())
    if legs:
        for s in ("l", "r"):
            for p, k in leg_prims(s):
                f.add(p, k)
    return f


def shell_of(d, t0, t1):
    """Region between offsets t0 < t1 of a distance field d."""
    return np.maximum(d - t1, t0 - d)


def grid(f):
    return np.meshgrid(*f.axes, indexing="ij")


class Out:
    def __init__(self, lo, hi, voxel):
        self.f = Field(lo, hi, voxel)


# ------------------------------------------------------------------ pants + boots
def build_pants(voxel=0.002):
    lo, hi = (-0.34, -0.24, 0.3), (0.34, 0.24, 1.16)
    f = body_field(lo, hi, voxel, legs=True)
    X, Y, Z = grid(f)
    d = f.d
    folds = wave_noise(24, 0.1, 0.0028, 3, aniso=(0.4, 0.4, 1.6))(X, Y, Z)      # mostly horizontal folds
    fine = wave_noise(16, 0.04, 0.0006, 4)(X, Y, Z)
    bunch = np.zeros_like(X)
    for s in ("l", "r"):
        K, A = J["knee_" + s], J["ankle_" + s]
        for c, w, amp in ((K + (0, 0.04, 0), 0.06, 0.004), (A + (0, 0, 0.32), 0.06, 0.006)):
            r2 = ((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) / w ** 2
            bunch += amp * np.exp(-r2) * np.sin(Z * 2 * math.pi / 0.03) ** 2
    pd = d - 0.014 - folds - fine - bunch
    pd = smax(pd, Z - 1.125, 0.004)
    pd = smax(pd, 0.38 - Z, 0.004)
    out = Field(lo, hi, voxel)
    out.d = pd.astype(np.float32)
    for s in (-1, 1):            # side thigh pockets
        side = "l" if s > 0 else "r"
        c = J["hip_" + side] + (s * 0.075, 0.01, -0.22)
        out.add(round_box(c, (0.012, 0.05, 0.065), 0.01, rot(0, s * 8, 0)), 0.006)
    return out


def boot_prims(side):
    s = 1 if side == "l" else -1
    K, A, T = J["knee_" + side], J["ankle_" + side], J["toe_" + side]
    P = [(round_cone(A + (0, 0, 0.33), A + (0, 0.005, 0.04), 0.068, 0.058), 0.03),
         (ellipsoid(A + (0, 0.035, 0.22), (0.06, 0.06, 0.12)), 0.03),                    # calf volume
         (round_box((A[0] + s * 0.005, -0.06, 0.06), (0.057, 0.13, 0.05), 0.04, rot(0, 0, -s * 6)), 0.03),
         (ellipsoid((T[0] - s * 0.005, T[1] + 0.03, 0.055), (0.06, 0.07, 0.045)), 0.03)]  # toe box
    return P


def build_boots(voxel=0.0018):
    up = Field((-0.3, -0.3, 0.0), (0.3, 0.15, 0.46), voxel)
    for s in ("l", "r"):
        for p, k in boot_prims(s):
            up.add(p, k)
    X, Y, Z = grid(up)
    up.d = up.d - wave_noise(18, 0.05, 0.0035, 8, aniso=(0.5, 0.5, 1.5))(X, Y, Z) * (Z > 0.12)
    up.d = smax(up.d, Z - 0.42, 0.003)
    up.d = smax(up.d, 0.028 - Z, 0.002)
    sole = Field((-0.3, -0.3, 0.0), (0.3, 0.15, 0.06), voxel)
    for s in ("l", "r"):
        A, T = J["ankle_" + s], J["toe_" + s]
        sg = 1 if s == "l" else -1
        sole.add(round_box((A[0] + sg * 0.005, -0.06, 0.018), (0.064, 0.145, 0.018), 0.012, rot(0, 0, -sg * 6)), 0.0)
        sole.add(ellipsoid((T[0] - sg * 0.005, T[1] + 0.025, 0.018), (0.066, 0.08, 0.018)), 0.01)
    # cuffs: thick folded band at the top + a strap lower down
    cuff = Field((-0.3, -0.15, 0.2), (0.3, 0.2, 0.46), voxel)
    for s in ("l", "r"):
        A = J["ankle_" + s]
        for z0, z1, t in ((0.36, 0.43, 0.012), (0.24, 0.27, 0.008)):
            c = Field((-0.3, -0.15, 0.2), (0.3, 0.2, 0.46), voxel)
            for p, k in boot_prims(s):
                c.add(p, k)
            X, Y, Z = grid(c)
            reg = np.maximum(z0 - Z, Z - z1)
            cuff.d = smin(cuff.d, smax(shell_of(c.d, -0.004, t), reg, 0.003), 0.002)
    return up, sole, cuff


# ------------------------------------------------------------------ torso gear
STRAP_N = unit(np.array([0.51, 0.0, 0.36]))
STRAP_P = np.array([-0.165, 0.0, 1.64])
STRAP_HALF = 0.03


def strap_frame():
    """Point on the strap at the front of the chest and its along/across directions."""
    along = unit(np.cross(STRAP_N, (0, 1, 0)))
    return along


def build_belt_and_strap(voxel=0.0015):
    lo, hi = (-0.42, -0.26, 1.02), (0.42, 0.24, 1.72)
    f = body_field(lo, hi, voxel)
    X, Y, Z = grid(f)
    d = f.d
    # belt: wide band at the top of the pants
    belt = smax(shell_of(d, 0.006, 0.02), np.maximum(1.085 - Z, Z - 1.145), 0.003)
    # strap: slab through the right shoulder and the left hip
    s_ = (X - STRAP_P[0]) * STRAP_N[0] + (Y - STRAP_P[1]) * STRAP_N[1] + (Z - STRAP_P[2]) * STRAP_N[2]
    wav = 0.0015 * np.sin(Z * 90) + 0.001 * np.sin(X * 70)
    strap = smax(shell_of(d - wav, 0.004, 0.013), np.abs(s_) - STRAP_HALF, 0.003)
    B, S = Field(lo, hi, voxel), Field(lo, hi, voxel)
    B.d, S.d = belt.astype(np.float32), strap.astype(np.float32)
    # strap holes (along the front run) and belt holes are added as rivets in build.py
    return B, S


def surface_point(f_d_fn, start, direction, max_t=0.4):
    """March from `start` along `direction` until the body field crosses zero."""
    p = np.asarray(start, float)
    d = unit(direction)
    for _ in range(400):
        v = f_d_fn(p[None])[0]
        if v < 0.0005:
            return p
        p = p + d * max(v, 0.0005)
    return p


def build_pauldron(voxel=0.0013):
    """Layered spherical plates over his right shoulder, with an upturned flange at the neck."""
    S = J["shoulder_r"]
    lo, hi = S - 0.2, S + 0.2
    out = Field(lo, hi, voxel)
    X, Y, Z = grid(out)
    inner = X - (S[0] + 0.075)                         # cut toward the neck (he faces -Y, right = -X)
    p = None
    for i, (r, dz, z0, z1) in enumerate(((0.13, 0.0, -0.06, 0.2), (0.138, -0.02, -0.11, -0.045), (0.145, -0.04, -0.16, -0.095))):
        c = S + np.array([-0.035 - 0.006 * i, 0.0, -0.055 + dz])
        rr = np.sqrt((X - c[0]) ** 2 + ((Y - c[1]) * 1.12) ** 2 + (Z - c[2]) ** 2)
        flare = 0.012 * np.clip((S[2] + z1 - Z) / 0.06, 0, 1)        # lower edge flares out
        sh = np.abs(rr - r - flare) - 0.0045
        reg = np.maximum(np.maximum(S[2] + z0 - Z, Z - (S[2] + z1)), inner)
        q = smax(sh, reg, 0.003)
        p = q if p is None else np.minimum(p, q)
    # flange: a curved plate standing up along the neck-side edge
    c = S + np.array([-0.035, 0.0, -0.055])
    rr = np.sqrt((X - c[0]) ** 2 + ((Y - c[1]) * 0.93) ** 2 + (Z - c[2]) ** 2)
    fl = np.abs(X - (S[0] + 0.07) + 2.5 * (Z - S[2] - 0.03) ** 2) - 0.004
    flreg = np.maximum(np.maximum(S[2] + 0.02 - Z, Z - (S[2] + 0.125 - 0.9 * np.abs(Y - S[1]) ** 1.5 * 8)), np.abs(Y - S[1]) - 0.085)
    p = smin(p, smax(fl, flreg, 0.004), 0.004)
    # ridge along the top dome
    rid = np.sqrt((X - c[0] + 0.005) ** 2 * 0 + (np.sqrt((X - c[0]) ** 2 + (Z - c[2]) ** 2) - 0.13) ** 2 + 0 * Y) - 0.007
    rid = smax(rid, np.maximum(np.abs(Y - S[1] - 0.0) - 0.004, inner), 0.006)
    p = smin(p, rid, 0.004)
    out.d = p.astype(np.float32)
    return out


def build_bracers(voxel=0.0012):
    outs = []
    for side in ("l", "r"):
        E, W = J["elbow_" + side], J["wrist_" + side]
        lo, hi = np.minimum(E, W) - 0.1, np.maximum(E, W) + 0.1
        f = Field(lo, hi, voxel)
        for p, k in anatomy._arm_prims(side):
            f.add(p, k)
        X, Y, Z = grid(f)
        ax = unit(W - E)
        L = np.linalg.norm(W - E)
        t = ((X - E[0]) * ax[0] + (Y - E[1]) * ax[1] + (Z - E[2]) * ax[2]) / L
        reg = np.maximum(0.38 - t, t - 1.04) * L
        core = smax(shell_of(f.d, 0.0, 0.011), reg, 0.004)
        rims = np.minimum(np.abs(t - 0.43) * L - 0.009, np.abs(t - 0.985) * L - 0.009)
        rim = smax(shell_of(f.d, 0.0, 0.016), np.maximum(rims, reg), 0.002)
        leather, metal = Field(lo, hi, voxel), Field(lo, hi, voxel)
        leather.d = core.astype(np.float32)
        metal.d = rim.astype(np.float32)
        outs.append((leather, metal))
    return outs


def build_kneeplates(voxel=0.0012):
    outs = []
    pants = None
    for side in ("l", "r"):
        K = J["knee_" + side]
        lo, hi = K - 0.14, K + 0.14
        f = Field(lo, hi, voxel)
        for p, k in leg_prims(side):
            f.add(p, k)
        X, Y, Z = grid(f)
        c = K + np.array([0, -0.07, 0.0])
        reg = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 * 0.5 + ((Z - c[2]) * 0.8) ** 2) - 0.07
        plate = smax(shell_of(f.d, 0.022, 0.032), reg, 0.006)
        # a strap ring around the knee, behind the plate
        band = smax(shell_of(f.d, 0.014, 0.022), np.abs(Z - K[2] - 0.005) - 0.016, 0.002)
        P_, B_ = Field(lo, hi, voxel), Field(lo, hi, voxel)
        P_.d, B_.d = plate.astype(np.float32), band.astype(np.float32)
        outs.append((P_, B_))
    return outs
