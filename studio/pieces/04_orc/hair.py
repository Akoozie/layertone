"""Hair as real strands: slicked-back scalp hair into a topknot, a long fall at the back,
a full beard, a moustache. Guide strands are grown over the skin with a comb direction and
kept at a set height above the surface (distance grids from parts.py); child strands
follow their nearest guide and clump toward it, like groomed hair.

usage: python hair.py cache_dir   ->  cache_dir/hair_<group>.npz (pts (N, K, 3), radius (N, K))
"""
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pose import J  # noqa: E402
from sdfgrid import Grid, Union  # noqa: E402

O = J["head"]
BUN = O + np.array([0.0, 0.035, 0.138])        # centre of the topknot
BUN_R = 0.03
BUN_BASE = O + np.array([0.0, 0.035, 0.105])
RNG = np.random.default_rng(11)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def azimuth(L):
    """0 deg = front of the face, 90 = side, 180 = back (symmetric)."""
    return np.degrees(np.arctan2(np.abs(L[:, 0]), -L[:, 1]))


def sample_roots(verts, mask, n):
    idx = np.flatnonzero(mask)
    pick = RNG.choice(idx, size=min(n, len(idx)), replace=len(idx) < n)
    return verts[pick] + RNG.normal(scale=0.0006, size=(len(pick), 3))


def project(P, field, target):
    """Move points along the gradient so field(P) == target (above the skin)."""
    for _ in range(2):
        d = field(P)
        P = P + field.grad(P) * np.clip(target - d, -0.01, 0.01)[:, None]
    return P


def keep_out(P, field, minimum):
    d = field(P)
    m = d < minimum
    if m.any():
        P[m] = P[m] + field.grad(P[m]) * np.clip(minimum - d[m], 0, 0.01)[:, None]
    return P


def grow(roots, field, comb, steps, step, height, free_after=None):
    """Guides: each step moves along comb(P, i) projected to the surface tangent."""
    P = project(roots.copy(), field, height(0))
    out = [P.copy()]
    for i in range(1, steps):
        n = field.grad(P)
        d = comb(P, i, n)
        if free_after is None or i < free_after:
            d = d - (d * n).sum(1, keepdims=True) * n
        P = P + unit(d) * step
        if free_after is None or i < free_after:
            P = project(P, field, height(i))
        else:
            P = keep_out(P, field, 0.002)
        out.append(P.copy())
    return np.stack(out, 1)


def children(guides, groots, n_child, croots, clump, spread, field, min_h, seed):
    """Child strands copy the nearest guide, offset by their root, pulled in toward the tip."""
    r = np.random.default_rng(seed)
    d = np.linalg.norm(croots[:, None, :] - groots[None, :, :], axis=2)
    g = np.argmin(d, 1)
    G = guides[g]                                  # (N, K, 3)
    K = G.shape[1]
    t = np.linspace(0, 1, K)[None, :, None]
    off = (croots - groots[g])[:, None, :]
    jit = r.normal(scale=spread, size=(len(croots), 1, 3)) * t
    cl = clump[:, None, None] if np.ndim(clump) else clump
    C = G + off * (1 - cl * t ** 1.3) + jit
    flat = C.reshape(-1, 3)
    flat = keep_out(flat, field, min_h)
    return flat.reshape(C.shape)


def scalp(head_v, field):
    L = head_v - O
    az = azimuth(L)
    hz = np.interp(az, [0, 35, 60, 90, 130, 180], [0.066, 0.058, 0.03, 0.006, -0.045, -0.075])
    mask = (L[:, 2] > hz) & (L[:, 2] < 0.125)
    # exclude the ears
    mask &= ~((np.abs(L[:, 0]) > 0.088) & (L[:, 2] < 0.055) & (L[:, 2] > -0.045))
    top = mask & ((az < 112) | (L[:, 2] > 0.035))
    back = mask & ~top
    out = {}
    # ---- top: combed back and up into the topknot
    gr = sample_roots(head_v, top, 700)
    hgt = RNG.uniform(0.0012, 0.003, len(gr))

    def comb_top(P, i, n):
        return BUN_BASE - P

    K = 26
    G = grow(gr, field, comb_top, K, 0.0085, lambda i: hgt + 0.00012 * i)
    # end each guide at the bun: once close, pull the rest of the points onto the bun base
    dist = np.linalg.norm(G - BUN_BASE, axis=2)
    for j in range(len(G)):
        k = np.argmax(dist[j] < 0.02) if (dist[j] < 0.02).any() else K - 1
        k = max(k, 2)
        G[j, k:] = BUN_BASE + (G[j, k - 1] - BUN_BASE) * np.linspace(0.8, 0.0, K - k)[:, None] + (0, 0, 0.012) * np.linspace(0, 1, K - k)[:, None]
    cr = sample_roots(head_v, top, 16000)
    out["scalp"] = (children(G, gr, None, cr, 0.55, 0.0005, field, 0.0012, 1), 0.00011, 0.00008)
    # ---- back: a long fall from the nape down onto the upper back
    br = sample_roots(head_v, back, 260)
    lengths = RNG.uniform(0.6, 1.0, len(br))

    def comb_back(P, i, n):
        return np.array([0, 0.25, -1.0]) + 0.3 * n

    Gb = grow(br, field, comb_back, 30, 0.0075, lambda i: 0.003 + 0.0006 * i)
    Gb = Gb[:, :, :] * 1
    cr = sample_roots(head_v, back, 9000)
    out["back"] = (children(Gb, br, None, cr, 0.45, 0.0016, field, 0.002, 2), 0.00012, 0.00006)
    return out


def bun():
    """Strands wound around the topknot, plus a few rising from its base."""
    N, K = 2600, 28
    ax = unit(RNG.normal(size=(N, 3)) * (1, 1, 0.35))
    ref = unit(np.cross(ax, RNG.normal(size=(N, 3))))
    oth = np.cross(ax, ref)
    a0 = RNG.uniform(0, 2 * math.pi, N)
    span = RNG.uniform(1.2, 2.2, N) * math.pi
    t = np.linspace(0, 1, K)[None, :]
    ang = a0[:, None] + span[:, None] * t
    r = BUN_R * RNG.uniform(0.82, 1.05, N)[:, None] * (1 + 0.04 * np.sin(5 * ang))
    P = BUN + r[..., None] * (np.cos(ang)[..., None] * ref[:, None, :] + np.sin(ang)[..., None] * oth[:, None, :])
    P[..., 2] = BUN[2] + (P[..., 2] - BUN[2]) * 0.8
    return P


def beard(head_v, field):
    L = head_v - O
    az = azimuth(L)
    zb = np.interp(az, [0, 22, 40, 70, 88, 100], [-0.118, -0.098, -0.074, -0.035, 0.0, 0.0])
    m = (az < 100) & (L[:, 2] < zb) & (L[:, 2] > -0.16 - 0.03 * (L[:, 1] < -0.06)) & (L[:, 1] < 0.04)
    m &= ~((np.abs(L[:, 0]) > 0.088) & (L[:, 2] > -0.045))                  # ears
    mouth = (np.abs(L[:, 0]) < 0.05) & (L[:, 2] > -0.124) & (L[:, 2] < -0.082) & (L[:, 1] < -0.09)
    m &= ~mouth
    out = {}
    gr = sample_roots(head_v, m, 900)
    GL = gr - O
    gaz = azimuth(GL)
    chin = np.clip(1 - gaz / 45, 0, 1) * np.clip((-0.1 - GL[:, 2]) / 0.06, 0, 1)
    length = 0.02 + 0.026 * chin + 0.008 * np.clip((0.0 - GL[:, 2]) / 0.1, 0, 1)
    length *= RNG.uniform(0.85, 1.15, len(gr))
    K = 16
    step = length / (K - 1)

    def comb(P, i, n):
        down = np.array([0, 0, -1.0])
        fwd = np.array([0, -0.5, 0])
        return (1.0 - 0.05 * i) * n + 0.75 * down + fwd * chin[:, None] * 0.8

    # grow with per-guide step length
    P = project(gr.copy(), field, np.full(len(gr), 0.001))
    pts = [P.copy()]
    for i in range(1, K):
        n = field.grad(P)
        d = unit(comb(P, i, n))
        P = keep_out(P + d * step[:, None], field, 0.002 + 0.0006 * i)
        pts.append(P.copy())
    G = np.stack(pts, 1)
    cr = sample_roots(head_v, m, 26000)
    # wavy locks: each guide gets a gentle sideways wave
    t = np.linspace(0, 1, K)[None, :, None]
    side = unit(np.cross(G[:, -1] - G[:, 0], np.array([0, 0, 1.0])))[:, None, :]
    G = G + side * 0.0045 * np.sin(t * 2 * math.pi * 1.3 + RNG.uniform(0, 6.3, (len(G), 1, 1))) * t
    out["beard"] = (children(G, gr, None, cr, 0.78, 0.0014, field, 0.0015, 3), 0.00017, 0.00005)
    # moustache: from under the nose out and down to the mouth corners
    mm = (np.abs(L[:, 0]) < 0.046) & (np.abs(L[:, 0]) > 0.004) & (L[:, 2] > -0.093) & (L[:, 2] < -0.078) & (L[:, 1] < -0.105)
    mr = sample_roots(head_v, mm, 120)

    def comb_m(P, i, n):
        s = np.sign(P[:, 0] - O[0])[:, None]
        return np.concatenate([s * 0.8, np.zeros_like(s), -np.ones_like(s)], 1) + 0.3 * n

    Gm = grow(mr, field, comb_m, 9, 0.0026, lambda i: 0.0012 + 0.0003 * i)
    cr = sample_roots(head_v, mm, 900)
    out["moustache"] = (children(Gm, mr, None, cr, 0.5, 0.0006, field, 0.0012, 4), 0.00008, 0.00003)
    return out


def main(cache):
    cache = Path(cache)
    head = np.load(cache / "head.npz")
    field = Union(Grid(cache / "head_sdf.npz"), Grid(cache / "torso_sdf.npz"))
    v = head["v"].astype(float)
    groups = {}
    groups.update(scalp(v, field))
    groups["bun"] = (bun(), 0.00012, 0.0001)
    groups.update(beard(v, field))
    limits = {"scalp": 0.03, "bun": 0.06, "beard": 0.07, "moustache": 0.03, "back": 0.06}
    nose_y = O[1] - 0.16
    for name, (P, r0, r1) in list(groups.items()):
        far = field(P.reshape(-1, 3)).reshape(P.shape[:2]).max(1) > limits[name]
        step = np.linalg.norm(np.diff(P, axis=1), axis=2).max(1) > 0.02
        front = P[..., 1].min(1) < nose_y - 0.05
        bad = far | step | front
        groups[name] = (P[~bad], r0, r1)
        print("HAIR", name, "pruned", int(bad.sum()))
    for name, (P, r0, r1) in groups.items():
        assert P[..., 1].min() > nose_y - 0.05, f"{name}: hair in front of the face"
        K = P.shape[1]
        rad = np.linspace(r0, r1, K)[None, :].repeat(len(P), 0)
        np.savez(cache / f"hair_{name}.npz", pts=P.astype(np.float32), radius=rad.astype(np.float32))
        print("HAIR", name, P.shape)


if __name__ == "__main__":
    main(sys.argv[1])
