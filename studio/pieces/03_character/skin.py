"""Per-vertex skin colour (painted in code): base tone, cheek blush, lips, ears, nose tip."""
import numpy as np

BASE = np.array([0.56, 0.325, 0.2])     # linear-ish albedo, warm light-medium skin
BLUSH = np.array([0.66, 0.24, 0.19])
LIP = np.array([0.50, 0.17, 0.14])


def _hex(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]) ** 2.2


def _gauss(P, c, r):
    d2 = np.sum((P - np.asarray(c)) ** 2 / np.asarray(r) ** 2, axis=1)
    return np.exp(-d2)


def head_colors(P, mouth_z=0.932, mouth_surf=None):
    P = np.asarray(P)
    col = np.tile(BASE, (len(P), 1))
    w = np.zeros(len(P))
    for s in (-1, 1):
        w += 0.55 * _gauss(P, (s * 0.058, -0.1, 0.948), (0.024, 0.03, 0.017))
        w += 0.35 * _gauss(P, (s * 0.115, 0.02, 0.985), (0.02, 0.03, 0.035))   # ears
    w += 0.3 * _gauss(P, (0, -0.124, 0.962), (0.012, 0.015, 0.01))              # nose tip
    w = np.clip(w, 0, 0.7)[:, None]
    col = col * (1 - w) + BLUSH * w
    lip = _gauss(P, (0, -0.12, mouth_z), (0.017, 0.02, 0.0075))
    lip = np.where(P[:, 1] < -0.095, lip, 0.0)
    lw = np.clip(lip * 0.9, 0, 0.75)[:, None]
    col = col * (1 - lw) + LIP * lw
    if mouth_surf is not None:   # inside of the mouth: dark, warm
        inside = (P[:, 1] > mouth_surf + 0.0025) & (np.abs(P[:, 0]) < 0.024) & \
                 (np.abs(P[:, 2] - mouth_z + 0.002) < 0.012) & (P[:, 1] < mouth_surf + 0.03)
        zu = mouth_z + 0.0035 + 9.0 * P[:, 0] ** 2 + 0.002
        zl = mouth_z - 0.0085 + 37.0 * P[:, 0] ** 2 - 0.002
        inside &= (P[:, 2] < zu) & (P[:, 2] > zl)
        depth = np.clip((P[:, 1] - mouth_surf - 0.0025) / 0.006, 0, 1)
        dw = np.where(inside, depth, 0.0)[:, None]
        col = col * (1 - dw) + np.array([0.09, 0.02, 0.02]) * dw
    return col


def flat(P, base=BASE):
    return np.tile(base, (len(P), 1))


def hand_colors(P, nails):
    """Pinker fingertips and knuckles, pale nails."""
    P = np.asarray(P)
    col = np.tile(BASE, (len(P), 1))
    w = np.zeros(len(P))
    nw = np.zeros(len(P))
    for c in nails:
        w += 0.35 * _gauss(P, c, (0.012, 0.012, 0.012))
        nw += _gauss(P, c, (0.0045, 0.0045, 0.0045)) ** 2
    w = np.clip(w, 0, 0.45)[:, None]
    col = col * (1 - w) + BLUSH * w
    nw = np.clip(nw * 1.6, 0, 0.8)[:, None]
    return col * (1 - nw) + np.array([0.78, 0.52, 0.45]) * nw
