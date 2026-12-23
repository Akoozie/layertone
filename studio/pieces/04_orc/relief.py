"""Sculpt-style relief for the face: a depth map y = f(x, z) built from soft brush strokes.

A stroke is a polyline in the (x, z) face plane with an amplitude (metres, + = toward the
viewer, - = carve in) and a width (Gaussian sigma) at each point. Strokes add up the way
sculpt brush layers do, so features melt into each other instead of meeting at the hard
borders of blended primitives. The map is turned into a distance-like field and unioned
with the skull in head.py.
"""
import numpy as np


class Stroke:
    def __init__(self, pts, amp, sigma, sigma_z=None):
        self.p = np.asarray(pts, float).reshape(-1, 2)
        n = len(self.p)
        self.a = np.broadcast_to(np.asarray(amp, float), (n,)).astype(float)
        self.s = np.broadcast_to(np.asarray(sigma, float), (n,)).astype(float)
        self.sz = None if sigma_z is None else float(sigma_z)   # anisotropic dab (single point only)

    def eval(self, X, Z):
        if len(self.p) == 1:
            sx = self.s[0]
            sz = self.sz or sx
            dx, dz = (X - self.p[0, 0]) / sx, (Z - self.p[0, 1]) / sz
            return self.a[0] * np.exp(-(dx * dx + dz * dz))
        best = np.full(X.shape, np.inf)
        amp = np.zeros(X.shape)
        sig = np.ones(X.shape)
        for i in range(len(self.p) - 1):
            a, b = self.p[i], self.p[i + 1]
            ab = b - a
            t = np.clip(((X - a[0]) * ab[0] + (Z - a[1]) * ab[1]) / (ab @ ab), 0, 1)
            d = np.hypot(X - (a[0] + t * ab[0]), Z - (a[1] + t * ab[1]))
            m = d < best
            best = np.where(m, d, best)
            amp = np.where(m, self.a[i] + t * (self.a[i + 1] - self.a[i]), amp)
            sig = np.where(m, self.s[i] + t * (self.s[i + 1] - self.s[i]), sig)
        return amp * np.exp(-(best / sig) ** 2)


def mirror(strokes):
    """Add the x-mirrored copy of each stroke (faces are built from his left side)."""
    out = []
    for s in strokes:
        out.append(s)
        m = Stroke(s.p * (-1, 1), s.a, s.s, s.sz)
        out.append(m)
    return out


def depth_map(X, Z, base, strokes):
    """Front surface y(x, z) = base(x, z) - sum(strokes)."""
    y = base(X, Z)
    for s in strokes:
        y = y - s.eval(X, Z)
    return y
