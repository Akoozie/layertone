"""Sampled distance grids (saved by parts.py) with trilinear lookup and gradients."""
import numpy as np


class Grid:
    def __init__(self, path):
        z = np.load(path)
        self.lo, self.vox, self.d = z["lo"].astype(float), float(z["voxel"]), z["d"].astype(np.float32)
        self.n = np.array(self.d.shape)

    def __call__(self, P):
        P = np.atleast_2d(P)
        g = (P - self.lo) / self.vox
        i0 = np.clip(np.floor(g).astype(int), 0, self.n - 2)
        t = np.clip(g - i0, 0, 1)
        out = np.zeros(len(P), np.float32)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = (t[:, 0] if dx else 1 - t[:, 0]) * (t[:, 1] if dy else 1 - t[:, 1]) * (t[:, 2] if dz else 1 - t[:, 2])
                    out += w * self.d[i0[:, 0] + dx, i0[:, 1] + dy, i0[:, 2] + dz]
        outside = np.any((g < 0) | (g > self.n - 1), axis=1)
        out[outside] = 1.0
        return out

    def grad(self, P, h=None):
        h = h or self.vox
        P = np.atleast_2d(P)
        g = np.stack([(self(P + e) - self(P - e)) / (2 * h) for e in np.eye(3) * h], 1)
        n = np.linalg.norm(g, axis=1, keepdims=True)
        return g / np.maximum(n, 1e-9)


class Union:
    def __init__(self, *grids):
        self.g = grids

    def __call__(self, P):
        return np.min([g(P) for g in self.g], 0)

    def grad(self, P):
        d = np.stack([g(P) for g in self.g], 0)
        gs = np.stack([g.grad(P) for g in self.g], 0)
        return gs[np.argmin(d, 0), np.arange(len(P))]
