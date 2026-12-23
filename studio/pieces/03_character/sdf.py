"""Tiny signed-distance-field modeller for organic forms (numpy + marching cubes).

Shapes are built by folding primitives into a grid with smooth min / max, so joins
blend like clay instead of creasing like booleans. Each primitive is evaluated only
inside its own bounding box (plus the blend radius), which keeps fine grids cheap.

    f = Field((xmin, ymin, zmin), (xmax, ymax, zmax), voxel=0.001)
    f.add(ellipsoid((0, 0, 1), (0.1, 0.09, 0.12)), k=0.02)
    f.sub(sphere((0, -0.1, 1), 0.02), k=0.005)
    verts, faces = f.mesh()
"""
import math

import numpy as np

BIG = 1e3


def _rot(rot):
    """3x3 rotation from XYZ Euler degrees, or pass a 3x3 matrix through."""
    if rot is None:
        return np.eye(3)
    rot = np.asarray(rot, float)
    if rot.shape == (3, 3):
        return rot
    x, y, z = np.radians(rot)
    rx = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
    ry = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
    rz = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
    return rz @ ry @ rx


def frame(forward, up=(0, 0, 1)):
    """Rotation whose local +Z points along `forward`, local +Y as close to `up` as possible."""
    f = np.asarray(forward, float)
    f /= np.linalg.norm(f)
    u = np.asarray(up, float)
    x = np.cross(u, f)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross((1, 0, 0), f)
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    return np.stack([x, y, f], axis=1)


class Prim:
    """A distance function with a world-space bounding box."""

    def __init__(self, fn, lo, hi):
        self.fn, self.lo, self.hi = fn, np.asarray(lo, float), np.asarray(hi, float)

    def __call__(self, X, Y, Z):
        return self.fn(X, Y, Z)


def _local(X, Y, Z, c, R):
    """World points -> primitive-local (R columns are the local axes in world)."""
    dx, dy, dz = X - c[0], Y - c[1], Z - c[2]
    return (dx * R[0, 0] + dy * R[1, 0] + dz * R[2, 0],
            dx * R[0, 1] + dy * R[1, 1] + dz * R[2, 1],
            dx * R[0, 2] + dy * R[1, 2] + dz * R[2, 2])


def _box_of(c, ext):
    c = np.asarray(c, float)
    return c - ext, c + ext


def sphere(c, r):
    c = np.asarray(c, float)
    return Prim(lambda X, Y, Z: np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + (Z - c[2]) ** 2) - r,
                *_box_of(c, r))


def ellipsoid(c, r, rot=None):
    c, r, R = np.asarray(c, float), np.asarray(r, float), _rot(rot)

    def fn(X, Y, Z):
        x, y, z = _local(X, Y, Z, c, R)
        k0 = np.sqrt((x / r[0]) ** 2 + (y / r[1]) ** 2 + (z / r[2]) ** 2)
        k1 = np.sqrt((x / r[0] ** 2) ** 2 + (y / r[1] ** 2) ** 2 + (z / r[2] ** 2) ** 2)
        return k0 * (k0 - 1.0) / np.maximum(k1, 1e-9)
    return Prim(fn, *_box_of(c, r.max()))


def round_cone(a, b, ra, rb):
    """Capsule from a (radius ra) to b (radius rb), exact (iq's sdRoundCone)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ba = b - a
    l2 = ba @ ba
    rr = ra - rb
    a2 = l2 - rr * rr
    il2 = 1.0 / l2

    def fn(X, Y, Z):
        px, py, pz = X - a[0], Y - a[1], Z - a[2]
        y = px * ba[0] + py * ba[1] + pz * ba[2]
        z = y - l2
        qx, qy, qz = px * l2 - ba[0] * y, py * l2 - ba[1] * y, pz * l2 - ba[2] * y
        x2 = qx * qx + qy * qy + qz * qz
        y2 = y * y * l2
        z2 = z * z * l2
        k = np.sign(rr) * rr * rr * x2
        out = (np.sqrt(x2 * a2 * il2) + y * rr) * il2 - ra
        d1 = np.sqrt(x2 + y2) * il2 - ra
        d2 = np.sqrt(x2 + z2) * il2 - rb
        out = np.where(np.sign(z) * a2 * z2 > k, d2, out)
        out = np.where(np.sign(y) * a2 * y2 < k, d1, out)
        return out
    m = max(ra, rb)
    return Prim(fn, np.minimum(a, b) - m, np.maximum(a, b) + m)


def capsule_chain(points, radii):
    """List of round cones along a polyline (use Field.add on each with a small k)."""
    return [round_cone(points[i], points[i + 1], radii[i], radii[i + 1]) for i in range(len(points) - 1)]


def round_box(c, half, r, rot=None):
    c, half, R = np.asarray(c, float), np.asarray(half, float), _rot(rot)

    def fn(X, Y, Z):
        x, y, z = _local(X, Y, Z, c, R)
        qx, qy, qz = np.abs(x) - half[0] + r, np.abs(y) - half[1] + r, np.abs(z) - half[2] + r
        out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
        return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - r
    return Prim(fn, *_box_of(c, np.linalg.norm(half)))


def torus(c, major, minor, rot=None):
    """Ring in the local XY plane."""
    c, R = np.asarray(c, float), _rot(rot)

    def fn(X, Y, Z):
        x, y, z = _local(X, Y, Z, c, R)
        q = np.sqrt(x * x + y * y) - major
        return np.sqrt(q * q + z * z) - minor
    return Prim(fn, *_box_of(c, major + minor))


def halfspace(p, n, ext=1.0):
    """Points on the +n side of the plane through p are outside (positive)."""
    p, n = np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)
    return Prim(lambda X, Y, Z: (X - p[0]) * n[0] + (Y - p[1]) * n[1] + (Z - p[2]) * n[2],
                p - ext, p + ext)


def custom(fn, lo, hi):
    return Prim(fn, lo, hi)


# ---------------------------------------------------------------- smooth ops
def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    # cubic polynomial smooth min: C2, so blend borders don't show as shading lines
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * h * k * (1.0 / 6.0)


def smax(a, b, k):
    return -smin(-a, -b, k)


class Field:
    def __init__(self, lo, hi, voxel):
        self.lo = np.asarray(lo, float)
        self.voxel = voxel
        self.n = np.ceil((np.asarray(hi, float) - self.lo) / voxel).astype(int) + 1
        self.d = np.full(tuple(self.n), BIG, np.float32)
        self.axes = [self.lo[i] + np.arange(self.n[i]) * voxel for i in range(3)]

    def _slices(self, lo, hi, pad):
        sl = []
        for i in range(3):
            a = int(np.floor((lo[i] - pad - self.lo[i]) / self.voxel))
            b = int(np.ceil((hi[i] + pad - self.lo[i]) / self.voxel)) + 1
            a, b = max(a, 0), min(b, self.n[i])
            if a >= b:
                return None
            sl.append(slice(a, b))
        return tuple(sl)

    def _grid(self, sl):
        return np.meshgrid(self.axes[0][sl[0]], self.axes[1][sl[1]], self.axes[2][sl[2]], indexing="ij")

    def add(self, prim, k=0.0):
        sl = self._slices(prim.lo, prim.hi, k + 2 * self.voxel)
        if sl is None:
            return
        X, Y, Z = self._grid(sl)
        self.d[sl] = smin(self.d[sl], prim(X, Y, Z).astype(np.float32), k)

    def sub(self, prim, k=0.0):
        sl = self._slices(prim.lo, prim.hi, k + 2 * self.voxel)
        if sl is None:
            return
        X, Y, Z = self._grid(sl)
        self.d[sl] = smax(self.d[sl], -prim(X, Y, Z).astype(np.float32), k)

    def intersect(self, prim, k=0.0):
        """Keep only the inside of prim (applied over the whole grid)."""
        X, Y, Z = self._grid((slice(None),) * 3)
        self.d = smax(self.d, prim(X, Y, Z).astype(np.float32), k)

    def displace(self, fn, region=None):
        """d += fn(X, Y, Z) near the surface (|d| < 6 voxels); fn returns metres (+ = inward)."""
        sl = (slice(None),) * 3 if region is None else self._slices(np.asarray(region[0]), np.asarray(region[1]), 0)
        if sl is None:
            return
        X, Y, Z = self._grid(sl)
        band = np.abs(self.d[sl]) < 0.02
        self.d[sl] = np.where(band, self.d[sl] + fn(X, Y, Z).astype(np.float32), self.d[sl])

    def union_field(self, other_d, k=0.0):
        self.d = smin(self.d, other_d, k)

    def sample(self, P):
        """Trilinear-ish (nearest) lookup of d at world points P (N,3)."""
        idx = np.clip(np.round((P - self.lo) / self.voxel).astype(int), 0, self.n - 1)
        return self.d[idx[:, 0], idx[:, 1], idx[:, 2]]

    def mesh(self, level=0.0):
        from skimage.measure import marching_cubes
        verts, faces, _n, _v = marching_cubes(self.d, level=level, spacing=(self.voxel,) * 3,
                                               allow_degenerate=False)
        verts = verts + self.lo
        return verts.astype(np.float32), faces.astype(np.int32)
