"""Metal hardware placed on the leather: chest buckle, belt buckle, strap boss, rivets."""
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent / "03_character"))
import mk  # noqa: E402
from gear import STRAP_N, STRAP_P  # noqa: E402
from pose import J  # noqa: E402
from sdfgrid import Grid  # noqa: E402

sk = mk.sk


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def hit(field, start, direction, offset):
    p, d = np.asarray(start, float), unit(direction)
    for _ in range(600):
        v = field(p[None])[0]
        if v < 0.0008:
            break
        p = p + d * min(max(v * 0.8, 0.0006), 0.01)
    n = field.grad(p[None])[0]
    return p + n * offset, n


def strap_z(x):
    return STRAP_P[2] - (x - STRAP_P[0]) * STRAP_N[0] / STRAP_N[2]


def frame_obj(name, centre, u, v, n, w, h, r, mat):
    """Rounded rectangular ring (buckle) in the plane (u, v) facing n."""
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 3
    sp = cu.splines.new("POLY")
    pts = []
    for t in np.linspace(0, 2 * math.pi, 41)[:-1]:
        c, s = math.cos(t), math.sin(t)
        # superellipse corners
        x = np.sign(c) * abs(c) ** 0.35 * w / 2
        y = np.sign(s) * abs(s) ** 0.35 * h / 2
        pts.append(centre + u * x + v * y)
    sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (*q, 1)
    sp.use_cyclic_u = True
    ob = bpy.data.objects.new(name, cu)
    sk.link(ob)
    sk.assign(ob, mat)
    return ob


def bar(name, a, b, r, mat):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(1)
    sp.points[0].co = (*a, 1)
    sp.points[1].co = (*b, 1)
    ob = bpy.data.objects.new(name, cu)
    sk.link(ob)
    sk.assign(ob, mat)
    return ob


def rivet(name, p, n, r, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=p, segments=20, ring_count=10)
    ob = bpy.context.active_object
    ob.name = name
    ob.scale = (1, 1, 0.55)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(n).to_track_quat("Z", "Y")
    bpy.ops.object.shade_smooth()
    sk.assign(ob, mat)
    return ob


def boss(name, p, n, r, mat):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=0.008, location=p, vertices=48)
    ob = bpy.context.active_object
    ob.name = name
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(n).to_track_quat("Z", "Y")
    bv = ob.modifiers.new("bev", "BEVEL")
    bv.width, bv.segments = 0.003, 3
    bpy.ops.object.shade_smooth()
    sk.assign(ob, mat)
    bpy.ops.mesh.primitive_torus_add(major_radius=r * 0.7, minor_radius=0.0035, location=p + n * 0.004)
    t = bpy.context.active_object
    t.rotation_mode = "QUATERNION"
    t.rotation_quaternion = ob.rotation_quaternion
    bpy.ops.object.shade_smooth()
    sk.assign(t, mat)
    rivet(name + "_dome", p + n * 0.004, n, r * 0.32, mat)


def place(M, cache):
    torso = Grid(cache / "torso_sdf.npz")
    metal = M["metal"]
    along_strap = unit(np.cross(STRAP_N, (0, 1, 0)))       # runs down-right across the chest
    # chest buckle on the strap
    x = 0.045
    p, n = hit(torso, (x, -0.6, strap_z(x)), (0, 1, 0), 0.016)
    u = unit(along_strap - (along_strap @ n) * n)
    v = unit(np.cross(n, u))
    frame_obj("StrapBuckle", p, u, v, n, 0.05, 0.075, 0.0034, metal)
    bar("StrapBucklePin", p - u * 0.004 + n * 0.002, p + u * 0.026 + n * 0.004, 0.0022, metal)
    # boss near the shoulder
    x = -0.105
    p, n = hit(torso, (x, -0.6, strap_z(x)), (0, 1, 0), 0.015)
    boss("StrapBoss", p, n, 0.03, metal)
    # rivets down the strap and on the back run
    for side, ydir in ((-1, (0, 1, 0)), (1, (0, -1, 0))):
        for x in np.arange(-0.05, 0.2, 0.034):
            if side < 0 and abs(x - 0.045) < 0.045:
                continue
            for off in (-0.019, 0.019):
                xx = x + off * STRAP_N[0]
                zz = strap_z(x) + off * STRAP_N[2]
                y0 = -0.6 if side < 0 else 0.6
                p, n = hit(torso, (xx, y0, zz), ydir, 0.0135)
                rivet(f"StrapRivet{side}_{x:.2f}_{off}", p, n, 0.0042, metal)
    # pauldron rivets along each lame's lower edge
    S = J["shoulder_r"]
    for i, (r, dz, z0) in enumerate(((0.13, 0.0, -0.06), (0.138, -0.02, -0.11), (0.145, -0.04, -0.16))):
        c = S + np.array([-0.035 - 0.006 * i, 0.0, -0.055 + dz])
        zz = S[2] + z0 + 0.014
        h = zz - c[2]
        rho = math.sqrt(max(r * r - h * h, 1e-6))
        for ang in np.linspace(-1.25, 1.25, 7):
            dirv = np.array([-math.cos(ang), math.sin(ang) / 1.12, 0.0])
            p = np.array([c[0] + dirv[0] * rho, c[1] + dirv[1] * rho, zz])
            n = unit(p - c)
            rivet(f"PauldronRivet{i}_{ang:.2f}", p + n * 0.006, n, 0.0055, metal)
    # belt buckle, front centre
    p, n = hit(torso, (0.0, -0.6, 1.115), (0, 1, 0), 0.021)
    u = np.array([1.0, 0, 0])
    v = unit(np.cross(n, u))
    frame_obj("BeltBuckle", p, u, v, n, 0.078, 0.064, 0.0045, metal)
    bar("BeltBucklePin", p - u * 0.03 + n * 0.003, p + u * 0.0 + n * 0.006, 0.0028, metal)
    for x in (-0.16, -0.11, 0.11, 0.16):
        p, n = hit(torso, (x, -0.6, 1.115), (0, 1, 0), 0.02)
        rivet(f"BeltRivet{x}", p, n, 0.0045, metal)
