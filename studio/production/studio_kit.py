"""Shared Blender toolkit for the production crew.

Runs with the `bpy` pip package (Blender as a Python module) or inside Blender
itself. Everything is metres, Z up, matching the pre-production blockout.json.

Typical build script:

    import studio_kit as sk
    spec = sk.load_spec(PIECE_DIR)
    sk.reset_scene()
    sk.studio_sweep(); sk.three_point_lights(spec)
    ... model the piece ...
    sk.render_all(spec, OUT_DIR, samples=128)
    sk.save_blend(OUT_DIR / "scene.blend")
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector


# ---------------------------------------------------------------- scene / io
def load_spec(piece_dir: Path) -> dict:
    return json.loads((Path(piece_dir) / "blockout.json").read_text())


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0
    world = bpy.data.worlds.new("World")
    sc.world = world
    return sc


def save_blend(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)


def link(obj, collection="Piece"):
    col = bpy.data.collections.get(collection)
    if col is None:
        col = bpy.data.collections.new(collection)
        bpy.context.scene.collection.children.link(col)
    col.objects.link(obj)
    return obj


def new_mesh_object(name, bm, collection="Piece", smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        me.shade_smooth()
    return link(bpy.data.objects.new(name, me), collection)


# ---------------------------------------------------------------- geometry helpers
def lathe(name, profile, steps=128, closed=True, collection="Piece"):
    """Revolve a (r, z) profile around Z. closed=True treats the profile as a closed
    loop (a solid wall cross-section); points on the axis (r == 0) are welded."""
    bm = bmesh.new()
    verts = [bm.verts.new((r, 0.0, z)) for r, z in profile]
    edges = [bm.edges.new((verts[i], verts[i + 1])) for i in range(len(verts) - 1)]
    if closed:
        edges.append(bm.edges.new((verts[-1], verts[0])))
    bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1),
                   angle=math.tau, steps=steps, use_duplicate=False)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return new_mesh_object(name, bm, collection)


def orient(obj, origin, direction):
    """Place an object built along +Z so its local Z points along `direction` from `origin`."""
    d = Vector(direction).normalized()
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(d)
    obj.location = origin
    return obj


def cylinder_between(name, a, b, r, steps=48, bevel=0.0005, collection="Piece"):
    """Solid rod from point a to point b with a small edge round (real metal is never razor-sharp)."""
    a, b = Vector(a), Vector(b)
    L = (b - a).length
    e = min(bevel, r * 0.4, L * 0.2)
    prof = [(0, 0), (r - e, 0), (r - e * 0.3, e * 0.3), (r, e), (r, L - e), (r - e * 0.3, L - e * 0.3),
            (r - e, L), (0, L)]
    ob = lathe(name, prof, steps=steps, closed=False, collection=collection)
    return orient(ob, a, b - a)


def rounded_box(name, size, bevel=0.001, segments=3, collection="Piece"):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    ob = new_mesh_object(name, bm, collection, smooth=False)
    m = ob.modifiers.new("Bevel", "BEVEL")
    m.width = bevel
    m.segments = segments
    m.limit_method = "NONE"
    ob.modifiers.new("WN", "WEIGHTED_NORMAL")
    return ob


def helix_points(a, b, radius, turns, per_turn=16, side=(0, 1, 0)):
    """Points of a coil spring whose axis runs from a to b."""
    a, b = Vector(a), Vector(b)
    ax = (b - a)
    u = ax.normalized()
    v = Vector(side).cross(u).normalized()
    w = u.cross(v)
    n = int(turns * per_turn)
    return [tuple(a + ax * (i / n) + v * (radius * math.cos(i / per_turn * math.tau))
                  + w * (radius * math.sin(i / per_turn * math.tau))) for i in range(n + 1)]


def add_subsurf(obj, levels=2, render_levels=None):
    m = obj.modifiers.new("Subsurf", "SUBSURF")
    m.levels = levels
    m.render_levels = render_levels if render_levels is not None else levels
    return m


def apply_modifiers(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    obj.modifiers.clear()
    old = obj.data
    obj.data = me
    bpy.data.meshes.remove(old)
    return obj


def curve_tube(name, points, profile_xy, collection="Piece", resolution=24, cyclic_profile=True):
    """Sweep a 2D cross-section (list of (x, y)) along a smooth path through 3D points.
    Returns the converted mesh object."""
    prof = bpy.data.curves.new(name + "_profile", "CURVE")
    prof.dimensions = "2D"
    sp = prof.splines.new("POLY")
    sp.points.add(len(profile_xy) - 1)
    for p, (x, y) in zip(sp.points, profile_xy):
        p.co = (x, y, 0, 1)
    sp.use_cyclic_u = cyclic_profile
    prof_obj = bpy.data.objects.new(name + "_profile", prof)
    bpy.context.scene.collection.objects.link(prof_obj)

    path = bpy.data.curves.new(name, "CURVE")
    path.dimensions = "3D"
    path.resolution_u = resolution
    path.bevel_mode = "OBJECT"
    path.bevel_object = prof_obj
    path.use_fill_caps = True
    s = path.splines.new("NURBS")
    s.points.add(len(points) - 1)
    for p, co in zip(s.points, points):
        p.co = (*co, 1)
    s.order_u = 4
    s.use_endpoint_u = True
    obj = bpy.data.objects.new(name, path)
    bpy.context.scene.collection.objects.link(obj)

    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    bpy.data.objects.remove(obj)
    bpy.data.objects.remove(prof_obj)
    bpy.data.curves.remove(path)
    bpy.data.curves.remove(prof)
    me.shade_smooth()
    return link(bpy.data.objects.new(name, me), collection)


def _catmull(pts, samples_per_seg=16):
    pts = [Vector(p) for p in pts]
    ext = [pts[0] * 2 - pts[1]] + pts + [pts[-1] * 2 - pts[-2]]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        for k in range(samples_per_seg):
            t = k / samples_per_seg
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(pts[-1])
    return out


def sweep_tube(name, path, half_w, half_t, flare=1.0, flare_len=0.18, binormal=(0, 1, 0), ring=32,
               collection="Piece", samples_per_seg=16):
    """Closed oval tube along a Catmull-Rom path. half_w runs along `binormal`, half_t
    across it. The ends swell by `flare` over the first/last `flare_len` of the length,
    which is how a pulled clay handle meets a wall."""
    pts = _catmull(path, samples_per_seg) if samples_per_seg > 1 else [Vector(p) for p in path]
    bm = bmesh.new()
    rings = []
    n = len(pts)
    tangents = [(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]).normalized() for i in range(n)]
    if binormal is not None:
        Bs = [Vector(binormal).normalized()] * n
    else:   # rotation-minimising frame (parallel transport) for springs, cables, any 3D path
        t0 = tangents[0]
        seed = Vector((0, 0, 1)) if abs(t0.z) < 0.9 else Vector((1, 0, 0))
        Bs = [t0.cross(seed).normalized()]
        for i in range(1, n):
            q = tangents[i - 1].rotation_difference(tangents[i])
            Bs.append((q @ Bs[-1]).normalized())
    for i, p in enumerate(pts):
        T = tangents[i]
        B = Bs[i]
        N = B.cross(T).normalized()
        u = i / (n - 1)
        e = min(u, 1 - u) / flare_len
        sm = 0.0 if e >= 1 else 1 - (3 * e * e - 2 * e ** 3)   # smoothstep: 1 at the end, 0 inside
        s = 1 + (flare - 1) * sm
        rings.append([bm.verts.new(p + B * (half_w * s * math.cos(a)) + N * (half_t * s * math.sin(a)))
                      for a in (k / ring * math.tau for k in range(ring))])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(ring):
            bm.faces.new((r0[k], r0[(k + 1) % ring], r1[(k + 1) % ring], r1[k]))
    bm.faces.new(list(reversed(rings[0])))
    bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return new_mesh_object(name, bm, collection)


def bounce_card(name, location, target, size=(0.6, 0.4), strength=1.0, color="#ffffff"):
    """Emissive white card, invisible to camera: what glossy things reflect in a real studio."""
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=0.5)
    bmesh.ops.scale(bm, vec=(size[0], size[1], 1), verts=bm.verts)
    ob = new_mesh_object(name, bm, collection="Lights", smooth=False)
    ob.location = location
    ob.rotation_euler = (Vector(target) - Vector(location)).to_track_quat("Z", "Y").to_euler()
    m, nt, b = material(name)
    b.inputs["Base Color"].default_value = (0, 0, 0, 1)
    b.inputs["Emission Color"].default_value = hex_rgba(color)
    b.inputs["Emission Strength"].default_value = strength
    assign(ob, m)
    ob.visible_camera = False
    ob.visible_shadow = False
    return ob


def boolean(target, other, op="UNION", remove_other=True):
    m = target.modifiers.new("Bool", "BOOLEAN")
    m.operation = op
    m.solver = "EXACT"
    m.object = other
    apply_modifiers(target)
    if remove_other:
        bpy.data.objects.remove(other)
    return target


def voxel_remesh(obj, voxel=0.0004, adaptivity=0.0):
    m = obj.modifiers.new("Remesh", "REMESH")
    m.mode = "VOXEL"
    m.voxel_size = voxel
    m.adaptivity = adaptivity
    m.use_smooth_shade = True
    apply_modifiers(obj)
    return obj


def smooth_near(obj, centers, radius, iterations=20, factor=0.5):
    """Laplacian-smooth only the vertices within `radius` of any centre (object space):
    turns hard boolean seams into fillets without softening the rest of the mesh."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    cs = [Vector(c) for c in centers]
    sel = [v for v in bm.verts if min((v.co - c).length for c in cs) < radius]
    for _ in range(iterations):
        bmesh.ops.smooth_vert(bm, verts=sel, factor=factor, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.shade_smooth()
    return len(sel)


def mesh_report(obj) -> dict:
    """Printability numbers: non-manifold edges, loose parts, volume, bounding size (mm)."""
    bm = bmesh.new()
    dg = bpy.context.evaluated_depsgraph_get()
    bm.from_object(obj, dg)
    bm.transform(obj.matrix_world)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    # count connected parts
    seen, parts = set(), 0
    for v in bm.verts:
        if v.index in seen:
            continue
        parts += 1
        stack = [v]
        while stack:
            x = stack.pop()
            if x.index in seen:
                continue
            seen.add(x.index)
            stack.extend(e.other_vert(x) for e in x.link_edges)
    vol = bm.calc_volume(signed=True)
    xs = [v.co for v in bm.verts]
    lo = Vector((min(c.x for c in xs), min(c.y for c in xs), min(c.z for c in xs)))
    hi = Vector((max(c.x for c in xs), max(c.y for c in xs), max(c.z for c in xs)))
    out = {"object": obj.name, "faces": len(bm.faces), "non_manifold_edges": non_manifold,
           "parts": parts, "volume_cm3": round(vol * 1e6, 2),
           "size_mm": [round((hi - lo)[i] * 1000, 1) for i in range(3)]}
    bm.free()
    out["watertight"] = out["non_manifold_edges"] == 0 and out["volume_cm3"] > 0
    return out


def export_stl(obj, path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for o in bpy.context.scene.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.wm.stl_export(filepath=str(path), export_selected_objects=True,
                          global_scale=1000.0, apply_modifiers=True)


# ---------------------------------------------------------------- materials
def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return m, nt, bsdf


def hex_rgba(h, a=1.0):
    h = h.lstrip("#")
    srgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in srgb]
    return (*lin, a)


def assign(obj, mat):
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def node(nt, kind, **inputs):
    n = nt.nodes.new(kind)
    for k, v in inputs.items():
        if k in n.inputs:
            n.inputs[k].default_value = v
        else:
            setattr(n, k, v)
    return n


def ramp(nt, stops):
    """ColorRamp from [(pos, '#hex'), ...]."""
    r = nt.nodes.new("ShaderNodeValToRGB")
    els = r.color_ramp.elements
    while len(els) > 1:
        els.remove(els[-1])
    els[0].position, els[0].color = stops[0][0], hex_rgba(stops[0][1])
    for pos, col in stops[1:]:
        e = els.new(pos)
        e.color = hex_rgba(col)
    return r


def mat_simple(name, color, roughness=0.5, metallic=0.0, **extra):
    m, nt, b = material(name)
    b.inputs["Base Color"].default_value = hex_rgba(color)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Metallic"].default_value = metallic
    for k, v in extra.items():
        b.inputs[k].default_value = v
    return m


def mat_backdrop(name="Backdrop", color="#e9e4dc"):
    """Warm paper sweep with a very faint fibre noise so it doesn't look CG-flat."""
    m, nt, b = material(name)
    tex = node(nt, "ShaderNodeTexNoise", Scale=900.0, Detail=2.0)
    r = ramp(nt, [(0.35, _shade(color, 0.96)), (0.65, color)])
    nt.links.new(tex.outputs["Fac"], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


def _shade(h, f):
    h = h.lstrip("#")
    c = [min(255, max(0, int(int(h[i:i + 2], 16) * f))) for i in (0, 2, 4)]
    return "#%02x%02x%02x" % tuple(c)


# ---------------------------------------------------------------- stage
def studio_sweep(width=4.0, front=1.5, back=0.7, height=2.0, radius=0.5, color="#e6d6c0"):
    """Seamless curved backdrop (floor curving up into a back wall), like a photo studio.
    The floor runs from y=-front to the curve, which ends in the wall at y=back."""
    bm = bmesh.new()
    prof = [(-front, 0.0)]
    y0 = back - radius
    prof.append((y0, 0.0))
    for i in range(1, 33):
        a = (math.pi / 2) * i / 32
        prof.append((y0 + radius * math.sin(a), radius * (1 - math.cos(a))))
    prof.append((back, height))
    rows = []
    for x in (-width / 2, width / 2):
        rows.append([bm.verts.new((x, y, z)) for y, z in prof])
    for i in range(len(prof) - 1):
        bm.faces.new((rows[0][i], rows[1][i], rows[1][i + 1], rows[0][i + 1]))
    obj = new_mesh_object("Backdrop", bm, collection="Stage")
    assign(obj, mat_backdrop(color=color))
    return obj


def area_light(name, location, target, size, energy, color=(1, 1, 1), shape="RECTANGLE", size_y=None,
               spread_deg=180.0):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = energy
    ld.spread = math.radians(spread_deg)
    ld.color = color
    ld.shape = shape
    ld.size = size
    if size_y:
        ld.size_y = size_y
    ob = bpy.data.objects.new(name, ld)
    ob.location = location
    d = Vector(target) - Vector(location)
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    ob.visible_camera = False      # never show the softbox itself in frame
    link(ob, "Lights")
    return ob


def three_point_lights(center=(0, 0, 0.05), scale=1.0, warm=True, key=40.0, fill_ratio=4.0, rim=25.0,
                       key_size=0.4, rim_spread=35.0, key_dir=(-0.42, -0.42, 0.45), sweep_light=0.0):
    """Softbox key (camera left, ~45 deg up), weaker fill (camera right, key/fill_ratio),
    narrow-spread strip rim behind so it grazes the subject without painting the sweep."""
    c = Vector(center)
    key_col = (1.0, 0.93, 0.85) if warm else (1, 1, 1)
    s2 = scale ** 2
    area_light("Key", c + Vector(key_dir) * scale, c, key_size * scale, key * s2, key_col)
    if sweep_light:
        # broad wash on the back of the sweep so it falls off evenly with no pool edge
        area_light("SweepWash", c + Vector((0, -0.2, 1.4)) * scale, c + Vector((0, 0.9, 0.2)) * scale,
                   2.5 * scale, sweep_light * s2, key_col)
    area_light("Fill", c + Vector((0.6, -0.35, 0.15)) * scale, c, 0.8 * scale, key / fill_ratio * s2, (0.9, 0.95, 1.0))
    area_light("Rim", c + Vector((0.2, 0.5, 0.3)) * scale, c, 0.08 * scale, rim * s2,
               (0.95, 0.97, 1.0), size_y=0.4 * scale, spread_deg=rim_spread)


def world_soft(strength=0.25, color="#d9dde3"):
    w = bpy.context.scene.world
    w.use_nodes = True
    bg = w.node_tree.nodes.get("Background") or w.node_tree.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = hex_rgba(color)
    bg.inputs["Strength"].default_value = strength
    out = w.node_tree.nodes.get("World Output") or w.node_tree.nodes.new("ShaderNodeOutputWorld")
    w.node_tree.links.new(bg.outputs["Background"], out.inputs["Surface"])


# ---------------------------------------------------------------- cameras / render
def camera_from_spec(name, c, aspect):
    cd = bpy.data.cameras.new(name)
    cd.sensor_fit = "VERTICAL"
    cd.angle_y = math.radians(c.get("fov_deg", 35))
    cd.clip_start = 0.005
    ob = bpy.data.objects.new(name, cd)
    ob.location = c["position"]
    d = Vector(c["target"]) - Vector(c["position"])
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    if c.get("dof_fstop"):
        cd.dof.use_dof = True
        cd.dof.focus_distance = d.length
        cd.dof.aperture_fstop = c["dof_fstop"]
    link(ob, "Cameras")
    return ob


def setup_render(samples=128, size=(960, 720), look="AgX - Medium High Contrast", exposure=0.0):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = samples
    cy.use_adaptive_sampling = True
    cy.adaptive_threshold = 0.02
    cy.use_denoising = True
    cy.denoiser = "OPENIMAGEDENOISE"
    cy.max_bounces = 8
    cy.glossy_bounces = 4
    cy.transmission_bounces = 8
    cy.caustics_reflective = False
    cy.caustics_refractive = False
    sc.render.resolution_x, sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = look
    except TypeError:
        pass
    sc.view_settings.exposure = exposure
    sc.render.image_settings.file_format = "PNG"
    return sc


def render_all(spec, out_dir: Path, samples=128, size=None, cams=None, **kw):
    """Render every spec camera (or the `cams` subset). Returns {cam: seconds}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = size or tuple(spec.get("render_size", (960, 720)))
    sc = setup_render(samples, size, **kw)
    times = {}
    for name, c in spec["cameras"].items():
        if cams and name not in cams:
            continue
        cam = bpy.data.objects.get("Cam_" + name) or camera_from_spec("Cam_" + name, c, size[0] / size[1])
        sc.camera = cam
        sc.render.filepath = str(out_dir / f"{name}.png")
        t = time.time()
        bpy.ops.render.render(write_still=True)
        times[name] = round(time.time() - t, 1)
        print(f"rendered {name} in {times[name]} s")
    return times
