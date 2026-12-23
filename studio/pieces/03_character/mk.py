"""Blender-side helpers for the character: meshes from arrays, eyes, materials, HDRI."""
import math
import sys
from pathlib import Path

import bpy  # noqa: F401  (must precede bmesh)
import bmesh  # noqa: F401
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "production"))
import studio_kit as sk  # noqa: E402

ASSETS = Path.home() / "studio" / "assets"


def mesh_obj(name, verts, faces, collection="Piece", smooth=True, colors=None, attrs=None):
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    nf = len(faces)
    me.loops.add(nf * 3)
    me.loops.foreach_set("vertex_index", np.asarray(faces, np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, nf * 3, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(nf, 3, np.int32))
    me.update(calc_edges=True)
    me.validate()
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(nf, bool))
    if colors is not None:
        ca = me.color_attributes.new("col", "FLOAT_COLOR", "POINT")
        c = np.ones((len(verts), 4), np.float32)
        c[:, :3] = colors
        ca.data.foreach_set("color", c.ravel())
    for an, av in (attrs or {}).items():
        a = me.attributes.new(an, "FLOAT", "POINT")
        a.data.foreach_set("value", np.asarray(av, np.float32))
    ob = bpy.data.objects.new(name, me)
    sk.link(ob, collection)
    return ob


def transform_points(P, pivot, R):
    return (np.asarray(P) - pivot) @ np.asarray(R).T + pivot


def rot_xyz(deg):
    x, y, z = (math.radians(d) for d in deg)
    return np.array(Matrix.Rotation(z, 3, "Z") @ Matrix.Rotation(y, 3, "Y") @ Matrix.Rotation(x, 3, "X"))


def uv_sphere(name, r, segs=96, rings=48, collection="Piece"):
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=r)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    sk.link(ob, collection)
    return ob


def aim(ob, location, direction):
    """Local +Z of ob along direction."""
    ob.location = Vector(location)
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = Vector(direction).to_track_quat("Z", "Y")


# ------------------------------------------------------------------ materials
def mat_skin(name="Skin", base="#e2a888", sss_radius=(1.0, 0.42, 0.25), sss_scale=0.003, rough=0.48):
    m, nt, b = sk.material(name)
    attr = sk.node(nt, "ShaderNodeAttribute")
    attr.attribute_name = "col"
    attr.attribute_type = "GEOMETRY"
    nt.links.new(attr.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Subsurface Weight"].default_value = 1.0
    b.inputs["Subsurface Radius"].default_value = sss_radius
    b.inputs["Subsurface Scale"].default_value = sss_scale
    b.inputs["Roughness"].default_value = rough
    b.inputs["Specular IOR Level"].default_value = 0.45
    b.inputs["Coat Weight"].default_value = 0.05
    b.inputs["Coat Roughness"].default_value = 0.3
    # fine pore bump + broad soft variation in roughness
    tc = sk.node(nt, "ShaderNodeTexCoord")
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=900.0, Detail=3.0, Roughness=0.6)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.06, Distance=0.0002)
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_eye(name, iris="#6b4a2b", iris2="#b98a4a", iris_frac=0.66, pupil_frac=0.32):
    """Eyeball in object space: local +Z is the gaze. Sclera, iris with radial fibres,
    dark limbal ring, pupil. iris_frac/pupil_frac are radii as a fraction of the eye radius."""
    m, nt, b = sk.material(name)
    tc = sk.node(nt, "ShaderNodeTexCoord")
    sep = sk.node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    # radial distance from the gaze axis, normalised by eye radius (object space r = 1)
    x2 = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(sep.outputs["X"], x2.inputs[0]); nt.links.new(sep.outputs["X"], x2.inputs[1])
    y2 = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(sep.outputs["Y"], y2.inputs[0]); nt.links.new(sep.outputs["Y"], y2.inputs[1])
    s = sk.node(nt, "ShaderNodeMath", operation="ADD")
    nt.links.new(x2.outputs[0], s.inputs[0]); nt.links.new(y2.outputs[0], s.inputs[1])
    r = sk.node(nt, "ShaderNodeMath", operation="SQRT")
    nt.links.new(s.outputs[0], r.inputs[0])
    # back hemisphere -> sclera: add 2 to r where z < 0
    back = sk.node(nt, "ShaderNodeMath", operation="LESS_THAN")
    nt.links.new(sep.outputs["Z"], back.inputs[0]); back.inputs[1].default_value = 0.0
    rb = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(back.outputs[0], rb.inputs[0]); rb.inputs[1].default_value = 2.0
    nt.links.new(r.outputs[0], rb.inputs[2])
    # radial fibres: noise on angle
    ang = sk.node(nt, "ShaderNodeMath", operation="ARCTAN2")
    nt.links.new(sep.outputs["Y"], ang.inputs[0]); nt.links.new(sep.outputs["X"], ang.inputs[1])
    comb = sk.node(nt, "ShaderNodeCombineXYZ")
    angs = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(ang.outputs[0], angs.inputs[0]); angs.inputs[1].default_value = 9.0
    nt.links.new(angs.outputs[0], comb.inputs["X"])
    rs = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(rb.outputs[0], rs.inputs[0]); rs.inputs[1].default_value = 3.0
    nt.links.new(rs.outputs[0], comb.inputs["Y"])
    fib = sk.node(nt, "ShaderNodeTexNoise", Scale=2.2, Detail=6.0, Roughness=0.7)
    nt.links.new(comb.outputs[0], fib.inputs["Vector"])
    # colour ramp along r: pupil, inner iris (warm), outer iris, limbal ring, sclera
    rr = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")   # r + 0.06 * fibres
    nt.links.new(fib.outputs["Fac"], rr.inputs[0]); rr.inputs[1].default_value = 0.06
    nt.links.new(rb.outputs[0], rr.inputs[2])
    ramp = sk.ramp(nt, [(0.0, "#050403"), (pupil_frac - 0.01, "#050403"), (pupil_frac + 0.02, iris2),
                        (iris_frac * 0.78, iris), (iris_frac - 0.03, "#3a2614"), (iris_frac, "#1c130c"),
                        (iris_frac + 0.05, "#e9e2da"), (1.4, "#f2ede6"), (3.0, "#e3d6cc")])
    nt.links.new(rr.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.25
    b.inputs["Subsurface Weight"].default_value = 0.15
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.5, 0.4)
    b.inputs["Subsurface Scale"].default_value = 0.002
    return m


def mat_cornea(name="Cornea"):
    m, nt, b = sk.material(name)
    b.inputs["Base Color"].default_value = (1, 1, 1, 1)
    b.inputs["Roughness"].default_value = 0.0
    b.inputs["Transmission Weight"].default_value = 1.0
    b.inputs["IOR"].default_value = 1.376
    return m


def eye(name, centre, radius, gaze, iris_mat, cornea_mat, bulge=0.11, collection="Piece"):
    """Eyeball (object-space radius 1, scaled) + a cornea shell with a forward bulge."""
    ball = uv_sphere(name, 1.0, collection=collection)
    ball.scale = (radius,) * 3
    sk.assign(ball, iris_mat)
    aim(ball, centre, gaze)
    cor = uv_sphere(name + "_cornea", 1.0, collection=collection)
    me = cor.data
    for v in me.vertices:
        z = v.co.z
        rxy = math.hypot(v.co.x, v.co.y)
        if z > 0 and rxy < 0.72:
            t = 1 - (rxy / 0.72) ** 2
            v.co.z += bulge * t * t
    for v in me.vertices:
        v.co *= 1.012
    cor.scale = (radius,) * 3
    sk.assign(cor, cornea_mat)
    aim(cor, centre, gaze)
    cor.visible_shadow = False
    return ball, cor


def world_hdri(path, strength=1.0, rotate_deg=0.0, background=None, bg_strength=1.0):
    """HDRI lights the scene; `background` (hex) replaces what the camera sees."""
    w = bpy.context.scene.world
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    env = nt.nodes.new("ShaderNodeTexEnvironment")
    env.image = bpy.data.images.load(str(path))
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(rotate_deg))
    nt.links.new(tc.outputs["Generated"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], env.inputs["Vector"])
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = strength
    nt.links.new(env.outputs["Color"], bg.inputs["Color"])
    if background is None:
        nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
        return
    bg2 = nt.nodes.new("ShaderNodeBackground")
    bg2.inputs["Color"].default_value = sk.hex_rgba(background)
    bg2.inputs["Strength"].default_value = bg_strength
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(bg.outputs["Background"], mix.inputs[1])
    nt.links.new(bg2.outputs["Background"], mix.inputs[2])
    # glossy rays see a plain dim backdrop instead of the HDRI's strip lights, so eyes get one
    # clean catchlight (from the disk key) and no streaks
    mix2 = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Glossy Ray"], mix2.inputs["Fac"])
    nt.links.new(mix.outputs["Shader"], mix2.inputs[1])
    nt.links.new(bg2.outputs["Background"], mix2.inputs[2])
    nt.links.new(mix2.outputs["Shader"], out.inputs["Surface"])


def image_tex(nt, path, colorspace="sRGB", vector=None, scale=1.0):
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = bpy.data.images.load(str(path), check_existing=True)
    t.image.colorspace_settings.name = colorspace
    if vector is not None:
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (scale,) * 3
        nt.links.new(vector, mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], t.inputs["Vector"])
    return t
