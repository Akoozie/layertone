"""Production build: 03 character, "Juni", a 9-year-old waving hello.

usage: python build.py out_dir [--cache DIR] [--samples N] [--cams hero,face] [--preview] [--clay] [--fast]
Meshes come from character.py (SDF clay -> marching cubes), cached as npz.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpy  # noqa: E402
import numpy as np  # noqa: E402

import body  # noqa: E402
import character  # noqa: E402
import head  # noqa: E402
import mk  # noqa: E402
import skin  # noqa: E402
from pose import J  # noqa: E402

sk = mk.sk
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--cache", default="")
ap.add_argument("--samples", type=int, default=160)
ap.add_argument("--cams", default="")
ap.add_argument("--preview", action="store_true")
ap.add_argument("--clay", action="store_true")
ap.add_argument("--fast", action="store_true", help="coarse voxels for layout checks")
ap.add_argument("--rebuild", default="", help="comma list of parts to re-mesh, or 'all'")
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
spec = sk.load_spec(HERE)
P = spec["production"]
CACHE = Path(a.cache) if a.cache else HERE.parents[1] / "out" / HERE.name / ("cache_fast" if a.fast else "cache")
need = [n for n in character.PARTS if not (CACHE / f"{n}.npz").exists()]
if a.rebuild == "all":
    need = list(character.PARTS)
elif a.rebuild:
    need = sorted(set(need) | set(a.rebuild.split(",")))
if need:
    character.build(CACHE, need, a.fast)


def load(name):
    return np.load(CACHE / f"{name}.npz")


sk.reset_scene()
mk.world_hdri(mk.ASSETS / P["hdri"], strength=P["hdri_strength"], rotate_deg=P["hdri_rot"],
              background=P["backdrop"], bg_strength=0.6)
TEX = mk.ASSETS


# ------------------------------------------------------------------ materials
def clay(name):
    return sk.mat_simple(name, "#bdb6ae", 0.9)


def fabric(name, folder, tint, scale=3.7, rough_mul=1.0, bump=1.0, tint_mix=1.0, sheen=0.4):
    """Poly Haven scanned fabric, box-projected in object space, multiplied by a tint."""
    m, nt, b = sk.material(name)
    tc = sk.node(nt, "ShaderNodeTexCoord")
    base = TEX / folder / folder
    col = mk.image_tex(nt, f"{base}_diff_1k.jpg", "sRGB", tc.outputs["Object"], scale)
    rough = mk.image_tex(nt, f"{base}_rough_1k.jpg", "Non-Color", tc.outputs["Object"], scale)
    nor = mk.image_tex(nt, f"{base}_nor_gl_1k.jpg", "Non-Color", tc.outputs["Object"], scale)
    for t in (col, rough, nor):
        t.projection = "BOX"
        t.projection_blend = 0.3
    hsv = sk.node(nt, "ShaderNodeRGBToBW")
    nt.links.new(col.outputs["Color"], hsv.inputs["Color"])
    mix = sk.node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mix.inputs["Factor"].default_value = tint_mix
    nt.links.new(col.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = sk.hex_rgba(tint)
    # brighten the texture's value so the tint reads at its intended strength
    gain = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(hsv.outputs["Val"], gain.inputs[0])
    gain.inputs[1].default_value = 1.0
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    rm = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(rough.outputs["Color"], rm.inputs[0])
    rm.inputs[1].default_value = rough_mul
    nt.links.new(rm.outputs[0], b.inputs["Roughness"])
    nm = sk.node(nt, "ShaderNodeNormalMap", Strength=bump)
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Sheen Weight"].default_value = sheen
    b.inputs["Sheen Roughness"].default_value = 0.5
    return m


def striped_socks(name):
    m = fabric(name, "cotton_jersey", "#ffffff", scale=6.0, tint_mix=0.0, sheen=0.3)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = sk.node(nt, "ShaderNodeTexCoord")
    sep = sk.node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    wave = sk.node(nt, "ShaderNodeMath", operation="SINE")
    sc = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(sep.outputs["Z"], sc.inputs[0])
    sc.inputs[1].default_value = 2 * math.pi / 0.028        # 28 mm stripe period
    nt.links.new(sc.outputs[0], wave.inputs[0])
    st = sk.node(nt, "ShaderNodeMapRange", **{"From Min": -0.15, "From Max": 0.15})
    nt.links.new(wave.outputs[0], st.inputs["Value"])
    mixc = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(st.outputs["Result"], mixc.inputs["Factor"])
    mixc.inputs[6].default_value = sk.hex_rgba(P["sock_a"])
    mixc.inputs[7].default_value = sk.hex_rgba(P["sock_b"])
    old = b.inputs["Base Color"].links[0].from_socket
    mul = sk.node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(mixc.outputs[2], mul.inputs[6])
    nt.links.new(old, mul.inputs[7])
    nt.links.new(mul.outputs[2], b.inputs["Base Color"])
    return m


def mat_hair(name="Hair"):
    m, nt, b = sk.material(name)
    b.inputs["Base Color"].default_value = sk.hex_rgba(P["hair"])
    b.inputs["Roughness"].default_value = 0.48
    b.inputs["Coat Weight"].default_value = 0.0
    b.inputs["Anisotropic"].default_value = 0.6
    tg = sk.node(nt, "ShaderNodeTangent")
    tg.direction_type = "RADIAL"
    tg.axis = "X"                      # strands run front-to-back over the skull, up to the buns
    nt.links.new(tg.outputs["Tangent"], b.inputs["Tangent"])
    tcv = sk.node(nt, "ShaderNodeTexCoord")
    nv = sk.node(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=3.0)
    nt.links.new(tcv.outputs["Object"], nv.inputs["Vector"])
    cr = sk.ramp(nt, [(0.3, P["hair"]), (0.7, P["hair2"])])
    b.inputs["Base Color"].default_value = sk.hex_rgba(P["hair"])
    tc = sk.node(nt, "ShaderNodeTexCoord")
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=1400.0, Detail=2.0)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.15, Distance=0.0003)
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_rubber(name, color):
    m, nt, b = sk.material(name)
    b.inputs["Base Color"].default_value = sk.hex_rgba(color)
    b.inputs["Roughness"].default_value = 0.7
    tc = sk.node(nt, "ShaderNodeTexCoord")
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=600.0, Detail=2.0)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.08, Distance=0.0002)
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


if a.clay:
    M = {k: clay(k) for k in ("skin", "hair", "hoodie", "shorts", "socks", "upper", "sole", "lace", "tie", "dark", "patch", "metal")}
else:
    M = {
        "skin": mk.mat_skin(sss_scale=P["sss_scale"], rough=P["skin_rough"]),
        "hair": mat_hair(),
        "hoodie": fabric("Hoodie", "jogging_melange", P["hoodie"], scale=4.5, bump=0.6, sheen=0.12),
        "shorts": fabric("Shorts", "denim_fabric_04", P["shorts"], scale=4.0, tint_mix=P["shorts_tint"], bump=0.8, sheen=0.1),
        "socks": striped_socks("Socks"),
        "upper": fabric("Upper", "leather_white", P["upper"], scale=5.0, tint_mix=1.0, bump=0.4, sheen=0.0),
        "sole": mat_rubber("Sole", P["sole"]),
        "lace": sk.mat_simple("Lace", "#f1eee8", 0.8),
        "tie": sk.mat_simple("Tie", P["tie"], 0.55),
        "dark": sk.mat_simple("Lash", "#1a100b", 0.5),
        "patch": sk.mat_simple("Patch", P["patch"], 0.75),
        "metal": sk.mat_simple("Metal", "#c9c4ba", 0.3, metallic=1.0),
    }
    M["upper"].node_tree.nodes["Principled BSDF"].inputs["Coat Weight"].default_value = 0.2
iris = sk.mat_simple("IrisClay", "#8a8580", 0.3) if a.clay else mk.mat_eye("Iris", P["iris"], P["iris2"])
cornea = mk.mat_cornea()

# ------------------------------------------------------------------ head group (tilted together)
pivot, R = head.NECK_PIVOT, body.head_rot()


def tilt(p):
    return mk.transform_points(p, pivot, R) + np.array([0, 0, -P["head_drop"]])   # shorter neck


hd = load("head")
hv = hd["v"]
ob = mk.mesh_obj("Head", tilt(hv), hd["f"], colors=skin.head_colors(hv, mouth_surf=float(hd["mouth_surf"]),
                                                             brows=[(hd[f"brow{s}_p"], hd[f"brow{s}_r"]) for s in (-1, 1)]))
sk.assign(ob, M["skin"])
if a.clay:
    M["teeth"] = M["tongue"] = M["skin"]
else:
    M["teeth"] = sk.mat_simple("Teeth", "#f3ede2", 0.3, **{"Subsurface Weight": 0.2})
    M["tongue"] = sk.mat_simple("Tongue", "#b5524c", 0.45, **{"Subsurface Weight": 0.5})
for nm in ("teeth", "tongue"):
    sk.assign(mk.mesh_obj(nm.title(), tilt(hd[nm + "_v"]), hd[nm + "_f"]), M[nm])
hr = load("hair")
sk.assign(mk.mesh_obj("Hair", tilt(hr["v"]), hr["f"]), M["hair"])
cam_hero = np.array(spec["cameras"]["hero"]["position"])
mid = tilt(np.mean(head.eye_centres(), 0)[None])[0]
look_at = mid + (cam_hero - mid) / np.linalg.norm(cam_hero - mid) * P["gaze_dist"]   # both eyes on one point
for s, c in zip((-1, 1), head.eye_centres()):
    cw = tilt(c[None])[0]
    g = look_at - cw
    mk.eye(f"Eye{s}", cw, head.EYE_R, g / np.linalg.norm(g), iris, cornea)


def tube(name, pts, radii, mat, resolution=6):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 1.0
    cu.bevel_resolution = 3
    cu.use_fill_caps = True
    sp = cu.splines.new("NURBS")
    sp.points.add(len(pts) - 1)
    for p, q, r in zip(sp.points, pts, radii):
        p.co = (*q, 1.0)
        p.radius = r
    sp.use_endpoint_u = True
    sp.order_u = 3
    sp.resolution_u = resolution
    ob = bpy.data.objects.new(name, cu)
    sk.link(ob)
    sk.assign(ob, mat)
    return ob


for s in (-1, 1):
    for k in ("lash", "lowlash"):
        tube(f"{k}{s}", tilt(hd[f"{k}{s}_p"]), hd[f"{k}{s}_r"], M["dark"])
for c, axis in body.bun_ties():
    cw = tilt(c[None])[0]
    aw = R @ axis
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0285, minor_radius=0.0062, major_segments=64, minor_segments=16,
                                     location=cw)
    t = bpy.context.active_object
    t.rotation_mode = "QUATERNION"
    from mathutils import Vector
    t.rotation_quaternion = Vector(aw).to_track_quat("Z", "Y")
    for p in t.data.polygons:
        p.use_smooth = True
    sk.assign(t, M["tie"])

# ------------------------------------------------------------------ body
for side in ("l", "r"):
    hnd = load("hand_" + side)
    sk.assign(mk.mesh_obj("Hand_" + side, hnd["v"], hnd["f"], colors=skin.hand_colors(hnd["v"], hnd["nails"])), M["skin"])
lg = load("legs")
sk.assign(mk.mesh_obj("Legs", lg["v"], lg["f"], colors=skin.leg_colors(lg["v"], [J["knee_l"] + (0, -0.03, 0), J["knee_r"] + (0, -0.03, 0)])), M["skin"])
for name, mat in (("socks", "socks"), ("shorts", "shorts"), ("hoodie", "hoodie"), ("shoes_up", "upper"),
                  ("shoes_sole", "sole")):
    d = load(name)
    sk.assign(mk.mesh_obj(name.title(), d["v"], d["f"]), M[mat])
_, _, laces = body.build_shoes(0.02)
for i, row in enumerate(laces):
    tube(f"lace{i}", np.array(row), [0.0038, 0.0042, 0.0038], M["lace"])
# hoodie drawstrings hanging from the collar
for s in (-1, 1):
    top = np.array([s * 0.024, -0.075, 0.795])
    pts = np.array([top, top + (s * 0.004, -0.012, -0.04), top + (s * 0.008, -0.022, -0.085),
                    top + (s * 0.006, -0.028, -0.115 - 0.01 * (s > 0))])
    tube(f"cord{s}", pts, [0.0028] * 4, M["lace"])
    tip = pts[-1]
    tube(f"aglet{s}", np.array([tip, tip + (0, -0.002, -0.016)]), [0.0034, 0.0032], M["tie"])
    bpy.ops.mesh.primitive_torus_add(major_radius=0.0048, minor_radius=0.0016, location=top + (0, -0.002, 0.001))
    ey = bpy.context.active_object
    ey.rotation_euler = (math.radians(80), 0, 0)
    for p in ey.data.polygons:
        p.use_smooth = True
    sk.assign(ey, M["metal"])
# chest patch: a small embroidered star on her left chest
st = body.star_points(np.array([0.062, -0.11, 0.72]), np.array([0.25, -1.0, 0.05]), 0.02, 0.009)
bpy.ops.mesh.primitive_circle_add(vertices=10, radius=1.0, fill_type="NGON")
star = bpy.context.active_object
for v, p in zip(star.data.vertices, st):
    v.co = p
star.name = "StarPatch"
sol = star.modifiers.new("solid", "SOLIDIFY")
sol.thickness = 0.0025
bev = star.modifiers.new("bevel", "BEVEL")
bev.width = 0.0012
bev.segments = 3
sk.assign(star, M["patch"])

# ------------------------------------------------------------------ stage, lights, cameras
sweep = sk.studio_sweep(width=9.0, front=4.0, back=1.6, height=3.2, radius=1.5, color=P["backdrop"])
L = P["lights"]
sk.three_point_lights(center=(0, 0, 0.7), scale=L["scale"], key=L["key"], fill_ratio=L["fill_ratio"],
                      rim=L["rim"], key_size=L["key_size"], rim_spread=L["rim_spread"],
                      key_dir=tuple(L["key_dir"]), sweep_light=L["sweep"])
if L.get("face_kick"):
    sk.area_light("FaceKick", (0.5, -1.2, 1.25), (0, -0.05, 1.0), 0.3, L["face_kick"], (1.0, 0.95, 0.9))
if L.get("hair_rim"):
    sk.area_light("HairRim", (-0.7, 0.9, 1.6), (0, 0, 1.05), 0.25, L["hair_rim"], (0.9, 0.95, 1.0), spread_deg=50)

samples = 32 if a.preview else a.samples
size = tuple(spec["render_size"])
if a.preview:
    size = (size[0] // 2, size[1] // 2)
cams = [c for c in a.cams.split(",") if c] or None
for l in bpy.data.lights:
    if l.name == "Key":
        l.shape = "DISK"            # round catchlights in the eyes
        l.size = L["key_size"] * L["scale"]
light_home = {o: (tuple(o.location), tuple(o.rotation_euler)) for o in bpy.data.objects if o.type == "LIGHT"}
for o in light_home:
    o.rotation_mode = "XYZ"
light_home = {o: (tuple(o.location), tuple(o.rotation_euler)) for o in light_home}
times = {}
for cn, cs in spec["cameras"].items():
    if cams and cn not in cams:
        continue
    # turn the sweep so its curved wall is behind the subject for this camera (no horizon line)
    # and turn the lights with it, like a photographer re-setting the softboxes per shot
    v = np.array(cs["target"]) - np.array(cs["position"])
    ang = math.atan2(v[1], v[0]) - math.pi / 2
    sweep.rotation_euler = (0, 0, ang)
    for lo, (loc, rot) in light_home.items():
        c, s_ = math.cos(ang), math.sin(ang)
        lo.location = (c * loc[0] - s_ * loc[1], s_ * loc[0] + c * loc[1], loc[2])
        lo.rotation_euler = (rot[0], rot[1], rot[2] + ang)
    times.update(sk.render_all({"cameras": {cn: cs}}, OUT, samples=samples, size=size, exposure=P.get("exposure", 0.0)))
sk.save_blend(OUT / "scene.blend")
nv = sum(len(o.data.vertices) for o in bpy.data.objects if o.type == "MESH")
(OUT / "build_report.json").write_text(json.dumps({"render_seconds": times, "mesh_vertices": nv,
                                                   "parts": list(character.PARTS)}, indent=1))
print("MESH total vertices", nv)
