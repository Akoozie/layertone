"""Production build: 04 orc warrior, realistic, all geometry from code.

usage: python build.py out_dir [--cache DIR] [--samples N] [--cams front,portrait] [--preview] [--clay] [--fast]
Meshes come from parts.py (SDF -> marching cubes) and hair.py (strands), cached as npz.
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent / "03_character"))
import bpy  # noqa: E402
import numpy as np  # noqa: E402
from mathutils import Vector  # noqa: E402

import mk  # noqa: E402  (03_character helpers: mesh_obj, eyes, HDRI, image_tex)
import curves  # noqa: E402
import head  # noqa: E402
import skin  # noqa: E402
from pose import J  # noqa: E402

sk = mk.sk
ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--cache", default="")
ap.add_argument("--samples", type=int, default=128)
ap.add_argument("--cams", default="")
ap.add_argument("--preview", action="store_true")
ap.add_argument("--clay", action="store_true")
ap.add_argument("--fast", action="store_true")
ap.add_argument("--rebuild", default="", help="comma list of parts to re-mesh, or 'all'")
ap.add_argument("--nohair", action="store_true")
a = ap.parse_args()
OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)
spec = sk.load_spec(HERE)
P = spec["production"]
CACHE = Path(a.cache) if a.cache else HERE.parents[1] / "out" / HERE.name / ("cache_fast" if a.fast else "cache")
py = sys.executable
if a.rebuild or not (CACHE / "torso.npz").exists():
    args = [py, str(HERE / "parts.py"), str(CACHE)] + (["--fast"] if a.fast else [])
    if a.rebuild and a.rebuild != "all":
        args += ["--only", a.rebuild]
    subprocess.run(args, check=True)
if not (CACHE / "hair_beard.npz").exists() or "hair" in a.rebuild or a.rebuild == "all":
    subprocess.run([py, str(HERE / "hair.py"), str(CACHE)], check=True)
TEX = mk.ASSETS


def load(name):
    return np.load(CACHE / f"{name}.npz")


sk.reset_scene()
mk.world_hdri(TEX / "studio_small_09" / P["hdri"], strength=P["hdri_strength"], rotate_deg=P["hdri_rot"],
              background=P["backdrop"], bg_strength=0.5)


# ------------------------------------------------------------------ materials
def scan(name, folder, tint, scale=3.0, rough_mul=1.0, bump=1.0, tint_mix=1.0, metallic=None, edge_wear=0.0,
         wear_col="#8a6a4c", coat=0.0, bw=False):
    """Poly Haven scan, box-projected in object space, tinted; optional edge wear from pointiness."""
    m, nt, b = sk.material(name)
    tc = sk.node(nt, "ShaderNodeTexCoord")
    base = TEX / folder / folder
    col = mk.image_tex(nt, f"{base}_diff_2k.jpg", "sRGB", tc.outputs["Object"], scale)
    rough = mk.image_tex(nt, f"{base}_rough_2k.jpg", "Non-Color", tc.outputs["Object"], scale)
    nor = mk.image_tex(nt, f"{base}_nor_gl_2k.jpg", "Non-Color", tc.outputs["Object"], scale)
    for t in (col, rough, nor):
        t.projection = "BOX"
        t.projection_blend = 0.3
    mix = sk.node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mix.inputs["Factor"].default_value = tint_mix
    if bw:
        g = sk.node(nt, "ShaderNodeRGBToBW")
        nt.links.new(col.outputs["Color"], g.inputs["Color"])
        gm = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(g.outputs["Val"], gm.inputs[0])
        gm.inputs[1].default_value = 1.6
        nt.links.new(gm.outputs[0], mix.inputs[6])
    else:
        nt.links.new(col.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = sk.hex_rgba(tint)
    last = mix.outputs[2]
    if edge_wear:
        geo = sk.node(nt, "ShaderNodeNewGeometry")
        mr = sk.node(nt, "ShaderNodeMapRange", **{"From Min": 0.5, "From Max": 0.56})
        nt.links.new(geo.outputs["Pointiness"], mr.inputs["Value"])
        wm = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
        nt.links.new(mr.outputs["Result"], wm.inputs[0])
        wm.inputs[1].default_value = edge_wear
        wmix = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
        nt.links.new(wm.outputs[0], wmix.inputs["Factor"])
        nt.links.new(last, wmix.inputs[6])
        wmix.inputs[7].default_value = sk.hex_rgba(wear_col)
        last = wmix.outputs[2]
    nt.links.new(last, b.inputs["Base Color"])
    rm = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
    nt.links.new(rough.outputs["Color"], rm.inputs[0])
    rm.inputs[1].default_value = rough_mul
    nt.links.new(rm.outputs[0], b.inputs["Roughness"])
    nm = sk.node(nt, "ShaderNodeNormalMap", Strength=bump)
    nt.links.new(nor.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if metallic is not None:
        b.inputs["Metallic"].default_value = metallic
    b.inputs["Coat Weight"].default_value = coat
    return m


def mat_metal(name="Metal"):
    """Dark forged steel: Poly Haven rust scan breaks up the roughness; polished high points."""
    m = scan(name, "rusty_metal_02", P["metal"], scale=2.5, rough_mul=1.0, bump=0.4, metallic=1.0,
             edge_wear=0.8, wear_col="#d6d2cb", bw=True)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    # darken recesses (grime) with AO
    ao = sk.node(nt, "ShaderNodeAmbientOcclusion", Distance=0.03)
    old = b.inputs["Base Color"].links[0].from_socket
    mix = sk.node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    nt.links.new(ao.outputs["AO"], mix.inputs["Factor"])
    mix.inputs[6].default_value = sk.hex_rgba("#3a3530")
    nt.links.new(old, mix.inputs[7])
    inv = sk.node(nt, "ShaderNodeMath", operation="SUBTRACT")
    inv.inputs[0].default_value = 1.0
    nt.links.new(ao.outputs["AO"], inv.inputs[1])
    mix2 = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
    nt.links.new(inv.outputs[0], mix2.inputs["Factor"])
    nt.links.new(old, mix2.inputs[6])
    mix2.inputs[7].default_value = sk.hex_rgba("#2a2622")
    nt.links.new(mix2.outputs[2], b.inputs["Base Color"])
    return m


def mat_skin():
    m, nt, b = sk.material("Skin")
    attr = sk.node(nt, "ShaderNodeAttribute")
    attr.attribute_name = "col"
    attr.attribute_type = "GEOMETRY"
    tc = sk.node(nt, "ShaderNodeTexCoord")
    # mottling: two scales of noise between darker olive and warmer yellow-green
    n1 = sk.node(nt, "ShaderNodeTexNoise", Scale=9.0, Detail=4.0, Roughness=0.55)
    n2 = sk.node(nt, "ShaderNodeTexNoise", Scale=26.0, Detail=3.0, Roughness=0.55)
    for n in (n1, n2):
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mot = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(n1.outputs["Fac"], mot.inputs[0]); mot.inputs[1].default_value = 0.7
    nt.links.new(n2.outputs["Fac"], mot.inputs[2])
    mr = sk.node(nt, "ShaderNodeMapRange", **{"From Min": 0.55, "From Max": 1.25})
    nt.links.new(mot.outputs[0], mr.inputs["Value"])
    ramp = sk.ramp(nt, [(0.0, P["skin_dark"]), (0.5, P["skin"]), (1.0, P["skin_warm"])])
    nt.links.new(mr.outputs["Result"], ramp.inputs["Fac"])
    mul = sk.node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    mul.inputs["Factor"].default_value = 1.0
    nt.links.new(ramp.outputs["Color"], mul.inputs[6])
    nt.links.new(attr.outputs["Color"], mul.inputs[7])
    # cavity: AO darkens creases (muscle borders, frown lines) like real skin
    ao = sk.node(nt, "ShaderNodeAmbientOcclusion", Distance=0.025)
    nt.links.new(mul.outputs[2], ao.inputs["Color"])
    cav = sk.node(nt, "ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    gam = sk.node(nt, "ShaderNodeMath", operation="POWER")
    nt.links.new(ao.outputs["AO"], gam.inputs[0]); gam.inputs[1].default_value = 1.6
    cav.inputs["Factor"].default_value = 1.0
    nt.links.new(mul.outputs[2], cav.inputs[6])
    comb = sk.node(nt, "ShaderNodeCombineColor")
    for k in ("Red", "Green", "Blue"):
        nt.links.new(gam.outputs[0], comb.inputs[k])
    nt.links.new(comb.outputs[0], cav.inputs[7])
    nt.links.new(cav.outputs[2], b.inputs["Base Color"])
    b.inputs["Subsurface Weight"].default_value = 1.0
    b.inputs["Subsurface Radius"].default_value = (1.0, 0.62, 0.4)
    b.inputs["Subsurface Scale"].default_value = P["sss_scale"]
    b.inputs["Specular IOR Level"].default_value = 0.5
    b.inputs["Coat Weight"].default_value = 0.05
    b.inputs["Coat Roughness"].default_value = 0.35
    # roughness varies (oilier on face/chest highlights)
    rr = sk.node(nt, "ShaderNodeMapRange", **{"To Min": P["skin_rough"] - 0.08, "To Max": P["skin_rough"] + 0.12})
    nt.links.new(n2.outputs["Fac"], rr.inputs["Value"])
    nt.links.new(rr.outputs["Result"], b.inputs["Roughness"])
    # pores + fine wrinkles: voronoi pits + small noise, bump only
    vor = sk.node(nt, "ShaderNodeTexVoronoi", Scale=1100.0)
    vor.feature = "DISTANCE_TO_EDGE" if False else "F1"
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    n3 = sk.node(nt, "ShaderNodeTexNoise", Scale=320.0, Detail=6.0, Roughness=0.7)
    nt.links.new(tc.outputs["Object"], n3.inputs["Vector"])
    hh = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
    nt.links.new(vor.outputs["Distance"], hh.inputs[0]); hh.inputs[1].default_value = 0.6
    nt.links.new(n3.outputs["Fac"], hh.inputs[2])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.22, Distance=0.0004)
    nt.links.new(hh.outputs[0], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


def mat_hair(name, melanin=0.95, rough=0.32):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    h = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    h.parametrization = "MELANIN"
    h.inputs["Melanin"].default_value = melanin
    h.inputs["Melanin Redness"].default_value = 0.15
    h.inputs["Roughness"].default_value = rough
    h.inputs["Radial Roughness"].default_value = 0.5
    h.inputs["Coat"].default_value = 0.2
    h.inputs["Random Roughness"].default_value = 0.3
    nt.links.new(h.outputs[0], out.inputs["Surface"])
    return m


if a.clay:
    clay = sk.mat_simple("clay", "#bdb6ae", 0.85)
    M = {k: clay for k in ("skin", "pants", "strap", "boot", "sole", "metal", "tusk", "leather")}
    M["hair"] = sk.mat_simple("hairclay", "#2a2522", 0.5)
else:
    M = {
        "skin": mat_skin(),
        "pants": scan("Pants", "brown_leather", P["pants"], scale=5.0, rough_mul=1.25, bump=0.7, edge_wear=0.0,
                      wear_col="#6b5a4c", coat=0.0),
        "strap": scan("Strap", "brown_leather", P["strap"], scale=3.5, rough_mul=0.95, bump=0.8, edge_wear=0.7,
                      wear_col="#a07a55"),
        "boot": scan("Boot", "brown_leather", P["boot"], scale=3.0, rough_mul=1.0, bump=1.0, edge_wear=0.6,
                     wear_col="#8a6e55"),
        "sole": sk.mat_simple("Sole", "#1f1a16", 0.7),
        "metal": mat_metal(),
        "band": scan("Band", "brown_leather", "#3a2a20", scale=6.0, tint_mix=1.0, bump=0.6),
        "tusk": sk.mat_simple("Tusk", "#c4ad80", 0.4, **{"Subsurface Weight": 0.3, "Subsurface Radius": (1, 0.8, 0.5),
                                                          "Subsurface Scale": 0.003}),
        "hair": mat_hair("Hair", P["hair"]),
    }
    M["leather"] = M["strap"]


# ------------------------------------------------------------------ meshes
HS = P.get("head_scale", 1.0)
PIV = J["head"] + np.array([0.0, 0.04, -0.17])


def HT(p):
    """Scale the head (and everything on it) about the neck; full scale below the neck."""
    p = np.asarray(p, float)
    w = np.clip((p[..., 2:3] - (PIV[2] - 0.07)) / 0.09, 0, 1)
    w = w * w * (3 - 2 * w)
    s = 1 + (HS - 1) * w
    return PIV + (p - PIV) * s


skin_parts = {"torso": skin.torso_colors, "head": skin.head_colors, "hand_l": skin.hand_colors, "hand_r": skin.hand_colors}
for name, fn in skin_parts.items():
    d = load(name)
    extra = {"nails": d["nails"]} if "nails" in d else {}
    v = HT(d["v"]) if name == "head" else d["v"]
    ob = mk.mesh_obj(name.title(), v, d["f"], colors=fn(d["v"], **extra))
    sk.assign(ob, M["skin"])
gear = {"pants": "pants", "boot_upper": "boot", "boot_sole": "sole", "boot_cuff": "strap", "belt": "strap",
        "strap": "strap", "pauldron": "metal", "bracer_l": "strap", "bracer_r": "strap", "bracer_rim_l": "metal",
        "bracer_rim_r": "metal", "knee_plate_l": "metal", "knee_plate_r": "metal", "knee_band_l": "strap",
        "knee_band_r": "strap"}
for name, mat in gear.items():
    d = load(name)
    sk.assign(mk.mesh_obj(name.title(), d["v"], d["f"]), M[mat])


def tube(name, pts, radii, mat, resolution=8, bevel_res=4):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 1.0
    cu.bevel_resolution = bevel_res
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


for i, (pts, rad) in enumerate(head.tusk_curves()):
    tube(f"Tusk{i}", HT(pts), [r * HS for r in rad], M["tusk"], resolution=10)

# eyes: small, dark amber, both looking at the front camera's lens height
iris = sk.mat_simple("IrisClay", "#3a3530", 0.3) if a.clay else mk.mat_eye("Iris", "#4a3214", "#9a6a22", 0.62, 0.26)
cornea = mk.mat_cornea()
look_at = np.array([0.0, -1.6, 1.8])
for s, c in zip((-1, 1), head.eyes()):
    g = look_at - c
    c = HT(c)
    g = look_at - c
    mk.eye(f"Eye{s}", c, head.EYE_R * HS, g / np.linalg.norm(g), iris, cornea, bulge=0.09)

# buckles, rivets, strap boss
import hardware  # noqa: E402
hardware.place(M, CACHE)

# hair
if not a.nohair:
    for p in sorted(CACHE.glob("hair_*.npz")):
        d = np.load(p)
        curves.strands(p.stem.title(), HT(d["pts"]), d["radius"], M["hair"])
    import hair as H  # noqa: E402
    bpy.ops.mesh.primitive_uv_sphere_add(radius=H.BUN_R * 0.82 * HS, location=HT(H.BUN), segments=32, ring_count=16)
    core = bpy.context.active_object
    core.scale = (1, 1, 0.8)
    bpy.ops.object.shade_smooth()
    sk.assign(core, sk.mat_simple("BunCore", "#0b0a09", 0.6))
    bpy.ops.mesh.primitive_torus_add(major_radius=0.019 * HS, minor_radius=0.0065 * HS, location=HT(H.BUN_BASE + np.array([0, 0, 0.011])))
    bpy.ops.object.shade_smooth()
    sk.assign(bpy.context.active_object, M.get("band", M["strap"]))

# ------------------------------------------------------------------ stage + lights
sweep = sk.studio_sweep(width=14.0, front=6.0, back=3.0, height=5.0, radius=1.2, color=P["backdrop"])
if not a.clay:
    # like the reference stage: light floor that darkens into a dark cove band, grey-blue wall above
    m, nt, b = sk.material("Stage")
    tc = sk.node(nt, "ShaderNodeTexCoord")
    sep = sk.node(nt, "ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    zr = sk.ramp(nt, [(0.0, "#a3a5a9"), (0.04, "#8e9094"), (0.25, "#3c3f44"), (0.75, "#44474d"), (1.15, P["backdrop"])])
    mz = sk.node(nt, "ShaderNodeMapRange", **{"From Min": 0.0, "From Max": 1.2})
    nt.links.new(sep.outputs["Z"], mz.inputs["Value"])
    nt.links.new(mz.outputs["Result"], zr.inputs["Fac"])
    b.inputs["Roughness"].default_value = 0.85
    nt.links.new(zr.outputs["Color"], b.inputs["Base Color"])
    sweep.data.materials.clear()
    sweep.data.materials.append(m)
L = P["lights"]
sk.area_light("Key", L["key_pos"], (0, 0, 1.35), L["key_size"], L["key"], (1.0, 0.97, 0.93))
sk.area_light("Fill", L["fill_pos"], (0, 0, 1.2), L["fill_size"], L["fill"], (0.92, 0.96, 1.0))
sk.area_light("Rim", L["rim_pos"], (0, 0, 1.5), L["rim_size"], L["rim"], (0.95, 0.97, 1.0), spread_deg=60)
sk.area_light("Top", (0, -0.3, 4.2), (0, 0, 1.2), 2.5, L["top"])

samples = 24 if a.preview else a.samples
size = tuple(spec["render_size"])
if a.preview:
    size = (size[0] // 2, size[1] // 2)
cams = [c for c in a.cams.split(",") if c] or None
lights = [o for o in bpy.data.objects if o.type == "LIGHT"]
home = {o: (tuple(o.location), tuple(o.rotation_euler)) for o in lights}
times = {}
for cn, cs in spec["cameras"].items():
    if cams and cn not in cams:
        continue
    v = np.array(cs["target"]) - np.array(cs["position"])
    ang = math.atan2(v[1], v[0]) - math.pi / 2
    sweep.rotation_euler = (0, 0, ang)
    for lo, (loc, rot) in home.items():            # the set turns with the camera, like a photo studio
        c, s_ = math.cos(ang), math.sin(ang)
        lo.location = (c * loc[0] - s_ * loc[1], s_ * loc[0] + c * loc[1], loc[2])
        lo.rotation_euler = (rot[0], rot[1], rot[2] + ang)
    times.update(sk.render_all({"cameras": {cn: cs}}, OUT, samples=samples, size=size, exposure=P.get("exposure", 0.0)))
sk.save_blend(OUT / "scene.blend")
nv = sum(len(o.data.vertices) for o in bpy.data.objects if o.type == "MESH")
ns = sum(len(o.data.curves) for o in bpy.data.objects if o.type == "CURVES")
(OUT / "build_report.json").write_text(json.dumps({"render_seconds": times, "mesh_vertices": nv,
                                                   "hair_strands": ns}, indent=1))
print("MESH total vertices", nv, "strands", ns)
