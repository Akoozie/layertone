"""Production build: 01 coffee mug (speckled stoneware, black coffee, cork coaster).

usage: python studio/pieces/01_mug/build.py [out_dir] [--samples N] [--cams hero,side] [--preview]
All tunable numbers live in blockout.json -> "production" so critique passes are diffs there.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "production"))
import bpy  # noqa: E402,F401  (must precede bmesh)
import bmesh  # noqa: E402
import bpy  # noqa: E402
import studio_kit as sk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=str(HERE.parents[1] / "out" / HERE.name / "render"))
ap.add_argument("--samples", type=int, default=128)
ap.add_argument("--cams", default="")
ap.add_argument("--preview", action="store_true", help="half size, 32 samples")
a = ap.parse_args()
OUT = Path(a.out)
spec = sk.load_spec(HERE)
P = spec["production"]
L = P["lights"]
COASTER_H = 0.008

sk.reset_scene()
sk.world_soft(P.get("world", 0.2), "#dfe3ea")
sk.studio_sweep(color=P["backdrop"])
sk.three_point_lights(center=(0, 0, 0.05), scale=0.7, key=L["key"], fill_ratio=L["fill_ratio"],
                      rim=L["rim"], key_size=L["key_size"], key_dir=L["key_dir"], sweep_light=L["sweep"])
for c in P.get("bounce_cards", []):
    sk.bounce_card(c["name"], c["at"], c["look"], c["size"], c["strength"])


def link_noise(nt, tc, scale, detail=4.0, rough=0.5):
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=rough)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    return n


# ---------------------------------------------------------------- coaster (cork)
coaster = sk.lathe("Coaster", [(0, 0), (0.0535, 0), (0.0548, 0.0006), (0.0552, 0.0015), (0.0553, 0.004),
                               (0.0552, 0.0065), (0.0548, 0.0074), (0.0535, COASTER_H), (0, COASTER_H)],
                   steps=160, closed=False)
m, nt, b = sk.material("Cork")
tc = sk.node(nt, "ShaderNodeTexCoord")
# two granule sizes: big 2-5 mm cells and fine 0.5-1 mm, plus dark pits
big = sk.node(nt, "ShaderNodeTexVoronoi", Scale=420.0, Randomness=1.0)
fine = sk.node(nt, "ShaderNodeTexVoronoi", Scale=1500.0, Randomness=1.0)
pit = sk.node(nt, "ShaderNodeTexVoronoi", Scale=900.0, feature="F1")
warp = sk.node(nt, "ShaderNodeTexNoise", Scale=500.0, Detail=3.0)     # rounds off the cell shapes
nt.links.new(tc.outputs["Object"], warp.inputs["Vector"])
wv = sk.node(nt, "ShaderNodeVectorMath", operation="MULTIPLY_ADD")
wv.inputs[1].default_value = (0.0012, 0.0012, 0.0012)
nt.links.new(warp.outputs["Color"], wv.inputs[0])
nt.links.new(tc.outputs["Object"], wv.inputs[2])
for v in (big, fine, pit):
    nt.links.new(wv.outputs[0], v.inputs["Vector"])
gcol = sk.node(nt, "ShaderNodeMix", data_type="FLOAT", Factor=0.35)
nt.links.new(big.outputs["Color"], gcol.inputs[2])     # per-granule random value
nt.links.new(fine.outputs["Color"], gcol.inputs[3])
r = sk.ramp(nt, [(0.1, "#7f5432"), (0.45, "#9a6a40"), (0.7, "#a87a4c"), (0.95, "#b88a5a")])
nt.links.new(gcol.outputs[0], r.inputs["Fac"])
pitm = sk.node(nt, "ShaderNodeMath", operation="LESS_THAN")
pitm.inputs[1].default_value = 0.2
nt.links.new(pit.outputs["Distance"], pitm.inputs[0])
cmix = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
cmix.inputs[7].default_value = sk.hex_rgba("#3a2414")
nt.links.new(pitm.outputs[0], cmix.inputs[0])
nt.links.new(r.outputs["Color"], cmix.inputs[6])
nt.links.new(cmix.outputs[2], b.inputs["Base Color"])
b.inputs["Roughness"].default_value = 0.85
h = sk.node(nt, "ShaderNodeMath", operation="SUBTRACT")
nt.links.new(big.outputs["Distance"], h.inputs[0])
nt.links.new(pitm.outputs[0], h.inputs[1])
bump = sk.node(nt, "ShaderNodeBump", Strength=0.8, Distance=0.00025)
nt.links.new(h.outputs[0], bump.inputs["Height"])
nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
sk.assign(coaster, m)

# ---------------------------------------------------------------- mug body + handle
body = sk.lathe("Mug", [tuple(p) for p in P["mug_profile"]], steps=96, closed=False)
sk.add_subsurf(body, 2)
sk.apply_modifiers(body)

hp = P["handle"]
handle = sk.sweep_tube("Handle", [tuple(p) for p in hp["path"]], hp["half_width"], hp["half_thick"],
                       flare=hp["flare"], flare_len=hp["flare_len"])
sk.boolean(body, handle, "UNION")
sk.voxel_remesh(body, P["voxel_mm"] / 1000)
moved = sk.smooth_near(body, [(x, 0, z) for x, z in hp["joins"]], hp["fillet_radius"],
                       iterations=hp["fillet_iters"], factor=0.5)
body.location.z = COASTER_H

# glaze shader: outside speckled glaze, broken rim, cream liner inside, bare clay foot
m, nt, b = sk.material("Glaze")
tc = sk.node(nt, "ShaderNodeTexCoord")
geo = sk.node(nt, "ShaderNodeNewGeometry")
sep = sk.node(nt, "ShaderNodeSeparateXYZ")
nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
flat = sk.node(nt, "ShaderNodeVectorMath", operation="MULTIPLY")
flat.inputs[1].default_value = (1, 1, 0)
nt.links.new(tc.outputs["Object"], flat.inputs[0])
dot = sk.node(nt, "ShaderNodeVectorMath", operation="DOT_PRODUCT")
nt.links.new(flat.outputs[0], dot.inputs[0])
nt.links.new(geo.outputs["Normal"], dot.inputs[1])
rad = sk.node(nt, "ShaderNodeVectorMath", operation="LENGTH")
nt.links.new(flat.outputs[0], rad.inputs[0])
in_n = sk.node(nt, "ShaderNodeMath", operation="LESS_THAN")
in_n.inputs[1].default_value = 0.0
nt.links.new(dot.outputs["Value"], in_n.inputs[0])
in_r = sk.node(nt, "ShaderNodeMath", operation="LESS_THAN")
in_r.inputs[1].default_value = P["inner_r_max"]
nt.links.new(rad.outputs["Value"], in_r.inputs[0])
inside = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
nt.links.new(in_n.outputs[0], inside.inputs[0])
nt.links.new(in_r.outputs[0], inside.inputs[1])
# mottled cobalt: small +-12 % value clouds (8-15 mm features)
mot = link_noise(nt, tc, P["mottle_scale"], 5.0, 0.55)
gl = sk.ramp(nt, [(0.3, P["glaze_dark"]), (0.7, P["glaze"])])
nt.links.new(mot.outputs["Fac"], gl.inputs["Fac"])
# iron speckles 0.6-1.5 mm, random size per cell
spk = sk.node(nt, "ShaderNodeTexVoronoi", Scale=P["speckle_scale"], feature="F1", Randomness=1.0)
nt.links.new(tc.outputs["Object"], spk.inputs["Vector"])
sz = sk.node(nt, "ShaderNodeMapRange")
sz.inputs["To Min"].default_value = P["speckle_size"][0]
sz.inputs["To Max"].default_value = P["speckle_size"][1]
sepc = sk.node(nt, "ShaderNodeSeparateColor")
nt.links.new(spk.outputs["Color"], sepc.inputs["Color"])
nt.links.new(sepc.outputs[0], sz.inputs["Value"])
spk_m = sk.node(nt, "ShaderNodeMath", operation="LESS_THAN")
nt.links.new(spk.outputs["Distance"], spk_m.inputs[0])
nt.links.new(sz.outputs[0], spk_m.inputs[1])
gate = sk.node(nt, "ShaderNodeMath", operation="GREATER_THAN")   # only ~55 % of cells get a speckle
gate.inputs[1].default_value = 0.5
nt.links.new(sepc.outputs[1], gate.inputs[0])
spk_on = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY")
nt.links.new(spk_m.outputs[0], spk_on.inputs[0])
nt.links.new(gate.outputs[0], spk_on.inputs[1])
outer = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
outer.inputs[7].default_value = sk.hex_rgba("#17100b")
nt.links.new(spk_on.outputs[0], outer.inputs[0])
nt.links.new(gl.outputs["Color"], outer.inputs[6])
# rim break: irregular band, warm tan at the very edge fading through pale blue
rn = link_noise(nt, tc, 160.0, 3.0)
rnm = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
rnm.inputs[1].default_value = 0.004
rnm.inputs[2].default_value = -0.002
nt.links.new(rn.outputs["Fac"], rnm.inputs[0])
zj = sk.node(nt, "ShaderNodeMath", operation="ADD")
nt.links.new(sep.outputs["Z"], zj.inputs[0])
nt.links.new(rnm.outputs[0], zj.inputs[1])
rim = sk.node(nt, "ShaderNodeMapRange")
rim.inputs["From Min"].default_value = P["rim_z"] - P["rim_band"]
rim.inputs["From Max"].default_value = P["rim_z"]
nt.links.new(zj.outputs[0], rim.inputs["Value"])
rimc = sk.ramp(nt, [(0.0, P["glaze"]), (0.45, P["rim_break"]), (0.75, "#d8c8ad"), (1.0, "#c2a27c")])
nt.links.new(rim.outputs[0], rimc.inputs["Fac"])
rimf = sk.node(nt, "ShaderNodeMath", operation="GREATER_THAN")
rimf.inputs[1].default_value = 0.02
nt.links.new(rim.outputs[0], rimf.inputs[0])
outer2 = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
nt.links.new(rim.outputs[0], outer2.inputs[0])
nt.links.new(outer.outputs[2], outer2.inputs[6])
nt.links.new(rimc.outputs["Color"], outer2.inputs[7])
pool = sk.node(nt, "ShaderNodeMapRange")
pool.inputs["From Min"].default_value = P["foot_z"] + 0.007
pool.inputs["From Max"].default_value = P["foot_z"] + 0.0005
nt.links.new(zj.outputs[0], pool.inputs["Value"])
poolm = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
poolm.inputs[7].default_value = sk.hex_rgba("#0e1f3c")
nt.links.new(pool.outputs[0], poolm.inputs[0])
nt.links.new(outer2.outputs[2], poolm.inputs[6])
outer2 = poolm
liner = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
liner.inputs[7].default_value = sk.hex_rgba(P["liner"])
nt.links.new(inside.outputs[0], liner.inputs[0])
nt.links.new(outer2.outputs[2], liner.inputs[6])
# bare clay foot with a wavy glaze line
fn = link_noise(nt, tc, 120.0, 2.0)
fnm = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
fnm.inputs[1].default_value = 0.0025
fnm.inputs[2].default_value = P["foot_z"] - 0.00125
nt.links.new(fn.outputs["Fac"], fnm.inputs[0])
foot = sk.node(nt, "ShaderNodeMath", operation="LESS_THAN")
nt.links.new(sep.outputs["Z"], foot.inputs[0])
nt.links.new(fnm.outputs[0], foot.inputs[1])
clayn = link_noise(nt, tc, 400.0, 6.0)
clayc = sk.ramp(nt, [(0.35, "#a88d6c"), (0.65, "#c9b291")])
nt.links.new(clayn.outputs["Fac"], clayc.inputs["Fac"])
clay = sk.node(nt, "ShaderNodeMix", data_type="RGBA")
nt.links.new(foot.outputs[0], clay.inputs[0])
nt.links.new(liner.outputs[2], clay.inputs[6])
nt.links.new(clayc.outputs["Color"], clay.inputs[7])
nt.links.new(clay.outputs[2], b.inputs["Base Color"])
rough = sk.node(nt, "ShaderNodeMapRange")
rough.inputs["To Min"].default_value = P["glaze_rough"]
rough.inputs["To Max"].default_value = 0.85
nt.links.new(foot.outputs[0], rough.inputs["Value"])
nt.links.new(rough.outputs[0], b.inputs["Roughness"])
b.inputs["Coat Weight"].default_value = P.get("coat", 0.2)
b.inputs["Coat Roughness"].default_value = 0.1
gb = link_noise(nt, tc, 60.0, 3.0)            # 15-25 mm glaze ripple
rings = sk.node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z",
                Scale=P["throw_ring_scale"], Distortion=2.0, **{"Detail Scale": 1.0})
nt.links.new(tc.outputs["Object"], rings.inputs["Vector"])
hsum = sk.node(nt, "ShaderNodeMath", operation="MULTIPLY_ADD")
hsum.inputs[1].default_value = 0.5
nt.links.new(rings.outputs["Fac"], hsum.inputs[0])
nt.links.new(gb.outputs["Fac"], hsum.inputs[2])
bp = sk.node(nt, "ShaderNodeBump", Strength=0.12, Distance=0.00025)
nt.links.new(hsum.outputs[0], bp.inputs["Height"])
nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
sk.assign(body, m)

# ---------------------------------------------------------------- coffee: opaque, meniscus, bubbles
cz, cr = P["coffee_z"], P["coffee_r"]
coffee = sk.lathe("Coffee", [(0, cz - 0.006), (cr, cz - 0.006), (cr + 0.0003, cz + 0.0011),
                             (cr - 0.0006, cz + 0.0005), (cr - 0.0018, cz + 0.0001), (cr - 0.003, cz),
                             (0.75 * cr, cz), (0.5 * cr, cz), (0.25 * cr, cz), (0, cz)],
                  steps=128, closed=False)
coffee.location.z = COASTER_H
cm = sk.mat_simple("Coffee", P["coffee_color"], roughness=0.03, IOR=1.33)
sk.assign(coffee, cm)
foam = sk.mat_simple("Foam", "#b08560", roughness=0.02, IOR=1.33, **{"Transmission Weight": 0.6})
rng = random.Random(P.get("seed", 7))
bm = bmesh.new()
for ang0, count in P["bubble_clusters"]:
    for _ in range(count):
        ang = math.radians(ang0 + rng.uniform(-22, 22))
        rr = rng.uniform(0.0003, 0.00125) * (1.6 if rng.random() < 0.15 else 1.0)
        d = cr - rr - abs(rng.gauss(0, 0.0012))
        t = bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=8, radius=rr)
        bmesh.ops.scale(bm, vec=(1, 1, 0.75), verts=t["verts"])
        bmesh.ops.translate(bm, vec=(d * math.cos(ang), d * math.sin(ang), cz + COASTER_H - 0.25 * rr),
                            verts=t["verts"])
bubbles = sk.new_mesh_object("Bubbles", bm)
sk.assign(bubbles, foam)

# ---------------------------------------------------------------- checks + render
report = sk.mesh_report(body)
report["fillet_verts"] = moved
print("MESH", json.dumps(report))
OUT.mkdir(parents=True, exist_ok=True)
sk.export_stl(body, OUT / "mug.stl")
size = tuple(spec.get("render_size", (960, 720)))
samples = a.samples
if a.preview:
    size, samples = (size[0] // 2, size[1] // 2), 32
times = sk.render_all(spec, OUT, samples=samples, size=size, cams=[c for c in a.cams.split(",") if c],
                      exposure=P.get("exposure", 0.0))
(OUT / "build_report.json").write_text(json.dumps({"mesh": report, "render_s": times,
                                                    "samples": samples, "size": size}, indent=1))
sk.save_blend(OUT / "scene.blend")
