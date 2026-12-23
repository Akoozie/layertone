"""Production build: 02 articulated desk lamp at dusk on a walnut desk.

usage: python studio/pieces/02_lamp/build.py [out_dir] [--samples N] [--cams hero] [--preview]
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "production"))
import bpy  # noqa: E402  (must precede bmesh)
import bmesh  # noqa: E402,F401
from mathutils import Vector  # noqa: E402
import studio_kit as sk  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=str(HERE.parents[1] / "out" / HERE.name / "render"))
ap.add_argument("--samples", type=int, default=160)
ap.add_argument("--cams", default="")
ap.add_argument("--preview", action="store_true")
a = ap.parse_args()
OUT = Path(a.out)
spec = sk.load_spec(HERE)
P = spec["production"]
L = P["lights"]

sk.reset_scene()
sk.world_soft(P["world"], "#7c8aa6")


def tc_node(nt):
    return sk.node(nt, "ShaderNodeTexCoord")


# ---------------------------------------------------------------- materials
def mat_paint(name, color):
    """Powder coat: fine orange-peel bump, satin sheen, slight colour variation."""
    m, nt, b = sk.material(name)
    tc = tc_node(nt)
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=900.0, Detail=2.0)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.12, Distance=0.0002)
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Base Color"].default_value = sk.hex_rgba(color)
    b.inputs["Roughness"].default_value = P["paint_rough"]
    b.inputs["Coat Weight"].default_value = 0.15
    b.inputs["Coat Roughness"].default_value = 0.35
    return m


def mat_brushed(name, color="#c9ccd1", rough=0.28, aniso_dir="Z"):
    m, nt, b = sk.material(name)
    tc = tc_node(nt)
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=4000.0, Detail=1.0)
    mp = sk.node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (1, 1, 0.01) if aniso_dir == "Z" else (0.01, 1, 1)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
    r = sk.node(nt, "ShaderNodeMapRange")
    r.inputs["To Min"].default_value = rough - 0.08
    r.inputs["To Max"].default_value = rough + 0.08
    nt.links.new(n.outputs["Fac"], r.inputs["Value"])
    nt.links.new(r.outputs[0], b.inputs["Roughness"])
    b.inputs["Base Color"].default_value = sk.hex_rgba(color)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Anisotropic"].default_value = 0.6
    return m


def mat_knurl(name):
    m = mat_brushed(name, "#b9bcc1", 0.32)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    tc = tc_node(nt)
    w1 = sk.node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL", Scale=700.0)
    w2 = sk.node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL", Scale=700.0)
    mp = sk.node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (-1, 1, 1)
    nt.links.new(tc.outputs["Object"], w1.inputs["Vector"])
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], w2.inputs["Vector"])
    mx = sk.node(nt, "ShaderNodeMath", operation="MAXIMUM")
    nt.links.new(w1.outputs["Fac"], mx.inputs[0])
    nt.links.new(w2.outputs["Fac"], mx.inputs[1])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.6, Distance=0.0003)
    nt.links.new(mx.outputs[0], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    return m


PAINT = mat_paint("Paint", P["paint"])
WHITE = sk.mat_simple("ShadeInside", "#efece4", roughness=0.55)
STEEL = mat_brushed("Steel")
KNURL = mat_knurl("Knurl")
BLACK = sk.mat_simple("Bakelite", "#151413", roughness=0.35, **{"Coat Weight": 0.3})
RUBBER = sk.mat_simple("Rubber", "#1a1a1a", roughness=0.8)


def mat_cable():
    m, nt, b = sk.material("Cable")
    tc = tc_node(nt)
    w = sk.node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL", Scale=1200.0,
                Distortion=1.0)
    nt.links.new(tc.outputs["Object"], w.inputs["Vector"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.9, Distance=0.0004)
    nt.links.new(w.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Base Color"].default_value = sk.hex_rgba("#0d0d0d")
    b.inputs["Roughness"].default_value = 0.65
    b.inputs["Sheen Weight"].default_value = 0.3
    b.inputs["Sheen Tint"].default_value = sk.hex_rgba("#3a3a3a")
    return m


def mat_bulb():
    m, nt, b = sk.material("Bulb")
    b.inputs["Base Color"].default_value = sk.hex_rgba("#fff3dc")
    b.inputs["Roughness"].default_value = 0.45
    b.inputs["Transmission Weight"].default_value = 0.6
    b.inputs["Emission Color"].default_value = sk.hex_rgba("#ffb45e")
    b.inputs["Emission Strength"].default_value = P["bulb_glow"]
    return m


def mat_walnut():
    m, nt, b = sk.material("Walnut")
    tc = tc_node(nt)
    mp = sk.node(nt, "ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.08, 1.0, 1.0)       # grain runs along X
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    w = sk.node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y", Scale=6.0,
                Distortion=40.0, Detail=4.0, **{"Detail Scale": 1.5})
    nt.links.new(mp.outputs["Vector"], w.inputs["Vector"])
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=60.0, Detail=8.0)
    nt.links.new(mp.outputs["Vector"], n.inputs["Vector"])
    mx = sk.node(nt, "ShaderNodeMix", data_type="FLOAT", Factor=0.7)
    nt.links.new(w.outputs["Fac"], mx.inputs[2])
    nt.links.new(n.outputs["Fac"], mx.inputs[3])
    r = sk.ramp(nt, [(0.1, "#3a2414"), (0.5, "#4a2d18"), (0.9, "#573720")])
    nt.links.new(mx.outputs[0], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    pores = sk.node(nt, "ShaderNodeTexNoise", Scale=900.0, Detail=1.0)
    nt.links.new(mp.outputs["Vector"], pores.inputs["Vector"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.35, Distance=0.0002)
    nt.links.new(pores.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    plank = sk.node(nt, "ShaderNodeTexVoronoi", Scale=2.5)   # per-plank tone shift
    mpk = sk.node(nt, "ShaderNodeMapping")
    mpk.inputs["Scale"].default_value = (0.15, 1.0, 1.0)
    nt.links.new(tc.outputs["Object"], mpk.inputs["Vector"])
    nt.links.new(mpk.outputs["Vector"], plank.inputs["Vector"])
    hsv = sk.node(nt, "ShaderNodeHueSaturation")
    vmr = sk.node(nt, "ShaderNodeMapRange")
    vmr.inputs["To Min"].default_value = 0.82
    vmr.inputs["To Max"].default_value = 1.15
    nt.links.new(plank.outputs["Distance"], vmr.inputs["Value"])
    nt.links.new(vmr.outputs[0], hsv.inputs["Value"])
    nt.links.new(r.outputs["Color"], hsv.inputs["Color"])
    nt.links.new(hsv.outputs["Color"], b.inputs["Base Color"])
    rr = sk.node(nt, "ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.36
    rr.inputs["To Max"].default_value = 0.52
    nt.links.new(n.outputs["Fac"], rr.inputs["Value"])
    nt.links.new(rr.outputs[0], b.inputs["Roughness"])
    b.inputs["Coat Weight"].default_value = 0.15
    b.inputs["Coat Roughness"].default_value = 0.3
    return m


def mat_cloth(name, color):
    m, nt, b = sk.material(name)
    tc = tc_node(nt)
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=2500.0, Detail=2.0)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.3, Distance=0.0002)
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Base Color"].default_value = sk.hex_rgba(color)
    b.inputs["Roughness"].default_value = 0.75
    b.inputs["Sheen Weight"].default_value = 0.08
    b.inputs["Sheen Tint"].default_value = sk.hex_rgba(color)
    return m


def mat_pages():
    m, nt, b = sk.material("Pages")
    tc = tc_node(nt)
    w = sk.node(nt, "ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z", Scale=2600.0, Distortion=0.5)
    nt.links.new(tc.outputs["Object"], w.inputs["Vector"])
    r = sk.ramp(nt, [(0.3, "#d8ceb8"), (0.7, "#efe8d6")])
    nt.links.new(w.outputs["Fac"], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


def mat_plaster():
    m, nt, b = sk.material("Plaster")
    tc = tc_node(nt)
    n = sk.node(nt, "ShaderNodeTexNoise", Scale=40.0, Detail=10.0)
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    r = sk.ramp(nt, [(0.35, _dark(P["wall"], 0.9)), (0.65, P["wall"])])
    nt.links.new(n.outputs["Fac"], r.inputs["Fac"])
    nt.links.new(r.outputs["Color"], b.inputs["Base Color"])
    bp = sk.node(nt, "ShaderNodeBump", Strength=0.25, Distance=0.002)
    nt.links.new(n.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.92
    return m


def _dark(h, f):
    h = h.lstrip("#")
    return "#%02x%02x%02x" % tuple(int(int(h[i:i + 2], 16) * f) for i in (0, 2, 4))


# ---------------------------------------------------------------- room
desk = sk.rounded_box("Desk", (4.0, 1.6, 0.03), bevel=0.003)
desk.location = (0.15, -0.2, -0.015)
sk.assign(desk, mat_walnut())
wall = sk.rounded_box("Wall", (9.0, 0.05, 3.0), bevel=0.001)
wall.location = (0.15, 0.6, 1.4)
sk.assign(wall, mat_plaster())

# ---------------------------------------------------------------- lamp geometry
A, B, C = Vector(P["A"]), Vector(P["B"]), Vector(P["C"])
Y = Vector((0, 1, 0))
base = sk.lathe("Base", [(0, 0.003), (0.071, 0.003), (0.074, 0.005), (0.075, 0.008), (0.075, 0.020),
                         (0.073, 0.024), (0.068, 0.026), (0.03, 0.029), (0.012, 0.030), (0, 0.030)],
                steps=128, closed=False)
sk.assign(base, PAINT)
foot = sk.lathe("Foot", [(0, 0), (0.07, 0), (0.071, 0.0015), (0.07, 0.0035), (0, 0.0035)], steps=96, closed=False)
sk.assign(foot, RUBBER)
post = sk.cylinder_between("Post", (0, 0, 0.028), A - Vector((0, 0, 0.008)), 0.0095, bevel=0.001)
sk.assign(post, PAINT)
# yoke plates either side of hub A
for s in (-1, 1):
    plate = sk.rounded_box(f"Yoke{s}", (0.028, 0.003, 0.03), bevel=0.0008)
    plate.location = A + Vector((0, s * 0.0185, -0.004))
    sk.assign(plate, PAINT)
yoke_bar = sk.rounded_box("YokeBar", (0.022, 0.04, 0.006), bevel=0.0008)
yoke_bar.location = A + Vector((0, 0, -0.016))
sk.assign(yoke_bar, PAINT)


def hub(name, at, r=0.0135, half=0.016):
    h = sk.cylinder_between(name, at - Y * half, at + Y * half, r, bevel=0.0012)
    sk.assign(h, STEEL)
    for s in (-1, 1):
        k = sk.cylinder_between(f"{name}_knob{s}", at + Y * s * (half + 0.0035),
                                at + Y * s * (half + 0.0035 + 0.009), 0.0115, steps=64, bevel=0.0012)
        sk.assign(k, KNURL)
        w = sk.cylinder_between(f"{name}_washer{s}", at + Y * s * half, at + Y * s * (half + 0.0035), 0.009,
                                bevel=0.0004)
        sk.assign(w, STEEL)


hub("HubA", A, half=0.0165)
hub("HubB", B)
hub("HubC", C, r=0.0105, half=0.013)


def bracket(name, at, along_a, along_b, gap=0.0185):
    """Side plates either side of a joint that both rod pairs bolt into, with screw heads."""
    for s in (-1, 1):
        for k, u in enumerate((along_a, along_b)):
            pl = sk.rounded_box(f"{name}_plate{s}{k}", (0.04, 0.003, 0.018), bevel=0.0009)
            pl.location = at + Y * s * gap + u * 0.016
            pl.rotation_euler = (0, -math.atan2(u.z, u.x), 0)
            sk.assign(pl, PAINT)
            sc = sk.cylinder_between(f"{name}_screw{s}{k}", at + Y * s * gap + u * 0.026,
                                     at + Y * s * (gap + 0.0035) + u * 0.026, 0.0032, steps=6, bevel=0.0006)
            sk.assign(sc, STEEL)


def twin_rods(name, p0, p1, gap=0.012, r=P["rod_r"]):
    for s in (-1, 1):
        rod = sk.cylinder_between(f"{name}{s}", p0 + Y * s * gap, p1 + Y * s * gap, r, bevel=0.001)
        sk.assign(rod, PAINT)
    # cross brace in the middle, like a real parallel-arm lamp
    mid = (p0 + p1) / 2
    br = sk.cylinder_between(f"{name}_brace", mid - Y * gap, mid + Y * gap, r * 0.8)
    sk.assign(br, PAINT)


u_low = (B - A).normalized()
u_up = (C - B).normalized()
twin_rods("LowerArm", A + u_low * 0.012, B - u_low * 0.012)
# upper arm continues a little behind B as a counterweight stub
twin_rods("UpperArm", B - u_up * 0.035, C - u_up * 0.010)
bracket("BrB_low", B, -u_low, -u_low)
bracket("BrB_up", B, u_up, u_up, gap=0.0215)
bracket("BrA", A, u_low, u_low, gap=0.0155)
cw = sk.cylinder_between("Counterweight", B - u_up * 0.05, B - u_up * 0.032, 0.012, bevel=0.002)
sk.assign(cw, PAINT)

# springs: two coils behind the lower arm, hooked onto it with short wires
n_side = Vector((-u_low.z, 0, u_low.x)).normalized()   # perpendicular in the XZ plane, pointing back/up
for s in (-1, 1):
    off = Y * s * 0.024 + n_side * 0.002
    s0 = A + u_low * P["spring_from"] + off
    s1 = A + u_low * P["spring_to"] + off
    pts = sk.helix_points(s0, s1, P["spring_r"], P["spring_turns"], per_turn=14, side=(1, 0, 0))
    sp = sk.sweep_tube(f"Spring{s}", pts, 0.00075, 0.00075, binormal=None, ring=8, samples_per_seg=1)
    sk.assign(sp, STEEL)
    for k, (end, sgn) in enumerate(((s0, -1), (s1, 1))):
        eye_c = end + u_low * sgn * 0.006
        eye = [tuple(eye_c + u_low * 0.004 * math.cos(t / 16 * math.tau) + n_side * 0.004 * math.sin(t / 16 * math.tau))
               for t in range(17)]
        ey = sk.sweep_tube(f"Eye{s}{k}", eye, 0.0008, 0.0008, binormal=None, ring=8, samples_per_seg=1)
        sk.assign(ey, STEEL)
        pin = sk.cylinder_between(f"Pin{s}{k}", eye_c + u_low * sgn * 0.004 - Y * s * 0.012,
                                  eye_c + u_low * sgn * 0.004 + Y * s * 0.003, 0.0014, steps=16)
        sk.assign(pin, STEEL)

# shade: spun thin shell with a rolled lip, white inside, aimed along d
d = Vector(P["shade_dir"]).normalized()
neck = C + d * P["neck_off"]
shade = sk.lathe("Shade", [tuple(p) for p in P["shade_profile"]], steps=128, closed=False)
so = shade.modifiers.new("Solidify", "SOLIDIFY")
so.thickness = 0.0012
so.offset = 1.0
so.material_offset = 1
so.use_rim = True
sk.add_subsurf(shade, 1)
shade.data.materials.append(PAINT)
shade.data.materials.append(WHITE)
sk.orient(shade, neck, d)
r_lip, z_lip = P["shade_profile"][-1]
lip = sk.lathe("ShadeLip", [(r_lip + 0.0018 * math.cos(t / 16 * math.tau), z_lip + 0.0018 * math.sin(t / 16 * math.tau))
                            for t in range(16)], steps=128, closed=True)
sk.assign(lip, PAINT)
sk.orient(lip, neck, d)
# vented neck cap + U-yoke from the C hub to the neck
cap = sk.cylinder_between("NeckCap", C + d * 0.008, neck + d * 0.006, 0.02, bevel=0.003)
sk.assign(cap, PAINT)
for k in range(6):
    vang = k / 6 * math.tau
    side = Vector((0, 1, 0)).cross(d).normalized()
    up = d.cross(side).normalized()
    vp = C + d * (0.012 + 0.003 * (k % 2)) + (side * math.cos(vang) + up * math.sin(vang)) * 0.0205
    vent = sk.rounded_box(f"Vent{k}", (0.006, 0.002, 0.0015), bevel=0.0004)
    sk.orient(vent, vp, side * math.cos(vang) + up * math.sin(vang))
    sk.assign(vent, BLACK)
for s in (-1, 1):
    yk = sk.rounded_box(f"Yoke_shade{s}", (0.03, 0.0025, 0.014), bevel=0.0008)
    yk.location = C + Y * s * 0.0215 + d * 0.012
    yk.rotation_euler = (0, -math.atan2(d.z, math.hypot(d.x, d.y)), math.atan2(d.y, d.x))
    sk.assign(yk, PAINT)
# shade back cap + socket + bulb
socket = sk.cylinder_between("Socket", neck + d * 0.004, neck + d * 0.042, 0.0145, bevel=0.002)
sk.assign(socket, BLACK)
bc = neck + d * P["bulb_at"]
bulb = sk.lathe("Bulb", [(0, -0.03)] + [(0.028 * math.sin(t / 20 * math.pi), -0.028 * math.cos(t / 20 * math.pi))
                                        for t in range(1, 20)] + [(0.0, 0.028)], steps=64, closed=False)
sk.assign(bulb, mat_bulb())
sk.orient(bulb, bc, -d)
bulb.visible_shadow = False      # the point light sits inside the glass; don't let the glass block it
bl = bpy.data.lights.new("BulbLight", "POINT")
bl.energy = L["bulb"]
bl.shadow_soft_size = 0.02
bl.color = (1.0, 0.62, 0.32)      # ~2700 K
blo = bpy.data.objects.new("BulbLight", bl)
blo.location = bc
sk.link(blo, "Lights")
blo.visible_camera = False

# cable: from the socket, along under the upper arm, looping at the elbow, down the lower arm into the base
cable_pts = [tuple(neck - d * 0.004 + Vector((0, 0, 0.006)))]
for t in (0.25, 0.55, 0.85):
    p = C + (B - C) * t + Vector((0, 0, -0.008 - 0.006 * math.sin(t * math.pi)))
    cable_pts.append(tuple(p))
cable_pts += [tuple(B + Vector((0.006, -0.002, -0.022))), tuple(B + Vector((-0.012, -0.004, -0.03)))]
for t in (0.7, 0.4, 0.15):
    cable_pts.append(tuple(A + (B - A) * t + n_side * -0.006 + Vector((0, 0, -0.004))))
cable_pts += [(-0.03, 0.0, 0.05), (-0.068, 0.0, 0.03), (-0.085, 0.0, 0.012), (-0.10, 0.01, 0.0026),
              (-0.20, 0.08, 0.0026), (-0.30, 0.22, 0.0026), (-0.42, 0.40, 0.0026), (-0.55, 0.62, 0.0026)]
cable = sk.sweep_tube("Cable", cable_pts, 0.0025, 0.0025, binormal=None, ring=12, samples_per_seg=10)
sk.assign(cable, mat_cable())
switch = sk.cylinder_between("Switch", (0.04, -0.045, 0.024), (0.04, -0.045, 0.034), 0.0065, bevel=0.0015)
sk.assign(switch, BLACK)
lever = sk.cylinder_between("Lever", (0.04, -0.045, 0.033), (0.043, -0.047, 0.043), 0.0016, steps=16)
sk.assign(lever, STEEL)

# ---------------------------------------------------------------- props
def book(name, at, size, rot_deg, cover, ribbon=False):
    W, D, H = size
    t = 0.0025
    parts = []
    for z in (t / 2, H - t / 2):
        c = sk.rounded_box(f"{name}_cover", (W, D, t), bevel=0.0008)
        c.location = (0, 0, z)
        sk.assign(c, cover)
        parts.append(c)
    sp = sk.rounded_box(f"{name}_spine", (0.004, D, H), bevel=0.0015)
    sp.location = (-W / 2 + 0.002, 0, H / 2)
    sk.assign(sp, cover)
    parts.append(sp)
    pg = sk.rounded_box(f"{name}_pages", (W - 0.008, D - 0.006, H - 2 * t), bevel=0.0004)
    pg.location = (0.001, 0, H / 2)
    sk.assign(pg, mat_pages())
    parts.append(pg)
    band = sk.rounded_box(f"{name}_foil", (0.0012, D * 0.98, H * 0.25), bevel=0.0003)
    band.location = (-W / 2 - 0.0002, 0, H * 0.5)
    sk.assign(band, mat_brushed("Foil", "#c8a24a", 0.25))
    parts.append(band)
    if ribbon:
        rb = sk.rounded_box(f"{name}_ribbon", (0.05, 0.005, 0.0004), bevel=0.0001)
        rb.location = (W / 2 + 0.02, D * 0.2, H * 0.55)
        rb.rotation_euler = (0, math.radians(35), 0)
        sk.assign(rb, sk.mat_simple("Ribbon", "#8a1c1c", roughness=0.5, **{"Sheen Weight": 0.3}))
        parts.append(rb)
    root = bpy.data.objects.new(name, None)
    sk.link(root)
    for p in parts:
        p.parent = root
    root.location = at
    root.rotation_euler = (0, 0, math.radians(rot_deg))
    return root


book("BookA", (P["pool"][0] - 0.01, P["pool"][1] + 0.03, 0.0), (0.24, 0.17, 0.032), 8, mat_cloth("ClothBlue", "#1f3f73"))
book("BookB", (P["pool"][0], P["pool"][1] + 0.025, 0.032), (0.21, 0.15, 0.026), -5, mat_cloth("ClothRed", "#7a2a22"), ribbon=True)
pencil = sk.lathe("Pencil", [(0, 0), (0.0037, 0), (0.0037, 0.165), (0, 0.165)], steps=6, closed=False)
pencil.data.shade_flat()
sk.assign(pencil, sk.mat_simple("PencilPaint", "#e0a521", roughness=0.35, **{"Coat Weight": 0.5}))
tip = sk.lathe("PencilTip", [(0, 0.022), (0.0012, 0.006), (0.0037, 0)], steps=24, closed=False)
sk.assign(tip, sk.mat_simple("PencilWood", "#d9b58a", roughness=0.7))
graphite = sk.lathe("Graphite", [(0, 0.022), (0.0011, 0.0065), (0.0013, 0.006), (0, 0.006)], steps=16, closed=False)
sk.assign(graphite, sk.mat_simple("Graphite", "#2b2b2e", roughness=0.35, metallic=0.6))
pd = Vector((math.cos(math.radians(P["pencil_rot"])), math.sin(math.radians(P["pencil_rot"])), 0))
p0 = Vector(P["pencil_at"])
sk.orient(pencil, p0, pd)
sk.orient(tip, p0 + pd * 0.165, pd)
sk.orient(graphite, p0 + pd * 0.165, pd)
ferrule = sk.cylinder_between("Ferrule", p0 - pd * 0.011, p0 + pd * 0.001, 0.0039, steps=32, bevel=0.0004)
sk.assign(ferrule, mat_brushed("Ferrule", "#c9b27a", 0.3))
eraser = sk.cylinder_between("Eraser", p0 - pd * 0.018, p0 - pd * 0.010, 0.0036, steps=32, bevel=0.0012)
sk.assign(eraser, sk.mat_simple("Eraser", "#d77d7a", roughness=0.85))
relief = sk.lathe("StrainRelief", [(0, 0), (0.0045, 0), (0.0045, 0.004), (0.003, 0.016), (0, 0.016)], steps=32,
                  closed=False)
sk.assign(relief, RUBBER)
sk.orient(relief, Vector((-0.073, 0.0, 0.016)), Vector((-1, 0, -0.3)))

# ---------------------------------------------------------------- light
win = sk.area_light("Window", tuple(L["window_at"]), (0.2, 0.0, 0.2), L["window_size"], L["window"],
                    color=(0.62, 0.74, 1.0), size_y=L["window_size"] * 1.4)
sk.area_light("Bounce", (0.6, -0.9, 0.5), (0.25, 0, 0.15), 1.0, L["bounce"], color=(1.0, 0.85, 0.7))
rim = bpy.data.lights.new("Rim", "SPOT")      # spot, not area: a narrow cone never spills onto the desk
rim.energy = L["rim"]
rim.spot_size = math.radians(22)
rim.spot_blend = 0.6
rim.shadow_soft_size = 0.05
rim.color = (0.7, 0.8, 1.0)
rimo = bpy.data.objects.new("Rim", rim)
rimo.location = (-0.35, 0.45, 0.22)
rimo.rotation_euler = (Vector((0.15, 0.0, 0.30)) - rimo.location).to_track_quat("-Z", "Y").to_euler()
rimo.visible_camera = False
sk.link(rimo, "Lights")
sk.area_light("WallWash", (0.2, 0.2, 1.4), (0.15, 0.58, 0.55), 0.6, L["wall_wash"], color=(0.75, 0.85, 1.0),
              spread_deg=25)

# ---------------------------------------------------------------- render
OUT.mkdir(parents=True, exist_ok=True)
size = tuple(spec.get("render_size", (960, 720)))
samples = a.samples
if a.preview:
    size, samples = (size[0] // 2, size[1] // 2), 32
times = sk.render_all(spec, OUT, samples=samples, size=size, cams=[c for c in a.cams.split(",") if c],
                      exposure=P.get("exposure", 0.0), look=P.get("look", "AgX - Medium High Contrast"))
(OUT / "build_report.json").write_text(json.dumps({"render_s": times, "samples": samples, "size": size,
                                                    "objects": len(bpy.data.objects)}, indent=1))
sk.save_blend(OUT / "scene.blend")
