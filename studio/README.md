# Studio: a pre-production / production / post-production pipeline for Blender renders

A small "studio of workers" for making realistic objects and scenes with code:

| Crew | Tool | Output |
|---|---|---|
| **Pre-production** | three.js clay blockout (`preprod/`) | `pieces/<piece>/blockout.json` (parts, materials, cameras) and draft PNGs |
| **Production** | Blender 5.3 via the `bpy` pip package (`production/studio_kit.py`) | `pieces/<piece>/build.py` → Cycles renders, `.blend`, STL, mesh report |
| **Post-production** | a separate critic agent (`postprod/CRITIC.md`) | JSON scores + at most 6 concrete fixes per pass |

The blockout and the build share one coordinate frame (metres, Z up) and the same
cameras, so draft and final images line up 1:1 and the critic can compare intent with
result. All tunable production numbers live in `blockout.json → "production"`, so each
critique pass is mostly a diff of numbers there.

## Running a piece

```bash
# one-time setup (cloud container or any Linux box with Python 3.13)
python3.13 -m venv ~/studio/.venv && ~/studio/.venv/bin/pip install bpy pillow numpy
# Playwright + Chromium are needed for the drafts (preinstalled in Claude cloud containers)

studio/run_pass.sh 01_mug pass1            # draft (once), build, render, stats, sheet
studio/run_pass.sh 01_mug try --preview    # half size, 32 samples, ~20 s: use while tuning
```

Outputs go to `studio/out/<piece>/<pass>/` (git-ignored): `hero.png …`, `sheet.png`,
`render_stats.json`, `build_report.json`, `scene.blend`, and an STL if the piece is printable.
CPU only: 960×720 at 128 samples is about 90 s per camera on 4 cores.

## The loop (how an agent runs the studio)

1. **Brief**: write `pieces/<piece>/brief.md` (what it is, sizes, materials, cameras, printable or not).
2. **Pre-production**: write `blockout.json` with primitive parts (`box`, `cylinder`, `sphere`,
   `torus`, `lathe`) and 2–3 cameras; render drafts and fix layout/camera here, where it is cheap.
3. **Production**: write `build.py` using `studio_kit` (sweep, lights, lathe, sweep_tube,
   booleans, voxel remesh + local fillet smoothing, materials, mesh report, STL export).
   Tune with `--preview` until `render_stats` passes: clipped < 2 %, mean luma 0.6–0.8,
   subject contrast > 0.15.
4. **Post-production**: spawn ONE critic subagent (it did not build the piece) with
   `CRITIC.md`, the brief, drafts, current renders, previous pass renders and the previous
   critique summary. Save its verdict to `pieces/<piece>/critiques/passN.json`.
5. Apply the fixes, render the next pass. **Max 3 critique passes** per piece, then report
   honestly with the last score. Builder self-grades run ~2 points high: report the critic's number.

## Pieces (difficulty ladder)

| # | Piece | What it exercises | Status |
|---|---|---|---|
| 01 | Coffee mug | lathe, booleans, fillets, procedural ceramic/cork/liquid | 3 passes, critic 4 → 4 → 5/10 |
| 02 | Desk lamp | hard-surface assembly, metal, glass, emission, mood light | 3 passes, critic 4 → 5 → 5/10 |
| 03 | 3D character "Juni" | organic modelling by hand: SDF clay modeller (`pieces/03_character/sdf.py`), no AI mesh generator or base mesh; Poly Haven HDRI + scanned fabrics | 3 passes, critic 3 → 4 → 4/10 |
| 04 | Realistic orc warrior (from Ako's 6-panel reference) | code only: muscle SDFs, sculpt-stroke face relief (`pieces/04_orc/relief.py`), ~54k hair-curve strands, gear as shells of the body SDF; `compare.py` puts the reference over the renders | 3 passes, critic 2 → 1 → see `critiques/pass3.json` |

## Lessons (read before building)

- **Lathe surfaces need intermediate profile points on flat areas.** A single face strip from
  the axis to the rim interpolates normals across it and acts like a lens (the mug's coffee
  showed a "disc" for two passes until this was fixed).
- Glossy objects reflect the lit floor. Real studios keep the floor in front darker or use
  satin finishes; glaze roughness 0.3 read better than 0.15.
- Lights must be invisible to camera (`visible_camera = False`) and the sweep must be big
  (4 × 2 m, 0.5 m curve) or its edges show up in frame or in reflections.
- Use `bounce_card()` to give liquids and glossy parts something deliberate to reflect.
- Boolean unions leave hard creases: voxel remesh (0.35 mm) then `smooth_near()` the joins.
  Added "pads" made pipe-fitting collars; a flared `sweep_tube` worked better.
- `import bpy` must come before `import bmesh` with the pip package.
- **Area lights emit from one side only.** Where a light's plane crosses a wall you get a hard
  black wedge (the lamp's "backdrop edge" for two passes). Keep area lights far off-frame, or
  use spot lights for rims (a wide-spread area rim also spilled a white blob onto the desk).
- A light inside a glass/bulb mesh is blocked by it: set the bulb's `visible_shadow = False`.
- Blue objects under 2700 K light read grey; put warm-coloured props where the warm pool lands.
- AgX desaturates bright areas to white: an "overlit" coloured surface looks white, not clipped.
- Debug "what is that dark/bright patch?" with `scene.ray_cast` from the camera through the
  pixel instead of guessing (found the wall + light-plane wedge in one call).

## Character lessons (level 3)

- **Organic forms: model with signed distance fields, not booleans.** `sdf.py` folds ellipsoids,
  round cones and boxes into a voxel grid with smooth min/max, then marching cubes. Use the *cubic*
  smooth min (C2): the quadratic one leaves visible curvature lines at blend borders.
- Before chasing a "seam" on clay, check for reflections: a strip-light HDRI on a glossy clay
  draws hard rectangles that look like mesh seams. Look-dev clay at roughness 0.9.
- Per-primitive bounding boxes make 0.5-1 mm grids cheap; a box is safe if padded by the blend k.
  A part touching its *field* box edge gets an open hole (the knee did).
- skimage `marching_cubes` with the default gradient direction gives outward normals for an SDF
  that is negative inside. Inverted normals + SSS = glowing wax.
- Eyes: lid shell = sphere minus an almond wedge from two planes; cut the same wedge from the face
  but no wider than the eye corners. Gaze both eyes at one point ~1.3 m out, not the far camera.
- Catchlights: disk-shaped key, and let glossy rays see a plain world instead of the HDRI, or the
  cornea shows the HDRI's strip lights as streaks.
- Per-shot set: rotate the sweep *and* the lights to each camera (a fixed set lit the back view
  from behind and showed a light-plane wedge on the rotated wall).
- Paint brows as vertex colour (flat on the skin); curve tubes read as wires.
- `face_lookdev.py` (head only, ~20 s) and `look.py` (extra cameras from scene.blend) keep look-dev fast;
  build with `--fast --preview` (~40 s all cameras) and only render full passes for the critic.

## Where the ceiling is now (honest)

The mug and lamp stalled at 5/10 after 3 passes, the character at 4/10. What holds them back is mostly
materials and lighting, not the modelling: every texture is procedural noise and there is
no HDRI, because this container can't reach texture/HDRI libraries (Poly Haven is not on the
network allowlist). The biggest next lift is real CC0 scanned textures + an HDRI, either by
allowlisting polyhaven.com or by running the build on the PC's Blender 5.2.

The character's ceiling is the face and hair: the critic still called the eyes uncanny (lids read as
wire over ring sockets), the mouth a cut-out, and the hair a moulded helmet after 3 passes. Next
steps that would move it: lids and lips as one continuous sculpted loop (or shape keys on a
retopologised head), curve-based hair clumps (150-300 strands) instead of an SDF cap, and a real
cloth sim for the hoodie. Poly Haven is now on the allowlist (HDRI + fabric scans used here).
