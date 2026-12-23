"""Mesh every SDF part of the orc and cache it as npz for the Blender build.

usage: python parts.py cache_dir [--only torso,head] [--fast]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import anatomy  # noqa: E402
import head  # noqa: E402
import gear  # noqa: E402

PARTS = {
    "head": (lambda v: (head.build(v), {}), 0.0007, 0.0015),
    # name: (builder -> (Field, extras dict), voxel, fast voxel)
    "torso": (lambda v: (anatomy.build_torso(v), {}), 0.0018, 0.004),
    "hand_l": (lambda v: (lambda f, n: (f, {"nails": n}))(*anatomy.build_hand("l", v)), 0.0008, 0.0018),
    "hand_r": (lambda v: (lambda f, n: (f, {"nails": n}))(*anatomy.build_hand("r", v)), 0.0008, 0.0018),
}


def _multi(fields):
    return fields


PARTS.update({
    "pants": (lambda v: (gear.build_pants(v), {}), 0.002, 0.004),
    "boots": (lambda v: (gear.build_boots(v), {}), 0.0018, 0.004),
    "beltstrap": (lambda v: (gear.build_belt_and_strap(v), {}), 0.0015, 0.003),
    "pauldron": (lambda v: (gear.build_pauldron(v), {}), 0.0013, 0.003),
    "bracers": (lambda v: (gear.build_bracers(v), {}), 0.0012, 0.003),
    "knees": (lambda v: (gear.build_kneeplates(v), {}), 0.0012, 0.003),
})
SUBNAMES = {"boots": ["boot_upper", "boot_sole", "boot_cuff"], "beltstrap": ["belt", "strap"],
            "bracers": ["bracer_l", "bracer_rim_l", "bracer_r", "bracer_rim_r"],
            "knees": ["knee_plate_l", "knee_band_l", "knee_plate_r", "knee_band_r"]}


def register(name, fn, vox, fvox):
    PARTS[name] = (fn, vox, fvox)


def build(cache, only=None, fast=False):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name, (fn, vox, fvox) in PARTS.items():
        if only and name not in only:
            continue
        t = time.time()
        f, extra = fn(fvox if fast else vox)
        if isinstance(f, (tuple, list)):
            flat = []
            for x in f:
                flat += list(x) if isinstance(x, (tuple, list)) else [x]
            for sub, fx in zip(SUBNAMES[name], flat):
                v, fa = fx.mesh()
                np.savez(cache / f"{sub}.npz", v=v, f=fa)
                print(f"MESH {sub}: {len(v)} verts", flush=True)
            print(f"  {name} {round(time.time() - t, 1)} s")
            continue
        v, fa = f.mesh()
        if name in ("head", "torso"):       # coarse distance grid for hair / gear projection
            st = 2
            np.savez(cache / f"{name}_sdf.npz", lo=f.lo, voxel=f.voxel * st, d=f.d[::st, ::st, ::st].astype(np.float16))
        np.savez(cache / f"{name}.npz", v=v, f=fa, **extra)
        print(f"MESH {name}: {len(v)} verts, {round(time.time() - t, 1)} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--only", default="")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    build(a.cache, [s for s in a.only.split(",") if s], a.fast)
