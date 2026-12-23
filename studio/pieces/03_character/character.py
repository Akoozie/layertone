"""Build every SDF part of the character and cache the meshes (npz) for the Blender build.

usage: python character.py cache_dir [--only head,hair] [--fast]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import body  # noqa: E402
import head  # noqa: E402

PARTS = {
    # name: (builder, voxel, fast voxel)
    "head": (lambda v: head.build(v), 0.0008, 0.0016),
    "hair": (lambda v: body.build_hair(v), 0.0008, 0.0016),
    "hand_r": (lambda v: body.build_hand("r", v)[0], 0.0005, 0.001),
    "hand_l": (lambda v: body.build_hand("l", v)[0], 0.0005, 0.001),
    "legs": (lambda v: body.build_legs(v), 0.0012, 0.0025),
    "socks": (lambda v: body.build_socks(v), 0.0012, 0.0025),
    "shorts": (lambda v: body.build_shorts(v), 0.0013, 0.003),
    "hoodie": (lambda v: body.build_hoodie(v), 0.0013, 0.003),
    "shoes_up": (lambda v: body.build_shoes(v)[0], 0.001, 0.002),
    "shoes_sole": (lambda v: body.build_shoes(v)[1], 0.001, 0.002),
}


def build(cache, only=None, fast=False):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name, (fn, vox, fvox) in PARTS.items():
        if only and name not in only:
            continue
        t = time.time()
        f = fn(fvox if fast else vox)
        v, fa = f.mesh()
        extra = {}
        if name == "head":
            for k, (pts, rad) in head.features(f).items():
                extra[k + "_p"], extra[k + "_r"] = pts, rad
            extra["mouth_surf"] = np.array(head.MOUTH_SURF)
            for nm, mf in zip(("teeth", "tongue"), head.mouth_parts(head.MOUTH_SURF)):
                extra[nm + "_v"], extra[nm + "_f"] = mf.mesh()
        if name.startswith("hand_"):
            extra["nails"] = body.build_hand(name[-1], 0.004)[1]
        np.savez(cache / f"{name}.npz", v=v, f=fa, **extra)
        print(f"MESH {name}: {len(v)} verts, {round(time.time() - t, 1)} s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("--only", default="")
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args()
    build(a.cache, [s for s in a.only.split(",") if s], a.fast)
