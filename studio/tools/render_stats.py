"""Numbers-first render checks run before the critic looks.

usage: python render_stats.py a.png [b.png ...]  -> one JSON line per image
  mean_luma        0..1, product shots on light sweeps usually 0.55-0.75
  clipped_pct      % pixels with any channel >= 254 (blown highlights); aim < 2
  crushed_pct      % pixels with luma < 0.03; aim < 1 unless it's a dark set
  subject_contrast std-dev of luma in the centre 50% box; < 0.08 reads flat/washed out
  saturation       mean HSV saturation of the centre box; tells if colours look bleached
"""
import json
import sys

import numpy as np
from PIL import Image

for p in sys.argv[1:]:
    im = np.asarray(Image.open(p).convert("RGB")).astype(np.float32) / 255
    luma = im @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    h, w = luma.shape
    c = luma[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    ci = im[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
    mx, mn = ci.max(-1), ci.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    print(json.dumps({
        "image": p,
        "mean_luma": round(float(luma.mean()), 3),
        "clipped_pct": round(float((im.max(-1) >= 254 / 255).mean() * 100), 2),
        "crushed_pct": round(float((luma < 0.03).mean() * 100), 2),
        "subject_contrast": round(float(c.std()), 3),
        "saturation": round(float(sat.mean()), 3),
    }))
