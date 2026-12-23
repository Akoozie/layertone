"""Side-by-side sheet: Ako's reference panels (top) over our renders (bottom), same order.

usage: python compare.py pass_dir out.png [--long 768]
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
ORDER = ["front", "q3", "side", "back", "portrait", "portrait34"]
ap = argparse.ArgumentParser()
ap.add_argument("pass_dir")
ap.add_argument("out")
ap.add_argument("--long", type=int, default=0)
a = ap.parse_args()
W, H = 600, 900
sheet = Image.new("RGB", (W * 6, H * 2), "white")
for i, n in enumerate(ORDER):
    sheet.paste(Image.open(HERE / "ref" / f"ref_{i}.png").convert("RGB").resize((W, H)), (i * W, 0))
    p = Path(a.pass_dir) / f"{n}.png"
    if p.exists():
        sheet.paste(Image.open(p).convert("RGB").resize((W, H)), (i * W, H))
d = ImageDraw.Draw(sheet)
d.text((10, 10), "reference", fill="white")
d.text((10, H + 10), Path(a.pass_dir).name, fill="white")
if a.long:
    sheet.thumbnail((a.long, a.long))
sheet.save(a.out)
