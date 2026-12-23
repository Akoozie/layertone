"""Make a labelled contact sheet from PNGs.

usage: python contact_sheet.py out.png --cols 3 --long 768 label1=a.png label2=b.png ...
Rows fill left to right. --long caps the sheet's long side (project rule: 768 px).
"""
import argparse
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("items", nargs="+", help="label=path")
ap.add_argument("--cols", type=int, default=3)
ap.add_argument("--long", type=int, default=768)
ap.add_argument("--title", default="")
a = ap.parse_args()

items = [i.split("=", 1) for i in a.items]
ims = [Image.open(p).convert("RGB") for _, p in items]
w, h = ims[0].size
cols = min(a.cols, len(ims))
rows = (len(ims) + cols - 1) // cols
band = 26
top = 34 if a.title else 0
sheet = Image.new("RGB", (cols * w, rows * (h + band) + top), "#16181c")
d = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
    tfont = ImageFont.truetype("DejaVuSans-Bold.ttf", 24)
except OSError:
    font = tfont = ImageFont.load_default()
if a.title:
    d.text((10, 4), a.title, fill="#e8ecf1", font=tfont)
for i, ((label, _), im) in enumerate(zip(items, ims)):
    x, y = (i % cols) * w, top + (i // cols) * (h + band)
    sheet.paste(im.resize((w, h)), (x, y + band))
    d.text((x + 8, y + 3), label, fill="#cfd6df", font=font)
s = a.long / max(sheet.size)
if s < 1:
    sheet = sheet.resize((round(sheet.width * s), round(sheet.height * s)), Image.LANCZOS)
sheet.save(a.out)
print("wrote", a.out, sheet.size)
