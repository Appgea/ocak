"""Make one contact sheet from PNG screenshots. Usage: contact_sheet.py OUT.jpg DIR name1 name2 ..."""
import sys, os
from PIL import Image

out, src = sys.argv[1:3]
names = sys.argv[3:]
cols = 3
w, h = 640, 360
rows = (len(names) + cols - 1) // cols
sheet = Image.new("RGB", (cols * w, rows * h))
for i, n in enumerate(names):
    im = Image.open(os.path.join(src, n + ".png")).convert("RGB").resize((w, h), Image.LANCZOS)
    sheet.paste(im, ((i % cols) * w, (i // cols) * h))
sheet.save(out, quality=85)
