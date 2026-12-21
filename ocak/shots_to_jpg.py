"""Convert PNG screenshots to JPEG (q82). Usage: shots_to_jpg.py SRC_DIR DST_DIR SUFFIX [names...]"""
import sys, os
from PIL import Image

src, dst, suffix = sys.argv[1:4]
names = sys.argv[4:] or [f[:-4] for f in os.listdir(src) if f.endswith(".png")]
os.makedirs(dst, exist_ok=True)
for n in names:
    Image.open(os.path.join(src, n + ".png")).convert("RGB").save(
        os.path.join(dst, f"{n}_{suffix}.jpg"), quality=82)
print("wrote", len(names))
