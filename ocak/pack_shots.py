"""Shrink shots for committing. Usage: python ocak/pack_shots.py SRC_DIR DST_DIR [WIDTH]

Resizes each PNG to WIDTH (default 960) and saves it as an optimized PNG. Noisy shots stay big, so
a palette is used when the file would be over 450 KB.
"""
import pathlib
import sys

from PIL import Image


def main(src, dst, width=960):
    out = pathlib.Path(dst)
    out.mkdir(parents=True, exist_ok=True)
    for p in sorted(pathlib.Path(src).glob("*.png")):
        im = Image.open(p).convert("RGB")
        h = round(im.height * width / im.width)
        im = im.resize((width, h), Image.LANCZOS)
        target = out / p.name
        im.save(target, optimize=True)
        if target.stat().st_size > 450_000:
            im.quantize(colors=192, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
                target, optimize=True
            )
        print(f"{p.name:40s} {target.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 960)
