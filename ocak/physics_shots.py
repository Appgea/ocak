"""Turn raw physics showcase PNGs into small committed images.

Usage: python ocak/physics_shots.py RAW_DIR OUT_DIR

Needs Pillow (pip install pillow). For each scene (drive, wall, ragdoll) it:
- keeps every hero shot (`<scene>-<name>.png`) as a 256-colour PNG,
- builds `<scene>-sequence.png`, a 5x2 contact sheet of the ten `<scene>-seqNN.png` frames.
Raw frames are never committed. Each output stays a few hundred KB.
"""

import sys
from pathlib import Path

from PIL import Image


def small(image: Image.Image, colours: int = 192) -> Image.Image:
    return image.convert("RGB").quantize(colors=colours, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def main(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for scene in ("drive", "wall", "ragdoll"):
        frames = sorted(raw.glob(f"{scene}-seq[0-9][0-9].png"))
        if len(frames) == 10:
            w, h = 480, 270
            sheet = Image.new("RGB", (w * 5, h * 2))
            for index, path in enumerate(frames):
                tile = Image.open(path).convert("RGB").resize((w, h), Image.Resampling.LANCZOS)
                sheet.paste(tile, ((index % 5) * w, (index // 5) * h))
            small(sheet, 256).save(out / f"{scene}-sequence.png", optimize=True)
        for path in sorted(raw.glob(f"{scene}-*.png")):
            if "-seq" in path.name:
                continue
            small(Image.open(path)).save(out / path.name, optimize=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
