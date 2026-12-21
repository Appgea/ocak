"""Compare the same points on the sunlit house wall after a 2.5 cm camera move."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

WIDTH, HEIGHT = 1920, 1080


def sample_wall(folder, view):
    # The fixture's east wall lies at x=0.5. Stay inside its silhouette.
    y, z = np.meshgrid(
        np.linspace(2.64, 0.95, 160), np.linspace(0.10, -3.92, 320), indexing="ij"
    )
    world = np.stack((np.full_like(y, 0.5), y, z), axis=-1)
    eye = np.array([8.025 if view == "shift" else 8.0, 3.0, 15.0])
    forward = np.array([-8.0, -2.0, -15.0])
    forward /= np.linalg.norm(forward)
    side = np.cross(forward, [0.0, 1.0, 0.0])
    side /= np.linalg.norm(side)
    up = np.cross(side, forward)
    relative = world - eye
    focal = (HEIGHT / 2) / np.tan(np.pi / 8)
    depth = relative @ forward
    x = WIDTH / 2 - 0.5 + focal * (relative @ side) / depth
    y = HEIGHT / 2 - 0.5 - focal * (relative @ up) / depth
    image = Image.open(folder / f"{view}.png").convert("RGB")
    if image.size != (WIDTH, HEIGHT):
        raise ValueError(f"{view} must be a full 1080p capture")
    rgb = np.asarray(image, dtype=float)
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - ix)[..., None], (y - iy)[..., None]
    top = rgb[iy, ix] * (1 - fx) + rgb[iy, ix + 1] * fx
    bottom = rgb[iy + 1, ix] * (1 - fx) + rgb[iy + 1, ix + 1] * fx
    return top * (1 - fy) + bottom * fy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Contains yard.png and shift.png.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    first, shifted = (sample_wall(args.folder, view) for view in ("yard", "shift"))
    if first.std(axis=(0, 1)).max() < 3:
        raise ValueError("The sampled wall has no measurable detail")
    error = np.abs(first - shifted)
    print(
        f"Wall RGB error after reprojection (0 to 255): mean {error.mean():.3f}, 95th percentile {np.percentile(error, 95):.3f}"
    )
    if args.out:
        canvas = Image.new("RGB", (960, 184), "white")
        draw = ImageDraw.Draw(canvas)
        for i, (name, pixels) in enumerate(
            [
                ("Yard", first),
                ("Camera +2.5 cm", shifted),
                ("Absolute RGB change x8", error * 8),
            ]
        ):
            draw.text((i * 320 + 5, 5), name, fill="black")
            canvas.paste(
                Image.fromarray(np.clip(pixels, 0, 255).astype("uint8")), (i * 320, 24)
            )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(args.out)


if __name__ == "__main__":
    main()
