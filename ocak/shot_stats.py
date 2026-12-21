"""Mean brightness and grain of shots. Usage: python ocak/shot_stats.py DIR

Prints, per PNG: mean luma (0..255) of the whole frame and of a central patch, and the noise
(standard deviation of the difference to a 3x3 blur) on a flat patch of ground.
"""
import sys
import pathlib

import numpy as np
from PIL import Image


def luma(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def main(folder):
    for p in sorted(pathlib.Path(folder).glob("*.png")):
        a = np.asarray(Image.open(p).convert("RGB")).astype(np.float32)
        h, w, _ = a.shape
        y = luma(a)
        center = y[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]
        # A flat patch of ground at the bottom right, above the heads up display.
        patch = y[int(h * 0.80) : int(h * 0.86), int(w * 0.70) : int(w * 0.95)]
        pad = np.pad(patch, 1, mode="edge")
        blur = sum(
            pad[i : i + patch.shape[0], j : j + patch.shape[1]]
            for i in range(3)
            for j in range(3)
        ) / 9.0
        noise = float(np.std(patch - blur))
        print(f"{p.name:40s} mean {y.mean():6.1f}  center {center.mean():6.1f}  noise {noise:5.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
