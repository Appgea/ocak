"""Run three fixed Solari scenes and compare windowed sRGB luma SSIM and RGB RMSE."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image

SCENES = ("window", "panels", "metal")
PRESETS = {
    "default": [],
    "restir": ["--restir"],
    "cap4": ["--restir", "--cap", "4"],
    "bounce2": ["--bounces", "2"],
    "cache16": ["--cache-samples", "16"],
    "taa": ["--taa"],
    "restir-taa": ["--restir", "--taa"],
    "bounce2-taa": ["--bounces", "2", "--taa"],
    "cache16-taa": ["--cache-samples", "16", "--taa"],
}


def read(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    if pixels.shape != (192, 320, 3) or pixels.std() < 0.01:
        raise ValueError(f"Invalid capture {path}")
    return pixels


def metrics(reference, candidate):
    rmse = np.mean((reference - candidate) ** 2) ** 0.5
    def luma_tiles(rgb):
        luma = rgb @ [0.2126, 0.7152, 0.0722]
        return luma.reshape(24, 8, 40, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    x, y = map(luma_tiles, (reference, candidate))
    mx, my = x.mean(axis=1), y.mean(axis=1)
    covariance = (x * y).mean(axis=1) - mx * my
    ssim = ((2 * mx * my + 0.01**2) * (2 * covariance + 0.03**2) /
            ((mx**2 + my**2 + 0.01**2) * (x.var(axis=1) + y.var(axis=1) + 0.03**2)))
    return rmse, ssim.mean()


def capture(args, scene, folder, frames, options):
    if getattr(args, "reuse", False) and (folder / f"{scene}.png").exists():
        return read(folder / f"{scene}.png")
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WGPU_BACKEND="vulkan")
    with (folder / f"{scene}.log").open("w", encoding="utf-8") as log:
        subprocess.run([args.exe, "--bench", "--scene", scene, "--shoot", folder,
                        "--frames", str(frames), *options], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=1800)
    return read(folder / f"{scene}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--reference-samples", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument("--reuse", action="store_true", help="reuse finished captures from the same configuration")
    args = parser.parse_args()
    args.exe = args.exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "sweep.csv").open("w", newline="") as out, (
        args.out / "passes.csv"
    ).open("w", newline="") as pass_file:
        pass_writer = csv.writer(pass_file)
        pass_writer.writerow(["scene", "preset", "run", "path", "median_ms"])
        writer = csv.writer(out)
        writer.writerow(["scene", "preset", "run", "rmse", "ssim", "solari_ms", "gpu_frame_ms"])
        for scene in SCENES:
            samples = args.reference_samples
            previous = None
            if samples < args.batch or samples % args.batch:
                parser.error("reference sample count must be a positive multiple of batch size")
            while samples <= 262144:
                directory = args.out / f"reference-spp-{samples}"
                ref = capture(args, scene, directory, samples // args.batch,
                              ["--reference", "--samples-per-frame", str(args.batch)])
                if previous is not None:
                    delta, _ = metrics(previous, ref)
                    print(scene, samples, "successive reference RMSE", delta, flush=True)
                    if delta <= args.tolerance:
                        break
                previous = ref
                samples *= 2
            else:
                raise RuntimeError(f"{scene} reference failed to converge")
            Image.fromarray(np.rint(ref * 255).astype("uint8")).save(args.out / f"{scene}-reference.png")
            for run, presets in enumerate((list(PRESETS), list(reversed(PRESETS)))):
                for name in presets:
                    folder = args.out / f"{name}-{run}"
                    candidate = capture(args, scene, folder, args.frames, PRESETS[name])
                    rmse, ssim = metrics(ref, candidate)
                    log = (folder / f"{scene}.log").read_text(encoding="utf-8")
                    times = {key: float(ms) for key, ms in re.findall(
                        r"^gpu (.+?) ([.\d]+) ms", log, re.M)}
                    passes = [v for k, v in times.items() if "/solari_lighting/" in k]
                    if not passes:
                        raise RuntimeError(f"No Solari GPU measurements in {folder / (scene + '.log')}")
                    for key, ms in sorted(times.items()):
                        pass_writer.writerow([scene, name, run, key, ms])
                    pass_file.flush()
                    writer.writerow([scene, name, run, rmse, ssim, sum(passes),
                                     times.get("render/gpu_frame/elapsed_gpu", "")])
                    out.flush()
                    print(scene, name, run, rmse, ssim, flush=True)


if __name__ == "__main__":
    main()
