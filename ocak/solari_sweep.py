"""Run three fixed Solari scenes and compare windowed sRGB luma SSIM and RGB RMSE."""
import argparse
import csv
import os
from pathlib import Path
import re
import subprocess
from statistics import mean

import numpy as np
from PIL import Image, ImageDraw

SCENES = ("window", "panels", "metal")
PRESETS = {
    "default": [],
    "restir": ["--restir"],
    "cap4": ["--restir", "--cap", "4"],
    "bounce2": ["--bounces", "2"],
    "bounce6-taa": ["--bounces", "6", "--taa"],
    "cache16": ["--cache-samples", "16"],
    "taa": ["--taa"],
    "restir-taa": ["--restir", "--taa"],
    "bounce2-taa": ["--bounces", "2", "--taa"],
    "cache16-taa": ["--cache-samples", "16", "--taa"],
    "filter1": ["--filter-radius", "1"],
    "filter2": ["--filter-radius", "2"],
    "bounce2-filter2-taa": ["--bounces", "2", "--filter-radius", "2", "--taa"],
    "bounce2-cache16": ["--bounces", "2", "--cache-samples", "16"],
    "bounce2-cache8": ["--bounces", "2", "--cache-samples", "8"],
    "cache8-filter2-taa": ["--cache-samples", "8", "--filter-radius", "2", "--taa"],
    "denoise": ["--denoise"],
    "denoise-taa": ["--denoise", "--taa"],
    "restir-denoise-taa": ["--restir", "--denoise", "--taa"],
    "bounce2-denoise-taa": ["--bounces", "2", "--denoise", "--taa"],
}


def read(path):
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
    if pixels.shape != (192, 320, 3) or pixels.std(axis=(0, 1)).max() < 0.01:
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
    if "--reference" not in options:
        # Keep the original three-bounce, 32-sample baseline reproducible.
        options = list(options)
        if "--bounces" not in options:
            options.extend(["--bounces", "3"])
        if "--cache-samples" not in options:
            options.extend(["--cache-samples", "32"])
    env = dict(os.environ, WGPU_BACKEND="vulkan")
    with (folder / f"{scene}.log").open("w", encoding="utf-8") as log:
        subprocess.run([args.exe, "--bench", "--scene", scene, "--shoot", folder,
                        "--frames", str(frames), *options], env=env, stdout=log,
                       stderr=subprocess.STDOUT, check=True, timeout=1800)
    return read(folder / f"{scene}.png")


def gpu_times(folder, scene):
    log = (folder / f"{scene}.log").read_text(encoding="utf-8")
    times = {key: float(ms) for key, ms in re.findall(
        r"^gpu (.+?) ([.\d]+) ms", log, re.M)}
    lighting = [ms for key, ms in times.items() if "/solari_lighting/" in key]
    if not lighting or "render/gpu_frame/elapsed_gpu" not in times:
        raise RuntimeError(f"Missing GPU timestamps in {folder / (scene + '.log')}")
    return times, sum(lighting)


def compare_scene(out, scene, scores):
    averages = {name: tuple(map(mean, zip(*runs))) for name, runs in scores.items()}
    front = [name for name, (error, cost) in averages.items()
             if not any((e < error and c <= cost) or (e <= error and c < cost)
                        for e, c in averages.values())]
    eligible = [name for name, (_, cost) in averages.items() if cost <= averages["default"][1]]
    best = min(eligible, key=lambda name: averages[name][0])
    sheet = Image.new("RGB", (960, 212))
    draw = ImageDraw.Draw(sheet)
    for i, (name, path) in enumerate((
        ("Path tracer", out / f"{scene}-reference.png"),
        ("Solari default", out / "default-0" / f"{scene}.png"),
        (best, out / f"{best}-0" / f"{scene}.png"),
    )):
        draw.text((320 * i + 4, 2), name, fill="white")
        with Image.open(path) as image:
            sheet.paste(image.convert("RGB"), (320 * i, 20))
    sheet.resize((768, 170), Image.Resampling.LANCZOS).save(out / f"{scene}-comparison.png")
    print(scene, "Pareto front:", ", ".join(front), "within baseline cost:", best, flush=True)


def confirm(args):
    with (args.out / f"confirm-{args.confirm}.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["scene", "position", "preset", "rmse", "ssim", "solari_ms", "gpu_frame_ms"])
        for scene in SCENES:
            reference = read(args.out / f"{scene}-reference.png")
            for position, preset in enumerate(("default", args.confirm, args.confirm, "default")):
                folder = args.out / f"confirm-{args.confirm}-{position}"
                candidate = capture(args, scene, folder, args.frames, PRESETS[preset])
                times, lighting = gpu_times(folder, scene)
                writer.writerow([scene, position, preset, *metrics(reference, candidate),
                                 lighting, times["render/gpu_frame/elapsed_gpu"]])
                out.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--reference-samples", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--tolerance", type=float, default=0.005)
    parser.add_argument("--reuse", action="store_true", help="reuse finished captures from the same configuration")
    parser.add_argument("--confirm", choices=PRESETS, help="run a fresh baseline/candidate/candidate/baseline comparison using saved references")
    args = parser.parse_args()
    if args.batch < 1 or args.reference_samples < args.batch or args.reference_samples % args.batch:
        parser.error("reference sample count must be a positive multiple of a positive batch size")
    if args.tolerance <= 0 or args.frames < 1:
        parser.error("tolerance and frame count must be positive")
    args.exe = args.exe.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.confirm:
        if args.reuse:
            parser.error("--confirm requires fresh measurements")
        confirm(args)
        return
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
            while samples <= 2097152:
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
            scores = {name: [] for name in PRESETS}
            for run, presets in enumerate((list(PRESETS), list(reversed(PRESETS)))):
                for name in presets:
                    folder = args.out / f"{name}-{run}"
                    candidate = capture(args, scene, folder, args.frames, PRESETS[name])
                    rmse, ssim = metrics(ref, candidate)
                    times, lighting = gpu_times(folder, scene)
                    if "--filter-radius" in PRESETS[name] and not any(
                        "solari_reference_filter" in key for key in times
                    ):
                        raise RuntimeError(f"Missing spatial filter timing in {folder}")
                    for key, ms in sorted(times.items()):
                        pass_writer.writerow([scene, name, run, key, ms])
                    scores[name].append((rmse, times["render/gpu_frame/elapsed_gpu"]))
                    pass_file.flush()
                    writer.writerow([scene, name, run, rmse, ssim, lighting,
                                     times.get("render/gpu_frame/elapsed_gpu", "")])
                    out.flush()
                    print(scene, name, run, rmse, ssim, flush=True)
            compare_scene(args.out, scene, scores)


if __name__ == "__main__":
    main()
