"""Capture matched reference, quality, stability and GPU timing evidence."""
import argparse
import json
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scene", choices=["window", "metal", "panels"], default="window")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--quality-only", action="store_true")
    scope.add_argument("--timing-only", action="store_true")
    parser.add_argument("--restir-taa", action="store_true", help="use the daylight preset sampling and antialiasing choices")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    def capture(label, *flags):
        directory = args.output / label
        print(f"Capturing {args.scene} {label}", flush=True)
        run = subprocess.run(
            [str(args.binary.resolve()), "--scene", args.scene, "--bench", "--shoot",
             str(directory), *flags], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace", timeout=1800,
        )
        (args.output / f"{label}.log").write_text(run.stdout, encoding="utf-8")
        run.check_returncode()
        if re.search(r"Shader processing error|Validation Error|failed to compile", run.stdout, re.I):
            raise RuntimeError(f"Invalid render. See {label}.log")
        with Image.open(directory / f"{args.scene}.png") as image:
            expected_size = (1920, 1080) if "--full-hd" in flags else (320, 192)
            if image.size != expected_size:
                raise ValueError(f"{label} rendered {image.size}, expected {expected_size}")
        return directory, run.stdout

    def pixels(directory, suffix=""):
        path = directory / f"{args.scene}{suffix}.png"
        a = np.asarray(Image.open(path).convert("RGB"), dtype=float) / 255
        if a.max() - a.min() < 0.05:
            raise ValueError(f"Empty capture: {path}")
        return a

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    results = {}
    realtime_flags = ["--restir", "--taa"] if args.restir_taa else []
    if not args.timing_only:
        reference, _ = capture("reference", "--reference", "--samples-per-frame", "16", "--frames", "128")
        truth = pixels(reference)
        for label, flags in [("before", []), ("after", ["--denoise"])]:
            path, _ = capture(label, "--pair", "--frames", "128", *realtime_flags, *flags)
            current = pixels(path)
            results[label] = dict(reference_rmse=rmse(current, truth),
                                  consecutive_rmse=rmse(current, pixels(path, "-previous")))
    for idx, enabled in enumerate([] if args.quality_only else [False, True, True, False]):
        label = f"hd-{idx}"
        _, log = capture(label, "--full-hd", "--frames", "96", *realtime_flags, *(["--denoise"] if enabled else []))
        timings = {key: float(value) for key, value in
                   re.findall(r"gpu (\S+) ([.\d]+) ms", log)
                   if "denoise" in key or "gpu_frame" in key}
        if enabled and not any("denoise" in key for key in timings):
            raise ValueError(f"Missing GPU timestamp: {label}")
        results[label] = timings
    report = json.dumps(results, indent=2)
    (args.output / "results.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
