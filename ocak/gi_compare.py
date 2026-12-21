"""Capture the raster fallback, measure A B B A, and compare to the converged references."""
import argparse
import csv
import io
import os
from pathlib import Path
import re
import subprocess

import numpy as np
from PIL import Image, ImageDraw

REFERENCE = "f3a1d6c7d8b58cf6c3407aac377e48bb4538d9b3"
MODES = {"raster": ["--no-gi"], "probes": [], "solari": ["--solari"]}


def reference(scene):
    filename = f"docs/swarm/shots/ocak-solari/{scene}-reference.png"
    data = subprocess.check_output(["git", "show", f"{REFERENCE}:{filename}"])
    return Image.open(io.BytesIO(data)).convert("RGB")


def rgb(image):
    return np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0


def run(args, scene, mode, size, repeat):
    folder = args.output / f"{scene}-{mode}-{size}-{repeat}"
    folder.mkdir(parents=True, exist_ok=True)
    command = [str(args.exe.resolve()), "--scene", scene, "--bench", "--shoot", str(folder),
               "--frames", str(args.frames), *MODES[mode]]
    if size == "1080p":
        command.append("--full-hd")
    logfile = folder / "run.log"
    print(scene, mode, size, repeat, flush=True)
    with logfile.open("w", encoding="utf-8") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                 env={**os.environ, "WGPU_BACKEND": args.backend})
    if process.returncode:
        raise RuntimeError(f"Capture failed. See {logfile}")
    log = logfile.read_text(encoding="utf-8")
    gpu = {k:float(v) for k,v in re.findall(r"^gpu (\S+) ([\d.]+) ms", log, re.M)}
    frame = gpu.get("render/gpu_frame/elapsed_gpu")
    probe = next((v for k,v in gpu.items() if k.endswith("/software_probes/elapsed_gpu")), None)
    if frame is None or (mode == "probes" and probe is None):
        raise RuntimeError(f"Missing GPU timestamps in {logfile}")
    image = Image.open(folder / f"{scene}.png").convert("RGB")
    if image.size != ((1920,1080) if size == "1080p" else (320,192)) or rgb(image).std() < 0.008:
        raise RuntimeError(f"Invalid frame in {folder}")
    return image, frame, probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=["vulkan","dx12"], default="vulkan")
    parser.add_argument("--frames", type=int, default=192)
    parser.add_argument("--scenes", nargs="+", choices=["window","panels","metal"],
                        default=["window","panels","metal"])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["backend","scene","resolution","renderer","repeat","sRGB_RMSE","GPU_frame_ms","probe_update_ms"])
        for scene in args.scenes:
            ref = reference(scene)
            sheet = Image.new("RGB",(1280,212))
            draw = ImageDraw.Draw(sheet)
            for i, mode in enumerate([*MODES,"reference"]):
                if mode == "reference":
                    image = ref
                else:
                    image, frame, probe = run(args, scene, mode, "320x192", 1)
                    error = np.sqrt(np.mean((rgb(image)-rgb(ref))**2))
                    writer.writerow([args.backend,scene,"320x192",mode,1,f"{error:.6f}",frame,probe])
                sheet.paste(image,(i*320,20))
                draw.text((i*320+5,3),mode,fill="white")
            sheet.save(args.output / f"{scene}.png",optimize=True)
            for i, mode in enumerate(["raster","probes","probes","raster"]):
                _, frame, probe = run(args,scene,mode,"1080p",1 if i<2 else 2)
                writer.writerow([args.backend,scene,"1920x1080",mode,1 if i<2 else 2,"",frame,probe])
            stream.flush()


if __name__ == "__main__":
    main()
