"""Run regular / meshlet / meshlet / regular with one GPU process at a time."""
import argparse
import os
from pathlib import Path
import re
import subprocess

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("vulkan", "dx12"))
    parser.add_argument("--out", type=Path, default=ROOT / "target" / "coastal-comparison")
    args = parser.parse_args()
    output = args.out / args.backend
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, WGPU_BACKEND=args.backend, BEVY_ASSET_ROOT=str(ROOT))
    exe = ROOT / "target" / "release" / "examples" / ("coastal_meshlets.exe" if os.name == "nt" else "coastal_meshlets")
    for mode in ("regular-a", "meshlet-a", "meshlet-b", "regular-b"):
        folder = output / mode
        command = [str(exe), "--bench", "--shoot", str(folder)]
        if mode.startswith("regular"):
            command.append("--regular")
        log = output / (mode + ".log")
        with log.open("w", encoding="utf-8") as file:
            subprocess.run(command, cwd=ROOT, env=env, stdout=file, stderr=subprocess.STDOUT, check=True)
        for view in ("field", "detail"):
            with Image.open(folder / (view + ".png")) as image:
                if image.size != (1920, 1080) or ImageStat.Stat(image.convert("L")).stddev[0] < 2:
                    raise ValueError(f"{mode}/{view}: missing geometry or wrong resolution")
        timings = re.findall(r"^.*gpu_frame/elapsed_gpu median .*?$", log.read_text(encoding="utf-8"), re.M)
        if len(timings) != 2:
            raise ValueError(f"GPU frame timestamps missing in {log}")
        print(mode, *timings, sep="\n", flush=True)


if __name__ == "__main__":
    main()
