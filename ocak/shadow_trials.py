from pathlib import Path
import re
import subprocess
import argparse
import os
import time
import json
from PIL import Image, ImageStat

parser = argparse.ArgumentParser(
    description="Run the Ocak shadow ablations in A B B A order."
)
parser.add_argument("executable", type=Path)
parser.add_argument("--out", type=Path, default=Path("target/shadow-trials"))
pairs = [
    ("no-snap", "base"),
    ("no-blend", "base"),
    ("base", "soft"),
    ("soft", "daylight"),
]
parser.add_argument("--pair", choices=[f"{a}-{b}" for a, b in pairs])
args = parser.parse_args()
root = args.out
exe = args.executable.resolve()
root.mkdir(parents=True, exist_ok=True)
modes = {
    "no-snap": ["--no-snap"],
    "no-blend": ["--no-blend"],
    "base": [],
    "soft": ["--pcss"],
    "daylight": ["--daylight"],
}
results = {}
for a, b in pairs:
    if args.pair and args.pair != f"{a}-{b}":
        continue
    group = []
    for i, mode in enumerate((a, b, b, a)):
        folder = root / f"{a}-{b}-{i}-{mode}"
        folder.mkdir(exist_ok=True)
        command = [str(exe), "--bench", "--shoot", str(folder), *modes[mode]]
        with (folder / "log.txt").open("w") as log:
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
            peak = 0
            while child.poll() is None:
                if os.name == "nt":
                    query = (
                        "Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
                        f"-Filter \"Name LIKE 'pid_{child.pid}[_]%'\" | "
                        "Measure-Object -Property DedicatedUsage -Sum | Select-Object -ExpandProperty Sum"
                    )
                    reading = subprocess.run(
                        ["powershell", "-NoProfile", "-Command", query],
                        capture_output=True,
                        text=True,
                    )
                    if reading.stdout.strip().isdigit():
                        peak = max(peak, int(reading.stdout.strip()))
                time.sleep(0.5)
        output = (folder / "log.txt").read_text(errors="replace")
        if child.returncode or "ERROR" in output:
            raise RuntimeError(f"{folder}: {output[-4000:]}")
        for view in ["yard", "shift", "valley"]:
            image = Image.open(folder / f"{view}.png").convert("RGB")
            assert (
                image.size == (1920, 1080) and max(ImageStat.Stat(image).stddev) > 10
            ), folder
        sample = {"mode": mode, "dedicated_peak_mib": peak / 1048576 if peak else None}
        for key, pattern in [
            ("gpu_ms", r"gpu frame: ([\d.]+)"),
            ("wall_ms", r"frame time average: ([\d.]+)"),
            ("allocated_mib", r"gpu allocations: ([\d.]+)"),
        ]:
            m = re.search(pattern, output)
            sample[key] = float(m[1]) if m else None
        if sample["gpu_ms"] is None or sample["wall_ms"] is None:
            raise RuntimeError(f"Missing frame timing in {folder / 'log.txt'}")
        print(folder, sample, flush=True)
        group.append(sample)
    results[f"{a}-{b}"] = group
    (root / "summary.json").write_text(json.dumps(results, indent=2))
