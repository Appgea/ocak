"""Compare Solari presets with the saved path-traced references, forward then reversed.

Run after building the solari_reference example. The references are the PNGs in
docs/swarm/shots/ocak-solari. Example:

    python ocak/solari_compare.py target/release/examples/solari_reference.exe target/solari-compare
"""
import argparse
import csv
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).parent))
import solari_sweep as sweep  # noqa: E402

DEFAULT = ["default", "bounce2-filter2-taa", "bounce2-denoise-taa", "bounce2-filter2-denoise-taa"]
sweep.PRESETS["bounce2-filter2-denoise-taa"] = [
    "--bounces", "2", "--filter-radius", "2", "--denoise", "--taa"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exe", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--presets", nargs="+", default=DEFAULT, choices=sweep.PRESETS)
    parser.add_argument("--references", type=Path, default=Path("docs/swarm/shots/ocak-solari"))
    args = parser.parse_args()
    args.reuse = False
    rows = []
    for scene in sweep.SCENES:
        reference = sweep.read(args.references / f"{scene}-reference.png")
        results = {name: [] for name in args.presets}
        for run, order in enumerate((args.presets, args.presets[::-1])):
            for name in order:
                folder = args.out / f"{scene}-{name}-{run}"
                image = sweep.capture(args, scene, folder, args.frames, sweep.PRESETS[name])
                _, lighting = sweep.gpu_times(folder, scene)
                rmse, ssim = sweep.metrics(reference, image)
                results[name].append((rmse, ssim, lighting))
        for name, runs in results.items():
            rows.append([scene, name, runs[0][0], runs[0][1], median(r[2] for r in runs)])
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "compare.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["scene", "preset", "rmse", "ssim", "solari_gpu_ms"])
        writer.writerows(rows)
    for row in rows:
        print(f"{row[0]:7} {row[1]:30} rmse {row[2]:.4f} ssim {row[3]:.4f} gpu {row[4]:.3f} ms")


if __name__ == "__main__":
    main()
