"""Compares two builds of a benchmark scene in the order old, new, new, old.

    python tools/bench_pair.py OLD.exe NEW.exe [ROUNDS] [-- FLAGS OF THE SCENE]
    python tools/bench_pair.py a/many_shadows.exe b/many_shadows.exe 2 -- --count 300

Two runs of one build differ by up to 40% on a busy PC, so a single pair says nothing. Prints every run and then the
median of each build. Times are in milliseconds. Mcycles are the million processor cycles of all threads in a frame,
which other programs disturb less. For the graphics chip of the processor set WGPU_POWER_PREF=low, and BENCH_FRAMES for
the number of frames.
"""
import os, re, statistics, subprocess, sys
from pathlib import Path

COLUMNS = {
    "frame": r"frame time average: ([\d.]+)",
    "median": r"frame time median: ([\d.]+)",
    "Mcycles": r"processor cycles: ([\d.]+)",
    "main": r"main schedule average: ([\d.]+)",
    "extract": r"extract average: ([\d.]+)",
    "render": r"render schedule average: ([\d.]+)",
    "gpu": r"gpu frame: ([\d.]+)",
    "gpu main": r"main_opaque_pass_3d: ([\d.]+)",
    "gpu shadow": r"per_view_shadow_pass: ([\d.]+)",
}


def run(program, flags, env):
    done = subprocess.run([program, "--bench", *flags], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    text = done.stdout.decode(errors="replace")
    found = [re.search(pattern, text) for pattern in COLUMNS.values()]
    if done.returncode or not found[0]:
        sys.exit(f"{program} ended with {done.returncode}:\n{text[-2000:]}")
    return [float(match[1]) if match else float("nan") for match in found]


def main():
    ours, flags = sys.argv[1:], []
    if "--" in ours:
        cut = ours.index("--")
        ours, flags = ours[:cut], ours[cut + 1 :]
    if len(ours) not in (2, 3):
        sys.exit(__doc__)
    programs = {"old": Path(ours[0]).resolve(), "new": Path(ours[1]).resolve()}
    rounds = int(ours[2]) if len(ours) == 3 else 1

    env = dict(os.environ)
    env.setdefault("BEVY_ASSET_ROOT", str(Path(__file__).resolve().parents[1]))
    env.setdefault("RUST_LOG", "error")
    env.setdefault("BENCH_FRAMES", "600")

    def show(name, row):
        print(f"{name:<11}", *(f"{value:>10}" if isinstance(value, str) else f"{value:10.3f}" for value in row), flush=True)

    show("", COLUMNS)
    rows = {"old": [], "new": []}
    for turn in range(rounds):
        for name in ("old", "new", "new", "old") if turn % 2 == 0 else ("new", "old", "old", "new"):
            rows[name].append(run(programs[name], flags, env))
            show(name, rows[name][-1])
    for name, runs in rows.items():
        show(f"{name} median", map(statistics.median, zip(*runs)))


main()
