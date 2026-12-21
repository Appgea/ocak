"""Run from the repository root with the lighting example already running."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ocak"))
from remote import call, shot


def light(lux):
    call("set", entity="Sun", component="DirectionalLight", path="illuminance", value=lux)


def camera(position, target):
    call("camera.set", position=position, look_at=target)


def main(directory):
    directory.mkdir(parents=True, exist_ok=True)
    call("time.pause")
    camera([-2, 2.5, 5], [0, 0, 0])
    light(10000)
    start = time.perf_counter()
    shot(directory / "before.png")
    light(50000)
    camera([-3, 2, 4], [0, 0.6, 0])
    shot(directory / "after.png")
    seconds = time.perf_counter() - start
    print(json.dumps({"seconds": seconds, "stats": call("stats")}, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
