"""Fetch the CC0 coastal scan from Poly Haven and bake its geometry offline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
SCAN = "coast_land_rocks_02"
OUT = ROOT / "assets" / "ocak_meshlets"


def open_url(url):
    return urlopen(Request(url, headers={"User-Agent": "Ocak meshlet example"}), timeout=120)


def fetch(path, item):
    if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == item["md5"]:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".part")
    digest = hashlib.md5()
    with open_url(item["url"]) as response, temp.open("wb") as file:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            file.write(chunk)
    if digest.hexdigest() != item["md5"] or temp.stat().st_size != item["size"]:
        raise ValueError(f"Incomplete download of {path.name}")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    item = json.loads(Path(__file__).with_name("source.json").read_text())
    source = OUT / (SCAN + ".gltf")
    fetch(source, item)
    for name, dependency in item["include"].items():
        target = (OUT / name).resolve()
        target.relative_to(OUT.resolve())
        fetch(target, dependency)
    doc = json.loads(source.read_text())
    primitive, = doc["meshes"][0]["primitives"]
    count = doc["accessors"][primitive["indices"]]["count"] // 3
    print(f"{count:,} triangles per patch, {80 * count:,} across 80 instances", flush=True)
    if not args.fetch_only:
        for name, ratio in (("mid", "0.1"), ("far", "0.01")):
            subprocess.run([shutil.which("npx") or "npx", "--yes", "gltfpack@1.3.0",
                            "-i", str(source), "-o", str(OUT / f"{name}.glb"),
                            "-noq", "-si", ratio], check=True)
        subprocess.run([shutil.which("cargo") or "cargo", "run", "--release", "--no-default-features",
                        "--features", "ocak,meshlet_processor,meshlet", "--example",
                        "bake_meshlet", "--", str(source), str(source.with_suffix(".meshlet_mesh"))],
                       cwd=ROOT, env=dict(os.environ, CARGO_BUILD_JOBS=os.environ.get("CARGO_BUILD_JOBS", "6"), RUSTC_WRAPPER="sccache"),
                       check=True)


if __name__ == "__main__":
    main()
