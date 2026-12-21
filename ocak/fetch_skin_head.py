#!/usr/bin/env python3
"""Download the Lee Perry-Smith head used by examples/3d/ocak_skin.rs.

Scan by Lee Perry-Smith (Infinite Realities), CC BY 3.0, via the three.js examples:
https://github.com/mrdoob/three.js/tree/dev/examples/models/gltf/LeePerrySmith
Files go to assets/ocak_skin/ (gitignored). Nothing is committed.
"""
import pathlib
import sys
import urllib.request

BASE = "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/models/gltf/LeePerrySmith/"
FILES = [
    "LeePerrySmith.glb",
    "Map-COL.jpg",
    "Map-SPEC.jpg",
    "Infinite-Level_02_Tangent_SmoothUV.jpg",
    "LeePerrySmith_License.txt",
]
out = pathlib.Path(__file__).resolve().parent.parent / "assets" / "ocak_skin"
out.mkdir(parents=True, exist_ok=True)
for name in FILES:
    dest = out / name
    if dest.exists() and dest.stat().st_size > 0:
        continue
    print("fetching", name, file=sys.stderr)
    urllib.request.urlretrieve(BASE + name, dest)
print(out)
