#!/usr/bin/env python3
"""Download CC0 Poly Haven PBR textures (1k JPG) for the ocak_landscape example.

Usage: python ocak/fetch_landscape_textures.py OUT_DIR name[=alias] ...
For each texture it saves: <alias>_diff.jpg, <alias>_nor_gl.jpg, <alias>_arm.jpg (AO, roughness,
metal) and <alias>_disp.jpg. All Poly Haven assets are CC0 1.0: https://polyhaven.com/license
"""
import json
import os
import sys
import urllib.request

API = "https://api.polyhaven.com/files/"
KINDS = {"Diffuse": "diff", "nor_gl": "nor_gl", "arm": "arm", "Displacement": "disp"}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ocak-texture-fetch"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for spec in sys.argv[2:]:
        name, _, alias = spec.partition("=")
        alias = alias or name
        files = json.loads(get(API + name))
        for kind, suffix in KINDS.items():
            url = files[kind]["1k"]["jpg"]["url"]
            path = os.path.join(out, f"{alias}_{suffix}.jpg")
            with open(path, "wb") as f:
                f.write(get(url))
            print(path, os.path.getsize(path))


if __name__ == "__main__":
    main()
