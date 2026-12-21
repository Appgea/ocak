"""Download the CC0 PBR textures for the Ocak showcase scene from ambientCG.

Usage:  python ocak/showcase_assets.py   (needs Pillow) [assets_dir]

Writes assets/ocak_showcase/<name>/{color,normal,orm}.jpg
  color  = sRGB base color
  normal = OpenGL normal map (what Bevy expects)
  orm    = R ambient occlusion, G roughness, B metalness (glTF packing)
All textures are CC0 (https://ambientcg.com/license). Nothing here is committed to git.
"""
import io
import os
import sys
import urllib.request
import zipfile

from PIL import Image

# name -> (ambientCG id, size)
TEXTURES = {
    "plaster": ("Plaster007", "2K"),
    "floor": ("Planks040", "2K"),
    "grass": ("Grass004", "2K"),
    "paving": ("PavingStones153", "2K"),
    "rock": ("Rock064", "2K"),
    "roof": ("RoofingTiles013A", "2K"),
    "wood": ("Wood099", "2K"),
    "brass": ("Metal064", "1K"),
    "dirt": ("Ground037", "2K"),
    "fabric": ("Fabric087", "1K"),
}

# Lowest roughness (0-255) allowed per texture. Grass and soil are never mirrors; at low sun
# a glossy ground reads as water.
MIN_ROUGH = {"grass": 235, "dirt": 220, "paving": 190, "rock": 170, "plaster": 200, "roof": 150}


def fetch(asset_id, size):
    url = f"https://ambientcg.com/get?file={asset_id}_{size}-JPG.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "ocak-showcase-asset-fetch"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return zipfile.ZipFile(io.BytesIO(r.read()))


def find(z, suffix):
    for n in z.namelist():
        if n.endswith(suffix):
            return n
    return None


# Khronos glTF-Sample-Assets models, all CC0 1.0 (checked in each model's README "Legal" section).
MODELS = ["FlightHelmet", "Lantern", "WaterBottle", "AntiqueCamera"]
MODEL_BASE = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/{n}/glTF/{f}"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "ocak-showcase-asset-fetch"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def fetch_models(root):
    import json
    import urllib.parse

    for n in MODELS:
        out = os.path.join(root, "models", n)
        if os.path.exists(os.path.join(out, f"{n}.gltf")):
            continue
        os.makedirs(out, exist_ok=True)
        print("fetch model", n, flush=True)
        gltf = get(MODEL_BASE.format(n=n, f=f"{n}.gltf"))
        doc = json.loads(gltf)
        files = [b["uri"] for b in doc.get("buffers", []) if "uri" in b]
        files += [i["uri"] for i in doc.get("images", []) if "uri" in i]
        for f in files:
            dest = os.path.join(out, *f.split("/"))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as fh:
                fh.write(get(MODEL_BASE.format(n=n, f=urllib.parse.quote(f))))
        with open(os.path.join(out, f"{n}.gltf"), "wb") as fh:
            fh.write(gltf)


# Poly Haven models (CC0, https://polyhaven.com/license). 1k textures, real leaf geometry.
POLYHAVEN = ["island_tree_02", "island_tree_01", "jacaranda_tree", "shrub_01", "shrub_02", "tree_small_02"]


def fetch_polyhaven(root):
    import json

    for n in POLYHAVEN:
        out = os.path.join(root, "models", n)
        if os.path.exists(os.path.join(out, f"{n}_1k.gltf")):
            continue
        print("fetch polyhaven", n, flush=True)
        info = json.loads(get(f"https://api.polyhaven.com/files/{n}"))["gltf"]["1k"]["gltf"]
        os.makedirs(out, exist_ok=True)
        for rel, f in info["include"].items():
            dest = os.path.join(out, *rel.split("/"))
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with open(dest, "wb") as fh:
                fh.write(get(f["url"]))
        with open(os.path.join(out, f"{n}_1k.gltf"), "wb") as fh:
            fh.write(get(info["url"]))


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join("assets", "ocak_showcase")
    fetch_models(root)
    fetch_polyhaven(root)
    for name, (asset_id, size) in TEXTURES.items():
        out = os.path.join(root, name)
        if os.path.exists(os.path.join(out, "orm.jpg")):
            continue
        os.makedirs(out, exist_ok=True)
        print("fetch", asset_id, size, flush=True)
        z = fetch(asset_id, size)
        color = Image.open(io.BytesIO(z.read(find(z, "_Color.jpg")))).convert("RGB")
        color.save(os.path.join(out, "color.jpg"), quality=92)
        normal = Image.open(io.BytesIO(z.read(find(z, "_NormalGL.jpg")))).convert("RGB")
        normal.save(os.path.join(out, "normal.jpg"), quality=95)
        rough = Image.open(io.BytesIO(z.read(find(z, "_Roughness.jpg")))).convert("L")
        floor = MIN_ROUGH.get(name, 0)
        rough = rough.point(lambda v: max(v, floor))
        ao_name = find(z, "_AmbientOcclusion.jpg")
        ao = Image.open(io.BytesIO(z.read(ao_name))).convert("L") if ao_name else Image.new("L", rough.size, 255)
        met_name = find(z, "_Metalness.jpg")
        met = Image.open(io.BytesIO(z.read(met_name))).convert("L") if met_name else Image.new("L", rough.size, 0)
        ao = ao.resize(rough.size)
        met = met.resize(rough.size)
        Image.merge("RGB", (ao, rough, met)).save(os.path.join(out, "orm.jpg"), quality=95)
    print("done")


if __name__ == "__main__":
    main()
