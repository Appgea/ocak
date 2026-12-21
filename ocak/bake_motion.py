"""Fetch Cesium Man (Cesium, CC BY 4.0) and bake its walk into 60 Hz model-space poses."""
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1] / "assets/ocak_motion"
URL = "https://raw.githubusercontent.com/KhronosGroup/glTF-Sample-Assets/main/Models/CesiumMan/glTF-Binary/CesiumMan.glb"
DIGEST = "b7001eaeea8254bd44773bcd247e78696d94169388fbb2a1800fc69434e777d9"


def bake():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT / "CesiumMan.glb"
    raw = path.read_bytes() if path.exists() else urllib.request.urlopen(URL).read()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unexpected Cesium Man asset digest")
    path.write_bytes(raw)
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20 + size])
    payload = raw[28 + size:]

    def accessor(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[a["type"]]
        assert a["componentType"] == 5126
        return np.ndarray((a["count"], width), dtype="<f4", buffer=payload,
                          offset=view.get("byteOffset", 0) + a.get("byteOffset", 0),
                          strides=(view.get("byteStride", width * 4), 4))

    nodes = doc["nodes"]
    clip = doc["animations"][0]
    times = np.arange(120) / 60
    channels = {}
    for channel in clip["channels"]:
        sampler = clip["samplers"][channel["sampler"]]
        target = channel["target"]
        key = target["path"]
        t = accessor(sampler["input"]).ravel()
        v = accessor(sampler["output"])
        assert sampler["interpolation"] == "LINEAR"
        if key == "rotation":
            samples = Slerp(t, Rotation.from_quat(v))(times.clip(t[0], t[-1])).as_quat()
        else:
            samples = np.stack([np.interp(times, t, col) for col in v.T], axis=1)
        channels[target["node"], key] = samples

    frames = []
    for frame in range(len(times)):
        matrices = []
        for i, node in enumerate(nodes):
            if "matrix" in node:
                local = np.array(node["matrix"]).reshape(4, 4).T
            else:
                local = np.eye(4)
                def value(key, default):
                    return channels[i, key][frame] if (i, key) in channels else node.get(key, default)
                local[:3, :3] = Rotation.from_quat(value("rotation", [0, 0, 0, 1])).as_matrix() @ np.diag(value("scale", [1, 1, 1]))
                local[:3, 3] = value("translation", [0, 0, 0])
            parent = next((p for p, n in enumerate(nodes) if i in n.get("children", [])), None)
            matrices.append(local if parent is None else matrices[parent] @ local)
        frames.append([np.r_[m[:3, 3], Rotation.from_matrix(m[:3, :3]).as_quat()] for m in matrices[3:]])
    np.asarray(frames, dtype="<f4").tofile(ROOT / "walk.bin")
    print(f"Baked {len(frames)} poses from Cesium Man")


if __name__ == "__main__":
    bake()
