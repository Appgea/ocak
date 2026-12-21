"""Fetch Quaternius' CC0 Universal Animation Library with root motion."""
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import urlopen

DEST = Path(__file__).resolve().parents[1] / "assets/ocak_motion/UAL1_RM.glb"
URL = "https://raw.githubusercontent.com/tilakpatell/tilakverse-assets/85064399bbdacc0e8cc50807179490314bc4ff1c/quaternius/universal-animation-library/Unreal-Godot/" + DEST.name
SHA256 = "9caacb49bc1bf22457d9152288f2e5c37ff52e6546706bdf7755102108c55a53"


def fetch():
    data = DEST.read_bytes() if DEST.exists() else urlopen(URL, timeout=90).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected digest for {DEST.name}")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if not DEST.exists():
        DEST.write_bytes(data)
    length = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + length])
    print("\n".join(clip["name"] for clip in doc["animations"]))


if __name__ == "__main__":
    fetch()
