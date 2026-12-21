"""Fetch Quaternius' CC0 Universal Animation Library with root motion."""
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import urlopen

DEST = Path(__file__).resolve().parents[1] / "assets/ocak_motion/UAL1_Standard_RM.glb"
URL = "https://github.com/WaviestSun/atelier-packs/releases/download/characters-1/" + DEST.name
SHA256 = "be684571ed655a1b892c2c07e6e2aeca053b606c442d34004adaf1d944090d01"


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
