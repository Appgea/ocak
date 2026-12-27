#!/usr/bin/env python3
"""Control the Ocak development build on this machine."""
import argparse
import base64
import json
import os
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4


def call(method, **params):
    payload = json.dumps(dict(jsonrpc="2.0", method="ocak." + method, id=1, params=params))
    request = Request("http://127.0.0.1:15702/", payload.encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        reply = json.load(response)
    if "error" in reply:
        raise ValueError(reply["error"]["message"])
    return reply["result"]


def shot(path, **params):
    result = call("screenshot", **params)
    deadline = time.monotonic() + 10
    while "png" not in result:
        if time.monotonic() >= deadline:
            raise TimeoutError("Camera produced no screenshot within ten seconds")
        time.sleep(0.015)
        result = call("screenshot", ticket=result["ticket"])
    if result.get("blank") and not params.get("offscreen"):
        return shot(path, **dict(params, offscreen=True))
    png = base64.b64decode(result["png"], validate=True)
    if not png.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid screenshot")
    save_png(Path(path), png)
    return str(path)


def save_png(path, png):
    """Keep the previous shot if the new one cannot be written in full."""
    target = path.resolve()
    if target.exists() and (not target.is_file() or not os.access(target, os.W_OK)):
        raise OSError(f"Cannot write screenshot to {path}")
    pending = target.with_name(f".ocak-{uuid4().hex}.pending")
    stream = pending.open("xb")
    try:
        with stream:
            if target.exists():
                pending.chmod(target.stat().st_mode & 0o777)
            stream.write(png)
            stream.flush()
            os.fsync(stream.fileno())
        pending.replace(target)
    except BaseException:
        pending.unlink(missing_ok=True)
        raise


def selector(text):
    return int(text) if text.isdecimal() else text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("shot")
    p.add_argument("path")
    p.add_argument("--offscreen", action="store_true")
    p.add_argument("--entity", type=selector)
    p = sub.add_parser("camera")
    p.add_argument("--entity", type=selector)
    p.add_argument("--position", nargs=3, type=float)
    p.add_argument("--look-at", nargs=3, type=float)
    p.add_argument("--rotation", nargs=4, type=float)
    p = sub.add_parser("set")
    p.add_argument("field", metavar="NAME/Component.field")
    p.add_argument("value", type=json.loads)
    sub.add_parser("step").add_argument("frames", type=int)
    sub.add_parser("scale").add_argument("factor", type=float)
    sub.add_parser("pause")
    sub.add_parser("stats")
    sub.add_parser("query").add_argument("component", nargs="?")
    p = sub.add_parser("spawn")
    p.add_argument("path")
    p.add_argument("--position", nargs=3, type=float)
    p.add_argument("--rotation", nargs=4, type=float)
    p.add_argument("--scale", nargs=3, type=float)
    sub.add_parser("despawn").add_argument("entity", type=selector)
    args = vars(parser.parse_args())
    command = args.pop("command")
    params = {k: v for k, v in args.items() if v is not None}
    if command == "shot":
        return shot(**params)
    if command == "set":
        name, field = params.pop("field").rsplit("/", 1)
        component, path = field.split(".", 1)
        params.update(entity=selector(name), component=component, path=path)
    method = {"camera": "camera.set", "step": "time.step", "scale": "time.scale",
              "pause": "time.pause", "spawn": "spawn_gltf"}.get(command, command)
    return call(method, **params)


if __name__ == "__main__":
    try:
        print(json.dumps(main(), indent=2))
    except (OSError, ValueError) as exc:
        sys.exit(str(exc))
