"""Bytes that a phone's graphics chip moves for one pixel of the screen in one frame.

Usage: python ocak/pixel_traffic.py TRACE_DIR WIDTHxHEIGHT

Build the game with `--features bevy/gpu_trace` and run it with OCAK_GPU_TRACE=TRACE_DIR, a new or
empty directory: a run never writes over an earlier trace. The table is the last frame of the run.

A chip that draws in tiles copies an attachment from memory at the start of a pass that loads it, and
back at the end of a pass that stores it. Counted are these copies, resolves, and every attachment
that a full-screen triangle reads, once over. Not counted: compression inside the chip, ordinary
textures and buffers. So it is an exact sum to compare two versions with, and not a measured
bandwidth.
"""
import pathlib
import re
import sys

TOKEN = re.compile(
    r'\s*(?:r(#*)"(.*?)"\1|("(?:[^"\\]|\\.)*")|(?:r#([\w-]+)|([A-Za-z_]\w*))|([-+]?[\d.][\w.+-]*)|(.))', re.S
)
WANTED = ("CreateTexture", "GetSurfaceTexture", "CreateBindGroup", "Submit")


def tokens(text):
    for m in TOKEN.finditer(text):
        if m[2] is not None:
            yield "text", m[2]
        elif m[3]:
            yield "text", m[3][1:-1]
        elif m[4] or m[5]:
            yield "name", m[4] or m[5]
        elif m[6]:
            yield "number", m[6]
        elif m[7].strip():
            yield "sign", m[7]


def parse(text):
    """A RON value: named fields are a dict, others a list, and `Name(..)` is (name, fields)."""
    stream = list(tokens(text))
    at = 0

    def group(close):
        nonlocal at
        fields, items = {}, []
        while stream[at] != ("sign", close):
            named = stream[at][0] == "name" and stream[at + 1] == ("sign", ":")
            if named:
                key = stream[at][1]
                at += 2
                fields[key] = value()
            else:
                items.append(value())
                if stream[at] == ("sign", ":"):  # an entry of a map
                    at += 1
                    fields[str(items.pop())] = value()
            if stream[at] == ("sign", ","):
                at += 1
        at += 1
        return fields or items

    def value():
        nonlocal at
        kind, text = stream[at]
        at += 1
        if kind == "number":
            return float(text) if re.fullmatch(r"[-+\d.eE]+", text) else text
        if kind == "text":
            return text
        if kind == "sign":
            return group({"(": ")", "[": "]", "{": "}"}[text])
        if stream[at : at + 1] == [("sign", "(")]:
            at += 1
            inner = group(")")
            return inner[0] if text == "Some" else (text, inner)
        return None if text == "None" else text

    return value()


def key(pointer):
    return str(pointer)


def bytes_per_texel(texture_format):
    f = texture_format.lower().replace("-", "")
    sizes = {"depth32float": 4, "depth24plus": 4, "depth24plusstencil8": 4, "depth16unorm": 2,
             "rg11b10ufloat": 4, "rg11b10float": 4, "rgb10a2unorm": 4, "rgb9e5ufloat": 4}
    if f in sizes:
        return sizes[f]
    channels, bits = re.match(r"([rgba]+)(\d+)", f).groups()
    return len(channels) * int(bits) // 8


class Trace:
    def __init__(self, directory):
        self.textures, self.views, self.groups = {}, {}, {}
        self.frame, self.number = [], None
        text = (pathlib.Path(directory) / "trace.ron").read_text(encoding="utf8")
        # One action follows another, each starting at the left edge.
        starts = [m.start() for m in re.finditer(r"^\w", text, re.M)] + [len(text)]
        for start, end in zip(starts, starts[1:]):
            action = text[start:end]
            name = re.match(r"\w+", action)[0]
            if name.startswith(WANTED):
                self.act(name, action)

    def act(self, name, action):
        if name == "Submit":
            # The passes of a frame are sent one by one, all with the same number.
            number = action.split(",", 1)[0]
            if "Run" in action:
                if number != self.number:
                    self.frame, self.number = [], number
                self.frame += parse(action)[1][1]
            return
        fields = parse(action)[1]
        if name == "CreateTexture":
            self.textures[key(fields[0])] = fields[1]
        elif name == "CreateTextureView":
            self.views[key(fields["id"])] = (key(fields["parent"]), fields["desc"])
        elif name == "GetSurfaceTexture":
            self.textures[key(fields["id"])] = {"surface": True}
        elif name == "CreateBindGroup":
            self.groups[key(fields[0])] = fields[1]

    def attachment(self, view, screen):
        """Label, format, samples, usage and bytes of one sample of the whole view."""
        parent, desc = self.views[key(view)]
        texture = self.textures[parent]
        if "surface" in texture:
            return "screen", "rgba8", 1, "RENDER_ATTACHMENT", screen[0] * screen[1] * 4
        mip = int(desc["range"]["baseMipLevel"])
        size = texture["size"]
        w, h = (max(1, int(size[k]) >> mip) for k in ("width", "height"))
        f = str(texture["format"])
        label = texture.get("label") or "?"
        return (
            label + (f" mip {mip}" if mip else ""),
            f,
            int(texture["sample_count"]),
            str(texture["usage"]),
            w * h * bytes_per_texel(f),
        )


def table(trace, screen):
    pixels = screen[0] * screen[1]
    rows, others = [], 0
    for command in trace.frame:
        if not isinstance(command, tuple):
            continue
        name, fields = command
        if name.startswith("CopyTexture") or name == "RunComputePass":
            others += 1
        if name != "RunRenderPass":
            continue
        cost = {"load": 0, "store": 0, "resolve": 0, "read": 0}
        parts = []
        attachments = [a for a in fields["color_attachments"] if a]
        depth = fields.get("depth_stencil_attachment")
        for a in attachments:
            label, f, samples, usage, size = trace.attachment(a["view"], screen)
            loads, stores = a["load_op"] == "load", a["store_op"] == "store"
            cost["load"] += size * samples * loads
            cost["store"] += size * samples * stores
            if a.get("resolve_target"):
                cost["resolve"] += size
            parts.append(f"{label} {f} x{samples} {'load' if loads else 'clear'}"
                         f"/{'store' if stores else 'drop'}")
        if depth:
            label, f, samples, usage, size = trace.attachment(depth["view"], screen)
            ops = depth["depth"][1][0]
            loads, stores = ops["load"] == "load", ops["store"] == "store"
            cost["load"] += size * samples * loads
            cost["store"] += size * samples * stores
            parts.append(f"depth {f} x{samples} {'load' if loads else 'clear'}"
                         f"/{'store' if stores else 'drop'}"
                         f"{' (no memory)' if 'TRANSIENT' in usage.upper() else ''}")
        bound, read = {}, set()
        base = fields["pass"]
        draws = 0
        for c in base["commands"]:
            if not isinstance(c, tuple):
                continue
            if c[0] == "SetBindGroup":
                bound[c[1]["index"]] = c[1].get("bind_group")
            if c[0].startswith(("Draw", "MultiDraw")):
                draws += 1
            if c[0] == "Draw" and c[1]["vertex_count"] == 3 and c[1]["instance_count"] == 1:
                for group in filter(None, bound.values()):
                    for entry in trace.groups[key(group)]["entries"]:
                        resource = entry["resource"]
                        if resource[0] == "TextureView":
                            read.add(key(resource[1][0]))
        for view in read:
            if view not in trace.views:
                continue
            label, f, samples, usage, size = trace.attachment(view, screen)
            if "RENDER_ATTACHMENT" in usage:
                cost["read"] += size * samples
        rows.append((base.get("label") or "?", draws, cost, "; ".join(parts)))
    print(f"{'pass':34}{'draws':>6}{'load':>7}{'store':>7}{'resolve':>8}{'read':>7}{'sum':>8}  attachments")
    total = 0
    for label, draws, cost, parts in rows:
        each = [cost[k] / pixels for k in ("load", "store", "resolve", "read")]
        total += sum(each)
        print(f"{label:34}{draws:6}{each[0]:7.1f}{each[1]:7.1f}{each[2]:8.1f}{each[3]:7.1f}"
              f"{sum(each):8.1f}  {parts}")
    print(f"{'bytes for one pixel':34}{'':35}{total:8.1f}  {len(rows)} passes, "
          f"{others} texture copies and compute passes not counted")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    table(Trace(sys.argv[1]), tuple(map(int, sys.argv[2].split("x"))))
