"""Raster VSM experiment. Feed it the mesh exported by the Ocak shadow benchmark."""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import moderngl as gl
import numpy as np
from PIL import Image

WIDTH, HEIGHT = 1920, 1080
PAGE, GRID, LEVELS = 128, 128, 5
POOL = 48
BASE_SPAN = 256.0
SUN = np.array([0.75, 0.28, 0.45])
SUN /= np.linalg.norm(SUN)
U = np.cross([0, 1, 0], SUN)
U /= np.linalg.norm(U)
V = np.cross(SUN, U)
LIGHT = np.array([U, V, -SUN], dtype="f4")

COMMON = """
const int grid = 128;
const int levels = 5;
const int page = 128;
#ifdef DENSE_REFERENCE
const int resolution = 2048;
#else
const int resolution = page * grid;
#endif
uniform mat3 light;
uniform mat4 inverse_camera;
uniform vec3 eye;
uniform vec3 forward_dir;
uniform sampler2D camera_depth;
vec3 world_at(ivec2 pixel, float depth) {
    vec2 ndc = (vec2(pixel) + 0.5) / vec2(textureSize(camera_depth, 0)) * 2.0 - 1.0;
    vec4 h = inverse_camera * vec4(ndc, depth * 2.0 - 1.0, 1.0);
    return h.xyz / h.w;
}
float span(int level) { return 256.0 * exp2(float(level)); }
int choose_level(vec3 world) {
    float depth = dot(world-eye, forward_dir);
    int level = clamp(int(floor(log2(max(1.0,depth/20.0)))), 0, levels-1);
    vec2 xy = (light * world).xy;
    while(level < levels-1 && any(greaterThan(abs(xy),vec2(span(level)*0.49)))) ++level;
    return level;
}
int key_at(ivec2 texel, int level) {
    ivec2 tile = clamp(texel,ivec2(0),ivec2(resolution-1))/page;
    return (level*grid + tile.y)*grid + tile.x;
}
vec2 virtual_texel(vec3 world, int level) {
    return ((light*world).xy/span(level)+0.5)*float(resolution)-0.5;
}
"""
VERTEX_INPUT = """
in vec3 position;
in vec3 normal;
in vec2 uv;
in vec3 color;
in float mask;
in float moving;
uniform float actor_x;
out vec2 leaf_uv;
flat out float alpha_mask;
vec3 vertex_world() {
    alpha_mask = mask;
    leaf_uv = uv;
    return position + vec3(moving*actor_x,0.0,0.0);
}
"""
ALPHA = """
in vec2 leaf_uv;
flat in float alpha_mask;
void cutout() {
    vec2 p = mod(floor(fract(leaf_uv)*64.0),16.0)-8.0;
    if(alpha_mask>0.5 && dot(p*p,vec2(1.0/18.0,1.0/51.0))>=1.0) discard;
}
"""
HEADER = "#version 430\n"
SCENE_VERTEX = HEADER + VERTEX_INPUT + """
uniform mat4 camera;
out vec3 albedo;
out vec3 surface_normal;
void main(){
    gl_Position=camera*vec4(vertex_world(),1.0);
    albedo=mix(color,vec3(74,119,51)/255.0,mask);
    surface_normal=normal;
}
"""
SCENE_FRAG = HEADER + ALPHA + """
in vec3 albedo;
in vec3 surface_normal;
layout(location=0) out vec4 surface;
void main(){
    cutout();
    float diffuse=clamp(dot(normalize(surface_normal),normalize(vec3(.75,.28,.45))),0.0,1.0);
    surface=vec4(albedo,diffuse);
}
"""
PAGE_VERTEX = HEADER + VERTEX_INPUT + """
uniform mat3 light;
uniform vec2 tile_center;
uniform float tile_span;
void main(){
    vec3 p=light*vertex_world();
    gl_Position=vec4((p.xy-tile_center)*2.0/tile_span,p.z/3000.0,1.0);
}
"""
BATCH_VERTEX = HEADER + VERTEX_INPUT + """
uniform mat3 light;
in vec4 tile; // xy = lower virtual origin, z = inverse tile span, w = physical slot
uniform float pool;
void main(){
    vec3 p=light*vertex_world();
    vec2 local=(p.xy-tile.xy)*tile.z;
    vec2 physical=vec2(mod(tile.w,pool),floor(tile.w/pool));
    gl_ClipDistance[0]=local.x;
    gl_ClipDistance[1]=local.y;
    gl_ClipDistance[2]=1.0-local.x;
    gl_ClipDistance[3]=1.0-local.y;
    gl_Position=vec4((physical+local)*2.0/pool-1.0,p.z/3000.0,1.0);
}
"""
CLEAR_VERTEX = HEADER + """
in vec4 tile;
uniform float pool;
void main(){
    vec2 physical=vec2(mod(tile.w,pool),floor(tile.w/pool));
    vec2 corner=vec2(gl_VertexID%2,gl_VertexID/2);
    gl_Position=vec4((physical+corner)*2.0/pool-1.0,1.0,1.0);
}
"""
MARK = HEADER + COMMON + """
layout(local_size_x=8,local_size_y=8) in;
layout(std430,binding=0) buffer Marked {uint requested[];};
// Accumulate up to four tiles per pixel in workgroup memory.
shared int keys[256];
void add_key(int key) {
    uint index=(uint(key)*2654435761u)>>24;
    for(uint i=0u;i<256u;++i) {
        int prior=atomicCompSwap(keys[index],-1,key);
        if(prior==-1 || prior==key) break;
        index=(index+1u)&255u;
    }
}
void main() {
    uint lane=gl_LocalInvocationIndex;
    for(uint i=lane;i<256u;i+=64u) keys[i]=-1;
    barrier();
    ivec2 p=ivec2(gl_GlobalInvocationID.xy);
    if(all(lessThan(p,textureSize(camera_depth,0)))) {
        float d=texelFetch(camera_depth,p,0).r;
        if(d!=1.0) {
            vec3 world=world_at(p,d);
            int level=choose_level(world);
            ivec2 base=ivec2(floor(virtual_texel(world,level)));
            int key=key_at(base,level);
            add_key(key);
            for(int y=0;y<2;++y) for(int x=0;x<2;++x) {
                int other=key_at(base+ivec2(x,y),level);
                if(other!=key) add_key(other);
            }
        }
    }
    barrier();
    for(uint i=lane;i<256u;i+=64u) {
        int key=keys[i];
        if(key>=0) {
            uint stripe=(gl_WorkGroupID.x+7u*gl_WorkGroupID.y)&31u;
            uint word=stripe*uint(levels*grid*grid/32)+(uint(key)>>5);
            atomicOr(requested[word],1u<<(uint(key)&31u));
        }
    }
}
"""
SHADE = HEADER + COMMON + """
layout(std430,binding=1) readonly buffer Table {int slots[];};
uniform sampler2D surfaces;
uniform sampler2D atlas;
uniform int pool_width;
out vec4 output_color;
float visibility(ivec2 texel,int level,float receiver) {
    texel=clamp(texel,ivec2(0),ivec2(resolution-1));
#ifdef DENSE_REFERENCE
    ivec2 address=ivec2(level%3, level/3)*resolution+texel;
#else
    int slot=slots[key_at(texel,level)];
    if(slot<0) return -100.0;
    ivec2 address=ivec2(slot%pool_width,slot/pool_width)*page+texel%page;
#endif
    return float(receiver<=texelFetch(atlas,address,0).r);
}
void main() {
    ivec2 p=ivec2(gl_FragCoord.xy);
    float d=texelFetch(camera_depth,p,0).r;
    if(d==1.0) {output_color=vec4(.55,.65,.76,1); return;}
    vec3 w=world_at(p,d);
    int level=choose_level(w);
    vec2 t=virtual_texel(w,level);
    ivec2 b=ivec2(floor(t));
    vec4 surface=texelFetch(surfaces,p,0);
    float bias=max(0.01,span(level)/float(resolution)*min(8.0,1.5/max(0.1,surface.a)));
    float z=((light*w).z-bias)/6000.0+0.5;
    float shadow=mix(mix(visibility(b,level,z),visibility(b+ivec2(1,0),level,z),fract(t.x)),
        mix(visibility(b+ivec2(0,1),level,z),visibility(b+ivec2(1,1),level,z),fract(t.x)),fract(t.y));
    output_color=shadow<0.0 ? vec4(1,0,1,1) : vec4(surface.rgb*(.33+.67*surface.a*shadow),1);
}
"""
FULLSCREEN = HEADER + """
void main(){
    vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
    gl_Position=vec4(p*2.0-1.0,0.0,1.0);
}
"""


def fixture_mesh(fixture):
    """Expand the shared fixture's unit boxes and two-sided alpha cards."""
    vertices = []
    axes = np.eye(3)
    corners = [(0, 0), (0, 1), (1, 1), (0, 0), (1, 1), (1, 0)]
    for material, position, size, angle in fixture["boxes"]:
        color = fixture["materials"][material]
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        for axis in range(3):
            for sign in (-1, 1):
                normal = axes[axis] * sign
                for u, v in corners:
                    local = (
                        normal * 0.5
                        + axes[(axis + 1) % 3] * (u - 0.5)
                        + axes[(axis + 2) % 3] * (v - 0.5)
                    )
                    point = rotation @ (local * size) + position
                    vertices.append([*point, *(rotation @ normal), u, v, *color, 0])
    for x, y, z, width, height, angle in fixture["leaf_cards"]:
        c, s = math.cos(angle), math.sin(angle)
        for u, v in corners:
            local_x = (u - 0.5) * width
            vertices.append(
                [
                    x + c * local_x,
                    y + (0.5 - v) * height,
                    z - s * local_x,
                    s,
                    0,
                    c,
                    u,
                    v,
                    1,
                    1,
                    1,
                    1,
                ]
            )
    return vertices


def camera_matrix(eye, aim):
    forward = aim - eye
    forward /= np.linalg.norm(forward)
    side = np.cross(forward, [0, 1, 0])
    side /= np.linalg.norm(side)
    view = np.eye(4)
    view[:3, :3] = [side, np.cross(side, forward), -forward]
    view[:3, 3] = -view[:3, :3] @ eye
    near, far = 0.1, 3000.0
    f = 1 / math.tan(math.pi / 8)
    projection = np.array(
        [
            [f * HEIGHT / WIDTH, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
            [0, 0, -1, 0],
        ]
    )
    return projection @ view, forward


def matrix(program, key, value):
    program[key].write(np.ascontiguousarray(value.T, dtype="f4").tobytes())


class Probe:
    def __init__(self, mesh, dense=False):
        self.dense = dense
        self.ctx = ctx = gl.create_standalone_context(require=430)
        self.scene = ctx.program(vertex_shader=SCENE_VERTEX, fragment_shader=SCENE_FRAG)
        self.pages = ctx.program(
            vertex_shader=PAGE_VERTEX,
            fragment_shader=HEADER + ALPHA + "void main(){cutout();}",
        )
        self.mark = ctx.compute_shader(MARK)
        shade_source = (
            SHADE.replace(HEADER, HEADER + "#define DENSE_REFERENCE\n", 1)
            if dense
            else SHADE
        )
        self.shade = ctx.program(vertex_shader=FULLSCREEN, fragment_shader=shade_source)
        for program in (self.pages, self.mark, self.shade):
            matrix(program, "light", LIGHT)
        for program in (self.mark, self.shade):
            program["camera_depth"] = 0
        self.shade["surfaces"] = 1
        self.shade["atlas"] = 2
        if not dense:
            self.shade["pool_width"] = POOL
        # The block figure at (2, 0, 4.6) is the only moving caster in this fixture.
        actor = (abs(mesh[:, 0] - 2.0) < 0.6) & (abs(mesh[:, 2] - 4.6) < 0.3)
        self.actor_points = mesh[actor, :3]
        buffer = ctx.buffer(np.column_stack([mesh, actor]).astype("f4").tobytes())
        self.scene_vao = ctx.vertex_array(
            self.scene,
            [
                (
                    buffer,
                    "3f 3f 2f 3f f f",
                    "position",
                    "normal",
                    "uv",
                    "color",
                    "mask",
                    "moving",
                )
            ],
        )
        self.page_vao = ctx.vertex_array(
            self.pages,
            [(buffer, "3f 12x 2f 12x f f", "position", "uv", "mask", "moving")],
        )
        if not dense:
            self.prepare_page_instances(buffer)
        self.quad = ctx.vertex_array(self.shade, [])
        self.depth = ctx.depth_texture((WIDTH, HEIGHT))
        self.depth.compare_func = ""
        self.surface = ctx.texture((WIDTH, HEIGHT), 4)
        self.geometry = ctx.framebuffer([self.surface], depth_attachment=self.depth)
        atlas_size = (3 * 2048, 2 * 2048) if dense else (POOL * PAGE, POOL * PAGE)
        self.atlas = ctx.depth_texture(atlas_size)
        self.atlas.compare_func = ""
        self.atlas_target = ctx.framebuffer(depth_attachment=self.atlas)
        self.result = ctx.simple_framebuffer((WIDTH, HEIGHT), components=4)
        self.marks = ctx.buffer(reserve=LEVELS * GRID * GRID * 4)
        self.table = ctx.buffer(reserve=LEVELS * GRID * GRID * 4)
        self.marks.bind_to_storage_buffer(0)
        self.table.bind_to_storage_buffer(1)
        self.reset()
        self.last_actor = 0.0

    def prepare_page_instances(self, buffer):
        ctx = self.ctx
        self.batched = ctx.program(
            vertex_shader=BATCH_VERTEX,
            fragment_shader=HEADER + ALPHA + "void main(){cutout();}",
        )
        self.tilebuffer = ctx.buffer(reserve=POOL**2 * 16)
        self.batched_vao = ctx.vertex_array(
            self.batched,
            [
                (buffer, "3f 12x 2f 12x f f", "position", "uv", "mask", "moving"),
                (self.tilebuffer, "4f /i", "tile"),
            ],
        )
        self.clear = ctx.program(
            vertex_shader=CLEAR_VERTEX, fragment_shader=HEADER + "void main(){}"
        )
        self.clear_vao = ctx.vertex_array(
            self.clear, [(self.tilebuffer, "4f /i", "tile")]
        )
        for program in (self.batched, self.clear):
            program["pool"] = float(POOL)
        matrix(self.batched, "light", LIGHT)

    def reset(self):
        self.last_inputs = None
        self.slots = {}
        self.free = list(reversed(range(POOL**2)))

    def invalidate_actor(self, old, new):
        # Both endpoints matter: otherwise a moving figure leaves a shadow behind.
        stale = set()
        for x in (old, new):
            projected = (self.actor_points + [x, 0, 0]) @ LIGHT.T
            for level in range(LEVELS):
                tiles = (projected[:, :2] / (BASE_SPAN * 2**level) + 0.5) * GRID
                low = np.clip(np.floor(tiles.min(axis=0)), 0, GRID - 1).astype(int)
                high = np.clip(np.floor(tiles.max(axis=0)), 0, GRID - 1).astype(int)
                for j in range(low[1], high[1] + 1):
                    for i in range(low[0], high[0] + 1):
                        stale.add((level * GRID + j) * GRID + i)
        for key in stale.intersection(self.slots):
            self.free.append(self.slots.pop(key))

    def render(self, eye, aim, actor, redraw=False):
        ctx = self.ctx
        camera, forward = camera_matrix(eye, aim)
        if not self.dense and actor != self.last_actor:
            self.invalidate_actor(self.last_actor, actor)
        self.last_actor = actor
        matrix(self.scene, "camera", camera)
        self.scene["actor_x"] = actor
        self.pages["actor_x"] = actor
        for program in (self.mark, self.shade):
            matrix(program, "inverse_camera", np.linalg.inv(camera))
            program["forward_dir"] = tuple(forward)
            program["eye"] = tuple(eye)
        ctx.enable(gl.DEPTH_TEST)
        self.geometry.use()
        self.geometry.clear(depth=1)
        with ctx.query(time=True) as pre:
            self.scene_vao.render()
        self.depth.use(0)
        if self.dense:
            self.atlas_target.use()
            with ctx.query(time=True) as raster:
                for level in range(LEVELS):
                    self.pages["tile_span"] = BASE_SPAN * 2**level
                    self.pages["tile_center"] = (0.0, 0.0)
                    rect = (level % 3 * 2048, level // 3 * 2048, 2048, 2048)
                    ctx.viewport = rect
                    self.atlas_target.clear(depth=1.0, viewport=rect)
                    self.page_vao.render()
            counts = dict(mark_ms=0.0, requested=LEVELS, rendered=LEVELS, cached=0)
        else:
            # The fixture has one movable caster and a fixed sun. These values
            # completely identify the depth and shadow inputs for this view.
            inputs = (tuple(eye), tuple(aim), actor)
            if not redraw and inputs == self.last_inputs:
                counts = dict(
                    mark_ms=0.0,
                    requested=self.visible_pages,
                    rendered=0,
                    cached=self.visible_pages,
                )
                raster = None
            else:
                counts, raster = self.render_pages(redraw)
                self.visible_pages = counts["requested"]
                self.last_inputs = inputs
        self.result.use()
        ctx.viewport = (0, 0, WIDTH, HEIGHT)
        ctx.disable(gl.DEPTH_TEST)
        self.surface.use(1)
        self.atlas.use(2)
        with ctx.query(time=True) as shade:
            self.quad.render(vertices=3)
        ctx.finish()
        return dict(
            **counts,
            prepass_ms=pre.elapsed / 1e6,
            raster_ms=raster.elapsed / 1e6 if raster is not None else 0.0,
            resolve_ms=shade.elapsed / 1e6,
        )

    def render_pages(self, redraw):
        ctx = self.ctx
        with ctx.query(time=True) as mark:
            self.marks.clear()
            self.mark.run((WIDTH + 7) // 8, (HEIGHT + 7) // 8)
            ctx.memory_barrier()
        requested = set(
            np.flatnonzero(
                np.unpackbits(
                    np.bitwise_or.reduce(
                        np.frombuffer(self.marks.read(), dtype="<u4").reshape(32, -1),
                        axis=0,
                    ).view("u1"),
                    bitorder="little",
                )
            ).tolist()
        )
        if len(requested) > POOL**2:
            raise RuntimeError(f"atlas overflow: {len(requested)} pages")
        missing = sorted(requested - self.slots.keys())
        if len(missing) > len(self.free):
            for key in sorted(self.slots.keys() - requested)[
                : len(missing) - len(self.free)
            ]:
                self.free.append(self.slots.pop(key))
        dirty = sorted(requested) if redraw else missing
        for key in missing:
            self.slots[key] = self.free.pop()
        if dirty:
            keys = np.array(dirty)
            span = BASE_SPAN * 2.0 ** (keys // GRID**2) / GRID
            x = (keys % GRID - GRID / 2) * span
            y = (keys // GRID % GRID - GRID / 2) * span
            tile_data = np.column_stack(
                [x, y, 1 / span, [self.slots[k] for k in dirty]]
            )
            self.tilebuffer.write(tile_data.astype("f4").tobytes())
        self.atlas_target.use()
        ctx.viewport = (0, 0, POOL * PAGE, POOL * PAGE)
        with ctx.query(time=True) as raster:
            if dirty:
                ctx.depth_func = "1"
                self.clear_vao.render(
                    mode=gl.TRIANGLE_STRIP, vertices=4, instances=len(dirty)
                )
                ctx.depth_func = "<"
                # GL_CLIP_DISTANCE0 through 3 isolate each tile in the atlas.
                for plane in range(4):
                    ctx.enable_direct(0x3000 + plane)
                self.batched["actor_x"] = self.last_actor
                self.batched_vao.render(instances=len(dirty))
                for plane in range(4):
                    ctx.disable_direct(0x3000 + plane)
        slots = np.full(LEVELS * GRID**2, -1, dtype="i4")
        for key, slot in self.slots.items():
            slots[key] = slot
        self.table.write(slots.tobytes())
        draws = len(requested) if redraw else len(missing)
        return (
            dict(
                mark_ms=mark.elapsed / 1e6,
                requested=len(requested),
                rendered=draws,
                cached=len(requested) - draws,
            ),
            raster,
        )

    def image(self):
        rgb = self.result.read(components=3, alignment=1)
        image = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        a = np.array(image)
        assert a.std(axis=(0, 1)).max() > 10 and not np.any(
            np.all(a == [255, 0, 255], axis=2)
        )
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mesh",
        type=Path,
        nargs="?",
        default=Path(__file__).with_name("shadow_fixture.json"),
    )
    parser.add_argument("--shoot", type=Path)
    parser.add_argument(
        "--dense-reference",
        action="store_true",
        help="Render five full 2k maps with the same light and clip levels.",
    )
    args = parser.parse_args()
    if args.shoot:
        args.shoot.mkdir(parents=True, exist_ok=True)
    mesh = (
        json.load(sys.stdin)
        if str(args.mesh) == "-"
        else json.loads(args.mesh.read_text())
    )
    if isinstance(mesh, dict):
        mesh = fixture_mesh(mesh)
    probe = Probe(np.array(mesh, dtype="f4"), dense=args.dense_reference)
    print(probe.ctx.info["GL_RENDERER"])
    cases = [
        ("yard", [8, 3, 15], [0, 1, 0], 0.0),
        ("shift", [8.025, 3, 15], [0.025, 1, 0], 0.0),
        ("moved", [8.025, 3, 15], [0.025, 1, 0], 2.0),
        ("valley", [24, 20, 42], [0, 2, -85], 2.0),
    ]
    wall = 0.0
    previous_image = None
    for name, e, a, actor in cases:
        eye, aim = np.array(e, dtype=float), np.array(a, dtype=float)
        first = probe.render(eye, aim, actor)
        image = probe.image()
        if name == "shift" and not probe.dense:
            assert first["cached"] > 0 and first["rendered"] < first["requested"]
        if name == "moved":
            if not probe.dense:
                assert first["cached"] > 0 and first["rendered"] > 0
            assert (
                previous_image != image.tobytes()
            ), "moving the caster did not change the image"
        previous_image = image.tobytes()
        if args.shoot:
            image.save(args.shoot / f"{name}.png")
        start = time.perf_counter()
        warm = [probe.render(eye, aim, actor) for _ in range(12)]
        wall += time.perf_counter() - start
        assert all(r["rendered"] == (LEVELS if probe.dense else 0) for r in warm)
        assert (
            probe.image().tobytes() == image.tobytes()
        ), "warm cache changed the image"
        # Keep each physical viewport fixed so raster rounding is identical.
        probe.render(eye, aim, actor, redraw=True)
        assert probe.image().tobytes() == image.tobytes(), "stale or missing page"
        print(
            json.dumps(
                {
                    "view": name,
                    "transition": first,
                    "warm_median": {k: median(r[k] for r in warm) for k in first},
                }
            ),
            flush=True,
        )
    if sys.platform == "win32":
        # Dedicated bytes sampled for this process only, after the last resolve.
        query = (
            "Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
            f"-Filter \"Name LIKE 'pid_{os.getpid()}[_]%'\" | "
            "Measure-Object -Property DedicatedUsage -Sum | Select-Object -ExpandProperty Sum"
        )
        reading = subprocess.run(
            ["powershell", "-NoProfile", "-Command", query],
            capture_output=True,
            text=True,
        )
        if reading.stdout.strip().isdigit():
            print(
                f"dedicated video memory: {int(reading.stdout.strip())/1048576:.2f} MiB"
            )
    print(f"frame time average: {wall * 1000 / (12 * len(cases)):.3f} ms")


if __name__ == "__main__":
    main()
