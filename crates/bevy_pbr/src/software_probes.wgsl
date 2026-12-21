// Four columns of world-from-volume, sun direction/frame, sun illuminance,
// then six words per proxy: local-from-world, diffuse/shape, emission.
@group(0) @binding(0) var<storage, read> scene: array<vec4f>;
@group(0) @binding(1) var<storage, read_write> history: array<vec4f>;
@group(0) @binding(2) var atlas: texture_storage_3d<rgba16float, write>;

struct Hit {
    distance: f32,
    surface: u32,
    normal: vec3f,
}

fn trace(origin: vec3f, direction: vec3f) -> Hit {
    var hit = Hit(1e20, 0u, vec3f(0.0));
    for (var i = 6u; i + 5u < arrayLength(&scene); i += 6u) {
        let local = mat4x4f(scene[i], scene[i+1u], scene[i+2u], scene[i+3u]);
        let o = (local * vec4f(origin, 1.0)).xyz;
        let d = (local * vec4f(direction, 0.0)).xyz;
        var t = -1.0;
        var n: vec3f;
        if scene[i+4u].w == 0.0 {
            let inv = 1.0 / select(d, vec3f(1e-12), abs(d) < vec3f(1e-12));
            let a = (-1.0 - o) * inv;
            let b = (1.0 - o) * inv;
            let near = min(a, b);
            let far = max(a, b);
            let entry = max(near.x, max(near.y, near.z));
            let exit_t = min(far.x, min(far.y, far.z));
            if entry > exit_t { continue; }
            t = select(exit_t, entry, entry > 0.0001);
            let p = o + t*d;
            let face = abs(p);
            if face.x >= max(face.y, face.z) { n.x = sign(p.x); }
            else if face.y >= face.z { n.y = sign(p.y); }
            else { n.z = sign(p.z); }
        } else {
            let a = dot(d,d);
            let b = dot(o,d);
            let disc = b*b - a*(dot(o,o)-1.0);
            if disc < 0.0 { continue; }
            let root = sqrt(disc);
            t = (-b-root)/a;
            if t <= 0.0001 { t = (-b+root)/a; }
            n = o + t*d;
        }
        if t > 0.0001 && t < hit.distance {
            hit = Hit(t, i, normalize((transpose(local) * vec4f(n, 0.0)).xyz));
        }
    }
    return hit;
}

fn rand(state: ptr<function,u32>) -> f32 {
    *state = *state * 747796405u + 2891336453u;
    let a = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
    return f32((a ^ (a >> 22u)) >> 8u) / 16777216.0;
}

fn sphere(u: f32, v: f32) -> vec3f {
    let z = 2.0*u - 1.0;
    let r = sqrt(max(0.0, 1.0-z*z));
    let phi = 6.2831853*v;
    return vec3f(r*cos(phi), r*sin(phi), z);
}

fn incoming(start: vec3f, ray: vec3f, state: ptr<function,u32>) -> vec3f {
    var origin = start;
    var direction = ray;
    var result = vec3f(0.);
    var throughput = vec3f(1.);
    for (var bounce = 0u; bounce < 4u; bounce++) {
        let hit = trace(origin, direction);
        if hit.surface == 0u || dot(hit.normal, direction) > 0. { break; }
        result += throughput * scene[hit.surface+5u].rgb;
        throughput *= scene[hit.surface+4u].rgb;
        origin += direction * hit.distance + hit.normal * 0.001;
        let sun = scene[4].xyz;
        let ndotl = dot(hit.normal, sun);
        if ndotl > 0. && any(scene[5].rgb > vec3f(0.)) {
            if trace(origin, sun).surface == 0u {
                result += throughput * scene[5].rgb * (ndotl / 3.14159265);
            }
        }
        let u = rand(state);
        let v = rand(state);
        direction = normalize(hit.normal + sphere(u,v));
    }
    return result;
}

var<workgroup> samples: array<vec3f,64>;
var<workgroup> directions: array<vec3f,64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
    let grid = textureDimensions(atlas) / vec3u(1,2,3);
    let frame = bitcast<u32>(scene[4].w);
    let cell = vec3u(group.xy, frame % grid.z);
    let index = cell.x + grid.x*(cell.y + grid.y*cell.z);
    let world = mat4x4f(scene[0],scene[1],scene[2],scene[3]);
    let position = (world * vec4f((vec3f(cell)+0.5)/vec3f(grid)-0.5, 1.)).xyz;
    var rng = frame * 2137u + index * 48799u + lane;
    var total = vec3f(0.);
    for (var batch = 0u; batch < 4u; batch++) {
        let u = (f32(lane) + rand(&rng))/64.;
        let v = fract(f32(lane)*0.61803399 + f32(batch)*0.25 + f32(frame/grid.z)*0.381966);
        let dir = sphere(u,v);
        directions[lane] = dir;
        samples[lane] = incoming(position,dir,&rng);
        workgroupBarrier();
        if lane < 6u {
            let axis = lane/2u;
            let side = select(1., -1., lane%2u == 1u);
            for (var j = 0u; j < 64u; j++) {
                total += samples[j] * max(0., directions[j][axis]*side);
            }
        }
        workgroupBarrier();
    }
    if lane < 6u {
        let value = total * (4./256.);
        let age = min(12u, frame/grid.z + 1u);
        let slot = index*6u + lane;
        let filtered = mix(history[slot].rgb, value, 1./f32(age));
        history[slot] = vec4f(filtered,1.);
        textureStore(atlas, cell + vec3u(0,grid.y*(lane%2u),grid.z*(lane/2u)), vec4f(filtered,1.));
    }
}
