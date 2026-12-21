// Ocak landscape: GPU hydraulic and thermal erosion (Mei, Decaudin, Hu: virtual pipes) on a
// square height grid. Deterministic: no atomics, no random state except a hash of (cell, seed).
//
// One iteration: rain, pipe flux, water and velocity, erosion and deposition, sediment advection,
// evaporation, thermal slump. Strata make some layers harder, which makes terraces and cliffs.

struct P {
    n: u32,
    iter: u32,
    seed: u32,
    pad0: u32,
    dt: f32,
    rain: f32,
    evap: f32,
    kc: f32,
    ks: f32,
    kd: f32,
    cell: f32,
    grav: f32,
    talus_soft: f32,
    talus_hard: f32,
    thermal: f32,
    dmax: f32,
    // Vertical scale: 1 for a 4 m grid, more for coarse grids so the same rain digs deeper.
    hscale: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
}

@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> b: array<f32>;      // terrain height
@group(0) @binding(2) var<storage, read_write> d: array<f32>;      // water depth
@group(0) @binding(3) var<storage, read_write> s: array<f32>;      // suspended sediment
@group(0) @binding(4) var<storage, read_write> s2: array<f32>;     // sediment, next
@group(0) @binding(5) var<storage, read_write> fl: array<vec4<f32>>; // flux out: left, right, up, down
@group(0) @binding(6) var<storage, read_write> vel: array<vec2<f32>>;
@group(0) @binding(7) var<storage, read_write> h2: array<f32>;     // height, next (thermal)
@group(0) @binding(8) var<storage, read_write> acc: array<vec2<f32>>; // x flow, y unused
@group(0) @binding(9) var<storage, read_write> h0: array<f32>;     // original height
@group(0) @binding(10) var<storage, read_write> hard: array<f32>;  // rock hardness 0..1

var<private> DX: array<i32, 8> = array<i32, 8>(-1, 1, 0, 0, -1, 1, -1, 1);
var<private> DY: array<i32, 8> = array<i32, 8>(0, 0, -1, 1, -1, -1, 1, 1);

fn idx(x: i32, y: i32) -> u32 {
    let n = i32(p.n);
    return u32(clamp(y, 0, n - 1) * n + clamp(x, 0, n - 1));
}

fn hash(x: u32, y: u32, k: u32) -> f32 {
    var h = x * 0x27d4eb2du ^ y * 0x165667b1u ^ k * 0x9e3779b1u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h = h ^ (h >> 16u);
    return f32(h) / 4294967295.0;
}

fn vn(q: vec2<f32>, k: u32) -> f32 {
    let i = floor(q);
    let f = fract(q);
    let u = f * f * (3.0 - 2.0 * f);
    let ix = u32(i32(i.x) + 100000);
    let iy = u32(i32(i.y) + 100000);
    return mix(
        mix(hash(ix, iy, k), hash(ix + 1u, iy, k), u.x),
        mix(hash(ix, iy + 1u, k), hash(ix + 1u, iy + 1u, k), u.x),
        u.y);
}

fn in_range(x: i32, y: i32) -> bool {
    let n = i32(p.n);
    return x >= 0 && y >= 0 && x < n && y < n;
}

fn cell_id(gid: vec3<u32>) -> vec2<i32> {
    return vec2<i32>(i32(gid.x), i32(gid.y));
}

@compute @workgroup_size(16, 16, 1)
fn k_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let c = cell_id(gid);
    let i = idx(c.x, c.y);
    h0[i] = b[i];
    d[i] = 0.0;
    s[i] = 0.0;
    s2[i] = 0.0;
    fl[i] = vec4<f32>(0.0);
    vel[i] = vec2<f32>(0.0);
    acc[i] = vec2<f32>(0.0);
    // Strata: layers that tilt and wobble, hard and soft in turn. A second, finer set adds ledges.
    let q = vec2<f32>(c.xy) * p.cell;
    let hs = p.hscale;
    let wob = (vn(q * 0.004 / hs, p.seed + 7u) * 50.0 + vn(q * 0.02 / hs, p.seed + 9u) * 8.0) * hs;
    let ph = (b[i] + wob) / (27.0 * hs);
    let ph2 = (b[i] + wob * 0.6) / (8.3 * hs);
    let band = smoothstep(0.30, 0.62, 0.5 + 0.5 * sin(ph * 6.2831853));
    let band2 = smoothstep(0.35, 0.65, 0.5 + 0.5 * sin(ph2 * 6.2831853 + 1.3));
    let region = vn(q * 0.004, p.seed + 3u);
    // On coarse grids (big hscale) strata benches would run for kilometres along one altitude,
    // so they are much softer there.
    let sb = select(1.0, 0.3, p.hscale > 2.0);
    hard[i] = clamp(0.55 + (0.14 * band + 0.05 * band2) * sb + 0.5 * (region - 0.5), 0.1, 1.0);
}

@compute @workgroup_size(16, 16, 1)
fn k_rain(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let c = cell_id(gid);
    let i = idx(c.x, c.y);
    // Rain varies in space a little so symmetric slopes still break into channels.
    let r = p.rain * (0.55 + 0.9 * vn(vec2<f32>(c) * 0.045, p.seed + 17u));
    d[i] = d[i] + r;
}

@compute @workgroup_size(16, 16, 1)
fn k_flux(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let c = cell_id(gid);
    let i = idx(c.x, c.y);
    let h = b[i] + d[i];
    let a = p.cell; // pipe cross-section
    let k = p.dt * a * p.grav / p.cell;
    var f = fl[i];
    f.x = max(0.0, f.x * 0.995 + k * (h - (b[idx(c.x - 1, c.y)] + d[idx(c.x - 1, c.y)])));
    f.y = max(0.0, f.y * 0.995 + k * (h - (b[idx(c.x + 1, c.y)] + d[idx(c.x + 1, c.y)])));
    f.z = max(0.0, f.z * 0.995 + k * (h - (b[idx(c.x, c.y - 1)] + d[idx(c.x, c.y - 1)])));
    f.w = max(0.0, f.w * 0.995 + k * (h - (b[idx(c.x, c.y + 1)] + d[idx(c.x, c.y + 1)])));
    let total = f.x + f.y + f.z + f.w;
    if (total > 0.0) {
        let scale = min(1.0, d[i] * p.cell * p.cell / (total * p.dt));
        f = f * scale;
    }
    fl[i] = f;
}

@compute @workgroup_size(16, 16, 1)
fn k_water(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let c = cell_id(gid);
    let i = idx(c.x, c.y);
    let f = fl[i];
    var in_l = 0.0; var in_r = 0.0; var in_t = 0.0; var in_b = 0.0;
    if (c.x > 0) { in_l = fl[idx(c.x - 1, c.y)].y; }
    if (c.x < i32(p.n) - 1) { in_r = fl[idx(c.x + 1, c.y)].x; }
    if (c.y > 0) { in_t = fl[idx(c.x, c.y - 1)].w; }
    if (c.y < i32(p.n) - 1) { in_b = fl[idx(c.x, c.y + 1)].z; }
    let out_edge = c.x == 0 || c.y == 0 || c.x == i32(p.n) - 1 || c.y == i32(p.n) - 1;
    let net = (in_l + in_r + in_t + in_b) - (f.x + f.y + f.z + f.w);
    let d_old = d[i];
    var d_new = max(d_old + p.dt * net / (p.cell * p.cell), 0.0);
    if (out_edge) { d_new = 0.0; }
    d[i] = d_new;
    let dm = max(0.5 * (d_old + d_new), 0.002);
    // Water volume through the cell per second, along x and along y.
    let wx = 0.5 * (in_l - f.x + f.y - in_r);
    let wy = 0.5 * (in_t - f.z + f.w - in_b);
    vel[i] = vec2<f32>(wx, wy) / (p.cell * dm);
}

@compute @workgroup_size(16, 16, 1)
fn k_erode(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let c = cell_id(gid);
    let i = idx(c.x, c.y);
    let gx = (b[idx(c.x + 1, c.y)] - b[idx(c.x - 1, c.y)]) / (2.0 * p.cell);
    let gy = (b[idx(c.x, c.y + 1)] - b[idx(c.x, c.y - 1)]) / (2.0 * p.cell);
    let g = sqrt(gx * gx + gy * gy);
    let sin_a = g / sqrt(1.0 + g * g);
    let speed = min(length(vel[i]), 6.0);
    let depth_k = clamp(d[i] / p.dmax, 0.0, 1.0);
    let cap = p.kc * max(sin_a, 0.04) * speed * depth_k * p.hscale;
    let hd = hard[i];
    var sed = s[i];
    var h = b[i];
    if (cap > sed) {
        var amt = p.ks * hd * (cap - sed);
        amt = min(amt, 0.25 * p.hscale);
        h = h - amt;
        sed = sed + amt;
    } else {
        var amt = p.kd * (sed - cap);
        amt = min(amt, 0.25 * p.hscale);
        h = h + amt;
        sed = sed - amt;
    }
    b[i] = h;
    s[i] = sed;
    // Water that stands still on a flat spot also drops its load.
}

fn sample_s(q: vec2<f32>) -> f32 {
    let n = f32(p.n);
    let c = clamp(q, vec2<f32>(0.0), vec2<f32>(n - 1.001));
    let i0 = vec2<i32>(floor(c));
    let f = c - floor(c);
    let a = mix(s[idx(i0.x, i0.y)], s[idx(i0.x + 1, i0.y)], f.x);
    let bb = mix(s[idx(i0.x, i0.y + 1)], s[idx(i0.x + 1, i0.y + 1)], f.x);
    return mix(a, bb, f.y);
}

@compute @workgroup_size(16, 16, 1)
fn k_advect(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let c = cell_id(gid);
    let i = idx(c.x, c.y);
    let v = vel[i];
    let back = vec2<f32>(c) - v * p.dt / p.cell;
    s2[i] = sample_s(back);
    // Flow map: discharge per unit width, summed over the run.
    acc[i] = vec2<f32>(acc[i].x + length(v) * d[i], acc[i].y);
    // Evaporation.
    d[i] = d[i] * (1.0 - p.evap * p.dt);
}

@compute @workgroup_size(16, 16, 1)
fn k_copy_s(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let i = idx(i32(gid.x), i32(gid.y));
    s[i] = s2[i];
}

fn talus_at(i: u32) -> f32 {
    return mix(p.talus_soft, p.talus_hard, hard[i]);
}

// Excess slope of cell (x, y) toward neighbour k: how much material may slump.
fn excess(x: i32, y: i32, k: u32) -> f32 {
    let nx = x + DX[k];
    let ny = y + DY[k];
    if (!in_range(nx, ny) || !in_range(x, y)) { return 0.0; }
    var dist = p.cell;
    if (k >= 4u) { dist = p.cell * 1.41421356; }
    let i = idx(x, y);
    return max(0.0, b[i] - b[idx(nx, ny)] - talus_at(i) * dist);
}

@compute @workgroup_size(16, 16, 1)
fn k_thermal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let c = cell_id(gid);
    let i = idx(c.x, c.y);
    // What this cell gives away.
    var total = 0.0;
    var mx = 0.0;
    for (var k = 0u; k < 8u; k++) {
        let e = excess(c.x, c.y, k);
        total += e;
        mx = max(mx, e);
    }
    var h = b[i];
    if (total > 0.0) {
        h = h - p.thermal * 0.5 * mx;
    }
    // What the neighbours give this cell. Neighbour n sends along the direction back to us.
    for (var k = 0u; k < 8u; k++) {
        let nx = c.x + DX[k];
        let ny = c.y + DY[k];
        if (!in_range(nx, ny)) { continue; }
        // Direction from n back to c is the opposite of k.
        var back = k;
        if (k == 0u) { back = 1u; } else if (k == 1u) { back = 0u; } else if (k == 2u) { back = 3u; } else if (k == 3u) { back = 2u; }
        else if (k == 4u) { back = 7u; } else if (k == 7u) { back = 4u; } else if (k == 5u) { back = 6u; } else { back = 5u; }
        let e_to_me = excess(nx, ny, back);
        if (e_to_me <= 0.0) { continue; }
        var ntotal = 0.0;
        var nmax = 0.0;
        for (var m = 0u; m < 8u; m++) {
            let e = excess(nx, ny, m);
            ntotal += e;
            nmax = max(nmax, e);
        }
        h = h + p.thermal * 0.5 * nmax * (e_to_me / ntotal);
    }
    h2[i] = h;
}

@compute @workgroup_size(16, 16, 1)
fn k_copy_h(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let i = idx(i32(gid.x), i32(gid.y));
    b[i] = h2[i];
}

// Drop what is still suspended.
@compute @workgroup_size(16, 16, 1)
fn k_finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= p.n || gid.y >= p.n) { return; }
    let i = idx(i32(gid.x), i32(gid.y));
    b[i] = b[i] + s[i];
    s[i] = 0.0;
}
