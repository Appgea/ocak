// Ocean simulation on the GPU: Tessendorf (2001) with three cascades.
//
// Per frame, for each cascade:
//   spectrum : h~(k, t) and its derivatives, packed two real fields into each complex number
//   fft_rows : inverse FFT along x
//   fft_cols : inverse FFT along z
//   finalize : read the real fields, write displacement + slope textures, accumulate foam
//
// The grid size must match N in spectrum.rs.

const N: u32 = 256u;
const TAU: f32 = 6.28318530718;
const GRAVITY: f32 = 9.81;
const LOOP_PERIOD: f32 = 256.0;

struct Params {
    // Patch length in metres per cascade (xyz).
    lengths: vec4<f32>,
    // Choppiness per cascade (xyz), water depth (w).
    lambda_depth: vec4<f32>,
    // x: time in seconds (wrapped to the loop), y: frame delta, z: foam threshold, w: foam gain.
    time: vec4<f32>,
    // x: foam decay per second, y: lowest frequency step (TAU / LOOP_PERIOD).
    foam: vec4<f32>,
}

@group(0) @binding(0) var<uniform> params: Params;
// h0 for each cascade: [cascade][y][x] as (re, im).
@group(0) @binding(1) var<storage, read> h0: array<vec2<f32>>;
// Spectrum, then FFT in place: [cascade * 4 + group][y][x]. Each group packs two real fields.
@group(0) @binding(2) var<storage, read_write> fft: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> foam_buf: array<f32>;
@group(0) @binding(4) var disp_out: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(5) var slope_out: texture_storage_2d_array<rgba16float, write>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// multiply by i
fn cmul_i(a: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-a.y, a.x);
}

fn signed_index(i: u32) -> i32 {
    if i < N / 2u {
        return i32(i);
    }
    return i32(i) - i32(N);
}

@compute @workgroup_size(8, 8, 1)
fn spectrum(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let c = id.z;
    let plane = N * N;
    let idx = y * N + x;
    var z0 = vec2<f32>(0.0);
    var z1 = vec2<f32>(0.0);
    var z2 = vec2<f32>(0.0);
    var z3 = vec2<f32>(0.0);

    let nx = signed_index(x);
    let ny = signed_index(y);
    let L = params.lengths[c];
    let kx = f32(nx) * TAU / L;
    let kz = f32(ny) * TAU / L;
    let k = sqrt(kx * kx + kz * kz);
    let edge = nx == -i32(N / 2u) || ny == -i32(N / 2u);

    if k > 1e-5 && !edge {
        let hk = h0[c * plane + idx];
        let mx = (N - x) % N;
        let my = (N - y) % N;
        let hmk = h0[c * plane + my * N + mx];

        // Frequency, rounded to a multiple of the base step so the sea loops.
        let depth = params.lambda_depth.w;
        let w = sqrt(GRAVITY * k * tanh(k * depth));
        let m = max(round(w / params.foam.y), 1.0);
        let cycles = fract(m * (params.time.x / LOOP_PERIOD));
        let phase = cycles * TAU;
        let e = vec2<f32>(cos(phase), sin(phase));

        // h~ = h0(k) e^{i w t} + conj(h0(-k)) e^{-i w t}
        let h = cmul(hk, e) + cmul(vec2<f32>(hmk.x, -hmk.y), vec2<f32>(e.x, -e.y));

        let kxn = kx / k;
        let kzn = kz / k;
        // Horizontal displacement: D = i k/|k| h~. Slope: i k h~.
        let dx = cmul_i(h) * kxn;
        let dz = cmul_i(h) * kzn;
        let sx = cmul_i(h) * kx;
        let sz = cmul_i(h) * kz;
        // Derivatives of the displacement: dDx/dx = -kx^2/|k| h~, dDz/dz, dDx/dz.
        let dxx = -h * kx * kxn;
        let dzz = -h * kz * kzn;
        let dxz = -h * kx * kzn;

        // Two real fields per complex number: A + iB.
        z0 = h + cmul_i(dx);
        z1 = dz + cmul_i(sx);
        z2 = sz + cmul_i(dxx);
        z3 = dzz + cmul_i(dxz);
    }
    let base = c * 4u * plane + idx;
    fft[base] = z0;
    fft[base + plane] = z1;
    fft[base + 2u * plane] = z2;
    fft[base + 3u * plane] = z3;
}

var<workgroup> sh: array<vec2<f32>, 256>;

// One workgroup runs one line of 256 values: 128 threads, two values each.
fn fft_line(tid: u32, base: u32, stride: u32) {
    for (var j = 0u; j < 2u; j++) {
        let i = tid + j * 128u;
        let r = reverseBits(i) >> 24u;
        sh[r] = fft[base + i * stride];
    }
    workgroupBarrier();
    for (var s = 0u; s < 8u; s++) {
        let span = 1u << s;
        let g = tid >> s;
        let j = tid & (span - 1u);
        let i0 = (g << (s + 1u)) + j;
        let i1 = i0 + span;
        let ang = TAU * f32(j) / f32(2u * span);
        let w = vec2<f32>(cos(ang), sin(ang));
        let a = sh[i0];
        let b = cmul(sh[i1], w);
        sh[i0] = a + b;
        sh[i1] = a - b;
        workgroupBarrier();
    }
    for (var j = 0u; j < 2u; j++) {
        let i = tid + j * 128u;
        fft[base + i * stride] = sh[i];
    }
}

// workgroup id: x = row, y = cascade * 4 + group
@compute @workgroup_size(128, 1, 1)
fn fft_rows(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    fft_line(tid, (wg.y * N + wg.x) * N, 1u);
}

// workgroup id: x = column, y = cascade * 4 + group
@compute @workgroup_size(128, 1, 1)
fn fft_cols(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    fft_line(tid, wg.y * N * N + wg.x, N);
}

@compute @workgroup_size(8, 8, 1)
fn finalize(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;
    let c = id.z;
    let plane = N * N;
    let idx = y * N + x;
    let base = c * 4u * plane + idx;
    let a = fft[base];
    let b = fft[base + plane];
    let d = fft[base + 2u * plane];
    let e = fft[base + 3u * plane];
    let height = a.x;
    let dxv = a.y;
    let dzv = b.x;
    let sx = b.y;
    let sz = d.x;
    let dxx = d.y;
    let dzz = e.x;
    let dxz = e.y;

    let lam = params.lambda_depth[c];
    // Jacobian of the horizontal map p -> p + lambda D(p). Under 1 the surface folds: whitecaps.
    let jxx = 1.0 + lam * dxx;
    let jzz = 1.0 + lam * dzz;
    let jac = jxx * jzz - lam * lam * dxz * dxz;

    // Slopes in the displaced frame.
    let sxc = sx / clamp(jxx, 0.25, 4.0);
    let szc = sz / clamp(jzz, 0.25, 4.0);

    // Foam is injected where the surface folds, then fades with time.
    let fi = c * plane + idx;
    let inject = clamp((params.time.z - jac) * params.time.w, 0.0, 1.0);
    let old = foam_buf[fi];
    let foam = max(old * exp(-params.foam.x * params.time.y), inject);
    foam_buf[fi] = foam;

    let p = vec2<i32>(i32(x), i32(y));
    textureStore(disp_out, p, c, vec4<f32>(lam * dxv, height, lam * dzv, jac));
    textureStore(slope_out, p, c, vec4<f32>(sxc, szc, foam, sxc * sxc + szc * szc));
}
