//! The wave spectrum: JONSWAP with a directional spread, sampled on a grid per cascade.
//!
//! This is the only place random numbers are made. The GPU and the CPU both start from the same
//! `h0` arrays, so the same seed always makes the same sea.
//!
//! Maths: Tessendorf, "Simulating Ocean Water" (2001), with the JONSWAP frequency spectrum
//! (Hasselmann et al. 1973) and the cos^2s directional spread (Longuet-Higgins, Mitsuyasu).

use std::f32::consts::{PI, TAU};

/// Grid size of one GPU cascade. Must be a power of two and match `ocean_fft.wesl`.
pub const N: usize = 256;
/// How many cascades (tiles of different sizes) are summed.
pub const CASCADES: usize = 3;
pub const GRAVITY: f32 = 9.81;
/// The sea repeats exactly every this many seconds, because every frequency is rounded to a
/// multiple of `TAU / LOOP_PERIOD`. Keeps time exact in f32 for hours of play.
pub const LOOP_PERIOD: f32 = 256.0;

/// What the spectrum depends on. Change any of it and `h0` is made again.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectrumKey {
    pub seed: u32,
    /// Wind speed 10 m above the water, in m/s.
    pub wind_speed: f32,
    /// Direction the waves travel to, in degrees around +Y (0 = +X, 90 = +Z).
    pub wind_dir_deg: f32,
    /// Distance the wind has blown over open water, in metres. More fetch, longer waves.
    pub fetch: f32,
    /// How wide the waves fan out around the wind. 0 = very wide, 1 = narrow.
    pub focus: f32,
    /// Overall height scale, 1 is physical.
    pub amplitude: f32,
    /// Water depth in metres. Used by the dispersion relation.
    pub depth: f32,
    /// Patch size in metres of each cascade.
    pub lengths: [f32; CASCADES],
}

/// Frequency the sea uses for a wave number, rounded so the sea loops.
pub fn omega(k: f32, depth: f32) -> f32 {
    let w = (GRAVITY * k * (k * depth).tanh()).sqrt();
    let w0 = TAU / LOOP_PERIOD;
    (w / w0).round().max(1.0) * w0
}

/// Wave number band a cascade owns: `[lo, hi)`. Bands do not overlap, so no energy is counted twice.
pub fn band(lengths: &[f32; CASCADES], c: usize) -> (f32, f32) {
    let nyq = |l: f32| PI * N as f32 / l;
    let lo = if c == 0 { 0.0 } else { nyq(lengths[c - 1]) };
    let hi = if c + 1 == CASCADES {
        f32::INFINITY
    } else {
        nyq(lengths[c])
    };
    (lo, hi)
}

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Two independent normal numbers from a hash of (seed, cascade, x, y).
fn gauss(seed: u32, c: usize, x: usize, y: usize) -> (f32, f32) {
    let mut h = hash(seed ^ 0x9e37_79b9);
    h = hash(h ^ (c as u32).wrapping_mul(0x85eb_ca6b));
    h = hash(h ^ (x as u32).wrapping_mul(0xc2b2_ae35));
    h = hash(h ^ (y as u32).wrapping_mul(0x27d4_eb2f));
    let u1 = unit(hash(h ^ 1)).max(1e-7);
    let u2 = unit(hash(h ^ 2));
    let r = (-2.0 * u1.ln()).sqrt();
    (r * (TAU * u2).cos(), r * (TAU * u2).sin())
}

/// ln(Gamma(x)) by Lanczos. Only used to normalise the directional spread.
fn ln_gamma(x: f32) -> f32 {
    const C: [f64; 6] = [
        76.180_091_729_471_46,
        -86.505_320_329_416_77,
        24.014_098_240_830_91,
        -1.231_739_572_450_155,
        0.001_208_650_973_866_179,
        -0.000_005_395_239_384_953,
    ];
    let x = x as f64;
    let mut y = x;
    let tmp = x + 5.5 - (x + 0.5) * (x + 5.5).ln();
    let mut ser = 1.000_000_000_190_015;
    for c in C {
        y += 1.0;
        ser += c / y;
    }
    (-tmp + (2.506_628_274_631_000_5 * ser / x).ln()) as f32
}

/// Directional spread D(theta), integrates to 1 over [-pi, pi]. `s` is the sharpness.
fn spread(theta: f32, s: f32) -> f32 {
    let ln_q = (2.0 * s - 1.0) * std::f32::consts::LN_2 + 2.0 * ln_gamma(s + 1.0)
        - PI.ln()
        - ln_gamma(2.0 * s + 1.0);
    ln_q.exp() * (0.5 * theta).cos().abs().powf(2.0 * s)
}

/// JONSWAP S(omega) in m^2 s.
fn jonswap(w: f32, wp: f32, alpha: f32) -> f32 {
    let gamma = 3.3_f32;
    let sigma = if w <= wp { 0.07 } else { 0.09 };
    let r = (-(w - wp).powi(2) / (2.0 * sigma * sigma * wp * wp)).exp();
    alpha * GRAVITY * GRAVITY / w.powi(5) * (-1.25 * (wp / w).powi(4)).exp() * gamma.powf(r)
}

/// JONSWAP parameters from wind and fetch: (alpha, peak omega).
pub fn jonswap_params(wind_speed: f32, fetch: f32) -> (f32, f32) {
    let u = wind_speed.max(0.5);
    let f = fetch.max(1000.0);
    let alpha = 0.076 * (u * u / (f * GRAVITY)).powf(0.22);
    let wp = 22.0 * (GRAVITY * GRAVITY / (u * f)).powf(1.0 / 3.0);
    (alpha, wp)
}

/// Significant wave height in metres for the whole spectrum (4 * sqrt(m0)), including `amplitude`.
pub fn significant_height(key: &SpectrumKey) -> f32 {
    let (alpha, wp) = jonswap_params(key.wind_speed, key.fetch);
    let mut m0 = 0.0;
    let dw = 0.002;
    let mut w = 0.05;
    while w < 12.0 {
        m0 += jonswap(w, wp, alpha) * dw;
        w += dw;
    }
    4.0 * m0.sqrt() * key.amplitude
}

/// `h0` for one cascade: `N * N` complex numbers `[re, im]`, indexed `y * N + x`, with the
/// wave vector k = 2 pi (signed x, signed y) / L.
pub fn generate_h0(key: &SpectrumKey, c: usize) -> Vec<[f32; 2]> {
    let l = key.lengths[c];
    let dk = TAU / l;
    let (lo, hi) = band(&key.lengths, c);
    let (alpha, wp) = jonswap_params(key.wind_speed, key.fetch);
    let wind = key.wind_dir_deg.to_radians();
    let wind_dir = [wind.cos(), wind.sin()];
    let s_peak = 2.0 + 14.0 * key.focus.clamp(0.0, 1.0);
    let mut out = vec![[0.0f32; 2]; N * N];
    for y in 0..N {
        for x in 0..N {
            let nx = if x < N / 2 { x as i32 } else { x as i32 - N as i32 };
            let ny = if y < N / 2 { y as i32 } else { y as i32 - N as i32 };
            if nx == -(N as i32) / 2 || ny == -(N as i32) / 2 {
                continue;
            }
            let kx = nx as f32 * dk;
            let ky = ny as f32 * dk;
            let k = (kx * kx + ky * ky).sqrt();
            if k < 1e-5 || k < lo || k >= hi {
                continue;
            }
            let w = (GRAVITY * k).sqrt();
            let cos_t = (kx * wind_dir[0] + ky * wind_dir[1]) / k;
            let theta = cos_t.clamp(-1.0, 1.0).acos();
            let s = if w < wp {
                s_peak * (w / wp).powf(5.0)
            } else {
                s_peak * (w / wp).powf(-2.5)
            }
            .clamp(0.5, 60.0);
            let d = spread(theta, s);
            // Wave number spectrum Psi = S(w) D(theta) dw/dk / k, with dw/dk = w / 2k.
            let psi = jonswap(w, wp, alpha) * d * w / (2.0 * k * k);
            // Kill capillary-scale ripples so the top octave does not turn to noise.
            let psi = psi * (-(k * 0.012).powi(2)).exp();
            let amp = key.amplitude * (psi * dk * dk).sqrt() * 0.5;
            let (gr, gi) = gauss(key.seed, c, x, y);
            out[y * N + x] = [gr * amp, gi * amp];
        }
    }
    out
}
