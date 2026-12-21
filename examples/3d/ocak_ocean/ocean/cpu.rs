//! The same sea on the CPU, for gameplay: `height_at(x, z)` for boats, swimmers and splashes.
//!
//! It reads the same `h0` as the GPU and uses the same time rule, but it only runs the long waves
//! (a smaller FFT per cascade), so a frame costs well under a millisecond. The GPU adds the short
//! chop on top. The error is the height of those short waves, a few centimetres.

use super::spectrum::{self, SpectrumKey, CASCADES, LOOP_PERIOD, N};
use bevy::math::{Vec2, Vec3};
use std::f32::consts::TAU;
use std::sync::Arc;

/// The wave data both sides read. Cheap to clone.
pub struct SpectrumData {
    pub key: SpectrumKey,
    pub h0: [Vec<[f32; 2]>; CASCADES],
    /// Counts up each time the spectrum is made again.
    pub generation: u32,
}

impl SpectrumData {
    pub fn new(key: SpectrumKey, generation: u32) -> Arc<Self> {
        Arc::new(Self {
            key,
            h0: std::array::from_fn(|c| spectrum::generate_h0(&key, c)),
            generation,
        })
    }
}

type C = [f32; 2];

fn cmul(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

fn cadd(a: C, b: C) -> C {
    [a[0] + b[0], a[1] + b[1]]
}

/// In-place unnormalised inverse FFT of one line (e^{+i}), radix 2.
fn ifft_line(v: &mut [C]) {
    let n = v.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = (i.reverse_bits() >> (usize::BITS - bits)) as usize;
        if j > i {
            v.swap(i, j);
        }
    }
    let mut half = 1;
    while half < n {
        let step = TAU / (2 * half) as f32;
        for start in (0..n).step_by(2 * half) {
            for j in 0..half {
                let a = (step * j as f32).sin_cos();
                let w = [a.1, a.0];
                let u = v[start + j];
                let t = cmul(v[start + j + half], w);
                v[start + j] = cadd(u, t);
                v[start + j + half] = [u[0] - t[0], u[1] - t[1]];
            }
        }
        half *= 2;
    }
}

fn ifft2(data: &mut [C], n: usize) {
    for row in data.chunks_exact_mut(n) {
        ifft_line(row);
    }
    let mut col = vec![[0.0; 2]; n];
    for x in 0..n {
        for y in 0..n {
            col[y] = data[y * n + x];
        }
        ifft_line(&mut col);
        for y in 0..n {
            data[y * n + x] = col[y];
        }
    }
}

struct CpuCascade {
    /// Grid size.
    n: usize,
    length: f32,
    /// (horizontal x, height, horizontal z) with choppiness applied, per grid point.
    field: Vec<[f32; 3]>,
}

/// CPU copy of the sea. Make it, call `update(t)` each frame, then ask for heights.
pub struct OceanCpu {
    data: Arc<SpectrumData>,
    cascades: Vec<CpuCascade>,
    choppiness: f32,
}

impl OceanCpu {
    /// `sizes` is the grid size per cascade that runs on the CPU, for example `[128, 64]`.
    pub fn new(data: Arc<SpectrumData>, sizes: &[usize], choppiness: f32) -> Self {
        let cascades = sizes
            .iter()
            .enumerate()
            .map(|(c, &n)| CpuCascade {
                n,
                length: data.key.lengths[c],
                field: vec![[0.0; 3]; n * n],
            })
            .collect();
        Self {
            data,
            cascades,
            choppiness,
        }
    }

    pub fn set_data(&mut self, data: Arc<SpectrumData>) {
        for (c, cas) in self.cascades.iter_mut().enumerate() {
            cas.length = data.key.lengths[c];
        }
        self.data = data;
    }

    pub fn set_choppiness(&mut self, choppiness: f32) {
        self.choppiness = choppiness;
    }

    pub fn generation(&self) -> u32 {
        self.data.generation
    }

    /// Run the sea to time `t` seconds.
    pub fn update(&mut self, t: f32) {
        let key = &self.data.key;
        let t = t.rem_euclid(LOOP_PERIOD);
        for (c, cas) in self.cascades.iter_mut().enumerate() {
            let n = cas.n;
            let half = (n / 2) as i32;
            let dk = TAU / cas.length;
            let h0 = &self.data.h0[c];
            let mut a = vec![[0.0f32; 2]; n * n]; // h + i Dx
            let mut b = vec![[0.0f32; 2]; n * n]; // Dz
            for y in 0..n {
                for x in 0..n {
                    let nx = if (x as i32) < half { x as i32 } else { x as i32 - n as i32 };
                    let ny = if (y as i32) < half { y as i32 } else { y as i32 - n as i32 };
                    if nx == -half || ny == -half {
                        continue;
                    }
                    // Same wave number in the full-size GPU grid.
                    let fx = nx.rem_euclid(N as i32) as usize;
                    let fy = ny.rem_euclid(N as i32) as usize;
                    let mx = (-nx).rem_euclid(N as i32) as usize;
                    let my = (-ny).rem_euclid(N as i32) as usize;
                    let hk = h0[fy * N + fx];
                    let hmk = h0[my * N + mx];
                    let kx = nx as f32 * dk;
                    let kz = ny as f32 * dk;
                    let k = (kx * kx + kz * kz).sqrt();
                    if k < 1e-5 {
                        continue;
                    }
                    let phase = spectrum::omega(k, key.depth) * t;
                    let (s, co) = phase.sin_cos();
                    // h~ = h0(k) e^{i w t} + conj(h0(-k)) e^{-i w t}
                    let h = [
                        hk[0] * co - hk[1] * s + hmk[0] * co - hmk[1] * s,
                        hk[0] * s + hk[1] * co - hmk[0] * s - hmk[1] * co,
                    ];
                    // D~x = i kx/k h~, D~z = i kz/k h~. Then pack h + i Dx.
                    let dx = [-h[1] * kx / k, h[0] * kx / k];
                    let dz = [-h[1] * kz / k, h[0] * kz / k];
                    a[y * n + x] = [h[0] - dx[1], h[1] + dx[0]];
                    b[y * n + x] = dz;
                }
            }
            ifft2(&mut a, n);
            ifft2(&mut b, n);
            let lam = self.choppiness;
            for i in 0..n * n {
                cas.field[i] = [lam * a[i][1], a[i][0], lam * b[i][0]];
            }
        }
    }

    /// (horizontal x, height, horizontal z) of the water point whose rest position is `p`.
    pub fn displacement_at_rest(&self, p: Vec2) -> Vec3 {
        let mut sum = Vec3::ZERO;
        for cas in &self.cascades {
            let n = cas.n;
            let u = p / cas.length * n as f32;
            let (fx, fz) = (u.x.floor(), u.y.floor());
            let (tx, tz) = (u.x - fx, u.y - fz);
            let ix = |i: f32| (i as i64).rem_euclid(n as i64) as usize;
            let (x0, x1, z0, z1) = (ix(fx), ix(fx + 1.0), ix(fz), ix(fz + 1.0));
            let g = |x: usize, z: usize| Vec3::from(cas.field[z * n + x]);
            let top = g(x0, z0).lerp(g(x1, z0), tx);
            let bottom = g(x0, z1).lerp(g(x1, z1), tx);
            sum += top.lerp(bottom, tz);
        }
        sum
    }

    /// Water surface height in world Y at (x, z), relative to sea level.
    /// Finds the rest position that the choppy motion carried to (x, z).
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        let target = Vec2::new(x, z);
        let mut p = target;
        for _ in 0..4 {
            let d = self.displacement_at_rest(p);
            p = target - Vec2::new(d.x, d.z);
        }
        self.displacement_at_rest(p).y
    }

    /// Surface normal at (x, z) from three height samples `eps` metres apart.
    pub fn normal_at(&self, x: f32, z: f32, eps: f32) -> Vec3 {
        let h = self.height_at(x, z);
        let hx = self.height_at(x + eps, z);
        let hz = self.height_at(x, z + eps);
        Vec3::new(-(hx - h) / eps, 1.0, -(hz - h) / eps).normalize()
    }
}
