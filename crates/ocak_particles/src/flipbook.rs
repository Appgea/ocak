//! Procedural flipbooks. They are generated on the CPU when the first pool needs them, so no
//! asset files ship with the crate and a given kind always makes the same bytes.
//!
//! Texel layout (RGBA8): R heat, G density, B and A motion vector toward the next frame.
//! The motion vector is stored as `0.5 + v / (2 * FLOW_RANGE)` in atlas-cell UV units, so the
//! shader can warp two neighbouring frames toward each other instead of cross-fading them.

use std::f32::consts::TAU;

/// Largest motion vector, as a fraction of one frame cell, the atlas can store.
pub const FLOW_RANGE: f32 = 0.08;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FlipbookKind {
    /// A rising tongue of flame that grows, flickers and thins out at the tip.
    Flame,
    /// A round, billowing fireball cloud that expands and cools.
    Blast,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flipbook {
    pub kind: FlipbookKind,
    /// The atlas holds `grid * grid` frames.
    pub grid: u32,
    /// Edge length in pixels of one frame.
    pub cell: u32,
    /// How far the motion vectors warp neighbouring frames, 0 is a plain cross-fade.
    pub motion: f32,
}

impl Flipbook {
    pub const fn flame() -> Self {
        Self {
            kind: FlipbookKind::Flame,
            grid: 4,
            cell: 128,
            motion: 1.,
        }
    }
    pub const fn blast() -> Self {
        Self {
            kind: FlipbookKind::Blast,
            grid: 4,
            cell: 128,
            motion: 1.,
        }
    }
    pub fn frames(&self) -> u32 {
        self.grid * self.grid
    }
    pub(crate) fn key(&self) -> (FlipbookKind, u32, u32) {
        (self.kind, self.grid, self.cell)
    }
}

fn hash3(x: i32, y: i32, z: i32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x8da6b343)
        ^ (y as u32).wrapping_mul(0xd8163841)
        ^ (z as u32).wrapping_mul(0xcb1ab31f);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
    ((h ^ (h >> 16)) >> 8) as f32 / 16777216.
}

fn smooth(t: f32) -> f32 {
    t * t * (3. - 2. * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    smooth(((x - a) / (b - a)).clamp(0., 1.))
}

pub(crate) fn value_noise(x: f32, y: f32, z: f32) -> f32 {
    let (xi, yi, zi) = (x.floor(), y.floor(), z.floor());
    let (fx, fy, fz) = (smooth(x - xi), smooth(y - yi), smooth(z - zi));
    let (xi, yi, zi) = (xi as i32, yi as i32, zi as i32);
    let c = |dx, dy, dz| hash3(xi + dx, yi + dy, zi + dz);
    let x00 = lerp(c(0, 0, 0), c(1, 0, 0), fx);
    let x10 = lerp(c(0, 1, 0), c(1, 1, 0), fx);
    let x01 = lerp(c(0, 0, 1), c(1, 0, 1), fx);
    let x11 = lerp(c(0, 1, 1), c(1, 1, 1), fx);
    lerp(lerp(x00, x10, fy), lerp(x01, x11, fy), fz)
}

fn fbm(x: f32, y: f32, z: f32) -> f32 {
    let mut sum = 0.;
    let mut amp = 0.5;
    let mut freq = 1.;
    for octave in 0..4 {
        sum += amp * value_noise(x * freq + octave as f32 * 7.3, y * freq, z * freq);
        amp *= 0.5;
        freq *= 2.03;
    }
    sum / 0.9375
}

/// Heat and density of one pixel. `x` runs -1..1 across the frame and `y` 0 (bottom) to 1 (top).
fn flame(x: f32, y: f32, t: f32) -> (f32, f32) {
    let grow = smoothstep(0., 0.45, t);
    let top = 0.5 + 0.46 * grow;
    let h = y / top;
    // Two layers of noise push the tongue sideways, more the higher it goes, and slide upward.
    let w1 = fbm(x * 1.5 + 1., y * 1.9 - t * 3.4, t * 1.1) - 0.5;
    let w2 = fbm(x * 3.3 - 5., y * 4.1 - t * 5.8, t * 2.3 + 3.) - 0.5;
    let sway = (w1 * 1.25 + w2 * 0.6) * (0.2 + h.min(1.2) * 0.95);
    let lean = 0.16 * (y * 3.1 + t * TAU).sin() * h.min(1.);
    let xw = x + sway + lean;
    let base = smoothstep(0., 0.1, y);
    let width = (0.66 * (1. - h).max(0.).powf(0.62) + 0.04) * base;
    let d = (width - xw.abs()) / 0.17;
    // Erosion tears the edge and the tip into licks.
    let erode = fbm(x * 3.1 + 9., y * 3.7 - t * 4.4, t * 1.9 + 8.);
    let rim = smoothstep(0., 1., d);
    let wisp = smoothstep(
        0.18 + 0.5 * h.min(1.),
        0.78 + 0.35 * h.min(1.),
        erode + 0.35 * rim,
    );
    let tip = 1. - smoothstep(0.82, 1.12, h);
    let life = 1. - smoothstep(0.66, 1., t);
    let density = (rim * wisp * tip * life * 1.15).clamp(0., 1.);
    let core = (d * 0.42).clamp(0., 1.) * (1.08 - 0.82 * h.min(1.)).max(0.) * (0.6 + 0.6 * erode);
    let heat = (core * (1.15 - 0.45 * t)).clamp(0., 1.) * density.sqrt();
    (heat, density)
}

/// A swelling cloud. `x` and `y` run -1..1 around its centre.
fn blast(x: f32, y: f32, t: f32) -> (f32, f32) {
    let r = (x * x + y * y).sqrt();
    let grow = 0.3 + 0.62 * (1. - (1. - t).powi(2));
    let n = fbm(x * 2.4 + 5. + t, y * 2.4 - t * 1.4, t * 1.1);
    let n2 = fbm(x * 5. - 2., y * 5. + 8. - t * 2., t * 2. + 3.);
    let d = (grow - r) / 0.34 + (n - 0.5) * 1.9 + (n2 - 0.5) * 0.7;
    let life = 1. - smoothstep(0.55, 1., t);
    let density = smoothstep(0., 0.7, d) * life;
    let heat = (smoothstep(0., 1.4, d) * (1. - t * 0.85) * (0.5 + 0.7 * n)).clamp(0., 1.)
        * (1. - smoothstep(0.3, 0.95, t));
    (heat, density.clamp(0., 1.))
}

/// Build the atlas. Returns pixels, width and height.
pub fn generate(book: &Flipbook) -> (Vec<u8>, u32, u32) {
    let cell = book.cell as usize;
    let frames = book.frames() as usize;
    let mut heat = vec![0f32; frames * cell * cell];
    let mut dens = vec![0f32; frames * cell * cell];
    for f in 0..frames {
        let t = f as f32 / (frames - 1).max(1) as f32;
        for py in 0..cell {
            for px in 0..cell {
                let u = (px as f32 + 0.5) / cell as f32;
                let v = (py as f32 + 0.5) / cell as f32;
                let (x, y) = match book.kind {
                    FlipbookKind::Flame => (u * 2. - 1., 1. - v),
                    FlipbookKind::Blast => (u * 2. - 1., 1. - v * 2.),
                };
                let (h, d) = match book.kind {
                    FlipbookKind::Flame => flame(x, y, t),
                    FlipbookKind::Blast => blast(x, y, t),
                };
                // Fade to nothing at the frame border so quads never show a hard edge.
                let border = smoothstep(0., 0.07, u.min(1. - u).min(v).min(1. - v));
                let i = f * cell * cell + py * cell + px;
                heat[i] = h * border;
                dens[i] = d * border;
            }
        }
    }
    let at = |buf: &[f32], f: usize, x: isize, y: isize| {
        let x = x.clamp(0, cell as isize - 1) as usize;
        let y = y.clamp(0, cell as isize - 1) as usize;
        buf[f * cell * cell + y * cell + x]
    };
    // Optical flow from each frame to the next, from density: v = -dt * grad / (|grad|^2 + eps).
    let mut flow = vec![[0f32; 2]; frames * cell * cell];
    let pixel = 1. / cell as f32;
    for f in 0..frames {
        let next = (f + 1).min(frames - 1);
        for py in 0..cell as isize {
            for px in 0..cell as isize {
                let avg = |x, y| 0.5 * (at(&dens, f, x, y) + at(&dens, next, x, y));
                let gx = (avg(px + 1, py) - avg(px - 1, py)) * 0.5 / pixel;
                let gy = (avg(px, py + 1) - avg(px, py - 1)) * 0.5 / pixel;
                let dt = at(&dens, next, px, py) - at(&dens, f, px, py);
                let k = -dt / (gx * gx + gy * gy + 0.08);
                flow[f * cell * cell + py as usize * cell + px as usize] = [gx * k, gy * k];
            }
        }
    }
    // Soften the flow so single noisy texels do not tear the picture.
    let mut soft = flow.clone();
    for f in 0..frames {
        for py in 0..cell as isize {
            for px in 0..cell as isize {
                let mut sum = [0f32; 2];
                for dy in -2..=2 {
                    for dx in -2..=2 {
                        let x = (px + dx).clamp(0, cell as isize - 1) as usize;
                        let y = (py + dy).clamp(0, cell as isize - 1) as usize;
                        let v = flow[f * cell * cell + y * cell + x];
                        sum[0] += v[0];
                        sum[1] += v[1];
                    }
                }
                soft[f * cell * cell + py as usize * cell + px as usize] =
                    [sum[0] / 25., sum[1] / 25.];
            }
        }
    }
    let grid = book.grid as usize;
    let width = grid * cell;
    let mut pixels = vec![0u8; width * width * 4];
    let byte = |v: f32| (v.clamp(0., 1.) * 255. + 0.5) as u8;
    for f in 0..frames {
        let (cx, cy) = (f % grid * cell, f / grid * cell);
        for py in 0..cell {
            for px in 0..cell {
                let i = f * cell * cell + py * cell + px;
                let o = ((cy + py) * width + cx + px) * 4;
                // Flow is in frame-cell UV units; clamp to the range the texel can hold.
                let v = soft[i].map(|c| (c * pixel).clamp(-FLOW_RANGE, FLOW_RANGE));
                pixels[o] = byte(heat[i]);
                pixels[o + 1] = byte(dens[i]);
                pixels[o + 2] = byte(0.5 + v[0] / (2. * FLOW_RANGE));
                pixels[o + 3] = byte(0.5 + v[1] / (2. * FLOW_RANGE));
            }
        }
    }
    (pixels, width as u32, width as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small(kind: FlipbookKind) -> Flipbook {
        Flipbook {
            kind,
            grid: 3,
            cell: 24,
            motion: 1.,
        }
    }

    #[test]
    fn same_kind_makes_same_bytes() {
        for kind in [FlipbookKind::Flame, FlipbookKind::Blast] {
            assert_eq!(generate(&small(kind)), generate(&small(kind)));
        }
    }

    #[test]
    fn frames_have_shape_and_change() {
        for kind in [FlipbookKind::Flame, FlipbookKind::Blast] {
            let book = small(kind);
            let (pixels, w, h) = generate(&book);
            assert_eq!((w, h), (72, 72));
            let density = |frame: u32| -> f32 {
                let (cx, cy) = ((frame % 3) * 24, (frame / 3) * 24);
                let mut sum = 0.;
                for y in 0..24 {
                    for x in 0..24 {
                        sum += pixels[(((cy + y) * w + cx + x) * 4 + 1) as usize] as f32;
                    }
                }
                sum / 255.
            };
            let (early, mid) = (density(1), density(4));
            assert!(mid > 5., "{kind:?} frame 4 is empty: {mid}");
            assert!((early - mid).abs() > 1., "{kind:?} frames do not change");
            // Corners must be empty so the quad edge never shows.
            assert_eq!(pixels[1], 0);
        }
    }

    #[test]
    fn flow_stays_in_range_and_is_not_all_zero() {
        let (pixels, ..) = generate(&small(FlipbookKind::Flame));
        let moving = pixels
            .chunks_exact(4)
            .filter(|p| p[2].abs_diff(128) > 3 || p[3].abs_diff(128) > 3)
            .count();
        assert!(moving > 40, "only {moving} texels move");
    }
}
