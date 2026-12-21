//! The blur kernel for screen-space subsurface scattering.
//!
//! The kernel is a line spread function of the Burley/Christensen normalized diffusion profile
//! (Christensen and Burley 2015, "Approximate Reflectance Profiles for Efficient Subsurface
//! Scattering"). Applied along x and then along y it is the separable kernel of Jimenez et al.
//! 2015, "Separable Subsurface Scattering".
//!
//! The 2D profile is
//!
//! ```text
//! R(r) = (exp(-r / d) + exp(-r / 3d)) / (8 pi d r)
//! ```
//!
//! and its line spread function (the profile integrated along one axis) has a closed form with
//! the modified Bessel function K0:
//!
//! ```text
//! M(x) = (K0(|x| / d) + K0(|x| / 3d)) / (4 pi d)
//! ```
//!
//! `d` is the scatter distance of one color channel, so red, green and blue each get their own
//! width. All three share the same tap offsets, so the shader only needs one set of offsets.

use bevy_math::Vec3;

/// Taps on each side of the centre. The shader has the same constant.
pub const KERNEL_TAPS: usize = 16;

/// Modified Bessel function of the second kind, order 0. Abramowitz and Stegun 9.8.5 and 9.8.6.
pub fn bessel_k0(x: f64) -> f64 {
    let x = x.max(1.0e-12);
    if x <= 2.0 {
        let t = x * x / 4.0;
        let i0 = {
            let u = (x / 3.75) * (x / 3.75);
            1.0 + u
                * (3.5156229
                    + u * (3.0899424
                        + u * (1.2067492 + u * (0.2659732 + u * (0.0360768 + u * 0.0045813)))))
        };
        -(x / 2.0).ln() * i0
            + (-0.57721566
                + t * (0.42278420
                    + t * (0.23069756
                        + t * (0.03488590 + t * (0.00262698 + t * (0.00010750 + t * 0.0000074))))))
    } else {
        let u = 2.0 / x;
        (-x).exp() / x.sqrt()
            * (1.25331414
                + u * (-0.07832358
                    + u * (0.02189568
                        + u * (-0.01062446 + u * (0.00587872 + u * (-0.00251540 + u * 0.00053208))))))
    }
}

/// The line spread function of the normalized diffusion profile with scatter distance `d`.
fn line_spread(x: f64, d: f64) -> f64 {
    let x = x.abs();
    (bessel_k0(x / d) + bessel_k0(x / (3.0 * d))) / (4.0 * core::f64::consts::PI * d)
}

/// Integral of the line spread function over `[a, b]`, by the midpoint rule.
fn integrate(a: f64, b: f64, d: f64) -> f64 {
    const STEPS: usize = 192;
    let h = (b - a) / STEPS as f64;
    (0..STEPS)
        .map(|i| line_spread(a + (i as f64 + 0.5) * h, d))
        .sum::<f64>()
        * h
}

/// The blur kernel in the layout the shader reads. Entry 0 is the centre weight. Entry `i` holds
/// the weight of each of the two taps at distance `w` metres, red green and blue in `xyz`.
///
/// `scatter_distance` is `d` in metres for red, green and blue. `range` is how many red scatter
/// distances the outermost tap reaches. `strength` blends from no blur (0) to the full profile (1).
pub fn build_kernel(scatter_distance: Vec3, range: f32, strength: f32) -> [[f32; 4]; KERNEL_TAPS + 1] {
    let d = [
        scatter_distance.x.max(1.0e-5) as f64,
        scatter_distance.y.max(1.0e-5) as f64,
        scatter_distance.z.max(1.0e-5) as f64,
    ];
    let reach = d[0].max(d[1]).max(d[2]) * range.max(0.5) as f64;

    // Tap offsets, packed toward the centre where the profile is steepest.
    let offsets: Vec<f64> = (0..=KERNEL_TAPS)
        .map(|i| {
            let t = i as f64 / KERNEL_TAPS as f64;
            reach * t * t
        })
        .collect();

    // Each tap owns the stretch halfway to its neighbours. The last tap owns the rest of the reach.
    let lower = |i: usize| -> f64 {
        if i == 1 {
            0.5 * offsets[1]
        } else {
            0.5 * (offsets[i - 1] + offsets[i])
        }
    };
    let upper = |i: usize| -> f64 {
        if i == KERNEL_TAPS {
            offsets[i]
        } else {
            0.5 * (offsets[i] + offsets[i + 1])
        }
    };

    let mut weights = [[0.0f64; 3]; KERNEL_TAPS + 1];
    for (c, d) in d.iter().enumerate() {
        // Centre: from -half the first gap to +half the first gap.
        weights[0][c] = 2.0 * integrate(0.0, 0.5 * offsets[1], *d);
        for i in 1..=KERNEL_TAPS {
            weights[i][c] = integrate(lower(i), upper(i), *d);
        }
        // Normalize so the whole kernel (centre once, every tap twice) sums to one.
        let total: f64 = weights[0][c] + 2.0 * (1..=KERNEL_TAPS).map(|i| weights[i][c]).sum::<f64>();
        for row in weights.iter_mut() {
            row[c] /= total;
        }
    }

    let strength = strength.clamp(0.0, 1.0) as f64;
    let mut out = [[0.0f32; 4]; KERNEL_TAPS + 1];
    for i in 0..=KERNEL_TAPS {
        for c in 0..3 {
            out[i][c] = if i == 0 {
                (1.0 - strength + strength * weights[0][c]) as f32
            } else {
                (strength * weights[i][c]) as f32
            };
        }
        out[i][3] = offsets[i] as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_k0_matches_known_values() {
        // K0(1) = 0.42102443824, K0(2) = 0.11389387274, K0(5) = 0.00369109833
        assert!((bessel_k0(1.0) - 0.421_024_44).abs() < 1.0e-4);
        assert!((bessel_k0(2.0) - 0.113_893_87).abs() < 1.0e-4);
        assert!((bessel_k0(5.0) - 0.003_691_098).abs() < 1.0e-5);
    }

    #[test]
    fn kernel_keeps_all_the_light() {
        let kernel = build_kernel(Vec3::new(0.004, 0.0013, 0.0007), 6.0, 1.0);
        for c in 0..3 {
            let total: f32 = kernel[0][c] + 2.0 * (1..=KERNEL_TAPS).map(|i| kernel[i][c]).sum::<f32>();
            assert!((total - 1.0).abs() < 1.0e-4, "channel {c} sums to {total}");
        }
    }

    #[test]
    fn red_spreads_wider_than_blue() {
        let kernel = build_kernel(Vec3::new(0.004, 0.0013, 0.0007), 6.0, 1.0);
        // Blue keeps more of its light at the centre than red does.
        assert!(kernel[0][2] > kernel[0][0]);
    }

    #[test]
    fn zero_strength_is_no_blur() {
        let kernel = build_kernel(Vec3::new(0.004, 0.0013, 0.0007), 6.0, 0.0);
        assert_eq!(kernel[0][..3], [1.0, 1.0, 1.0]);
        assert!(kernel[5][..3].iter().all(|w| *w == 0.0));
    }
}
