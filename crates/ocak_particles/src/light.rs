//! Lights that follow a flame. The flicker comes from seeded noise over time, so the same seed
//! and clock always give the same light.

use bevy::{light::PointLight, pbr::StandardMaterial, prelude::*};

/// Put on an entity with a [`Transform`]. The plugin owns its [`PointLight`]: it sets the
/// intensity, colour and a tiny position wobble every frame, so walls and floor glow with the fire.
///
/// For the raytraced path (Solari reads emissive meshes, not point lights) add
/// [`FlameEmissive`] and point it at a small emissive proxy mesh.
#[derive(Component, Clone, Debug)]
#[require(Transform, PointLight)]
pub struct EmitterLight {
    /// Linear RGB at the hottest moment and at the dimmest moment.
    pub hot: [f32; 3],
    pub cool: [f32; 3],
    /// Mean output in lumens.
    pub intensity: f32,
    /// 0 is steady, 1 swings from nothing to double.
    pub flicker: f32,
    /// Roughly how many flickers a second.
    pub speed: f32,
    /// Distance the light slides around its offset, in metres.
    pub wobble: f32,
    pub offset: [f32; 3],
    pub range: f32,
    pub seed: u32,
    pub shadows: bool,
    /// Turns the light into a one-shot flash that fades with this time constant, in seconds.
    pub flash: Option<f32>,
    /// Clock reading when the light was first seen. Set by the plugin.
    pub born: f32,
    /// Where the entity stood when first seen. Wobble moves the light around this point.
    pub anchor: Option<Vec3>,
}

impl Default for EmitterLight {
    fn default() -> Self {
        Self {
            hot: [1., 0.52, 0.16],
            cool: [1., 0.24, 0.045],
            intensity: 90_000.,
            flicker: 0.45,
            speed: 7.,
            wobble: 0.05,
            offset: [0., 0.6, 0.],
            range: 14.,
            seed: 17,
            shadows: false,
            flash: None,
            born: f32::NAN,
            anchor: None,
        }
    }
}

/// What the light looks like at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightSample {
    pub lumens: f32,
    pub color: [f32; 3],
    pub offset: [f32; 3],
}

fn hash(seed: u32, i: i32) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x9e3779b9) ^ seed.wrapping_mul(0x85ebca6b);
    h = (h ^ (h >> 16)).wrapping_mul(0x7feb352d);
    h = (h ^ (h >> 15)).wrapping_mul(0x846ca68b);
    ((h ^ (h >> 16)) >> 8) as f32 / 16777216.
}

/// Smooth 1D value noise in 0..1.
pub fn noise1(seed: u32, x: f32) -> f32 {
    let i = x.floor();
    let f = x - i;
    let f = f * f * (3. - 2. * f);
    let a = hash(seed, i as i32);
    let b = hash(seed, i as i32 + 1);
    a + (b - a) * f
}

impl EmitterLight {
    /// Evaluate at `age` seconds since the light was born and `clock` seconds of scene time.
    pub fn sample(&self, age: f32, clock: f32) -> LightSample {
        let x = clock * self.speed;
        // A slow swell, a fast flicker and a rare gust together.
        let slow = noise1(self.seed, x * 0.35);
        let fast = noise1(self.seed ^ 0x51ed, x * 2.3);
        let gust = noise1(self.seed ^ 0xa5a5, x * 0.11);
        let n = 0.45 * slow + 0.4 * fast + 0.15 * gust;
        let swing = (n - 0.5) * 2. * 1.25;
        let mut lumens = self.intensity * (1. + self.flicker * swing).max(0.05);
        if let Some(decay) = self.flash {
            let k = age.max(0.) / decay.max(1e-3);
            // A sharp flash, then burning debris that glows on for a few more seconds.
            lumens *= 0.85 * (-k).exp() + 0.15 * (-k / 5.).exp();
        }
        let heat = (0.5 + swing * 0.5 * (0.4 + self.flicker)).clamp(0., 1.);
        let color = [0, 1, 2].map(|c| self.cool[c] + (self.hot[c] - self.cool[c]) * heat);
        let w = |salt: u32, k: f32| (noise1(self.seed ^ salt, x * k) - 0.5) * 2. * self.wobble;
        let offset = [
            self.offset[0] + w(0x11, 0.9),
            self.offset[1] + w(0x22, 1.3) * 0.7,
            self.offset[2] + w(0x33, 1.1),
        ];
        LightSample {
            lumens,
            color,
            offset,
        }
    }
}

/// Mirror the flame light into a material's emissive colour so a raytraced scene lights up too.
/// The proxy mesh should be a small sphere or card at the light's position.
#[derive(Component, Clone, Debug)]
pub struct FlameEmissive {
    pub material: Handle<StandardMaterial>,
    /// Emissive nits per 1000 lumens of the light.
    pub gain: f32,
}

pub(crate) fn drive_lights(
    time: Res<Time>,
    mut lights: Query<(
        &mut EmitterLight,
        &mut PointLight,
        &mut Transform,
        Option<&FlameEmissive>,
    )>,
    mut materials: Option<ResMut<Assets<StandardMaterial>>>,
) {
    let clock = time.elapsed_secs();
    for (mut spec, mut point, mut transform, emissive) in &mut lights {
        if spec.born.is_nan() {
            spec.born = clock;
        }
        let sample = spec.sample(clock - spec.born, clock);
        point.intensity = sample.lumens;
        point.color = Color::linear_rgb(sample.color[0], sample.color[1], sample.color[2]);
        point.range = spec.range;
        point.shadow_maps_enabled = spec.shadows;
        let anchor = *spec.anchor.get_or_insert(transform.translation);
        transform.translation = anchor + Vec3::from_array(sample.offset);
        if let Some(emissive) = emissive
            && let Some(materials) = materials.as_mut()
            && let Some(mut material) = materials.get_mut(&emissive.material)
        {
            let nits = sample.lumens / 1000. * emissive.gain;
            material.emissive = LinearRgba::rgb(
                sample.color[0] * nits,
                sample.color[1] * nits,
                sample.color[2] * nits,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_seed_same_flicker() {
        let a = EmitterLight::default();
        let b = EmitterLight::default();
        for i in 0..200 {
            let t = i as f32 / 60.;
            assert_eq!(a.sample(t, t), b.sample(t, t));
        }
    }

    #[test]
    fn different_seed_differs_and_flicker_moves() {
        let a = EmitterLight::default();
        let b = EmitterLight {
            seed: 99,
            ..Default::default()
        };
        let series = |l: &EmitterLight| -> Vec<f32> {
            (0..120)
                .map(|i| l.sample(0., i as f32 / 60.).lumens)
                .collect()
        };
        let (sa, sb) = (series(&a), series(&b));
        assert_ne!(sa, sb);
        let (lo, hi) = sa
            .iter()
            .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        assert!(hi > lo * 1.25, "flicker is flat: {lo}..{hi}");
        assert!(sa.iter().all(|v| *v > 0.));
    }

    #[test]
    fn steady_light_does_not_move() {
        let l = EmitterLight {
            flicker: 0.,
            wobble: 0.,
            ..Default::default()
        };
        let first = l.sample(0., 0.);
        assert!((0..50).all(|i| {
            let s = l.sample(0., i as f32 * 0.1);
            s.lumens == first.lumens && s.offset == first.offset
        }));
    }

    #[test]
    fn flash_fades() {
        let l = EmitterLight {
            flash: Some(0.3),
            flicker: 0.,
            ..Default::default()
        };
        assert!(l.sample(0., 0.).lumens > 2. * l.sample(0.6, 0.6).lumens);
        assert!(l.sample(1., 1.).lumens > 0.05 * l.sample(0., 0.).lumens);
    }
}
