//! Ready-made effects with builder-style overrides.
//!
//! ```ignore
//! Preset::Fire.effect().seed(3).scale(1.5).shadows(true).spawn(&mut commands, Transform::from_xyz(2., 0., 0.));
//! Preset::Explosion.effect().intensity(1.4).spawn(&mut commands, Transform::default());
//! ```
//! Every layer is a plain [`Emitter`], so `.layer("smoke", |e| e.rate *= 2.)` reaches any knob.

use crate::{stream_seed, Emitter, EmitterLight, Flipbook, ParticleEffect};
use bevy::prelude::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset {
    /// Flipbook flames, embers, shadowed smoke, heat haze and a flickering light.
    Fire,
    /// A rising, self-shadowed plume.
    Smoke,
    /// Bright sparks that bounce off the scene.
    Sparks,
    /// Drifting dust clouds and glinting motes.
    Dust,
    /// Fireball, flame tongues, debris sparks, a smoke column, shock haze and a light flash.
    Explosion,
    /// Falling streaks. Move the effect with the camera.
    Rain,
}

impl Preset {
    pub fn effect(self) -> Effect {
        let (layers, light) = match self {
            Preset::Fire => (fire(), Some(fire_light())),
            Preset::Smoke => (vec![layer("smoke", smoke(), 0)], None),
            Preset::Sparks => (vec![layer("sparks", sparks(), 0)], None),
            Preset::Dust => (dust(), None),
            Preset::Explosion => (explosion(), Some(explosion_light())),
            Preset::Rain => (vec![layer("rain", rain(), 0)], None),
        };
        Effect {
            layers,
            light,
            seed: 17,
        }
        .seed(17)
    }
}

#[derive(Clone, Debug)]
pub struct Layer {
    pub name: &'static str,
    pub emitter: Emitter,
    /// Particles released the moment the effect spawns.
    pub burst: u32,
}

fn layer(name: &'static str, emitter: Emitter, burst: u32) -> Layer {
    Layer {
        name,
        emitter,
        burst,
    }
}

/// A preset with overrides applied. Spawn it with [`Effect::spawn`] or [`Effect::spawn_in`].
#[derive(Clone, Debug)]
pub struct Effect {
    pub layers: Vec<Layer>,
    pub light: Option<EmitterLight>,
    seed: u32,
}

impl Effect {
    /// Every layer and the light draw independent streams from this seed, so the same seed repeats.
    pub fn seed(mut self, seed: u32) -> Self {
        self.seed = seed;
        for (i, layer) in self.layers.iter_mut().enumerate() {
            layer.emitter.seed = stream_seed(seed, i as u32);
        }
        if let Some(light) = &mut self.light {
            light.seed = stream_seed(seed, 1000);
        }
        self
    }

    /// Make everything `k` times bigger: sizes, speeds, gravity and light reach, with the same
    /// timing. Light power grows with k squared so the glow keeps its look.
    pub fn scale(mut self, k: f32) -> Self {
        let m = |v: [f32; 3]| v.map(|c| c * k);
        for l in &mut self.layers {
            let e = &mut l.emitter;
            e.origin = m(e.origin);
            e.extent = m(e.extent);
            e.velocity = m(e.velocity);
            e.spread = m(e.spread);
            e.gravity = m(e.gravity);
            e.radius = e.radius.map(|c| c * k);
            e.radial *= k;
            e.volume = e.volume.map(|(c, h)| (m(c), h * k));
        }
        if let Some(light) = &mut self.light {
            light.offset = m(light.offset);
            light.range *= k;
            light.intensity *= k * k;
            light.wobble *= k;
        }
        self
    }

    /// Brighter or dimmer: scales emissive colour and light power.
    pub fn intensity(mut self, k: f32) -> Self {
        for l in &mut self.layers {
            if l.emitter.emissive && l.emitter.distort <= 0. {
                for key in &mut l.emitter.color {
                    key[0] *= k;
                    key[1] *= k;
                    key[2] *= k;
                }
            }
        }
        if let Some(light) = &mut self.light {
            light.intensity *= k;
        }
        self
    }

    /// Emission rate multiplier. One-shot bursts scale too.
    pub fn rate(mut self, k: f64) -> Self {
        for l in &mut self.layers {
            l.emitter.rate *= k;
            l.burst = (l.burst as f64 * k).round() as u32;
        }
        self
    }

    /// Multiply the base colour of the layers (flames, smoke, sparks) by an RGB tint.
    pub fn tint(mut self, rgb: [f32; 3]) -> Self {
        for l in &mut self.layers {
            if l.emitter.distort > 0. {
                continue;
            }
            for key in &mut l.emitter.color {
                for c in 0..3 {
                    key[c] *= rgb[c];
                }
            }
        }
        self
    }

    /// Edit one layer by name, such as "flame", "embers", "smoke", "haze" or "sparks".
    pub fn layer(mut self, name: &str, edit: impl FnOnce(&mut Emitter)) -> Self {
        if let Some(l) = self.layers.iter_mut().find(|l| l.name == name) {
            edit(&mut l.emitter);
        }
        self
    }

    fn drop_layers(mut self, name: &str) -> Self {
        self.layers.retain(|l| l.name != name);
        self
    }

    /// Heat haze on or off.
    pub fn haze(self, on: bool) -> Self {
        if on {
            self
        } else {
            self.drop_layers("haze").drop_layers("shock")
        }
    }

    /// Smoke on or off.
    pub fn smoke(self, on: bool) -> Self {
        if on {
            self
        } else {
            self.drop_layers("smoke")
        }
    }

    /// Smoke self-shadowing on or off.
    pub fn self_shadow(mut self, on: bool) -> Self {
        for l in &mut self.layers {
            if l.name == "smoke" {
                l.emitter.shadow = if on { 1. } else { 0. };
            }
        }
        self
    }

    /// The flickering light on or off.
    pub fn light(mut self, on: bool) -> Self {
        if !on {
            self.light = None;
        }
        self
    }

    /// Let the effect's light cast shadow maps.
    pub fn shadows(mut self, on: bool) -> Self {
        if let Some(light) = &mut self.light {
            light.shadows = on;
        }
        self
    }

    /// Edit the light directly.
    pub fn edit_light(mut self, edit: impl FnOnce(&mut EmitterLight)) -> Self {
        if let Some(light) = &mut self.light {
            edit(light);
        }
        self
    }

    fn parts(self) -> (Vec<ParticleEffect>, Option<EmitterLight>) {
        let effects = self
            .layers
            .into_iter()
            .map(|l| ParticleEffect {
                emitter: l.emitter,
                burst_total: l.burst,
            })
            .collect();
        (effects, self.light)
    }

    /// Spawn under a new root entity that sits at `at`. Move or despawn the root to move or end it.
    pub fn spawn(self, commands: &mut Commands, at: Transform) -> Entity {
        let (effects, light) = self.parts();
        commands
            .spawn((at, Visibility::default()))
            .with_children(|root| {
                for effect in effects {
                    root.spawn(effect);
                }
                if let Some(light) = light {
                    root.spawn(light);
                }
            })
            .id()
    }

    /// Same as [`Effect::spawn`], straight into a world.
    pub fn spawn_in(self, world: &mut World, at: Transform) -> Entity {
        let (effects, light) = self.parts();
        world
            .spawn((at, Visibility::default()))
            .with_children(|root| {
                for effect in effects {
                    root.spawn(effect);
                }
                if let Some(light) = light {
                    root.spawn(light);
                }
            })
            .id()
    }
}

fn fire() -> Vec<Layer> {
    let flame = Emitter {
        capacity: 192u32.try_into().unwrap(),
        rate: 44.,
        origin: [0., 0.12, 0.],
        extent: [0.17, 0.02, 0.13],
        velocity: [0., 0.9, 0.],
        spread: [0.06, 0.1, 0.06],
        lifetime: [0.8, 1.2],
        drag: 0.4,
        turbulence: 0.3,
        bounce: 0.,
        radius: [0.66, 0.78, 0.66],
        color: [[1., 1., 1., 0.5], [1., 1., 1., 0.5], [1., 1., 1., 0.3]],
        emissive: true,
        flipbook: Some(Flipbook::flame()),
        ..default()
    };
    let embers = Emitter {
        capacity: 256u32.try_into().unwrap(),
        rate: 24.,
        origin: [0., 0.3, 0.],
        extent: [0.2, 0.04, 0.15],
        velocity: [0., 1.2, 0.],
        spread: [0.45, 0.4, 0.45],
        gravity: [0., 0.5, 0.],
        lifetime: [1.2, 2.8],
        turbulence: 1.7,
        bounce: 0.,
        radius: [0.012, 0.01, 0.004],
        stretch: 0.012,
        emissive: true,
        color: [
            [6., 2.4, 0.5, 1.],
            [3., 0.75, 0.1, 0.9],
            [0.8, 0.1, 0.01, 0.],
        ],
        ..default()
    };
    let smoke = Emitter {
        capacity: 768u32.try_into().unwrap(),
        rate: 80.,
        origin: [0., 0.85, 0.],
        extent: [0.15, 0.05, 0.12],
        velocity: [0., 1., 0.],
        spread: [0.2, 0.15, 0.2],
        lifetime: [2.6, 4.2],
        drag: 0.3,
        turbulence: 0.8,
        bounce: 0.,
        radius: [0.22, 0.5, 0.85],
        color: [
            [0.34, 0.31, 0.29, 0.3],
            [0.42, 0.4, 0.38, 0.36],
            [0.5, 0.5, 0.52, 0.],
        ],
        shadow: 1.,
        forward: 0.3,
        scatter: [1., 0.97, 0.93],
        ..default()
    };
    let haze = Emitter {
        capacity: 192u32.try_into().unwrap(),
        rate: 70.,
        origin: [0., 0.5, 0.],
        extent: [0.2, 0.05, 0.15],
        velocity: [0., 1.5, 0.],
        spread: [0.12, 0.25, 0.12],
        lifetime: [1.0, 1.9],
        drag: 0.12,
        turbulence: 0.5,
        bounce: 0.,
        radius: [0.3, 0.55, 0.85],
        color: [[1., 1., 1., 0.], [1., 1., 1., 1.], [1., 1., 1., 0.]],
        distort: 0.011,
        ..default()
    };
    vec![
        layer("flame", flame, 0),
        layer("embers", embers, 0),
        layer("smoke", smoke, 0),
        layer("haze", haze, 0),
    ]
}

fn fire_light() -> EmitterLight {
    EmitterLight {
        intensity: 280_000.,
        offset: [0., 0.6, 0.],
        ..default()
    }
}

fn smoke() -> Emitter {
    fire().remove(2).emitter
}

fn sparks() -> Emitter {
    Emitter {
        capacity: 2048u32.try_into().unwrap(),
        rate: 420.,
        origin: [0., 0.4, 0.],
        extent: [0.02; 3],
        velocity: [1.2, 3., 0.],
        spread: [2.6, 2.6, 2.4],
        lifetime: [1.25, 2.3],
        gravity: [0., -9.8, 0.],
        drag: 0.34,
        turbulence: 0.1,
        bounce: 0.6,
        radius: [0.013, 0.011, 0.006],
        stretch: 0.02,
        emissive: true,
        color: [
            [7., 4.7, 1.1, 1.],
            [4.2, 0.92, 0.057, 0.96],
            [0.88, 0.075, 0.004, 0.],
        ],
        ..default()
    }
}

fn dust() -> Vec<Layer> {
    let clouds = Emitter {
        capacity: 256u32.try_into().unwrap(),
        rate: 40.,
        origin: [0., 1.5, 0.],
        extent: [1.2, 0.8, 1.2],
        velocity: [0.035, -0.028, 0.015],
        spread: [0.05; 3],
        drag: 0.8,
        turbulence: 0.08,
        bounce: 0.,
        lifetime: [2.6, 4.],
        radius: [0.27, 0.48, 0.56],
        color: [
            [0.72, 0.58, 0.41, 0.],
            [0.78, 0.67, 0.51, 0.16],
            [0.75, 0.68, 0.59, 0.],
        ],
        shadow: 0.6,
        forward: 0.45,
        ..default()
    };
    let motes = Emitter {
        capacity: 1024u32.try_into().unwrap(),
        rate: 360.,
        origin: [0., 1.5, 0.],
        extent: [1.6, 1.2, 1.6],
        velocity: [0.04, -0.035, 0.],
        spread: [0.04; 3],
        turbulence: 0.11,
        bounce: 0.,
        radius: [0.012, 0.016, 0.009],
        color: [
            [1., 0.94, 0.79, 0.],
            [1., 0.94, 0.79, 0.9],
            [1., 0.94, 0.79, 0.],
        ],
        ..default()
    };
    vec![layer("clouds", clouds, 0), layer("motes", motes, 0)]
}

fn explosion() -> Vec<Layer> {
    let blast = Emitter {
        capacity: 64u32.try_into().unwrap(),
        rate: 0.,
        origin: [0., 0.9, 0.],
        extent: [0.25; 3],
        velocity: [0., 0.9, 0.],
        spread: [0.2; 3],
        lifetime: [0.7, 1.15],
        drag: 1.4,
        turbulence: 0.3,
        bounce: 0.,
        radial: 2.4,
        radius: [0.7, 1.3, 1.8],
        color: [[1., 1., 1., 0.95], [1., 1., 1., 0.8], [1., 1., 1., 0.35]],
        emissive: true,
        flipbook: Some(Flipbook::blast()),
        ..default()
    };
    let tongues = Emitter {
        capacity: 96u32.try_into().unwrap(),
        rate: 0.,
        origin: [0., 0.7, 0.],
        extent: [0.35, 0.15, 0.35],
        velocity: [0., 1.8, 0.],
        spread: [0.6, 0.8, 0.6],
        gravity: [0., 1.2, 0.],
        lifetime: [0.6, 1.1],
        drag: 1.1,
        turbulence: 0.6,
        bounce: 0.,
        radial: 3.2,
        radius: [0.65, 0.85, 0.7],
        color: [[1., 1., 1., 0.55], [1., 1., 1., 0.5], [1., 1., 1., 0.2]],
        emissive: true,
        flipbook: Some(Flipbook::flame()),
        ..default()
    };
    let debris = Emitter {
        capacity: 512u32.try_into().unwrap(),
        rate: 0.,
        origin: [0., 0.6, 0.],
        extent: [0.2; 3],
        velocity: [0., 2., 0.],
        spread: [0.5; 3],
        gravity: [0., -9.8, 0.],
        lifetime: [0.9, 2.2],
        drag: 0.35,
        turbulence: 0.05,
        bounce: 0.5,
        radial: 11.,
        radius: [0.016, 0.012, 0.006],
        stretch: 0.022,
        emissive: true,
        color: [
            [8., 5.2, 1.4, 1.],
            [4.5, 1., 0.07, 0.95],
            [0.9, 0.08, 0.005, 0.],
        ],
        ..default()
    };
    let column = Emitter {
        capacity: 160u32.try_into().unwrap(),
        rate: 0.,
        origin: [0., 0.8, 0.],
        extent: [0.4, 0.3, 0.4],
        velocity: [0., 3.2, 0.],
        spread: [0.7, 1.4, 0.7],
        lifetime: [3.5, 5.5],
        drag: 0.75,
        turbulence: 0.9,
        bounce: 0.,
        radial: 2.6,
        radius: [0.7, 1.3, 1.9],
        color: [
            [0.1, 0.09, 0.085, 0.42],
            [0.2, 0.19, 0.18, 0.4],
            [0.3, 0.3, 0.31, 0.],
        ],
        shadow: 1.,
        forward: 0.3,
        scatter: [1., 0.96, 0.9],
        ..default()
    };
    let shock = Emitter {
        capacity: 24u32.try_into().unwrap(),
        rate: 0.,
        origin: [0., 0.9, 0.],
        extent: [0.1; 3],
        velocity: [0.; 3],
        spread: [0.1; 3],
        lifetime: [0.5, 0.7],
        drag: 0.6,
        turbulence: 0.2,
        bounce: 0.,
        radial: 7.,
        radius: [0.9, 1.6, 2.2],
        color: [[1., 1., 1., 0.9], [1., 1., 1., 0.6], [1., 1., 1., 0.]],
        distort: 0.02,
        ..default()
    };
    vec![
        layer("blast", blast, 22),
        layer("flame", tongues, 40),
        layer("sparks", debris, 360),
        layer("smoke", column, 90),
        layer("shock", shock, 14),
    ]
}

fn explosion_light() -> EmitterLight {
    EmitterLight {
        hot: [1., 0.62, 0.22],
        cool: [1., 0.38, 0.08],
        intensity: 1_400_000.,
        flicker: 0.3,
        speed: 14.,
        wobble: 0.15,
        offset: [0., 1., 0.],
        range: 30.,
        flash: Some(0.55),
        ..default()
    }
}

fn rain() -> Emitter {
    Emitter {
        capacity: 16384u32.try_into().unwrap(),
        rate: 7000.,
        origin: [0., 9., 0.],
        extent: [9., 0.3, 9.],
        velocity: [0.7, -14., 0.2],
        spread: [0.15, 0.8, 0.15],
        lifetime: [0.6, 0.72],
        drag: 0.,
        turbulence: 0.,
        bounce: 0.,
        radius: [0.004, 0.004, 0.004],
        stretch: 0.045,
        emissive: true,
        color: [
            [0.5, 0.58, 0.7, 0.3],
            [0.5, 0.58, 0.7, 0.3],
            [0.5, 0.58, 0.7, 0.1],
        ],
        ..default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: [Preset; 6] = [
        Preset::Fire,
        Preset::Smoke,
        Preset::Sparks,
        Preset::Dust,
        Preset::Explosion,
        Preset::Rain,
    ];

    #[test]
    fn every_preset_has_layers_with_their_own_seeds() {
        for preset in ALL {
            let effect = preset.effect();
            assert!(!effect.layers.is_empty(), "{preset:?}");
            let seeds: std::collections::HashSet<_> =
                effect.layers.iter().map(|l| l.emitter.seed).collect();
            assert_eq!(seeds.len(), effect.layers.len(), "{preset:?}");
            for l in &effect.layers {
                let e = &l.emitter;
                assert!(e.lifetime[0] > 0. && e.lifetime[1] >= e.lifetime[0]);
                assert!(l.burst <= e.capacity.get(), "{preset:?} {}", l.name);
            }
        }
    }

    #[test]
    fn same_seed_repeats_and_other_seed_differs() {
        let seeds = |s| -> Vec<u32> {
            Preset::Fire
                .effect()
                .seed(s)
                .layers
                .iter()
                .map(|l| l.emitter.seed)
                .collect()
        };
        assert_eq!(seeds(5), seeds(5));
        assert_ne!(seeds(5), seeds(6));
    }

    #[test]
    fn scale_grows_sizes_and_light_power() {
        let base = Preset::Fire.effect();
        let big = Preset::Fire.effect().scale(2.);
        let smoke = |e: &Effect| {
            e.layers
                .iter()
                .find(|l| l.name == "smoke")
                .unwrap()
                .emitter
                .clone()
        };
        assert_eq!(smoke(&big).radius[1], smoke(&base).radius[1] * 2.);
        assert_eq!(smoke(&big).lifetime, smoke(&base).lifetime);
        assert_eq!(
            big.light.unwrap().intensity,
            base.light.unwrap().intensity * 4.
        );
    }

    #[test]
    fn switches_remove_parts() {
        let fire = Preset::Fire.effect().haze(false).smoke(false).light(false);
        assert!(fire
            .layers
            .iter()
            .all(|l| l.name != "haze" && l.name != "smoke"));
        assert!(fire.light.is_none());
        let on = Preset::Fire.effect().self_shadow(false);
        assert_eq!(
            on.layers
                .iter()
                .find(|l| l.name == "smoke")
                .unwrap()
                .emitter
                .shadow,
            0.
        );
    }

    #[test]
    fn layer_override_reaches_one_emitter() {
        let e = Preset::Fire.effect().layer("smoke", |e| e.rate = 1.);
        assert_eq!(
            e.layers
                .iter()
                .find(|l| l.name == "smoke")
                .unwrap()
                .emitter
                .rate,
            1.
        );
        assert_ne!(
            e.layers
                .iter()
                .find(|l| l.name == "flame")
                .unwrap()
                .emitter
                .rate,
            1.
        );
    }

    #[test]
    fn explosion_has_a_one_shot_flash() {
        let e = Preset::Explosion.effect();
        assert!(e.light.unwrap().flash.is_some());
        assert!(e.layers.iter().all(|l| l.emitter.rate == 0. && l.burst > 0));
    }
}
