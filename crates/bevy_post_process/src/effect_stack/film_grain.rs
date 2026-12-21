use bevy_camera::Camera;
use bevy_ecs::{
    component::Component,
    query::{QueryItem, With},
    reflect::ReflectComponent,
    system::lifetimeless::Read,
};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    extract_component::ExtractComponent, render_resource::ShaderType,
    sync_component::SyncComponent, RenderApp,
};

/// Adds photographic film grain, or sensor noise at a high ISO.
///
/// The noise is multiplicative, in stops, and applied before tonemapping. So it
/// reads like a real sensor: strongest in the mid tones, weak in clipped
/// highlights and in crushed blacks.
///
/// [`OcakCineCamera`](crate::cine::OcakCineCamera) drives `intensity` from the ISO and
/// updates `seed` every frame.
#[derive(Reflect, Component, Clone)]
#[reflect(Component, Default, Clone)]
pub struct FilmGrain {
    /// Standard deviation of the noise, in stops (powers of two) of exposure.
    ///
    /// `0.0` is off. About `0.05` is a faint 100 ISO look, `0.25` is a heavy 6400 ISO look.
    pub intensity: f32,
    /// Grain size in screen pixels. `1.0` is per pixel noise, `2.0` is coarser film grain.
    pub size: f32,
    /// Changes the noise pattern. Change it every frame so the grain moves.
    pub seed: f32,
}

impl Default for FilmGrain {
    fn default() -> Self {
        Self {
            intensity: 0.08,
            size: 1.0,
            seed: 0.0,
        }
    }
}

impl SyncComponent<RenderApp> for FilmGrain {
    type Target = Self;
}

impl ExtractComponent<RenderApp> for FilmGrain {
    type QueryData = Read<FilmGrain>;
    type QueryFilter = With<Camera>;
    type Out = Self;

    fn extract_component(grain: QueryItem<'_, '_, Self::QueryData>) -> Option<Self::Out> {
        // Skip the postprocessing phase entirely if the grain is invisible.
        if grain.intensity > 1e-4 {
            Some(grain.clone())
        } else {
            None
        }
    }
}

/// The on-GPU version of the [`FilmGrain`] settings.
#[derive(ShaderType, Default)]
pub struct FilmGrainUniform {
    pub(super) intensity: f32,
    pub(super) size: f32,
    pub(super) seed: f32,
    pub(super) unused: u32,
}
