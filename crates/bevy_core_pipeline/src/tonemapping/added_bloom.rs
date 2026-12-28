use bevy_ecs::component::Component;
use bevy_math::Vec2;
use bevy_render::render_resource::{Sampler, ShaderType, TextureView};

/// How tonemapping adds the bloom to the picture of a view, before it changes the colors. It does so for the views in
/// [`JoinedViews::bloom`](crate::joined_passes::JoinedViews::bloom), which also need an [`AddedBloomTexture`].
///
/// The bloom could add itself in a pass of its own. That one reads and writes the whole picture once more.
#[derive(Component, ShaderType, Clone, Debug)]
pub struct AddedBloom {
    /// How much of the picture stays.
    pub picture: f32,
    /// How much of the bloom is added.
    pub bloom: f32,
    /// WebGL 2 wants 16 bytes.
    pub padding: Vec2,
}

/// The texture for [`AddedBloom`]. It is smaller than the picture.
#[derive(Component)]
pub struct AddedBloomTexture {
    pub view: TextureView,
    /// Filters between the pixels.
    pub sampler: Sampler,
}
