//! A material for human skin. See the [module docs](super).

use bevy_asset::{Asset, Handle};
use bevy_image::Image;
use bevy_math::Vec3;
use bevy_reflect::Reflect;
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{
        AsBindGroup, AsBindGroupShaderType, RenderPipelineDescriptor, ShaderType,
        SpecializedMeshPipelineError,
    },
    texture::GpuImage,
};
use bevy_shader::ShaderRef;
use bevy_mesh::MeshVertexBufferLayoutRef;

use crate::{
    ExtendedMaterial, MaterialExtension, MaterialExtensionKey, MaterialExtensionPipeline,
    StandardMaterial,
};
use bevy_material::OpaqueRendererMethod;

/// Skin. A [`StandardMaterial`] with an extension.
///
/// Use it together with [`SubsurfaceScattering`](super::SubsurfaceScattering) on the camera.
/// Without that component the skin still draws, but its alpha channel is marked and the
/// specular is not separated, so it looks wrong. Give the mesh a second UV set whose `x` holds
/// the thickness (see [`SkinExtension::thickness_scale`]) to get light through ears and nostrils,
/// and add `TransmittedShadowReceiver` to the entity so the light is shadowed correctly.
pub type SkinMaterial = ExtendedMaterial<StandardMaterial, SkinExtension>;

/// The skin-specific part of [`SkinMaterial`].
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
#[uniform(100, SkinUniform)]
pub struct SkinExtension {
    /// A grey map of how shiny each spot is. Bright is oily and smooth, dark is dry and rough.
    #[texture(101)]
    #[sampler(102)]
    pub specular_map: Option<Handle<Image>>,
    /// Specular at straight-on, as the `reflectance` of a [`StandardMaterial`]. Skin is about
    /// 0.028 at 0.42.
    pub reflectance: f32,
    /// Roughness where the specular map is dark.
    pub roughness_dark: f32,
    /// Roughness where the specular map is bright.
    pub roughness_bright: f32,
    /// How much light comes through thin parts. 0 turns it off.
    pub transmission_strength: f32,
    /// How fast each color is absorbed per metre of tissue. Red passes, blue does not, so light
    /// through an ear is red.
    pub transmission_sigma: Vec3,
    /// How many metres of thickness a second-UV `x` of 1.0 stands for.
    pub thickness_scale: f32,
    /// Extra depth, in metres, past the back of a part where the shadow is looked up. Raise it
    /// if thin parts show shadow acne, lower it if light leaks through thick ones.
    pub transmission_bias: f32,
    /// Blur the diffuse light of this material. Turn it off to compare with and without.
    pub subsurface_scattering: bool,
}

impl Default for SkinExtension {
    fn default() -> Self {
        Self {
            specular_map: None,
            reflectance: 0.42,
            roughness_dark: 0.62,
            roughness_bright: 0.34,
            transmission_strength: 0.7,
            transmission_sigma: Vec3::new(90.0, 520.0, 1100.0),
            thickness_scale: 0.05,
            transmission_bias: 0.002,
            subsurface_scattering: true,
        }
    }
}

/// The GPU form of [`SkinExtension`]. The shader has the same struct.
#[derive(Clone, Default, ShaderType)]
pub struct SkinUniform {
    transmission_sigma: Vec3,
    transmission_strength: f32,
    thickness_scale: f32,
    transmission_bias: f32,
    reflectance: f32,
    roughness_dark: f32,
    roughness_bright: f32,
    flags: u32,
}

const SKIN_FLAG_SPECULAR_MAP: u32 = 1;
const SKIN_FLAG_NO_BLUR: u32 = 2;

impl AsBindGroupShaderType<SkinUniform> for SkinExtension {
    fn as_bind_group_shader_type(&self, _images: &RenderAssets<GpuImage>) -> SkinUniform {
        let mut flags = 0;
        if self.specular_map.is_some() {
            flags |= SKIN_FLAG_SPECULAR_MAP;
        }
        if !self.subsurface_scattering {
            flags |= SKIN_FLAG_NO_BLUR;
        }
        SkinUniform {
            transmission_sigma: self.transmission_sigma,
            transmission_strength: self.transmission_strength,
            thickness_scale: self.thickness_scale,
            transmission_bias: self.transmission_bias,
            reflectance: self.reflectance,
            roughness_dark: self.roughness_dark,
            roughness_bright: self.roughness_bright,
            flags,
        }
    }
}

impl MaterialExtension for SkinExtension {
    fn fragment_shader() -> ShaderRef {
        "embedded://bevy_pbr/subsurface/skin.wesl".into()
    }

    fn specialize(
        _pipeline: &MaterialExtensionPipeline,
        descriptor: &mut RenderPipelineDescriptor,
        _layout: &MeshVertexBufferLayoutRef,
        _key: MaterialExtensionKey<Self>,
    ) -> Result<(), SpecializedMeshPipelineError> {
        if let Some(fragment) = descriptor.fragment.as_mut() {
            fragment.shader_defs.push("SKIN_SSS".into());
        }
        Ok(())
    }
}

/// A [`StandardMaterial`] set up for skin: forward rendered, with the transmission lobe on.
pub fn skin_base_material() -> StandardMaterial {
    StandardMaterial {
        opaque_render_method: OpaqueRendererMethod::Forward,
        // Any value above zero turns the transmission lobe on. The skin shader sets the real one.
        diffuse_transmission: 0.001,
        ..Default::default()
    }
}
