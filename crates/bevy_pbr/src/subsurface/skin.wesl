//! The fragment shader of `SkinMaterial`.
//!
//! It lights the surface with the normal PBR code, then marks the pixel for the subsurface
//! blur: alpha is `-(specular + SPEC_EPS)`. See `subsurface.wesl`.
//!
//! Skin differs from `StandardMaterial` in three ways:
//! - Two specular lobes instead of one (in `pbr_lighting.wesl`, under `SKIN_SSS`).
//! - Light that passes through thin parts, such as ears, with a red tint. How thin a part is
//!   comes from the mesh: `uv_b.x` holds the thickness, in units of `thickness_scale`.
//! - The specular is kept apart from the diffuse, so the blur can leave it alone.

import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_lighting as lighting,
    forward_io::{VertexOutput, FragmentOutput},
};

struct SkinParams {
    // Absorption per metre of tissue for red, green and blue.
    transmission_sigma: vec3<f32>,
    // How much light comes through thin parts. 0 turns it off.
    transmission_strength: f32,
    // Metres of thickness that a `uv_b.x` of 1.0 stands for.
    thickness_scale: f32,
    // Extra depth, in metres, past the back of the part where the shadow is looked up.
    transmission_bias: f32,
    reflectance: f32,
    // Roughness where the specular map is dark and where it is bright.
    roughness_dark: f32,
    roughness_bright: f32,
    flags: u32,
}

const SKIN_FLAG_SPECULAR_MAP: u32 = 1u;
const SKIN_FLAG_NO_BLUR: u32 = 2u;
// Same as `SPEC_EPS` in `subsurface.wesl`.
const SPEC_EPS: f32 = 0.0009765625;

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> skin: SkinParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var skin_specular_map: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var skin_specular_sampler: sampler;

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);

    // The specular map says how shiny each spot is: bright is oily and smooth.
    var shine = 1.0;
    if ((skin.flags & SKIN_FLAG_SPECULAR_MAP) != 0u) {
        shine = textureSample(skin_specular_map, skin_specular_sampler, in.uv).r;
    }
    pbr_input.material.perceptual_roughness = mix(skin.roughness_dark, skin.roughness_bright, shine);
    pbr_input.material.reflectance = vec3<f32>(skin.reflectance);

    // Thin parts pass light. Thickness is in `uv_b.x` when the mesh has a second UV set.
    pbr_input.material.diffuse_transmission = 0.0;
    lighting::skin_transmission_tint = vec3<f32>(0.0);
@if(VERTEX_UVS_B) {
    let thickness = in.uv_b.x * skin.thickness_scale;
    pbr_input.material.thickness = thickness + skin.transmission_bias;
    pbr_input.material.diffuse_transmission = skin.transmission_strength;
    lighting::skin_transmission_tint = exp(-thickness * skin.transmission_sigma);
}

    var out: FragmentOutput;
    var color = apply_pbr_lighting(pbr_input);
    color.a = 1.0;
    color = main_pass_post_lighting_processing(pbr_input, color);

    // The specular, as one grey number. It cannot be more than what was lit.
    let specular = lighting::skin_specular_out;
    let specular_luma = dot(specular, vec3<f32>(0.2126, 0.7152, 0.0722));
    let lit_luma = dot(max(color.rgb, vec3<f32>(0.0)), vec3<f32>(0.2126, 0.7152, 0.0722));
    out.color = vec4<f32>(color.rgb, -(min(specular_luma, lit_luma) + SPEC_EPS));
    // Not marked: the blur skips this pixel. Same lighting, so it makes a fair comparison.
    if ((skin.flags & SKIN_FLAG_NO_BLUR) != 0u) {
        out.color.a = 1.0;
    }
    return out;
}
