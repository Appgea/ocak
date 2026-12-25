import bevy_render::{
    view::View,
    maths::powsafe,
};
import package::{
    fullscreen_vertex_shader::FullscreenVertexOutput,
    tonemapping::{tone_mapping, screen_space_dither},
};

@group(0) @binding(0) var<uniform> view: View;

@group(0) @binding(1) var hdr_texture: texture_2d<f32>;
@group(0) @binding(2) var hdr_sampler: sampler;
@group(0) @binding(3) var dt_lut_texture: texture_3d<f32>;
@group(0) @binding(4) var dt_lut_sampler: sampler;

@if(GLOW)
struct Glow {
    size: vec2<f32>,
    keep: f32,
    add: f32,
};

@if(GLOW) @group(1) @binding(0) var glow_texture: texture_2d<f32>;
@if(GLOW) @group(1) @binding(1) var glow_sampler: sampler;
@if(GLOW) @group(1) @binding(2) var<uniform> glow: Glow;

@if(GLOW)
/// The 3x3 tent of bloom.wesl between linear samples. It weighs 4x4 texels, so it takes as little as
/// four samples that lie between two texels each way.
fn sample_glow(uv: vec2<f32>) -> vec3<f32> {
    let position = uv * glow.size - 0.5;
    let t = fract(position);
    let texel = position - t;
    let low = (texel - 0.5 + (2.0 - t) / (3.0 - 2.0 * t)) / glow.size;
    let high = (texel + 1.5 + t / (1.0 + 2.0 * t)) / glow.size;
    let share = (1.0 + 2.0 * t) * 0.25;
    let a = textureSampleLevel(glow_texture, glow_sampler, low, 0.0).rgb;
    let b = textureSampleLevel(glow_texture, glow_sampler, vec2<f32>(high.x, low.y), 0.0).rgb;
    let c = textureSampleLevel(glow_texture, glow_sampler, vec2<f32>(low.x, high.y), 0.0).rgb;
    let d = textureSampleLevel(glow_texture, glow_sampler, high, 0.0).rgb;
    return mix(mix(a, b, share.x), mix(c, d, share.x), share.y);
}

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    var hdr_color = textureSample(hdr_texture, hdr_sampler, in.uv);

@if(GLOW)
    hdr_color = vec4<f32>(hdr_color.rgb * glow.keep + sample_glow(in.uv) * glow.add, hdr_color.a);

    var output_rgb = tone_mapping(hdr_color, view.color_grading).rgb;

@if(DEBAND_DITHER) {
    output_rgb = powsafe(output_rgb.rgb, 1.0 / 2.2);
    output_rgb = output_rgb + screen_space_dither(in.position.xy);
    // This conversion back to linear space is required because our output texture format is
    // SRGB; the GPU will assume our output is linear and will apply an SRGB conversion.
    output_rgb = powsafe(output_rgb.rgb, 2.2);
}

    return vec4<f32>(output_rgb, hdr_color.a);
}
