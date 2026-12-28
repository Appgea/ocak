import bevy_render::{
    view::View,
    maths::powsafe,
};
import package::{
    fullscreen_vertex_shader::FullscreenVertexOutput,
    tent::sample_tent,
    tonemapping::{tone_mapping, screen_space_dither},
};

@group(0) @binding(0) var<uniform> view: View;

@group(0) @binding(1) var hdr_texture: texture_2d<f32>;
@group(0) @binding(2) var hdr_sampler: sampler;
@group(0) @binding(3) var dt_lut_texture: texture_3d<f32>;
@group(0) @binding(4) var dt_lut_sampler: sampler;

@if(ADD_BLOOM)
struct AddedBloom {
    picture: f32,
    bloom: f32,
    padding: vec2<f32>,
}

@if(ADD_BLOOM)
@group(0) @binding(5) var bloom_texture: texture_2d<f32>;
@if(ADD_BLOOM)
@group(0) @binding(6) var bloom_sampler: sampler;
@if(ADD_BLOOM)
@group(0) @binding(7) var<uniform> added_bloom: AddedBloom;

@fragment
fn fragment(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    var hdr_color = textureSample(hdr_texture, hdr_sampler, in.uv);

@if(ADD_BLOOM) {
    let bloom = sample_tent(bloom_texture, bloom_sampler, in.uv);
    hdr_color = vec4<f32>(hdr_color.rgb * added_bloom.picture + bloom * added_bloom.bloom, hdr_color.a);
}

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
