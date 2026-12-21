//! Miscellaneous postprocessing effects, currently just chromatic aberration.

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import package::effect_stack::chromatic_aberration::chromatic_aberration;
import package::effect_stack::lens_distortion::lens_distortion;
import package::effect_stack::vignette::vignette;
import package::effect_stack::film_grain::film_grain;

@fragment
fn fragment_main(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let distorted_uv = lens_distortion(in.uv);
    let color = chromatic_aberration(distorted_uv);
    let vignetted = vignette(in.uv, color);
    return vec4(film_grain(in.position.xy, vignetted), 1.0);
}
