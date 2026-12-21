//! Screen-space subsurface scattering for skin: two separable blur passes.
//!
//! The skin material writes its lit color into the main target and marks the pixel with a
//! negative alpha: `alpha = -(specular + SPEC_EPS)`. Specular is stored as one grey number.
//!
//! Pass 1 (`horizontal`) blurs the diffuse part along x and writes it, with the linear depth in
//! alpha, to a scratch texture. Pass 2 (`vertical`) blurs that along y, adds the specular back
//! and writes the final pixel. Pixels that are not skin pass through untouched.
//!
//! Kernel: Jimenez, "Separable Subsurface Scattering" (2015). The weights come from the
//! Burley/Christensen normalized diffusion profile and are built on the CPU (`kernel.rs`).

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

// Taps on each side of the centre. Must match `KERNEL_TAPS` in `kernel.rs`.
const KERNEL_TAPS: u32 = 16u;
// Added to the stored specular so that a specular of zero still reads as negative alpha.
const SPEC_EPS: f32 = 0.0009765625;

struct SubsurfaceUniform {
    view_from_clip: mat4x4<f32>,
    // clip_from_view[0][0] and [1][1].
    proj_scale: vec2<f32>,
    viewport: vec2<f32>,
    is_orthographic: u32,
    // How much the tap offsets wobble per pixel (0 to 1). Trades banding for fine noise.
    jitter: f32,
    // Depth gap, in metres per metre of tap offset, that still counts as the same surface.
    depth_slope: f32,
    // Depth gap, in metres, that always counts as the same surface.
    depth_bias: f32,
    max_radius_px: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    // [0].xyz: weight of the centre tap. [i].xyz: weight of each of the two taps at distance
    // [i].w metres, for i in 1..=KERNEL_TAPS.
    kernel: array<vec4<f32>, 17>,
}

@group(0) @binding(0) var<uniform> sss: SubsurfaceUniform;
@group(0) @binding(1) var source: texture_2d<f32>;
@group(0) @binding(2) var depth_texture: texture_depth_2d;
@if(PASS_VERTICAL)
@group(0) @binding(3) var scratch: texture_2d<f32>;

// Distance in front of the camera, in metres.
fn linear_depth(ndc_depth: f32) -> f32 {
    // Works for perspective and orthographic: view_from_clip * (0, 0, depth, 1), then divide.
    let m = sss.view_from_clip;
    let view_z = (m[2][2] * ndc_depth + m[3][2]) / (m[2][3] * ndc_depth + m[3][3]);
    return -view_z;
}

// Pixels per metre on screen, along x and along y, for a surface at distance `z`.
fn pixels_per_metre(z: f32) -> vec2<f32> {
    var scale = sss.proj_scale * 0.5 * sss.viewport;
    if (sss.is_orthographic == 0u) {
        scale = scale / max(z, 0.0001);
    }
    return scale;
}

// Interleaved gradient noise, Jimenez 2014.
fn pixel_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// The diffuse part of a lit pixel. Alpha holds the specular.
fn diffuse_of(c: vec4<f32>) -> vec3<f32> {
    return max(c.rgb - vec3<f32>(-c.a - SPEC_EPS), vec3<f32>(0.0));
}

fn tap_offset(i: u32, jitter_scale: f32, ppm: f32) -> f32 {
    let metres = sss.kernel[i].w * jitter_scale;
    return min(metres * ppm, sss.max_radius_px);
}

// How much to trust a tap, from the depth gap to the centre. 1 is the same surface, 0 is not.
fn depth_trust(z_center: f32, z_tap: f32, offset_metres: f32) -> f32 {
    let tolerance = sss.depth_bias + sss.depth_slope * offset_metres;
    return 1.0 - saturate((abs(z_tap - z_center) - tolerance) / tolerance);
}

@fragment
fn horizontal(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let src = textureLoad(source, px, 0);
    let ndc_depth = textureLoad(depth_texture, px, 0);
    // Not skin: mark the scratch pixel as empty.
    if (src.a >= 0.0 || ndc_depth <= 0.0) {
        return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }

    let centre = diffuse_of(src);
    let z = linear_depth(ndc_depth);
    let ppm = pixels_per_metre(z);
    let jitter_scale = 1.0 + sss.jitter * (pixel_noise(in.position.xy) - 0.5);

    var sum = centre * sss.kernel[0].xyz;
    for (var i = 1u; i <= KERNEL_TAPS; i = i + 1u) {
        let metres = sss.kernel[i].w * jitter_scale;
        let o = max(round(tap_offset(i, jitter_scale, ppm.x)), 1.0);
        var pair = vec3<f32>(0.0);
        for (var side = 0u; side < 2u; side = side + 1u) {
            let sign = select(1, -1, side == 1u);
            let sp = px + vec2<i32>(sign * i32(o), 0);
            let s = textureLoad(source, sp, 0);
            let sd = textureLoad(depth_texture, sp, 0);
            var c = centre;
            if (s.a < 0.0 && sd > 0.0) {
                c = mix(centre, diffuse_of(s), depth_trust(z, linear_depth(sd), metres));
            }
            pair += c;
        }
        sum += pair * sss.kernel[i].xyz;
    }
    return vec4<f32>(sum, z);
}

@if(PASS_VERTICAL)
@fragment
fn vertical(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.position.xy);
    let src = textureLoad(source, px, 0);
    // Not skin: pass through.
    if (src.a >= 0.0) {
        return src;
    }

    let specular = vec3<f32>(-src.a - SPEC_EPS);
    let mid = textureLoad(scratch, px, 0);
    let centre = mid.rgb;
    let z = mid.a;
    let ppm = pixels_per_metre(z);
    let jitter_scale = 1.0 + sss.jitter * (pixel_noise(in.position.xy + vec2<f32>(37.0, 91.0)) - 0.5);

    var sum = centre * sss.kernel[0].xyz;
    for (var i = 1u; i <= KERNEL_TAPS; i = i + 1u) {
        let metres = sss.kernel[i].w * jitter_scale;
        let o = max(round(tap_offset(i, jitter_scale, ppm.y)), 1.0);
        var pair = vec3<f32>(0.0);
        for (var side = 0u; side < 2u; side = side + 1u) {
            let sign = select(1, -1, side == 1u);
            let sp = px + vec2<i32>(0, sign * i32(o));
            let s = textureLoad(scratch, sp, 0);
            var c = centre;
            if (s.a > 0.0) {
                c = mix(centre, s.rgb, depth_trust(z, s.a, metres));
            }
            pair += c;
        }
        sum += pair * sss.kernel[i].xyz;
    }
    return vec4<f32>(sum + specular, 1.0);
}
