//! Performs depth of field postprocessing, with both Gaussian and bokeh kernels.
//!
//! Gaussian blur is performed as a separable convolution: first blurring in the
//! X direction, and then in the Y direction. This is asymptotically more
//! efficient than performing a 2D convolution.
//!
//! The Bokeh blur uses a similar, but more complex, separable convolution
//! technique. The algorithm is described in Colin Barré-Brisebois, "Hexagonal
//! Bokeh Blur Revisited" [1]. It's motivated by the observation that we can use
//! separable convolutions not only to produce boxes but to produce
//! parallelograms. Thus, by performing three separable convolutions in sequence,
//! we can produce a hexagonal shape. The first and second convolutions are done
//! simultaneously using multiple render targets to cut the total number of
//! passes down to two.
//!
//! [1]: https://colinbarrebrisebois.com/2017/04/18/hexagonal-bokeh-blur-revisited-part-2-improved-2-pass-version/

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::view_transformations::depth_ndc_to_view_z;
import package::gaussian_blur::gaussian_blur;
import bevy_render::view::View;

/// Parameters that control the depth of field effect. See
/// `bevy_core_pipeline::dof::DepthOfFieldUniforms` for information on what these
/// parameters mean.
struct DepthOfFieldParams {
    /// The distance in meters to the location in focus.
    focal_distance: f32,

    /// The [focal length]. Physically speaking, this represents "the distance
    /// from the center of the lens to the principal foci of the lens". The
    /// default value, 50 mm, is considered representative of human eyesight.
    /// Real-world lenses range from anywhere from 5 mm for "fisheye" lenses to
    /// 2000 mm for "super-telephoto" lenses designed for very distant objects.
    ///
    /// The higher the value, the more blurry objects not in focus will be.
    ///
    /// [focal length]: https://en.wikipedia.org/wiki/Focal_length
    focal_length: f32,

    /// The premultiplied factor that we scale the circle of confusion by.
    ///
    /// This is calculated as `focal_length² / (sensor_height * aperture_f_stops)`.
    coc_scale_factor: f32,

    /// The maximum diameter, in pixels, that we allow a circle of confusion to be.
    ///
    /// A circle of confusion essentially describes the size of a blur.
    ///
    /// This value is nonphysical but is useful for avoiding pathologically-slow
    /// behavior.
    max_circle_of_confusion_diameter: f32,

    /// The depth value that we clamp distant objects to. See the comment in
    /// [`DepthOfField`] for more information.
    max_depth: f32,

    /// Aperture blade count (polygon mode). Below 3 is a circle.
    blade_count: u32,
    /// Aperture polygon rotation in radians (polygon mode).
    blade_rotation: f32,
    /// Anamorphic squeeze, 1.0 is round (polygon mode).
    anamorphic_squeeze: f32,
    /// Cat's-eye strength, 0.0 is off (polygon mode).
    cats_eye: f32,

    /// Padding.
    pad_a: u32,
    /// Padding.
    pad_b: u32,
    /// Padding.
    pad_c: u32,
}

/// The first bokeh pass outputs to two render targets. We declare them here.
struct DualOutput {
    /// The vertical output.
    @location(0) output_0: vec4<f32>,
    /// The diagonal output.
    @location(1) output_1: vec4<f32>,
}

// @group(0) @binding(0) is `mesh_view_bindings::view`.

/// The depth texture for the main view.
@if(MULTISAMPLED)
@group(0) @binding(1) var depth_texture: texture_depth_multisampled_2d;
@else   // MULTISAMPLED
@group(0) @binding(1) var depth_texture: texture_depth_2d;

/// The main color texture.
@group(0) @binding(2) var color_texture_a: texture_2d<f32>;

/// The auxiliary color texture that we're sampling from. This is only used as
/// part of the second bokeh pass.
@if(DUAL_INPUT)
@group(0) @binding(3) var color_texture_b: texture_2d<f32>;

// The global uniforms, representing data backed by buffers shared among all
// views in the scene.

/// The parameters that control the depth of field effect.
@group(1) @binding(0) var<uniform> dof_params: DepthOfFieldParams;

/// The sampler that's used to fetch texels from the source color buffer.
@group(1) @binding(1) var color_texture_sampler: sampler;

/// used to ensure `depth * (focus - f)` is always a positive number,
const EPSILON: f32 = 1.19209290e-07;
/// cos(-30°), used for the bokeh blur.
const COS_NEG_FRAC_PI_6: f32 = 0.8660254037844387;
/// sin(-30°), used for the bokeh blur.
const SIN_NEG_FRAC_PI_6: f32 = -0.5;
/// cos(-150°), used for the bokeh blur.
const COS_NEG_FRAC_PI_5_6: f32 = -0.8660254037844387;
/// sin(-150°), used for the bokeh blur.
const SIN_NEG_FRAC_PI_5_6: f32 = -0.5;

/// Calculates and returns the diameter (not the radius) of the [circle of
/// confusion].
///
/// [circle of confusion]: https://en.wikipedia.org/wiki/Circle_of_confusion
fn calculate_circle_of_confusion(in_frag_coord: vec4<f32>) -> f32 {
    return circle_of_confusion_at(vec2<i32>(floor(in_frag_coord.xy)));
}

/// The same as `calculate_circle_of_confusion`, for an integer pixel coordinate.
fn circle_of_confusion_at(frag_coord: vec2<i32>) -> f32 {
    // Unpack the depth of field parameters.
    let focus = dof_params.focal_distance;
    let f = dof_params.focal_length;
    let scale = dof_params.coc_scale_factor;
    let max_coc_diameter = dof_params.max_circle_of_confusion_diameter;

    // Sample the depth.
    let raw_depth = textureLoad(depth_texture, frag_coord, 0);
    let depth = min(-depth_ndc_to_view_z(raw_depth), dof_params.max_depth);

    // Calculate the circle of confusion.
    //
    // This is just the formula from Wikipedia [1].
    //
    // [1]: https://en.wikipedia.org/wiki/Circle_of_confusion#Determining_a_circle_of_confusion_diameter_from_the_object_field
    let candidate_coc = scale * abs(depth - focus) / (depth * max(focus - f, EPSILON));

    let framebuffer_size = vec2<f32>(textureDimensions(color_texture_a));
    return clamp(candidate_coc * framebuffer_size.y, 0.0, max_coc_diameter);
}

/// Performs a box blur in a single direction, sampling `color_texture_a`.
///
/// * `frag_coord` is the screen-space pixel coordinate of the fragment (i.e. the
///   `position` input to the fragment).
///
/// * `coc` is the diameter (not the radius) of the circle of confusion for this
///   fragment.
///
/// * `frag_offset` is the vector, in screen-space units, from one sample to the
///   next. This need not be horizontal or vertical.
fn box_blur_a(frag_coord: vec4<f32>, coc: f32, frag_offset: vec2<f32>) -> vec4<f32> {
    let support = i32(round(coc * 0.5));
    let uv = frag_coord.xy / vec2<f32>(textureDimensions(color_texture_a));
    let offset = frag_offset / vec2<f32>(textureDimensions(color_texture_a));

    // Accumulate samples in a single direction.
    var sum = vec3(0.0);
    for (var i = 0; i <= support; i += 1) {
        sum += textureSampleLevel(
            color_texture_a, color_texture_sampler, uv + offset * f32(i), 0.0).rgb;
    }

    return vec4(sum / vec3(1.0 + f32(support)), 1.0);
}

/// Performs a box blur in a single direction, sampling `color_texture_b`.
///
/// * `frag_coord` is the screen-space pixel coordinate of the fragment (i.e. the
///   `position` input to the fragment).
///
/// * `coc` is the diameter (not the radius) of the circle of confusion for this
///   fragment.
///
/// * `frag_offset` is the vector, in screen-space units, from one sample to the
///   next. This need not be horizontal or vertical.
@if(DUAL_INPUT)
fn box_blur_b(frag_coord: vec4<f32>, coc: f32, frag_offset: vec2<f32>) -> vec4<f32> {
    let support = i32(round(coc * 0.5));
    let uv = frag_coord.xy / vec2<f32>(textureDimensions(color_texture_b));
    let offset = frag_offset / vec2<f32>(textureDimensions(color_texture_b));

    // Accumulate samples in a single direction.
    var sum = vec3(0.0);
    for (var i = 0; i <= support; i += 1) {
        sum += textureSampleLevel(
            color_texture_b, color_texture_sampler, uv + offset * f32(i), 0.0).rgb;
    }

    return vec4(sum / vec3(1.0 + f32(support)), 1.0);
}

/// Calculates the horizontal component of the separable Gaussian blur.
@fragment
fn gaussian_horizontal(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let coc = calculate_circle_of_confusion(in.position);
    return gaussian_blur(color_texture_a, color_texture_sampler, in.position, coc, vec2(1.0, 0.0));
}

/// Calculates the vertical component of the separable Gaussian blur.
@fragment
fn gaussian_vertical(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let coc = calculate_circle_of_confusion(in.position);
    return gaussian_blur(color_texture_a, color_texture_sampler, in.position, coc, vec2(0.0, 1.0));
}

/// Calculates the vertical and first diagonal components of the separable
/// hexagonal bokeh blur.
///
///         ╱
///        ╱
///       •
///       │
///       │
@fragment
fn bokeh_pass_a(in: FullscreenVertexOutput) -> DualOutput {
    let coc = calculate_circle_of_confusion(in.position);
    let vertical = box_blur_a(in.position, coc, vec2(0.0, 1.0));
    let diagonal = box_blur_a(in.position, coc, vec2(COS_NEG_FRAC_PI_6, SIN_NEG_FRAC_PI_6));

    // Note that the diagonal part is pre-mixed with the vertical component.
    var output: DualOutput;
    output.output_0 = vertical;
    output.output_1 = mix(vertical, diagonal, 0.5);
    return output;
}

/// Calculates the second diagonal components of the separable hexagonal bokeh
/// blur.
///
///     ╲   ╱
///      ╲ ╱
///       •
@if(DUAL_INPUT)
@fragment
fn bokeh_pass_b(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let coc = calculate_circle_of_confusion(in.position);
    let output_0 = box_blur_a(in.position, coc, vec2(COS_NEG_FRAC_PI_6, SIN_NEG_FRAC_PI_6));
    let output_1 = box_blur_b(in.position, coc, vec2(COS_NEG_FRAC_PI_5_6, SIN_NEG_FRAC_PI_5_6));
    return mix(output_0, output_1, 0.5);
}

// ---------------------------------------------------------------------------
// Polygon gather: a real aperture shape.
// ---------------------------------------------------------------------------

const TAU: f32 = 6.283185307179586;
const GOLDEN_ANGLE: f32 = 2.399963229728653;
const MAX_POLYGON_TAPS: u32 = 192u;

/// Distance from the center to the edge of a regular polygon with unit
/// circumradius, in the direction `theta`.
fn polygon_edge_radius(theta: f32, blades: f32, rotation: f32) -> f32 {
    let sector = TAU / blades;
    let a = theta - rotation;
    let local = a - sector * floor(a / sector) - 0.5 * sector;
    return cos(0.5 * sector) / cos(local);
}

/// 1.0 when `k` is inside the aperture shape, else 0.0.
fn inside_aperture(k: vec2<f32>) -> f32 {
    let blades = f32(dof_params.blade_count);
    let len = length(k);
    if (blades < 3.0) {
        return select(0.0, 1.0, len <= 1.0);
    }
    let edge = polygon_edge_radius(atan2(k.y, k.x), blades, dof_params.blade_rotation);
    return select(0.0, 1.0, len <= edge);
}

/// A cheap per pixel random number in [0, 1).
fn interleaved_gradient_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

/// Gathers color from around the pixel through an aperture shaped kernel.
///
/// Each tap is weighted by whether its own circle of confusion reaches the
/// pixel. That keeps sharp edges sharp and stops a sharp subject from
/// smearing into the blurred background.
@fragment
fn polygon_gather(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let size = vec2<f32>(textureDimensions(color_texture_a));
    let uv0 = in.position.xy / size;
    let center = textureSampleLevel(color_texture_a, color_texture_sampler, uv0, 0.0);

    let coc = calculate_circle_of_confusion(in.position);
    let radius = coc * 0.5;
    if (radius < 0.75) {
        return vec4(center.rgb, 1.0);
    }

    let blades = f32(dof_params.blade_count);
    let squeeze = max(dof_params.anamorphic_squeeze, 0.1);
    // Taller bokeh for a squeeze above 1.0, with the same area.
    let stretch = vec2<f32>(1.0 / sqrt(squeeze), sqrt(squeeze));

    // Cat's-eye: toward the frame edge the barrel clips the aperture. The
    // shape that is left is the aperture overlapped with a copy of itself
    // shifted along the radial direction.
    let ndc = (uv0 - vec2(0.5)) * 2.0;
    let ndc_len = length(ndc);
    var shift = vec2<f32>(0.0);
    if (ndc_len > 1e-4) {
        shift = (ndc / ndc_len) * (dof_params.cats_eye * saturate(ndc_len * 0.7071));
    }

    let taps = min(u32(radius * radius * 0.9) + 24u, MAX_POLYGON_TAPS);
    let noise = interleaved_gradient_noise(in.position.xy);
    let max_pixel = vec2<i32>(size) - vec2(1);

    var sum = center.rgb;
    var weight_sum = 1.0;
    for (var i = 0u; i < taps; i += 1u) {
        let fi = f32(i) + 0.5;
        let r = sqrt(fi / f32(taps));
        let theta = fi * GOLDEN_ANGLE + noise * TAU;

        // Map a point of the unit disc onto the aperture polygon, and correct
        // for the denser sampling that gives near the corners.
        var k = r * vec2<f32>(cos(theta), sin(theta));
        var area_weight = 1.0;
        if (blades >= 3.0) {
            let edge = polygon_edge_radius(theta, blades, dof_params.blade_rotation);
            k *= edge;
            area_weight = edge * edge;
        }

        let offset = k * stretch * radius;
        let sample_pos = in.position.xy + offset;
        let sample_pixel = clamp(vec2<i32>(floor(sample_pos)), vec2(0), max_pixel);

        // Does the tap's own blur reach this pixel?
        let tap_coc = circle_of_confusion_at(sample_pixel);
        let reach = saturate(tap_coc * 0.5 - length(k) * radius + 1.0);
        if (reach <= 0.0) {
            continue;
        }

        let tap_color = textureSampleLevel(
            color_texture_a, color_texture_sampler, sample_pos / size, 0.0).rgb;
        let w = reach * area_weight;

        // Outside the clipped aperture the tap is lost: that is the optical vignetting of bokeh.
        let clipped = inside_aperture(k - shift);
        sum += tap_color * w * clipped;
        weight_sum += w;
    }

    return vec4(sum / weight_sum, 1.0);
}
