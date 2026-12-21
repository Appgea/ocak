//! Ocak landscape water: scrolling normal-mapped waves, fresnel, depth based colour and
//! shoreline foam. Depth comes from the exact terrain height map, so no depth texture is needed.

import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};
import bevy_pbr::render::mesh_view_bindings::{view, globals, lights};

struct WaterParams {
    shallow_color: vec4<f32>,
    deep_color: vec4<f32>,
    foam_color: vec4<f32>,
    // x water level, y half world size, z grid points, w wave strength.
    levels: vec4<f32>,
    // Wave texture scales in metres per repeat, and w clarity.
    waves: vec4<f32>,
}


@group(constants::MATERIAL_BIND_GROUP) @binding(100) var wave_normals: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var wave_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var<uniform> params: WaterParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var terrain_heights: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var land_colors: texture_2d<f32>;

fn terrain_h(xz: vec2<f32>) -> f32 {
    let n = params.levels.z;
    let g = clamp((xz + params.levels.y) / (2.0 * params.levels.y) * (n - 1.0), vec2<f32>(0.0), vec2<f32>(n - 2.0));
    let i = vec2<i32>(floor(g));
    let f = g - floor(g);
    let h00 = textureLoad(terrain_heights, i, 0).x;
    let h10 = textureLoad(terrain_heights, i + vec2<i32>(1, 0), 0).x;
    let h01 = textureLoad(terrain_heights, i + vec2<i32>(0, 1), 0).x;
    let h11 = textureLoad(terrain_heights, i + vec2<i32>(1, 1), 0).x;
    return mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

fn wave_n(uv: vec2<f32>) -> vec2<f32> {
    let c = textureSample(wave_normals, wave_sampler, uv).xy * 2.0 - 1.0;
    return c;
}

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(123.34, 456.21));
    q += dot(q, q + 45.32);
    return fract(q.x * q.y);
}

fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(
        mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
        mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
        u.y);
}

fn height_normal(xz: vec2<f32>) -> vec3<f32> {
    let e = 5.0;
    let hx = terrain_h(xz + vec2<f32>(e, 0.0)) - terrain_h(xz - vec2<f32>(e, 0.0));
    let hz = terrain_h(xz + vec2<f32>(0.0, e)) - terrain_h(xz - vec2<f32>(0.0, e));
    return normalize(vec3<f32>(-hx, 2.0 * e, -hz));
}

// Does the sun reach this point? A short march toward the sun against the height map.
fn sun_visible(p: vec3<f32>, to_sun: vec3<f32>) -> f32 {
    var t = 6.0;
    var lit = 1.0;
    for (var i = 0; i < 20; i++) {
        let q = p + to_sun * t;
        let gap = q.y - terrain_h(q.xz);
        lit = min(lit, clamp(gap / (t * 0.08 + 1.0), 0.0, 1.0));
        t = t * 1.22 + 4.0;
    }
    return lit;
}

// Reflection by marching the reflected ray through the height map. Returns radiance in xyz
// (before exposure) and a hit flag in w. A ray that leaves the world sees the sky instead.
fn reflect_terrain(origin: vec3<f32>, dir: vec3<f32>) -> vec4<f32> {
    let half_world = params.levels.y;
    var t = 2.0;
    var prev_t = 0.0;
    var hit = false;
    for (var i = 0; i < 140; i++) {
        let p = origin + dir * t;
        if (abs(p.x) > half_world - 2.0 || abs(p.z) > half_world - 2.0 || p.y > 900.0) { break; }
        let gap = p.y - terrain_h(p.xz);
        if (gap < 0.0) { hit = true; break; }
        prev_t = t;
        t = t + max(2.0, gap * 0.45 + t * 0.02);
    }
    if (!hit) { return vec4<f32>(0.0); }
    var lo = prev_t;
    var hi = t;
    for (var k = 0; k < 6; k++) {
        let mid = 0.5 * (lo + hi);
        let q = origin + dir * mid;
        if (q.y < terrain_h(q.xz)) { hi = mid; } else { lo = mid; }
    }
    let p = origin + dir * hi;
    let n = height_normal(p.xz);
    let uv = (p.xz + half_world) / (2.0 * half_world);
    let lod = clamp(log2(max(hi, 1.0) / 80.0), 0.0, 7.0);
    let c = textureSampleLevel(land_colors, wave_sampler, uv, lod);
    // Canopy darkens and greens the ground.
    let albedo = mix(c.rgb, vec3<f32>(0.04, 0.085, 0.03), c.a * 0.8);
    let sun = lights.directional_lights[0];
    let l = sun.direction_to_light;
    let direct = sun.color.rgb * max(dot(n, l), 0.0) * sun_visible(p + n * 1.0, l) / 3.14159;
    let sky = sun.color.rgb * vec3<f32>(0.020, 0.028, 0.042) * (0.55 + 0.45 * n.y);
    let surface = albedo * (direct + sky);
    // Aerial perspective: the longer the path, the more it looks like the sky near the horizon.
    let haze = sun.color.rgb * vec3<f32>(0.038, 0.055, 0.085);
    let trans = exp(-hi * 0.00016);
    return vec4<f32>(mix(haze, surface, trans), 1.0);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    let wp = in.world_position.xyz;
    let t = globals.time;

    let depth = max(params.levels.x - terrain_h(wp.xz), 0.0);

    // Three scrolling octaves of waves, flattened with distance so far water does not shimmer.
    let dist = length(view.world_position.xyz - wp);
    // Each layer is rotated differently so the repeats never line up.
    let p0 = vec2<f32>(wp.x * 0.94 - wp.z * 0.34, wp.x * 0.34 + wp.z * 0.94);
    let p1 = vec2<f32>(wp.x * 0.5 + wp.z * 0.87, -wp.x * 0.87 + wp.z * 0.5);
    let p2 = vec2<f32>(wp.x * 0.8 - wp.z * 0.6, wp.x * 0.6 + wp.z * 0.8);
    let uv0 = p0 / params.waves.x + vec2<f32>(0.011, 0.007) * t;
    let uv1 = p1 / params.waves.y + vec2<f32>(-0.021, 0.015) * t;
    let uv2 = p2 / params.waves.z + vec2<f32>(0.04, -0.031) * t;
    // Slow large patches calm and roughen the surface, like gusts.
    let gust = 0.55 + 0.9 * vnoise(wp.xz * 0.012 + vec2<f32>(t * 0.02, 0.0));
    var slope = (wave_n(uv0) * 0.9 + wave_n(uv1) * 0.7 * gust + wave_n(uv2) * 0.4 * gust);
    // Normals were rotated with the layers, rotate the slopes back to world axes.
    slope = vec2<f32>(slope.x, slope.y);
    let flatten = 1.0 - 0.9 * smoothstep(40.0, 900.0, dist);
    slope = slope * params.levels.w * flatten;
    let N = normalize(vec3<f32>(slope.x, 1.0, slope.y));
    pbr_input.N = N;

    // Fresnel (Schlick, water F0 = 0.02).
    let cos_v = clamp(dot(N, pbr_input.V), 0.0, 1.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - cos_v, 5.0);

    // Colour from depth: red goes first, then green; deep water is dark blue.
    let deep_mix = 1.0 - exp(-depth * 0.09);
    var color = mix(params.shallow_color.rgb, params.deep_color.rgb, deep_mix);
    var alpha = 1.0 - exp(-depth * params.waves.w);
    alpha = clamp(alpha * 0.95 + 0.04, 0.0, 1.0);
    alpha = max(alpha, fresnel);

    // Shoreline foam: a band that breathes with the waves, broken up by noise.
    let breathe = 0.35 * sin(t * 0.9 + wp.x * 0.07 + wp.z * 0.05) + 0.15 * slope.x * 3.0;
    let edge = 1.0 - smoothstep(0.0, 0.85, depth + breathe * 0.5);
    let foam_noise = vnoise(wp.xz * 1.9 + vec2<f32>(t * 0.06, -t * 0.04)) * 0.65 + vnoise(wp.xz * 5.3 - t * 0.1) * 0.35;
    let foam = clamp(edge * smoothstep(0.30, 0.62, foam_noise + edge * 0.35), 0.0, 1.0);
    color = mix(color, params.foam_color.rgb, foam);
    alpha = max(alpha, foam * 0.95);
    // Water that is basically dry is fully transparent.
    alpha = alpha * smoothstep(0.0, 0.05, depth + foam);

    pbr_input.material.base_color = vec4<f32>(color, alpha);
    // Roughness grows with distance: sub-pixel waves cannot be resolved and would sparkle.
    pbr_input.material.perceptual_roughness = mix(mix(0.04, 0.16, smoothstep(60.0, 800.0, dist)), 0.7, foam);
    var refl = vec4<f32>(0.0);
    if (dist < 2800.0) {
        var r = reflect(-pbr_input.V, N);
        r.y = max(r.y, 0.015);
        refl = reflect_terrain(vec3<f32>(wp.x, params.levels.x + 0.05, wp.z), normalize(r));
        // Soften toward the edge of the range so the reflection does not pop.
        refl.w = refl.w * (1.0 - smoothstep(1800.0, 2800.0, dist));
    }
    // Where the ray hit the land, the sky reflection must go: the land reflection replaces it.
    pbr_input.material.reflectance = vec3<f32>(mix(0.5, 0.0, refl.w));

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);
    // Mirror image of the shore and mountains, weighted by fresnel.
    let f_refl = 0.02 + 0.98 * pow(1.0 - cos_v, 5.0);
    out.color = vec4<f32>(out.color.rgb + refl.rgb * view.exposure * f_refl * refl.w / max(out.color.a, 0.05), out.color.a);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
