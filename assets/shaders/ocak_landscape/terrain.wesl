//! Ocak landscape terrain: grass, rock and dirt blended by slope, height and shoreline.
//! Rock is triplanar so cliffs do not stretch. Grass and dirt use top-down mapping with a second,
//! larger sample to hide repetition. With `mode` 1 the surface is plain triplanar rock (boulders).

import bevy_pbr::render::mesh_view_bindings::view;
import bevy_pbr::render::{
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::alpha_discard,
};

@if(PREPASS_PIPELINE)
import bevy_pbr::{
    prepass::io::{VertexOutput, FragmentOutput},
    deferred::functions::deferred_output,
};
@else
import bevy_pbr::render::{
    forward_io::{VertexOutput, FragmentOutput},
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

struct TerrainParams {
    tiling: vec4<f32>,
    levels: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var grass_diff: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var tex_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var grass_nor: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var rock_diff: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var rock_nor: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var dirt_diff: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var dirt_nor: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var<uniform> params: TerrainParams;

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

fn fbm2(p: vec2<f32>) -> f32 {
    return vnoise(p) * 0.6 + vnoise(p * 2.13 + 17.0) * 0.3 + vnoise(p * 4.7 + 5.0) * 0.1;
}

fn unpack_normal(c: vec4<f32>) -> vec3<f32> {
    // OpenGL normal map, but image rows run down in texture space, so flip green.
    let v = c.xyz * 2.0 - 1.0;
    return vec3<f32>(v.x, -v.y, v.z);
}

struct Sampled {
    color: vec3<f32>,
    // World space normal for this layer.
    normal: vec3<f32>,
}

// Top-down sample. A second, rotated and larger sample breaks up repetition.
fn sample_planar(diff: texture_2d<f32>, nor: texture_2d<f32>, wp: vec3<f32>, n: vec3<f32>, tile: f32) -> Sampled {
    let uv_a = wp.xz / tile;
    let uv_b = vec2<f32>(wp.x * 0.8 - wp.z * 0.6, wp.x * 0.6 + wp.z * 0.8) / (tile * 5.3) + 0.37;
    let ca = textureSample(diff, tex_sampler, uv_a).rgb;
    let cb = textureSample(diff, tex_sampler, uv_b).rgb;
    let na = unpack_normal(textureSample(nor, tex_sampler, uv_a));
    let nb = unpack_normal(textureSample(nor, tex_sampler, uv_b));
    // Detail times macro, kept at the mean brightness.
    let color = ca * mix(vec3<f32>(1.0), cb * 1.35, 0.55);
    let t = normalize(vec3<f32>(na.xy + nb.xy * 0.45, na.z));
    // Whiteout blend with the geometric normal, top-down projection.
    let tn = vec3<f32>(t.xy + n.xz, abs(t.z) * n.y);
    return Sampled(color, tn.xzy);
}

fn sample_triplanar(diff: texture_2d<f32>, nor: texture_2d<f32>, wp: vec3<f32>, n: vec3<f32>, tile: f32) -> Sampled {
    var w = pow(abs(n), vec3<f32>(5.0));
    w = w / (w.x + w.y + w.z);
    let ux = wp.zy / tile;
    let uy = wp.xz / tile;
    let uz = wp.xy / tile;
    let cx = textureSample(diff, tex_sampler, ux).rgb;
    let cy = textureSample(diff, tex_sampler, uy).rgb;
    let cz = textureSample(diff, tex_sampler, uz).rgb;
    var tx = unpack_normal(textureSample(nor, tex_sampler, ux));
    var ty = unpack_normal(textureSample(nor, tex_sampler, uy));
    var tz = unpack_normal(textureSample(nor, tex_sampler, uz));
    // Whiteout blend (Ben Golus).
    tx = vec3<f32>(tx.xy + n.zy, abs(tx.z) * n.x);
    ty = vec3<f32>(ty.xy + n.xz, abs(ty.z) * n.y);
    tz = vec3<f32>(tz.xy + n.xy, abs(tz.z) * n.z);
    let world_n = normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
    return Sampled(cx * w.x + cy * w.y + cz * w.z, world_n);
}

@fragment
fn fragment(
    in: VertexOutput,
    @builtin(front_facing) is_front: bool,
) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);

    let wp = in.world_position.xyz;
    let n = normalize(in.world_normal);
    let slope = 1.0 - n.y;
    let height = wp.y - params.levels.x;

    let patch_noise = fbm2(wp.xz / params.tiling.w);
    let fine_noise = vnoise(wp.xz * 0.35);

    // Always sample everything so derivatives stay valid.
    let g0 = sample_planar(grass_diff, grass_nor, wp, n, params.tiling.x);
    let r0 = sample_triplanar(rock_diff, rock_nor, wp, n, params.tiling.y);
    let d0 = sample_planar(dirt_diff, dirt_nor, wp, n, params.tiling.z);

    // Far away a repeating tile shows as a grid even at its lowest mips. Fade each layer to its
    // mean colour, then bring back variation at a scale that suits the distance.
    let eye_dist = length(view.world_position.xyz - wp);
    let far = smoothstep(30.0, 260.0, eye_dist);
    let mean_g = textureSampleLevel(grass_diff, tex_sampler, vec2<f32>(0.5), 12.0).rgb;
    let mean_r = textureSampleLevel(rock_diff, tex_sampler, vec2<f32>(0.5), 12.0).rgb;
    let mean_d = textureSampleLevel(dirt_diff, tex_sampler, vec2<f32>(0.5), 12.0).rgb;
    let macro_a = 0.6 + 0.8 * fbm2(wp.xz * 0.011);
    let strata = fbm2(vec2<f32>((wp.x + wp.z) * 0.05, wp.y * 0.11)) * 0.6 + vnoise(vec2<f32>((wp.x - wp.z) * 0.9, wp.y * 0.35)) * 0.4;
    let macro_r = 0.62 + 0.76 * strata;
    let g = Sampled(mix(g0.color, mean_g * macro_a, far), g0.normal);
    let r = Sampled(mix(r0.color, mean_r * macro_r, far), r0.normal);
    let d = Sampled(mix(d0.color, mean_d * macro_a, far), d0.normal);

    var rock_w = smoothstep(0.17, 0.33, slope + (patch_noise - 0.5) * 0.10 + (fine_noise - 0.5) * 0.03);
    // Bare rock high up, even on gentle ground.
    rock_w = max(rock_w, smoothstep(210.0, 330.0, height + (patch_noise - 0.5) * 80.0) * 0.8);
    // Dirt: the beach and wet bank, plus patches in the meadow.
    var dirt_w = 1.0 - smoothstep(0.2, 2.2, height + (patch_noise - 0.5) * 2.0);
    dirt_w = max(dirt_w, smoothstep(0.66, 0.80, patch_noise) * 0.35);
    dirt_w = dirt_w * (1.0 - rock_w);
    var grass_w = max(1.0 - rock_w - dirt_w, 0.0);

    if (params.levels.y > 0.5) {
        rock_w = 1.0;
        dirt_w = 0.0;
        grass_w = 0.0;
    }

    // Height blend: brighter texels win the border, so transitions look organic.
    let hg = dot(g.color, vec3<f32>(0.33)) * 0.5;
    let hr = dot(r.color, vec3<f32>(0.33)) * 0.5;
    let hd = dot(d.color, vec3<f32>(0.33)) * 0.5;
    let a_g = grass_w + hg * grass_w;
    let a_r = rock_w + hr * rock_w;
    let a_d = dirt_w + hd * dirt_w;
    let top = max(a_g, max(a_r, a_d)) - 0.5;
    var bw = vec3<f32>(max(a_g - top, 0.0), max(a_r - top, 0.0), max(a_d - top, 0.0));
    bw = bw / max(bw.x + bw.y + bw.z, 0.0001);

    // The scanned grass is leaf litter and reads tan. Push it toward living green, tone the pale
    // rock down, and warm the dirt.
    let g_col = g.color * mix(vec3<f32>(0.68, 1.25, 0.55), vec3<f32>(0.52, 1.02, 0.42), far);
    let r_col = r.color * vec3<f32>(0.52, 0.52, 0.54);
    let d_col = d.color * vec3<f32>(0.78, 0.76, 0.70);
    var albedo = g_col * bw.x + r_col * bw.y + d_col * bw.z;
    var normal = normalize(g.normal * bw.x + r.normal * bw.y + d.normal * bw.z);

    // Tint: lush greens for the meadow, cooler greys for rock, wet dark sand at the water line.
    let macro_tint = mix(vec3<f32>(0.92, 1.0, 0.75), vec3<f32>(1.1, 1.02, 0.8), patch_noise);
    albedo = albedo * mix(vec3<f32>(1.0), macro_tint, bw.x);
    albedo = albedo * mix(vec3<f32>(1.0), vec3<f32>(0.95, 0.97, 1.0), bw.y);
    let wet = 1.0 - smoothstep(0.0, 1.4, height);
    albedo = albedo * mix(1.0, 0.45, wet);

    pbr_input.material.base_color = vec4<f32>(select(albedo, vec3<f32>(0.4), params.levels.w > 1.5), 1.0);
    pbr_input.material.perceptual_roughness = mix(mix(0.92, 0.82, bw.y), 0.9, bw.z) * mix(1.0, 0.55, wet);
    // Normal map detail averages out with distance; keeping it only adds shimmer and a grid.
    let detail = 1.0 - smoothstep(80.0, 450.0, eye_dist);
    pbr_input.N = normalize(select(mix(n, normal, detail), n, params.levels.w > 0.5));
    // Cheap cavity: crevices in the normal map and steep faces catch less ambient light.
    let cavity = clamp(0.75 + 0.25 * pbr_input.N.y, 0.0, 1.0);
    pbr_input.diffuse_occlusion = vec3<f32>(mix(1.0, cavity, 0.7));

    pbr_input.material.base_color = alpha_discard(
        pbr_input.material.flags,
        pbr_input.material.alpha_cutoff,
        pbr_input.material.base_color
    );

    var out: FragmentOutput;
@if(PREPASS_PIPELINE) {
    out = deferred_output(in, pbr_input);
} @else {
    out.color = apply_pbr_lighting(pbr_input);
    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
}
    return out;
}
