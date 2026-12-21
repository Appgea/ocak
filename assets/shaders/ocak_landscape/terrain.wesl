//! Ocak landscape terrain. Five PBR layers (grass, rock, dirt, snow, scree) from texture arrays,
//! blended by what erosion left behind: slope, flow, deposit, cut, concavity, altitude and a snow
//! line with a slope check. Blending is height based, so rock pokes through soil like in a photo.
//! Rock and scree are triplanar. With `mode` 1 the surface is plain triplanar rock (boulders).

import bevy_pbr::render::mesh_view_bindings::{view, lights};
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
    // Metres per texture repeat: x grass, y rock, z dirt, w snow.
    tiling: vec4<f32>,
    // x scree, y rock detail, z large-scale variation, w half world size.
    tiling2: vec4<f32>,
    // x water level, y mode (0 terrain, 1 rock object), z snow line, w debug (1 no normal map, 2 flat).
    levels: vec4<f32>,
    // x tree line (m), y half size of the regional world.
    alt: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var diff_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var tex_sampler: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var nor_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var arm_tex: texture_2d_array<f32>;
// Layers: 0 near erosion maps, 1 near ecology, 2 regional erosion maps, 3 regional ecology.
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var maps_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var<uniform> params: TerrainParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var colors_tex: texture_2d<f32>;

const L_GRASS: i32 = 0;
const L_ROCK: i32 = 1;
const L_DIRT: i32 = 2;
const L_SNOW: i32 = 3;
const L_SCREE: i32 = 4;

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
    return vnoise(p) * 0.55 + vnoise(p * 2.13 + 17.0) * 0.3 + vnoise(p * 4.7 + 5.0) * 0.15;
}

fn unpack_normal(c: vec4<f32>) -> vec3<f32> {
    // OpenGL normal map, but image rows run down in texture space, so flip green.
    let v = c.xyz * 2.0 - 1.0;
    return vec3<f32>(v.x, -v.y, v.z);
}

struct Layer {
    color: vec3<f32>,
    normal: vec3<f32>,   // world space
    rough: f32,
    ao: f32,
    height: f32,
}

// One planar (top-down) sample of a layer.
fn layer_planar(layer: i32, wp: vec3<f32>, n: vec3<f32>, tile: f32, rot: f32) -> Layer {
    let c = cos(rot);
    let s = sin(rot);
    let q = vec2<f32>(wp.x * c - wp.z * s, wp.x * s + wp.z * c) / tile;
    let col = textureSample(diff_tex, tex_sampler, q, layer).rgb;
    let arm = textureSample(arm_tex, tex_sampler, q, layer).rgb;
    var t = unpack_normal(textureSample(nor_tex, tex_sampler, q, layer));
    // Undo the layer rotation of the tangent xy, then whiteout with the geometric normal.
    t = vec3<f32>(t.x * c + t.y * s, -t.x * s + t.y * c, t.z);
    let tn = vec3<f32>(t.xy + n.xz, abs(t.z) * n.y);
    return Layer(col, normalize(tn.xzy), arm.g, arm.r, arm.b);
}

// Triplanar sample of a layer. Whiteout normals (Ben Golus).
fn layer_triplanar(layer: i32, wp: vec3<f32>, n: vec3<f32>, tile: f32) -> Layer {
    var w = pow(abs(n), vec3<f32>(6.0));
    w = w / (w.x + w.y + w.z);
    let ux = wp.zy / tile;
    let uy = wp.xz / tile;
    let uz = wp.xy / tile;
    let cx = textureSample(diff_tex, tex_sampler, ux, layer).rgb;
    let cy = textureSample(diff_tex, tex_sampler, uy, layer).rgb;
    let cz = textureSample(diff_tex, tex_sampler, uz, layer).rgb;
    let ax = textureSample(arm_tex, tex_sampler, ux, layer).rgb;
    let ay = textureSample(arm_tex, tex_sampler, uy, layer).rgb;
    let az = textureSample(arm_tex, tex_sampler, uz, layer).rgb;
    var tx = unpack_normal(textureSample(nor_tex, tex_sampler, ux, layer));
    var ty = unpack_normal(textureSample(nor_tex, tex_sampler, uy, layer));
    var tz = unpack_normal(textureSample(nor_tex, tex_sampler, uz, layer));
    tx = vec3<f32>(tx.xy + n.zy, abs(tx.z) * n.x);
    ty = vec3<f32>(ty.xy + n.xz, abs(ty.z) * n.y);
    tz = vec3<f32>(tz.xy + n.xy, abs(tz.z) * n.z);
    let world_n = normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
    let arm = ax * w.x + ay * w.y + az * w.z;
    return Layer(cx * w.x + cy * w.y + cz * w.z, world_n, arm.g, arm.r, arm.b);
}

fn layer_mean(layer: i32) -> vec3<f32> {
    return textureSampleLevel(diff_tex, tex_sampler, vec2<f32>(0.5), layer, 10.0).rgb;
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(hash21(p), hash21(p + vec2<f32>(37.7, 11.3)));
}

// Top view of a pine and oak forest: crowns of about 7 m on a jittered grid. Returns coverage,
// light (sun side bright), and a per tree tint. Only used far away, where meshes are gone.
fn crowns(p: vec2<f32>, density: f32, sun_xz: vec2<f32>) -> vec3<f32> {
    let cell = floor(p / 7.0);
    var cover = 0.0;
    var light = 0.5;
    var tint = 0.5;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let c = cell + vec2<f32>(f32(dx), f32(dy));
            let r = hash22(c);
            if (r.x > density) { continue; }
            let jitter = hash22(c + 5.5);
            let center = (c + 0.2 + 0.6 * jitter) * 7.0;
            let radius = 2.6 + 2.6 * r.y;
            let off = (p - center) / radius;
            let d = length(off);
            let cov = 1.0 - smoothstep(0.62, 1.0, d);
            if (cov > cover) {
                cover = cov;
                light = clamp(0.5 + 0.5 * dot(off, sun_xz) - 0.25 * d, 0.0, 1.0);
                tint = r.y;
            }
        }
    }
    return vec3<f32>(cover, light, tint);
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
    let eye_dist = length(view.world_position.xyz - wp);
    let is_object = params.levels.y > 0.5;

    // Erosion maps (flow, deposit, cut, concave) and ecology (snow, forest, moisture). The near
    // world has fine ones, the regional world (28 km) coarse ones; they blend at the world edge.
    let map_uv = clamp((wp.xz + params.tiling2.w) / (2.0 * params.tiling2.w), vec2<f32>(0.0), vec2<f32>(1.0));
    let reg_uv = clamp((wp.xz + params.alt.y) / (2.0 * params.alt.y), vec2<f32>(0.0), vec2<f32>(1.0));
    let outside = max(abs(wp.x), abs(wp.z)) - params.tiling2.w;
    let in_world = 1.0 - smoothstep(-90.0, 60.0, outside);
    let maps = mix(textureSample(maps_tex, tex_sampler, reg_uv, 2), textureSample(maps_tex, tex_sampler, map_uv, 0), in_world);
    let eco = mix(textureSample(maps_tex, tex_sampler, reg_uv, 3), textureSample(maps_tex, tex_sampler, map_uv, 1), in_world);
    let flow = maps.r;
    let deposit = maps.g;
    let cut = maps.b;
    let concave = maps.a;
    let tl = params.alt.x;

    let patch_noise = fbm2(wp.xz / params.tiling2.z);
    let fine_noise = vnoise(wp.xz * 0.35);
    let big_noise = fbm2(wp.xz * 0.0045 + 3.0);

    // ---- layers. Always sample everything so derivatives stay valid.
    let g0 = layer_planar(L_GRASS, wp, n, params.tiling.x, 0.0);
    let g1 = layer_planar(L_GRASS, wp, n, params.tiling.x * 4.7, 0.9);
    let d0 = layer_planar(L_DIRT, wp, n, params.tiling.z, 0.4);
    let s0 = layer_planar(L_SNOW, wp, n, params.tiling.w, 0.0);
    let c0 = layer_triplanar(L_SCREE, wp, n, params.tiling2.x);
    let r0 = layer_triplanar(L_ROCK, wp, n, params.tiling.y);
    let r1 = layer_triplanar(L_ROCK, wp, n, params.tiling2.y);

    // Far away a repeating tile shows as a grid even at its lowest mip. Fade the small layers to
    // their mean colour, and bring back variation at a scale that suits the distance.
    let far = smoothstep(25.0, 220.0, eye_dist);
    let macro_a = 0.62 + 0.76 * fbm2(wp.xz * 0.011);
    let macro_b = 0.7 + 0.6 * fbm2(wp.xz * 0.037 + 9.0);
    var g_col = mix(g0.color * mix(vec3<f32>(1.0), g1.color * 1.5, 0.45), layer_mean(L_GRASS) * macro_a * macro_b, far);
    var d_col = mix(d0.color, layer_mean(L_DIRT) * macro_a, far);
    let s_col = mix(s0.color, layer_mean(L_SNOW), far);
    let c_col = mix(c0.color, layer_mean(L_SCREE) * macro_b, far * 0.8);

    // Rock: big photo-scanned tile plus a finer one for close ups. Strata: bands that follow
    // altitude, wobbled by noise, like the layers the erosion treated as hard and soft.
    let wob = fbm2(wp.xz * 0.004) * 60.0 + fbm2(wp.xz * 0.02) * 9.0;
    let band = 0.5 + 0.5 * sin((wp.y + dot(wp.xz, vec2<f32>(0.11, 0.07)) + wob * 0.3) / 19.0 * 6.2831853);
    let band2 = 0.5 + 0.5 * sin((wp.y * 0.7 + wob * 0.4) / 41.0 * 6.2831853 + 1.3);
    // Fine bands fade with distance (they would alias); broad bedding of 100 to 300 m stays.
    let fine_strata = 1.0 - smoothstep(150.0, 900.0, eye_dist);
    // Bedding dips gently one way over the whole range, with a little wobble: real strata are
    // near planes, not contour lines that follow the ground.
    let dip = dot(wp.xz, vec2<f32>(0.11, 0.07));
    let bed_wob = fbm2(wp.xz * 0.0016 + 4.0) * 24.0;
    let bed1 = 0.5 + 0.5 * sin((wp.y + dip + bed_wob) / 137.0 * 6.2831853);
    let bed2 = 0.5 + 0.5 * sin((wp.y * 1.3 + dip + bed_wob * 0.8) / 283.0 * 6.2831853 + 2.0);
    let strata = 0.92 + 0.16 * mix(bed1, bed2, 0.5) + 0.2 * fine_strata * (mix(band, band2, 0.5) - 0.5);
    let warm = mix(vec3<f32>(0.94, 0.97, 1.03), vec3<f32>(1.08, 1.0, 0.9), smoothstep(0.3, 0.9, band2 * band * fine_strata + bed1 * (1.0 - fine_strata)));
    // Big patches of lighter and darker rock, so a whole face is not one tone.
    let rock_macro = 0.72 + 0.56 * fbm2(wp.xz * 0.0065 + 11.0) * (0.75 + 0.5 * vnoise(vec2<f32>(wp.x + wp.z, wp.y) * 0.011));
    var r_col = mix(r0.color * mix(vec3<f32>(1.0), r1.color * 1.6, 0.4), layer_mean(L_ROCK) * 1.05 * rock_macro, far * 0.55);
    // The scan is mossy and green. Rock gets greyer with height and with steepness.
    let luma = dot(r_col, vec3<f32>(0.3, 0.55, 0.15));
    let grey = vec3<f32>(luma) * vec3<f32>(1.02, 1.0, 0.98);
    let mossy = (1.0 - smoothstep(tl * 0.3, tl + 120.0, height)) * (1.0 - smoothstep(0.25, 0.55, slope));
    r_col = mix(grey, r_col, 0.25 + 0.55 * mossy * big_noise);
    r_col = r_col * strata * mix(vec3<f32>(1.0), warm, 0.6) * 1.05 * mix(1.0, rock_macro, 0.5);

    // ---- weights
    // Rock: steep ground, ground the water cut down to bedrock, and the high peaks.
    var rock_w = smoothstep(0.20, 0.36, slope + (patch_noise - 0.5) * 0.10 + (fine_noise - 0.5) * 0.03);
    rock_w = max(rock_w, cut * smoothstep(0.06, 0.2, slope) * 0.9);
    rock_w = max(rock_w, smoothstep(tl + 260.0, tl + 600.0, height + (patch_noise - 0.5) * 120.0) * 0.8);
    // Scree: loose stones at the foot of slopes where the soil settled, and on mid slopes.
    var scree_w = smoothstep(0.12, 0.30, slope) * (1.0 - smoothstep(0.34, 0.5, slope));
    scree_w = scree_w * (0.35 + 0.65 * max(deposit * 2.0, smoothstep(0.5, 0.7, concave))) * (1.0 - rock_w * 0.6);
    scree_w = max(scree_w, deposit * smoothstep(0.05, 0.18, slope) * 0.8);
    // Dirt: stream beds, the beach, and bare patches in the meadow.
    var dirt_w = max(smoothstep(0.30, 0.75, flow) * (1.0 - smoothstep(0.15, 0.3, slope)), 1.0 - smoothstep(0.2, 2.4, height + (patch_noise - 0.5) * 2.0));
    dirt_w = max(dirt_w, smoothstep(0.66, 0.80, patch_noise) * 0.35);
    // Snow. The ecology map holds the height over the local snow line plus what wind piles into
    // hollows and lee slopes and scours off ridges. Streaks follow the wind. Steep faces shed
    // snow, except in hollows and couloirs.
    let pot = (eco.r - 0.5) * 800.0;
    let wind = vec2<f32>(0.86, 0.5);
    let wc = vec2<f32>(dot(wp.xz, wind), dot(wp.xz, vec2<f32>(-wind.y, wind.x)));
    let streak = vnoise(vec2<f32>(wc.x * 0.012, wc.y * 0.085)) * 0.65 + vnoise(vec2<f32>(wc.x * 0.03, wc.y * 0.22) + 5.0) * 0.35;
    let snow_wobble = (patch_noise - 0.5) * 40.0 + (streak - 0.5) * 70.0 + (fine_noise - 0.5) * 14.0;
    let cover = smoothstep(-35.0, 50.0, pot + snow_wobble);
    let shed = smoothstep(0.33, 0.64, slope - (concave - 0.5) * 0.22 + (fine_noise - 0.5) * 0.08);
    let snow_w = cover * (1.0 - shed);
    // Grass thins out with altitude (alpine meadows end above the tree line).
    var grass_w = 1.0 - smoothstep(tl + 100.0, tl + 420.0, height + (patch_noise - 0.5) * 90.0);
    grass_w = grass_w * (1.0 - smoothstep(0.16, 0.30, slope));
    var w = vec4<f32>(grass_w, rock_w, dirt_w, scree_w);
    var wsnow = snow_w;
    if (is_object) {
        w = vec4<f32>(0.0, 1.0, 0.0, 0.0);
        wsnow = 0.0;
    }

    // Height blend. Each layer's own height decides who wins near a border.
    let hg = g0.height * 0.7 + 0.15;
    let hr = r0.height * 0.9 + (r1.height - 0.5) * 0.4;
    let hd = d0.height;
    let hs = c0.height;
    let hsn = 0.6 + (s0.height - 0.5) * 0.4;
    var a = vec4<f32>(w.x * (0.5 + hg), w.y * (0.5 + hr), w.z * (0.5 + hd), w.w * (0.5 + hs));
    a = a * (1.0 - wsnow);
    var a_s = wsnow * (0.5 + hsn);
    let top = max(max(max(a.x, a.y), max(a.z, a.w)), a_s) - 0.32;
    var bw = vec4<f32>(max(a.x - top, 0.0), max(a.y - top, 0.0), max(a.z - top, 0.0), max(a.w - top, 0.0));
    var bs = max(a_s - top, 0.0);
    let bsum = max(bw.x + bw.y + bw.z + bw.w + bs, 0.0001);
    bw = bw / bsum;
    bs = bs / bsum;

    // Tints: live greens for the meadow, a dry warm patch, wet dark banks.
    let macro_tint = mix(vec3<f32>(0.80, 1.0, 0.62), vec3<f32>(1.12, 1.02, 0.78), patch_noise);
    // Dry ground goes straw coloured, wet ground deep green, alpine turf olive and brown.
    let moist = eco.b;
    let dry_tint = mix(vec3<f32>(1.18, 1.02, 0.72), vec3<f32>(0.8, 1.08, 0.8), smoothstep(0.15, 0.6, moist));
    let alpine = smoothstep(tl - 100.0, tl + 380.0, height);
    let alpine_tint = mix(vec3<f32>(1.0), vec3<f32>(1.15, 0.95, 0.7), alpine);
    g_col = g_col * vec3<f32>(0.78, 1.18, 0.62) * macro_tint * dry_tint * alpine_tint;
    d_col = d_col * vec3<f32>(0.85, 0.8, 0.74);
    let c_tint = c_col * vec3<f32>(0.9, 0.9, 0.92);

    var albedo = g_col * bw.x + r_col * bw.y + d_col * bw.z + c_tint * bw.w + s_col * 0.82 * bs;
    var normal = normalize(g0.normal * bw.x + mix(r0.normal, r1.normal, 0.3) * bw.y + d0.normal * bw.z + c0.normal * bw.w + s0.normal * bs);
    var rough = g0.rough * bw.x + r0.rough * bw.y + d0.rough * bw.z + c0.rough * bw.w + 0.75 * bs;
    var ao = g0.ao * bw.x + r0.ao * bw.y + d0.ao * bw.z + c0.ao * bw.w + 1.0 * bs;

    // Far forest: crowns drawn on the ground, once the tree meshes are gone.
    // Density comes from the forest map (the same one the tree scatter used). Close by the crowns
    // are drawn one by one, far away they are averaged into one dark green.
    let dens = eco.g;
    let canopy_fade = smoothstep(520.0, 1150.0, eye_dist) * (1.0 - bs) * select(1.0, 0.0, is_object);
    if (canopy_fade > 0.001 && dens > 0.02) {
        let sun = lights.directional_lights[0].direction_to_light;
        let cr = crowns(wp.xz, dens, normalize(sun.xz + vec2<f32>(0.0001)));
        let leaf = mix(vec3<f32>(0.035, 0.075, 0.022), vec3<f32>(0.075, 0.13, 0.03), cr.z);
        let crown_col = leaf * (0.55 + 0.9 * cr.y);
        // Shade under the trees only where there are trees.
        let under = albedo * mix(1.0, 0.35, smoothstep(0.05, 0.4, dens));
        // Averaged canopy: cover is the density, tinted a little by the forest's moisture.
        let mean_leaf = mix(vec3<f32>(0.05, 0.085, 0.03), vec3<f32>(0.035, 0.07, 0.03), moist) * (0.75 + 0.5 * vnoise(wp.xz * 0.004));
        let flat_cover = clamp(smoothstep(0.05, 0.6, dens), 0.0, 0.92);
        let crown_mix = 1.0 - smoothstep(1500.0, 4200.0, eye_dist);
        let covered = mix(mix(under, mean_leaf, flat_cover), mix(under, crown_col, cr.x), crown_mix);
        albedo = mix(albedo, covered, canopy_fade);
        rough = mix(rough, 0.95, canopy_fade * mix(flat_cover, cr.x, crown_mix));
    }

    // Shoreline wetness: dark, smooth band just above the water, wobbling like waves lap it.
    let lap = (patch_noise - 0.5) * 1.2 + 0.25 * sin(wp.x * 0.3 + wp.z * 0.2);
    let wet = (1.0 - smoothstep(0.0, 1.5, height + lap)) * (1.0 - bs);
    albedo = albedo * mix(1.0, 0.42, wet);
    rough = mix(rough, 0.35, wet * 0.8);
    // Streams leave the ground damp.
    let damp = smoothstep(0.55, 0.95, flow) * (1.0 - bs) * 0.45;
    albedo = albedo * mix(1.0, 0.72, damp);

    pbr_input.material.base_color = vec4<f32>(select(albedo, vec3<f32>(0.4), params.levels.w > 1.5), 1.0);
    pbr_input.material.perceptual_roughness = clamp(rough, 0.3, 1.0);
    // Normal map detail averages out with distance; keeping it only adds shimmer and a grid.
    let detail = 1.0 - smoothstep(110.0, 600.0, eye_dist);
    // Mid and far range: the mesh is too coarse for gullies and rock ribs, so fake them with
    // ridged noise stretched along the fall line (water runs downhill), only on steep rock.
    let rocky = clamp(bw.y + bw.w * 0.6, 0.0, 1.0) * smoothstep(0.12, 0.4, slope) * (1.0 - bs * 0.85);
    let mid_fade = smoothstep(90.0, 420.0, eye_dist) * (1.0 - smoothstep(3500.0, 10000.0, eye_dist));
    // Biplanar noise on fixed world axes, stretched in height: on a steep face the ribs run
    // down the fall line, and no direction field is needed (it would swirl).
    var rib = vec3<f32>(0.0);
    if (rocky * mid_fade > 0.01 && is_object == false) {
        let wx = n.z * n.z;
        let wz = n.x * n.x;
        let wsum = max(wx + wz, 0.0001);
        // Two scales: ribs about 22 m wide and 110 m tall, and 70 m by 400 m.
        for (var o = 0; o < 2; o++) {
            let sc = select(vec2<f32>(1.0 / 22.0, 1.0 / 110.0), vec2<f32>(1.0 / 70.0, 1.0 / 400.0), o == 1);
            let amp = select(1.0, 1.6, o == 1);
            let e = 0.12;
            let off = f32(o) * 7.0;
            for (var k = 0; k < 2; k++) {
                // k 0: faces looking along z use x as the horizontal axis; k 1: along x use z.
                let u = select(wp.x, wp.z, k == 1);
                let w = select(wx, wz, k == 1) / wsum;
                let q0 = vec2<f32>(u, wp.y) * sc + off + f32(k) * 3.0;
                let hx0 = 1.0 - abs(2.0 * vnoise(q0 + vec2<f32>(e, 0.0)) - 1.0);
                let hx1 = 1.0 - abs(2.0 * vnoise(q0 - vec2<f32>(e, 0.0)) - 1.0);
                let hy0 = 1.0 - abs(2.0 * vnoise(q0 + vec2<f32>(0.0, e)) - 1.0);
                let hy1 = 1.0 - abs(2.0 * vnoise(q0 - vec2<f32>(0.0, e)) - 1.0);
                let g = vec2<f32>(hx0 - hx1, hy0 - hy1) / (2.0 * e) * sc * amp * w;
                rib += select(vec3<f32>(g.x, g.y, 0.0), vec3<f32>(0.0, g.y, g.x), k == 1);
            }
        }
        // Keep only the part along the surface.
        rib = rib - n * dot(rib, n);
    }
    // Some faces are smooth slabs, some are deeply cut: vary the strength over hundreds of metres.
    let rib_macro = 0.25 + 1.1 * smoothstep(0.25, 0.75, fbm2(wp.xz * 0.0035 + 2.0));
    let n_mid = normalize(n - rib * 13.0 * rib_macro * rocky * mid_fade);
    let n_base = n_mid;
    pbr_input.N = normalize(select(mix(n_base, normal, detail), n_base, params.levels.w > 0.5));
    // Ambient occlusion: the layers' own, hollows, and steep faces catch less sky.
    let hollow = mix(0.62, 1.0, smoothstep(0.35, 0.62, 1.0 - max(concave - 0.5, 0.0) * 1.6));
    let cavity = clamp(0.8 + 0.2 * pbr_input.N.y, 0.0, 1.0) * hollow;
    pbr_input.diffuse_occlusion = vec3<f32>(mix(1.0, cavity * mix(1.0, ao, 0.8 * detail), 0.85));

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
