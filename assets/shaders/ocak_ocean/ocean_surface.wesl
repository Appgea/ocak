// Ocean surface: projected grid vertex shader + Bevy PBR lighting with water-specific inputs.
//
// Vertex: every grid vertex is a point on the screen. We shoot a ray through it, hit the (slightly
// curved) sea, and displace that point with the FFT cascades. No seams, and the grid reaches the
// horizon. Fragment: normals and roughness come from the cascade slope textures, then Bevy's
// lighting does sun, shadows and sky reflection. Water colour, foam and subsurface glow are added.

import bevy_pbr::render::{
    forward_io::{Vertex, VertexOutput, FragmentOutput, decompress_vertex},
    mesh_view_bindings::{view, lights},
    mesh_functions,
    view_transformations::position_world_to_clip,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{apply_pbr_lighting, main_pass_post_lighting_processing},
};

struct OceanParams {
    // xyz: patch length per cascade in metres, w: planet radius in metres.
    lengths: vec4<f32>,
    // x: sea level, y: max distance, z: grid step in ndc, w: time.
    view: vec4<f32>,
    // rgb: scattered colour of deep water, w: subsurface strength.
    water_deep: vec4<f32>,
    // rgb: tint of shallow water, w: foam brightness.
    water_shallow: vec4<f32>,
    // rgb: absorption per metre, w: significant wave height.
    absorb: vec4<f32>,
    // xy: sea floor map origin (world x, z), zw: size in metres.
    bed: vec4<f32>,
    // x: sea floor on, y: shore foam width, z: foam detail scale, w: subsurface power.
    misc: vec4<f32>,
    // xy: wind direction (unit), z: foam strength, w: smallest roughness.
    wind: vec4<f32>,
    // x: grid step in ndc, y: lowest grid ndc y, z: highest grid ndc y, w: horizon squeeze power.
    grid: vec4<f32>,
}

@group(constants::MATERIAL_BIND_GROUP) @binding(100) var<uniform> ocean: OceanParams;
@group(constants::MATERIAL_BIND_GROUP) @binding(101) var disp_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(102) var disp_samp: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(103) var slope_tex: texture_2d_array<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(104) var slope_samp: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(105) var foam_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(106) var foam_samp: sampler;
@group(constants::MATERIAL_BIND_GROUP) @binding(107) var bed_tex: texture_2d<f32>;
@group(constants::MATERIAL_BIND_GROUP) @binding(108) var bed_samp: sampler;

const PI: f32 = 3.14159265;

// Height of the sea floor in world Y at a world position. Very deep where the map is off.
fn bed_height(p: vec2<f32>) -> f32 {
    if ocean.misc.x < 0.5 {
        return -1000.0;
    }
    let uv = (p - ocean.bed.xy) / ocean.bed.zw;
    if any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) {
        return -1000.0;
    }
    return textureSampleLevel(bed_tex, bed_samp, uv, 0.0).r;
}

// Waves flatten as the water gets shallow.
fn shallow_damping(depth: f32) -> f32 {
    return smoothstep(0.0, 6.0, depth);
}

// Moves grid rows toward the horizon so they are denser there, and leaves the rest alone.
// Returns the new offset from the horizon and how much it stretches the spacing (1 = none).
fn squeeze(g: f32, p: f32) -> vec2<f32> {
    let a = abs(g);
    let xc = 0.5;
    let gc = xc * pow(p, -1.0 / (p - 1.0));
    if a < gc {
        let r = a / xc;
        return vec2<f32>(sign(g) * xc * pow(r, p), p * pow(r, p - 1.0));
    }
    return vec2<f32>(sign(g) * (gc / p + (a - gc)), 1.0);
}

@vertex
fn vertex(vertex_no_morph: Vertex) -> VertexOutput {
    var out: VertexOutput;
    let v = decompress_vertex(vertex_no_morph, vertex_no_morph.instance_index);
    var ndc = v.position.xy * 2.0 - 1.0;
    let cam = view.world_from_view[3].xyz;

    // Squeeze grid rows toward the horizon. Rows there cover kilometres of sea each.
    var warp_scale = 1.0;
    let fwd = -view.world_from_view[2].xyz;
    let hl = length(fwd.xz);
    if hl > 0.02 {
        let hf = vec3<f32>(fwd.x / hl, 0.0, fwd.z / hl);
        let hp = view.clip_from_world * vec4<f32>(cam + hf * 1000.0, 1.0);
        let hn = hp.y / hp.w;
        if hp.w > 0.0 {
            let w = squeeze(ndc.y - hn, ocean.grid.w);
            ndc.y = hn + w.x;
            warp_scale = w.y;
        }
    }

    // Ray through this screen point.
    let near4 = view.world_from_clip * vec4<f32>(ndc, 1.0, 1.0);
    let dir = normalize(near4.xyz / near4.w - cam);

    let sea = ocean.view.x;
    let R2 = 2.0 * ocean.lengths.w;
    let h = cam.y - sea;
    let dxz = vec2<f32>(dir.x, dir.z);
    let dxz_len = length(dxz);
    var ground: f32; // horizontal distance from the camera
    if h > 0.0 {
        // Intersect the ray with a paraboloid y = -d^2 / 2R, a stand-in for the round planet.
        let A = dxz_len * dxz_len / R2;
        let disc = dir.y * dir.y - 4.0 * A * h;
        if dir.y < 0.0 && disc >= 0.0 {
            let t = 2.0 * h / (-dir.y + sqrt(disc));
            ground = t * dxz_len;
        } else {
            ground = sqrt(R2 * h); // the horizon
        }
    } else {
        // Camera under the surface: flat sea above us.
        if dir.y > 0.01 {
            ground = (-h / dir.y) * dxz_len;
        } else {
            ground = ocean.view.y;
        }
    }
    ground = min(ground, ocean.view.y);
    var hdir = vec2<f32>(1.0, 0.0);
    if dxz_len > 1e-5 {
        hdir = dxz / dxz_len;
    }
    let rest = cam.xz + hdir * ground;

    // Size of one grid cell on the water, to pick how blurry a mip to read.
    let dist = length(vec3<f32>(rest.x - cam.x, -h, rest.y - cam.z));
    let f = view.clip_from_view[1][1];
    let stretch = clamp(1.0 / max(abs(dir.y), 0.05), 1.0, 6.0);
    let cell = dist * ocean.grid.x * warp_scale * v.uv.x / f * stretch;

    var d = vec3<f32>(0.0);
    for (var c = 0; c < 3; c++) {
        let L = ocean.lengths[c];
        let lod = max(log2(cell / (L / 256.0)), 0.0);
        d += textureSampleLevel(disp_tex, disp_samp, rest / L, c, lod).xyz;
    }
    // Shallow water: waves shrink toward the shore.
    let bed = bed_height(rest);
    let depth = sea - bed;
    d *= shallow_damping(depth);

    let curve = -(ground * ground) / R2;
    let world = vec3<f32>(rest.x + d.x, sea + curve + d.y, rest.y + d.z);

    out.world_position = vec4<f32>(world, 1.0);
    out.position = position_world_to_clip(world);
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0);
@if(VERTEX_UVS_A)
    out.uv = rest;
@if(VERTEX_OUTPUT_INSTANCE_INDEX)
    out.instance_index = vertex_no_morph.instance_index;
    return out;
}

fn hash12(p: vec2<f32>) -> f32 {
    var q = fract(p * vec2<f32>(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

@fragment
fn fragment(in: VertexOutput, @builtin(front_facing) is_front: bool) -> FragmentOutput {
    var pbr_input = pbr_input_from_standard_material(in, is_front);
    let rest = in.uv;
    let P = in.world_position.xyz;
    let V = pbr_input.V;

    // Slopes, foam and lost slope variance from the cascades. The mips take care of distance.
    var s = vec2<f32>(0.0);
    var foam = 0.0;
    var lost = 0.0;
    for (var c = 0; c < 3; c++) {
        let L = ocean.lengths[c];
        let t = textureSample(slope_tex, slope_samp, rest / L, c);
        s += t.xy;
        foam = max(foam, t.z);
        // Mean of squares minus square of the mean: the slope energy the mip threw away.
        lost += max(t.w - dot(t.xy, t.xy), 0.0);
    }

    let bed = bed_height(P.xz);
    let depth = max(ocean.view.x - bed, 0.0);
    let damp = shallow_damping(depth);
    s *= damp;

    var N = normalize(vec3<f32>(-s.x, 1.0, -s.y));

    if !is_front {
        // Seen from under the water. A ray from the eye bends as it leaves the water (Snell).
        // Inside the window it sees the sky. Beyond the critical angle the surface is a mirror
        // of the water volume (total internal reflection).
        let sun = lights.directional_lights[0];
        let lum = sun.color.rgb * view.exposure;
        let T = refract(-V, -N, 1.33);
        let teal = vec3<f32>(0.010, 0.085, 0.115);
        let dist_up = length(P - view.world_from_view[3].xyz);
        let tint = exp(-ocean.absorb.rgb * dist_up * 0.35);
        var col = teal * lum * 0.30;
        if dot(T, T) > 1e-4 {
            let Tn = normalize(T);
            let cos_t = clamp(Tn.y, 0.0, 1.0);
            let fres = 0.02 + 0.98 * pow(1.0 - cos_t, 5.0);
            let sky_tint = mix(vec3<f32>(0.75, 0.88, 1.0), vec3<f32>(1.0, 0.98, 0.95), 1.0 - cos_t);
            let sky = lum * (0.035 + 0.08 * (1.0 - cos_t * 0.6)) * sky_tint;
            let disc = smoothstep(0.99996, 0.999993, dot(Tn, sun.direction_to_light));
            let glow = pow(max(dot(Tn, sun.direction_to_light), 0.0), 400.0) * 0.6;
            let seen = (sky + lum * (disc * 400.0 + glow)) * tint;
            col = mix(seen * (1.0 - fres), col, fres);
        }
        var uw: FragmentOutput;
        uw.color = vec4<f32>(col, 1.0);
        return uw;
    }
    // A reflection that points under the horizon would see the planet's ground in the sky map.
    // Real waves would reflect other waves there. Lean the normal up until it reflects the sky.
    let refl = reflect(-V, N);
    N = normalize(N + vec3<f32>(0.0, 1.0, 0.0) * clamp(0.1 - refl.y, 0.0, 1.0) * 2.5 * select(0.0, 1.0, is_front));

    // Roughness from the lost slope variance (Bruneton 2010, Toksvig style). GGX alpha squared.
    let alpha2 = ocean.wind.w * ocean.wind.w + 0.5 * lost * damp;
    var rough = sqrt(sqrt(alpha2));

    // Foam: simulation foam (crests) broken up by a detail texture, plus a band at the shore.
    let drift = ocean.wind.xy * ocean.view.w * 0.15;
    let fd = textureSample(foam_tex, foam_samp, rest * ocean.misc.z + drift);
    let fd2 = textureSample(foam_tex, foam_samp, rest * ocean.misc.z * 0.31 - drift * 0.5 + 0.37);
    let detail = fd.r * 0.6 + fd2.g * 0.4;
    // Where the simulation says foam, the detail texture decides which bubbles show.
    let cover = clamp(foam * ocean.wind.z, 0.0, 1.5);
    let thr = 1.0 - cover * 1.15;
    var foam_amt = smoothstep(thr, thr + 0.22, detail) * smoothstep(0.02, 0.2, cover);
    // Shore foam, where the water is thin.
    let shore_w = max(ocean.misc.y, 0.01);
    let shore = (1.0 - smoothstep(0.0, shore_w, depth)) * select(0.0, 1.0, ocean.misc.x > 0.5);
    let wash = 0.5 + 0.5 * sin(ocean.view.w * 1.1 - depth * 1.6);
    foam_amt = max(foam_amt, smoothstep(0.35, 0.8, shore * (0.3 + detail) * (0.5 + 0.5 * wash)));
    foam_amt = clamp(foam_amt, 0.0, 1.0);

    // Body colour: deep water scatters blue-green, shallow water shows a sandy tint.
    let trans = exp(-ocean.absorb.rgb * depth);
    var body = mix(ocean.water_deep.rgb, ocean.water_shallow.rgb, trans * trans);
    // Wave height tints the body: crests hold less deep colour.
    let hgt = (P.y - ocean.view.x) / max(ocean.absorb.w, 0.3);
    body *= 1.0 + 0.25 * clamp(hgt, -1.0, 1.0);

    let foam_col = vec3<f32>(0.82, 0.85, 0.87) * ocean.water_shallow.w;
    pbr_input.material.base_color = vec4<f32>(mix(body, foam_col, foam_amt), 1.0);
    pbr_input.material.perceptual_roughness = clamp(mix(rough, 0.85, foam_amt), 0.02, 1.0);
    pbr_input.material.reflectance = mix(pbr_input.material.reflectance, vec3<f32>(0.0), foam_amt * 0.9);
    pbr_input.N = N;
    pbr_input.world_normal = vec3<f32>(0.0, select(-1.0, 1.0, is_front), 0.0);

    var out: FragmentOutput;
    out.color = apply_pbr_lighting(pbr_input);

    // Subsurface glow: sunlight shining through thin crests toward the camera.
    let sun = lights.directional_lights[0];
    let Ls = sun.direction_to_light;
    let back = pow(clamp(dot(V, -normalize(Ls + N * 0.3)), 0.0, 1.0), ocean.misc.w);
    let crest = clamp(hgt * 0.6 + 0.45, 0.0, 1.0);
    let sss_col = ocean.water_deep.w * ocean.water_shallow.rgb * back * crest * (1.0 - foam_amt);
    let up_lit = clamp(Ls.y * 4.0, 0.0, 1.0);
    out.color += vec4<f32>(sss_col * sun.color.rgb * view.exposure * up_lit * 0.08, 0.0);

    out.color = main_pass_post_lighting_processing(pbr_input, out.color);
    return out;
}
