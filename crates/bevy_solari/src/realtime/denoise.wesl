import bevy_pbr::deferred::types::unpack_24bit_normal;
import bevy_pbr::render::rgb9e5::{rgb9e5_to_vec3_, vec3_to_rgb9e5_};
import bevy_render::utils::octahedral_decode;
import package::realtime::bindings::{constants, depth_buffer, gbuffer, load_motion_vector, previous_view, view, view_output};
import package::realtime::gbuffer_utils::reconstruct_world_position;

@group(2) @binding(0) var history: texture_storage_2d<rgba32uint, read_write>;
@group(2) @binding(1) var accumulation: texture_storage_2d<rgba32uint, read_write>;

fn albedo(g: vec4<u32>) -> vec3<f32> {
    return max(pow(unpack4x8unorm(g.x).rgb, vec3(2.2)), vec3(0.04));
}

fn signal(p: vec2<u32>, g: vec4<u32>) -> vec3<f32> {
    let emission = rgb9e5_to_vec3_(g.y) * view.exposure;
    return max(textureLoad(view_output, p).rgb - emission, vec3(0.0)) / albedo(g);
}

fn normal(bits: u32) -> vec3<f32> {
    return octahedral_decode(unpack_24bit_normal(bits));
}

fn brightness(rgb: vec3<f32>) -> f32 {
    return log2(1.0 + dot(rgb, vec3(0.2126, 0.7152, 0.0722)));
}

@compute @workgroup_size(8, 8)
fn temporal(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = view.main_pass_viewport.zw;
    let p = id.xy;
    if any(p >= vec2u(size)) { return; }
    let depth = textureLoad(depth_buffer, p, 0);
    if depth == 0.0 {
        textureStore(accumulation, p, vec4u(0));
        return;
    }
    let g = textureLoad(gbuffer, p, 0);
    var rgb = signal(p, g);
    let lum = brightness(rgb);
    var variance = 0.0;
    var age = 1.0;
    let prev = round(vec2f(p) - load_motion_vector(p) * size);
    if constants.reset == 0u && all(prev >= vec2f(0)) && all(prev < size) {
        let h = textureLoad(history, vec2u(prev));
        let old_depth = bitcast<f32>(h.w);
        let n = normal(g.w);
        if old_depth > 0.0 && dot(n, normal(h.z)) > 0.9 {
            let world = reconstruct_world_position(p, depth, size, view.world_from_clip);
            let old = reconstruct_world_position(vec2u(prev), old_depth, size, previous_view.world_from_clip);
            if abs(dot(n, old - world)) < max(0.001, 0.003 * distance(world, view.world_position)) {
                let stats = unpack2x16float(h.y);
                let old_rgb = rgb9e5_to_vec3_(h.x);
                let old_lum = brightness(old_rgb);
                var sum = lum;
                var squares = lum * lum;
                var count = 1.0;
                for (var i = 0u; i < 4u; i++) {
                    let offset = array<vec2i, 4>(vec2i(1,0), vec2i(-1,0), vec2i(0,1), vec2i(0,-1))[i];
                    let q = vec2u(clamp(vec2i(p) + offset, vec2i(0), vec2i(size) - 1));
                    let ng = textureLoad(gbuffer, q, 0);
                    if abs(textureLoad(depth_buffer, q, 0) - depth) < depth * 0.04 && dot(normal(ng.w), n) > 0.9 {
                        let l = brightness(signal(q, ng));
                        sum += l;
                        squares += l * l;
                        count += 1.0;
                    }
                }
                let mean = sum / count;
                let sigma = sqrt(max(squares / count - mean * mean, stats.x));
                let limit = 0.08 + 3.0 * sigma;
                let clipped = clamp(old_lum, max(0.0, mean - limit), mean + limit);
                let scale = (exp2(clipped) - 1.0) / max(exp2(old_lum) - 1.0, 0.00001);
                age = min(stats.y + 1.0, 40.0);
                let a = 1.0 / age;
                rgb = mix(old_rgb * scale, rgb, a);
                variance = (1.0 - a) * (stats.x + a * (lum - clipped) * (lum - clipped));
            }
        }
    }
    textureStore(accumulation, p, vec4u(vec3_to_rgb9e5_(rgb), pack2x16float(vec2(variance, age)), g.w, bitcast<u32>(depth)));
}

@compute @workgroup_size(8, 8)
fn spatial(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = id.xy;
    let size = vec2u(view.main_pass_viewport.zw);
    if any(p >= size) { return; }
    let center = textureLoad(accumulation, p);
    textureStore(history, p, center);
    if center.w == 0u { return; }
    let depth = bitcast<f32>(center.w);
    let rgb = rgb9e5_to_vec3_(center.x);
    let lum = brightness(rgb);
    let stats = unpack2x16float(center.y);
    let sigma = max(0.03, sqrt(stats.x / stats.y) * 3.0);
    let world = reconstruct_world_position(p, depth, vec2f(size), view.world_from_clip);
    let n = normal(center.z);
    let tolerance = max(0.001, 0.002 * distance(world, view.world_position));
    var total = 36.0 * rgb;
    var weights = 36.0;
    let kernel = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            if x == 0 && y == 0 { continue; }
            let q = vec2u(clamp(vec2i(p) + vec2i(x,y), vec2i(0), vec2i(size) - 1));
            let h = textureLoad(accumulation, q);
            if h.w == 0u { continue; }
            let neighbor = rgb9e5_to_vec3_(h.x);
            let pos = reconstruct_world_position(q, bitcast<f32>(h.w), vec2f(size), view.world_from_clip);
            let weight = kernel[x + 2] * kernel[y + 2] * pow(max(dot(n, normal(h.z)), 0.0), 32.0)
                * exp2(-abs(dot(n, pos - world)) / tolerance - abs(lum - brightness(neighbor)) / sigma);
            total += weight * neighbor;
            weights += weight;
        }
    }
    let g = textureLoad(gbuffer, p, 0);
    textureStore(view_output, p, vec4(total / weights * albedo(g) + rgb9e5_to_vec3_(g.y) * view.exposure, 1.0));
}
