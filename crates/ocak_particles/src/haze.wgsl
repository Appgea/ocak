@group(0) @binding(0) var scene: texture_2d<f32>;
@group(0) @binding(1) var linear_clamp: sampler;
@group(0) @binding(2) var offsets: texture_2d<f32>;

struct Out { @builtin(position) clip: vec4f, @location(0) uv: vec2f }

@vertex fn vertex(@builtin(vertex_index) v: u32) -> Out {
    let uv = vec2f(f32((v << 1u) & 2u), f32(v & 2u));
    return Out(vec4f(uv * 2. - 1., 0., 1.) * vec4f(1., -1., 1., 1.), uv);
}

@fragment fn bend(s: Out) -> @location(0) vec4f {
    let off = textureSampleLevel(offsets, linear_clamp, s.uv, 0.).xy;
    return textureSampleLevel(scene, linear_clamp, s.uv + off, 0.);
}
