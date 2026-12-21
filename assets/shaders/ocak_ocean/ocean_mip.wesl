// Builds one mip level of both ocean textures by averaging 2x2 texels, for every cascade at once.
// Slope, foam and slope energy all average correctly, which keeps the roughness estimate honest.

@group(0) @binding(0) var src_disp: texture_2d_array<f32>;
@group(0) @binding(1) var dst_disp: texture_storage_2d_array<rgba16float, write>;
@group(0) @binding(2) var src_slope: texture_2d_array<f32>;
@group(0) @binding(3) var dst_slope: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn mip(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(dst_disp);
    if id.x >= size.x || id.y >= size.y {
        return;
    }
    let p = vec2<i32>(id.xy) * 2;
    let layer = i32(id.z);
    var d = vec4<f32>(0.0);
    var s = vec4<f32>(0.0);
    for (var j = 0; j < 4; j++) {
        let o = vec2<i32>(j & 1, j >> 1);
        d += textureLoad(src_disp, p + o, layer, 0);
        s += textureLoad(src_slope, p + o, layer, 0);
    }
    textureStore(dst_disp, vec2<i32>(id.xy), layer, d * 0.25);
    textureStore(dst_slope, vec2<i32>(id.xy), layer, s * 0.25);
}
