// Filter exposed linear radiance before temporal processing and tone mapping.
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var depth: texture_depth_2d;
@group(0) @binding(2) var material: texture_2d<u32>;
@group(0) @binding(3) var destination: texture_storage_2d<rgba16float, write>;
@id(0) override radius: i32 = 1;

fn surface_normal(packed: u32) -> vec3f {
    let xy = vec2f(f32(packed & 4095u), f32((packed >> 12u) & 4095u)) / 4095.0 * 2.0 - 1.0;
    var n = vec3f(xy, 1.0 - abs(xy.x) - abs(xy.y));
    let fold = max(-n.z, 0.0);
    n.x += select(fold, -fold, n.x >= 0.0);
    n.y += select(fold, -fold, n.y >= 0.0);
    return normalize(n);
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = vec2i(textureDimensions(source));
    let p = vec2i(id.xy);
    if any(p >= size) { return; }
    let center = textureLoad(source, p, 0);
    let z = textureLoad(depth, p, 0);
    let surface = textureLoad(material, p, 0);
    let normal = surface_normal(surface.a);
    var sum = center.rgb;
    var weight = 1.0;
    for (var y = -radius; y <= radius; y++) {
        for (var x = -radius; x <= radius; x++) {
            let q = p + vec2i(x, y);
            if (x == 0 && y == 0) || any(q < vec2i(0)) || any(q >= size) { continue; }
            let neighbor = textureLoad(material, q, 0);
            // Reject changes in base color, roughness, emission and metallicity.
            if any(surface.rgb != neighbor.rgb) { continue; }
            let dz = abs(textureLoad(depth, q, 0) - z);
            let edge = max(0.0, 1.0 - dz / max(0.025 * z, 0.000001));
            let alignment = smoothstep(0.85, 0.99, dot(normal, surface_normal(neighbor.a)));
            let w = edge * alignment / (1.0 + f32(x*x + y*y));
            sum += w * textureLoad(source, q, 0).rgb;
            weight += w;
        }
    }
    textureStore(destination, p, vec4f(sum / weight, center.a));
}
