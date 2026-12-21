@group(0) @binding(0) var output_noise: texture_storage_3d<rgba8unorm, write>;

fn random3(cell: vec3<i32>, period: i32) -> vec3<f32> {
    let c = vec3<u32>((cell + vec3<i32>(period)) % vec3<i32>(period));
    var h = (c.x * 1597334677u) ^ (c.y * 3812015801u) ^ (c.z * 2798796415u);
    h = (h ^ (h >> 16u)) * 2246822519u;
    let bits = vec3<u32>(h, h * 3266489917u, h * 668265263u);
    return vec3<f32>(bits >> vec3<u32>(8u)) / 16777216.0;
}

fn perlin(p: vec3<f32>, period: i32) -> f32 {
    let f = fract(p);
    let u = f*f*f*(f*(6.0*f-15.0)+10.0);
    var value = 0.0;
    for (var i = 0; i < 8; i++) {
        let o = vec3<i32>(i & 1, (i >> 1) & 1, i >> 2);
        let grad = random3(vec3<i32>(floor(p))+o, period)*2.0-1.0;
        let w = mix(1.0-u, u, vec3<f32>(o));
        value += dot(grad, f-vec3<f32>(o))*w.x*w.y*w.z;
    }
    return 0.5+value;
}

fn cells(p: vec3<f32>, period: i32) -> f32 {
    let cell = vec3<i32>(floor(p));
    var nearest = 3.0;
    for(var z = -1; z <= 1; z++) {
        for(var y = -1; y <= 1; y++) {
            for(var x = -1; x <= 1; x++) {
                let o = vec3<i32>(x,y,z);
                let d = vec3<f32>(o) + random3(cell+o, period) - fract(p);
                nearest = min(nearest, dot(d,d));
            }
        }
    }
    return saturate(1.0-sqrt(nearest));
}

@compute @workgroup_size(4,4,4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let p = (vec3<f32>(id)+0.5)/64.0;
    let a = cells(4.0*p,4);
    let b = cells(8.0*p,8);
    let c = cells(16.0*p,16);
    let shape = 0.72 * perlin(p*4.0,4) + 0.28 * a;
    textureStore(output_noise, id, vec4(shape, a, b, c));
}
