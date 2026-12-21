//! The film grain postprocessing effect.

/// See `package::effect_stack::FilmGrain` for more information on these fields.
struct FilmGrainSettings {
    intensity: f32,
    size: f32,
    seed: f32,
    unused: u32,
}

@group(0) @binding(6) var<uniform> film_grain_settings: FilmGrainSettings;

// A small integer hash. Good enough for noise, cheap on every GPU.
fn grain_hash(v: vec3<u32>) -> u32 {
    var x = v.x * 1664525u + v.y * 1013904223u + v.z * 22695477u;
    x ^= x >> 16u;
    x *= 2246822519u;
    x ^= x >> 13u;
    x *= 3266489917u;
    x ^= x >> 16u;
    return x;
}

// Two hashes make triangular noise in [-1, 1], close enough to Gaussian.
fn grain_noise(cell: vec2<i32>, seed: u32) -> f32 {
    let cx = bitcast<u32>(cell.x);
    let cy = bitcast<u32>(cell.y);
    let a = f32(grain_hash(vec3<u32>(cx, cy, seed))) * (1.0 / 4294967295.0);
    let b = f32(grain_hash(vec3<u32>(cx + 7919u, cy + 104729u, seed ^ 0x9e3779b9u))) * (1.0 / 4294967295.0);
    return a + b - 1.0;
}

fn film_grain(frag_coord: vec2<f32>, color: vec3<f32>) -> vec3<f32> {
    let intensity = film_grain_settings.intensity;
    if (intensity < 1e-4) {
        return color;
    }
    let cell = vec2<i32>(floor(frag_coord / max(film_grain_settings.size, 1.0)));
    let n = grain_noise(cell, u32(abs(film_grain_settings.seed)));
    // Triangular noise on [-1, 1] has a standard deviation of 1/sqrt(6).
    let stops = n * intensity * 2.449;
    // Fade the grain out in deep blacks, where real grain is hidden by the black level.
    let luma = dot(color, vec3<f32>(0.2126, 0.7152, 0.0722));
    let fade = smoothstep(0.0, 0.002, luma);
    return color * exp2(stops * fade);
}
