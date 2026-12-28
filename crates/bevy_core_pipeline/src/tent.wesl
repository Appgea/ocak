/// Makes a small picture larger and softer: nine samples around `uv`, one pixel of the small picture apart, with the
/// weights 1 2 1, 2 4 2, 1 2 1. `linear` has to filter between pixels.
///
/// Together the nine samples mix 4 by 4 pixels. Four samples do the same: each stands between 2 by 2 of these pixels, at
/// the place where the filter gives them their weights.
fn sample_tent(picture: texture_2d<f32>, linear: sampler, uv: vec2<f32>) -> vec3<f32> {
    let size = vec2<f32>(textureDimensions(picture));
    let place = uv * size - 0.5;
    // The second of the four pixels in each direction, and how far `uv` is from it to the third.
    let second = floor(place);
    let way = place - second;

    // The weights of the four pixels are 1 - way, 2 - way, 1 + way and way.
    let low_weight = 3.0 - 2.0 * way;
    let high_weight = 1.0 + 2.0 * way;
    let low = (second - 0.5 + (2.0 - way) / low_weight) / size;
    let high = (second + 1.5 + way / high_weight) / size;

    var sum = textureSampleLevel(picture, linear, low, 0.0).rgb * (low_weight.x * low_weight.y);
    sum += textureSampleLevel(picture, linear, vec2<f32>(high.x, low.y), 0.0).rgb * (high_weight.x * low_weight.y);
    sum += textureSampleLevel(picture, linear, vec2<f32>(low.x, high.y), 0.0).rgb * (low_weight.x * high_weight.y);
    sum += textureSampleLevel(picture, linear, high, 0.0).rgb * (high_weight.x * high_weight.y);
    return sum / 16.0;
}
