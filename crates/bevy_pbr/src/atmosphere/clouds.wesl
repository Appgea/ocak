import package::atmosphere::{
    bindings::{settings, atmosphere, lights, view},
    functions::{sample_transmittance_lut, sample_multiscattering_lut},
};
@group(0) @binding(14) var noise: texture_3d<f32>;
@group(0) @binding(15) var periodic: sampler;

fn density(pos: vec3<f32>) -> f32 {
    let layer = settings.cloud_layer;
    let h = (pos.y-layer.x)/layer.y;
    if h <= 0.0 || h >= 1.0 { return 0.0; }
    let p = vec3(pos.x+settings.cloud_weather.x, pos.y, pos.z+settings.cloud_weather.y);
    // A horizontal slice controls regional coverage and cloud type.
    let weather = textureSampleLevel(noise, periodic, vec3(p.xz/58000.0,0.31),0.0);
    let tower = saturate(settings.cloud_weather.z + weather.b*0.4-0.2);
    let cap = mix(0.35,1.0,tower);
    let profile = smoothstep(0.0,0.11,h)*(1.0-smoothstep(0.25*cap,cap,h));
    // Bend the large cloud bodies before eroding their edges at smaller scales.
    let warp = textureSampleLevel(noise, periodic, p/7300.0, 0.0).gba;
    let shape = textureSampleLevel(noise, periodic, p/14200.0 + 0.085*warp, 0.0);
    let detail = textureSampleLevel(noise, periodic, p/2400.0, 0.0);
    let body = shape.r*0.66 + shape.g*0.34 + (weather.r-0.5)*0.95;
    let threshold = mix(0.82,0.14,layer.w);
    return saturate((body-threshold-(1.0-profile)*0.55-(1.0-detail.g)*0.19+(detail.b-0.5)*0.12+(detail.a-0.5)*0.06+0.032)*7.0);
}

fn hg(mu: f32, g: f32) -> f32 {
    let d = max(0.001,1.0+g*g-2.0*g*mu);
    return (1.0-g*g)/(12.56637*d*sqrt(d));
}

fn cloud_sky(cam: vec3<f32>, ray: vec3<f32>, sky: vec3<f32>, limit: f32) -> vec4<f32> {
    let layer = settings.cloud_layer;
    if layer.z <= 0.0 || layer.w <= 0.0 || abs(ray.y)<0.001 { return vec4(sky,1.0); }
    let origin = vec3(view.world_position.x, length(cam)-atmosphere.inner_radius, view.world_position.z);
    let a = (layer.x-origin.y)/ray.y;
    let b = (layer.x+layer.y-origin.y)/ray.y;
    let start = max(0.0,min(a,b));
    let end = min(min(limit,78000.0),max(a,b));
    if end <= start { return vec4(sky,1.0); }
    let march_steps = i32(clamp(ceil((end-start)/170.0),42.0,90.0));
    let ds = (end-start)/f32(march_steps);
    var sun = vec3(0.0,1.0,0.0);
    var direct = vec3(0.0);
    var ambient = vec3(0.0);
    if lights.n_directional_lights > 0u {
        let light = lights.directional_lights[0];
        sun = light.direction_to_light;
        let r = atmosphere.inner_radius + layer.x + layer.y*0.45;
        direct = light.color.rgb*sample_transmittance_lut(r,sun.y)*smoothstep(-0.02,0.01,sun.y);
        ambient = light.color.rgb*sample_multiscattering_lut(r,sun.y);
    }
    // A broad backward lobe lights the underside. The forward lobe lights the rim.
    let phase = mix(hg(dot(ray,sun),-0.23),hg(dot(ray,sun),0.76),0.78);
    var tr = 1.0;
    var radiance = vec3(0.0);
    for(var i=0; i<march_steps; i++) {
        let p = origin + ray*(start+(f32(i)+0.5)*ds);
        let extinction = density(p)*layer.z*0.004;
        if extinction > 0.00001 {
            var tau = 0.0;
            var step_light = 90.0;
            var dist = 0.0;
            for(var j=0; j<5; j++) {
                tau += density(p+sun*(dist+0.5*step_light))*step_light;
                dist += step_light;
                step_light *= 1.85;
            }
            tau *= layer.z*0.004;
            let sky_visibility = mix(0.28,1.25,smoothstep(0.0,0.65,(p.y-layer.x)/layer.y));
            let scattering = phase*exp(-tau) + 0.046*exp(-tau*0.45) + 0.018*exp(-tau*0.18);
            let powder = 1.0 - 0.45*exp(-extinction*300.0);
            let source = ambient*sky_visibility + direct*scattering*powder;
            let opacity = 1.0-exp(-extinction*ds);
            radiance += tr*opacity*source;
            tr *= 1.0-opacity;
            if tr < 0.008 { break; }
        }
    }
    let haze = exp(-start/44000.0);
    return vec4(mix(sky,radiance+tr*sky,haze), tr);
}
