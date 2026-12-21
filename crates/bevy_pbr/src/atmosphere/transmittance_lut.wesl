import package::atmosphere::{
    bindings::{settings, view, lights},
    clouds::density,
    functions::{
        sample_density_lut, get_local_r, max_atmosphere_distance,
        MIDPOINT_RATIO, ABSORPTION_DENSITY, SCATTERING_DENSITY
    },
    bruneton_functions::transmittance_lut_uv_to_r_mu,
};

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@group(0) @binding(13) var transmittance_lut_out: texture_storage_2d<rgba16float, write>;

@compute 
@workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) idx: vec3<u32>) {
    let uv: vec2<f32> = (vec2<f32>(idx.xy) + 0.5) / vec2<f32>(settings.transmittance_lut_size);
    // map UV coordinates to view height (r) and zenith cos angle (mu)
    let r_mu = transmittance_lut_uv_to_r_mu(uv);

    // compute the optical depth from view height r to the top atmosphere boundary
    let optical_depth = ray_optical_depth(r_mu.x, r_mu.y, settings.transmittance_lut_samples);
    let transmittance = exp(-optical_depth);

    var shadow = 1.0;
    let layer = settings.cloud_layer;
    if layer.z > 0.0 && layer.w > 0.0 && lights.n_directional_lights > 0u {
        let sun = lights.directional_lights[0].direction_to_light;
        if sun.y > 0.01 {
            let origin = view.world_position.xz + (uv-0.5)*32000.0;
            let ds = layer.y/(12.0*sun.y);
            var optical_depth_cloud = 0.0;
            for(var i=0; i<12; i++) {
                let t = layer.x/sun.y + (f32(i)+0.5)*ds;
                optical_depth_cloud += density(vec3(origin.x,0.0,origin.y)+sun*t);
            }
            shadow = exp(-optical_depth_cloud*ds*layer.z*0.004);
        }
    }
    textureStore(transmittance_lut_out, idx.xy, vec4(transmittance, shadow));
}

/// Compute the optical depth of the atmosphere from the ground to the top atmosphere boundary
/// at a given view height (r) and zenith cos angle (mu)
fn ray_optical_depth(r: f32, mu: f32, sample_count: u32) -> vec3<f32> {
    let t_max = max_atmosphere_distance(r, mu);
    var optical_depth = vec3<f32>(0.0f);
    var prev_t = 0.0f;

    for (var i = 0u; i < sample_count; i++) {
        let t_i = t_max * (f32(i) + MIDPOINT_RATIO) / f32(sample_count);
        let dt = t_i - prev_t;
        prev_t = t_i;

        let r_i = get_local_r(r, mu, t_i);

        // PERF: A possible later optimization would be to sample at `component = 0.5`
        // (getting the average of the two rows) and then multiplying by 2 to find the sum. 
        let absorption = sample_density_lut(r_i, ABSORPTION_DENSITY);
        let scattering = sample_density_lut(r_i, SCATTERING_DENSITY);
        let extinction = absorption + scattering;
        optical_depth += extinction * dt;
    }

    return optical_depth;
}
