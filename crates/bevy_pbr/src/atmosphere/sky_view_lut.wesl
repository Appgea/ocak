import package::atmosphere::clouds::cloud_sky;
import package::{
    atmosphere::{
        bindings::{settings, atmosphere, atmosphere_transforms, atmosphere_lut_sampler},
        functions::{
            sky_view_lut_r_mu_azimuth_to_uv, direction_world_to_atmosphere,
            get_view_position, raymarch_atmosphere,
            max_atmosphere_distance, direction_atmosphere_to_world,
            sky_view_lut_uv_to_zenith_azimuth, zenith_azimuth_to_ray_dir,
        },
    }
};

import bevy_render::{
    view::View,
    maths::HALF_PI,
};
import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@group(0) @binding(13) var sky_view_lut_out: texture_storage_2d<rgba16float, write>;

@group(0) @binding(16) var previous_sky: texture_2d<f32>;

@compute
@workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) idx: vec3<u32>) {
    if any(idx.xy >= settings.sky_view_lut_size) { return; }
    let uv = (vec2<f32>(idx.xy) + select(0.0, 0.5, settings.cloud_layer.z > 0.0)) / vec2<f32>(settings.sky_view_lut_size);

    let cam_pos = get_view_position();
    let r = length(cam_pos);
    var zenith_azimuth = sky_view_lut_uv_to_zenith_azimuth(r, uv);

    let ray_dir_as = zenith_azimuth_to_ray_dir(zenith_azimuth.x, zenith_azimuth.y);
    let ray_dir_ws = direction_atmosphere_to_world(ray_dir_as);

    let history = atmosphere_transforms.history_delta;
    let checker = (idx.x & 1u) + 2u*(idx.y & 1u);
    if history.w > 0.0 && checker != u32(history.w-1.0) && ray_dir_ws.y > 0.015 {
        if dot(history.xyz,history.xyz)<0.000001 {
            textureStore(sky_view_lut_out,idx.xy,textureLoad(previous_sky,idx.xy,0));
            return;
        }
        let altitude = settings.cloud_layer.x + 0.45*settings.cloud_layer.y;
        let t = (altitude-(r-atmosphere.inner_radius))/ray_dir_ws.y;
        if t > 0.0 {
            let old_ray = direction_world_to_atmosphere(normalize(ray_dir_ws*t + history.xyz));
            let old_uv = sky_view_lut_r_mu_azimuth_to_uv(max(atmosphere.inner_radius+0.5,r-history.y),old_ray.y,atan2(old_ray.x,-old_ray.z));
            textureStore(sky_view_lut_out,idx.xy,textureSampleLevel(previous_sky,atmosphere_lut_sampler,old_uv,0.0));
            return;
        }
    }

    let world_pos = cam_pos;
    let up = normalize(world_pos);
    let mu = dot(ray_dir_ws, up);
    let t_max = max_atmosphere_distance(r, mu);

    let result = raymarch_atmosphere(world_pos, ray_dir_ws, t_max, settings.sky_view_lut_samples, uv, true);

    textureStore(sky_view_lut_out, idx.xy, cloud_sky(cam_pos, ray_dir_ws, result.inscattering, 78000.0));
}
