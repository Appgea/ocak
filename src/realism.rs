//! Daylight rendering for metre-scale scenes. Add the plugin after DefaultPlugins.
use crate::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::{CameraMainTextureUsages, Exposure},
    core_pipeline::tonemapping::Tonemapping,
    light::{
        atmosphere::ScatteringMedium, light_consts::lux, Atmosphere, AtmosphereEnvironmentMapLight,
        CascadeShadowConfigBuilder, SunDisk,
    },
    pbr::{
        AtmosphereSettings, ContactShadows, DefaultOpaqueRendererMethod,
        ScreenSpaceAmbientOcclusion,
    },
    post_process::bloom::Bloom,
    prelude::*,
    render::{render_resource::TextureUsages, renderer::RenderDevice, settings::WgpuFeatures},
    solari::prelude::{RaytracingMesh3d, SolariLighting, SolariPlugins},
};

/// Applies daylight camera settings to new 3D cameras and supplies a sun and sky.
#[derive(Default)]
pub enum RealismPlugin {
    /// Select Solari when the render device supports all required features.
    #[default]
    Auto,
    /// Use sky lighting, contact shadows and ambient occlusion on the raster renderer.
    Raster,
    /// Also update a scene-authored software probe volume from tagged geometry.
    RasterProbes,
}

impl Plugin for RealismPlugin {
    fn build(&self, app: &mut App) {
        if matches!(self, Self::RasterProbes) {
            app.add_plugins(crate::pbr::software_probes::SoftwareProbePlugin);
        } else if matches!(self, Self::Auto) {
            app.add_plugins(SolariPlugins);
        }
    }

    fn finish(&self, app: &mut App) {
        let ray = matches!(self, Self::Auto)
            && app
                .world()
                .resource::<RenderDevice>()
                .features()
                .contains(SolariPlugins::required_wgpu_features());
        if ray {
            app.add_systems(PostStartup, daylight::<true>)
                .add_systems(PostUpdate, (configure_cameras::<true>, register_meshes));
        } else {
            app.add_systems(PostStartup, daylight::<false>)
                .add_systems(PostUpdate, configure_cameras::<false>);
            if matches!(self, Self::Auto) {
                app.insert_resource(DefaultOpaqueRendererMethod::forward());
            }
        }
    }
}

fn daylight<const RAY: bool>(
    mut commands: Commands,
    device: Res<RenderDevice>,
    mut media: ResMut<Assets<ScatteringMedium>>,
    skies: Query<&Atmosphere>,
    suns: Query<&DirectionalLight>,
) {
    if skies.is_empty() && device.features().contains(WgpuFeatures::FLOAT32_FILTERABLE) {
        commands.spawn(Atmosphere::earth(
            media.add(ScatteringMedium::earth(256, 256)),
        ));
    }
    if suns.is_empty() {
        commands.spawn((
            DirectionalLight {
                illuminance: lux::RAW_SUNLIGHT,
                shadow_maps_enabled: !RAY,
                contact_shadows_enabled: !RAY,
                ..default()
            },
            SunDisk::EARTH,
            CascadeShadowConfigBuilder {
                first_cascade_far_bound: 8.0,
                maximum_distance: 120.0,
                ..default()
            }
            .build(),
            Transform::from_xyz(-4., 6., 3.).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    }
}

fn configure_cameras<const RAY: bool>(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cameras: Query<(Entity, &CameraMainTextureUsages), Added<Camera3d>>,
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))] rr: Option<
        Res<crate::anti_alias::dlss::DlssRayReconstructionSupported>,
    >,
) {
    for (entity, usages) in &cameras {
        let mut camera = commands.entity(entity);
        camera.insert((
            Exposure { ev100: 13.0 },
            Tonemapping::AcesFitted,
            Bloom::NATURAL,
            Msaa::Off,
        ));
        if device.features().contains(WgpuFeatures::FLOAT32_FILTERABLE) {
            camera.insert(AtmosphereSettings::default());
            if device.limits().max_storage_textures_per_shader_stage >= 6 {
                camera.insert(AtmosphereEnvironmentMapLight::default());
            }
        } else {
            camera.insert(AmbientLight {
                color: Color::srgb(0.75, 0.85, 1.0),
                brightness: 2500.0,
                ..default()
            });
        }
        if RAY {
            camera.insert((
                SolariLighting {
                    restir: true,
                    // Measured (ocak-integrate): halves the error against the path-traced
                    // reference for about 0.4 ms at 1080p.
                    denoise: true,
                    ..default()
                },
                (*usages).with(TextureUsages::STORAGE_BINDING),
            ));
            #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
            if rr.is_some() {
                use crate::anti_alias::dlss::{Dlss, DlssRayReconstructionFeature};
                camera.insert(Dlss::<DlssRayReconstructionFeature>::default());
                continue;
            }
        } else {
            camera.insert(ContactShadows::default());
            if device.limits().max_storage_textures_per_shader_stage >= 5 {
                camera.insert(ScreenSpaceAmbientOcclusion::default());
            }
        }
        camera.insert(TemporalAntiAliasing::default());
    }
}

fn register_meshes(
    mut commands: Commands,
    mut removed_meshes: RemovedComponents<Mesh3d>,
    mut removed_materials: RemovedComponents<MeshMaterial3d<StandardMaterial>>,
    meshes: Query<
        (Entity, &Mesh3d),
        (
            With<MeshMaterial3d<StandardMaterial>>,
            Or<(Changed<Mesh3d>, Added<MeshMaterial3d<StandardMaterial>>)>,
        ),
    >,
) {
    for entity in removed_meshes.read().chain(removed_materials.read()) {
        commands.entity(entity).try_remove::<RaytracingMesh3d>();
    }
    for (entity, mesh) in &meshes {
        commands
            .entity(entity)
            .insert(RaytracingMesh3d(mesh.0.clone()));
    }
}
