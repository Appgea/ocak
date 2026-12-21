use crate::{MeshMaterial3d, StandardMaterial};
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, load_embedded_asset, Assets, Handle, RenderAssetUsages};
use bevy_color::ColorToComponents;
use bevy_core_pipeline::schedule::camera_driver;
use bevy_ecs::prelude::*;
use bevy_image::{Image, ImageSampler};
use bevy_light::{DirectionalLight, IrradianceVolume};
use bevy_math::{Mat4, UVec3, Vec3, Vec4};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    render_asset::RenderAssets,
    render_resource::{binding_types::*, *},
    renderer::{RenderContext, RenderDevice, RenderGraph, RenderQueue},
    texture::GpuImage,
    Extract, ExtractSchedule, RenderApp, RenderStartup,
};
use bevy_transform::components::GlobalTransform;

/// Marks a mesh as an occluder, diffuse reflector and optional emitter for software probes.
/// Shapes are centered on the local origin and follow the entity's full world transform.
#[derive(Component, Clone, Copy)]
pub enum ProbeGeometry {
    Box { half_size: Vec3 },
    Ellipsoid { radii: Vec3 },
}

/// Updates one native raster irradiance volume, one Z slice per frame.
/// Spawn the returned bundle with a transform spanning the lighting region.
#[derive(Component)]
pub struct SoftwareProbeVolume;

impl SoftwareProbeVolume {
    pub fn create(images: &mut Assets<Image>, resolution: UVec3) -> (Self, IrradianceVolume) {
        assert!(resolution.min_element() > 0 && resolution.max_element() <= 64);
        let mut image = Image::new_uninit(
            Extent3d {
                width: resolution.x,
                height: resolution.y * 2,
                depth_or_array_layers: resolution.z * 3,
            },
            TextureDimension::D3,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.texture_descriptor.usage |= TextureUsages::STORAGE_BINDING;
        image.sampler = ImageSampler::linear();
        (
            Self,
            IrradianceVolume {
                voxels: images.add(image),
                intensity: 1.,
                ..Default::default()
            },
        )
    }

    pub fn room(images: &mut Assets<Image>) -> (Self, IrradianceVolume) {
        Self::create(images, UVec3::new(12, 6, 12))
    }
}

/// Enables diffuse lighting from tagged geometry and one directional light.
pub struct SoftwareProbePlugin;

impl Plugin for SoftwareProbePlugin {
    fn build(&self, app: &mut App) {
        embedded_asset!(app, "software_probes.wgsl");
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render
                .add_systems(RenderStartup, init)
                .add_systems(ExtractSchedule, extract)
                .add_systems(RenderGraph, update.before(camera_driver));
        }
    }
}

#[derive(Resource, Default)]
struct Scene {
    atlas: Handle<Image>,
    data: Vec<Vec4>,
}

fn extract(
    mut commands: Commands,
    volumes: Extract<Query<(&GlobalTransform, &IrradianceVolume), With<SoftwareProbeVolume>>>,
    meshes: Extract<
        Query<(
            &GlobalTransform,
            &ProbeGeometry,
            &MeshMaterial3d<StandardMaterial>,
        )>,
    >,
    materials: Extract<Res<Assets<StandardMaterial>>>,
    lights: Extract<Query<(&GlobalTransform, &DirectionalLight)>>,
) {
    let Ok((volume, settings)) = volumes.single() else {
        commands.remove_resource::<Scene>();
        return;
    };
    let mut data = volume
        .to_matrix()
        .to_cols_array_2d()
        .map(Vec4::from_array)
        .to_vec();
    let (to_sun, lux) = lights
        .iter()
        .max_by(|a, b| a.1.illuminance.total_cmp(&b.1.illuminance))
        .map_or((Vec3::Y, Vec4::ZERO), |(transform, light)| {
            (
                Vec3::from(transform.back()),
                Vec4::from_array(light.color.to_linear().to_f32_array()) * light.illuminance,
            )
        });
    data.extend([to_sun.extend(0.), lux]);
    for (transform, shape, handle) in &meshes {
        let Some(material) = materials.get(&handle.0) else {
            continue;
        };
        let (size, kind) = match *shape {
            ProbeGeometry::Box { half_size } => (half_size, 0.),
            ProbeGeometry::Ellipsoid { radii } => (radii, 1.),
        };
        let matrix = transform.to_matrix() * Mat4::from_scale(size);
        if matrix.determinant().abs() < 1e-12 {
            continue;
        }
        data.extend(matrix.inverse().to_cols_array_2d().map(Vec4::from_array));
        let color = Vec4::from_array(material.base_color.to_linear().to_f32_array()).truncate();
        data.push((color * (1. - material.metallic)).extend(kind));
        data.push(Vec4::from_array(material.emissive.to_f32_array()));
    }
    commands.insert_resource(Scene {
        atlas: settings.voxels.clone(),
        data,
    });
}

#[derive(Resource)]
struct Pipeline(BindGroupLayoutDescriptor, CachedComputePipelineId);

fn init(mut commands: Commands, assets: Res<bevy_asset::AssetServer>, cache: Res<PipelineCache>) {
    let layout = BindGroupLayoutDescriptor::new(
        "software probes",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer_read_only::<Vec<Vec4>>(false),
                storage_buffer::<Vec<Vec4>>(false),
                texture_storage_3d(TextureFormat::Rgba16Float, StorageTextureAccess::WriteOnly),
            ),
        ),
    );
    let id = cache.queue_compute_pipeline(ComputePipelineDescriptor {
        layout: vec![layout.clone()],
        shader: load_embedded_asset!(&*assets, "software_probes.wgsl"),
        ..Default::default()
    });
    commands.insert_resource(Pipeline(layout, id));
}

#[derive(Default)]
struct State {
    source: StorageBuffer<Vec<Vec4>>,
    history: Option<(Handle<Image>, Buffer)>,
    frame: u32,
}

fn update(
    scene: Option<Res<Scene>>,
    pipeline: Res<Pipeline>,
    cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut context: RenderContext,
    mut state: Local<State>,
) {
    let Some(scene) = scene else { return };
    let (Some(atlas), Some(kernel)) = (
        images.get(&scene.atlas),
        cache.get_compute_pipeline(pipeline.1),
    ) else {
        return;
    };
    let size = atlas.texture.size();
    if state
        .history
        .as_ref()
        .is_none_or(|(id, _)| id != &scene.atlas)
    {
        let bytes = u64::from(size.width)
            * u64::from(size.height)
            * u64::from(size.depth_or_array_layers)
            * 16;
        state.history = Some((
            scene.atlas.clone(),
            device.create_buffer(&BufferDescriptor {
                label: Some("probe history"),
                size: bytes,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
        ));
        state.frame = 0;
    }
    let frame = state.frame;
    let data = state.source.get_mut();
    data.clone_from(&scene.data);
    data[4].w = f32::from_bits(frame);
    state.source.write_buffer(&device, &queue);
    let bind = device.create_bind_group(
        None,
        &cache.get_bind_group_layout(&pipeline.0),
        &BindGroupEntries::sequential((
            state.source.binding().unwrap(),
            state.history.as_ref().unwrap().1.as_entire_buffer_binding(),
            &atlas.texture_view,
        )),
    );
    let diagnostics = context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(context.command_encoder(), "software_probes");
    {
        let mut pass = context
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor::default());
        pass.set_pipeline(kernel);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(size.width, size.height / 2, 1);
    }
    span.end(context.command_encoder());
    state.frame = frame.wrapping_add(1);
}
