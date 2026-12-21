//! The GPU half of the ocean: compute passes that turn the spectrum into displacement and slope
//! textures every frame. See `assets/shaders/ocak_ocean/ocean_fft.wesl`.

use super::cpu::SpectrumData;
use super::spectrum::{self, CASCADES, LOOP_PERIOD, N};
use bevy::{
    asset::RenderAssetUsages,
    core_pipeline::schedule::camera_driver,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::{
        diagnostic::RecordDiagnostics,
        extract_resource::{ExtractResource, ExtractResourcePlugin},
        render_asset::RenderAssets,
        render_resource::{binding_types::*, *},
        renderer::{RenderContext, RenderDevice, RenderGraph, RenderQueue},
        texture::GpuImage,
        Render, RenderApp, RenderStartup, RenderSystems,
    },
};
use std::{borrow::Cow, sync::Arc};

pub const MIP_LEVELS: u32 = 9;
const FFT_SHADER: &str = "shaders/ocak_ocean/ocean_fft.wesl";
const MIP_SHADER: &str = "shaders/ocak_ocean/ocean_mip.wesl";

/// Everything the render world needs for one frame. Extracted each frame, cheap to clone.
#[derive(Resource, Clone, ExtractResource)]
#[extract_app(RenderApp)]
pub struct OceanFrame {
    pub data: Arc<SpectrumData>,
    pub choppiness: [f32; CASCADES],
    /// Simulation time in seconds.
    pub time: f32,
    pub foam_threshold: f32,
    pub foam_gain: f32,
    pub foam_decay: f32,
    pub disp: Handle<Image>,
    pub slope: Handle<Image>,
    /// Set to false to freeze the sea (no compute).
    pub run: bool,
}

#[derive(ShaderType, Clone, Copy, Default)]
struct GpuParams {
    lengths: Vec4,
    lambda_depth: Vec4,
    time: Vec4,
    foam: Vec4,
}

/// The two textures the materials read. Layer = cascade.
/// `disp`: (horizontal x, height, horizontal z, jacobian). `slope`: (slope x, slope z, foam, slope energy).
pub fn make_textures(images: &mut Assets<Image>) -> (Handle<Image>, Handle<Image>) {
    let mut make = || {
        let mut image = Image::new_uninit(
            Extent3d {
                width: N as u32,
                height: N as u32,
                depth_or_array_layers: CASCADES as u32,
            },
            TextureDimension::D2,
            TextureFormat::Rgba16Float,
            RenderAssetUsages::RENDER_WORLD,
        );
        image.texture_descriptor.mip_level_count = MIP_LEVELS;
        image.texture_descriptor.usage =
            TextureUsages::TEXTURE_BINDING | TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC;
        image.texture_view_descriptor = Some(TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            ..default()
        });
        image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
            address_mode_u: ImageAddressMode::Repeat,
            address_mode_v: ImageAddressMode::Repeat,
            mag_filter: ImageFilterMode::Linear,
            min_filter: ImageFilterMode::Linear,
            mipmap_filter: ImageFilterMode::Linear,
            anisotropy_clamp: 8,
            ..default()
        });
        images.add(image)
    };
    (make(), make())
}

pub struct OceanGpuPlugin;

impl Plugin for OceanGpuPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractResourcePlugin::<OceanFrame>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(RenderStartup, init_pipelines)
            .add_systems(Render, prepare_ocean.in_set(RenderSystems::Prepare))
            .add_systems(RenderGraph, run_ocean.before(camera_driver));
    }
}

#[derive(Resource)]
struct OceanPipelines {
    layout: BindGroupLayoutDescriptor,
    mip_layout: BindGroupLayoutDescriptor,
    spectrum: CachedComputePipelineId,
    rows: CachedComputePipelineId,
    cols: CachedComputePipelineId,
    finalize: CachedComputePipelineId,
    mip: CachedComputePipelineId,
}

fn init_pipelines(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "ocean_sim",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<GpuParams>(false),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                texture_storage_2d_array(
                    TextureFormat::Rgba16Float,
                    StorageTextureAccess::WriteOnly,
                ),
                texture_storage_2d_array(
                    TextureFormat::Rgba16Float,
                    StorageTextureAccess::WriteOnly,
                ),
            ),
        ),
    );
    let mip_layout = BindGroupLayoutDescriptor::new(
        "ocean_mip",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                texture_2d_array(TextureSampleType::Float { filterable: false }),
                texture_storage_2d_array(
                    TextureFormat::Rgba16Float,
                    StorageTextureAccess::WriteOnly,
                ),
                texture_2d_array(TextureSampleType::Float { filterable: false }),
                texture_storage_2d_array(
                    TextureFormat::Rgba16Float,
                    StorageTextureAccess::WriteOnly,
                ),
            ),
        ),
    );
    let fft = asset_server.load(FFT_SHADER);
    let mip_shader = asset_server.load(MIP_SHADER);
    let queue = |label: &'static str, shader: &Handle<Shader>, layout: &BindGroupLayoutDescriptor, entry: &'static str| {
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(label.into()),
            layout: vec![layout.clone()],
            shader: shader.clone(),
            entry_point: Some(Cow::from(entry)),
            ..default()
        })
    };
    commands.insert_resource(OceanPipelines {
        spectrum: queue("ocean_spectrum", &fft, &layout, "spectrum"),
        rows: queue("ocean_fft_rows", &fft, &layout, "fft_rows"),
        cols: queue("ocean_fft_cols", &fft, &layout, "fft_cols"),
        finalize: queue("ocean_finalize", &fft, &layout, "finalize"),
        mip: queue("ocean_mip", &mip_shader, &mip_layout, "mip"),
        layout,
        mip_layout,
    });
}

#[derive(Resource)]
struct OceanGpu {
    params: Buffer,
    h0: Buffer,
    bind_group: BindGroup,
    mip_groups: Vec<BindGroup>,
    uploaded_generation: u32,
    last_time: Option<f32>,
    run: bool,
    wrote_once: bool,
}

#[allow(clippy::too_many_arguments)]
fn prepare_ocean(
    mut commands: Commands,
    frame: Option<Res<OceanFrame>>,
    gpu: Option<ResMut<OceanGpu>>,
    pipelines: Option<Res<OceanPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let (Some(frame), Some(pipelines)) = (frame, pipelines) else {
        return;
    };
    let h0_bytes = |data: &SpectrumData| -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::with_capacity(CASCADES * N * N * 8);
        for c in 0..CASCADES {
            for v in &data.h0[c] {
                bytes.extend_from_slice(&v[0].to_le_bytes());
                bytes.extend_from_slice(&v[1].to_le_bytes());
            }
        }
        bytes
    };

    let t = frame.time;
    let make_params = |dt: f32| {
        let l = frame.data.key.lengths;
        let p = GpuParams {
            lengths: Vec4::new(l[0], l[1], l[2], 0.0),
            lambda_depth: Vec4::new(
                frame.choppiness[0],
                frame.choppiness[1],
                frame.choppiness[2],
                frame.data.key.depth,
            ),
            time: Vec4::new(
                t.rem_euclid(LOOP_PERIOD),
                dt,
                frame.foam_threshold,
                frame.foam_gain,
            ),
            foam: Vec4::new(
                frame.foam_decay,
                std::f32::consts::TAU / LOOP_PERIOD,
                0.0,
                0.0,
            ),
        };
        let mut bytes = Vec::with_capacity(64);
        for v in [p.lengths, p.lambda_depth, p.time, p.foam] {
            for f in v.to_array() {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
        }
        bytes
    };

    if let Some(mut gpu) = gpu {
        gpu.run = frame.run;
        if gpu.uploaded_generation != frame.data.generation {
            queue.write_buffer(&gpu.h0, 0, &h0_bytes(&frame.data));
            gpu.uploaded_generation = frame.data.generation;
        }
        let dt = match gpu.last_time {
            Some(last) => (t - last).clamp(0.0, 0.5),
            None => 0.5,
        };
        gpu.last_time = Some(t);
        queue.write_buffer(&gpu.params, 0, &make_params(dt));
        gpu.wrote_once = true;
        return;
    }

    // First time: wait for the two textures, then build everything.
    let (Some(disp), Some(slope)) = (images.get(&frame.disp), images.get(&frame.slope)) else {
        return;
    };
    let plane = (N * N) as u64;
    let params = device.create_buffer(&BufferDescriptor {
        label: Some("ocean_params"),
        size: std::mem::size_of::<GpuParams>() as u64,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let h0 = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("ocean_h0"),
        contents: &h0_bytes(&frame.data),
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
    });
    let fft = device.create_buffer(&BufferDescriptor {
        label: Some("ocean_fft"),
        size: plane * 8 * 4 * CASCADES as u64,
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let foam = device.create_buffer_with_data(&BufferInitDescriptor {
        label: Some("ocean_foam"),
        contents: &vec![0u8; (plane * 4) as usize * CASCADES],
        usage: BufferUsages::STORAGE,
    });
    let view = |tex: &GpuImage, mip: u32| {
        tex.texture.create_view(&TextureViewDescriptor {
            dimension: Some(TextureViewDimension::D2Array),
            base_mip_level: mip,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(CASCADES as u32),
            ..default()
        })
    };
    let bind_group = device.create_bind_group(
        "ocean_sim",
        &pipeline_cache.get_bind_group_layout(&pipelines.layout),
        &BindGroupEntries::sequential((
            params.as_entire_binding(),
            h0.as_entire_binding(),
            fft.as_entire_binding(),
            foam.as_entire_binding(),
            &view(disp, 0),
            &view(slope, 0),
        )),
    );
    let mip_groups = (1..MIP_LEVELS)
        .map(|m| {
            device.create_bind_group(
                "ocean_mip",
                &pipeline_cache.get_bind_group_layout(&pipelines.mip_layout),
                &BindGroupEntries::sequential((
                    &view(disp, m - 1),
                    &view(disp, m),
                    &view(slope, m - 1),
                    &view(slope, m),
                )),
            )
        })
        .collect();
    commands.insert_resource(OceanGpu {
        params,
        h0,
        bind_group,
        mip_groups,
        uploaded_generation: frame.data.generation,
        last_time: None,
        run: frame.run,
        wrote_once: false,
    });
}

fn run_ocean(
    mut ctx: RenderContext,
    gpu: Option<Res<OceanGpu>>,
    pipelines: Option<Res<OceanPipelines>>,
    pipeline_cache: Res<PipelineCache>,
) {
    let (Some(gpu), Some(pipelines)) = (gpu, pipelines) else {
        return;
    };
    if !gpu.run || !gpu.wrote_once {
        return;
    }
    let (Some(spectrum), Some(rows), Some(cols), Some(finalize), Some(mip)) = (
        pipeline_cache.get_compute_pipeline(pipelines.spectrum),
        pipeline_cache.get_compute_pipeline(pipelines.rows),
        pipeline_cache.get_compute_pipeline(pipelines.cols),
        pipeline_cache.get_compute_pipeline(pipelines.finalize),
        pipeline_cache.get_compute_pipeline(pipelines.mip),
    ) else {
        return;
    };
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let encoder = ctx.command_encoder();

    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("ocean_sim"),
        timestamp_writes: None,
    });
    let span = diagnostics.pass_span(&mut pass, "ocean_sim");
    let g = (N / 8) as u32;
    let lines = (CASCADES * 4) as u32;
    pass.set_bind_group(0, &gpu.bind_group, &[]);
    pass.set_pipeline(spectrum);
    pass.dispatch_workgroups(g, g, CASCADES as u32);
    pass.set_pipeline(rows);
    pass.dispatch_workgroups(N as u32, lines, 1);
    pass.set_pipeline(cols);
    pass.dispatch_workgroups(N as u32, lines, 1);
    pass.set_pipeline(finalize);
    pass.dispatch_workgroups(g, g, CASCADES as u32);
    span.end(&mut pass);
    drop(pass);

    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
        label: Some("ocean_mips"),
        timestamp_writes: None,
    });
    let span = diagnostics.pass_span(&mut pass, "ocean_mips");
    pass.set_pipeline(mip);
    for (i, group) in gpu.mip_groups.iter().enumerate() {
        let size = (N as u32 >> (i + 1)).max(1);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(size.div_ceil(8), size.div_ceil(8), CASCADES as u32);
    }
    span.end(&mut pass);
}

/// Silences an unused warning when the spectrum helpers are only used by the CPU side.
#[allow(dead_code)]
fn _keep(_: &spectrum::SpectrumKey) {}
