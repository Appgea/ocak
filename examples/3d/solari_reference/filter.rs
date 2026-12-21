//! A small edge-aware spatial denoiser for the fixed, single-camera benchmark.
use bevy::{
    core_pipeline::{
        prepass::ViewPrepassTextures,
        schedule::{Core3d, Core3dSystems},
    },
    prelude::*,
    render::{
        render_resource::{
            binding_types::{texture_2d, texture_depth_2d, texture_storage_2d},
            *,
        },
        renderer::{RenderContext, RenderDevice, ViewQuery},
        view::ViewTarget,
        RenderApp, RenderStartup,
    },
};

pub struct SpatialFilter(pub u32);

#[derive(Resource)]
struct FilterPipeline(BindGroupLayoutDescriptor, CachedComputePipelineId);

impl Plugin for SpatialFilter {
    fn build(&self, app: &mut App) {
        let shader = app
            .world_mut()
            .resource_mut::<Assets<Shader>>()
            .add(Shader::from_wgsl(
                include_str!("filter.wgsl"),
                "solari_reference/filter.wgsl",
            ));
        let radius = self.0;
        app.sub_app_mut(RenderApp)
            .add_systems(
                RenderStartup,
                move |mut commands: Commands, cache: Res<PipelineCache>| {
                    let layout = BindGroupLayoutDescriptor::new(
                        "solari_reference_filter",
                        &BindGroupLayoutEntries::sequential(
                            ShaderStages::COMPUTE,
                            (
                                texture_2d(TextureSampleType::Float { filterable: false }),
                                texture_depth_2d(),
                                texture_2d(TextureSampleType::Uint),
                                texture_storage_2d(
                                    TextureFormat::Rgba16Float,
                                    StorageTextureAccess::WriteOnly,
                                ),
                            ),
                        ),
                    );
                    let id = cache.queue_compute_pipeline(ComputePipelineDescriptor {
                        label: Some("solari_reference_filter".into()),
                        layout: vec![layout.clone()],
                        shader: shader.clone(),
                        constants: vec![("0".into(), f64::from(radius))],
                        ..default()
                    });
                    commands.insert_resource(FilterPipeline(layout, id));
                },
            )
            .add_systems(
                Core3d,
                filter
                    .after(Core3dSystems::MainPass)
                    .before(Core3dSystems::EarlyPostProcess),
            );
    }
}

fn filter(
    view: ViewQuery<(&ViewTarget, &ViewPrepassTextures)>,
    config: Res<FilterPipeline>,
    cache: Res<PipelineCache>,
    device: Res<RenderDevice>,
    mut ctx: RenderContext,
) {
    let (target, prepass) = view.into_inner();
    let (Some(pipeline), Some(depth), Some(material)) = (
        cache.get_compute_pipeline(config.1),
        prepass.depth_only_view(),
        prepass.deferred_view(),
    ) else {
        return;
    };
    let output = target.post_process_write();
    let group = device.create_bind_group(
        "solari_reference_filter",
        &cache.get_bind_group_layout(&config.0),
        &BindGroupEntries::sequential((output.source, depth, material, output.destination)),
    );
    let diagnostics = ctx.diagnostic_recorder();
    let timestamps = diagnostics
        .as_deref()
        .and_then(|d| d.pass_timestamps("solari_reference_filter"));
    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("solari_reference_filter"),
            timestamp_writes: timestamps.as_ref().map(|t| t.compute_pass()),
        });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &group, &[]);
    pass.dispatch_workgroups(
        prepass.size.width.div_ceil(8),
        prepass.size.height.div_ceil(8),
        1,
    );
}
