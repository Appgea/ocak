//! Screen-space subsurface scattering for skin.
//!
//! Skin looks like skin because light goes in, spreads under the surface and comes out nearby.
//! Red light spreads far, green less, blue hardly at all. Without it a face looks like plastic.
//!
//! This is the technique from Jimenez et al. 2015, "Separable Subsurface Scattering", with the
//! Burley/Christensen diffusion profile:
//!
//! 1. [`SkinMaterial`] lights the surface as usual, but keeps the specular part apart. It writes
//!    the lit color to the main target and marks the pixel as skin with a negative alpha. The
//!    alpha holds the specular, as one grey number.
//! 2. After the opaque pass, two fullscreen passes blur only the diffuse part. The blur is
//!    scaled by the world-space scatter distance, so a head far away blurs less on screen.
//!    A depth test stops light from leaking across a depth gap.
//! 3. The specular is added back untouched.
//!
//! Add [`SubsurfaceScatteringPlugin`] to the app, [`SubsurfaceScattering`] to a camera, and use [`SkinMaterial`] on the meshes. The camera
//! must have [`Hdr`] (the alpha trick needs a float target), a depth prepass, and `Msaa::Off`.
//! Both of the first two are added for you when you add the component.
//!
//! There is one scattering profile per camera. The profile is the skin's, and per-material
//! variation comes from [`SkinExtension`] (thin-part transmission, dual-lobe specular).

mod kernel;
mod skin_material;

use bevy_app::{App, Plugin};
use bevy_asset::{AssetServer, Handle};
use bevy_camera::Hdr;
use bevy_core_pipeline::{
    core_3d::main_opaque_pass_3d,
    joined_passes::idle_unless,
    prepass::{DepthPrepass, ViewPrepassTextures},
    schedule::{Core3d, Core3dSystems},
    FullscreenShader,
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    reflect::ReflectComponent,
    resource::Resource,
    schedule::IntoScheduleConfigs as _,
    system::{Commands, Local, Query, Res, ResMut},
};
use bevy_math::{Mat4, Vec2, Vec3, Vec4};
use bevy_platform::collections::HashMap;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    render_resource::{
        binding_types, BindGroupEntries, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        CachedRenderPipelineId, ColorTargetState, ColorWrites, DynamicUniformBuffer, FragmentState,
        Operations, PipelineCache, RenderPassColorAttachment, RenderPassDescriptor,
        RenderPipelineDescriptor, ShaderStages, ShaderType, TextureDescriptor, TextureDimension,
        TextureFormat, TextureSampleType, TextureUsages,
    },
    renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, Msaa, ViewTarget},
    Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::{load_shader_library, Shader};
use bevy_utils::{once, prelude::default};
use tracing::warn;

use bevy_image::ToExtents;

use crate::MaterialPlugin;

pub use kernel::KERNEL_TAPS;
pub use skin_material::{skin_base_material, SkinExtension, SkinMaterial};

/// Adds screen-space subsurface scattering and [`SkinMaterial`].
///
/// Add it yourself, after `DefaultPlugins`. It brings a whole material's systems, and a game with no
/// skin should not run them every frame.
pub struct SubsurfaceScatteringPlugin;

impl Plugin for SubsurfaceScatteringPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "subsurface.wesl");
        load_shader_library!(app, "skin.wesl");

        app.add_plugins((
            ExtractComponentPlugin::<SubsurfaceScattering>::default(),
            MaterialPlugin::<SkinMaterial>::default(),
        ));

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        idle_unless(render_app, subsurface_scattering, |world, view| {
            world.entity(view).contains::<SubsurfaceScattering>()
        });

        render_app
            .init_resource::<SubsurfaceScatteringBuffer>()
            .add_systems(RenderStartup, init_subsurface_scattering_pipeline)
            .add_systems(
                Render,
                prepare_subsurface_scattering.in_set(RenderSystems::PrepareResources),
            )
            .add_systems(
                Core3d,
                subsurface_scattering
                    .after(main_opaque_pass_3d)
                    .before(crate::main_transmissive_pass_3d)
                    .in_set(Core3dSystems::MainPass),
            );
    }
}

/// Turns on screen-space subsurface scattering for a camera.
///
/// Meshes that use [`SkinMaterial`] get their diffuse light blurred under the surface. Everything
/// else is left alone.
///
/// Needs `Msaa::Off`. With MSAA on, the effect is skipped and a warning is logged.
#[derive(Component, Clone, Reflect, ExtractComponent)]
#[reflect(Component, Default, Clone)]
#[extract_app(RenderApp)]
#[require(DepthPrepass, Hdr, Msaa::Off)]
pub struct SubsurfaceScattering {
    /// How far light spreads under the surface, in metres, for red, green and blue.
    ///
    /// This is the `d` of the Burley diffusion profile. The default is light skin.
    pub scatter_distance: Vec3,
    /// 0 turns the blur off, 1 is the full profile.
    pub strength: f32,
    /// How many red scatter distances the outermost tap reaches. Larger reaches further for
    /// the long red tail, but spreads the same taps thinner.
    pub range: f32,
    /// How much each pixel's tap offsets wobble, from 0 to 1. Trades banding for fine noise.
    pub jitter: f32,
    /// Depth gap, in metres per metre of tap offset, that still counts as the same surface.
    pub depth_slope: f32,
    /// Depth gap, in metres, that always counts as the same surface.
    pub depth_bias: f32,
    /// The most the blur reaches on screen, in pixels. Keeps close-ups cheap.
    pub max_radius_px: f32,
}

impl Default for SubsurfaceScattering {
    fn default() -> Self {
        Self {
            scatter_distance: Vec3::new(0.0010, 0.00036, 0.00018),
            strength: 0.55,
            range: 10.0,
            jitter: 0.35,
            depth_slope: 2.0,
            depth_bias: 0.003,
            max_radius_px: 160.0,
        }
    }
}

/// The settings as the shader reads them. Layout matches `SubsurfaceUniform` in the shader.
#[derive(Clone, Copy, ShaderType)]
struct SubsurfaceUniform {
    view_from_clip: Mat4,
    proj_scale: Vec2,
    viewport: Vec2,
    is_orthographic: u32,
    jitter: f32,
    depth_slope: f32,
    depth_bias: f32,
    max_radius_px: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
    kernel: [Vec4; KERNEL_TAPS + 1],
}

/// One uniform per skin view, written each frame.
#[derive(Resource, Default, Deref, DerefMut)]
struct SubsurfaceScatteringBuffer(DynamicUniformBuffer<SubsurfaceUniform>);

/// Where a view's settings sit in [`SubsurfaceScatteringBuffer`], and its scratch texture.
#[derive(Component)]
struct ViewSubsurfaceScattering {
    uniform_offset: u32,
    scratch: CachedTexture,
}

#[derive(Resource)]
struct SubsurfaceScatteringPipeline {
    horizontal_layout: BindGroupLayoutDescriptor,
    vertical_layout: BindGroupLayoutDescriptor,
    horizontal: CachedRenderPipelineId,
    vertical: CachedRenderPipelineId,
}

const SCRATCH_FORMAT: TextureFormat = TextureFormat::Rgba16Float;

fn init_subsurface_scattering_pipeline(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    fullscreen_shader: Res<FullscreenShader>,
    asset_server: Res<AssetServer>,
) {
    let uniform = binding_types::uniform_buffer::<SubsurfaceUniform>(true);
    let color = binding_types::texture_2d(TextureSampleType::Float { filterable: false });
    let depth = binding_types::texture_depth_2d();

    let horizontal_layout = BindGroupLayoutDescriptor::new(
        "subsurface scattering horizontal layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (uniform, color, depth),
        ),
    );
    let vertical_layout = BindGroupLayoutDescriptor::new(
        "subsurface scattering vertical layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                binding_types::uniform_buffer::<SubsurfaceUniform>(true),
                binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
                binding_types::texture_depth_2d(),
                binding_types::texture_2d(TextureSampleType::Float { filterable: false }),
            ),
        ),
    );

    // The shader is loaded as a library, and can also be used as a normal embedded asset.
    let shader: Handle<Shader> = asset_server.load("embedded://bevy_pbr/subsurface/subsurface.wesl");

    let horizontal = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("subsurface scattering horizontal".into()),
        layout: vec![horizontal_layout.clone()],
        vertex: fullscreen_shader.to_vertex_state(),
        fragment: Some(FragmentState {
            shader: shader.clone(),
            entry_point: Some("horizontal".into()),
            targets: vec![Some(ColorTargetState {
                format: SCRATCH_FORMAT,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    });
    let vertical = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("subsurface scattering vertical".into()),
        layout: vec![vertical_layout.clone()],
        vertex: fullscreen_shader.to_vertex_state(),
        fragment: Some(FragmentState {
            shader,
            shader_defs: vec!["PASS_VERTICAL".into()],
            entry_point: Some("vertical".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    });

    commands.insert_resource(SubsurfaceScatteringPipeline {
        horizontal_layout,
        vertical_layout,
        horizontal,
        vertical,
    });
}

/// Builds the uniform and the scratch texture for each skin view.
fn prepare_subsurface_scattering(
    mut commands: Commands,
    mut buffer: ResMut<SubsurfaceScatteringBuffer>,
    mut texture_cache: ResMut<TextureCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut kernels: Local<HashMap<[u32; 5], [Vec4; KERNEL_TAPS + 1]>>,
    views: Query<(
        Entity,
        &ExtractedView,
        &ExtractedCamera,
        &SubsurfaceScattering,
        Option<&Msaa>,
    )>,
) {
    let Some(mut writer) = buffer.get_writer(views.iter().len(), &render_device, &render_queue)
    else {
        return;
    };

    for (entity, view, camera, settings, msaa) in &views {
        if msaa.is_some_and(|msaa| *msaa != Msaa::Off) {
            once!(warn!(
                "Subsurface scattering needs `Msaa::Off` on the camera. Skin will not be blurred."
            ));
            continue;
        }
        let Some(size) = camera.physical_viewport_size else {
            continue;
        };

        let key = [
            settings.scatter_distance.x.to_bits(),
            settings.scatter_distance.y.to_bits(),
            settings.scatter_distance.z.to_bits(),
            settings.range.to_bits(),
            settings.strength.to_bits(),
        ];
        let kernel = *kernels.entry(key).or_insert_with(|| {
            let rows = kernel::build_kernel(
                settings.scatter_distance,
                settings.range,
                settings.strength,
            );
            rows.map(Vec4::from_array)
        });

        let clip_from_view = view.clip_from_view;
        let uniform = SubsurfaceUniform {
            view_from_clip: clip_from_view.inverse(),
            proj_scale: Vec2::new(clip_from_view.x_axis.x, clip_from_view.y_axis.y),
            viewport: size.as_vec2(),
            is_orthographic: u32::from(clip_from_view.w_axis.w == 1.0),
            jitter: settings.jitter.clamp(0.0, 1.0),
            depth_slope: settings.depth_slope.max(0.01),
            depth_bias: settings.depth_bias.max(1.0e-4),
            max_radius_px: settings.max_radius_px.max(1.0),
            _pad0: 0.0,
            _pad1: 0.0,
            _pad2: 0.0,
            kernel,
        };
        let uniform_offset = writer.write(&uniform);

        let scratch = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("subsurface scattering scratch"),
                size: size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: SCRATCH_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
        );

        commands.entity(entity).insert(ViewSubsurfaceScattering {
            uniform_offset,
            scratch,
        });
    }
}

/// The two blur passes.
fn subsurface_scattering(
    view: ViewQuery<(
        &ViewTarget,
        &ViewSubsurfaceScattering,
        &ViewPrepassTextures,
    )>,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<SubsurfaceScatteringPipeline>,
    buffer: Res<SubsurfaceScatteringBuffer>,
    mut ctx: RenderContext,
) {
    let (view_target, skin, prepass_textures) = view.into_inner();

    let (Some(horizontal), Some(vertical)) = (
        pipeline_cache.get_render_pipeline(pipeline.horizontal),
        pipeline_cache.get_render_pipeline(pipeline.vertical),
    ) else {
        return;
    };
    let Some(depth) = prepass_textures.depth_only_view() else {
        return;
    };
    let Some(uniform_binding) = buffer.binding() else {
        return;
    };

    // Reads the lit skin from `source`, writes the blurred result to `destination`.
    let postprocess = view_target.post_process_write();

    let horizontal_group = ctx.render_device().create_bind_group(
        "subsurface scattering horizontal",
        &pipeline_cache.get_bind_group_layout(&pipeline.horizontal_layout),
        &BindGroupEntries::sequential((uniform_binding.clone(), postprocess.source, depth)),
    );
    let vertical_group = ctx.render_device().create_bind_group(
        "subsurface scattering vertical",
        &pipeline_cache.get_bind_group_layout(&pipeline.vertical_layout),
        &BindGroupEntries::sequential((
            uniform_binding,
            postprocess.source,
            depth,
            &skin.scratch.default_view,
        )),
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    {
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("subsurface_scattering_horizontal"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &skin.scratch.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let span = diagnostics.pass_span(&mut pass, "subsurface_scattering_horizontal");
        pass.set_render_pipeline(horizontal);
        pass.set_bind_group(0, &horizontal_group, &[skin.uniform_offset]);
        pass.draw(0..3, 0..1);
        span.end(&mut pass);
    }
    {
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("subsurface_scattering_vertical"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: postprocess.destination,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        let span = diagnostics.pass_span(&mut pass, "subsurface_scattering_vertical");
        pass.set_render_pipeline(vertical);
        pass.set_bind_group(0, &vertical_group, &[skin.uniform_offset]);
        pass.draw(0..3, 0..1);
        span.end(&mut pass);
    }
}
