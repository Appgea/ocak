use crate::{
    gpu_readback,
    render_asset::RenderAssets,
    render_resource::{
        BindGroup, BindGroupEntries, Buffer, BufferUsages, PipelineCache,
        SpecializedRenderPipeline, SpecializedRenderPipelines, Texture, TextureUsages, TextureView,
    },
    renderer::RenderDevice,
    sync_world::MainEntity,
    texture::{GpuImage, ManualTextureViews, OutputColorAttachment},
    view::{
        prepare_view_attachments, prepare_view_targets, ExtractedWindow, SurfaceData,
        ViewTargetAttachments,
    },
    ExtractSchedule, GpuResourceAppExt, MainWorld, Render, RenderApp, RenderStartup, RenderSystems,
};
use alloc::{borrow::Cow, sync::Arc};
use bevy_app::{First, Plugin, Update};
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer, Handle, RenderAssetUsages};
use bevy_camera::{ManualTextureViewHandle, NormalizedRenderTarget, RenderTarget};
use bevy_color::{ColorToPacked, LinearRgba, Srgba};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    entity::EntityHashMap, message::message_update_system, prelude::*, system::SystemState,
};
use bevy_image::{Image, TextureFormatPixelInfo, ToExtents};
use bevy_log::{error, info, warn};
use bevy_material::{
    bind_group_layout_entries::{binding_types::texture_2d, BindGroupLayoutEntries},
    descriptor::{
        BindGroupLayoutDescriptor, CachedRenderPipelineId, FragmentState, RenderPipelineDescriptor,
        VertexState,
    },
};
use bevy_platform::collections::HashSet;
use bevy_reflect::Reflect;
use bevy_shader::Shader;
use bevy_tasks::AsyncComputeTaskPool;
use bevy_utils::default;
use bevy_window::{PrimaryWindow, WindowRef};
use core::ops::Deref;
use std::{
    path::Path,
    sync::{
        mpsc::{Receiver, Sender},
        Mutex,
    },
};
use wgpu::{CommandEncoder, Extent3d, TextureFormat};

#[derive(EntityEvent, Reflect, Deref, DerefMut, Debug)]
#[reflect(Debug, Event)]
pub struct ScreenshotCaptured {
    pub entity: Entity,
    #[deref]
    pub image: Image,
}

/// Sent to the requesting entity if GPU readback fails. The entity is then despawned.
#[derive(EntityEvent, Reflect, Debug)]
#[reflect(Debug, Event)]
pub struct ScreenshotFailed {
    pub entity: Entity,
    pub reason: String,
}

/// A component that signals to the renderer to capture a screenshot this frame.
///
/// This component should be spawned on a new entity with an observer that will trigger
/// with [`ScreenshotCaptured`] when the screenshot is ready.
///
/// Screenshots are captured asynchronously and may not be available immediately after the frame
/// that the component is spawned on. The observer should be used to handle the screenshot when it
/// is ready. Observe [`ScreenshotFailed`] to handle a failed readback.
///
/// Note that the screenshot entity will be despawned after the screenshot is captured and the
/// observer is triggered.
///
/// # Usage
///
/// ```
/// # use bevy_ecs::prelude::*;
/// # use bevy_render::view::screenshot::{save_to_disk, Screenshot};
///
/// fn take_screenshot(mut commands: Commands) {
///    commands.spawn(Screenshot::primary_window())
///       .observe(save_to_disk("screenshot.png"));
/// }
/// ```
#[derive(Component, Deref, DerefMut, Reflect, Debug)]
#[reflect(Component, Debug)]
pub struct Screenshot(pub RenderTarget);

/// A marker component that indicates that a screenshot is currently being captured.
#[derive(Component, Default)]
pub struct Capturing;

/// A marker component that indicates that a screenshot has been captured, the image is ready, and
/// the screenshot entity can be despawned.
#[derive(Component, Default)]
pub struct Captured;

impl Screenshot {
    /// Capture a screenshot of the provided window entity.
    pub fn window(window: Entity) -> Self {
        Self(RenderTarget::Window(WindowRef::Entity(window)))
    }

    /// Capture a screenshot of the primary window, if one exists.
    pub fn primary_window() -> Self {
        Self(RenderTarget::Window(WindowRef::Primary))
    }

    /// Capture a screenshot of the provided render target image.
    pub fn image(image: Handle<Image>) -> Self {
        Self(RenderTarget::Image(image.into()))
    }

    /// Capture a screenshot of the provided manual texture view.
    pub fn texture_view(texture_view: ManualTextureViewHandle) -> Self {
        Self(RenderTarget::TextureView(texture_view))
    }
}

struct ScreenshotPreparedState {
    pub texture: Texture,
    pub buffer: Buffer,
    recycle: Option<async_channel::Sender<Buffer>>,
    restore: ScreenshotRestore,
    pub size: Extent3d,
}

enum ScreenshotRestore {
    Copy(Texture),
    Draw(BindGroup, CachedRenderPipelineId),
}

#[derive(Resource, Deref, DerefMut)]
pub struct CapturedScreenshots(pub Arc<Mutex<Receiver<(Entity, Image)>>>);

#[derive(Resource, Deref, DerefMut, Default)]
struct RenderScreenshotTargets(EntityHashMap<NormalizedRenderTarget>);

#[derive(Resource, Deref, DerefMut, Default)]
struct RenderScreenshotsPrepared(EntityHashMap<ScreenshotPreparedState>);

#[derive(Resource, Default)]
struct ImageTransfers(
    Option<(
        async_channel::Sender<Buffer>,
        async_channel::Receiver<Buffer>,
    )>,
);

impl ImageTransfers {
    fn take(&mut self, size: u64) -> (Option<Buffer>, async_channel::Sender<Buffer>) {
        let (sender, receiver) = self.0.get_or_insert_with(|| async_channel::bounded(1));
        let buffer = receiver
            .try_recv()
            .ok()
            .filter(|buffer| buffer.size() == size);
        (buffer, sender.clone())
    }
}

#[derive(Resource, Clone)]
struct RenderScreenshotsSender {
    ready: Sender<(Entity, Image)>,
    failed: async_channel::Sender<ScreenshotFailed>,
}

#[derive(Resource)]
struct FailedScreenshots(async_channel::Receiver<ScreenshotFailed>);

fn trigger_failures(mut commands: Commands, failures: Res<FailedScreenshots>) {
    while let Ok(failure) = failures.0.try_recv() {
        commands
            .entity(failure.entity)
            .queue_silenced(move |mut target: EntityWorldMut| {
                error!("Screenshot failed: {}", failure.reason);
                target.trigger(|_| failure);
            })
            .try_despawn();
    }
}

/// Saves the captured screenshot to disk at the provided path.
///
/// A screenshot of an 8-bit render target saves to any format `image`
/// supports. A screenshot of an `Rgba16Float` or `Rgba32Float` render target,
/// for example an `Hdr` camera rendering to an `Image`, holds values outside
/// `0..=1`. Those are kept in `.exr` and `.hdr`. Any other format clips to
/// `0..=1` and converts to 8-bit sRGB, with a warning. `.exr` needs the `exr`
/// cargo feature.
pub fn save_to_disk(path: impl AsRef<Path>) -> impl FnMut(On<ScreenshotCaptured>) {
    let path = path.as_ref().to_owned();
    move |screenshot_captured| {
        use image::{DynamicImage, ImageFormat};

        let img = &screenshot_captured.image;
        let converted = match img.texture_descriptor.format {
            TextureFormat::Rgba16Float | TextureFormat::Rgba32Float => {
                img.clone().try_into_dynamic()
            }
            _ => img.try_to_rgb8().map(DynamicImage::ImageRgb8),
        };
        match converted {
            Ok(dyn_img) => match ImageFormat::from_path(&path) {
                Ok(format) => {
                    let is_float = matches!(
                        dyn_img,
                        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_)
                    );
                    let img = if is_float {
                        match format {
                            ImageFormat::OpenExr => dyn_img,
                            ImageFormat::Hdr => {
                                let mut rgb = dyn_img.into_rgb32f();
                                // `image`'s Radiance encoder stores one shared exponent byte per
                                // pixel, computed as `floor(log2(max)) + 1` in `i32` and stored as
                                // `(exp + 128) as u8`, with no range checks. An infinite channel
                                // overflows the `i32` add, and a channel at or above 2^127 or below
                                // 2^-128 wraps the exponent byte. Clamp to `0.0..=2^126`, and
                                // replace NaN and values below `f32::MIN_POSITIVE` with zero, so
                                // the encoder accepts every value.
                                let max = bevy_math::ops::exp2(126.0);
                                for value in rgb.iter_mut() {
                                    *value = value.clamp(0.0, max);
                                    if !value.is_normal() {
                                        *value = 0.0;
                                    }
                                }
                                DynamicImage::ImageRgb32F(rgb)
                            }
                            _ => {
                                warn!(
                                    "Saving a floating point screenshot as 8-bit RGB. \
                                    Values above 1.0 are clipped. \
                                    Save to an .exr or .hdr path to keep them."
                                );
                                let rgb = dyn_img.into_rgb32f();
                                let encoded =
                                    image::RgbImage::from_fn(rgb.width(), rgb.height(), |x, y| {
                                        let [r, g, b] = rgb.get_pixel(x, y).0;
                                        image::Rgb(
                                            Srgba::from(LinearRgba::rgb(r, g, b))
                                                .to_u8_array_no_alpha(),
                                        )
                                    });
                                DynamicImage::ImageRgb8(encoded)
                            }
                        }
                    } else {
                        dyn_img
                    };
                    #[cfg(not(target_arch = "wasm32"))]
                    match bevy_image::save_screenshot(&path, &img, format) {
                        Ok(_) => info!("Screenshot saved to {}", path.display()),
                        Err(e) => error!("Cannot save screenshot, IO error: {e}"),
                    }

                    #[cfg(target_arch = "wasm32")]
                    {
                        let save_screenshot = || {
                            use image::EncodableLayout;
                            use wasm_bindgen::{JsCast, JsValue};

                            let mut image_buffer = std::io::Cursor::new(Vec::new());
                            img.write_to(&mut image_buffer, format)
                                .map_err(|e| JsValue::from_str(&format!("{e}")))?;

                            let parts = js_sys::Array::of1(
                                &js_sys::Uint8Array::new_from_slice(
                                    image_buffer.into_inner().as_bytes(),
                                )
                                .into(),
                            );
                            let blob = web_sys::Blob::new_with_u8_array_sequence(&parts)?;
                            let url = web_sys::Url::create_object_url_with_blob(&blob)?;
                            let window = web_sys::window().unwrap();
                            let document = window.document().unwrap();
                            let link = document.create_element("a")?;
                            link.set_attribute("href", &url)?;
                            link.set_attribute(
                                "download",
                                path.file_name()
                                    .and_then(|filename| filename.to_str())
                                    .ok_or_else(|| JsValue::from_str("Invalid filename"))?,
                            )?;
                            let html_element = link.dyn_into::<web_sys::HtmlElement>()?;
                            html_element.click();
                            web_sys::Url::revoke_object_url(&url)?;
                            Ok::<(), JsValue>(())
                        };

                        match (save_screenshot)() {
                            Ok(_) => info!("Screenshot saved to {}", path.display()),
                            Err(e) => error!("Cannot save screenshot, error: {e:?}"),
                        };
                    }
                }
                Err(e) => error!("Cannot save screenshot, requested format not recognized: {e}"),
            },
            Err(e) => error!("Cannot save screenshot, screen format cannot be understood: {e}"),
        }
    }
}

fn clear_screenshots(mut commands: Commands) {
    commands.despawn_all::<With<Captured>>();
}

pub fn trigger_screenshots(
    mut commands: Commands,
    captured_screenshots: ResMut<CapturedScreenshots>,
) {
    let captured_screenshots = captured_screenshots.lock().unwrap();
    while let Ok((entity, image)) = captured_screenshots.try_recv() {
        // The requester may have cancelled while the GPU readback was in flight.
        commands
            .entity(entity)
            .queue_silenced(move |mut target: EntityWorldMut| {
                target
                    .insert(Captured)
                    .trigger(|entity| ScreenshotCaptured { image, entity });
            });
    }
}

fn extract_screenshots(
    mut targets: ResMut<RenderScreenshotTargets>,
    mut main_world: ResMut<MainWorld>,
    mut system_state: Local<
        Option<
            SystemState<(
                Commands,
                Query<Entity, With<PrimaryWindow>>,
                Query<(Entity, &Screenshot), Without<Capturing>>,
            )>,
        >,
    >,
    mut seen_targets: Local<HashSet<NormalizedRenderTarget>>,
) {
    if system_state.is_none() {
        *system_state = Some(SystemState::new(&mut main_world));
    }
    let system_state = system_state.as_mut().unwrap();
    let (mut commands, primary_window, screenshots) =
        system_state.get_mut(&mut main_world).unwrap();

    targets.clear();
    seen_targets.clear();

    let primary_window = primary_window.iter().next();

    for (entity, screenshot) in screenshots.iter() {
        let render_target = screenshot.0.clone();
        let Some(render_target) = render_target.normalize(primary_window) else {
            warn!(
                "Unknown render target for screenshot, skipping: {:?}",
                render_target
            );
            continue;
        };
        if seen_targets.contains(&render_target) {
            warn!(
                "Duplicate render target for screenshot, skipping entity {}: {:?}",
                entity, render_target
            );
            // If we don't despawn the entity here, it will be captured again in the next frame
            commands.entity(entity).despawn();
            continue;
        }
        seen_targets.insert(render_target.clone());
        targets.insert(entity, render_target);
        commands.entity(entity).insert(Capturing);
    }

    system_state.apply(&mut main_world);
}

fn prepare_screenshots(
    targets: Res<RenderScreenshotTargets>,
    mut transfers: ResMut<ImageTransfers>,
    mut prepared: ResMut<RenderScreenshotsPrepared>,
    window_surfaces: Query<(MainEntity, &SurfaceData)>,
    render_device: Res<RenderDevice>,
    screenshot_pipeline: Res<ScreenshotToScreenPipeline>,
    pipeline_cache: Res<PipelineCache>,
    mut pipelines: ResMut<SpecializedRenderPipelines<ScreenshotToScreenPipeline>>,
    images: Res<RenderAssets<GpuImage>>,
    manual_texture_views: Res<ManualTextureViews>,
    mut view_target_attachments: ResMut<ViewTargetAttachments>,
) {
    prepared.clear();
    if !targets
        .values()
        .any(|target| matches!(target, NormalizedRenderTarget::Image(_)))
    {
        transfers.0 = None;
    }
    for (entity, target) in targets.iter() {
        match target {
            NormalizedRenderTarget::Window(window) => {
                let window = window.entity();
                let Some((_, surface_data)) = window_surfaces.iter().find(|(e, _)| *e == window)
                else {
                    warn!("Unknown window for screenshot, skipping: {}", window);
                    continue;
                };
                let view_format = surface_data
                    .texture_view_format
                    .unwrap_or(surface_data.configuration.format);
                let size = Extent3d {
                    width: surface_data.configuration.width,
                    height: surface_data.configuration.height,
                    ..default()
                };
                let (texture_view, state) = prepare_screenshot_state(
                    size,
                    view_format,
                    None,
                    &render_device,
                    &screenshot_pipeline,
                    &pipeline_cache,
                    &mut pipelines,
                );
                prepared.insert(*entity, state);
                view_target_attachments.insert(
                    target.clone(),
                    OutputColorAttachment::new(texture_view.clone(), view_format),
                );
            }
            NormalizedRenderTarget::Image(image) => {
                let Some(gpu_image) = images.get(&image.handle) else {
                    warn!("Unknown image for screenshot, skipping: {:?}", image);
                    continue;
                };
                let view_format = gpu_image.view_format();
                let (texture_view, state) = prepare_screenshot_state(
                    gpu_image.texture_descriptor.size,
                    view_format,
                    Some((&gpu_image.texture, &mut transfers)),
                    &render_device,
                    &screenshot_pipeline,
                    &pipeline_cache,
                    &mut pipelines,
                );
                prepared.insert(*entity, state);
                view_target_attachments.insert(
                    target.clone(),
                    OutputColorAttachment::new(texture_view.clone(), view_format),
                );
            }
            NormalizedRenderTarget::TextureView(texture_view) => {
                let Some(manual_texture_view) = manual_texture_views.get(texture_view) else {
                    warn!(
                        "Unknown manual texture view for screenshot, skipping: {:?}",
                        texture_view
                    );
                    continue;
                };
                let view_format = manual_texture_view.view_format;
                let size = manual_texture_view.size.to_extents();
                let (texture_view, state) = prepare_screenshot_state(
                    size,
                    view_format,
                    None,
                    &render_device,
                    &screenshot_pipeline,
                    &pipeline_cache,
                    &mut pipelines,
                );
                prepared.insert(*entity, state);
                view_target_attachments.insert(
                    target.clone(),
                    OutputColorAttachment::new(texture_view.clone(), view_format),
                );
            }
            NormalizedRenderTarget::None { .. } => {
                // Nothing to screenshot!
            }
        }
    }
}

fn prepare_screenshot_state(
    size: Extent3d,
    format: TextureFormat,
    image: Option<(&Texture, &mut ImageTransfers)>,
    render_device: &RenderDevice,
    pipeline: &ScreenshotToScreenPipeline,
    pipeline_cache: &PipelineCache,
    pipelines: &mut SpecializedRenderPipelines<ScreenshotToScreenPipeline>,
) -> (TextureView, ScreenshotPreparedState) {
    let texture = render_device.create_texture(&wgpu::TextureDescriptor {
        label: Some("screenshot-capture-rendertarget"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::COPY_SRC
            | TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let texture_view = texture.create_view(&Default::default());
    let bytes =
        gpu_readback::get_aligned_size(size, format.pixel_size().unwrap_or(0) as u32) as u64;
    let copy_target = image
        .as_ref()
        .map(|(target, _)| *target)
        .filter(|target| can_copy_screenshot(target, format));
    let (available, recycle) = match image {
        Some((_, pool)) if bytes != 0 => {
            let (buffer, sender) = pool.take(bytes);
            (buffer, Some(sender))
        }
        _ => (None, None),
    };
    let buffer = available.unwrap_or_else(|| {
        render_device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("screenshot-transfer-buffer"),
            size: bytes,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let restore = if let Some(target) = copy_target {
        ScreenshotRestore::Copy(target.clone())
    } else {
        let bind_group = render_device.create_bind_group(
            "screenshot-to-screen-bind-group",
            &pipeline_cache.get_bind_group_layout(&pipeline.bind_group_layout),
            &BindGroupEntries::single(&texture_view),
        );
        ScreenshotRestore::Draw(
            bind_group,
            pipelines.specialize(pipeline_cache, pipeline, format),
        )
    };

    (
        texture_view,
        ScreenshotPreparedState {
            texture,
            buffer,
            recycle,
            restore,
            size,
        },
    )
}

pub struct ScreenshotPlugin;

impl Plugin for ScreenshotPlugin {
    fn build(&self, app: &mut bevy_app::App) {
        embedded_asset!(app, "screenshot.wesl");

        let (tx, rx) = std::sync::mpsc::channel();
        let (failed, failures) = async_channel::unbounded();
        app.register_type::<Screenshot>()
            .register_type::<ScreenshotFailed>()
            .insert_resource(FailedScreenshots(failures))
            .register_type::<ScreenshotCaptured>()
            .insert_resource(CapturedScreenshots(Arc::new(Mutex::new(rx))))
            .add_systems(
                First,
                clear_screenshots
                    .after(message_update_system)
                    .before(ApplyDeferred),
            )
            .add_systems(Update, (trigger_screenshots, trigger_failures));

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .insert_resource(RenderScreenshotsSender { ready: tx, failed })
            .init_resource::<RenderScreenshotTargets>()
            .init_resource::<RenderScreenshotsPrepared>()
            .init_gpu_resource::<ImageTransfers>()
            .init_gpu_resource::<SpecializedRenderPipelines<ScreenshotToScreenPipeline>>()
            .add_systems(RenderStartup, init_screenshot_to_screen_pipeline)
            .add_systems(ExtractSchedule, extract_screenshots.ambiguous_with_all())
            .add_systems(
                Render,
                prepare_screenshots
                    .after(prepare_view_attachments)
                    .before(prepare_view_targets)
                    .in_set(RenderSystems::PrepareViews),
            );
    }
}

#[derive(Resource)]
pub struct ScreenshotToScreenPipeline {
    pub bind_group_layout: BindGroupLayoutDescriptor,
    pub shader: Handle<Shader>,
}

pub fn init_screenshot_to_screen_pipeline(mut commands: Commands, asset_server: Res<AssetServer>) {
    let bind_group_layout = BindGroupLayoutDescriptor::new(
        "screenshot-to-screen-bgl",
        &BindGroupLayoutEntries::single(
            wgpu::ShaderStages::FRAGMENT,
            texture_2d(wgpu::TextureSampleType::Float { filterable: false }),
        ),
    );

    let shader = load_embedded_asset!(asset_server.as_ref(), "screenshot.wesl");

    commands.insert_resource(ScreenshotToScreenPipeline {
        bind_group_layout,
        shader,
    });
}

impl SpecializedRenderPipeline for ScreenshotToScreenPipeline {
    type Key = TextureFormat;

    fn specialize(&self, key: Self::Key) -> RenderPipelineDescriptor {
        RenderPipelineDescriptor {
            label: Some(Cow::Borrowed("screenshot-to-screen")),
            layout: vec![self.bind_group_layout.clone()],
            vertex: VertexState {
                shader: self.shader.clone(),
                ..default()
            },
            primitive: wgpu::PrimitiveState {
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            multisample: Default::default(),
            fragment: Some(FragmentState {
                shader: self.shader.clone(),
                targets: vec![Some(wgpu::ColorTargetState {
                    format: key,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                ..default()
            }),
            ..default()
        }
    }
}

pub(crate) type SubmitScreenshotCommandsState<'w, 's> =
    Query<'w, 's, (MainEntity, &'s ExtractedWindow)>;

/// Whether [`submit_screenshot_commands`] has something to do.
pub(crate) fn has_screenshot_commands(world: &World) -> bool {
    !world.resource::<RenderScreenshotTargets>().is_empty()
}

pub(crate) fn submit_screenshot_commands(
    world: &World,
    state: &mut SystemState<SubmitScreenshotCommandsState>,
    encoder: &mut CommandEncoder,
) {
    let targets = world.resource::<RenderScreenshotTargets>();
    let prepared = world.resource::<RenderScreenshotsPrepared>();
    let pipelines = world.resource::<PipelineCache>();
    let gpu_images = world.resource::<RenderAssets<GpuImage>>();
    let manual_texture_views = world.resource::<ManualTextureViews>();

    let windows = state.get(world).unwrap();

    for (entity, render_target) in targets.iter() {
        match render_target {
            NormalizedRenderTarget::Window(window) => {
                let window = window.entity();
                let Some((_, window)) = windows.iter().find(|(e, _)| *e == window) else {
                    continue;
                };
                let width = window.physical_width;
                let height = window.physical_height;
                let Some(texture_format) = window.swap_chain_texture_view_format else {
                    continue;
                };
                let Some(swap_chain_texture_view) = window.swap_chain_texture_view.as_ref() else {
                    continue;
                };
                render_screenshot(
                    encoder,
                    prepared,
                    pipelines,
                    entity,
                    width,
                    height,
                    texture_format,
                    swap_chain_texture_view,
                );
            }
            NormalizedRenderTarget::Image(image) => {
                let Some(gpu_image) = gpu_images.get(&image.handle) else {
                    warn!("Unknown image for screenshot, skipping: {:?}", image);
                    continue;
                };
                let width = gpu_image.texture_descriptor.size.width;
                let height = gpu_image.texture_descriptor.size.height;
                let texture_format = gpu_image.texture_descriptor.format;
                let texture_view = gpu_image.texture_view.deref();
                render_screenshot(
                    encoder,
                    prepared,
                    pipelines,
                    entity,
                    width,
                    height,
                    texture_format,
                    texture_view,
                );
            }
            NormalizedRenderTarget::TextureView(texture_view) => {
                let Some(texture_view) = manual_texture_views.get(texture_view) else {
                    warn!(
                        "Unknown manual texture view for screenshot, skipping: {:?}",
                        texture_view
                    );
                    continue;
                };
                let width = texture_view.size.x;
                let height = texture_view.size.y;
                let texture_format = texture_view.view_format;
                let texture_view = texture_view.texture_view.deref();
                render_screenshot(
                    encoder,
                    prepared,
                    pipelines,
                    entity,
                    width,
                    height,
                    texture_format,
                    texture_view,
                );
            }
            NormalizedRenderTarget::None { .. } => {
                // Nothing to screenshot!
            }
        };
    }
}

fn can_copy_screenshot(target: &wgpu::Texture, view_format: TextureFormat) -> bool {
    target.usage().contains(TextureUsages::COPY_DST)
        && target.dimension() == wgpu::TextureDimension::D2
        && target.depth_or_array_layers() == 1
        && target.mip_level_count() == 1
        && target.sample_count() == 1
        && matches!(
            view_format.remove_srgb_suffix(),
            TextureFormat::Rgba8Unorm | TextureFormat::Bgra8Unorm
        )
        && target.format().remove_srgb_suffix() == view_format.remove_srgb_suffix()
}

fn copy_screenshot(encoder: &mut CommandEncoder, source: &wgpu::Texture, target: &wgpu::Texture) {
    encoder.copy_texture_to_texture(
        source.as_image_copy(),
        target.as_image_copy(),
        source.size(),
    );
}

fn render_screenshot(
    encoder: &mut CommandEncoder,
    prepared: &RenderScreenshotsPrepared,
    pipelines: &PipelineCache,
    entity: &Entity,
    width: u32,
    height: u32,
    texture_format: TextureFormat,
    texture_view: &wgpu::TextureView,
) {
    if let Some(prepared_state) = &prepared.get(entity) {
        let extent = Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        encoder.copy_texture_to_buffer(
            prepared_state.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &prepared_state.buffer,
                layout: gpu_readback::layout_data(extent, texture_format),
            },
            extent,
        );

        let (bind_group, pipeline_id) = match &prepared_state.restore {
            ScreenshotRestore::Copy(target) => {
                copy_screenshot(encoder, &prepared_state.texture, target);
                return;
            }
            ScreenshotRestore::Draw(group, id) => (group, *id),
        };
        if let Some(pipeline) = pipelines.get_render_pipeline(pipeline_id) {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screenshot_to_screen_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

pub(crate) fn collect_screenshots(world: &mut World) {
    #[cfg(feature = "trace")]
    let _span = bevy_log::info_span!("collect_screenshots").entered();

    let sender = world.resource::<RenderScreenshotsSender>();
    let prepared = world.resource::<RenderScreenshotsPrepared>();

    for (entity, prepared) in prepared.iter() {
        let entity = *entity;
        let sender = sender.clone();
        let width = prepared.size.width;
        let height = prepared.size.height;
        let texture_format = prepared.texture.format();
        let Ok(pixel_size) = texture_format.pixel_size() else {
            let _ = sender.failed.try_send(ScreenshotFailed {
                entity,
                reason: format!("Unsupported screenshot format {texture_format:?}"),
            });
            continue;
        };
        let buffer = prepared.buffer.clone();
        let recycle = prepared.recycle.clone();

        let mapped = map_screenshot(&buffer);
        let finish = async move {
            let result = match read_screenshot(
                &buffer,
                mapped,
                width as usize * pixel_size,
                height as usize,
            )
            .await
            {
                Ok(pixels) => pixels,
                Err(reason) => {
                    let _ = sender.failed.try_send(ScreenshotFailed { entity, reason });
                    return;
                }
            };
            if let Some(sender) = recycle {
                buffer.unmap();
                let _ = sender.try_send(buffer);
            }

            if let Err(e) = sender.ready.send((
                entity,
                Image::new(
                    Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                    wgpu::TextureDimension::D2,
                    result,
                    texture_format,
                    RenderAssetUsages::MAIN_WORLD,
                ),
            )) {
                error!("Failed to send screenshot: {}", e);
            }
        };

        AsyncComputeTaskPool::get().spawn(finish).detach();
    }
}

fn map_screenshot(buffer: &Buffer) -> async_channel::Receiver<Result<(), wgpu::BufferAsyncError>> {
    let (tx, rx) = async_channel::bounded(1);
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.try_send(result);
        });
    rx
}

async fn read_screenshot(
    buffer: &Buffer,
    mapped: async_channel::Receiver<Result<(), wgpu::BufferAsyncError>>,
    row_bytes: usize,
    height: usize,
) -> Result<Vec<u8>, String> {
    mapped
        .recv()
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let data = buffer
        .slice(..)
        .get_mapped_range()
        .map_err(|e| e.to_string())?;
    Ok(pack_screenshot_rows(&data, row_bytes, height))
}

#[test]
fn failed_readbacks_notify_only_live_requests_and_despawn_them() {
    use bevy_ecs::system::RunSystemOnce;

    let mut world = World::new();
    let (tx, rx) = async_channel::unbounded();
    world.insert_resource(FailedScreenshots(rx));
    let cancelled = world.spawn(Capturing).id();
    world.despawn(cancelled);
    let request = world.spawn(Capturing).id();
    let other = world.spawn(Capturing).id();
    let (seen, delivered) = std::sync::mpsc::channel();
    world.add_observer(move |failure: On<ScreenshotFailed>| {
        seen.send((failure.entity, failure.reason.clone())).unwrap();
    });
    for entity in [cancelled, request] {
        tx.try_send(ScreenshotFailed {
            entity,
            reason: "cancelled".into(),
        })
        .unwrap();
    }
    world.run_system_once(trigger_failures).unwrap();
    assert_eq!(delivered.try_recv().unwrap(), (request, "cancelled".into()));
    assert!(delivered.try_recv().is_err());
    assert!(world.get_entity(request).is_err());
    assert!(world.get::<Capturing>(other).is_some());
}

#[test]
fn image_transfers_only_reuse_completed_buffers_of_the_requested_size() {
    let (device, _) = crate::test_utils::create_dummy_device();
    let mut pool = ImageTransfers::default();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let (first, complete) = pool.take(256);
    assert!(first.is_none());
    assert!(pool.take(256).0.is_none());
    complete.try_send(buffer.clone()).unwrap();
    let reused = pool.take(256).0.unwrap();
    assert_eq!(reused.id(), buffer.id());
    complete.try_send(reused).unwrap();
    assert!(pool.take(512).0.is_none());
    pool.0 = None;
    assert!(complete.try_send(buffer).is_err());
}

#[test]
fn screenshot_can_finish_after_one_poll_even_if_the_worker_starts_late() {
    let (device, queue) = crate::test_utils::create_dummy_device();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 4,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    queue.write_buffer(&buffer, 0, &[1, 2, 3, 4]);
    queue.submit([]);
    let mapped = map_screenshot(&buffer);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    mapped.try_recv().unwrap().unwrap();
    assert_eq!(
        &*buffer.slice(..).get_mapped_range().unwrap(),
        &[1, 2, 3, 4]
    );
}

fn pack_screenshot_rows(data: &[u8], row_bytes: usize, height: usize) -> Vec<u8> {
    let stride = RenderDevice::align_copy_bytes_per_row(row_bytes);
    if stride == row_bytes {
        return data[..row_bytes * height].to_vec();
    }

    let mut pixels = Vec::with_capacity(row_bytes * height);
    for row in data[..stride * height].chunks_exact(stride) {
        pixels.extend_from_slice(&row[..row_bytes]);
    }
    pixels
}

#[test]
fn screenshot_discards_padding_and_preserves_row_order() {
    for row_bytes in [4, 252, 256, 260, 3140] {
        let stride = RenderDevice::align_copy_bytes_per_row(row_bytes);
        let mut mapped = vec![255; stride * 3];
        for (index, row) in mapped.chunks_exact_mut(stride).enumerate() {
            row[..row_bytes].fill(index as u8);
        }
        let packed = pack_screenshot_rows(&mapped, row_bytes, 3);
        assert_eq!(packed.len(), row_bytes * 3);
        for (index, row) in packed.chunks_exact(row_bytes).enumerate() {
            assert!(row.iter().all(|&byte| byte == index as u8));
        }
    }
}

#[test]
fn failed_or_abandoned_map_cannot_deliver_pixels() {
    use bevy_platform::future::block_on;

    let (device, _) = crate::test_utils::create_dummy_device();
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let (tx, rx) = async_channel::bounded(1);
    tx.try_send(Err(wgpu::BufferAsyncError)).unwrap();
    assert!(block_on(read_screenshot(&buffer, rx, 4, 1)).is_err());

    let (tx, rx) = async_channel::bounded(1);
    drop(tx);
    assert!(block_on(read_screenshot(&buffer, rx, 4, 1)).is_err());
}

#[cfg(all(test, not(target_arch = "wasm32")))]
#[test]
fn first_image_capture_restores_srgb_and_alpha_without_a_pipeline() {
    use bevy_platform::future::block_on;
    use wgpu::TextureFormat::{Bgra8UnormSrgb, Rgba16Float, Rgba8Unorm, Rgba8UnormSrgb};

    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let Ok(adapter) = block_on(instance.request_adapter(&Default::default())) else {
        eprintln!("No graphics adapter available for screenshot readback");
        return;
    };
    eprintln!("Screenshot restore on {:?}", adapter.get_info());
    let (device, queue) = block_on(adapter.request_device(&Default::default())).unwrap();
    let size = Extent3d {
        width: 3,
        height: 1,
        depth_or_array_layers: 1,
    };
    let descriptor = |format| wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: TextureUsages::COPY_SRC | TextureUsages::COPY_DST | TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    };
    let pixels = [0, 3, 255, 0, 17, 128, 254, 113, 255, 192, 42, 255];
    for (storage, view) in [
        (Rgba8Unorm, Rgba8UnormSrgb),
        (Bgra8UnormSrgb, Bgra8UnormSrgb),
    ] {
        let source = device.create_texture(&descriptor(view));
        let target = device.create_texture(&wgpu::TextureDescriptor {
            view_formats: &[view],
            ..descriptor(storage)
        });
        assert!(can_copy_screenshot(&target, view));
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: pixels.len() as u64,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_texture(source.as_image_copy(), &pixels, Default::default(), size);
        let mut encoder = device.create_command_encoder(&Default::default());
        copy_screenshot(&mut encoder, &source, &target);
        encoder.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: Default::default(),
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |mapped| mapped.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        assert_eq!(&*slice.get_mapped_range().unwrap(), &pixels);
    }
    let no_copy = device.create_texture(&wgpu::TextureDescriptor {
        usage: TextureUsages::RENDER_ATTACHMENT,
        ..descriptor(Rgba8Unorm)
    });
    assert!(!can_copy_screenshot(&no_copy, Rgba8Unorm));
    assert!(!can_copy_screenshot(
        &device.create_texture(&descriptor(Rgba16Float)),
        Rgba16Float
    ));
}
