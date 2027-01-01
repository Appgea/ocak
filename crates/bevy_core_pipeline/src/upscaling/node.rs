use crate::{blit::BlitPipeline, joined_passes::JoinedViews, upscaling::ViewUpscalingPipeline};
use bevy_camera::{CameraOutputMode, ClearColor, ClearColorConfig, NormalizedRenderTarget};
use bevy_diagnostic::FrameCount;
use bevy_ecs::prelude::*;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_asset::RenderAssets,
    render_resource::{
        BindGroup, PipelineCache, RenderPassDescriptor, TextureDimension, TextureFormat,
        TextureUsages, TextureViewId,
    },
    renderer::{RenderContext, ViewQuery},
    texture::GpuImage,
    view::{Tonemapping, ViewTarget},
};

#[derive(Default)]
pub struct UpscalingBindGroupCache {
    cached: Option<(TextureViewId, BindGroup)>,
    last_used: u32,
}

// A copy addresses the whole texture, not the attachment's view. Require the image's
// own default view and a single subresource, including when a screenshot redirects it.
fn can_copy_hdr(target: &ViewTarget, image: &GpuImage) -> bool {
    let source = target.main_texture();
    let destination = &image.texture;
    image.texture_view_descriptor.is_none()
        && target
            .out_texture()
            .is_some_and(|view| view.id() == image.texture_view.id())
        && target.out_texture_view_format() == Some(TextureFormat::Rgba16Float)
        && source.format() == TextureFormat::Rgba16Float
        && destination.format() == TextureFormat::Rgba16Float
        && source.id() != destination.id()
        && source.size() == destination.size()
        && destination.dimension() == TextureDimension::D2
        && destination.depth_or_array_layers() == 1
        && destination.mip_level_count() == 1
        && destination.sample_count() == 1
        && source.usage().contains(TextureUsages::COPY_SRC)
        && destination.usage().contains(TextureUsages::COPY_DST)
}

pub fn upscaling(
    view: ViewQuery<(
        &ViewTarget,
        &ViewUpscalingPipeline,
        Option<&ExtractedCamera>,
        Option<&Tonemapping>,
    )>,
    images: Option<Res<RenderAssets<GpuImage>>>,
    pipeline_cache: Res<PipelineCache>,
    blit_pipeline: Res<BlitPipeline>,
    clear_color_global: Res<ClearColor>,
    joined: Res<JoinedViews>,
    frame: Option<Res<FrameCount>>,
    mut cache: Local<UpscalingBindGroupCache>,
    mut ctx: RenderContext,
) {
    // Joined views and direct copies can bypass the blit indefinitely. Keep the
    // previous frame's group for other views, but release older source textures.
    if let Some(frame) = &frame
        && frame.0.wrapping_sub(cache.last_used) > 1
    {
        cache.cached = None;
    }
    let draws_into_output = joined.output.contains(&view.entity());
    let is_empty = joined.empty.contains(&view.entity());
    let (target, upscaling_target, camera, tonemapping) = view.into_inner();
    if draws_into_output && target.needs_present() {
        // The picture is there already, see `JoinedPasses`.
        return;
    }

    let clear_color = if let Some(camera) = camera {
        match camera.output_mode {
            CameraOutputMode::Write { clear_color, .. } => clear_color,
            CameraOutputMode::Skip => return,
        }
    } else {
        ClearColorConfig::Default
    };
    let clear_color = match clear_color {
        ClearColorConfig::Default => Some(clear_color_global.0),
        ClearColorConfig::Custom(color) => Some(color),
        ClearColorConfig::None => None,
    };
    let empty_color = target.undrawn_clear_color().filter(|_| is_empty);
    let converted_clear_color = empty_color.or(clear_color.map(Into::into));

    // Joined output guarantees one full, unblended view in linear space. A mirror
    // without tonemapping only has a nearest-neighbor copy left to do.
    if draws_into_output
        && !is_empty
        && tonemapping == Some(&Tonemapping::None)
        && let Some(NormalizedRenderTarget::Image(handle)) = camera.and_then(|c| c.target.as_ref())
        && let Some(image) = images
            .as_ref()
            .and_then(|images| images.get(&handle.handle))
        && can_copy_hdr(target, image)
    {
        let source = target.main_texture();
        ctx.command_encoder().copy_texture_to_texture(
            source.as_image_copy(),
            image.texture.as_image_copy(),
            source.size(),
        );
        // Mark the output written just as opening the draw pass would.
        let _ = target.out_texture_color_attachment(converted_clear_color);
        return;
    }

    // texture to be upscaled to the output texture
    let main_texture_view = target.main_texture_view();

    if let Some(frame) = frame {
        cache.last_used = frame.0;
    }
    let bind_group = match &mut cache.cached {
        Some((id, bind_group)) if main_texture_view.id() == *id => bind_group,
        cached => {
            let bind_group = blit_pipeline.create_bind_group(
                ctx.render_device(),
                main_texture_view,
                &pipeline_cache,
            );

            let (_, bind_group) = cached.insert((main_texture_view.id(), bind_group));
            bind_group
        }
    };

    let Some(out_attachment) = target.out_texture_color_attachment(converted_clear_color) else {
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let pass_ts = diagnostics
        .filter(|d| !d.supports_timestamps_inside_passes())
        .and_then(|d| d.render_pass_timestamps("upscaling"));
    let pass_descriptor = RenderPassDescriptor {
        label: Some("upscaling"),
        color_attachments: &[Some(out_attachment)],
        depth_stencil_attachment: None,
        timestamp_writes: pass_ts.as_ref().map(|t| t.render_pass()),
        occlusion_query_set: None,
        multiview_mask: None,
    };

    let Some(pipeline) = pipeline_cache.get_render_pipeline(upscaling_target.0) else {
        // we need to do some work on the swapchain to avoid uninitialized-drawable
        // artifacts (a pink/magenta screen) on Metal platforms
        #[cfg(any(target_os = "macos", target_os = "ios"))]
        ctx.command_encoder().begin_render_pass(&pass_descriptor);
        return;
    };

    let time_span = diagnostics.time_span(ctx.command_encoder(), "upscaling");

    {
        let mut render_pass = ctx.command_encoder().begin_render_pass(&pass_descriptor);

        if let Some(camera) = camera
            && let Some(viewport) = &camera.viewport
        {
            let size = viewport.physical_size;
            let position = viewport.physical_position;
            render_pass.set_scissor_rect(position.x, position.y, size.x, size.y);
        }

        // The clear color is all there is to see otherwise.
        if empty_color.is_none() {
            render_pass.set_pipeline(pipeline);
            render_pass.set_bind_group(0, bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }

    time_span.end(ctx.command_encoder());
}
