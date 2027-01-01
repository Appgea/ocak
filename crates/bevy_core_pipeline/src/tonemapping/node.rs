use crate::{
    blit::BlitPipeline,
    joined_passes::JoinedViews,
    tonemapping::{
        AddedBloom, AddedBloomTexture, TonemappingLuts, TonemappingPipeline,
        ViewTonemappingPipeline,
    },
    upscaling::ViewUpscalingPipeline,
};

use bevy_color::LinearRgba;
use bevy_diagnostic::FrameCount;
use bevy_ecs::{prelude::*, system::SystemParam};
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    extract_component::{ComponentUniforms, DynamicUniformIndex},
    render_asset::RenderAssets,
    render_resource::{
        BindGroup, BindGroupEntries, BufferId, LoadOp, Operations, PipelineCache,
        RenderPassColorAttachment, RenderPassDescriptor, RenderPipeline, StoreOp, TextureViewId,
    },
    renderer::{RenderContext, RenderDevice, ViewQuery},
    texture::{FallbackImage, GpuImage},
    view::{ViewTarget, ViewUniformOffset, ViewUniforms},
};

use super::{get_lut_bindings, Tonemapping};

/// Cached bind group state for tonemapping.
#[derive(Default)]
pub struct TonemappingBindGroupCache {
    cached: Option<(BufferId, TextureViewId, TextureViewId, BindGroup)>,
    last_tonemapping: Option<Tonemapping>,
    last_used: u32,
}

/// What tonemapping needs to know about a view.
pub type TonemappingView = (
    Entity,
    &'static ExtractedCamera,
    &'static ViewUniformOffset,
    &'static ViewTarget,
    &'static ViewTonemappingPipeline,
    &'static Tonemapping,
    Option<(
        &'static AddedBloomTexture,
        &'static DynamicUniformIndex<AddedBloom>,
    )>,
    Option<&'static ViewUpscalingPipeline>,
);

/// Sets up the tonemapping of a view for whichever pass draws it.
#[derive(SystemParam)]
pub struct Tonemapper<'w, 's> {
    pipeline_cache: Res<'w, PipelineCache>,
    tonemapping_pipeline: Res<'w, TonemappingPipeline>,
    gpu_images: Res<'w, RenderAssets<GpuImage>>,
    fallback_image: Res<'w, FallbackImage>,
    view_uniforms: Res<'w, ViewUniforms>,
    tonemapping_luts: Res<'w, TonemappingLuts>,
    added_blooms: Res<'w, ComponentUniforms<AddedBloom>>,
    blit_pipeline: Res<'w, BlitPipeline>,
    joined: Res<'w, JoinedViews>,
    frame: Option<Res<'w, FrameCount>>,
    cache: Local<'s, TonemappingBindGroupCache>,
}

/// The tonemapping of one view, ready to be drawn over the whole of its attachment.
pub struct TonemappingDraw<'a> {
    color_attachment: RenderPassColorAttachment<'a>,
    pub pipeline: &'a RenderPipeline,
    pub bind_group: BindGroup,
    /// Of the view, and of the bloom if it is added.
    dynamic_offsets: [u32; 2],
    dynamic_offset_count: usize,
}

impl TonemappingDraw<'_> {
    /// The offsets for the bind group.
    pub fn dynamic_offsets(&self) -> &[u32] {
        &self.dynamic_offsets[..self.dynamic_offset_count]
    }

    /// The attachment of a pass that starts with this draw.
    pub fn color_attachment(&self) -> RenderPassColorAttachment<'_> {
        self.color_attachment.clone()
    }
}

impl Tonemapper<'_, '_> {
    // A joined or blooming view can bypass the plain group indefinitely.
    // Allow other views in this frame to reuse the previous frame's group.
    fn expire_unused(&mut self) {
        if let Some(frame) = &self.frame
            && frame.0.wrapping_sub(self.cache.last_used) > 1
        {
            self.cache.cached = None;
        }
    }

    /// Draws the main texture into the output as it is.
    pub fn copy<'a>(
        &'a self,
        render_device: &RenderDevice,
        target: &'a ViewTarget,
        view_upscaling_pipeline: &ViewUpscalingPipeline,
    ) -> Option<TonemappingDraw<'a>> {
        Some(TonemappingDraw {
            pipeline: self
                .pipeline_cache
                .get_render_pipeline(view_upscaling_pipeline.id())?,
            bind_group: self.blit_pipeline.create_bind_group(
                render_device,
                target.main_texture_view(),
                &self.pipeline_cache,
            ),
            color_attachment: target.out_texture_color_attachment(Some(LinearRgba::NONE))?,
            dynamic_offsets: [0; 2],
            dynamic_offset_count: 0,
        })
    }

    /// Flips the main textures of the view, so that the picture goes from one into the other.
    /// Returns `None`, with nothing flipped, if the view has no tonemapping or its pipeline is not
    /// ready.
    ///
    /// The picture of a view in [`JoinedViews::output`] goes into the output, and nothing is flipped.
    /// As long as its pipeline is not ready, the picture goes there as it is.
    pub fn prepare<'a>(
        &'a mut self,
        render_device: &RenderDevice,
        (
            view,
            camera,
            view_uniform_offset,
            target,
            view_tonemapping_pipeline,
            tonemapping,
            bloom,
            view_upscaling_pipeline,
        ): (
            Entity,
            &ExtractedCamera,
            &ViewUniformOffset,
            &'a ViewTarget,
            &ViewTonemappingPipeline,
            &Tonemapping,
            Option<(&AddedBloomTexture, &DynamicUniformIndex<AddedBloom>)>,
            Option<&ViewUpscalingPipeline>,
        ),
    ) -> Option<TonemappingDraw<'a>> {
        self.expire_unused();
        if !tonemapping.is_enabled() || !camera.hdr {
            return None;
        }

        let draws_into_output = self.joined.output.contains(&view);
        let pipeline = self
            .pipeline_cache
            .get_render_pipeline(view_tonemapping_pipeline.id);
        let bloom = bloom
            .zip(self.added_blooms.binding())
            .filter(|_| view_tonemapping_pipeline.adds_bloom);
        let is_ready = bloom.is_some() == view_tonemapping_pipeline.adds_bloom;
        let Some(pipeline) = pipeline.filter(|_| is_ready) else {
            return view_upscaling_pipeline
                .filter(|_| draws_into_output)
                .and_then(|pipeline| self.copy(render_device, target, pipeline));
        };

        let view_uniforms_buffer = &self.view_uniforms.uniforms;
        let view_uniforms_id = view_uniforms_buffer.buffer().unwrap().id();

        let (source, color_attachment) = if draws_into_output {
            let output = target.out_texture_color_attachment(Some(LinearRgba::NONE))?;
            (target.main_texture_view(), output)
        } else {
            let post_process = target.post_process_write();
            let destination = RenderPassColorAttachment {
                view: post_process.destination,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Default::default()), // TODO shouldn't need to be cleared
                    store: StoreOp::Store,
                },
            };
            (post_process.source, destination)
        };

        let cache = &mut *self.cache;
        let tonemapping_changed = cache.last_tonemapping != Some(*tonemapping);
        // The bloom group is transient and must not relabel the cached LUT.
        if bloom.is_none() {
            cache.last_tonemapping = Some(*tonemapping);
            if let Some(frame) = &self.frame {
                cache.last_used = frame.0;
            }
        }

        let bind_group_with_bloom = bloom.as_ref().map(|((texture, _), uniform)| {
            let lut_bindings = get_lut_bindings(
                &self.gpu_images,
                &self.tonemapping_luts,
                tonemapping,
                &self.fallback_image,
            );
            render_device.create_bind_group(
                "tonemapping_and_bloom_bind_group",
                &self
                    .pipeline_cache
                    .get_bind_group_layout(&self.tonemapping_pipeline.texture_and_bloom_bind_group),
                &BindGroupEntries::sequential((
                    view_uniforms_buffer,
                    source,
                    &self.tonemapping_pipeline.sampler,
                    lut_bindings.0,
                    lut_bindings.1,
                    &texture.view,
                    &texture.sampler,
                    uniform.clone(),
                )),
            )
        });

        let bind_group = match (bind_group_with_bloom, &mut cache.cached) {
            (Some(bind_group), _) => bind_group,
            (_, Some((buffer_id, texture_id, lut_id, bind_group)))
                if view_uniforms_id == *buffer_id
                    && source.id() == *texture_id
                    && *lut_id != self.fallback_image.d3.texture_view.id()
                    && !tonemapping_changed =>
            {
                bind_group.clone()
            }
            (_, cached) => {
                let lut_bindings = get_lut_bindings(
                    &self.gpu_images,
                    &self.tonemapping_luts,
                    tonemapping,
                    &self.fallback_image,
                );

                let bind_group = render_device.create_bind_group(
                    None,
                    &self
                        .pipeline_cache
                        .get_bind_group_layout(&self.tonemapping_pipeline.texture_bind_group),
                    &BindGroupEntries::sequential((
                        view_uniforms_buffer,
                        source,
                        &self.tonemapping_pipeline.sampler,
                        lut_bindings.0,
                        lut_bindings.1,
                    )),
                );

                let (_, _, _, bind_group) = cached.insert((
                    view_uniforms_id,
                    source.id(),
                    lut_bindings.0.id(),
                    bind_group,
                ));
                bind_group.clone()
            }
        };

        Some(TonemappingDraw {
            color_attachment,
            pipeline,
            bind_group,
            dynamic_offsets: [
                view_uniform_offset.offset,
                bloom
                    .as_ref()
                    .map_or(0, |((_, uniform), _)| uniform.index()),
            ],
            dynamic_offset_count: 1 + usize::from(bloom.is_some()),
        })
    }
}

pub fn tonemapping(
    view: ViewQuery<TonemappingView>,
    joined: Res<JoinedViews>,
    mut tonemapper: Tonemapper,
    mut ctx: RenderContext,
) {
    if joined.tonemapping.contains(&view.entity()) {
        // The UI pass draws it, see `JoinedPasses`.
        tonemapper.expire_unused();
        return;
    }
    let Some(draw) = tonemapper.prepare(ctx.render_device(), view.into_inner()) else {
        return;
    };

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let pass_ts = diagnostics
        .filter(|d| !d.supports_timestamps_inside_passes())
        .and_then(|d| d.render_pass_timestamps("tonemapping"));
    let pass_descriptor = RenderPassDescriptor {
        label: Some("tonemapping"),
        color_attachments: &[Some(draw.color_attachment())],
        depth_stencil_attachment: None,
        timestamp_writes: pass_ts.as_ref().map(|t| t.render_pass()),
        occlusion_query_set: None,
        multiview_mask: None,
    };

    let time_span = diagnostics.time_span(ctx.command_encoder(), "tonemapping");

    {
        let mut render_pass = ctx.command_encoder().begin_render_pass(&pass_descriptor);

        render_pass.set_pipeline(draw.pipeline);
        render_pass.set_bind_group(0, &draw.bind_group, draw.dynamic_offsets());
        render_pass.draw(0..3, 0..1);
    }

    time_span.end(ctx.command_encoder());
}
