use crate::{
    joined_passes::{JoinedViews, LastPass},
    tonemapping::{TonemappingGlow, TonemappingLuts, TonemappingPipeline, ViewTonemappingPipeline},
};

use bevy_ecs::{prelude::*, system::SystemParam};
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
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
}

/// What tonemapping needs to know about a view.
pub type TonemappingView = (
    Entity,
    &'static ExtractedCamera,
    &'static ViewUniformOffset,
    &'static ViewTarget,
    &'static ViewTonemappingPipeline,
    &'static Tonemapping,
    Option<&'static TonemappingGlow>,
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
    joined: Res<'w, JoinedViews>,
    cache: Local<'s, TonemappingBindGroupCache>,
}

/// The tonemapping of one view, ready to be drawn over the whole of a pass that starts with it.
pub struct TonemappingDraw<'a> {
    pub color_attachment: RenderPassColorAttachment<'a>,
    pub pipeline: &'a RenderPipeline,
    pub bind_group: BindGroup,
    pub view_uniform_offset: u32,
    pub glow: Option<&'a BindGroup>,
}

impl Tonemapper<'_, '_> {
    /// Flips the main textures of the view, so that the picture goes from one into the other. If
    /// this pass is the last one, the picture goes to the target and nothing is flipped.
    /// Returns `None`, with nothing flipped, if the view has no tonemapping or its pipeline is not
    /// ready.
    pub fn prepare<'a>(
        &'a mut self,
        render_device: &RenderDevice,
        (view, camera, view_uniform_offset, target, view_tonemapping_pipeline, tonemapping, glow): (
            Entity,
            &ExtractedCamera,
            &ViewUniformOffset,
            &'a ViewTarget,
            &ViewTonemappingPipeline,
            &Tonemapping,
            Option<&'a TonemappingGlow>,
        ),
    ) -> Option<TonemappingDraw<'a>> {
        if !tonemapping.is_enabled() || !camera.hdr {
            return None;
        }
        let glow = if self.joined.bloom.contains(&view) {
            Some(&glow?.0)
        } else {
            None
        };

        let pipeline = self
            .pipeline_cache
            .get_render_pipeline(view_tonemapping_pipeline.0)?;

        let view_uniforms_buffer = &self.view_uniforms.uniforms;
        let view_uniforms_id = view_uniforms_buffer.buffer().unwrap().id();

        let (source, color_attachment) = if self.joined.ends_with(view, LastPass::Tonemapping) {
            let out = target.out_texture_color_attachment(Some(Default::default()))?;
            (target.main_texture_view(), out)
        } else {
            let post_process = target.post_process_write();
            let attachment = RenderPassColorAttachment {
                view: post_process.destination,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(Default::default()), // TODO shouldn't need to be cleared
                    store: StoreOp::Store,
                },
            };
            (post_process.source, attachment)
        };

        let cache = &mut *self.cache;
        let tonemapping_changed = cache.last_tonemapping != Some(*tonemapping);
        if tonemapping_changed {
            cache.last_tonemapping = Some(*tonemapping);
        }

        let bind_group = match &mut cache.cached {
            Some((buffer_id, texture_id, lut_id, bind_group))
                if view_uniforms_id == *buffer_id
                    && source.id() == *texture_id
                    && *lut_id != self.fallback_image.d3.texture_view.id()
                    && !tonemapping_changed =>
            {
                bind_group.clone()
            }
            cached => {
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
            view_uniform_offset: view_uniform_offset.offset,
            glow,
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
        color_attachments: &[Some(draw.color_attachment)],
        depth_stencil_attachment: None,
        timestamp_writes: pass_ts.as_ref().map(|t| t.render_pass()),
        occlusion_query_set: None,
        multiview_mask: None,
    };

    let time_span = diagnostics.time_span(ctx.command_encoder(), "tonemapping");

    {
        let mut render_pass = ctx.command_encoder().begin_render_pass(&pass_descriptor);

        render_pass.set_pipeline(draw.pipeline);
        render_pass.set_bind_group(0, &draw.bind_group, &[draw.view_uniform_offset]);
        if let Some(glow) = draw.glow {
            render_pass.set_bind_group(1, glow, &[]);
        }
        render_pass.draw(0..3, 0..1);
    }

    time_span.end(ctx.command_encoder());
}
