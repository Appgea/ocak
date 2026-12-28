use core::ops::Range;

use super::{ImageNodeBindGroups, UiBatch, UiMeta, UiViewTarget};

use crate::UiCameraView;
use bevy_core_pipeline::{
    joined_passes::{nothing_between, JoinedPasses, JoinedViews},
    tonemapping::{tonemapping, Tonemapper, Tonemapping, TonemappingView},
    upscaling::ViewUpscalingPipeline,
};
use bevy_ecs::{
    entity::EntityHash,
    prelude::*,
    system::{lifetimeless::*, SystemParamItem},
};
use bevy_math::FloatOrd;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_phase::*,
    render_resource::{CachedRenderPipelineId, RenderPassDescriptor},
    renderer::{RenderContext, ViewQuery},
    sync_world::MainEntity,
    view::*,
};
use indexmap::IndexMap;
use tracing::error;

/// Finds the views whose tonemapping [`ui_pass`] draws, see [`JoinedPasses`].
pub(crate) fn join_tonemapping_and_ui(
    world: &mut World,
    views: &mut QueryState<
        (Entity, &ExtractedCamera, &Tonemapping, &UiCameraView),
        With<JoinedPasses>,
    >,
    ui_views: &mut QueryState<&ExtractedView>,
) {
    views.update_archetypes(world);
    ui_views.update_archetypes(world);
    let world_ref = &*world;
    let phases = world_ref.resource::<ViewSortedRenderPhases<TransparentUi>>();
    let joined = views
        .iter_manual(world_ref)
        .filter(|(view, camera, view_tonemapping, ui_view)| {
            camera.hdr
                && view_tonemapping.is_enabled()
                && ui_views
                    .get_manual(world_ref, ui_view.0)
                    .ok()
                    .and_then(|ui_view| phases.get(&ui_view.retained_view_entity))
                    .is_some_and(|phase| !phase.items.is_empty())
                && nothing_between(
                    world_ref,
                    camera.schedule,
                    *view,
                    tonemapping.system_type_id(),
                    ui_pass.system_type_id(),
                )
        })
        .map(|(view, ..)| view)
        .collect();
    world.resource_mut::<JoinedViews>().tonemapping = joined;
}

/// The UI of a view in [`JoinedViews::output`] is drawn into another format.
pub(crate) fn use_format_of_output(
    joined: Res<JoinedViews>,
    views: Query<(&ViewTarget, &UiCameraView)>,
    mut ui_views: Query<&mut ExtractedView>,
) {
    for view in &joined.output {
        if let Ok((target, ui_view)) = views.get(*view)
            && let Some(format) = target.out_texture_view_format()
            && let Ok(mut ui_view) = ui_views.get_mut(ui_view.0)
        {
            ui_view.target_format = format;
        }
    }
}

pub fn ui_pass(
    world: &World,
    view: ViewQuery<(
        &UiCameraView,
        Option<TonemappingView>,
        Option<&ViewUpscalingPipeline>,
    )>,
    ui_view_query: Query<(&ExtractedView, &UiViewTarget)>,
    ui_view_target_query: Query<(&ViewTarget, &ExtractedCamera)>,
    transparent_render_phases: Res<ViewSortedRenderPhases<TransparentUi>>,
    joined: Res<JoinedViews>,
    mut tonemapper: Tonemapper,
    mut ctx: RenderContext,
) {
    let draws_tonemapping = joined.tonemapping.contains(&view.entity());
    let draws_into_output = joined.output.contains(&view.entity());
    let (ui_camera_view, tonemapping_view, upscaling_pipeline) = view.into_inner();
    let ui_view_entity = ui_camera_view.0;

    let Ok((extracted_view, ui_view_target)) = ui_view_query.get(ui_view_entity) else {
        return;
    };

    let Ok((target, camera)) = ui_view_target_query.get(ui_view_target.0) else {
        return;
    };

    let Some(transparent_phase) =
        transparent_render_phases.get(&extracted_view.retained_view_entity)
    else {
        return;
    };

    if transparent_phase.items.is_empty() {
        return;
    }

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    let empty_color = target.undrawn_clear_color();
    let needs_copy = draws_into_output && empty_color.is_none() && !target.needs_present();
    let first_draw = if draws_tonemapping {
        tonemapping_view.and_then(|view| tonemapper.prepare(ctx.render_device(), view))
    } else {
        upscaling_pipeline
            .filter(|_| needs_copy)
            .and_then(|pipeline| tonemapper.copy(ctx.render_device(), target, pipeline))
    };
    let color_attachment = match &first_draw {
        Some(draw) => Some(draw.color_attachment()),
        None if draws_into_output => target.out_texture_color_attachment(empty_color),
        None => Some(target.get_unsampled_color_attachment()),
    };

    let mut render_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("ui"),
        color_attachments: &[color_attachment],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let pass_span = diagnostics.pass_span(&mut render_pass, "ui");

    if let Some(draw) = &first_draw {
        render_pass.set_render_pipeline(draw.pipeline);
        render_pass.set_bind_group(0, &draw.bind_group, draw.dynamic_offsets());
        render_pass.draw(0..3, 0..1);
    }

    if let Some(viewport) = camera.viewport.as_ref() {
        render_pass.set_camera_viewport(viewport);
    }

    if let Err(err) = transparent_phase.render(&mut render_pass, world, ui_view_entity) {
        error!("Error encountered while rendering the ui phase {err:?}");
    }

    pass_span.end(&mut render_pass);
}

#[derive(Debug)]
pub struct TransparentUi {
    pub sort_key: FloatOrd,
    pub entity: (Entity, MainEntity),
    pub pipeline: CachedRenderPipelineId,
    pub draw_function: DrawFunctionId,
    pub batch_range: Range<u32>,
    pub extra_index: PhaseItemExtraIndex,
    pub indexed: bool,
}

impl PhaseItem for TransparentUi {
    #[inline]
    fn entity(&self) -> Entity {
        self.entity.0
    }

    fn main_entity(&self) -> MainEntity {
        self.entity.1
    }

    #[inline]
    fn draw_function(&self) -> DrawFunctionId {
        self.draw_function
    }

    #[inline]
    fn batch_range(&self) -> &Range<u32> {
        &self.batch_range
    }

    #[inline]
    fn batch_range_mut(&mut self) -> &mut Range<u32> {
        &mut self.batch_range
    }

    #[inline]
    fn extra_index(&self) -> PhaseItemExtraIndex {
        self.extra_index.clone()
    }

    #[inline]
    fn batch_range_and_extra_index_mut(&mut self) -> (&mut Range<u32>, &mut PhaseItemExtraIndex) {
        (&mut self.batch_range, &mut self.extra_index)
    }
}

impl SortedPhaseItem for TransparentUi {
    type SortKey = FloatOrd;

    #[inline]
    fn sort_key(&self) -> Self::SortKey {
        self.sort_key
    }

    #[inline]
    fn sort(items: &mut IndexMap<(Entity, MainEntity), TransparentUi, EntityHash>) {
        items.sort_by_key(|_, value| value.sort_key());
    }

    fn recalculate_sort_keys(
        _: &mut IndexMap<(Entity, MainEntity), Self, EntityHash>,
        _: &ExtractedView,
    ) {
        // Sort keys are precalculated for UI phase items.
    }

    #[inline]
    fn indexed(&self) -> bool {
        self.indexed
    }
}

impl CachedRenderPipelinePhaseItem for TransparentUi {
    #[inline]
    fn cached_pipeline(&self) -> CachedRenderPipelineId {
        self.pipeline
    }
}

pub type DrawUi = (
    SetItemPipeline,
    SetUiViewBindGroup<0>,
    SetUiTextureBindGroup<1>,
    DrawUiNode,
);

pub struct SetUiViewBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetUiViewBindGroup<I> {
    type Param = SRes<UiMeta>;
    type ViewQuery = Read<ViewUniformOffset>;
    type ItemQuery = ();

    fn render<'w>(
        _item: &P,
        view_uniform: &'w ViewUniformOffset,
        _entity: Option<()>,
        ui_meta: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(view_bind_group) = ui_meta.into_inner().view_bind_group.as_ref() else {
            return RenderCommandResult::Failure("view_bind_group not available");
        };
        pass.set_bind_group(I, view_bind_group, &[view_uniform.offset]);
        RenderCommandResult::Success
    }
}
pub struct SetUiTextureBindGroup<const I: usize>;
impl<P: PhaseItem, const I: usize> RenderCommand<P> for SetUiTextureBindGroup<I> {
    type Param = SRes<ImageNodeBindGroups>;
    type ViewQuery = ();
    type ItemQuery = Read<UiBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiBatch>,
        image_bind_groups: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let image_bind_groups = image_bind_groups.into_inner();
        let Some(batch) = batch else {
            return RenderCommandResult::Skip;
        };

        pass.set_bind_group(I, image_bind_groups.values.get(&batch.image).unwrap(), &[]);
        RenderCommandResult::Success
    }
}

pub struct DrawUiNode;
impl<P: PhaseItem> RenderCommand<P> for DrawUiNode {
    type Param = SRes<UiMeta>;
    type ViewQuery = ();
    type ItemQuery = Read<UiBatch>;

    #[inline]
    fn render<'w>(
        _item: &P,
        _view: (),
        batch: Option<&'w UiBatch>,
        ui_meta: SystemParamItem<'w, '_, Self::Param>,
        pass: &mut TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(batch) = batch else {
            return RenderCommandResult::Skip;
        };
        let ui_meta = ui_meta.into_inner();
        let Some(vertices) = ui_meta.vertices.buffer() else {
            return RenderCommandResult::Failure("missing vertices to draw ui");
        };
        let Some(indices) = ui_meta.indices.buffer() else {
            return RenderCommandResult::Failure("missing indices to draw ui");
        };

        // Store the vertices
        pass.set_vertex_buffer(0, vertices.slice(..));
        // Define how to "connect" the vertices
        pass.set_index_buffer(
            indices.slice(..),
            bevy_render::render_resource::IndexFormat::Uint32,
        );
        // Draw the vertices
        pass.draw_indexed(batch.range.clone(), 0, 0..1);
        RenderCommandResult::Success
    }
}
