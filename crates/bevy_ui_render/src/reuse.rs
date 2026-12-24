//! Whole-frame reuse of the last UI vertex/index build.
//!
//! `prepare_uinodes` normally clears and rewrites every vertex, index and batch
//! each frame. When no UI node changed, no image asset event arrived and the
//! sorted phase items are identical to the previous frame, we keep the last
//! buffer contents and only re-attach the batch ranges and [`UiBatch`]
//! components. Any doubt means a full rebuild.

use core::ops::Range;

use bevy_asset::AssetEvent;
use bevy_ecs::prelude::*;
use bevy_image::Image;
use bevy_math::FloatOrd;
use bevy_render::sync_world::MainEntity;
use bevy_render::view::RetainedViewEntity;

use crate::{ExtractedUiNodes, UiBatch};

/// The per-view state of the last successful build, enough to restore it on a
/// frame where nothing changed.
pub struct ViewBuild {
    pub view: RetainedViewEntity,
    /// Signature of the sorted phase items, in order.
    pub items: Vec<(Entity, MainEntity, FloatOrd, bool)>,
    /// `batch_range` for every phase item, in item order.
    pub ranges: Vec<Range<u32>>,
    /// The batches created for this view.
    pub batches: Vec<(Entity, UiBatch)>,
}

impl ViewBuild {
    pub(crate) fn same_items(
        &self,
        view: RetainedViewEntity,
        items: &[(Entity, MainEntity, FloatOrd, bool)],
    ) -> bool {
        self.view == view && self.items == items
    }
}

/// The last build, kept in the render world between frames.
pub struct LastUiBuild {
    pub views: Vec<ViewBuild>,
    /// True when the last build had to skip an item because its image was not
    /// in `gpu_images` yet; the next frame must rebuild in case it arrives.
    pub had_missing_images: bool,
}

impl LastUiBuild {
    /// True when the current sorted phase items are exactly the ones of the
    /// last build, view for view.
    fn still_fits(
        &self,
        candidate: &[(RetainedViewEntity, Vec<(Entity, MainEntity, FloatOrd, bool)>)],
    ) -> bool {
        for (saved, (view, items)) in self.views.iter().zip(candidate) {
            if !saved.same_items(*view, items) {
                return false;
            }
        }
        self.views.len() == candidate.len()
    }
}

/// Decides whether the last build can be reused. Any doubt means a rebuild.
pub(crate) fn should_reuse(
    extracted_uinodes: &ExtractedUiNodes,
    image_events: &[AssetEvent<Image>],
    last: Option<&LastUiBuild>,
    candidate: &[(RetainedViewEntity, Vec<(Entity, MainEntity, FloatOrd, bool)>)],
) -> bool {
    if !extracted_uinodes.changed.is_empty() {
        return false;
    }
    if image_events.iter().any(|event| {
            matches!(
                event,
                AssetEvent::Modified { .. } | AssetEvent::Removed { .. }
            )
        })
    {
        return false;
    }
    let Some(last) = last else {
        return false;
    };
    if last.had_missing_images {
        return false;
    }
    last.still_fits(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExtractedUiNodes;
    use bevy_asset::AssetId;
    use bevy_camera::visibility::InheritedVisibility;
    use bevy_color::Color;
    use bevy_extract::{ExtractSchedule, MainWorld};
    use bevy_math::Rect;
    use bevy_render::sync_world::MainEntityHashSet;
    use smallvec::smallvec;
    use bevy_ui::CalculatedClipRect;
    use bevy_ui::widget::ImageNode;
    use bevy_ui::{
        BackgroundColor, CalculatedClip, ComputedNode, ComputedStackIndex, ComputedUiTargetCamera,
        UiGlobalTransform,
    };

    // -- helpers ------------------------------------------------------------

    /// Runs `extract_uinode_changes` against a render world whose `MainWorld`
    /// is the given world, and returns the resulting `changed` set.
    fn extract_changed(
        main: &mut World,
        render: &mut World,
    ) -> MainEntityHashSet {
        render.init_resource::<MainWorld>();
        render.init_resource::<ExtractedUiNodes>();
        **render.resource_mut::<MainWorld>() = core::mem::take(main);
        let mut schedule = Schedule::new(ExtractSchedule);
        schedule.add_systems(crate::extract_uinode_changes);
        schedule.run(render);
        // Swap the main world back so later edits in the test land in it.
        *main = core::mem::take(&mut **render.resource_mut::<MainWorld>());
        let extracted = render.resource::<ExtractedUiNodes>();
        extracted.changed.clone()
    }

    fn spawn_node(world: &mut World, color: Option<BackgroundColor>) -> Entity {
        let mut entity = world.spawn((
            ComputedNode::default(),
            ComputedStackIndex::default(),
            UiGlobalTransform::default(),
            InheritedVisibility::default(),
            ComputedUiTargetCamera::default(),
        ));
        if let Some(color) = color {
            entity.insert(color);
        }
        entity.id()
    }

    fn reused_state(changed: MainEntityHashSet) -> ExtractedUiNodes {
        ExtractedUiNodes {
            changed,
            ..Default::default()
        }
    }

    /// A last build that matches `candidate` exactly: the state in which
    /// reuse is allowed.
    fn matching_build() -> (LastUiBuild, RetainedViewEntity, (Entity, MainEntity, FloatOrd, bool)) {
        let view = RetainedViewEntity::new(Entity::from_raw_u32(1).unwrap().into(), None, 0);
        let item = (
            Entity::from_raw_u32(2).unwrap(),
            MainEntity::from(Entity::from_raw_u32(3).unwrap()),
            FloatOrd(0.0),
            true,
        );
        let last = LastUiBuild {
            views: vec![ViewBuild {
                view,
                items: vec![item],
                ranges: vec![0..1],
                batches: vec![],
            }],
            had_missing_images: false,
        };
        (last, view, item)
    }

    // -- decision tests -----------------------------------------------------

    #[test]
    fn colour_change_triggers_rebuild() {
        let mut main = World::default();
        let render = &mut World::default();
        let entity = spawn_node(&mut main, Some(BackgroundColor(Color::WHITE)));
        main.insert_resource(crate::GlobalUiDebugOptions::default());
        // Warm-up: the debug options resource counts as changed on first read.
        let _ = extract_changed(&mut main, render);

        // Matching state, nothing changed: reused.
        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));

        let changed = {
            main.get_mut::<BackgroundColor>(entity)
                .unwrap()
                .0 = Color::BLACK;
            extract_changed(&mut main, render)
        };
        assert!(changed.contains(&MainEntity::from(entity)));
        assert!(!should_reuse(
            &reused_state(changed),
            &[],
            Some(&last),
            &candidate,
        ));
    }

    #[test]
    fn removed_node_triggers_rebuild() {
        let mut main = World::default();
        let render = &mut World::default();
        let entity = spawn_node(&mut main, Some(BackgroundColor(Color::WHITE)));
        main.insert_resource(crate::GlobalUiDebugOptions::default());
        let _ = extract_changed(&mut main, render);

        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));

        let changed = {
            // A removed node leaves the changed set through
            // `RemovedComponents<BackgroundColor>` in `UiNodeChangedFilter`.
            main.entity_mut(entity).remove::<BackgroundColor>();
            extract_changed(&mut main, render)
        };
        assert!(changed.contains(&MainEntity::from(entity)));
        assert!(!should_reuse(
            &reused_state(changed),
            &[],
            Some(&last),
            &candidate,
        ));
    }

    #[test]
    fn reordered_nodes_trigger_rebuild() {
        let mut main = World::default();
        let render = &mut World::default();
        let a = spawn_node(&mut main, None);
        let _b = spawn_node(&mut main, None);
        main.insert_resource(crate::GlobalUiDebugOptions::default());
        let _ = extract_changed(&mut main, render);

        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));

        // Moving a node in front of its sibling changes its stack index.
        let changed = {
            main.get_mut::<ComputedStackIndex>(a).unwrap().0 = 3;
            extract_changed(&mut main, render)
        };
        assert!(changed.contains(&MainEntity::from(a)));
        assert!(!should_reuse(
            &reused_state(changed),
            &[],
            Some(&last),
            &candidate,
        ));
    }

    #[test]
    fn swapped_image_triggers_rebuild() {
        let mut main = World::default();
        let render = &mut World::default();
        let entity = spawn_node(&mut main, Some(BackgroundColor(Color::WHITE)));
        main.insert_resource(crate::GlobalUiDebugOptions::default());
        let _ = extract_changed(&mut main, render);

        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));

        let handle: bevy_asset::Handle<Image> = bevy_asset::Handle::default();
        let changed = {
            main.entity_mut(entity).insert(ImageNode::new(handle));
            extract_changed(&mut main, render)
        };
        assert!(changed.contains(&MainEntity::from(entity)));
        assert!(!should_reuse(
            &reused_state(changed),
            &[],
            Some(&last),
            &candidate,
        ));
    }

    #[test]
    fn atlas_layout_change_triggers_rebuild() {
        // `mark_images_as_changed_as_their_assets_changed` marks the
        // `ImageNode` as changed when its `TextureAtlasLayout` asset (or the
        // image itself) changes, so a changed atlas reaches us here.
        let mut main = World::default();
        let render = &mut World::default();
        let entity = spawn_node(&mut main, Some(BackgroundColor(Color::WHITE)));
        main.entity_mut(entity)
            .insert(ImageNode::new(bevy_asset::Handle::default()));
        main.insert_resource(crate::GlobalUiDebugOptions::default());
        let _ = extract_changed(&mut main, render);

        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));

        let changed = {
            let swapped: bevy_asset::Handle<Image> = bevy_asset::Handle::default();
            main.entity_mut(entity).insert(ImageNode::new(swapped));
            extract_changed(&mut main, render)
        };
        assert!(changed.contains(&MainEntity::from(entity)));
        assert!(!should_reuse(
            &reused_state(changed),
            &[],
            Some(&last),
            &candidate,
        ));
    }

    #[test]
    fn clip_change_triggers_rebuild() {
        let mut main = World::default();
        let render = &mut World::default();
        let entity = spawn_node(&mut main, Some(BackgroundColor(Color::WHITE)));
        main.entity_mut(entity).insert(CalculatedClip::default());
        main.insert_resource(crate::GlobalUiDebugOptions::default());
        let _ = extract_changed(&mut main, render);

        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));

        let changed = {
            *main.get_mut::<CalculatedClip>(entity).unwrap() =
                CalculatedClip::Rects(smallvec![CalculatedClipRect {
                    rect: Rect::new(0.0, 0.0, 50.0, 50.0),
                    world_to_clip_local: bevy_math::Affine2::IDENTITY,
                }]);
            extract_changed(&mut main, render)
        };
        assert!(changed.contains(&MainEntity::from(entity)));
        assert!(!should_reuse(
            &reused_state(changed),
            &[],
            Some(&last),
            &candidate,
        ));
    }

    #[test]
    fn image_events_trigger_rebuild() {
        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        // Matching state, no events: reused.
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));
        for event in [
            AssetEvent::Modified {
                id: AssetId::default(),
            },
            AssetEvent::Removed {
                id: AssetId::default(),
            },
        ] {
            assert!(!should_reuse(
                &ExtractedUiNodes::default(),
                &[event],
                Some(&last),
                &candidate
            ));
        }
    }

    #[test]
    fn missing_images_force_a_rebuild_next_frame() {
        let (last, view, item) = matching_build();
        let candidate = vec![(view, vec![item])];
        assert!(should_reuse(&ExtractedUiNodes::default(), &[], Some(&last), &candidate));
        let broken = LastUiBuild {
            views: last.views,
            had_missing_images: true,
        };
        assert!(!should_reuse(&ExtractedUiNodes::default(), &[], Some(&broken), &candidate));
    }

    #[test]
    fn different_items_prevent_reuse() {
        let (last, view, _item) = matching_build();
        // Different order: no reuse.
        let other = vec![(
            Entity::from_raw_u32(4).unwrap(),
            MainEntity::from(Entity::from_raw_u32(5).unwrap()),
            FloatOrd(0.0),
            true,
        )];
        assert!(!last.still_fits(&[(view, other.clone())]));
        // Same items: reuse.
        let (_, view2, item2) = matching_build();
        assert!(last.still_fits(&[(view2, vec![item2])]));
    }

    #[test]
    fn nothing_changed_reuses_with_the_same_draw_ranges() {
        let (last, view, item) = matching_build();
        assert!(should_reuse(
            &ExtractedUiNodes::default(),
            &[],
            Some(&last),
            &[(view, vec![item])]
        ));
        // The saved range is what the reuse path re-attaches to the phase item.
        assert_eq!(last.views[0].ranges[0], 0..1);
    }
}
