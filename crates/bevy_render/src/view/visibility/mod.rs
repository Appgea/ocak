use core::any::TypeId;

use bevy_ecs::{
    change_detection::Tick,
    component::Component,
    entity::Entity,
    prelude::ReflectComponent,
    query::{Changed, Or, With},
    system::{
        lifetimeless::{Read, SQuery, SRes},
        Local, Query, SystemParam,
    },
};
#[cfg(feature = "trace")]
use bevy_log::info_span;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_reflect::{prelude::ReflectDefault, Reflect};
use bevy_utils::TypeIdHashMap;

use crate::{
    sync_world::{MainEntity, MainEntityHashMap, RenderEntity},
    view::RetainedViewEntity,
    Extract,
};

mod range;
use bevy_camera::visibility::{
    index::{apply_changes, ViewChanges, ViewKey},
    *,
};
pub use range::*;

/// Stores a list of all entities that are visible from a single view or
/// subview, as well as the change lists.
///
/// This component is only placed directly on camera entities. Lights instead
/// have a [`RenderShadowMapVisibleEntities`] component that contains one or
/// more [`RenderVisibleEntities`] components, one for each cascade or cubemap
/// side.
///
/// The [`crate::camera::extract_cameras`] and `extract_lights` systems create
/// this object, but they don't populate it. Instead, the
/// [`collect_visible_cpu_culled_entities`] and
/// `collect_gpu_culled_meshes` systems are responsible for
/// updating this component from the lists of entities in
/// [`RenderExtractedVisibleEntities`] and `RenderGpuCulledEntities`,
/// respectively.
#[derive(Clone, Component, Default, Debug)]
pub struct RenderVisibleEntities {
    /// Entities visible from this view or subview, sorted by
    /// [`VisibilityClass`].
    pub classes: TypeIdHashMap<RenderVisibleEntitiesClass>,

    /// Names the state of the lists of CPU-culled entities, or is zero. See
    /// [`ViewChanges::now`].
    ///
    /// If the main world still has the state that it gave to the render world,
    /// or the one that came right after it, then only the changes have to be
    /// extracted.
    pub state: u64,
}

/// Collection of entities visible from a single light.
///
/// This component contains one [`RenderVisibleEntities`] object per subview.
/// Directional lights have one subview per cascade, point lights have one
/// subview per cubemap face, and spot lights only have a single subview.
///
/// The `extract_lights` system creates this component, but it doesn't populate
/// it. Instead, the [`collect_visible_cpu_culled_entities`] and
/// `collect_gpu_culled_meshes` systems are responsible for
/// updating this component from the lists of entities in
/// [`RenderExtractedShadowMapVisibleEntities`] and `RenderGpuCulledEntities`,
/// respectively.
#[derive(Clone, Component, Default, Debug, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct RenderShadowMapVisibleEntities {
    /// A mapping from each subview (cascade or cubemap face) to the entities
    /// visible from it.
    #[reflect(ignore, clone)]
    pub subviews: HashMap<RetainedViewEntity, (Tick, RenderVisibleEntities)>,
}

/// Stores a list of all entities that are visible from a single view for a
/// single [`VisibilityClass`], as well as the change lists.
///
/// Note that all lists in this component are guaranteed to be sorted. Thus you
/// can test for the presence of an entity in these lists via binary search.
///
/// Note also that, for 3D meshes, the render-world [`Entity`] values will
/// always be [`Entity::PLACEHOLDER`]. The render-world entities are kept for
/// legacy systems that still need to process visibility of render-world
/// entities.
///
/// The [`collect_visible_cpu_culled_entities`] and `collect_gpu_culled_meshes`
/// systems populate this object from the corresponding
/// [`RenderExtractedVisibleEntitiesClass`] object and the
/// `RenderGpuCulledEntities` resource, respectively.
#[derive(Clone, Debug, Default, Reflect)]
#[reflect(Debug, Default, Clone)]
pub struct RenderVisibleEntitiesClass {
    /// A sorted list of all entities that don't have [`NoCpuCulling`]
    /// components and are visible from this view.
    #[reflect(ignore, clone)]
    pub entities_cpu_culling: Vec<(Entity, MainEntity)>,

    /// A table of all entities that have [`NoCpuCulling`] components and have
    /// [`bevy_camera::visibility::InheritedVisibility`] set to true.
    ///
    /// The `collect_gpu_culled_meshes` system keeps this up to date.
    pub entities_gpu_culling: MainEntityHashMap<Entity>,

    /// A sorted list of all entities that were invisible last frame (including
    /// ones that didn't exist at all last frame) and became visible this frame.
    pub added_entities: Vec<(Entity, MainEntity)>,

    /// A sorted list of all entities that were visible last frame and became
    /// invisible this frame, including those that were despawned this frame.
    pub removed_entities: Vec<(Entity, MainEntity)>,
}

/// The entities that the CPU has determined are visible from a single view or
/// subview.
///
/// This component is only placed directly on camera entities. Lights instead
/// have a [`RenderExtractedShadowMapVisibleEntities`] component that contains
/// one or more [`RenderExtractedVisibleEntities`] components, one for each
/// cascade or cubemap side.
///
/// Mesh entities with [`NoCpuCulling`] aren't present in this table. Instead,
/// `collect_gpu_culled_meshes` fetches them directly from the
/// `RenderGpuCulledEntities` list.
///
/// The [`crate::camera::extract_cameras`] and `extract_lights` systems populate
/// this object, and the [`collect_visible_cpu_culled_entities`] system reads it.
#[derive(Component, Clone, Default, Debug)]
pub struct RenderExtractedVisibleEntities {
    /// Entities that the CPU has determined to be visible from this view or
    /// subview, sorted by [`VisibilityClass`].
    pub classes: TypeIdHashMap<RenderExtractedVisibleEntitiesClass>,

    /// Whether [`Self::classes`] has only what changed since the last
    /// extraction, and not all entities.
    pub only_changes: bool,

    /// Names the state of the lists in the main world, or is zero. See
    /// [`RenderVisibleEntities::state`].
    pub state: u64,
}

/// The entities that the CPU has determined are visible from a single
/// shadow-casting light.
///
/// This component contains one [`RenderExtractedVisibleEntities`] object per
/// subview.  Directional lights have one subview per cascade, point lights have
/// one subview per cubemap face, and spot lights only have a single subview.
///
/// Mesh entities that have [`NoCpuCulling`] components aren't in this list.
/// Instead, `collect_gpu_culled_meshes` fetches them directly
/// from the `RenderGpuCulledEntities` table.
///
/// The `extract_lights` system populates this component, and the
/// [`collect_visible_cpu_culled_entities`] system reads it.
#[derive(Component, Default)]
pub struct RenderExtractedShadowMapVisibleEntities {
    /// A mapping from the subview to the list of entities that the CPU has
    /// determined are visible from it.
    pub subviews: HashMap<RetainedViewEntity, RenderExtractedVisibleEntities>,
}

/// The entities that the CPU has determined are visible from a single view or
/// subview, for a single [`VisibilityClass`].
///
/// Mesh entities that have [`NoCpuCulling`] components aren't in this list.
/// Instead, `collect_gpu_culled_meshes` fetches them directly
/// from the `RenderGpuCulledEntities` table in order to update the
/// [`RenderVisibleEntitiesClass`].
///
/// The [`crate::camera::extract_cameras`] and `extract_lights` systems populate
/// this object, and the [`collect_visible_cpu_culled_entities`] system reads it.
#[derive(Clone, Default, Debug)]
pub struct RenderExtractedVisibleEntitiesClass {
    /// A sorted list of entities that don't have [`NoCpuCulling`] components
    /// and are visible from this view or subview.
    ///
    /// If [`RenderExtractedVisibleEntities::only_changes`] is set, these are
    /// only the ones that became visible.
    pub entities: Vec<(Entity, MainEntity)>,

    /// A sorted list of entities that are no longer visible. This is only used
    /// if [`RenderExtractedVisibleEntities::only_changes`] is set.
    pub removed_entities: Vec<Entity>,
}

impl RenderExtractedVisibleEntities {
    /// Takes over the sorted lists of entities that a view of the main world
    /// sees.
    ///
    /// `known` is what the render world knows from the last frame. If `changes`
    /// tells how the lists became what they are, starting from there, then this
    /// doesn't have to walk through the lists.
    pub fn extract<'a>(
        &mut self,
        known: &RenderVisibleEntities,
        changes: Option<&ViewChanges>,
        lists: impl Iterator<Item = (TypeId, &'a [Entity])> + Clone,
        param: &VisibilityExtractionSystemParam,
    ) {
        self.state = changes.map_or(0, |changes| changes.now);

        // Find the changes that the render world doesn't know yet, if there is a
        // way from what it knows to the state of the main world.
        let news = changes.and_then(|changes| match known.state {
            0 => None,
            state if state == changes.now => Some(&[][..]),
            state if state == changes.before => Some(&changes.classes[..]),
            _ => None,
        });
        // An entity that stays visible can get another render entity. This is
        // rare, so take over everything then.
        let news = news.filter(|news| {
            let arrives = |class: TypeId, entity: &Entity| {
                let news = news.iter().find(|news| news.class == class);
                news.is_some_and(|news| news.came.binary_search(entity).is_ok())
            };
            !param.resynced.iter().enumerate().any(|(count, entity)| {
                count > 1000
                    || lists.clone().any(|(class, list)| {
                        list.binary_search(&entity).is_ok() && !arrives(class, &entity)
                    })
            })
        });
        self.only_changes = news.is_some();

        if let Some(news) = news {
            for class in self.classes.values_mut() {
                class.entities.clear();
                class.removed_entities.clear();
            }
            for news in news {
                let class = self.classes.entry(news.class).or_default();
                class.entities.extend(param.pairs(&news.came));
                class.removed_entities.extend(&news.gone);
            }
        } else {
            for (class, list) in lists {
                let class = self.classes.entry(class).or_default();
                class.entities.clear();
                class.entities.extend(param.pairs(list));
            }
        }
    }
}

impl RenderVisibleEntities {
    /// Returns the [`RenderVisibleEntitiesClass`] corresponding to the given
    /// [`VisibilityClass`].
    pub fn get<QF>(&self) -> Option<&RenderVisibleEntitiesClass>
    where
        QF: 'static,
    {
        self.classes.get(&TypeId::of::<QF>())
    }
}

impl RenderVisibleEntitiesClass {
    /// Clears out the lists of added and removed entities in preparation for a
    /// new frame.
    pub fn prepare_for_new_frame(&mut self) {
        self.added_entities.clear();
        self.removed_entities.clear();
    }

    /// Processes a list of visible entities for a new frame, computing the set
    /// of newly-added and newly-removed entities as it goes.
    ///
    /// This function only handles entities that are culled on CPU (i.e. don't
    /// have `NoCpuCulling` components). Entities that use only GPU culling are
    /// instead fetched from the main world and added to the
    /// `RenderGpuCulledEntities` table.
    pub fn update_cpu_culled_entities(
        &mut self,
        visible_mesh_entities_cpu_culling: &[(Entity, MainEntity)],
    ) {
        #[cfg(feature = "trace")]
        let _update_from = info_span!("update_from", name = "update_from").entered();

        // A newly active camera has no previous list. Every entity is new.
        if self.entities_cpu_culling.is_empty() {
            self.added_entities
                .extend_from_slice(visible_mesh_entities_cpu_culling);
        } else {
            self.diff_cpu_culled_entities(visible_mesh_entities_cpu_culling);
        }

        // Reuse the list across full extractions without retaining a large
        // scene's allocation after switching to a much smaller one.
        let visible = &mut self.entities_cpu_culling;
        let len = visible_mesh_entities_cpu_culling.len();
        if visible.capacity() < len || visible.capacity() > 2 * len {
            *visible = visible_mesh_entities_cpu_culling.to_vec();
        } else {
            visible.clear();
            visible.extend_from_slice(visible_mesh_entities_cpu_culling);
        }
    }

    fn diff_cpu_culled_entities(
        &mut self,
        visible_mesh_entities_cpu_culling: &[(Entity, MainEntity)],
    ) {
        // March over the old and new visible CPU culling entity lists in
        // lockstep, diffing as we go to determine the added and removed
        // entities. The lists must be sorted.
        let mut old_entity_cpu_culling_iter = self.entities_cpu_culling.iter().peekable();
        {
            #[cfg(feature = "trace")]
            let _old_entity_cpu_culling_span =
                info_span!("old_entity_cpu_culling", name = "old_entity_cpu_culling").entered();
            for (render_entity, visible_main_entity) in visible_mesh_entities_cpu_culling {
                // Mark entities as removed until we see the one we're looking at.
                while old_entity_cpu_culling_iter
                    .peek()
                    .is_some_and(|(_, main_entity)| *main_entity < *visible_main_entity)
                {
                    self.removed_entities
                        .push(*old_entity_cpu_culling_iter.next().unwrap());
                }

                // If the next entity in the old list isn't equal to the entity we
                // just marked visible, then our entity is newly visible this frame.
                if old_entity_cpu_culling_iter
                    .peek()
                    .is_some_and(|&&(_, main_entity)| main_entity == *visible_main_entity)
                {
                    old_entity_cpu_culling_iter.next();
                } else {
                    self.added_entities
                        .push((*render_entity, *visible_main_entity));
                }
            }
        }

        // Any entities that do CPU culling and that we didn't see yet are
        // removed, so drain them.
        {
            #[cfg(feature = "trace")]
            let _old_entity_cpu_culling_removal_span = info_span!(
                "old_entity_cpu_culling_removal",
                name = "old_entity_cpu_culling_removal"
            )
            .entered();
            self.removed_entities
                .extend(old_entity_cpu_culling_iter.copied());
        }
    }

    /// Does the same as [`Self::update_cpu_culled_entities`] if only the
    /// changes are known.
    ///
    /// Both lists must be sorted by the entity of the main world.
    pub fn change_cpu_culled_entities(
        &mut self,
        added_entities: &[(Entity, MainEntity)],
        removed_entities: &[Entity],
    ) {
        self.added_entities.extend_from_slice(added_entities);
        apply_changes(
            &mut self.entities_cpu_culling,
            added_entities,
            removed_entities,
            |(_, main_entity)| main_entity.id(),
            |pair| self.removed_entities.push(pair),
        );
    }

    /// Returns the list of newly-added entities.
    pub fn added_entities(&self) -> &[(Entity, MainEntity)] {
        &self.added_entities
    }

    /// Returns true if the given entity pair is known to be visible.
    ///
    /// This checks both the CPU culling visible entries table and the
    /// no-CPU-culling visible entries table.
    pub fn entity_pair_is_visible(&self, entity: Entity, main_entity: MainEntity) -> bool {
        self.entities_cpu_culling
            // We need to search by the same key used to sort the vec
            // in `collect_visible_cpu_culled_entities_for_subview()`
            .binary_search_by_key(&main_entity, |(_, main_entity)| *main_entity)
            .is_ok_and(|index| self.entities_cpu_culling[index].0 == entity)
            || self
                .entities_gpu_culling
                .get(&main_entity)
                .is_some_and(|that_entity| *that_entity == entity)
    }

    /// Iterates over all visible entities.
    ///
    /// This is an expensive operation, so try to avoid doing it unless
    /// necessary (e.g. the view key changed).
    pub fn iter_visible<'a>(&'a self) -> impl Iterator<Item = (&'a Entity, &'a MainEntity)> {
        self.entities_cpu_culling
            .iter()
            .map(|(entity, main_entity)| (entity, main_entity))
            .chain(
                self.entities_gpu_culling
                    .iter()
                    .map(|(main_entity, entity)| (entity, main_entity)),
            )
    }

    /// Sorts the [`Self::added_entities`] list.
    ///
    /// You must call this after pushing entities onto the list, as the
    /// `DirtySpecializations` iterator will binary search it.
    pub fn sort_added_entities(&mut self) {
        self.added_entities
            .sort_unstable_by_key(|(_, main_entity)| *main_entity);
    }
}

/// A system parameter that goes on any render-world system that needs to
/// extract entities into [`RenderVisibleEntities`].
#[derive(SystemParam)]
pub struct VisibilityExtractionSystemParam<'w, 's> {
    /// Maps entities in the main world to entities in the render world.
    pub mapper: Extract<'w, 's, SQuery<Read<RenderEntity>>>,

    /// The entities in the main world that got a render entity since the last
    /// frame.
    pub resynced: Extract<'w, 's, SQuery<Entity, Changed<RenderEntity>>>,

    /// Knows how the lists of visible entities changed.
    pub index: Extract<'w, 's, Option<SRes<VisibilityIndex>>>,
}

impl VisibilityExtractionSystemParam<'_, '_> {
    /// Returns the entities together with their render entities. Those without
    /// one get [`Entity::PLACEHOLDER`].
    pub fn pairs(&self, entities: &[Entity]) -> impl Iterator<Item = (Entity, MainEntity)> {
        entities.iter().map(|entity| {
            let render_entity = self.mapper.get(*entity);
            (
                render_entity.map_or(Entity::PLACEHOLDER, |entity| **entity),
                MainEntity::from(*entity),
            )
        })
    }

    /// Returns how the lists of a view changed the last time that they did, if
    /// this is known. `last_changed` is the change tick of the component that
    /// has the lists.
    pub fn changes(&self, view: ViewKey, last_changed: Tick) -> Option<&ViewChanges> {
        self.index.as_ref()?.changes(view, last_changed)
    }
}

/// The query, part of [`VisibilityExtractionSystemParam`], that searches for
/// entities with [`NoCpuCulling`] that might have changed visibility.
pub type VisibilityExtractionNoCpuCullingChangedQuery = SQuery<
    (Entity, Read<VisibilityClass>, Read<InheritedVisibility>),
    (
        Or<(Changed<NoCpuCulling>, Changed<InheritedVisibility>)>,
        With<NoCpuCulling>,
    ),
>;

/// Updates the [`RenderVisibleEntities`] and [`RenderShadowMapVisibleEntities`]
/// components with the contents of the [`RenderExtractedVisibleEntities`] and
/// the [`RenderExtractedShadowMapVisibleEntities`] components respectively.
///
/// This system only handles CPU-culled entities (i.e. those without
/// [`NoCpuCulling`] components). The `collect_gpu_culled_meshes` system in
/// `bevy_pbr` handles GPU-culled entities.
pub fn collect_visible_cpu_culled_entities(
    mut cameras: Query<(
        &mut RenderVisibleEntities,
        Option<&mut RenderExtractedVisibleEntities>,
    )>,
    mut lights: Query<(
        &mut RenderShadowMapVisibleEntities,
        Option<&mut RenderExtractedShadowMapVisibleEntities>,
    )>,
    mut visibility_classes: Local<HashSet<TypeId>>,
) {
    // Collect cameras.
    for (mut render_visible_entities, mut maybe_render_visible_entities_cpu_culling) in
        cameras.iter_mut()
    {
        let mut maybe_render_subview_visible_entities_cpu_culling =
            maybe_render_visible_entities_cpu_culling.as_deref_mut();
        collect_visible_cpu_culled_entities_for_subview(
            &mut render_visible_entities,
            &mut maybe_render_subview_visible_entities_cpu_culling,
            &mut visibility_classes,
        );
    }

    // Collect shadow maps.
    for (
        mut render_shadow_map_visible_entities,
        mut maybe_render_shadow_map_visible_entities_cpu_culling,
    ) in lights.iter_mut()
    {
        for (subview, (_, render_visible_entities)) in
            render_shadow_map_visible_entities.subviews.iter_mut()
        {
            let mut maybe_render_subview_visible_entities_cpu_culling =
                maybe_render_shadow_map_visible_entities_cpu_culling
                    .as_mut()
                    .and_then(|render_subview_visible_entities_cpu_culling| {
                        render_subview_visible_entities_cpu_culling
                            .subviews
                            .get_mut(subview)
                    });
            collect_visible_cpu_culled_entities_for_subview(
                render_visible_entities,
                &mut maybe_render_subview_visible_entities_cpu_culling,
                &mut visibility_classes,
            );
        }
    }
}

/// Updates the [`RenderVisibleEntities`] list for a single subview from the
/// applicable [`RenderExtractedVisibleEntities`].
///
/// This only handles CPU-culled entities. The corresponding function for
/// GPU-called entities is `collect_gpu_culled_meshes_for_subview` in
/// `bevy_pbr`.
fn collect_visible_cpu_culled_entities_for_subview(
    render_visible_entities: &mut RenderVisibleEntities,
    maybe_render_subview_visible_entities: &mut Option<&mut RenderExtractedVisibleEntities>,
    visibility_classes: &mut HashSet<TypeId>,
) {
    // Gather up all visibility classes. We need to make sure that the
    // `RenderVisibleEntities` has an entry for each one.
    visibility_classes.clear();
    visibility_classes.extend(render_visible_entities.classes.keys().copied());
    if let Some(ref mut render_subview_visible_entities) = *maybe_render_subview_visible_entities {
        visibility_classes.extend(render_subview_visible_entities.classes.keys().copied());
    }

    // If the extracted lists are the ones from the last time, then their
    // changes are already known.
    let up_to_date = maybe_render_subview_visible_entities
        .as_ref()
        .is_some_and(|extracted| {
            extracted.state != 0 && extracted.state == render_visible_entities.state
        });

    // Update the tables of each visibility class.
    for visibility_class in visibility_classes.iter() {
        let entities = render_visible_entities
            .classes
            .entry(*visibility_class)
            .or_default();

        entities.prepare_for_new_frame();

        if up_to_date {
            continue;
        }

        // Fetch the visibility class's entity table.
        let Some(ref mut render_subview_visible_entities) = *maybe_render_subview_visible_entities
        else {
            continue;
        };
        let Some(render_view_entities) = render_subview_visible_entities
            .classes
            .get_mut(visibility_class)
        else {
            continue;
        };

        if render_subview_visible_entities.only_changes {
            entities.change_cpu_culled_entities(
                &render_view_entities.entities,
                &render_view_entities.removed_entities,
            );
            continue;
        }

        // Make sure the entity list is sorted, as this is a requirement for
        // [`RenderVisibleEntitiesClass::update_from_cpu`].
        render_view_entities
            .entities
            .sort_unstable_by_key(|(_, main_entity)| *main_entity);

        entities.update_cpu_culled_entities(&render_view_entities.entities);
    }

    if let Some(extracted) = maybe_render_subview_visible_entities {
        render_visible_entities.state = extracted.state;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_visibility_rebuild_reuses_the_list_until_the_scene_shrinks() {
        let pairs = (1..=197)
            .map(|n| {
                (
                    Entity::from_bits(198 - n),
                    MainEntity::from(Entity::from_bits(n)),
                )
            })
            .collect::<Vec<_>>();
        let mut view = RenderVisibleEntitiesClass::default();
        view.update_cpu_culled_entities(&pairs);
        assert_eq!(view.added_entities, pairs);
        let allocation = view.entities_cpu_culling.as_ptr();

        view.prepare_for_new_frame();
        view.update_cpu_culled_entities(&pairs[1..]);
        assert_eq!(view.entities_cpu_culling.as_ptr(), allocation);
        assert_eq!(view.removed_entities, pairs[..1]);
        assert!(view.added_entities.is_empty());

        view.prepare_for_new_frame();
        view.update_cpu_culled_entities(&pairs[..2]);
        assert_eq!(view.entities_cpu_culling, pairs[..2]);
        assert_eq!(view.added_entities, pairs[..1]);
        assert_eq!(view.removed_entities, pairs[2..]);
        assert!(view.entities_cpu_culling.capacity() <= 4);

        view.prepare_for_new_frame();
        view.update_cpu_culled_entities(&[]);
        assert_eq!(view.removed_entities, pairs[..2]);
        assert_eq!(view.entities_cpu_culling.capacity(), 0);
    }

    #[test]
    fn cpu_visible_entity_pair_lookup_uses_main_entity_sort_order() {
        struct TestVisibilityClass;

        let main_a = MainEntity::from(Entity::from_bits(1));
        let main_b = MainEntity::from(Entity::from_bits(2));

        // We need the render entities to sort differently from the main entities
        let render_a = Entity::from_bits(2);
        let render_b = Entity::from_bits(1);

        let mut pairs = vec![(render_a, main_a), (render_b, main_b)];

        let mut extracted = RenderExtractedVisibleEntities {
            classes: TypeIdHashMap::from_iter([(
                TypeId::of::<TestVisibilityClass>(),
                RenderExtractedVisibleEntitiesClass {
                    entities: pairs.clone(),
                    removed_entities: Vec::new(),
                },
            )]),
            ..Default::default()
        };
        let mut render_visible_entities = RenderVisibleEntities::default();

        collect_visible_cpu_culled_entities_for_subview(
            &mut render_visible_entities,
            &mut Some(&mut extracted),
            &mut HashSet::default(),
        );

        let visible = render_visible_entities
            .get::<TestVisibilityClass>()
            .unwrap();

        // Sort the pairs by the full tuple and confirm that the sort for visible entities is
        // different
        pairs.sort();
        assert_ne!(visible.entities_cpu_culling, pairs);
        // Sort the pairs by only the main_entity to make sure the order is as expected
        pairs.sort_by_key(|(_, main_entity)| *main_entity);
        assert_eq!(visible.entities_cpu_culling, pairs);

        // Make sure the visibility lookup works
        for (entity, main_entity) in &pairs {
            assert!(
                visible.entity_pair_is_visible(*entity, *main_entity),
                "expected {entity:?}/{main_entity:?} to be visible"
            );
        }

        // Changes of the lists lead to the same as whole lists.
        let main = |n: u64| MainEntity::from(Entity::from_bits(n));
        extracted.classes.values_mut().next().unwrap().entities =
            [1, 3, 4, 7].map(|n| (Entity::PLACEHOLDER, main(n))).into();
        let mut views = [render_visible_entities.clone(), render_visible_entities];
        for (state, view) in (0..).zip(&mut views) {
            extracted.state = state;
            collect_visible_cpu_culled_entities_for_subview(
                view,
                &mut Some(&mut extracted),
                &mut HashSet::default(),
            );
        }
        for (only_changes, view) in [false, true].into_iter().zip(&mut views) {
            let class = extracted.classes.values_mut().next().unwrap();
            let new: &[u64] = if only_changes { &[2, 9] } else { &[1, 2, 4, 9] };
            class.entities = new.iter().map(|n| (main(8).id(), main(*n))).collect();
            class.removed_entities = vec![main(3).id(), main(7).id()];
            extracted.only_changes = only_changes;
            extracted.state = 2;
            // The second time, nothing is new.
            for changes in [2, 0] {
                collect_visible_cpu_culled_entities_for_subview(
                    view,
                    &mut Some(&mut extracted),
                    &mut HashSet::default(),
                );
                let found = view.get::<TestVisibilityClass>().unwrap();
                let mains = |pairs: &[(Entity, MainEntity)]| -> Vec<u64> {
                    pairs.iter().map(|(_, main)| main.id().to_bits()).collect()
                };
                assert_eq!(mains(&found.entities_cpu_culling), [1, 2, 4, 9]);
                assert_eq!(mains(&found.added_entities), [2, 9][..changes]);
                assert_eq!(mains(&found.removed_entities), [3, 7][..changes]);
            }
        }
    }
}
