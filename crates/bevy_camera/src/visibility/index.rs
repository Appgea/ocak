//! Finds what the views see without asking every entity in every frame.
//!
//! Most of a large scene stands still. The [`VisibilityIndex`] remembers where everything is, and keeps
//! neighbors together in groups of 64. A view asks a whole group first: if the group lies inside or outside
//! of the frustum with everything in it, no entity has to be tested. If neither the view nor anything in
//! the group changed, the answer of the last frame still holds. The answers are the same as if every
//! entity was tested on its own.
//!
//! Entities that move are kept in groups of their own, so that the groups of the still ones stay as they are.

use core::{
    any::TypeId,
    mem,
    sync::atomic::{AtomicU64, Ordering},
};
use std::collections::BTreeMap;

use bevy_ecs::{
    batching::BatchingStrategy,
    change_detection::Tick,
    component::{ComponentId, Components},
    entity_disabling::DefaultQueryFilters,
    lifecycle::{RemovedComponentEntity, RemovedComponentMessages},
    message::MessageCursor,
    prelude::*,
    query::ArchetypeFilter,
    system::SystemParam,
};
use bevy_math::Vec3A;
use bevy_mesh::Mesh3d;
use bevy_platform::cell::SyncUnsafeCell;
use bevy_shape::HalfSpace;
use bevy_tasks::ComputeTaskPool;
use bevy_transform::components::GlobalTransform;
use bevy_utils::{Parallel, TypeIdHashMap};
use smallvec::SmallVec;

use super::{
    CascadesVisibleEntities, InheritedVisibility, NoCpuCulling, NoFrustumCulling, RenderLayers,
    SetViewVisibility, ViewVisibility, VisibilityClass, VisibilityRange, VisibleEntities,
    VisibleEntityRanges, VisibleMeshEntities, DEFAULT_LAYERS,
};
use crate::primitives::{Aabb, CascadesFrusta, Frustum, FrustumCuller, Sphere, WorldObb};

/// How many entities a group has room for.
const ROOM: usize = 64;

/// A still group with fewer entities than this is given up, and its entities look for a new one.
const FEW: u32 = 16;

/// Entities that did not move for this many frames, or up to twice as many, count as still.
const REST: u64 = 16;

/// A view that nobody asks about is forgotten after this many frames.
const FORGET: u64 = 64;

/// How many groups one task looks at. Tests want to see tasks in small worlds too.
const GROUPS_PER_TASK: usize = if cfg!(test) { 4 } else { 512 };

/// From this many entities on, the search for changed ones is shared between threads.
const ROWS_PER_TASK: usize = if cfg!(test) { 300 } else { 16384 };

/// The number of a group times [`ROOM`], plus the place in the group.
type Slot = u32;

const NOWHERE: Slot = u32::MAX;

/// Says which of the 64 slots of a group have a property. Each is a bit mask in [`Head::flags`].
mod flag {
    /// The slot has an entity.
    pub const USED: usize = 0;
    /// The entity is visible by its `InheritedVisibility`.
    pub const SHOWN: usize = 1;
    /// The entity can be outside of the frustum of a camera.
    pub const BOUNDED: usize = 2;
    /// The entity can be outside of the frustum of a light. This takes an `Aabb`, a `Sphere` does not count.
    pub const BOXED: usize = 3;
    /// The entity casts shadows.
    pub const CASTS: usize = 4;
    /// The entity has a `VisibilityRange`.
    pub const RANGED: usize = 5;
    /// The entity has `RenderLayers`.
    pub const LAYERED: usize = 6;
    /// The entity is new or changed in this frame.
    pub const CHANGED: usize = 7;
    /// The entity moved since the last search for entities at rest.
    pub const RESTLESS: usize = 8;
    /// The entity is in the view of a camera.
    pub const SEEN_BY_CAMERA: usize = 9;
    /// The entity is in the view of a light.
    pub const SEEN_BY_LIGHT: usize = 10;
    pub const COUNT: usize = 11;
}

/// The part of a group that every view looks at.
#[derive(Clone, Copy, Default)]
struct Head {
    flags: [u64; flag::COUNT],
    /// Whether this is a group of still entities.
    still: bool,
    /// The box around all entities of a still group that can be outside of a frustum.
    center: Vec3A,
    half_extents: Vec3A,
}

/// The bounds of the entities of a group: x, y and z of the centers, then those of the three half axes
/// of the boxes, then the radii. A box has no radius, and a sphere has no axes.
#[repr(C, align(64))]
struct Bounds([[f32; ROOM]; LANES]);

const LANES: usize = 13;
const RADIUS: usize = 12;

/// The part of a group that is only read for entities that come into view or go out of view.
struct Members {
    entities: [Entity; ROOM],
    /// Numbers of sets in [`VisibilityIndex::class_sets`].
    class_sets: [u16; ROOM],
    /// Numbers of layers in [`VisibilityIndex::layers`].
    layers: [u32; ROOM],
}

impl Members {
    const EMPTY: Self = Self {
        entities: [Entity::PLACEHOLDER; ROOM],
        class_sets: [0; ROOM],
        layers: [0; ROOM],
    };
}

/// What a view sees, and what changed there since the last look.
struct View {
    key: ViewKey,
    question: Question,
    /// The entities in view, as a mask for each group.
    seen: Vec<u64>,
    /// The frame of the last look.
    frame: u64,
    /// Whether all groups have to be looked at.
    all: bool,
    /// Entities that were in view when they left the index.
    lost: Vec<(u16, Entity)>,
    /// What each task found.
    found: Vec<Found>,
    /// Whether the last look changed the lists.
    changed: bool,
    changes: ViewChanges,
    /// The name for the lists if they change.
    next_name: u64,
}

/// Entities that come into view and go out of view, with their sets of classes.
#[derive(Default)]
struct Found {
    came: Vec<(u16, Entity)>,
    gone: Vec<(u16, Entity)>,
}

/// Names a view: a camera, or a camera together with the cascade of a light.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ViewKey {
    /// The camera.
    pub camera: Entity,
    /// The light and the number of its cascade, if this is the view of a light.
    pub cascade: Option<(Entity, u32)>,
}

/// What a view wants to know.
#[derive(Clone, PartialEq, Debug)]
pub struct Question {
    culler: FrustumCuller,
    /// The planes that can cut off entities, one bit each. Without any, everything is inside.
    planes: u16,
    layers: RenderLayers,
    /// Whether only entities that cast shadows count.
    shadows: bool,
}

impl Question {
    /// Asks what a camera sees. The far plane cuts off nothing. If `cull` is `false`, no plane does.
    pub fn of_camera(frustum: &Frustum, layers: &RenderLayers, cull: bool) -> Self {
        Self {
            culler: if cull {
                frustum.culler(true, false)
            } else {
                FrustumCuller::EVERYTHING
            },
            planes: if cull { 0b01_1111 } else { 0 },
            layers: layers.clone(),
            shadows: false,
        }
    }

    /// Asks what throws shadows into a cascade. The near plane cuts off nothing, as such things can lie before it.
    pub fn of_cascade(frustum: &Frustum, layers: &RenderLayers) -> Self {
        Self {
            culler: frustum.culler(false, true),
            planes: 0b10_1111,
            layers: layers.clone(),
            shadows: true,
        }
    }

    /// Asks what throws shadows and is not wholly behind one of the given planes. There can be up to twelve.
    pub fn of_casters(planes: &[HalfSpace], layers: &RenderLayers) -> Self {
        assert!(planes.len() <= FrustumCuller::MOST_PLANES);
        Self {
            culler: FrustumCuller::new(planes.iter().map(HalfSpace::normal_d)),
            planes: (1 << planes.len()) - 1,
            layers: layers.clone(),
            shadows: true,
        }
    }
}

/// How the lists of a view changed the last time that they did.
#[derive(Default)]
pub struct ViewChanges {
    /// The name that the lists had before the change, see [`Self::now`].
    pub before: u64,
    /// The name of the lists as they are now. No other state of any list has the same name.
    pub now: u64,
    /// The changes of the list of each class. For a cascade there is only the first one.
    pub classes: Vec<ClassChanges>,
    /// The change tick of the component that has the lists, from when they were written.
    written: Option<Tick>,
}

/// The entities of a class that came into view or went out of view. Both lists are sorted, and no entity is in both.
#[derive(Clone, Debug)]
pub struct ClassChanges {
    /// The [`VisibilityClass`].
    pub class: TypeId,
    /// The entities that are new in the list.
    pub came: Vec<Entity>,
    /// The entities that are no longer in the list.
    pub gone: Vec<Entity>,
}

/// Remembers where everything is that can be in a view, and what each view sees.
///
/// [`check_visibility_cpu_culling`] brings it up to date. Entities with [`NoCpuCulling`] are not in it.
/// See the module docs for how it works.
///
/// [`check_visibility_cpu_culling`]: super::check_visibility_cpu_culling
#[derive(Resource, Default)]
pub struct VisibilityIndex {
    heads: Vec<Head>,
    bounds: Vec<SyncUnsafeCell<Bounds>>,
    members: Vec<Members>,
    /// The entities that moved in this frame. Many threads write to it.
    moved: Vec<AtomicU64>,
    /// The slot of each entity, by the index of the entity.
    slots: Vec<Slot>,
    /// How many entities are in the index.
    count: usize,
    /// Groups of moving entities that have free slots.
    open: Vec<u32>,
    /// Groups without entities.
    empty: Vec<u32>,
    /// All classes that occurred so far.
    classes: Vec<TypeId>,
    class_numbers: TypeIdHashMap<u16>,
    /// All sets of classes that occurred so far. The first one is empty.
    class_sets: Vec<ClassSet>,
    /// All layers that occurred so far. The first one is for entities without the component.
    layers: Vec<RenderLayers>,
    layer_numbers: BTreeMap<RenderLayers, u32>,
    views: Vec<View>,
    frame: u64,
    last_name: u64,
    /// The entities that came since the last call of [`Self::take_arrived`].
    arrived: Vec<Entity>,
    /// Memory for [`Self::mark_visible`].
    seen: Vec<u64>,
}

#[derive(Default)]
struct ClassSet {
    ids: SmallVec<[TypeId; 1]>,
    numbers: SmallVec<[u16; 4]>,
}

/// What the index wants to know about an entity.
type Facts = (
    &'static GlobalTransform,
    &'static InheritedVisibility,
    Option<&'static VisibilityClass>,
    Option<&'static RenderLayers>,
    Option<&'static Aabb>,
    Option<&'static Sphere>,
    Has<NoFrustumCulling>,
    Has<VisibilityRange>,
);

type FactsItem<'w> = (
    &'w GlobalTransform,
    &'w InheritedVisibility,
    Option<&'w VisibilityClass>,
    Option<&'w RenderLayers>,
    Option<&'w Aabb>,
    Option<&'w Sphere>,
    bool,
    bool,
);

type FactsChanged = Or<(
    Changed<GlobalTransform>,
    Changed<InheritedVisibility>,
    Changed<VisibilityClass>,
    Changed<RenderLayers>,
    Changed<Aabb>,
    Changed<Sphere>,
    Changed<NoFrustumCulling>,
    Changed<VisibilityRange>,
)>;

type Indexed = (With<ViewVisibility>, Without<NoCpuCulling>);

/// The entities of the world, as [`VisibilityIndex::update`] needs them.
#[derive(SystemParam)]
pub struct IndexedEntities<'w, 's> {
    all: Query<'w, 's, (Entity, Facts), Indexed>,
    changed: Query<'w, 's, (Entity, Facts), (Indexed, FactsChanged)>,
    visibility: ParamSet<
        'w,
        's,
        (
            Query<
                'w,
                's,
                (Entity, &'static ViewVisibility),
                (
                    Changed<ViewVisibility>,
                    Without<NoCpuCulling>,
                    With<GlobalTransform>,
                    With<InheritedVisibility>,
                ),
            >,
            Query<'w, 's, (Entity, &'static mut ViewVisibility), Without<NoCpuCulling>>,
        ),
    >,
    removed: &'w RemovedComponentMessages,
    components: &'w Components,
    filters: Option<Res<'w, DefaultQueryFilters>>,
    cursors: Local<'s, Vec<(ComponentId, MessageCursor<RemovedComponentEntity>)>>,
    unsure: Local<'s, Parallel<Vec<Entity>>>,
}

impl IndexedEntities<'_, '_> {
    /// Collects the entities that lost a component which matters to the index, or one that kept them out of it.
    /// Returns `false` if there were more of them than are remembered.
    fn read_removed(&mut self, entities: &mut Vec<Entity>) -> bool {
        let components = [
            self.components.component_id::<GlobalTransform>(),
            self.components.component_id::<InheritedVisibility>(),
            self.components.component_id::<ViewVisibility>(),
            self.components.component_id::<VisibilityClass>(),
            self.components.component_id::<RenderLayers>(),
            self.components.component_id::<Aabb>(),
            self.components.component_id::<Sphere>(),
            self.components.component_id::<NoFrustumCulling>(),
            self.components.component_id::<VisibilityRange>(),
            self.components.component_id::<NoCpuCulling>(),
        ];
        let disabling = self
            .filters
            .iter()
            .flat_map(|filters| filters.disabling_ids());
        let mut complete = true;
        for component in components.into_iter().flatten().chain(disabling) {
            let Some(messages) = self.removed.get(component) else {
                continue;
            };
            let known = self.cursors.iter().position(|(id, _)| *id == component);
            let cursor = known.unwrap_or_else(|| {
                self.cursors.push((component, MessageCursor::default()));
                self.cursors.len() - 1
            });
            let cursor = &mut self.cursors[cursor].1;
            complete &= cursor.missed_messages(messages) == 0;
            entities.extend(cursor.read(messages).cloned().map(Entity::from));
        }
        complete
    }

    /// The visibility of all entities that are not left to the GPU.
    pub fn visibility(
        &mut self,
    ) -> Query<'_, '_, (Entity, &'static mut ViewVisibility), Without<NoCpuCulling>> {
        self.visibility.p1()
    }
}

/// What a slot of the index keeps about an entity, apart from its classes and layers.
struct Entry {
    bounds: [f32; LANES],
    shown: bool,
    bounded: bool,
    boxed: bool,
    ranged: bool,
}

impl Entry {
    #[inline]
    fn new(facts: &FactsItem) -> Self {
        let &(transform, inherited_visibility, _, _, aabb, sphere, no_culling, ranged) = facts;
        let mut bounds = [0.0; LANES];
        let mut set = |lane: usize, value: Vec3A| {
            bounds[lane..lane + 3].copy_from_slice(&value.to_array());
        };
        match (aabb, sphere) {
            (Some(aabb), _) if !no_culling => {
                let obb = WorldObb::new(aabb, &transform.affine());
                set(0, obb.center);
                set(3, obb.half_axes.x_axis);
                set(6, obb.half_axes.y_axis);
                set(9, obb.half_axes.z_axis);
            }
            (None, Some(sphere)) if !no_culling => {
                set(0, sphere.center);
                bounds[RADIUS] = sphere.radius;
            }
            // Only to find neighbors.
            _ => set(0, transform.translation_vec3a()),
        }
        Self {
            bounds,
            shown: inherited_visibility.get(),
            bounded: !no_culling && (aabb.is_some() || sphere.is_some()),
            boxed: !no_culling && aabb.is_some(),
            ranged,
        }
    }

    #[inline]
    fn flags(&self) -> [(usize, bool); 4] {
        [
            (flag::SHOWN, self.shown),
            (flag::BOUNDED, self.bounded),
            (flag::BOXED, self.boxed),
            (flag::RANGED, self.ranged),
        ]
    }
}

/// The group, the place there, and the bit of that place in the masks of the group.
#[inline]
fn split(slot: Slot) -> (usize, usize, u64) {
    let place = slot as usize % ROOM;
    (slot as usize / ROOM, place, 1 << place)
}

/// The numbers of the bits that are set.
#[inline]
fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    core::iter::from_fn(move || {
        let bit = mask.trailing_zeros() as usize;
        (mask != 0).then(|| {
            mask &= mask - 1;
            bit
        })
    })
}

/// Reads the bounds as plain values.
fn read_bounds(bounds: &mut [SyncUnsafeCell<Bounds>]) -> &[Bounds] {
    // SAFETY: The cell has the same layout as its content. Nobody else has access because of the exclusive borrow,
    // and nobody can write as long as the result lives.
    #[expect(
        unsafe_code,
        reason = "There is no safe way to look into a slice of cells."
    )]
    unsafe {
        &*(core::ptr::from_mut(bounds) as *const [Bounds])
    }
}

impl VisibilityIndex {
    /// Brings the index up to date with everything that changed since the last call.
    pub fn update(&mut self, world: &mut IndexedEntities) {
        self.frame += 1;
        if self.layers.is_empty() {
            self.layers.push(DEFAULT_LAYERS.clone());
            self.class_sets.push(ClassSet::default());
        }
        for head in &mut self.heads {
            head.flags[flag::CHANGED] = 0;
        }

        let mut unsure = mem::take(&mut *world.unsure.borrow_local_mut());
        let complete = world.read_removed(&mut unsure);

        // Entities that moved are written to their slots right away. The others are looked at one by one after that.
        let follow = |(entity, facts): (Entity, FactsItem), unsure: &mut Vec<Entity>| {
            if !self.follow(entity, &facts) {
                unsure.push(entity);
            }
        };
        if self.count > ROWS_PER_TASK {
            world
                .changed
                .par_iter()
                .batching_strategy(BatchingStrategy::new().min_batch_size(ROWS_PER_TASK))
                .for_each_init(
                    || world.unsure.borrow_local_mut(),
                    |unsure, item| follow(item, unsure),
                );
            world.unsure.drain_into(&mut unsure);
        } else {
            world
                .changed
                .iter()
                .for_each(|item| follow(item, &mut unsure));
        }
        for (head, moved) in self.heads.iter_mut().zip(&mut self.moved) {
            let moved = mem::take(moved.get_mut());
            head.flags[flag::CHANGED] |= moved;
            head.flags[flag::RESTLESS] |= moved;
        }

        // If somebody else wrote to the visibility of an entity, it may not say any more that the views see it.
        world
            .visibility
            .p0()
            .iter()
            .for_each(|(entity, visibility)| {
                let kept = self.slot(entity).map(|slot| self.kept(slot));
                if kept != Some(visibility.0 & ViewVisibility::KEPT) {
                    unsure.push(entity);
                }
            });

        if !complete {
            unsure.extend(self.entities());
            unsure.extend(world.all.iter().map(|(entity, _)| entity));
        }
        self.look_up(&mut unsure, world);

        // An entity can also leave without a message, for example when it gets disabled. New ones are always
        // found above, so their number tells whether some are gone.
        if self.count != world.all.iter().len() {
            unsure.extend(
                self.entities()
                    .filter(|&entity| !world.all.contains(entity)),
            );
            self.look_up(&mut unsure, world);
        }
        debug_assert_eq!(self.count, world.all.iter().len());
        *world.unsure.borrow_local_mut() = unsure;

        if self.frame.is_multiple_of(REST) {
            self.settle();
        }
        if self.arrived.len() > 2 * self.count + 1024 {
            // Nobody takes them.
            self.arrived = self.entities().collect();
        }
    }

    /// Writes where an entity is to its slot. Returns `false` if this is not enough.
    #[inline]
    fn follow(&self, entity: Entity, facts: &FactsItem) -> bool {
        let Some(slot) = self.slot(entity) else {
            return false;
        };
        let (group, place, bit) = split(slot);
        let (head, members) = (&self.heads[group], &self.members[group]);
        let entry = Entry::new(facts);
        let classes = facts.2.map_or(&[][..], |classes| &classes[..]);
        let layers = members.layers[place];
        if entry
            .flags()
            .iter()
            .any(|&(flag, value)| (head.flags[flag] & bit != 0) != value)
            || self.class_sets[members.class_sets[place] as usize].ids[..] != *classes
            || facts.3.is_some() != (layers != 0)
            || facts
                .3
                .is_some_and(|new| *new != self.layers[layers as usize])
        {
            return false;
        }

        let bounds = self.bounds[group].get();
        let mut moved = false;
        for (lane, new) in entry.bounds.iter().enumerate() {
            // SAFETY: The pointer comes from a cell that is alive. Every entity has a slot of its own, and the query
            // behind this visits every entity once, so no other thread has to do with this value.
            #[expect(
                unsafe_code,
                reason = "Threads write to different slots of the same group."
            )]
            unsafe {
                let old = &raw mut (*bounds).0[lane][place];
                moved |= (*old).to_bits() != new.to_bits();
                if !head.still {
                    *old = *new;
                }
            }
        }
        if moved && !head.still {
            self.moved[group].fetch_or(bit, Ordering::Relaxed);
        }
        // An entity that starts to move has to leave a still group.
        !(moved && head.still)
    }

    /// Looks up the entities in the world and brings the index up to date with them.
    fn look_up(&mut self, entities: &mut Vec<Entity>, world: &mut IndexedEntities) {
        let mut visibility = world.visibility.p1();
        for entity in entities.drain(..) {
            if let Ok((_, facts)) = world.all.get(entity) {
                self.insert(entity, &facts);
            } else if let Some(slot) = self.slot(entity) {
                self.free(slot);
            }
            let kept = self.slot(entity).map_or(0, |slot| self.kept(slot));
            if let Ok((_, mut visibility)) = visibility.get_mut(entity) {
                let visibility = visibility.bypass_change_detection();
                visibility.0 = visibility.0 & !ViewVisibility::KEPT | kept;
            }
        }
    }

    /// The part of [`ViewVisibility`] that says which views of the index see the entity.
    fn kept(&self, slot: Slot) -> u8 {
        let (group, _, bit) = split(slot);
        let flags = &self.heads[group].flags;
        let mut kept = 0;
        if flags[flag::SEEN_BY_CAMERA] & bit != 0 {
            kept |= ViewVisibility::KEPT_BY_CAMERA;
        }
        if flags[flag::SEEN_BY_LIGHT] & bit != 0 {
            kept |= ViewVisibility::KEPT_BY_LIGHT;
        }
        kept
    }

    /// The slot of an entity, if the entity is in the index.
    #[inline]
    fn slot(&self, entity: Entity) -> Option<Slot> {
        let slot = *self.slots.get(entity.index_u32() as usize)?;
        let (group, place, _) = split(slot);
        (slot != NOWHERE && self.members[group].entities[place] == entity).then_some(slot)
    }

    /// All entities in the index.
    pub fn entities(&self) -> impl Iterator<Item = Entity> + '_ {
        let groups = self.heads.iter().zip(&self.members);
        groups.flat_map(|(head, members)| {
            bits(head.flags[flag::USED]).map(|place| members.entities[place])
        })
    }

    fn insert(&mut self, entity: Entity, facts: &FactsItem) {
        let entry = Entry::new(facts);
        let class_set = self.class_set(facts.2.map_or(&[], |classes| &classes[..]));
        let layers = facts.3.map_or(0, |layers| self.layers_number(layers));

        let slot = if let Some(slot) = self.slot(entity) {
            let (group, place, bit) = split(slot);
            if self.members[group].class_sets[place] != class_set {
                // It leaves the lists of the old classes. The views find it again for the new ones.
                self.lose(slot);
            }
            if self.read_slot(slot).map(f32::to_bits) == entry.bounds.map(f32::to_bits) {
                slot
            } else {
                self.heads[group].flags[flag::RESTLESS] |= bit;
                if self.heads[group].still {
                    self.unsettle(slot)
                } else {
                    slot
                }
            }
        } else {
            let index = entity.index_u32() as usize;
            if index >= self.slots.len() {
                self.slots.resize(index + 1, NOWHERE);
            }
            if self.slots[index] != NOWHERE {
                // This one is gone. It had the same index.
                self.free(self.slots[index]);
            }
            let slot = self.take_slot();
            self.slots[index] = slot;
            self.count += 1;
            self.arrived.push(entity);
            slot
        };

        let (group, place, bit) = split(slot);
        let flags = &mut self.heads[group].flags;
        flags[flag::CHANGED] |= bit;
        for (flag, value) in entry
            .flags()
            .into_iter()
            .chain([(flag::LAYERED, layers != 0)])
        {
            flags[flag] = flags[flag] & !bit | if value { bit } else { 0 };
        }
        let members = &mut self.members[group];
        members.entities[place] = entity;
        members.class_sets[place] = class_set;
        members.layers[place] = layers;
        self.write_slot(slot, entry.bounds);
    }

    fn read_slot(&mut self, slot: Slot) -> [f32; LANES] {
        let (group, place, _) = split(slot);
        self.bounds[group].get_mut().0.map(|lane| lane[place])
    }

    fn write_slot(&mut self, slot: Slot, bounds: [f32; LANES]) {
        let (group, place, _) = split(slot);
        for (lane, value) in self.bounds[group].get_mut().0.iter_mut().zip(bounds) {
            lane[place] = value;
        }
    }

    /// The number of a set of classes.
    fn class_set(&mut self, ids: &[TypeId]) -> u16 {
        if let Some(number) = self.class_sets.iter().position(|set| set.ids[..] == *ids) {
            return number as u16;
        }
        let numbers = ids.iter().map(|&id| {
            *self.class_numbers.entry(id).or_insert_with(|| {
                self.classes.push(id);
                self.classes.len() as u16 - 1
            })
        });
        let mut numbers: SmallVec<[u16; 4]> = numbers.collect();
        // An entity is in a list once, even if it has a class twice.
        numbers.sort_unstable();
        numbers.dedup();
        self.class_sets.push(ClassSet {
            ids: ids.into(),
            numbers,
        });
        self.class_sets.len() as u16 - 1
    }

    /// The number of the given layers. It is never zero.
    fn layers_number(&mut self, layers: &RenderLayers) -> u32 {
        if let Some(number) = self.layer_numbers.get(layers) {
            return *number;
        }
        let number = self.layers.len() as u32;
        self.layers.push(layers.clone());
        self.layer_numbers.insert(layers.clone(), number);
        number
    }

    /// Takes the entity in a slot out of the index.
    fn free(&mut self, slot: Slot) {
        self.lose(slot);
        let (group, place, _) = split(slot);
        let entity = self.members[group].entities[place];
        self.slots[entity.index_u32() as usize] = NOWHERE;
        self.count -= 1;
        self.clear_slot(slot);
    }

    fn clear_slot(&mut self, slot: Slot) {
        let (group, _, bit) = split(slot);
        let head = &mut self.heads[group];
        let was_full = head.flags[flag::USED] == !0;
        for flag in &mut head.flags {
            *flag &= !bit;
        }
        if head.still {
            if head.flags[flag::USED] == 0 {
                self.empty.push(group as u32);
            }
        } else if was_full {
            self.open.push(group as u32);
        }
    }

    /// Takes the entity in a slot out of all views.
    fn lose(&mut self, slot: Slot) {
        let (group, place, bit) = split(slot);
        let members = &self.members[group];
        for view in &mut self.views {
            if view.seen[group] & bit != 0 {
                view.seen[group] &= !bit;
                let class_set = members.class_sets[place];
                view.lost.push((class_set, members.entities[place]));
            }
        }
    }

    /// Finds a free slot in a group of moving entities.
    fn take_slot(&mut self) -> Slot {
        if self.open.is_empty() {
            let group = self.empty.pop().unwrap_or_else(|| self.add_group());
            self.heads[group as usize].still = false;
            self.open.push(group);
        }
        let group = self.open[self.open.len() - 1];
        let used = &mut self.heads[group as usize].flags[flag::USED];
        let place = (!*used).trailing_zeros();
        *used |= 1 << place;
        if *used == !0 {
            self.open.pop();
        }
        group * ROOM as u32 + place
    }

    fn add_group(&mut self) -> u32 {
        self.heads.push(Head::default());
        self.bounds
            .push(SyncUnsafeCell::new(Bounds([[0.0; ROOM]; LANES])));
        self.members.push(Members::EMPTY);
        self.moved.push(AtomicU64::new(0));
        for view in &mut self.views {
            view.seen.push(0);
        }
        self.heads.len() as u32 - 1
    }

    /// Moves an entity from a still group to one of moving entities.
    fn unsettle(&mut self, old: Slot) -> Slot {
        let new = self.take_slot();
        let ((old_group, old_place, old_bit), (group, place, bit)) = (split(old), split(new));
        for flag in 0..flag::COUNT {
            if self.heads[old_group].flags[flag] & old_bit != 0 {
                self.heads[group].flags[flag] |= bit;
            }
        }
        for view in &mut self.views {
            if view.seen[old_group] & old_bit != 0 {
                view.seen[old_group] &= !old_bit;
                view.seen[group] |= bit;
            }
        }
        let entity = self.members[old_group].entities[old_place];
        self.members[group].entities[place] = entity;
        self.members[group].class_sets[place] = self.members[old_group].class_sets[old_place];
        self.members[group].layers[place] = self.members[old_group].layers[old_place];
        self.slots[entity.index_u32() as usize] = new;
        let bounds = self.read_slot(old);
        self.write_slot(new, bounds);
        self.clear_slot(old);
        new
    }

    /// Puts entities that did not move for a while into groups with their neighbors.
    fn settle(&mut self) {
        if self.layers.len() > 1024 {
            self.forget_layers();
        }

        let mut resting = Vec::new();
        let mut moving = Vec::new();
        for (group, (head, bounds)) in self.heads.iter_mut().zip(&mut self.bounds).enumerate() {
            let restless = mem::take(&mut head.flags[flag::RESTLESS]);
            let used = head.flags[flag::USED];
            if used == 0 || head.still && used.count_ones() >= FEW {
                continue;
            }
            let lanes = &bounds.get_mut().0;
            for place in bits(used) {
                let slot = (group * ROOM + place) as Slot;
                if restless & (1 << place) == 0 && lanes.iter().all(|lane| lane[place].is_finite())
                {
                    let center = Vec3A::new(lanes[0][place], lanes[1][place], lanes[2][place]);
                    let size: f32 = lanes[3..].iter().map(|lane| lane[place].abs()).sum();
                    resting.push((center, size, slot));
                } else if !head.still {
                    moving.push(slot);
                }
            }
        }

        // Still groups have to be full. What is left over stays where it is until next time.
        let mut resting = sort_by_place(&resting);
        let left = resting.split_off(resting.len() / ROOM * ROOM);
        moving.extend(
            left.into_iter()
                .filter(|&slot| !self.heads[slot as usize / ROOM].still),
        );
        moving.sort_unstable();
        // A few full groups are faster to test than many with a few entities each.
        let mut moving_groups: Vec<_> = moving.iter().map(|slot| slot / ROOM as u32).collect();
        moving_groups.dedup();
        if moving.len().div_ceil(ROOM) * 4 > moving_groups.len() * 3 {
            moving.clear();
        }
        if !resting.is_empty() || !moving.is_empty() {
            let still = resting.chunks(ROOM).map(|slots| (slots, true));
            let moving = moving.chunks(ROOM).map(|slots| (slots, false));
            self.regroup(&still.chain(moving).collect::<Vec<_>>());
        }
    }

    /// Makes new groups of the entities in the given slots, and says which of them are still groups.
    fn regroup(&mut self, groups: &[(&[Slot], bool)]) {
        struct Group {
            head: Head,
            bounds: Bounds,
            members: Members,
        }

        let (heads, bounds) = (&self.heads, read_bounds(&mut self.bounds));
        let members = &self.members;
        let build = |&(slots, still): &(&[Slot], bool)| {
            let mut new = Group {
                head: Head {
                    still,
                    ..Default::default()
                },
                bounds: Bounds([[0.0; ROOM]; LANES]),
                members: Members::EMPTY,
            };
            for (place, &slot) in slots.iter().enumerate() {
                let (old_group, old_place, old_bit) = split(slot);
                for (new, old) in new.head.flags.iter_mut().zip(&heads[old_group].flags) {
                    *new |= u64::from(old & old_bit != 0) << place;
                }
                for (new, old) in new.bounds.0.iter_mut().zip(&bounds[old_group].0) {
                    new[place] = old[old_place];
                }
                let old = &members[old_group];
                new.members.entities[place] = old.entities[old_place];
                new.members.class_sets[place] = old.class_sets[old_place];
                new.members.layers[place] = old.layers[old_place];
            }
            (new.head.center, new.head.half_extents) =
                box_around(&new.bounds, new.head.flags[flag::BOUNDED]);
            new
        };
        let new: Vec<Group> = if groups.len() > 64 {
            let tasks = ComputeTaskPool::get().scope(|scope| {
                for groups in groups.chunks(32) {
                    scope.spawn(async move { groups.iter().map(build).collect::<Vec<_>>() });
                }
            });
            tasks.into_iter().flatten().collect()
        } else {
            groups.iter().map(build).collect()
        };
        let seen: Vec<Vec<u64>> = self
            .views
            .iter()
            .map(|view| {
                let group = |&(slots, _): &(&[Slot], bool)| {
                    slots.iter().enumerate().fold(0, |seen, (place, &slot)| {
                        let (old_group, _, old_bit) = split(slot);
                        seen | u64::from(view.seen[old_group] & old_bit != 0) << place
                    })
                };
                groups.iter().map(group).collect()
            })
            .collect();

        for &slot in groups.iter().flat_map(|(slots, _)| *slots) {
            let (old_group, _, old_bit) = split(slot);
            for flag in &mut self.heads[old_group].flags {
                *flag &= !old_bit;
            }
            for view in &mut self.views {
                view.seen[old_group] &= !old_bit;
            }
        }
        self.list_groups();
        for (number, new) in new.into_iter().enumerate() {
            let group = self.empty.pop().unwrap_or_else(|| self.add_group()) as usize;
            for place in bits(new.head.flags[flag::USED]) {
                let entity = new.members.entities[place];
                self.slots[entity.index_u32() as usize] = (group * ROOM + place) as Slot;
            }
            self.heads[group] = new.head;
            *self.bounds[group].get_mut() = new.bounds;
            self.members[group] = new.members;
            for (view, seen) in self.views.iter_mut().zip(&seen) {
                view.seen[group] = seen[number];
            }
        }
        self.list_groups();
    }

    /// Finds the groups that have free slots.
    fn list_groups(&mut self) {
        self.open.clear();
        self.empty.clear();
        for (group, head) in self.heads.iter().enumerate() {
            let used = head.flags[flag::USED];
            if used == 0 {
                self.empty.push(group as u32);
            } else if !head.still && used != !0 {
                self.open.push(group as u32);
            }
        }
    }

    /// Forgets layers that no entity has any more.
    fn forget_layers(&mut self) {
        let old = mem::take(&mut self.layers);
        self.layer_numbers.clear();
        self.layers.push(DEFAULT_LAYERS.clone());
        for group in 0..self.heads.len() {
            for place in bits(self.heads[group].flags[flag::LAYERED]) {
                let number = self.members[group].layers[place];
                self.members[group].layers[place] = self.layers_number(&old[number as usize]);
            }
        }
    }

    /// Returns the entities that are new since the last call. Some may be gone already.
    pub fn take_arrived(&mut self) -> Vec<Entity> {
        mem::take(&mut self.arrived)
    }

    /// Says whether an entity casts shadows. New entities don't.
    pub fn set_caster(&mut self, entity: Entity, casts: bool) {
        if let Some(slot) = self.slot(entity) {
            let (group, _, bit) = split(slot);
            let flags = &mut self.heads[group].flags;
            if (flags[flag::CASTS] & bit != 0) != casts {
                flags[flag::CASTS] ^= bit;
                flags[flag::CHANGED] |= bit;
            }
        }
    }

    /// Finds what the views see: either all cameras, or all cascades of all lights. Each of them has to be asked in
    /// every frame, after [`Self::update`]. Views without a question see nothing.
    pub fn ask(
        &mut self,
        shadows: bool,
        questions: impl IntoIterator<Item = (ViewKey, Question)>,
        ranges: Option<&VisibleEntityRanges>,
    ) {
        let frame = self.frame;
        for (key, question) in questions {
            debug_assert_eq!(question.shadows, shadows);
            let view = if let Some(view) = self.views.iter_mut().find(|view| view.key == key) {
                view.all = view.frame + 1 != frame || view.question != question;
                view.question = question;
                view
            } else {
                self.views.push(View {
                    key,
                    question,
                    seen: vec![0; self.heads.len()],
                    frame,
                    all: true,
                    lost: Vec::new(),
                    found: Vec::new(),
                    changed: false,
                    changes: ViewChanges::default(),
                    next_name: 0,
                });
                self.views.last_mut().unwrap()
            };
            view.frame = frame;
        }
        self.views
            .retain(|view| view.question.shadows != shadows || view.frame + FORGET > frame);

        let groups = Groups {
            heads: &self.heads,
            bounds: read_bounds(&mut self.bounds),
            members: &self.members,
            layers: &self.layers,
            ranges,
        };
        let asked = |view: &&mut View| view.question.shadows == shadows && view.frame == frame;

        // Entities of moving groups are tested one by one, so these groups take longer.
        let moving = groups.heads.iter().filter(|head| !head.still).count();
        let work = self.views.iter_mut().filter(asked).fold(0, |work, view| {
            let still = groups.heads.len() - moving;
            work + moving * 8 + if view.all { still } else { still / 8 }
        });
        if work > 2 * GROUPS_PER_TASK && groups.heads.len() > 1 {
            ComputeTaskPool::get().scope(|scope| {
                for view in self.views.iter_mut().filter(asked) {
                    let tasks = groups.heads.len().div_ceil(GROUPS_PER_TASK);
                    if view.found.len() < tasks {
                        view.found.resize_with(tasks, Found::default);
                    }
                    let (camera, question, all) = (view.key.camera, &view.question, view.all);
                    for ((task, seen), found) in view
                        .seen
                        .chunks_mut(GROUPS_PER_TASK)
                        .enumerate()
                        .zip(&mut view.found)
                    {
                        scope.spawn(async move {
                            groups.look(task * GROUPS_PER_TASK, camera, question, all, seen, found);
                        });
                    }
                }
            });
        } else {
            for view in self.views.iter_mut().filter(asked) {
                if view.found.is_empty() {
                    view.found.push(Found::default());
                }
                groups.look(
                    0,
                    view.key.camera,
                    &view.question,
                    view.all,
                    &mut view.seen,
                    &mut view.found[0],
                );
            }
        }

        let mut changes = 0;
        for view in self.views.iter_mut().filter(asked) {
            let found = view.found.iter();
            changes += view.lost.len() + found.map(|f| f.came.len() + f.gone.len()).sum::<usize>();
            self.last_name += 1;
            view.next_name = self.last_name;
        }
        let (classes, class_sets) = (&self.classes[..], &self.class_sets[..]);
        if changes > 4096 {
            ComputeTaskPool::get().scope(|scope| {
                for view in self.views.iter_mut().filter(asked) {
                    scope.spawn(async move { view.collect(classes, class_sets) });
                }
            });
        } else {
            for view in self.views.iter_mut().filter(asked) {
                view.collect(classes, class_sets);
            }
        }
    }

    /// Brings the lists of a camera up to date, after [`Self::ask`].
    pub fn write_camera(&mut self, camera: Entity, mut lists: Mut<VisibleEntities>) {
        let key = ViewKey::of_camera(camera);
        let Some(view) = self.views.iter_mut().find(|view| view.key == key) else {
            return;
        };
        if view.changes.written == Some(lists.last_changed()) {
            if !view.changed {
                return;
            }
            for changes in &view.changes.classes {
                if !changes.came.is_empty() || !changes.gone.is_empty() {
                    let list = lists.get_mut(changes.class);
                    apply_changes(list, &changes.came, &changes.gone, |entity| *entity, |_| ());
                }
            }
        } else {
            // The lists are new, or somebody else wrote to them.
            self.last_name += 1;
            view.changes.start(self.last_name);
            lists.clear_all();
            let classes = &self.classes;
            let mut new: Vec<_> = classes
                .iter()
                .map(|&class| mem::take(lists.get_mut(class)))
                .collect();
            for (members, seen) in self.members.iter().zip(&view.seen) {
                for place in bits(*seen) {
                    let class_set = &self.class_sets[members.class_sets[place] as usize];
                    for &class in &class_set.numbers {
                        new[class as usize].push(members.entities[place]);
                    }
                }
            }
            for (class, mut list) in classes.iter().zip(new) {
                list.sort_unstable();
                *lists.get_mut(*class) = list;
            }
        }
        view.changes.written = Some(lists.last_changed());
    }

    /// Brings the lists of a light up to date, after [`Self::ask`]. It has one for each of its cascades.
    pub fn write_cascades(
        &mut self,
        light: Entity,
        frusta: &CascadesFrusta,
        mut lists: Mut<CascadesVisibleEntities>,
    ) {
        let written = lists.last_changed();
        let same_cascades = lists.entities.len() == frusta.frusta.len()
            && frusta.frusta.iter().all(|(camera, frusta)| {
                let lists = lists.entities.get(camera);
                lists.is_some_and(|lists| lists.len() == frusta.len())
            });
        let frame = self.frame;
        let views = self.views.iter_mut().filter_map(|view| {
            let (of, cascade) = view.key.cascade?;
            (of == light && view.frame == frame).then_some((view, cascade as usize))
        });
        let mut views: Vec<_> = views.collect();
        let current = |view: &View| same_cascades && view.changes.written == Some(written);
        if same_cascades && views.iter().all(|(view, _)| current(view) && !view.changed) {
            return;
        }

        let entities = &mut lists.entities;
        entities.retain(|camera, _| frusta.frusta.contains_key(camera));
        for (camera, frusta) in &frusta.frusta {
            let lists = entities.entry(*camera).or_default();
            lists.resize_with(frusta.len(), VisibleMeshEntities::default);
        }
        for (view, cascade) in &mut views {
            let list = &mut entities.get_mut(&view.key.camera).unwrap()[*cascade];
            if !current(view) {
                self.last_name += 1;
                view.changes.start(self.last_name);
                list.entities.clear();
                for (members, seen) in self.members.iter().zip(&view.seen) {
                    list.entities
                        .extend(bits(*seen).map(|place| members.entities[place]));
                }
                list.entities.sort_unstable();
            } else if view.changed {
                let changes = &view.changes.classes[0];
                let list = &mut list.entities;
                apply_changes(list, &changes.came, &changes.gone, |entity| *entity, |_| ());
            }
            list.shrink();
        }
        let written = lists.last_changed();
        for (view, _) in views {
            view.changes.written = Some(written);
        }
    }

    /// Returns how the lists of a view changed, if they are still as the index wrote them.
    /// `last_changed` is the change tick of the component that has the lists.
    pub fn changes(&self, key: ViewKey, last_changed: Tick) -> Option<&ViewChanges> {
        let view = self.views.iter().find(|view| view.key == key)?;
        (view.changes.written == Some(last_changed)).then_some(&view.changes)
    }

    /// Makes the entities visible that the cameras see, or those that cast the shadows which the lights see.
    /// This comes after [`Self::ask`].
    pub fn mark_visible<F: ArchetypeFilter>(
        &mut self,
        shadows: bool,
        mut visibility: Query<(Entity, &mut ViewVisibility), F>,
    ) {
        let (flag, kept) = if shadows {
            (flag::SEEN_BY_LIGHT, ViewVisibility::KEPT_BY_LIGHT)
        } else {
            (flag::SEEN_BY_CAMERA, ViewVisibility::KEPT_BY_CAMERA)
        };
        let mut seen = mem::take(&mut self.seen);
        seen.clear();
        seen.resize(self.heads.len(), 0);
        for view in &self.views {
            if view.question.shadows == shadows && view.frame == self.frame {
                for (all, seen) in seen.iter_mut().zip(&view.seen) {
                    *all |= seen;
                }
            }
        }
        for ((head, members), &seen) in self.heads.iter_mut().zip(&self.members).zip(&seen) {
            let changed = mem::replace(&mut head.flags[flag], seen) ^ seen;
            for place in bits(changed) {
                let Ok((_, mut visibility)) = visibility.get_mut(members.entities[place]) else {
                    continue;
                };
                if seen & (1 << place) != 0 {
                    visibility.bypass_change_detection().0 |= kept;
                    visibility.set_visible();
                } else {
                    visibility.bypass_change_detection().0 &= !kept;
                }
            }
        }
        self.seen = seen;

        // Everything else that is kept stays visible. If it was not visible before, somebody interfered.
        step_visibility(
            visibility,
            |bits| bits & kept != 0 && bits & 0b11 == 0,
            |bits| bits | u8::from(bits & kept != 0),
        );
    }
}

/// Changes [`ViewVisibility`] of all entities in the query. Change detection only notices those for which `matters`
/// returns `true`.
pub(super) fn step_visibility<F: ArchetypeFilter>(
    mut query: Query<(Entity, &mut ViewVisibility), F>,
    matters: impl Fn(u8) -> bool,
    step: impl Fn(u8) -> u8,
) {
    let mut changed = Vec::new();
    // Loops over whole columns are so fast that this takes microseconds for a hundred thousand entities.
    if query.contiguous_iter().is_ok() {
        for (entities, mut column) in query.contiguous_iter_mut().unwrap() {
            let column = column.bypass_change_detection();
            for (entities, column) in entities.chunks(256).zip(column.chunks_mut(256)) {
                let any = |any: u8, value: &ViewVisibility| any | u8::from(matters(value.0));
                if column.iter().fold(0, any) != 0 {
                    let rows = entities.iter().zip(&*column);
                    changed.extend(rows.filter(|(_, value)| matters(value.0)).map(|(e, _)| *e));
                }
                for value in column {
                    value.0 = step(value.0);
                }
            }
        }
    } else {
        for (entity, mut value) in &mut query {
            let value = value.bypass_change_detection();
            if matters(value.0) {
                changed.push(entity);
            }
            value.0 = step(value.0);
        }
    }
    for entity in changed {
        if let Ok((_, mut value)) = query.get_mut(entity) {
            value.set_changed();
        }
    }
}

impl ViewKey {
    /// Names the view of a camera.
    pub fn of_camera(camera: Entity) -> Self {
        Self {
            camera,
            cascade: None,
        }
    }
}

impl ViewChanges {
    /// Forgets the past of the lists.
    fn start(&mut self, name: u64) {
        self.before = 0;
        self.now = name;
        for changes in &mut self.classes {
            changes.came.clear();
            changes.gone.clear();
        }
    }
}

impl View {
    /// Puts together what the tasks found.
    fn collect(&mut self, classes: &[TypeId], class_sets: &[ClassSet]) {
        let shadows = self.question.shadows;
        let lists = &mut self.changes.classes;
        let classes = if shadows {
            &[TypeId::of::<Mesh3d>()]
        } else {
            classes
        };
        for changes in &mut *lists {
            changes.came.clear();
            changes.gone.clear();
        }
        for &class in &classes[lists.len()..] {
            lists.push(ClassChanges {
                class,
                came: Vec::new(),
                gone: Vec::new(),
            });
        }

        let numbers = |class_set: u16| {
            if shadows {
                &[0][..]
            } else {
                &class_sets[class_set as usize].numbers[..]
            }
        };
        for found in &mut self.found {
            for (class_set, entity) in found.came.drain(..) {
                for &number in numbers(class_set) {
                    lists[number as usize].came.push(entity);
                }
            }
            for (class_set, entity) in found.gone.drain(..) {
                for &number in numbers(class_set) {
                    lists[number as usize].gone.push(entity);
                }
            }
        }
        for (class_set, entity) in self.lost.drain(..) {
            for &number in numbers(class_set) {
                lists[number as usize].gone.push(entity);
            }
        }

        self.changed = false;
        for changes in lists {
            changes.came.sort_unstable();
            changes.gone.sort_unstable();
            changes.leave_out_returned();
            self.changed |= !changes.came.is_empty() || !changes.gone.is_empty();
        }
        if self.changed {
            self.changes.before = self.changes.now;
            self.changes.now = self.next_name;
        }
    }
}

impl ClassChanges {
    /// Leaves out entities that went out of view and came back at once.
    fn leave_out_returned(&mut self) {
        let mut returned = Vec::new();
        let mut gone = self.gone.iter().peekable();
        for entity in &self.came {
            while gone.next_if(|gone| *gone < entity).is_some() {}
            if gone.next_if_eq(&entity).is_some() {
                returned.push(*entity);
            }
        }
        if !returned.is_empty() {
            self.came
                .retain(|entity| returned.binary_search(entity).is_err());
            self.gone
                .retain(|entity| returned.binary_search(entity).is_err());
        }
    }
}

/// Takes `gone` out of a sorted list and puts `came` into it. Both are sorted too. `key` returns the entity
/// by which the list is sorted. `taken` gets everything that was taken out.
pub fn apply_changes<T: Copy>(
    list: &mut Vec<T>,
    came: &[T],
    gone: &[Entity],
    key: impl Fn(&T) -> Entity,
    mut taken: impl FnMut(T),
) {
    // Neighbors in the small lists are not far from each other in the large one, so the search starts nearby.
    let find = |list: &[T], entity: Entity| {
        let mut step = 1;
        while step < list.len() && key(&list[step]) < entity {
            step *= 2;
        }
        let (from, to) = (step / 2, list.len().min(step + 1));
        from + list[from..to].partition_point(|item| key(item) < entity)
    };

    if !gone.is_empty() {
        let (mut from, mut to) = (0, 0);
        for &entity in gone {
            let end = from + find(&list[from..], entity);
            list.copy_within(from..end, to);
            to += end - from;
            from = end;
            if let Some(item) = list.get(end).filter(|item| key(item) == entity) {
                taken(*item);
                from += 1;
            }
        }
        list.copy_within(from.., to);
        list.truncate(list.len() - (from - to));
    }

    if !came.is_empty() {
        // From the end on, so that everything moves only once.
        let mut end = list.len();
        list.extend_from_slice(came);
        let mut to = list.len();
        for item in came.iter().rev() {
            let at = list[..end].partition_point(|other| key(other) < key(item));
            to -= end - at;
            list.copy_within(at..end, to);
            to -= 1;
            list[to] = *item;
            end = at;
        }
    }
}

/// The groups as the views look at them.
#[derive(Clone, Copy)]
struct Groups<'a> {
    heads: &'a [Head],
    bounds: &'a [Bounds],
    members: &'a [Members],
    layers: &'a [RenderLayers],
    ranges: Option<&'a VisibleEntityRanges>,
}

impl Groups<'_> {
    /// Finds what a view sees in the groups from `first` on, as many as `seen` has. If `all` is `false`, it only
    /// looks at what changed.
    fn look(
        &self,
        first: usize,
        camera: Entity,
        question: &Question,
        all: bool,
        seen: &mut [u64],
        found: &mut Found,
    ) {
        let default_layers = question.layers.intersects(DEFAULT_LAYERS);
        for (group, seen) in (first..).zip(seen) {
            let head = &self.heads[group];
            let flags = &head.flags;
            // The range depends on the camera and is not kept here.
            let asked = if all {
                !0
            } else {
                flags[flag::CHANGED] | flags[flag::RANGED]
            };
            if asked == 0 {
                continue;
            }
            let members = &self.members[group];
            let mut now = asked & flags[flag::SHOWN];
            if question.shadows {
                now &= flags[flag::CASTS];
            }
            if !default_layers {
                now &= flags[flag::LAYERED];
            }
            for place in bits(now & flags[flag::LAYERED]) {
                let layers = &self.layers[members.layers[place] as usize];
                if !question.layers.intersects(layers) {
                    now &= !(1 << place);
                }
            }
            let bounded = if question.shadows {
                now & flags[flag::BOXED]
            } else {
                now & flags[flag::BOUNDED]
            };
            if bounded != 0 && question.planes != 0 {
                let planes = if head.still {
                    question.culler.cuts(head.center, head.half_extents)
                } else {
                    Some(question.planes)
                };
                now &= !bounded
                    | match planes {
                        None => 0,
                        Some(0) => bounded,
                        Some(planes) => {
                            self.bounds[group].inside(bounded, &question.culler, planes)
                        }
                    };
            }
            if let Some(ranges) = self.ranges {
                for place in bits(now & flags[flag::RANGED]) {
                    if !ranges.entity_is_in_range_of_view(members.entities[place], camera) {
                        now &= !(1 << place);
                    }
                }
            }

            now |= *seen & !asked;
            let entity = |place: usize| (members.class_sets[place], members.entities[place]);
            found.came.extend(bits(now & !*seen).map(entity));
            found.gone.extend(bits(*seen & !now).map(entity));
            *seen = now;
        }
    }
}

impl Bounds {
    /// Finds which of the given members are not wholly behind one of the given planes. This has the same result as
    /// [`FrustumCuller::intersects_obb`] and [`FrustumCuller::intersects_sphere`] for each of them.
    fn inside(&self, members: u64, culler: &FrustumCuller, planes: u16) -> u64 {
        // Programs for x86 calculate with four numbers at a time, but nearly all processors know a way for eight.
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        if std::arch::is_x86_feature_detected!("avx2") {
            #[target_feature(enable = "avx2")]
            fn wide(bounds: &Bounds, members: u64, culler: &FrustumCuller, planes: u16) -> u64 {
                bounds.test(members, culler, planes)
            }
            // SAFETY: The processor has the feature.
            #[expect(
                unsafe_code,
                reason = "Only this call knows what the processor can do."
            )]
            return unsafe { wide(self, members, culler, planes) };
        }
        self.test(members, culler, planes)
    }

    #[inline(always)]
    fn test(&self, members: u64, culler: &FrustumCuller, planes: u16) -> u64 {
        let [cx, cy, cz, ax, ay, az, bx, by, bz, dx, dy, dz, radius] = &self.0;
        let mut inside = members;
        for plane in bits(planes.into()) {
            let [x, y, z, w] = culler.plane(plane);
            let mut outside = [0u32; ROOM];
            for n in 0..ROOM {
                let extent = (x * ax[n] + y * ay[n] + z * az[n]).abs()
                    + (x * bx[n] + y * by[n] + z * bz[n]).abs()
                    + (x * dx[n] + y * dy[n] + z * dz[n]).abs()
                    + radius[n];
                let distance = x * cx[n] + y * cy[n] + z * cz[n] + w;
                outside[n] = u32::from(distance + extent <= 0.0);
            }
            // The multiplication collects the lowest bits of eight bytes in the highest byte.
            for (byte, outside) in outside.chunks_exact(8).enumerate() {
                let outside: [u8; 8] = core::array::from_fn(|n| outside[n] as u8);
                let outside = u64::from_le_bytes(outside).wrapping_mul(0x0102_0408_1020_4080) >> 56;
                inside &= !(outside << (8 * byte));
            }
            if inside == 0 {
                break;
            }
        }
        inside
    }
}

/// The box around the given members of a group, as its center and half extents.
fn box_around(bounds: &Bounds, members: u64) -> (Vec3A, Vec3A) {
    if members == 0 {
        return (Vec3A::ZERO, Vec3A::ZERO);
    }
    let lanes = &bounds.0;
    let (mut min, mut max) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
    for place in bits(members) {
        let read = |lane: usize| {
            Vec3A::new(
                lanes[lane][place],
                lanes[lane + 1][place],
                lanes[lane + 2][place],
            )
        };
        let center = read(0);
        let radius = Vec3A::splat(lanes[RADIUS][place]);
        let half_extents = read(3).abs() + read(6).abs() + read(9).abs() + radius;
        min = min.min(center - half_extents);
        max = max.max(center + half_extents);
    }
    ((min + max) * 0.5, (max - min) * 0.5)
}

/// Sorts slots so that entities which are close to each other and of similar size stand together.
/// Takes the center and the size of each entity.
fn sort_by_place(entities: &[(Vec3A, f32, Slot)]) -> Vec<Slot> {
    /// Puts two zeros before each of the lower 16 bits.
    fn spread(value: u32) -> u64 {
        let mut value = u64::from(value & 0xffff);
        value = (value | value << 32) & 0x001f_0000_0000_ffff;
        value = (value | value << 16) & 0x001f_0000_ff00_00ff;
        value = (value | value << 8) & 0x100f_00f0_0f00_f00f;
        value = (value | value << 4) & 0x10c3_0c30_c30c_30c3;
        (value | value << 2) & 0x1249_2492_4924_9249
    }

    let (mut min, mut max) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
    for (center, ..) in entities {
        min = min.min(*center);
        max = max.max(*center);
    }
    let scale = 65535.0 / (max - min).max_element().max(f32::MIN_POSITIVE);
    let mut keys: Vec<(u64, Slot)> = entities
        .iter()
        .map(|&(center, size, slot)| {
            let cell = ((center - min) * scale).as_uvec3();
            // A group with one large entity has a large box, so each group is for sizes up to eight times as large.
            let size = (size.max(1e-6).log2() / 3.0).floor() as i32;
            let size = (size + 8).clamp(0, 15) as u64;
            let place = spread(cell.x) | spread(cell.y) << 1 | spread(cell.z) << 2;
            (size << 48 | place, slot)
        })
        .collect();
    keys.sort_unstable();
    keys.into_iter().map(|(_, slot)| slot).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use bevy_app::{App, PostUpdate, TaskPoolPlugin};
    use bevy_ecs::entity_disabling::Disabled;
    use bevy_math::{proj, Affine3A, Quat, Vec3};
    use bevy_transform::components::Transform;

    use super::*;
    use crate::{
        visibility::{Visibility, VisibilityPlugin, VisibilityRangePlugin, VisibilitySystems},
        Camera,
    };

    struct Random(u64);

    impl Random {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, end: usize) -> usize {
            (self.next() >> 20) as usize % end
        }

        fn one_in(&mut self, n: usize) -> bool {
            self.below(n) == 0
        }

        fn between(&mut self, from: f32, to: f32) -> f32 {
            from + (to - from) * (self.below(1 << 20) as f32 / (1 << 20) as f32)
        }

        fn point(&mut self, reach: f32) -> Vec3 {
            Vec3::new(
                self.between(-reach, reach),
                self.between(-reach, reach) * 0.2,
                self.between(-reach, reach),
            )
        }

        fn transform(&mut self) -> Transform {
            let axis = (self.point(1.0) + Vec3::splat(0.01)).normalize();
            Transform::from_translation(self.point(100.0))
                .with_rotation(Quat::from_axis_angle(axis, self.between(0.0, 6.0)))
                .with_scale(Vec3::new(
                    self.between(0.1, 3.0),
                    1.0,
                    self.between(-2.0, 2.0),
                ))
        }

        fn frustum(&mut self) -> Frustum {
            let eye =
                Transform::from_translation(self.point(80.0)).looking_at(self.point(80.0), Vec3::Y);
            let view = eye.to_matrix().inverse();
            let far = self.between(20.0, 200.0);
            let projection = if self.one_in(2) {
                proj::perspective_infinite_reverse(1.0, 1.5, 0.1)
            } else {
                proj::orthographic(-20.0, 30.0, -25.0, 15.0, far, 0.0)
            };
            Frustum(bevy_shape::ViewFrustum::from_clip_from_world(
                &(projection * view),
            ))
        }

        fn layers(&mut self) -> RenderLayers {
            [
                RenderLayers::default(),
                RenderLayers::none(),
                RenderLayers::layer(1),
                RenderLayers::from_layers(&[0, 2]),
                RenderLayers::layer(70 - 64),
                RenderLayers::default().with(70),
            ][self.below(6)]
            .clone()
        }

        fn classes(&mut self) -> VisibilityClass {
            let ids = [
                TypeId::of::<Mesh3d>(),
                TypeId::of::<u8>(),
                TypeId::of::<u16>(),
            ];
            let count = self.below(3);
            VisibilityClass((0..count).map(|_| ids[self.below(3)]).collect())
        }
    }

    #[derive(Component)]
    struct Caster;

    #[derive(Resource, Default)]
    struct Marked(Vec<Entity>);

    #[derive(Resource, Default)]
    struct Noticed(BTreeSet<Entity>);

    type Lists = BTreeMap<TypeId, BTreeSet<Entity>>;

    /// Asks every entity on its own, as it was done without the index.
    fn one_by_one(world: &mut World, camera: Entity) -> Lists {
        let ranges = world.remove_resource::<VisibleEntityRanges>().unwrap();
        let view = world.entity(camera);
        let culler = view.get::<Frustum>().unwrap().culler(true, false);
        let view_layers = view.get::<RenderLayers>().cloned().unwrap_or_default();
        let sees_all = view.contains::<NoCpuCulling>();
        let mut lists = Lists::new();
        let mut entities = world.query_filtered::<(Entity, Facts), Indexed>();
        for (entity, facts) in entities.iter(world) {
            let (transform, shown, classes, layers, aabb, sphere, no_culling, ranged) = facts;
            let inside = no_culling
                || sees_all
                || match (aabb, sphere) {
                    (Some(aabb), _) => {
                        culler.intersects_obb(&WorldObb::new(aabb, &transform.affine()))
                    }
                    (None, Some(sphere)) => culler.intersects_sphere(sphere),
                    _ => true,
                };
            if shown.get()
                && view_layers.intersects(layers.unwrap_or_default())
                && (!ranged || ranges.entity_is_in_range_of_view(entity, camera))
                && inside
            {
                lists.entry(TypeId::of::<()>()).or_default().insert(entity);
                for class in classes.iter().flat_map(|classes| classes.iter()) {
                    lists.entry(*class).or_default().insert(entity);
                }
            }
        }
        world.insert_resource(ranges);
        lists
    }

    fn casters_one_by_one(
        world: &mut World,
        camera: Entity,
        frustum: &Frustum,
        light_layers: &RenderLayers,
    ) -> Vec<Entity> {
        let ranges = world.remove_resource::<VisibleEntityRanges>().unwrap();
        let culler = frustum.culler(false, true);
        let mut entities = world.query_filtered::<(Entity, Facts), (Indexed, With<Caster>)>();
        let mut seen: Vec<_> = entities
            .iter(world)
            .filter(|(entity, facts)| {
                let &(transform, shown, _, layers, aabb, _, no_culling, ranged) = facts;
                shown.get()
                    && light_layers.intersects(layers.unwrap_or_default())
                    && (!ranged || ranges.entity_is_in_range_of_view(*entity, camera))
                    && (no_culling
                        || aabb.is_none_or(|aabb| {
                            culler.intersects_obb(&WorldObb::new(aabb, &transform.affine()))
                        }))
            })
            .map(|(entity, _)| entity)
            .collect();
        seen.sort();
        world.insert_resource(ranges);
        seen
    }

    fn look_from_lights(
        mut index: ResMut<VisibilityIndex>,
        mut lights: Query<(
            Entity,
            &CascadesFrusta,
            &mut CascadesVisibleEntities,
            Option<&RenderLayers>,
        )>,
        casters: Query<(), With<Caster>>,
        visibility: Query<(Entity, &mut ViewVisibility), Without<NoCpuCulling>>,
        ranges: Option<Res<VisibleEntityRanges>>,
    ) {
        for entity in index.entities().collect::<Vec<_>>() {
            index.set_caster(entity, casters.contains(entity));
        }
        let mut questions = Vec::new();
        for (light, frusta, _, layers) in &lights {
            for (&camera, frusta) in &frusta.frusta {
                for (number, frustum) in (0..).zip(frusta) {
                    let cascade = Some((light, number));
                    let question = Question::of_cascade(frustum, layers.unwrap_or_default());
                    questions.push((ViewKey { camera, cascade }, question));
                }
            }
        }
        index.ask(true, questions, ranges.as_deref());
        for (light, frusta, lists, _) in &mut lights {
            index.write_cascades(light, frusta, lists);
        }
        index.mark_visible(true, visibility);
    }

    /// Follows the changes of a list like the render world does.
    #[derive(Default)]
    struct Follower {
        name: u64,
        list: Vec<Entity>,
        steps: usize,
    }

    impl Follower {
        fn follow(&mut self, changes: Option<&ViewChanges>, class: TypeId, list: &[Entity]) {
            match changes {
                Some(changes) if changes.now == self.name => {}
                Some(changes) if changes.before == self.name && self.name != 0 => {
                    self.steps += 1;
                    for changes in changes.classes.iter().filter(|c| c.class == class) {
                        apply_changes(&mut self.list, &changes.came, &changes.gone, |e| *e, |_| ());
                    }
                }
                _ => self.list = list.to_vec(),
            }
            self.name = changes.map_or(0, |changes| changes.now);
            assert_eq!(self.list, list);
        }
    }

    /// Changes a world at random in all ways that matter here, and compares what the index finds with
    /// what the tests of single entities find.
    #[test]
    fn same_answers_as_one_by_one() {
        for seed in 1..=4 {
            compare(seed, 700, 120);
        }
        compare(5, 3000, 40);
        compare(6, 20, 200);
    }

    fn compare(seed: u64, count: usize, frames: usize) {
        let mut app = App::new();
        app.add_plugins((
            TaskPoolPlugin::default(),
            bevy_asset::AssetPlugin::default(),
            bevy_mesh::MeshPlugin,
            bevy_transform::TransformPlugin,
            VisibilityPlugin,
            VisibilityRangePlugin,
        ));
        app.init_resource::<Marked>().init_resource::<Noticed>();
        app.add_systems(
            PostUpdate,
            (
                (|mut query: Query<&mut ViewVisibility>, marked: Res<Marked>| {
                    let mut marked = query.iter_many_mut(&marked.0).matched();
                    while let Some(mut visibility) = marked.fetch_next() {
                        visibility.set_visible();
                    }
                })
                .in_set(VisibilitySystems::CheckVisibility),
                look_from_lights
                    .after(VisibilitySystems::CheckVisibility)
                    .before(VisibilitySystems::MarkNewlyHiddenEntitiesInvisible),
                (|query: Query<Entity, Changed<ViewVisibility>>, mut noticed: ResMut<Noticed>| {
                    noticed.0 = query.iter().collect();
                })
                .after(VisibilitySystems::MarkNewlyHiddenEntitiesInvisible),
            ),
        );

        let random = &mut Random(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let world = app.world_mut();
        let spawn = |world: &mut World, random: &mut Random| {
            let half = Vec3::new(random.between(0.1, 4.0), 1.0, random.between(0.1, 1.0));
            let mut entity = world.spawn((random.transform(), Visibility::Inherited));
            entity.insert(Aabb::from_min_max(-half, half));
            if !random.one_in(8) {
                entity.insert(VisibilityClass(
                    [TypeId::of::<Mesh3d>()].into_iter().collect(),
                ));
            }
            if !random.one_in(4) {
                entity.insert(Caster);
            }
            entity.id()
        };
        let mut entities: Vec<_> = (0..count).map(|_| spawn(world, random)).collect();
        let cameras: Vec<_> = (0..3)
            .map(|_| world.spawn((Camera::default(), random.frustum())).id())
            .collect();
        let lights: Vec<_> = (0..2)
            .map(|_| {
                world
                    .spawn((
                        CascadesFrusta::default(),
                        CascadesVisibleEntities::default(),
                    ))
                    .id()
            })
            .collect();

        let (mut was_visible, mut was_checked) = (BTreeSet::new(), BTreeSet::new());
        let mut last_lists: BTreeMap<Entity, Lists> = BTreeMap::new();
        let mut followers: Vec<Follower> = Vec::new();
        followers.resize_with(cameras.len(), Follower::default);
        for frame in 0..frames {
            let world = app.world_mut();
            let mut touched = BTreeSet::new();
            // Some frames are calm, so that entities come to rest.
            let changes = if frame % 50 < 34 {
                0
            } else {
                random.below(count / 4 + 8)
            };
            let movers = entities.len() / 10;
            for n in 0..movers {
                let place = random.transform();
                if let Ok(mut entity) = world.get_entity_mut(entities[n])
                    && let Some(mut transform) = entity.get_mut::<Transform>()
                {
                    *transform = place;
                }
            }
            for _ in 0..changes {
                let n = random.below(entities.len());
                let id = entities[n];
                let mut entity = world.entity_mut(id);
                match random.below(19) {
                    0..3 => _ = entity.insert(random.transform()),
                    3 => _ = entity.insert(Visibility::Hidden),
                    4 => _ = entity.insert(Visibility::Inherited),
                    5 => _ = entity.remove::<Aabb>(),
                    6 => _ = entity.insert(Aabb::from_min_max(Vec3::NEG_ONE, Vec3::ONE)),
                    7 => {
                        _ = entity.insert(Sphere {
                            center: random.point(100.0).into(),
                            radius: 2.0,
                        });
                    }
                    8 => _ = entity.remove::<Sphere>(),
                    9 => _ = entity.insert(NoFrustumCulling),
                    10 => _ = entity.remove::<(NoFrustumCulling, NoCpuCulling, RenderLayers)>(),
                    11 => _ = entity.insert(random.layers()),
                    12 => _ = entity.insert(random.classes()),
                    13 => {
                        let range = VisibilityRange::abrupt(random.between(0.0, 30.0), 90.0);
                        _ = entity.insert(range);
                    }
                    14 => _ = entity.remove::<(VisibilityRange, Caster)>(),
                    15 => _ = entity.insert((NoCpuCulling, Caster)),
                    16 => {
                        if random.one_in(2) {
                            entity.insert(Disabled);
                        } else {
                            entity.remove::<Disabled>();
                        }
                    }
                    17 => {
                        touched.insert(id);
                        entity.insert(ViewVisibility::HIDDEN);
                    }
                    _ => {
                        entity.despawn();
                        entities[n] = spawn(world, random);
                    }
                }
            }
            if changes > 0 {
                let id = cameras[random.below(cameras.len())];
                let mut camera = world.entity_mut(id);
                match random.below(6) {
                    0 => camera.get_mut::<Camera>().unwrap().is_active = random.one_in(3),
                    1 => camera.get_mut::<Camera>().unwrap().is_active = true,
                    2 => _ = camera.insert(random.layers()),
                    3 => _ = camera.remove::<(RenderLayers, NoCpuCulling)>(),
                    4 => {
                        camera.get_mut::<VisibleEntities>().unwrap().clear_all();
                        last_lists.remove(&id);
                    }
                    _ => _ = camera.insert(NoCpuCulling),
                }
                if random.one_in(2) {
                    camera.remove::<RenderLayers>();
                }
            }
            for &camera in &cameras {
                if random.one_in(3) {
                    world.entity_mut(camera).insert(random.frustum());
                }
            }
            for &light in &lights {
                if random.one_in(4) {
                    let mut frusta = CascadesFrusta::default();
                    for &camera in &cameras[random.below(3)..] {
                        let count = 1 + random.below(3);
                        let of_camera = (0..count).map(|_| random.frustum()).collect();
                        frusta.frusta.insert(camera, of_camera);
                    }
                    world.entity_mut(light).insert(frusta);
                }
            }
            let marked = (0..random.below(9)).map(|_| entities[random.below(entities.len())]);
            world.resource_mut::<Marked>().0 = marked.collect();

            app.update();

            let world = app.world_mut();
            let mut visible: BTreeSet<Entity> = world
                .resource::<Marked>()
                .0
                .iter()
                .copied()
                .filter(|&entity| !world.entity(entity).contains::<Disabled>())
                .collect();
            for (&camera, follower) in cameras.iter().zip(&mut followers) {
                if world.get::<Camera>(camera).unwrap().is_active {
                    let mut lists = one_by_one(world, camera);
                    visible.extend(lists.remove(&TypeId::of::<()>()).unwrap_or_default());
                    last_lists.insert(camera, lists);
                }
                let lists = world.entity(camera).get_ref::<VisibleEntities>().unwrap();
                for (class, found) in &lists.entities {
                    let expected = last_lists.get(&camera).and_then(|lists| lists.get(class));
                    let expected: Vec<_> = expected.into_iter().flatten().copied().collect();
                    assert_eq!(*found, expected, "camera {camera}, frame {frame}");
                }
                let index = world.resource::<VisibilityIndex>();
                let changes = index.changes(ViewKey::of_camera(camera), lists.last_changed());
                let class = TypeId::of::<Mesh3d>();
                follower.follow(changes, class, lists.get(class));
            }
            for &light in &lights {
                let frusta = world.get::<CascadesFrusta>(light).unwrap().clone();
                let layers = RenderLayers::default();
                for (camera, frusta) in &frusta.frusta {
                    for (number, frustum) in frusta.iter().enumerate() {
                        let expected = casters_one_by_one(world, *camera, frustum, &layers);
                        let lists = world.get::<CascadesVisibleEntities>(light).unwrap();
                        assert_eq!(lists.entities[camera].len(), frusta.len());
                        assert_eq!(lists.entities[camera][number].entities, expected);
                        visible.extend(expected);
                    }
                }
            }

            let mut query =
                world.query_filtered::<(Entity, &ViewVisibility), Without<NoCpuCulling>>();
            let now: BTreeSet<_> = query
                .iter(world)
                .filter(|(_, visibility)| visibility.get())
                .map(|(entity, _)| entity)
                .collect();
            visible.retain(|&entity| !world.entity(entity).contains::<NoCpuCulling>());
            assert_eq!(now, visible, "frame {frame}");
            let noticed = &world.resource::<Noticed>().0;
            let checked: BTreeSet<_> = query.iter(world).map(|(entity, _)| entity).collect();
            // Entities that were left out in the last frame can still have an old value.
            for entity in checked.intersection(&was_checked) {
                if was_visible.contains(entity) && !touched.contains(entity) {
                    assert_eq!(noticed.contains(entity), !now.contains(entity));
                }
                if !was_visible.contains(entity) && now.contains(entity) {
                    assert!(noticed.contains(entity));
                }
            }
            (was_visible, was_checked) = (now, checked);
        }
        if count > 100 {
            let index = app.world().resource::<VisibilityIndex>();
            assert!(index.heads.iter().any(|head| head.still));
            assert!(followers.iter().any(|follower| follower.steps > 0));
        }
    }

    #[test]
    fn small_lists_change_a_sorted_one() {
        let random = &mut Random(99);
        let entity = |n: usize| Entity::from_raw_u32(n as u32).unwrap();
        for _ in 0..500 {
            let count = random.below(60);
            let all = 1 + random.below(120);
            let list: BTreeSet<_> = (0..count).map(|_| entity(random.below(all))).collect();
            let others: BTreeSet<_> = (0..random.below(50))
                .map(|_| entity(random.below(all)))
                .collect();
            let gone: Vec<_> = others.intersection(&list).copied().collect();
            let came: Vec<_> = others.difference(&list).copied().collect();
            let mut found: Vec<_> = list.iter().copied().collect();
            let mut taken = Vec::new();
            apply_changes(&mut found, &came, &gone, |e| *e, |e| taken.push(e));
            assert_eq!(taken, gone);
            let expected: Vec<_> = list.symmetric_difference(&others).copied().collect();
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn groups_never_hide_what_single_tests_see() {
        let random = &mut Random(7);
        for _ in 0..3000 {
            let frustum = random.frustum();
            // A view has up to six planes, a view of shadow casters up to twelve.
            let (culler, planes) = if random.one_in(2) {
                let (near, far) = (random.one_in(2), random.one_in(2));
                (frustum.culler(near, far), 0b11_1111)
            } else {
                let mut planes = frustum.half_spaces.to_vec();
                planes.extend(random.frustum().half_spaces);
                planes.truncate(random.below(13));
                let question = Question::of_casters(&planes, &RenderLayers::default());
                (question.culler, question.planes)
            };
            let mut bounds = Bounds([[0.0; ROOM]; LANES]);
            let area = random.point(100.0);
            let mut single = 0;
            for place in 0..ROOM {
                let mut transform = random.transform();
                transform.translation = area + random.point(20.0);
                let transform = transform.compute_affine();
                let half = Vec3::new(random.between(0.1, 4.0), 1.0, random.between(0.1, 1.0));
                let obb =
                    WorldObb::new(&Aabb::from_min_max(-half, half), &Affine3A::from(transform));
                let axes = [
                    obb.half_axes.x_axis,
                    obb.half_axes.y_axis,
                    obb.half_axes.z_axis,
                ];
                for (n, vector) in [obb.center].into_iter().chain(axes).enumerate() {
                    for (lane, value) in vector.to_array().into_iter().enumerate() {
                        bounds.0[3 * n + lane][place] = value;
                    }
                }
                single |= u64::from(culler.intersects_obb(&obb)) << place;
            }
            assert_eq!(bounds.inside(!0, &culler, planes), single);
            assert_eq!(bounds.test(0xff0f, &culler, planes), single & 0xff0f);
            let (center, half_extents) = box_around(&bounds, !0);
            match culler.cuts(center, half_extents) {
                None => assert_eq!(single, 0),
                Some(0) => assert_eq!(single, !0),
                Some(planes) => assert_eq!(bounds.inside(!0, &culler, planes), single),
            }
        }
    }
}
