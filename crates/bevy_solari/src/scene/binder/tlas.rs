use super::{
    bind_group::BindGroupCacheState, instances::InstanceState, tlas_build, BlasManager,
    RaytracingSceneBindings,
};
use bevy_asset::load_embedded_asset;
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
    world::{FromWorld, World},
};
use bevy_render::{
    diagnostic::RecordDiagnostics,
    render_resource::{
        binding_types::{storage_buffer_read_only_sized, storage_buffer_sized},
        AccelerationStructureFlags, AccelerationStructureUpdateMode, BindGroup, BindGroupEntries,
        BindGroupLayoutDescriptor, BindGroupLayoutEntries, Buffer, BufferDescriptor, BufferId,
        BufferUsages, CachedComputePipelineId, CommandEncoderDescriptor, ComputePassDescriptor,
        ComputePipelineDescriptor, CreateTlasDescriptor, PipelineCache, ShaderStages, Tlas,
        TlasInstance,
    },
    renderer::{RenderContext, RenderDevice},
};
use bevy_utils::{default, once};
use tracing::{info_span, warn};
use wgpu::{BufferTransition, BufferUses};

/// Compute pipeline that writes per-slot transforms and BLAS addresses into TLAS descriptors.
#[derive(Resource)]
pub struct TlasInstanceSetupPipeline {
    pub layout: BindGroupLayoutDescriptor,
    pub id: Option<CachedComputePipelineId>,
}

impl FromWorld for TlasInstanceSetupPipeline {
    fn from_world(world: &mut World) -> Self {
        let layout = BindGroupLayoutDescriptor::new(
            "tlas_instance_setup_bind_group_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_read_only_sized(false, None),
                    storage_buffer_sized(false, None),
                ),
            ),
        );

        if tlas_build::resolve(world.resource::<RenderDevice>()).is_none() {
            return Self { layout, id: None };
        }

        let shader = load_embedded_asset!(world, "setup_tlas_instances.wesl");
        let id =
            world
                .resource::<PipelineCache>()
                .queue_compute_pipeline(ComputePipelineDescriptor {
                    label: Some("tlas_instance_setup_pipeline".into()),
                    layout: vec![layout.clone()],
                    shader,
                    entry_point: Some("setup_tlas_instances".into()),
                    ..default()
                });

        Self {
            layout,
            id: Some(id),
        }
    }
}

/// Smallest TLAS instance capacity handed out, and the floor [`tlas_capacity_for`] grows from.
const TLAS_MIN_CAPACITY: u32 = 128;

/// Width of a TLAS instance's custom data in both Vulkan (`instanceCustomIndex`) and DXR
/// (`InstanceID`). `setup_tlas_instances.wgsl` writes instance slots into that field, so they have
/// to fit.
const TLAS_CUSTOM_DATA_BITS: u32 = 24;

/// Instance capacity to allocate to hold `instance_count` slots.
///
/// Grows geometrically rather than by a fixed step, so reallocations over a scene's lifetime are
/// logarithmic in its size. Being a pure function of the count keeps the descriptor buffer and both
/// TLASes on the same capacity curve without having to coordinate their previous sizes.
fn tlas_capacity_for(instance_count: u32) -> u32 {
    let mut capacity = TLAS_MIN_CAPACITY;
    while capacity < instance_count {
        capacity = capacity.saturating_add(capacity.div_ceil(2));
    }
    capacity
}

/// The TLAS and its capacity state, double buffered only while something traces last frame's.
///
/// An acceleration structure is only bindable once it has been built. Nothing here owns a BLAS:
/// keeping the ones a built structure points at alive is [`BlasManager`]'s job, which defers every
/// retirement until [`BlasManager::note_tlas_build`] has seen both structures rebuilt.
pub struct TlasState {
    /// The backend to build through, or `None` to go through `wgpu-core`.
    raw: Option<&'static dyn tlas_build::RawTlasBackend>,
    /// Whether last frame's structure is being retained alongside this frame's.
    double_buffered: bool,
    /// Alternating current/previous acceleration structures. The second is `None` while single
    /// buffered.
    pub structures: [Option<Tlas>; 2],
    capacity: [u32; 2],
    /// Whether each structure has had a build recorded since its latest allocation.
    pub built: [bool; 2],
    /// Which of [`Self::structures`] this frame builds into. The other holds last frame's.
    pub current_index: usize,
    pub instance_descriptors: Option<Buffer>,
    instance_descriptor_capacity: u32,
    pub scratch: Option<Buffer>,
    scratch_capacity: u64,
    scratch_sized_for: u32,
    pub instance_setup_bind_group: Option<BindGroup>,
    instance_setup_buffer_ids: Option<[BufferId; 3]>,
    /// Set by the last [`Self::advance`] when the current build can be kept, making
    /// [`build_raytracing_tlas`] a no-op for exactly that frame.
    skip_build: bool,
    /// Whether a TLAS build input changed since the last successful build, so the descriptors
    /// cannot be reused as they are.
    dirty: bool,
    /// What the last successful raw-path build consumed. `None` until the first build.
    last_build: Option<RawBuildRecord<BufferId>>,
}

/// Everything a raw-path TLAS build consumed, kept to recognize an identical next frame.
#[derive(Clone, Copy)]
struct RawBuildRecord<I> {
    instance_count: u32,
    /// Which of [`TlasState::structures`] the build went into.
    built_index: usize,
    /// Ids of the transforms, BLAS address, instance descriptor and scratch buffers.
    buffer_ids: [I; 4],
}

/// Whether last frame's build still covers this frame's TLAS inputs exactly.
///
/// Only builds recorded on the raw path are stable enough to hold the GPU's structure for another
/// frame; `wgpu-core` owns its builds' lifetimes and is always rebuilt. Reuse is single-buffered
/// only: while double buffered the build target alternates each frame, so keeping a build would
/// leave this frame's structure stale behind a previous-frame one. `built` means the build target
/// still exists, is marked built, and still has capacity for `instance_count`. A skipped build also
/// stops [`BlasManager::note_tlas_build`] from draining, so outstanding retirements force a build.
fn raw_build_reusable<I: Copy + PartialEq>(
    raw_path: bool,
    single_buffered: bool,
    built: bool,
    dirty: bool,
    retirements_outstanding: bool,
    record: Option<RawBuildRecord<I>>,
    current_index: usize,
    instance_count: u32,
    buffer_ids: [I; 4],
) -> bool {
    raw_path
        && single_buffered
        && built
        && !dirty
        && !retirements_outstanding
        && record.is_some_and(|r| {
            r.built_index == current_index
                && r.instance_count == instance_count
                && r.buffer_ids == buffer_ids
        })
}

impl TlasState {
    pub fn new(render_device: &RenderDevice) -> Self {
        Self {
            raw: tlas_build::resolve(render_device),
            double_buffered: false,
            structures: [None, None],
            capacity: [0, 0],
            built: [false, false],
            current_index: 0,
            instance_descriptors: None,
            instance_descriptor_capacity: 0,
            scratch: None,
            scratch_capacity: 0,
            scratch_sized_for: 0,
            instance_setup_bind_group: None,
            instance_setup_buffer_ids: None,
            skip_build: false,
            dirty: true,
            last_build: None,
        }
    }

    /// Whether builds go through [`tlas_build`]'s raw path rather than `wgpu-core`.
    pub fn uses_raw_build(&self) -> bool {
        self.raw.is_some()
    }

    /// Brings the acceleration structure up to date with this frame's changes.
    ///
    /// While `double_buffered`, the two structures alternate: this frame's is rebuilt, and last
    /// frame's stays intact so the shaders can trace against it. Otherwise the single structure is
    /// rebuilt in place, which is safe because the build is recorded before any pass that traces
    /// it and nothing reads last frame's contents.
    ///
    /// `build_ready` reports whether this frame will be able to record a build. When false nothing
    /// is allocated or swapped, though an unused structure is still released. When
    /// `retirements_outstanding`, a build must happen even if nothing changed, so retired BLAS
    /// keep draining over long static stretches. Builds are never reused while double buffered;
    /// the swap below would otherwise leave this frame's structure stale behind last frame's.
    pub fn advance(
        &mut self,
        instances: &InstanceState,
        bind_groups: &mut BindGroupCacheState,
        render_device: &RenderDevice,
        build_ready: bool,
        double_buffered: bool,
        retirements_outstanding: bool,
    ) {
        let _span = info_span!("advance_tlas").entered();
        self.skip_build = false;
        // Snapshot and clear, so writes racing this frame still mark the next one.
        self.dirty |= instances.take_tlas_dirty();

        // Free the retained structure as soon as nothing wants it
        self.set_double_buffered(double_buffered, bind_groups);

        // An empty scene must not allocate an unbuilt TLAS that could resurface as a later
        // previous-frame entry
        if !build_ready || instances.slots.high_water_mark() == 0 {
            return;
        }

        debug_assert!(
            instances.slots.high_water_mark() < 1 << TLAS_CUSTOM_DATA_BITS,
            "instance slot count {} does not fit in a TLAS instance's custom data",
            instances.slots.high_water_mark()
        );

        let instance_count = instances.slots.high_water_mark();

        // Hold last frame's build when every input it consumed is byte-identical. Only the raw
        // path's builds are proven stable enough to be kept, and only while single buffered, since
        // double buffering alternates the build target every frame; see `raw_build_reusable`.
        let target_holds_build = self.structures[self.current_index].is_some()
            && self.capacity[self.current_index] >= instance_count
            && self.built[self.current_index];
        let reusable = self.raw.is_some_and(|backend| backend.supports_reuse())
            && match (
                instances.transforms.buffer(),
                instances.blas_refs.buffer(),
                self.instance_descriptors.as_ref(),
                self.scratch.as_ref(),
            ) {
                (Some(transforms), Some(blas_refs), Some(descriptors), Some(scratch)) => {
                    raw_build_reusable(
                        true,
                        !self.double_buffered,
                        target_holds_build,
                        self.dirty,
                        retirements_outstanding,
                        self.last_build,
                        self.current_index,
                        instance_count,
                        [
                            transforms.id(),
                            blas_refs.id(),
                            descriptors.id(),
                            scratch.id(),
                        ],
                    )
                }
                _ => false,
            };
        if reusable {
            self.skip_build = true;
            return;
        }
        self.dirty = true;

        // Secure every build input before committing the swap. Neither buffer exists on the
        // wgpu-core path, which builds from instances written into the TLAS itself.
        if self.raw.is_some() {
            self.reserve_instance_descriptors(instance_count, render_device);
            self.reserve_tlas_scratch(render_device);
            if self.instance_descriptors.is_none() || self.scratch.is_none() {
                return;
            }
        }

        if self.double_buffered {
            self.current_index ^= 1;
        }
        let current_index = self.current_index;
        self.reserve_tlas(current_index, instance_count, render_device, bind_groups);
    }

    /// Switches between retaining last frame's structure and rebuilding a single one in place,
    /// dropping the structure that is no longer traced.
    fn set_double_buffered(
        &mut self,
        double_buffered: bool,
        bind_groups: &mut BindGroupCacheState,
    ) {
        if self.double_buffered != double_buffered {
            self.double_buffered = double_buffered;
            // The structures' roles changed, so last frame's build no longer describes them.
            self.dirty = true;
            bind_groups.invalid = true;
        }
        if double_buffered {
            return;
        }

        // Keep building into whichever structure is already current, so the frame this turns off
        // does not have to allocate
        let previous_index = self.current_index ^ 1;
        if self.structures[previous_index].take().is_some() {
            self.capacity[previous_index] = 0;
            self.built[previous_index] = false;
            self.dirty = true;
            bind_groups.invalid = true;
        }
    }

    /// Whether the previous-frame slot's binding will still be correct next frame, and so whether
    /// a bind group using it can be cached.
    pub fn previous_binding_is_stable(&self) -> bool {
        !self.double_buffered || self.built[self.current_index ^ 1]
    }

    /// Rebuilds the setup shader's bind group only when one of its three buffers moves.
    pub fn update_instance_setup_bind_group(
        &mut self,
        instances: &InstanceState,
        render_device: &RenderDevice,
        pipeline_cache: &PipelineCache,
        pipeline: &TlasInstanceSetupPipeline,
    ) {
        let (Some(transforms), Some(blas_refs), Some(instances)) = (
            instances.transforms.buffer(),
            instances.blas_refs.buffer(),
            self.instance_descriptors.as_ref(),
        ) else {
            self.instance_setup_bind_group = None;
            return;
        };

        let ids = [transforms.id(), blas_refs.id(), instances.id()];
        if self.instance_setup_bind_group.is_some() && self.instance_setup_buffer_ids == Some(ids) {
            return;
        }

        let layout = pipeline_cache.get_bind_group_layout(&pipeline.layout);
        self.instance_setup_bind_group = Some(render_device.create_bind_group(
            "tlas_instance_setup_bind_group",
            &layout,
            &BindGroupEntries::sequential((
                transforms.as_entire_binding(),
                blas_refs.as_entire_binding(),
                instances.as_entire_binding(),
            )),
        ));
        self.instance_setup_buffer_ids = Some(ids);
    }

    /// Makes sure the instance descriptor buffer covers every stable slot.
    fn reserve_instance_descriptors(&mut self, needed: u32, render_device: &RenderDevice) {
        if self.instance_descriptors.is_some() && needed <= self.instance_descriptor_capacity {
            return;
        }

        let capacity = tlas_capacity_for(needed);
        self.instance_descriptors = Some(render_device.create_buffer(&BufferDescriptor {
            label: Some("solari_tlas_instance_descriptors"),
            size: u64::from(capacity) * tlas_build::INSTANCE_DESCRIPTOR_SIZE,
            usage: BufferUsages::STORAGE | BufferUsages::TLAS_INPUT,
            mapped_at_creation: false,
        }));
        self.instance_descriptor_capacity = capacity;
        self.instance_setup_bind_group = None;
    }

    /// Makes sure the build scratch buffer is big enough for this frame's descriptor capacity.
    fn reserve_tlas_scratch(&mut self, render_device: &RenderDevice) {
        let capacity = self.instance_descriptor_capacity;
        if self.scratch.is_some() && capacity <= self.scratch_sized_for {
            return;
        }

        let (Some(backend), Some(instances)) = (self.raw, self.instance_descriptors.as_ref())
        else {
            return;
        };
        let Some(needed) = backend.scratch_size(render_device, instances, capacity) else {
            return;
        };
        self.scratch_sized_for = capacity;

        if self.scratch.is_some() && needed <= self.scratch_capacity {
            return;
        }

        // The setup transition lets wgpu retain an outgrown scratch buffer until in-flight work
        // releases it
        self.scratch = backend.create_scratch_buffer(render_device, needed);
        self.scratch_capacity = if self.scratch.is_some() { needed } else { 0 };
    }

    /// Makes sure one of the two structures can hold every instance slot, leaving the other alone.
    fn reserve_tlas(
        &mut self,
        current_index: usize,
        needed: u32,
        render_device: &RenderDevice,
        bind_groups: &mut BindGroupCacheState,
    ) {
        if self.structures[current_index].is_some() && needed <= self.capacity[current_index] {
            return;
        }

        let capacity = tlas_capacity_for(needed);
        self.structures[current_index] = Some(render_device.wgpu_device().create_tlas(
            &CreateTlasDescriptor {
                label: Some("tlas"),
                flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
                update_mode: AccelerationStructureUpdateMode::Build,
                max_instances: capacity,
            },
        ));
        self.capacity[current_index] = capacity;
        self.built[current_index] = false;
        bind_groups.invalid = true;
    }

    /// Records a successful raw-path build, unlocking descriptor reuse until something changes.
    fn record_raw_build(&mut self, instance_count: u32, buffer_ids: [BufferId; 4]) {
        self.last_build = Some(RawBuildRecord {
            instance_count,
            built_index: self.current_index,
            buffer_ids,
        });
        self.dirty = false;
    }
}

/// Records this frame's TLAS build into the render graph's command encoder.
pub fn build_raytracing_tlas(
    mut bindings: ResMut<RaytracingSceneBindings>,
    mut blas_manager: ResMut<BlasManager>,
    pipeline_cache: Res<PipelineCache>,
    pipeline: Res<TlasInstanceSetupPipeline>,
    mut render_context: RenderContext,
) {
    let bindings = &mut *bindings;
    if bindings.tlas.skip_build {
        // Nothing changed since the build now in the structure; keep it instead of rebuilding.
        bindings.tlas.skip_build = false;
        return;
    }
    let current_index = bindings.tlas.current_index;

    let built = match bindings.tlas.raw {
        Some(backend) => {
            setup_tlas_instances(bindings, &pipeline_cache, &pipeline, &mut render_context)
                && build_tlas_raw(bindings, backend, &mut render_context)
        }
        None => build_tlas_through_wgpu_core(bindings, &blas_manager, &mut render_context),
    };

    if built {
        bindings.tlas.built[current_index] = true;
        // This structure no longer points at whatever was retired before it, which is what lets the
        // oldest retirements go
        blas_manager.note_tlas_build();
        // Remember exactly what this build consumed, so a later identical frame can keep it.
        if bindings.tlas.raw.is_some()
            && let (Some(transforms), Some(blas_refs), Some(descriptors), Some(scratch)) = (
                bindings.instances.transforms.buffer(),
                bindings.instances.blas_refs.buffer(),
                bindings.tlas.instance_descriptors.as_ref(),
                bindings.tlas.scratch.as_ref(),
            )
        {
            bindings.tlas.record_raw_build(
                bindings.instances.slots.high_water_mark(),
                [
                    transforms.id(),
                    blas_refs.id(),
                    descriptors.id(),
                    scratch.id(),
                ],
            );
        }
    }
}

/// Writes this frame's TLAS instance descriptors on the GPU, ready for [`build_tlas_raw`].
///
/// Returns whether the pass was recorded. The build has nothing to read when it wasn't.
fn setup_tlas_instances(
    bindings: &mut RaytracingSceneBindings,
    pipeline_cache: &PipelineCache,
    pipeline: &TlasInstanceSetupPipeline,
    render_context: &mut RenderContext,
) -> bool {
    if bindings.tlas.structures[bindings.tlas.current_index].is_none() {
        return false;
    }

    let (Some(bind_group), Some(compute_pipeline), Some(instances), Some(scratch)) = (
        bindings.tlas.instance_setup_bind_group.as_ref(),
        pipeline
            .id
            .and_then(|id| pipeline_cache.get_compute_pipeline(id)),
        bindings.tlas.instance_descriptors.as_ref(),
        bindings.tlas.scratch.as_ref(),
    ) else {
        // `advance` secures all of these before it allocates the TLAS this is setting up for
        once!(warn!(
            "TLAS allocated but its instance setup pass could not be recorded: bind group={}, \
             descriptors={}, scratch={}",
            bindings.tlas.instance_setup_bind_group.is_some(),
            bindings.tlas.instance_descriptors.is_some(),
            bindings.tlas.scratch.is_some(),
        ));
        return false;
    };

    let slot_count = bindings.instances.slots.high_water_mark();
    if slot_count == 0 {
        return false;
    }

    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let pass_ts = diagnostics
        .filter(|d| !d.supports_timestamps_inside_passes())
        .and_then(|d| d.pass_timestamps("setup_tlas_instances"));
    let command_encoder = render_context.command_encoder();
    let time_span = diagnostics.time_span(command_encoder, "setup_tlas_instances");
    {
        let mut pass = command_encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("setup_tlas_instances"),
            timestamp_writes: pass_ts.as_ref().map(|t| t.compute_pass()),
        });
        pass.set_pipeline(compute_pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(slot_count.div_ceil(64), 1, 1);
    }
    time_span.end(command_encoder);

    command_encoder.transition_resources(
        [
            BufferTransition {
                buffer: &**instances,
                state: BufferUses::TOP_LEVEL_ACCELERATION_STRUCTURE_INPUT,
            },
            BufferTransition {
                buffer: &**scratch,
                state: BufferUses::ACCELERATION_STRUCTURE_SCRATCH,
            },
        ]
        .into_iter(),
        core::iter::empty(),
    );

    true
}

/// Builds from the descriptors [`setup_tlas_instances`] wrote, straight through `wgpu_hal`.
fn build_tlas_raw(
    bindings: &mut RaytracingSceneBindings,
    backend: &dyn tlas_build::RawTlasBackend,
    render_context: &mut RenderContext,
) -> bool {
    let current_index = bindings.tlas.current_index;
    let (Some(tlas), Some(instances), Some(scratch)) = (
        bindings.tlas.structures[current_index].as_mut(),
        bindings.tlas.instance_descriptors.as_ref(),
        bindings.tlas.scratch.as_ref(),
    ) else {
        once!(warn!(
            "TLAS instances were set up but not built: structure={}, descriptors={}, scratch={}",
            bindings.tlas.structures[current_index].is_some(),
            bindings.tlas.instance_descriptors.is_some(),
            bindings.tlas.scratch.is_some(),
        ));
        return false;
    };

    let render_device = render_context.render_device().clone();
    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let time_span = diagnostics.time_span(render_context.command_encoder(), "tlas_build");

    let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("tlas_build_command_encoder"),
    });
    let built = backend.build_tlas(
        &mut command_encoder,
        tlas,
        instances,
        bindings.instances.slots.high_water_mark(),
        scratch,
    );
    render_context.add_command_buffer(command_encoder.finish());

    time_span.end(render_context.command_encoder());
    if !built {
        once!(warn!(
            "TLAS build recorded nothing; the resolved backend does not own the build resources."
        ));
    }
    built
}

/// Builds from instance descriptors filled in on the CPU, through `wgpu-core`.
///
/// The portable path, and the only one Metal can use. It costs work per instance every frame rather
/// than only for the ones that moved, and `wgpu-core` then re-derives the whole build from what it
/// is handed here, which is the cost [`tlas_build`] exists to avoid.
fn build_tlas_through_wgpu_core(
    bindings: &mut RaytracingSceneBindings,
    blas_manager: &BlasManager,
    render_context: &mut RenderContext,
) -> bool {
    // An empty scene leaves the index unswapped, so whatever is here belongs to an earlier frame
    // and is still being traced as the previous one
    if bindings.instances.slots.high_water_mark() == 0 {
        return false;
    }
    let current_index = bindings.tlas.current_index;
    let Some(tlas) = bindings.tlas.structures[current_index].as_mut() else {
        return false;
    };

    {
        let _span = info_span!("fill_tlas_instances").entered();

        // The TLAS outlives the frame, so a slot freed or deactivated since its last build still
        // holds that build's instance and has to be cleared before this frame's are written
        let capacity = tlas.get().len();
        tlas[0..capacity].iter_mut().for_each(|entry| *entry = None);

        for (slot, mesh, material, transform) in bindings.instances.drawable() {
            // A mesh can lose its acceleration structure after the instance resolved against it,
            // which leaves the slot with nothing to point at for a frame
            let Some(blas) = blas_manager.get(
                &mesh,
                bindings.assets.candidate_materials.contains(&material),
            ) else {
                continue;
            };
            tlas[slot as usize] = Some(TlasInstance::new(blas, transform, slot, 0xFF));
        }
    }

    let diagnostics = render_context.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let command_encoder = render_context.command_encoder();
    let time_span = diagnostics.time_span(command_encoder, "tlas_build");
    command_encoder.build_acceleration_structures(&[], [&*tlas]);
    time_span.end(command_encoder);

    true
}

#[cfg(test)]
mod tests {
    use super::{raw_build_reusable, tlas_capacity_for, RawBuildRecord, TLAS_MIN_CAPACITY};
    use crate::scene::blas::TLAS_BUILDS_BEFORE_DELETION_ALLOWED;

    #[test]
    fn tlas_capacity_grows_geometrically_at_boundaries() {
        assert_eq!(tlas_capacity_for(0), TLAS_MIN_CAPACITY);
        assert_eq!(tlas_capacity_for(TLAS_MIN_CAPACITY), TLAS_MIN_CAPACITY);
        assert_eq!(tlas_capacity_for(TLAS_MIN_CAPACITY + 1), 192);
        assert_eq!(tlas_capacity_for(192), 192);
        assert_eq!(tlas_capacity_for(193), 288);
    }

    /// A static frame on the raw path, single buffered: nothing changed, last frame's build covers
    /// it exactly.
    #[test]
    fn static_scene_reuses_last_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        assert!(raw_build_reusable(
            true,
            true,
            true,
            false,
            false,
            Some(record),
            0,
            7,
            [1, 2, 3, 4]
        ));
    }

    /// While double buffered the build target alternates every frame, so keeping a build would
    /// leave this frame's structure stale behind last frame's: reuse is refused and the fallback is
    /// a full build.
    #[test]
    fn double_buffered_falls_back_to_a_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        assert!(!raw_build_reusable(
            true,
            false,
            true,
            false,
            false,
            Some(record),
            1,
            7,
            [1, 2, 3, 4]
        ));
        // ..even with the record matching the current target
        assert!(!raw_build_reusable(
            true,
            false,
            true,
            false,
            false,
            Some(record),
            0,
            7,
            [1, 2, 3, 4]
        ));
    }

    /// The build target is part of the record: a structure that holds the other slot's build cannot
    /// cover this frame's build.
    #[test]
    fn built_target_mismatch_forces_a_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 1,
            buffer_ids: [1, 2, 3, 4],
        };
        assert!(!raw_build_reusable(
            true,
            true,
            true,
            false,
            false,
            Some(record),
            0,
            7,
            [1, 2, 3, 4]
        ));
    }

    /// A moved or newly written transform: the descriptors would differ, so rebuild.
    #[test]
    fn dirty_inputs_force_a_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        assert!(!raw_build_reusable(
            true,
            true,
            true,
            true,
            false,
            Some(record),
            0,
            7,
            [1, 2, 3, 4]
        ));
    }

    /// An instance added or removed: the built-over range changed, so rebuild.
    #[test]
    fn slot_count_change_forces_a_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        assert!(!raw_build_reusable(
            true,
            true,
            true,
            false,
            false,
            Some(record),
            0,
            8,
            [1, 2, 3, 4]
        ));
        assert!(!raw_build_reusable(
            true,
            true,
            true,
            false,
            false,
            Some(record),
            0,
            6,
            [1, 2, 3, 4]
        ));
    }

    /// A realloc of any build input buffer, including TLAS capacity growth: rebuild.
    #[test]
    fn reallocated_inputs_force_a_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        for slot in 0..4 {
            let mut ids = [1, 2, 3, 4];
            ids[slot] = 99;
            assert!(
                !raw_build_reusable(
                    true, true, true, false, false, Some(record), 0, 7, ids
                ),
                "realloc of buffer {slot} was not detected"
            );
        }
    }

    /// The build target must still hold the build: a dropped structure, or one whose capacity no
    /// longer covers the instance count, forces a rebuild.
    #[test]
    fn lost_build_target_forces_a_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        assert!(!raw_build_reusable(
            true,
            true,
            false,
            false,
            false,
            Some(record),
            0,
            7,
            [1, 2, 3, 4]
        ));
    }

    /// Retired BLAS still waiting out [`TLAS_BUILDS_BEFORE_DELETION_ALLOWED`] builds force builds,
    /// so they drain even when nothing else changes for a long time.
    #[test]
    fn outstanding_retirements_force_a_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        for builds in 0..TLAS_BUILDS_BEFORE_DELETION_ALLOWED {
            assert!(
                !raw_build_reusable(
                    true, true, true, false, true, Some(record), 0, 7, [1, 2, 3, 4]
                ),
                "{builds} builds outstanding should not allow reuse"
            );
        }
    }

    /// The wgpu-core path owns its builds' lifetimes, so it is never reused, and neither is an
    /// unbuilt or never-built structure.
    #[test]
    fn other_paths_always_build() {
        let record = RawBuildRecord {
            instance_count: 7,
            built_index: 0,
            buffer_ids: [1, 2, 3, 4],
        };
        assert!(!raw_build_reusable(
            false,
            true,
            true,
            false,
            false,
            Some(record),
            0,
            7,
            [1, 2, 3, 4]
        ));
        assert!(!raw_build_reusable(
            true,
            true,
            false,
            false,
            false,
            Some(record),
            0,
            7,
            [1, 2, 3, 4]
        ));
        assert!(!raw_build_reusable(
            true,
            true,
            true,
            false,
            false,
            None,
            0,
            7,
            [1, 2, 3, 4]
        ));
    }

    /// A retirement is exactly covered by [`TLAS_BUILDS_BEFORE_DELETION_ALLOWED`] builds, and stops
    /// forcing builds once those have happened. Empty batches between builds never hold resources,
    /// so they must not keep forcing builds forever.
    #[test]
    fn retirements_drain_after_two_builds() {
        use crate::scene::blas::retirements_outstanding;

        assert!(!retirements_outstanding([].into_iter()));
        // A retired BLAS with no build since
        assert!(retirements_outstanding([(1, 0)].into_iter()));
        // One build since, one to go
        assert!(retirements_outstanding([(1, 1)].into_iter()));
        // Both builds happened
        assert!(!retirements_outstanding([(1, 2)].into_iter()));
        // The steady state of an old scene: only empty batches remain from earlier retirements
        assert!(!retirements_outstanding(
            [(0, 0), (0, 1), (0, 7)].into_iter()
        ));
        // A fresh retirement among covered ones still forces builds
        assert!(retirements_outstanding([(1, 3), (1, 0)].into_iter()));
        // ..and those cover the fresh batch after two builds
        assert!(!retirements_outstanding(
            [(1, 3), (1, 2), (0, 0)].into_iter()
        ));
    }
}
