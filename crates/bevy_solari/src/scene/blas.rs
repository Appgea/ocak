use super::RaytracingSceneBindings;
use alloc::collections::VecDeque;
use bevy_asset::AssetId;
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_mesh::{Indices, Mesh};
use bevy_platform::collections::HashMap;
use bevy_render::{
    diagnostic::{DiagnosticsRecorder, RecordDiagnostics},
    mesh::{
        allocator::{MeshAllocator, MeshBufferSlice},
        RenderMesh,
    },
    render_asset::ExtractedAssets,
    render_resource::*,
    renderer::{RenderDevice, RenderQueue},
};

/// After compacting this many vertices worth of meshes per frame, no further BLAS will be compacted.
/// Lower this number to distribute the work across more frames.
const MAX_COMPACTION_VERTICES_PER_FRAME: u32 = 400_000;

/// Under the `wgpu_hal` build path, we need to manage BLAS lifetimes ourselves.
/// Since solari keeps both current and previous frame TLAS's around, only after
/// two TLAS builds since we marked it for deletion is it safe to delete a BLAS.
pub(crate) const TLAS_BUILDS_BEFORE_DELETION_ALLOWED: usize = 2;

#[derive(Resource, Default)]
pub struct BlasManager {
    blas: HashMap<(AssetId<Mesh>, bool), Blas>,
    compaction_queue: VecDeque<((AssetId<Mesh>, bool), u32, bool)>,
    changed: Vec<AssetId<Mesh>>,
    /// BLAS that are pending deletion, one batch per TLAS build. The back batch collects
    /// retirements since the last build, and every batch ahead of it has one more build to wait
    /// out.
    pending_deletions: VecDeque<PendingDeletion>,
}

/// A batch of retired BLAS, plus how many TLAS builds have happened since it was sealed.
struct PendingDeletion {
    blas: Vec<Blas>,
    builds: u32,
}

impl BlasManager {
    pub fn get(&self, mesh: &AssetId<Mesh>, candidate: bool) -> Option<&Blas> {
        self.blas.get(&(*mesh, candidate))
    }

    pub fn device_address(&self, mesh: &AssetId<Mesh>, candidate: bool) -> Option<u64> {
        self.blas.get(&(*mesh, candidate))?.handle()
    }

    pub fn changed_meshes(&self) -> &[AssetId<Mesh>] {
        &self.changed
    }

    pub fn note_tlas_build(&mut self) {
        if !self.pending_deletions.is_empty() {
            for batch in &mut self.pending_deletions {
                batch.builds += 1;
            }
            self.pending_deletions.push_back(PendingDeletion {
                blas: Vec::new(),
                builds: 0,
            });
        }
    }

    /// Whether some retired BLAS still needs more TLAS builds before deletion is safe.
    ///
    /// TLAS reuse skips builds on static scenes, so these outstanding retirements force builds
    /// instead of waiting for the next scene change, which could be arbitrarily far away.
    pub fn retirements_outstanding(&self) -> bool {
        retirements_outstanding(
            self.pending_deletions
                .iter()
                .map(|batch| (batch.blas.len(), batch.builds)),
        )
    }

    fn insert(&mut self, mesh: (AssetId<Mesh>, bool), blas: Blas) {
        if let Some(old) = self.blas.insert(mesh, blas) {
            self.retire(old);
        }

        self.changed.push(mesh.0);
    }

    fn remove(&mut self, mesh: AssetId<Mesh>) {
        self.changed.push(mesh);

        self.compaction_queue.retain(|(key, _, _)| key.0 != mesh);
        for candidate in [false, true] {
            if let Some(removed) = self.blas.remove(&(mesh, candidate)) {
                self.retire(removed);
            }
        }
    }

    fn retire(&mut self, blas: Blas) {
        let batch = match self.pending_deletions.back_mut() {
            Some(batch) => batch,
            None => {
                self.pending_deletions.push_back(PendingDeletion {
                    blas: Vec::new(),
                    builds: 0,
                });
                self.pending_deletions.back_mut().unwrap()
            }
        };
        batch.blas.push(blas);
    }
}

/// Whether any batch holds retired BLAS with fewer than [`TLAS_BUILDS_BEFORE_DELETION_ALLOWED`]
/// builds since it was sealed. Empty batches never hold resources, so their build count is
/// irrelevant.
pub(crate) fn retirements_outstanding(mut batches: impl Iterator<Item = (usize, u32)>) -> bool {
    batches.any(|(blas_count, builds)| {
        blas_count > 0 && builds < TLAS_BUILDS_BEFORE_DELETION_ALLOWED as u32
    })
}

pub fn prepare_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    mut bindings: ResMut<RaytracingSceneBindings>,
    extracted_meshes: Res<ExtractedAssets<RenderMesh>>,
    mesh_allocator: Res<MeshAllocator>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut diagnostics: Option<ResMut<DiagnosticsRecorder>>,
) {
    blas_manager.changed.clear();

    // Delete BLAS for deleted or modified meshes
    for asset_id in extracted_meshes
        .removed
        .iter()
        .chain(extracted_meshes.modified.iter())
    {
        blas_manager.remove(*asset_id);
    }

    let mut builds: Vec<_> = extracted_meshes
        .extracted
        .iter()
        .filter(|(_, mesh)| is_mesh_raytracing_compatible(mesh))
        .map(|(id, _)| (*id, false))
        .collect();
    builds.extend(
        core::mem::take(&mut bindings.instances.requested_candidate_meshes)
            .into_iter()
            .filter(|id| {
                blas_manager.get(id, false).is_some() && blas_manager.get(id, true).is_none()
            })
            .map(|id| (id, true)),
    );
    if builds.is_empty() {
        return;
    }
    let blas_resources = builds
        .iter()
        .map(|key @ (asset_id, candidate)| {
            let vertex_slice = mesh_allocator.mesh_vertex_slice(asset_id).unwrap();
            let index_slice = mesh_allocator.mesh_index_slice(asset_id).unwrap();

            let (blas, blas_size) = allocate_blas(
                &vertex_slice,
                &index_slice,
                asset_id,
                *candidate,
                &render_device,
            );

            blas_manager.insert(*key, blas);
            blas_manager
                .compaction_queue
                .push_back((*key, blas_size.vertex_count, false));

            (*key, vertex_slice, index_slice, blas_size)
        })
        .collect::<Vec<_>>();

    // Build geometry into each BLAS
    let build_entries = blas_resources
        .iter()
        .map(|(asset_id, vertex_slice, index_slice, blas_size)| {
            let geometry = BlasTriangleGeometry {
                size: blas_size,
                vertex_buffer: vertex_slice.buffer,
                first_vertex: vertex_slice.range.start,
                vertex_stride: 48,
                index_buffer: Some(index_slice.buffer),
                first_index: Some(index_slice.range.start),
                transform_buffer: None,
                transform_buffer_offset: None,
            };
            BlasBuildEntry {
                blas: &blas_manager.blas[asset_id],
                geometry: BlasGeometries::TriangleGeometries(vec![geometry]),
            }
        })
        .collect::<Vec<_>>();

    let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("blas_build_command_encoder"),
    });
    let time_span = diagnostics
        .as_mut()
        .map(|diagnostics| diagnostics.time_span(&mut command_encoder, "blas_build"));
    command_encoder.build_acceleration_structures(&build_entries, &[]);
    if let Some(time_span) = time_span {
        time_span.end(&mut command_encoder);
    }
    render_queue.submit([command_encoder.finish()]);
}

pub fn compact_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    let queue_size = blas_manager.compaction_queue.len();
    let mut meshes_processed = 0;
    let mut vertices_compacted = 0;

    while !blas_manager.compaction_queue.is_empty()
        && vertices_compacted < MAX_COMPACTION_VERTICES_PER_FRAME
        && meshes_processed < queue_size
    {
        meshes_processed += 1;

        let (mesh, vertex_count, compaction_started) =
            blas_manager.compaction_queue.pop_front().unwrap();

        let Some(blas) = blas_manager.blas.get(&mesh) else {
            continue;
        };

        if !compaction_started {
            blas.prepare_compaction_async(|_| {});
        }

        if blas.ready_for_compaction() {
            let compacted_blas = render_queue.compact_blas(blas);
            blas_manager.insert(mesh, compacted_blas);

            vertices_compacted += vertex_count;
            continue;
        }

        // BLAS not ready for compaction, put back in queue
        blas_manager
            .compaction_queue
            .push_back((mesh, vertex_count, true));
    }
}

pub fn delete_raytracing_blas(
    mut blas_manager: ResMut<BlasManager>,
    render_queue: Res<RenderQueue>,
) {
    if blas_manager.pending_deletions.len() <= TLAS_BUILDS_BEFORE_DELETION_ALLOWED {
        return;
    }

    if let Some(deletable) = blas_manager
        .pending_deletions
        .pop_front()
        .filter(|batch| !batch.blas.is_empty())
        .map(|batch| batch.blas)
    {
        render_queue.on_submitted_work_done(move || drop(deletable));
    }
}

fn allocate_blas(
    vertex_slice: &MeshBufferSlice,
    index_slice: &MeshBufferSlice,
    asset_id: &AssetId<Mesh>,
    candidate: bool,
    render_device: &RenderDevice,
) -> (Blas, BlasTriangleGeometrySizeDescriptor) {
    let blas_size = BlasTriangleGeometrySizeDescriptor {
        vertex_format: Mesh::ATTRIBUTE_POSITION.format,
        vertex_count: vertex_slice.range.len() as u32,
        index_format: Some(IndexFormat::Uint32),
        index_count: Some(index_slice.range.len() as u32),
        flags: if candidate {
            AccelerationStructureGeometryFlags::NO_DUPLICATE_ANY_HIT_INVOCATION
        } else {
            AccelerationStructureGeometryFlags::OPAQUE
        },
    };

    // TODO: If we ever introduce BLAS refits, we need to be aware of the TLAS double-buffer
    // to avoid invalidating the previous frame TLAS
    let blas = render_device.wgpu_device().create_blas(
        &CreateBlasDescriptor {
            label: Some(&asset_id.to_string()),
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE
                | AccelerationStructureFlags::ALLOW_COMPACTION,
            update_mode: AccelerationStructureUpdateMode::Build,
        },
        BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![blas_size.clone()],
        },
    );

    (blas, blas_size)
}

fn is_mesh_raytracing_compatible(mesh: &Mesh) -> bool {
    let triangle_list = mesh.primitive_topology() == PrimitiveTopology::TriangleList;
    let vertex_attributes = mesh
        .attributes()
        .map(|(attribute, _)| (attribute.id, attribute.format))
        .eq([
            (Mesh::ATTRIBUTE_POSITION.id, Mesh::ATTRIBUTE_POSITION.format),
            (Mesh::ATTRIBUTE_NORMAL.id, Mesh::ATTRIBUTE_NORMAL.format),
            (Mesh::ATTRIBUTE_UV_0.id, Mesh::ATTRIBUTE_UV_0.format),
            (Mesh::ATTRIBUTE_TANGENT.id, Mesh::ATTRIBUTE_TANGENT.format),
        ]);
    let indexed_32 = matches!(mesh.indices(), Some(Indices::U32(..)));
    mesh.enable_raytracing && triangle_list && vertex_attributes && indexed_32
}
