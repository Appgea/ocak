//! Bind groups and texture views that are kept from one frame to the next.
//!
//! Most systems describe their bind groups anew in every frame, although the buffers, textures and
//! samplers in them rarely change. To create one and drop it again costs about ten microseconds, to
//! find it here a small fraction of one. What nobody asked for in the last frames is dropped, so a
//! texture that left the world does not stay in memory because of this.

use crate::{
    render_resource::{
        BindGroup, BindGroupLayout, BindGroupLayoutId, Texture, TextureId, TextureView,
    },
    renderer::wgpu_wrapper,
};
use alloc::sync::Arc;
use bevy_platform::{
    collections::HashTable,
    hash::FixedHasher,
    sync::{Mutex, MutexGuard, PoisonError},
};
use core::hash::{BuildHasher, Hash, Hasher};
use smallvec::SmallVec;
use wgpu::{BindGroupEntry, BindingResource, BufferSize, TextureViewDescriptor};

/// Something is dropped when nobody asked for it in this many frames.
const FRAMES: u32 = 3;

/// The bind groups and texture views of the last frames.
///
/// Before the first call of [`Self::end_frame`] nothing is kept, because without these calls nothing
/// would ever be dropped.
#[derive(Clone, Default)]
pub(super) struct Kept(Arc<Mutex<KeptInner>>);

#[derive(Default)]
struct KeptInner {
    /// Counts the frames. Zero before the first one has ended.
    frame: u32,
    bind_groups: HashTable<KeptBindGroup>,
    views: Vec<KeptView>,
}

struct KeptBindGroup {
    hash: u64,
    last_use: u32,
    layout: BindGroupLayoutId,
    entries: SmallVec<[(u32, Resource); 4]>,
    bind_group: BindGroup,
}

struct KeptView {
    last_use: u32,
    texture: TextureId,
    descriptor: TextureViewDescriptor<'static>,
    view: TextureView,
}

wgpu_wrapper! {
    /// A resource in a bind group. `wgpu` tells resources apart by their address, and while one is
    /// held here, no other can get the same address.
    struct Resource(ResourceInner);
}

enum ResourceInner {
    Buffer(wgpu::Buffer, u64, Option<BufferSize>),
    Sampler(wgpu::Sampler),
    TextureView(wgpu::TextureView),
}

impl Resource {
    /// Returns `None` for the kinds of resources whose bind groups are not kept, such as arrays.
    fn of(resource: &BindingResource) -> Option<Self> {
        Some(Self::new(match resource {
            BindingResource::Buffer(binding) => {
                ResourceInner::Buffer(binding.buffer.clone(), binding.offset, binding.size)
            }
            BindingResource::Sampler(sampler) => ResourceInner::Sampler((*sampler).clone()),
            BindingResource::TextureView(view) => ResourceInner::TextureView((*view).clone()),
            _ => return None,
        }))
    }

    fn is(&self, resource: &BindingResource) -> bool {
        match (&**self, resource) {
            (ResourceInner::Buffer(buffer, offset, size), BindingResource::Buffer(binding)) => {
                buffer == binding.buffer && *offset == binding.offset && *size == binding.size
            }
            (ResourceInner::Sampler(kept), BindingResource::Sampler(sampler)) => kept == *sampler,
            (ResourceInner::TextureView(kept), BindingResource::TextureView(view)) => kept == *view,
            _ => false,
        }
    }
}

impl KeptBindGroup {
    fn is(&self, layout: BindGroupLayoutId, entries: &[BindGroupEntry]) -> bool {
        self.layout == layout
            && self.entries.len() == entries.len()
            && self
                .entries
                .iter()
                .zip(entries)
                .all(|((binding, resource), entry)| {
                    *binding == entry.binding && resource.is(&entry.resource)
                })
    }
}

/// Returns `None` if a bind group with these entries is not kept.
fn hash_of(layout: BindGroupLayoutId, entries: &[BindGroupEntry]) -> Option<u64> {
    let mut hasher = FixedHasher.build_hasher();
    layout.hash(&mut hasher);
    for entry in entries {
        entry.binding.hash(&mut hasher);
        match &entry.resource {
            BindingResource::Buffer(binding) => {
                (binding.buffer, binding.offset, binding.size).hash(&mut hasher);
            }
            BindingResource::Sampler(sampler) => sampler.hash(&mut hasher),
            BindingResource::TextureView(view) => view.hash(&mut hasher),
            _ => return None,
        }
    }
    Some(hasher.finish())
}

impl Kept {
    fn lock(&self) -> MutexGuard<'_, KeptInner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Returns the bind group with this layout and these entries, and calls `create` if there is
    /// none.
    pub(super) fn bind_group(
        &self,
        layout: &BindGroupLayout,
        entries: &[BindGroupEntry],
        create: impl FnOnce() -> BindGroup,
    ) -> BindGroup {
        let layout = layout.id();
        let Some(hash) = hash_of(layout, entries) else {
            return create();
        };

        let mut kept = self.lock();
        let frame = kept.frame;
        if frame == 0 {
            drop(kept);
            return create();
        }
        if let Some(found) = kept
            .bind_groups
            .find_mut(hash, |kept| kept.is(layout, entries))
        {
            found.last_use = frame;
            return found.bind_group.clone();
        }
        // Creating takes long, and others may want theirs.
        drop(kept);

        let bind_group = create();
        let resources = entries
            .iter()
            .map(|entry| Some((entry.binding, Resource::of(&entry.resource)?)))
            .collect::<Option<_>>();
        if let Some(entries) = resources {
            let new = KeptBindGroup {
                hash,
                last_use: frame,
                layout,
                entries,
                bind_group: bind_group.clone(),
            };
            self.lock()
                .bind_groups
                .insert_unique(hash, new, |kept| kept.hash);
        }
        bind_group
    }

    /// Returns the view of `texture` with this description, and creates it if there is none.
    pub(super) fn view(
        &self,
        texture: &Texture,
        descriptor: &TextureViewDescriptor,
    ) -> TextureView {
        let mut kept = self.lock();
        let KeptInner { frame, views, .. } = &mut *kept;
        if *frame == 0 {
            return texture.create_view(descriptor);
        }
        let described = descriptor.map_label(|_| None);
        if let Some(found) = views
            .iter_mut()
            .find(|kept| kept.texture == texture.id() && kept.descriptor == described)
        {
            found.last_use = *frame;
            return found.view.clone();
        }
        let view = texture.create_view(descriptor);
        views.push(KeptView {
            last_use: *frame,
            texture: texture.id(),
            descriptor: described,
            view: view.clone(),
        });
        view
    }

    /// Drops what nobody asked for in the last frames.
    pub(super) fn end_frame(&self) {
        let mut kept = self.lock();
        let KeptInner {
            frame,
            bind_groups,
            views,
        } = &mut *kept;
        *frame = frame.wrapping_add(1).max(1);
        let in_use = |last_use: u32| frame.wrapping_sub(last_use) < FRAMES;
        bind_groups.retain(|kept| in_use(kept.last_use));
        views.retain(|kept| in_use(kept.last_use));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        render_resource::{BindGroupLayoutEntries, Buffer, BufferDescriptor, BufferUsages},
        test_utils::create_dummy_device,
    };
    use wgpu::{BindingType, BufferBindingType, ShaderStages};

    #[test]
    fn bind_groups_stay_while_they_are_used() {
        let (device, _) = create_dummy_device();
        let layout = device.create_bind_group_layout(
            None,
            &BindGroupLayoutEntries::single(
                ShaderStages::COMPUTE,
                BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
        );
        let [a, b] = [(); 2].map(|_| {
            device.create_buffer(&BufferDescriptor {
                label: None,
                size: 1024,
                usage: BufferUsages::UNIFORM,
                mapped_at_creation: false,
            })
        });
        let bind_group = |buffer: &Buffer| {
            let entries = [BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }];
            device.create_bind_group("test", &layout, &entries).id()
        };

        assert_ne!(bind_group(&a), bind_group(&a), "no frame has ended yet");
        device.end_frame();
        let first = bind_group(&a);
        for _ in 0..2 * FRAMES {
            assert_eq!(bind_group(&a), first);
            assert_ne!(bind_group(&b), first);
            device.end_frame();
        }
        for _ in 0..FRAMES {
            device.end_frame();
        }
        assert_ne!(bind_group(&a), first, "nobody has asked for it");
    }
}
