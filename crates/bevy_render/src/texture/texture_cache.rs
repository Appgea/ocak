use crate::{
    render_resource::{Texture, TextureView},
    renderer::RenderDevice,
};
use alloc::sync::Arc;
use bevy_ecs::{prelude::ResMut, resource::Resource};
use bevy_platform::collections::{hash_map::Entry, HashMap};
use bevy_platform::sync::OnceLock;
use core::sync::atomic::{AtomicBool, Ordering};
use wgpu::{TextureDescriptor, TextureViewDescriptor};

/// The internal representation of a [`CachedTexture`] used to track whether it was recently used
/// and is currently taken.
struct CachedTextureMeta {
    texture: Texture,
    default_view: TextureView,
    taken: bool,
    frames_since_last_use: usize,
}

/// A cached GPU [`Texture`] with corresponding [`TextureView`].
///
/// This is useful for textures that are created repeatedly (each frame) in the rendering process
/// to reduce the amount of GPU memory allocations.
#[derive(Clone)]
pub struct CachedTexture {
    pub texture: Texture,
    pub default_view: TextureView,
}

/// This resource caches textures that are created repeatedly in the rendering process and
/// are only required for one frame.
#[derive(Resource, Default)]
pub struct TextureCache {
    textures: HashMap<TextureDescriptor<'static>, Vec<CachedTextureMeta>>,
    deferred: HashMap<TextureDescriptor<'static>, Reservations>,
}

/// Distinct targets with identical descriptors reserve slots in frame order,
/// even if an earlier target never needs its texture.
#[derive(Default)]
struct Reservations {
    slots: Vec<Option<ReservedSlot>>,
    next: usize,
}

struct ReservedSlot {
    texture: Arc<DeferredTexture>,
    idle: u8,
}

pub(crate) struct DeferredTexture {
    device: RenderDevice,
    descriptor: TextureDescriptor<'static>,
    value: OnceLock<CachedTexture>,
    used: AtomicBool,
}

impl DeferredTexture {
    pub(crate) fn get(&self) -> &CachedTexture {
        self.used.store(true, Ordering::Relaxed);
        self.value.get_or_init(|| {
            let texture = self.device.create_texture(&self.descriptor);
            let default_view = texture.create_view(&TextureViewDescriptor::default());
            CachedTexture {
                texture,
                default_view,
            }
        })
    }
}

impl TextureCache {
    /// Retrieves a texture that matches the `descriptor`. If no matching one is found a new
    /// [`CachedTexture`] is created.
    pub fn get(
        &mut self,
        render_device: &RenderDevice,
        descriptor: TextureDescriptor<'static>,
    ) -> CachedTexture {
        match self.textures.entry(descriptor) {
            Entry::Occupied(mut entry) => {
                for texture in entry.get_mut().iter_mut() {
                    if !texture.taken {
                        texture.frames_since_last_use = 0;
                        texture.taken = true;
                        return CachedTexture {
                            texture: texture.texture.clone(),
                            default_view: texture.default_view.clone(),
                        };
                    }
                }

                let texture = render_device.create_texture(&entry.key().clone());
                let default_view = texture.create_view(&TextureViewDescriptor::default());
                entry.get_mut().push(CachedTextureMeta {
                    texture: texture.clone(),
                    default_view: default_view.clone(),
                    frames_since_last_use: 0,
                    taken: true,
                });
                CachedTexture {
                    texture,
                    default_view,
                }
            }
            Entry::Vacant(entry) => {
                let texture = render_device.create_texture(entry.key());
                let default_view = texture.create_view(&TextureViewDescriptor::default());
                entry.insert(vec![CachedTextureMeta {
                    texture: texture.clone(),
                    default_view: default_view.clone(),
                    taken: true,
                    frames_since_last_use: 0,
                }]);
                CachedTexture {
                    texture,
                    default_view,
                }
            }
        }
    }

    /// Reserve a distinct texture without allocating GPU storage until first access.
    pub(crate) fn reserve(
        &mut self,
        device: &RenderDevice,
        descriptor: TextureDescriptor<'static>,
    ) -> Arc<DeferredTexture> {
        let reservations = self.deferred.entry(descriptor.clone()).or_default();
        let index = reservations.next;
        reservations.next += 1;
        if index == reservations.slots.len() {
            reservations.slots.push(None);
        }
        let slot = reservations.slots[index].get_or_insert_with(|| ReservedSlot {
            texture: Arc::new(DeferredTexture {
                device: device.clone(),
                descriptor,
                value: OnceLock::new(),
                used: AtomicBool::new(false),
            }),
            idle: 0,
        });
        slot.texture.clone()
    }

    /// Returns `true` if the texture cache contains no textures.
    pub fn is_empty(&self) -> bool {
        self.textures.is_empty() && self.deferred.is_empty()
    }

    /// Updates the cache and only retains recently used textures.
    pub fn update(&mut self) {
        self.deferred.retain(|_, reservations| {
            let count = core::mem::take(&mut reservations.next);
            for (index, slot) in reservations.slots.iter_mut().enumerate() {
                let Some(entry) = slot else { continue };
                // Keep cheap reservations while requested. Once materialized, only
                // actual use extends the lifetime of the GPU texture.
                let used = entry.texture.used.swap(false, Ordering::Relaxed)
                    || (index < count && entry.texture.value.get().is_none());
                entry.idle = if used { 0 } else { entry.idle + 1 };
                if entry.idle == 2 {
                    *slot = None;
                }
            }
            // Removing holes in the middle would reassign a live texture to an earlier view.
            while reservations.slots.last().is_some_and(Option::is_none) {
                reservations.slots.pop();
            }
            !reservations.slots.is_empty()
        });
        self.textures.retain(|_, textures| {
            for texture in textures.iter_mut() {
                texture.frames_since_last_use += 1;
                texture.taken = false;
            }

            textures.retain(|texture| texture.frames_since_last_use < 3);
            !textures.is_empty()
        });
    }
}

/// Updates the [`TextureCache`] to only retains recently used textures.
pub fn update_texture_cache_system(mut texture_cache: ResMut<TextureCache>) {
    texture_cache.update();
}

#[cfg(test)]
mod tests {
    use super::*;
    use wgpu::{Extent3d, TextureDimension, TextureFormat, TextureUsages};

    #[test]
    fn idle_reservation_does_not_displace_another_view_of_the_same_size() {
        let (device, _queue) = crate::test_utils::create_dummy_device();
        let desc = TextureDescriptor {
            label: Some("main_texture_b"),
            size: Extent3d {
                width: 12,
                height: 8,
                depth_or_array_layers: 1,
            },
            dimension: TextureDimension::D2,
            format: TextureFormat::Rgba16Float,
            mip_level_count: 1,
            sample_count: 1,
            usage: TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        };
        let mut cache = TextureCache::default();
        let reserve = |cache: &mut TextureCache| cache.reserve(&device, desc.clone());
        let first = reserve(&mut cache);
        let second = reserve(&mut cache);
        let active = second.get().texture.id();
        assert!(first.value.get().is_none());
        let old = first.get().texture.id();
        assert_ne!(old, active);
        cache.update();

        for _ in 0..2 {
            let idle = reserve(&mut cache);
            assert!(Arc::ptr_eq(&first, &idle));
            assert_eq!(reserve(&mut cache).get().texture.id(), active);
            cache.update();
        }

        let fresh = reserve(&mut cache);
        assert!(fresh.value.get().is_none());
        assert_eq!(reserve(&mut cache).get().texture.id(), active);
        assert_ne!(fresh.get().texture.id(), old);
        assert_ne!(fresh.get().texture.id(), active);
        assert_eq!(first.get().texture.id(), old);
        cache.update();
        cache.update();
        assert!(!cache.is_empty());
        cache.update();
        assert!(cache.is_empty());
    }
}
