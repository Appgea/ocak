//! One shared texture for the small pictures of the UI.
//!
//! The UI starts a new draw call whenever the texture changes from one node to the next, so an
//! inventory with 200 different icons costs about 200 draw calls. [`UiIconAtlasPlugin`] copies small
//! images into one texture and draws the nodes from there, which leaves a single draw call.
//!
//! An image joins when it
//! - is used by an [`ImageNode`] that is neither tiled nor sliced,
//! - is at most [`UiIconAtlasPlugin::max_icon_size`] pixels wide and high,
//! - keeps its pixels in the main world (the default, see `RenderAssetUsages`),
//! - is a plain 2D picture that nothing on the GPU draws into, and
//! - clamps at its edges.
//!
//! Everything else keeps its own texture. Images only share a texture with images of the same format
//! and sampler. A changed image is copied again one frame after the change, and that uploads the whole
//! shared texture, so keep pictures that change every frame out of the UI's [`ImageNode`]s or above the
//! size limit.

use bevy_app::prelude::*;
use bevy_asset::{AssetEvent, AssetEventSystems, AssetId, Assets, Handle, RenderAssetUsages};
use bevy_ecs::prelude::*;
use bevy_image::{
    AtlasSlot, DynamicTextureAtlasBuilder, Image, ImageAddressMode, ImageSampler,
    TextureFormatPixelInfo, TRANSPARENT_IMAGE_HANDLE,
};
use bevy_math::{Rect, UVec2};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy_ui::widget::ImageNode;

/// Every icon is framed by this many copies of its edge pixels, so that a smooth sampler never mixes
/// in a neighbor.
const BORDER: u32 = 2;

/// Draws small UI images from one shared texture, to save draw calls. See the
/// [module documentation](self) for which images join.
pub struct UiIconAtlasPlugin {
    /// The largest width and height of an image that is copied into the shared texture.
    pub max_icon_size: u32,
    /// The width and height of a shared texture. Images that no longer fit keep their own texture.
    pub atlas_size: u32,
}

impl Default for UiIconAtlasPlugin {
    fn default() -> Self {
        Self {
            max_icon_size: 128,
            atlas_size: 1024,
        }
    }
}

impl Plugin for UiIconAtlasPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(UiIconAtlas::new(self.max_icon_size, self.atlas_size))
            .add_systems(
                PostUpdate,
                // The change to the shared texture has to be announced in the frame that first
                // draws from it.
                update_icon_atlas.before(AssetEventSystems),
            );
    }
}

/// Where each small UI image lies in the shared textures.
#[derive(Resource)]
pub struct UiIconAtlas {
    max_icon_size: u32,
    atlas_size: u32,
    pages: Vec<Page>,
    icons: HashMap<AssetId<Image>, Icon>,
    /// Visible icons waiting for their pixels or for a free place.
    waiting: HashSet<AssetId<Image>>,
}

/// One shared texture, for images of one format and sampler.
struct Page {
    format: TextureFormat,
    sampler: ImageSampler,
    texture: Handle<Image>,
    builder: DynamicTextureAtlasBuilder,
}

struct Icon {
    page: usize,
    slot: AtlasSlot,
}

impl Icon {
    /// The place of the picture itself, without its border.
    fn rect(&self) -> Rect {
        self.slot.rect().inflate(-(BORDER as i32)).as_rect()
    }
}

fn same_sampler(a: &ImageSampler, b: &ImageSampler) -> bool {
    match (a, b) {
        (ImageSampler::Descriptor(a), ImageSampler::Descriptor(b)) => {
            let mut a = a.as_wgpu();
            let mut b = b.as_wgpu();
            a.label = None;
            b.label = None;
            a == b
        }
        _ => a == b,
    }
}

impl UiIconAtlas {
    fn new(max_icon_size: u32, atlas_size: u32) -> Self {
        assert!(
            max_icon_size + 2 * BORDER <= atlas_size,
            "an icon of the largest size has to fit into the UI icon atlas"
        );
        Self {
            max_icon_size,
            atlas_size,
            pages: Vec::new(),
            icons: HashMap::default(),
            waiting: HashSet::default(),
        }
    }

    /// The shared texture that holds `image`, and where `source` (or the whole image) lies in it.
    pub(crate) fn locate(
        &self,
        image: AssetId<Image>,
        source: Option<Rect>,
    ) -> Option<(AssetId<Image>, Rect)> {
        let icon = self.icons.get(&image)?;
        let place = icon.rect();
        let rect = match source {
            Some(source) => Rect {
                min: place.min + source.min,
                max: place.min + source.max,
            },
            None => place,
        };
        // A source that reaches over the edge of its image would show the neighbors.
        (place.contains(rect.min) && place.contains(rect.max))
            .then(|| (self.pages[icon.page].texture.id(), rect))
    }

    fn accepts(&self, id: AssetId<Image>, image: &Image) -> bool {
        let descriptor = &image.texture_descriptor;
        let size = descriptor.size;
        // The border needs at least one source pixel in each direction.
        if size.width == 0 || size.height == 0 || size.width.max(size.height) > self.max_icon_size {
            return false;
        }
        let clamps = match &image.sampler {
            ImageSampler::Default => true,
            ImageSampler::Descriptor(sampler) => {
                sampler.address_mode_u == ImageAddressMode::ClampToEdge
                    && sampler.address_mode_v == ImageAddressMode::ClampToEdge
            }
        };
        let byte_count = descriptor
            .format
            .pixel_size()
            .map(|pixel| pixel * (size.width * size.height) as usize);
        // The UI treats the default image as "no texture".
        id != AssetId::default()
            && id != TRANSPARENT_IMAGE_HANDLE.id()
            && clamps
            && size.depth_or_array_layers == 1
            && descriptor.dimension == TextureDimension::D2
            && descriptor.mip_level_count == 1
            && descriptor.sample_count == 1
            && image.texture_view_descriptor.is_none()
            && !descriptor
                .usage
                .intersects(TextureUsages::RENDER_ATTACHMENT | TextureUsages::STORAGE_BINDING)
            && image
                .data
                .as_ref()
                .is_some_and(|data| byte_count.is_ok_and(|count| count == data.len()))
    }

    /// Copies an image into a shared texture. Returns whether it has a place now.
    fn insert(&mut self, id: AssetId<Image>, images: &mut Assets<Image>) -> bool {
        let Some(image) = images.get(id) else {
            if id != AssetId::default() && id != TRANSPARENT_IMAGE_HANDLE.id() {
                self.waiting.insert(id);
            }
            return false;
        };
        if !self.accepts(id, image) {
            return false;
        }
        let format = image.texture_descriptor.format;
        let framed = with_border(image);
        let page = self
            .pages
            .iter()
            .position(|page| page.format == format && same_sampler(&page.sampler, &image.sampler));
        let page = match page {
            Some(page) => page,
            None => {
                let size = UVec2::splat(self.atlas_size);
                let sampler = image.sampler.clone();
                let mut texture = new_image(
                    size,
                    vec![0; framed.pixel_size * size.element_product() as usize],
                    format,
                );
                texture.sampler = sampler.clone();
                self.pages.push(Page {
                    format,
                    sampler,
                    texture: images.add(texture),
                    // Each picture brings its own border.
                    builder: DynamicTextureAtlasBuilder::new(size, 0),
                });
                self.pages.len() - 1
            }
        };
        let Page {
            texture, builder, ..
        } = &mut self.pages[page];
        let Some(mut texture) = images.get_mut(texture.id()) else {
            return false;
        };
        // A failed try must not upload the texture again.
        let Ok(slot) = builder.insert(&framed.image, texture.bypass_change_detection()) else {
            self.waiting.insert(id);
            return false;
        };
        texture.into_inner();
        self.icons.insert(id, Icon { page, slot });
        true
    }

    /// Copies a changed image over its old pixels. Returns `false` if it no longer fits there.
    fn replace(&mut self, id: AssetId<Image>, images: &mut Assets<Image>) -> bool {
        let Some(image) = images.get(id).filter(|image| self.accepts(id, image)) else {
            return false;
        };
        let Some(icon) = self.icons.get(&id) else {
            return false;
        };
        let Page {
            format,
            sampler,
            texture,
            builder,
        } = &mut self.pages[icon.page];
        if image.texture_descriptor.format != *format
            || !same_sampler(sampler, &image.sampler)
            || image.size().as_vec2() != icon.rect().size()
        {
            return false;
        }
        let framed = with_border(image);
        images.get_mut(texture.id()).is_some_and(|mut texture| {
            builder
                .replace(&icon.slot, &framed.image, &mut texture)
                .is_ok()
        })
    }

    /// Frees the place of an image. Returns whether it had one.
    fn remove(&mut self, id: AssetId<Image>) -> bool {
        self.waiting.remove(&id);
        let Some(icon) = self.icons.remove(&id) else {
            return false;
        };
        self.pages[icon.page].builder.remove(icon.slot);
        true
    }
}

/// An image with [`BORDER`] copies of its edge pixels around it.
struct Framed {
    image: Image,
    pixel_size: usize,
}

/// `image` has to be one that [`UiIconAtlas::accepts`].
fn with_border(image: &Image) -> Framed {
    let format = image.texture_descriptor.format;
    let pixel_size = format.pixel_size().unwrap_or_default();
    let source = image.data.as_deref().unwrap_or_default();
    let size = image.size();
    let framed_size = size + 2 * BORDER;
    let mut data = Vec::with_capacity(pixel_size * framed_size.element_product() as usize);
    for y in 0..framed_size.y {
        let row = y.saturating_sub(BORDER).min(size.y - 1) * size.x;
        for x in 0..framed_size.x {
            let pixel = (row + x.saturating_sub(BORDER).min(size.x - 1)) as usize * pixel_size;
            data.extend_from_slice(&source[pixel..pixel + pixel_size]);
        }
    }
    Framed {
        image: new_image(framed_size, data, format),
        pixel_size,
    }
}

fn new_image(size: UVec2, data: Vec<u8>, format: TextureFormat) -> Image {
    Image::new(
        Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        format,
        RenderAssetUsages::default(),
    )
}

/// Keeps the shared textures in step with the images that the UI shows.
fn update_icon_atlas(
    mut atlas: ResMut<UiIconAtlas>,
    mut images: ResMut<Assets<Image>>,
    mut events: MessageReader<AssetEvent<Image>>,
    mut nodes: ParamSet<(Query<&ImageNode, Changed<ImageNode>>, Query<&mut ImageNode>)>,
) {
    // Nodes that show these images have to be extracted again.
    let mut moved = HashSet::<AssetId<Image>>::default();
    let mut retry = HashSet::<AssetId<Image>>::default();

    for event in events.read() {
        match *event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } if atlas.waiting.remove(&id) => {
                retry.insert(id);
            }
            AssetEvent::Modified { id } => {
                if atlas.icons.contains_key(&id) && !atlas.replace(id, &mut images) {
                    atlas.remove(id);
                    atlas.insert(id, &mut images);
                    moved.insert(id);
                }
            }
            AssetEvent::Removed { id } => {
                retry.remove(&id);
                if atlas.remove(id) {
                    moved.insert(id);
                }
            }
            AssetEvent::Unused { id } => {
                atlas.waiting.remove(&id);
                retry.remove(&id);
            }
            _ => {}
        }
    }

    // So far only an image that gave up its slot can have moved. Retry the
    // waiting images in the existing pass over live nodes, once per image.
    if !moved.is_empty() {
        retry.extend(atlas.waiting.drain());
    }
    for node in &nodes.p0() {
        let id = node.image.id();
        if !node.image_mode.uses_slices()
            && !atlas.icons.contains_key(&id)
            && !atlas.waiting.contains(&id)
            && !retry.contains(&id)
            && atlas.insert(id, &mut images)
        {
            moved.insert(id);
        }
    }

    if !moved.is_empty() || !retry.is_empty() {
        for mut node in &mut nodes.p1() {
            let id = node.image.id();
            if !retry.is_empty()
                && !node.image_mode.uses_slices()
                && retry.remove(&id)
                && atlas.insert(id, &mut images)
            {
                moved.insert(id);
            }
            if moved.contains(&id) {
                node.set_changed();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::message::Messages;
    use bevy_ui::widget::NodeImageMode;

    const FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;

    /// A world whose shared texture has room for four 10x10 icons with their borders.
    fn world() -> World {
        let mut world = World::new();
        world.insert_resource(UiIconAtlas::new(16, 28));
        world.init_resource::<Assets<Image>>();
        world.init_resource::<Messages<AssetEvent<Image>>>();
        world
    }

    fn icon(size: u32, shade: u8) -> Image {
        let data = vec![shade; (size * size * 4) as usize];
        new_image(UVec2::splat(size), data, FORMAT)
    }

    fn show(world: &mut World, image: Image) -> Handle<Image> {
        let handle = world.resource_mut::<Assets<Image>>().add(image);
        world.spawn(ImageNode::new(handle.clone()));
        handle
    }

    fn update(world: &mut World) {
        world.run_system_cached(update_icon_atlas).unwrap();
    }

    fn locate(world: &World, image: &Handle<Image>) -> Option<(AssetId<Image>, Rect)> {
        world.resource::<UiIconAtlas>().locate(image.id(), None)
    }

    /// The first byte of the pixel `offset` away from the top left corner of an icon.
    fn shade(world: &World, image: &Handle<Image>, offset: i32) -> u8 {
        let (texture, rect) = locate(world, image).unwrap();
        let texture = world.resource::<Assets<Image>>().get(texture).unwrap();
        let position = rect.min.as_ivec2() + offset;
        let pixel = position.y * texture.width() as i32 + position.x;
        texture.data.as_ref().unwrap()[pixel as usize * 4]
    }

    #[test]
    fn small_images_share_a_texture() {
        let mut world = world();
        let first = show(&mut world, icon(10, 1));
        let second = show(&mut world, icon(10, 2));
        let large = show(&mut world, icon(17, 3));
        let mut repeating = icon(10, 4);
        let ImageSampler::Descriptor(mut sampler) = ImageSampler::linear() else {
            unreachable!()
        };
        sampler.address_mode_u = ImageAddressMode::Repeat;
        repeating.sampler = ImageSampler::Descriptor(sampler);
        let repeating = show(&mut world, repeating);
        let tiled = world.resource_mut::<Assets<Image>>().add(icon(10, 5));
        world.spawn(
            ImageNode::new(tiled.clone()).with_mode(NodeImageMode::Tiled {
                tile_x: true,
                tile_y: true,
                stretch_value: 1.0,
            }),
        );
        let mut nearest = icon(10, 6);
        nearest.sampler = ImageSampler::nearest();
        let nearest = show(&mut world, nearest);
        update(&mut world);

        let (texture, first_rect) = locate(&world, &first).unwrap();
        let (second_texture, second_rect) = locate(&world, &second).unwrap();
        assert_eq!(texture, second_texture);
        assert!(first_rect.intersect(second_rect).is_empty());
        assert_ne!(locate(&world, &nearest).unwrap().0, texture);
        for own_texture in [&large, &repeating, &tiled] {
            assert_eq!(locate(&world, own_texture), None);
        }

        // The border repeats the edge.
        for (image, value) in [(&first, 1), (&second, 2)] {
            for offset in [-2, 0, 9, 11] {
                assert_eq!(shade(&world, image, offset), value);
            }
        }
    }

    #[test]
    fn part_of_an_image() {
        let mut world = world();
        let image = show(&mut world, icon(10, 1));
        update(&mut world);
        let (_, whole) = locate(&world, &image).unwrap();
        let atlas = world.resource::<UiIconAtlas>();
        let part = Rect::new(2.0, 3.0, 10.0, 10.0);
        let (_, found) = atlas.locate(image.id(), Some(part)).unwrap();
        assert_eq!(found.min, whole.min + part.min);
        assert_eq!(found.max, whole.max);
        let too_wide = Rect::new(2.0, 3.0, 11.0, 10.0);
        assert_eq!(atlas.locate(image.id(), Some(too_wide)), None);
    }

    #[test]
    fn changed_image_is_copied_again() {
        let mut world = world();
        let image = show(&mut world, icon(10, 1));
        update(&mut world);
        let place = locate(&world, &image);

        let id = image.id();
        let change = |world: &mut World, new: Image| {
            *world
                .resource_mut::<Assets<Image>>()
                .get_mut(id)
                .unwrap()
                .into_inner() = new;
            world.write_message(AssetEvent::Modified { id });
            update(world);
        };
        change(&mut world, icon(10, 7));
        assert_eq!(locate(&world, &image), place);
        assert_eq!(shade(&world, &image, -2), 7);

        // Another size needs another place.
        change(&mut world, icon(12, 8));
        assert_eq!(locate(&world, &image).unwrap().1.width(), 12.0);
        assert_eq!(shade(&world, &image, 13), 8);

        // Too large for the atlas now.
        change(&mut world, icon(17, 9));
        assert_eq!(locate(&world, &image), None);
    }

    #[test]
    fn removed_image_frees_its_place() {
        let mut world = world();
        let icons: Vec<_> = (0..4)
            .map(|shade| show(&mut world, icon(10, shade)))
            .collect();
        update(&mut world);
        let freed = locate(&world, &icons[2]).unwrap();

        let id = icons[2].id();
        world.resource_mut::<Assets<Image>>().remove(id);
        world.write_message(AssetEvent::Removed { id });
        let next = show(&mut world, icon(10, 9));
        update(&mut world);
        assert_eq!(locate(&world, &icons[2]), None);
        assert_eq!(locate(&world, &next), Some(freed));
        assert_eq!(shade(&world, &next, 0), 9);
    }

    #[test]
    fn empty_images_have_no_edge_to_copy() {
        let mut world = world();
        for size in [UVec2::new(0, 10), UVec2::new(10, 0)] {
            show(&mut world, new_image(size, Vec::new(), FORMAT));
        }
        update(&mut world);
        assert!(world.resource::<UiIconAtlas>().pages.is_empty());
    }

    #[test]
    fn an_inventory_loaded_after_its_nodes_uses_one_texture() {
        let mut world = world();
        world.insert_resource(UiIconAtlas::new(32, 512));
        let handles: Vec<_> = (0..200)
            .map(|_| {
                let handle = world.resource::<Assets<Image>>().reserve_handle();
                world.spawn(ImageNode::new(handle.clone()));
                handle
            })
            .collect();
        update(&mut world);
        assert!(world.resource::<UiIconAtlas>().pages.is_empty());
        for (index, handle) in handles.iter().enumerate() {
            let id = handle.id();
            world
                .resource_mut::<Assets<Image>>()
                .insert(id, icon(24, index as u8))
                .unwrap();
            world.write_message(AssetEvent::Added { id });
        }
        update(&mut world);
        let (page, _) = locate(&world, &handles[0]).unwrap();
        for (index, handle) in handles.iter().enumerate() {
            assert_eq!(locate(&world, handle).unwrap().0, page);
            assert_eq!(shade(&world, handle, 0), index as u8);
        }
    }

    #[test]
    fn a_waiting_image_can_switch_to_a_different_sampler() {
        let mut world = world();
        for i in 0..4 {
            show(&mut world, icon(10, i));
        }
        update(&mut world);
        let waiting = show(&mut world, icon(10, 7));
        update(&mut world);
        assert!(locate(&world, &waiting).is_none());
        let id = waiting.id();
        let mut nearest = icon(10, 8);
        nearest.sampler = ImageSampler::nearest();
        world
            .resource_mut::<Assets<Image>>()
            .insert(id, nearest)
            .unwrap();
        world.write_message(AssetEvent::Modified { id });
        update(&mut world);
        assert_eq!(shade(&world, &waiting, 0), 8);
    }

    #[test]
    fn an_unchanged_icon_takes_the_freed_slot() {
        let mut world = world();
        let icons: Vec<_> = (0..4)
            .map(|shade| show(&mut world, icon(10, shade)))
            .collect();
        update(&mut world);
        let freed = locate(&world, &icons[2]).unwrap();

        let gone = world.resource_mut::<Assets<Image>>().add(icon(10, 8));
        let node = world.spawn(ImageNode::new(gone.clone())).id();
        let waiting = show(&mut world, icon(10, 9));
        update(&mut world);
        assert_eq!(locate(&world, &waiting), None);
        assert_eq!(world.resource::<UiIconAtlas>().waiting.len(), 2);

        world.despawn(node);
        let id = icons[2].id();
        world.resource_mut::<Assets<Image>>().remove(id);
        world.write_message(AssetEvent::Removed { id });
        update(&mut world);
        assert_eq!(locate(&world, &gone), None);
        assert_eq!(locate(&world, &waiting), Some(freed));
        assert_eq!(shade(&world, &waiting, -2), 9);
        assert!(world.resource::<UiIconAtlas>().waiting.is_empty());
    }

    #[test]
    fn sampler_labels_do_not_split_an_inventory_across_textures() {
        let mut world = world();
        world.insert_resource(UiIconAtlas::new(12, 128));
        let named = |shade: u8, name: String| {
            let mut image = icon(12, shade);
            let mut sampler = bevy_image::ImageSamplerDescriptor::linear();
            sampler.label = Some(name);
            image.sampler = ImageSampler::Descriptor(sampler);
            image
        };
        let icons: Vec<_> = (0..64)
            .map(|n| show(&mut world, named(n, format!("item-{n}"))))
            .collect();
        update(&mut world);
        let id = icons[0].id();
        let initial = locate(&world, &icons[0]).unwrap();
        world
            .resource_mut::<Assets<Image>>()
            .insert(id, named(127, "upgraded".into()))
            .unwrap();
        world.write_message(AssetEvent::Modified { id });
        update(&mut world);
        let pages: HashSet<_> = icons.iter().map(|h| locate(&world, h).unwrap().0).collect();
        for (i, h) in icons.iter().enumerate() {
            assert_eq!(shade(&world, h, 0), if i == 0 { 127 } else { i as u8 });
        }
        assert_eq!(pages.len(), 1);
        assert_eq!(locate(&world, &icons[0]), Some(initial));
    }

    #[test]
    fn full_atlas_leaves_images_their_own_texture() {
        let mut world = world();
        let icons: Vec<_> = (0..5)
            .map(|shade| show(&mut world, icon(10, shade)))
            .collect();
        update(&mut world);
        let placed = |world: &World| {
            icons
                .iter()
                .filter(|icon| locate(world, icon).is_some())
                .count()
        };
        assert_eq!(placed(&world), 4);
        for (value, icon) in icons.iter().enumerate() {
            if locate(&world, icon).is_some() {
                assert_eq!(shade(&world, icon, 0), value as u8);
            }
        }
    }
}
