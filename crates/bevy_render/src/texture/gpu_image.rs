use crate::{
    render_asset::{AssetExtractionError, PrepareAssetError, RenderAsset},
    render_resource::{DefaultImageSampler, Sampler, Texture, TextureView},
    renderer::{RenderDevice, RenderQueue},
};
use bevy_asset::{AssetId, RenderAssetUsages};
use bevy_ecs::system::{lifetimeless::SRes, SystemParamItem};
use bevy_image::{Image, ImageSampler};
use bevy_log::warn;
use bevy_math::{AspectRatio, UVec2};
use wgpu::{Extent3d, TexelCopyBufferLayout, TextureFormat, TextureUsages};
use wgpu_types::{TextureDescriptor, TextureViewDescriptor};

/// The GPU-representation of an [`Image`].
/// Consists of the [`Texture`], its [`TextureView`] and the corresponding [`Sampler`], and the texture's size.
#[derive(Debug, Clone)]
pub struct GpuImage {
    pub texture: Texture,
    pub texture_view: TextureView,
    pub sampler: Sampler,
    pub texture_descriptor: TextureDescriptor<Option<&'static str>, &'static [TextureFormat]>,
    pub texture_view_descriptor: Option<TextureViewDescriptor<Option<&'static str>>>,
    pub had_data: bool,
}

impl RenderAsset for GpuImage {
    type SourceAsset = Image;
    type Param = (
        SRes<RenderDevice>,
        SRes<RenderQueue>,
        SRes<DefaultImageSampler>,
    );

    #[inline]
    fn asset_usage(image: &Self::SourceAsset) -> RenderAssetUsages {
        image.asset_usage
    }

    fn take_gpu_data(
        source: &mut Self::SourceAsset,
        previous_gpu_asset: Option<&Self>,
    ) -> Result<Self::SourceAsset, AssetExtractionError> {
        let data = source.data.take();

        // check if this image originally had data and no longer does, that implies it
        // has already been extracted
        let valid_upload = data.is_some() || previous_gpu_asset.is_none_or(|prev| !prev.had_data);

        valid_upload
            .then(|| Self::SourceAsset {
                data,
                ..source.clone()
            })
            .ok_or(AssetExtractionError::AlreadyExtracted)
    }

    #[inline]
    fn byte_len(image: &Self::SourceAsset) -> Option<usize> {
        image.data.as_ref().map(Vec::len)
    }

    /// Converts the extracted image into a [`GpuImage`].
    fn prepare_asset(
        image: Self::SourceAsset,
        _: AssetId<Self::SourceAsset>,
        (render_device, render_queue, default_sampler): &mut SystemParamItem<Self::Param>,
        previous_asset: Option<&Self>,
    ) -> Result<Self, PrepareAssetError<Self::SourceAsset>> {
        let had_data = image.data.is_some();
        let texture = if let Some(prev) = previous_asset
            && prev.texture_descriptor == image.texture_descriptor
            && (!had_data
                || prev
                    .texture_descriptor
                    .usage
                    .contains(TextureUsages::COPY_DST))
            && let Some(block_bytes) = image.texture_descriptor.format.block_copy_size(None)
        {
            if let Some(ref data) = image.data {
                update_texture(render_queue, &prev.texture, &image, block_bytes, data);
            }

            if !image.copy_on_resize {
                // TODO else could clear here? probably not necessary as textures without data are only useful as render
                // targets and will normally be overwritten immediately anyway
            }

            // reuse previous texture
            prev.texture.clone()
        } else if let Some(ref data) = image.data {
            render_device.create_texture_with_data(
                render_queue,
                &image.texture_descriptor,
                image.data_order,
                data,
            )
        } else {
            let new_texture = render_device.create_texture(&image.texture_descriptor);
            if image.copy_on_resize {
                if let Some(previous) = previous_asset {
                    let mut command_encoder =
                        render_device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("copy_image_on_resize"),
                        });
                    let copy_size = Extent3d {
                        width: image
                            .texture_descriptor
                            .size
                            .width
                            .min(previous.texture_descriptor.size.width),
                        height: image
                            .texture_descriptor
                            .size
                            .height
                            .min(previous.texture_descriptor.size.height),
                        depth_or_array_layers: image
                            .texture_descriptor
                            .size
                            .depth_or_array_layers
                            .min(previous.texture_descriptor.size.depth_or_array_layers),
                    };

                    command_encoder.copy_texture_to_texture(
                        previous.texture.as_image_copy(),
                        new_texture.as_image_copy(),
                        copy_size,
                    );
                    render_queue.submit([command_encoder.finish()]);
                } else {
                    warn!("No previous asset to copy from for image: {:?}", image);
                }
            }
            new_texture
        };

        let texture_view = if let Some(prev) = previous_asset.as_ref()
            && prev.texture_descriptor == image.texture_descriptor
            && prev
                .texture_descriptor
                .usage
                .contains(TextureUsages::COPY_DST)
            && prev.texture_view_descriptor == image.texture_view_descriptor
        {
            prev.texture_view.clone()
        } else {
            image
                .texture_view_descriptor
                .as_ref()
                .map(|desc| texture.create_view(desc))
                .unwrap_or_else(|| texture.create_view(&TextureViewDescriptor::default()))
        };
        let sampler = match image.sampler {
            ImageSampler::Default => (***default_sampler).clone(),
            ImageSampler::Descriptor(descriptor) => {
                render_device.create_sampler(&descriptor.as_wgpu())
            }
        };

        Ok(GpuImage {
            texture,
            texture_view,
            sampler,
            texture_descriptor: image.texture_descriptor,
            texture_view_descriptor: image.texture_view_descriptor,
            had_data,
        })
    }
}

fn update_texture(
    queue: &RenderQueue,
    texture: &Texture,
    image: &Image,
    block_bytes: u32,
    mut data: &[u8],
) {
    let desc = &image.texture_descriptor;
    let (width, height) = desc.format.block_dimensions();
    let groups = if desc.mip_level_count > 1
        && image.data_order == wgpu_types::TextureDataOrder::LayerMajor
    {
        desc.array_layer_count()
    } else {
        1
    };
    for layer in 0..groups {
        for mip in 0..desc.mip_level_count {
            let mut size = desc
                .size
                .mip_level_size(mip, desc.dimension)
                .physical_size(desc.format);
            if groups > 1 {
                size.depth_or_array_layers = 1;
            }
            let row = size.width / width * block_bytes;
            let rows = size.height / height;
            let len = row as usize * rows as usize * size.depth_or_array_layers as usize;
            let (bytes, rest) = data.split_at(len);
            let mut target = texture.as_image_copy();
            target.origin.z = layer;
            target.mip_level = mip;
            queue.write_texture(
                target,
                bytes,
                TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(rows),
                },
                size,
            );
            data = rest;
        }
    }
}

impl GpuImage {
    /// Returns the aspect ratio (width / height) of a 2D image.
    #[inline]
    pub fn aspect_ratio(&self) -> AspectRatio {
        AspectRatio::try_from_pixels(
            self.texture_descriptor.size.width,
            self.texture_descriptor.size.height,
        )
        .expect(
            "Failed to calculate aspect ratio: Image dimensions must be positive, non-zero values",
        )
    }

    /// Returns the size of a 2D image.
    #[inline]
    pub fn size_2d(&self) -> UVec2 {
        UVec2::new(
            self.texture_descriptor.size.width,
            self.texture_descriptor.size.height,
        )
    }

    /// Gets the view format of this image.
    /// If the view format is not explicitly provided, falls back to the base image format
    #[inline]
    pub fn view_format(&self) -> TextureFormat {
        self.texture_view_descriptor
            .as_ref()
            .and_then(|view_desc| view_desc.format)
            .unwrap_or(self.texture_descriptor.format)
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use bevy_ecs::{system::SystemState, world::World};
    use bevy_platform::future::block_on;
    use wgpu::{TextureDimension, TextureViewDimension};
    use wgpu_types::TextureDataOrder;

    fn read(device: &RenderDevice, queue: &RenderQueue, gpu: &GpuImage) -> Vec<u8> {
        let desc = &gpu.texture_descriptor;
        let mut encoder = device.create_command_encoder(&Default::default());
        let mut offset = 0;
        let mut spans = Vec::new();
        let stride = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: u64::from(stride * desc.size.height * desc.size.depth_or_array_layers * 2),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        for mip in 0..desc.mip_level_count {
            let size = desc.mip_level_size(mip).unwrap().physical_size(desc.format);
            let (block_width, block_height) = desc.format.block_dimensions();
            let rows = size.height / block_height;
            let mut source = gpu.texture.as_image_copy();
            source.mip_level = mip;
            encoder.copy_texture_to_buffer(
                source,
                wgpu::TexelCopyBufferInfo {
                    buffer: &buffer,
                    layout: TexelCopyBufferLayout {
                        offset: u64::from(offset),
                        bytes_per_row: Some(stride),
                        rows_per_image: Some(rows),
                    },
                },
                size,
            );
            let bytes = size.width / block_width * desc.format.block_copy_size(None).unwrap();
            for _ in 0..rows * size.depth_or_array_layers {
                spans.push(offset as usize..(offset + bytes) as usize);
                offset += stride;
            }
        }
        queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |result| result.unwrap());
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let mapped = slice.get_mapped_range().unwrap();
        spans
            .into_iter()
            .flat_map(|span| mapped[span].iter().copied())
            .collect()
    }

    #[test]
    fn same_size_reload() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let Ok(adapter) = block_on(instance.request_adapter(&Default::default())) else {
            eprintln!("No graphics adapter available for texture readback");
            return;
        };
        eprintln!("Texture readback on {:?}", adapter.get_info());
        let bc = adapter.features() & wgpu::Features::TEXTURE_COMPRESSION_BC;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: bc,
            ..Default::default()
        }))
        .unwrap();
        let device = RenderDevice::from(device);
        let queue = RenderQueue::new(queue);
        let mut world = World::new();
        world.insert_resource(DefaultImageSampler(
            device.create_sampler(&Default::default()),
        ));
        world.insert_resource(device.clone());
        world.insert_resource(queue.clone());
        let mut state = SystemState::<<GpuImage as RenderAsset>::Param>::new(&mut world);
        let mut param = state.get_mut(&mut world).unwrap();
        let mut prepare = |image, prev: Option<&GpuImage>| {
            GpuImage::prepare_asset(image, AssetId::default(), &mut param, prev).unwrap()
        };
        use TextureDataOrder::{LayerMajor, MipMajor};
        use TextureDimension::{D2, D3};
        use TextureFormat::{Bc7RgbaUnormSrgb, R8Unorm, Rgba16Float};
        let mut cases = vec![
            (D2, 6, 3, LayerMajor, Rgba16Float),
            (D2, 2, 3, MipMajor, R8Unorm),
            (D3, 4, 3, LayerMajor, R8Unorm),
            (D2, 2, 1, LayerMajor, R8Unorm),
        ];
        if !bc.is_empty() {
            cases.extend([LayerMajor, MipMajor].map(|order| (D2, 2, 3, order, Bc7RgbaUnormSrgb)));
        }
        for (dimension, layers, levels, order, format) in cases {
            let size = Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: layers,
            };
            let mut image = Image::new_uninit(size, dimension, format, RenderAssetUsages::all());
            image.data_order = order;
            image.texture_descriptor.mip_level_count = levels;
            if layers == 6 {
                image.texture_view_descriptor = Some(TextureViewDescriptor {
                    dimension: Some(TextureViewDimension::Cube),
                    ..Default::default()
                });
            }
            let bytes = (0..levels)
                .map(|m| {
                    let s = size.mip_level_size(m, dimension).physical_size(format);
                    let (w, h) = format.block_dimensions();
                    (s.width / w)
                        * (s.height / h)
                        * s.depth_or_array_layers
                        * format.block_copy_size(None).unwrap()
                })
                .sum::<u32>() as usize;
            image.data = Some(vec![0; bytes]);
            let old = prepare(image.clone(), None);
            image.data = Some((0..bytes).map(|i| (i % 251 + 1) as u8).collect());
            let fresh = prepare(image.clone(), None);
            let reloaded = prepare(image, Some(&old));
            assert_eq!(old.texture.id(), reloaded.texture.id());
            assert_eq!(old.texture_view.id(), reloaded.texture_view.id());
            let expected = read(&device, &queue, &fresh);
            let actual = read(&device, &queue, &reloaded);
            assert_eq!(expected.len(), bytes);
            assert_eq!(actual.len(), bytes);
            assert!(expected.iter().all(|b| *b != 0));
            assert_eq!(actual, expected, "{format:?} {dimension:?} {order:?}");
            eprintln!("{format:?} {dimension:?} {layers} slices {levels} levels {order:?}: {bytes} bytes match");
        }
    }
}
