//! Heat haze. Haze particles add screen offsets to a small texture. One full-screen pass then
//! reads the finished picture through those offsets.

use wgpu::*;

pub const OFFSET_FORMAT: TextureFormat = TextureFormat::Rg16Float;

pub(crate) struct Offsets {
    pub texture: Texture,
    pub view: TextureView,
}

impl Offsets {
    pub fn new(device: &Device, width: u32, height: u32) -> Self {
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("Heat haze offsets"),
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: OFFSET_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        Self { texture, view }
    }
    pub fn size(&self) -> (u32, u32) {
        (self.texture.width(), self.texture.height())
    }
    /// Start of the frame: no bending anywhere.
    pub fn clear(&self, encoder: &mut CommandEncoder) {
        encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Clear heat haze"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &self.view,
                resolve_target: None,
                depth_slice: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::TRANSPARENT),
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
    }
}

pub(crate) struct Resolve {
    pipeline: RenderPipeline,
    sampler: Sampler,
}

impl Resolve {
    pub fn new(device: &Device, format: TextureFormat) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Heat haze resolve"),
            source: ShaderSource::Wgsl(include_str!("haze.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Heat haze resolve"),
            layout: None,
            vertex: VertexState {
                module: &module,
                entry_point: Some("vertex"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            fragment: Some(FragmentState {
                module: &module,
                entry_point: Some("bend"),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        Self { pipeline, sampler }
    }

    pub fn encode(
        &self,
        device: &Device,
        encoder: &mut CommandEncoder,
        source: &TextureView,
        offsets: &Offsets,
        destination: &TextureView,
    ) {
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Heat haze resolve"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(source),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(&self.sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::TextureView(&offsets.view),
                },
            ],
        });
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Heat haze resolve"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: destination,
                resolve_target: None,
                depth_slice: None,
                ops: Operations {
                    load: LoadOp::Clear(Color::BLACK),
                    store: StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..3, 0..1);
    }
}
