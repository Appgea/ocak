use wgpu::{util::DeviceExt, *};

/// Sort by reverse depth then by slot. Equal-depth particles keep a repeatable order.
pub(super) struct AlphaSort {
    initial: ComputePipeline,
    merge: ComputePipeline,
    gather: ComputePipeline,
    first: BindGroup,
    stages: Vec<BindGroup>,
    last: BindGroup,
    pub ordered: Buffer,
    groups: u32,
}

#[derive(Clone)]
pub(super) struct SortPipelines {
    initial: ComputePipeline,
    merge: ComputePipeline,
    gather: ComputePipeline,
}

impl SortPipelines {
    pub fn new(device: &Device) -> Self {
        let module = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Sort soft particles"),
            source: ShaderSource::Wgsl(include_str!("sort.wgsl").into()),
        });
        let pipeline = |name| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(name),
                module: &module,
                entry_point: Some(name),
                layout: None,
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let initial = pipeline("initial");
        let merge = pipeline("merge");
        let gather = pipeline("gather");
        Self {
            initial,
            merge,
            gather,
        }
    }
}

impl AlphaSort {
    pub fn new(
        device: &Device,
        capacity: u32,
        params: &Buffer,
        state: &Buffer,
        pipelines: &SortPipelines,
    ) -> Self {
        let padded = capacity.max(128).next_power_of_two();
        let buffer = |label, size, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let keys = buffer(
            "Particle depth and slot",
            u64::from(padded) * 8,
            BufferUsages::STORAGE,
        );
        let ordered = buffer(
            "Particles in draw order",
            u64::from(capacity) * 32,
            BufferUsages::STORAGE | BufferUsages::VERTEX,
        );
        let SortPipelines {
            initial,
            merge,
            gather,
        } = pipelines.clone();
        let bind = |pipe: &ComputePipeline, entries: &[BindGroupEntry]| {
            device.create_bind_group(&BindGroupDescriptor {
                label: Some("Particle sort"),
                layout: &pipe.get_bind_group_layout(0),
                entries,
            })
        };
        fn entry(binding: u32, buffer: &Buffer) -> BindGroupEntry<'_> {
            BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            }
        }
        let first = bind(
            &initial,
            &[entry(0, params), entry(1, state), entry(2, &keys)],
        );
        let last = bind(
            &gather,
            &[entry(1, state), entry(2, &keys), entry(4, &ordered)],
        );
        let mut stages = Vec::new();
        let mut width = 256u32;
        while width <= padded {
            let mut stride = width / 2;
            while stride > 0 {
                let stage = device.create_buffer_init(&util::BufferInitDescriptor {
                    label: Some("Particle merge width and stride"),
                    contents: bytemuck::cast_slice(&[width, stride]),
                    usage: BufferUsages::UNIFORM,
                });
                stages.push(bind(&merge, &[entry(2, &keys), entry(3, &stage)]));
                stride /= 2;
            }
            width *= 2;
        }
        Self {
            initial,
            merge,
            gather,
            first,
            stages,
            last,
            ordered,
            groups: padded / 128,
        }
    }
    pub fn encode(&self, encoder: &mut CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("Particle depth sort"),
            ..Default::default()
        });
        pass.set_pipeline(&self.initial);
        pass.set_bind_group(0, &self.first, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
        pass.set_pipeline(&self.merge);
        for stage in &self.stages {
            pass.set_bind_group(0, stage, &[]);
            pass.dispatch_workgroups(self.groups, 1, 1);
        }
        pass.set_pipeline(&self.gather);
        pass.set_bind_group(0, &self.last, &[]);
        pass.dispatch_workgroups(self.groups, 1, 1);
    }
}
