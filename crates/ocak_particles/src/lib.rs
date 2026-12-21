//! Fixed-capacity GPU emitters. Positions, velocities, radii and acceleration use world units.

use bytemuck::{Pod, Zeroable};
use std::num::NonZeroU32;

#[derive(Clone, Debug)]
pub struct Emitter {
    pub capacity: NonZeroU32,
    pub seed: u32,
    pub rate: f64,
    pub origin: [f32; 3],
    pub extent: [f32; 3],
    pub velocity: [f32; 3],
    pub spread: [f32; 3],
    pub lifetime: [f32; 2],
    pub gravity: [f32; 3],
    pub drag: f32,
    pub turbulence: f32,
    pub bounce: f32,
    /// Radius and linear RGBA at birth, half life and death.
    pub radius: [f32; 3],
    pub color: [[f32; 4]; 3],
    /// Seconds of motion represented by the billboard along its velocity.
    pub stretch: f32,
    pub emissive: bool,
    pub points: bool,
}

/// Derive a repeatable, independent emitter seed from a scene seed and stream number.
pub fn stream_seed(scene_seed: u32, stream: u32) -> u32 {
    let v = scene_seed.wrapping_add(stream.wrapping_mul(0x9e3779b9));
    let v = (v ^ (v >> 16)).wrapping_mul(0x7feb352d);
    let v = (v ^ (v >> 15)).wrapping_mul(0x846ca68b);
    v ^ (v >> 16)
}

impl Default for Emitter {
    fn default() -> Self {
        Self {
            capacity: NonZeroU32::new(4096).unwrap(),
            seed: 17,
            rate: 350.,
            origin: [0., 0.2, 0.],
            extent: [0.2; 3],
            velocity: [0., 2., 0.],
            spread: [0.5; 3],
            lifetime: [1., 2.],
            gravity: [0.; 3],
            drag: 0.1,
            turbulence: 1.,
            bounce: 0.4,
            radius: [0.04, 0.12, 0.2],
            color: [[1., 1., 1., 0.3], [1., 1., 1., 0.2], [1., 1., 1., 0.]],
            stretch: 0.,
            emissive: false,
            points: false,
        }
    }
}

#[derive(Default)]
pub struct SpawnClock {
    fraction: f64,
    cursor: u32,
    generation: u32,
}

impl SpawnClock {
    /// Returns first pool slot, birth count and first serial number.
    pub fn advance(&mut self, capacity: NonZeroU32, rate: f64, dt: f32, burst: u32) -> [u32; 3] {
        let n = capacity.get();
        let demand = self.fraction + rate.max(0.) * f64::from(dt.max(0.));
        self.fraction = demand.fract();
        let count = (demand as u32).saturating_add(burst).min(n);
        let batch = [self.cursor, count, self.generation];
        self.cursor = ((u64::from(self.cursor) + u64::from(count)) % u64::from(n)) as u32;
        self.generation = self.generation.wrapping_add(count);
        batch
    }
}

pub fn sample_curve(keys: [f32; 3], age: f32) -> f32 {
    let t = age.clamp(0., 1.) * 2.;
    let i = usize::from(t >= 1.);
    keys[i] + (keys[i + 1] - keys[i]) * (t - i as f32)
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct View {
    pub clip_from_world: [[f32; 4]; 4],
    pub world_from_clip: [[f32; 4]; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
    pub sun_direction: [f32; 4],
    pub sunlight: [f32; 4],
    pub ambient: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Parameters {
    view: View,
    birth: [u32; 4],
    origin: [f32; 4],
    extent: [f32; 4],
    velocity: [f32; 4],
    spread: [f32; 4],
    gravity: [f32; 4],
    motion: [f32; 4],
    radius: [f32; 4],
    color: [[f32; 4]; 3],
}

mod sort;
pub struct ParticlePool {
    sort: Option<sort::AlphaSort>,
    state: wgpu::Buffer,
    params: wgpu::Buffer,
    compute: wgpu::ComputePipeline,
    render: wgpu::RenderPipeline,
    capacity: NonZeroU32,
    points: bool,
    clock: SpawnClock,
    time: f32,
}

fn pack(v: [f32; 3], w: f32) -> [f32; 4] {
    [v[0], v[1], v[2], w]
}

impl ParticlePool {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat, emitter: &Emitter) -> Self {
        use wgpu::*;
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Ocak particles"),
            source: ShaderSource::Wgsl(include_str!("particles.wgsl").into()),
        });
        let compute = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("Simulate particles"),
            layout: None,
            module: &shader,
            entry_point: Some("simulate"),
            compilation_options: Default::default(),
            cache: None,
        });
        let render = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Draw soft particles"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some(if emitter.points { "point" } else { "billboard" }),
                compilation_options: Default::default(),
                buffers: &[Some(VertexBufferLayout {
                    array_stride: 32,
                    step_mode: VertexStepMode::Instance,
                    attributes: &vertex_attr_array![0 => Float32x4, 1 => Float32x4],
                })],
            },
            primitive: PrimitiveState {
                topology: if emitter.points {
                    PrimitiveTopology::PointList
                } else {
                    PrimitiveTopology::TriangleList
                },
                ..Default::default()
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some(if emitter.points {
                    "point_color"
                } else {
                    "shade"
                }),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multisample: Default::default(),
            depth_stencil: None,
            multiview_mask: None,
            cache: None,
        });
        let buffer = |label, size, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let state = buffer(
            "Particle position, age, velocity and lifetime",
            u64::from(emitter.capacity.get()) * 32,
            BufferUsages::STORAGE | BufferUsages::VERTEX,
        );
        let params = buffer(
            "Particle parameters",
            size_of::<Parameters>() as u64,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let sort = (!emitter.emissive && !emitter.points)
            .then(|| sort::AlphaSort::new(device, emitter.capacity.get(), &params, &state));
        Self {
            state,
            params,
            sort,
            compute,
            render,
            capacity: emitter.capacity,
            points: emitter.points,
            clock: Default::default(),
            time: 0.,
        }
    }

    /// Encode once per submission. Depth is the single-sample, reverse-Z opaque scene depth.
    pub fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        depth: &wgpu::TextureView,
        view: View,
        e: &Emitter,
        dt: f32,
        burst: u32,
        timestamps: Option<&wgpu::QuerySet>,
    ) {
        use wgpu::*;
        let [first, count, serial] = self.clock.advance(self.capacity, e.rate, dt, burst);
        self.time += dt;
        let params = Parameters {
            view,
            birth: [first, count, serial, e.seed],
            origin: pack(e.origin, dt),
            extent: pack(e.extent, e.lifetime[0]),
            velocity: pack(e.velocity, e.lifetime[1]),
            spread: pack(e.spread, e.bounce),
            gravity: pack(e.gravity, e.drag),
            motion: [
                e.turbulence,
                self.time,
                if e.emissive { 1. } else { 0. },
                0.,
            ],
            radius: pack(e.radius, e.stretch),
            color: e.color,
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        let uniform = BindGroupEntry {
            binding: 0,
            resource: self.params.as_entire_binding(),
        };
        let depth_entry = BindGroupEntry {
            binding: 1,
            resource: BindingResource::TextureView(depth),
        };
        let state = BindGroupEntry {
            binding: 2,
            resource: self.state.as_entire_binding(),
        };
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Simulate particles"),
            layout: &self.compute.get_bind_group_layout(0),
            entries: &[uniform.clone(), depth_entry.clone(), state],
        });
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Particle simulation"),
                timestamp_writes: timestamps.map(|query_set| ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_pipeline(&self.compute);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(self.capacity.get().div_ceil(128), 1, 1);
        }
        if let Some(sort) = &self.sort {
            sort.encode(encoder);
        }
        let entries = [uniform, depth_entry];
        let group = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Draw particles"),
            layout: &self.render.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("Particle drawing"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                depth_slice: None,
                ops: Operations {
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                },
            })],
            timestamp_writes: timestamps.map(|query_set| RenderPassTimestampWrites {
                query_set,
                beginning_of_pass_write_index: Some(2),
                end_of_pass_write_index: Some(3),
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.render);
        pass.set_bind_group(0, &group, &[]);
        pass.set_vertex_buffer(
            0,
            self.sort
                .as_ref()
                .map_or(&self.state, |s| &s.ordered)
                .slice(..),
        );
        pass.draw(0..if self.points { 1 } else { 6 }, 0..self.capacity.get());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rate_burst_and_wrap() {
        let mut clock = SpawnClock::default();
        let n = NonZeroU32::new(4).unwrap();
        assert_eq!(clock.advance(n, 2., 0.25, 0), [0, 0, 0]);
        assert_eq!(clock.advance(n, 2., 0.25, 2), [0, 3, 0]);
        assert_eq!(clock.advance(n, 0., 0., 99), [3, 4, 3]);
        assert_eq!(clock.advance(n, 0., 0., 1), [3, 1, 7]);
    }
    #[test]
    fn seeds_repeat_and_streams_differ() {
        let series = |seed| {
            (0..256)
                .map(|stream| stream_seed(seed, stream))
                .collect::<Vec<_>>()
        };
        let first = series(17);
        assert_eq!(first, series(17));
        assert_ne!(first, series(18));
        assert_eq!(
            first
                .into_iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            256
        );
    }
    #[test]
    fn curve_endpoints_and_midpoints() {
        assert_eq!(
            [-1., 0.25, 0.5, 0.75, 2.].map(|t| sample_curve([1., 5., 3.], t)),
            [1., 3., 5., 4., 3.]
        );
    }
}

mod plugin;
pub use plugin::{ParticleCamera, ParticleEffect, ParticlePlugin};
