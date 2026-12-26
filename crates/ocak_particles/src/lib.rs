//! Fixed-capacity GPU emitters. Positions, velocities, radii and acceleration use world units.
//!
//! Beyond the simulator: flipbook flames with motion-vector blending, self-shadowed smoke,
//! heat haze, flickering emitter lights and a preset library (`Preset`).

use bytemuck::{Pod, Zeroable};
use std::{num::NonZeroU32, sync::Arc};

mod flipbook;
mod haze;
mod light;
mod preset;
pub use flipbook::{generate as generate_flipbook, Flipbook, FlipbookKind};
pub use light::{EmitterLight, FlameEmissive, LightSample};
pub use preset::{Effect, Preset};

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
    /// Extra speed in a random direction at birth, for blasts and shells.
    pub radial: f32,
    /// Heat haze strength as a fraction of image height. Above zero the emitter draws no colour:
    /// it bends the picture behind it instead, and its `color` alpha shapes the bend.
    pub distort: f32,
    /// Smoke self-shadowing. 0 is off. 1 means a particle's alpha is its optical depth.
    pub shadow: f32,
    /// Tint on light scattered by the smoke.
    pub scatter: [f32; 3],
    /// Share of the light that scatters forward, toward a camera looking at the light.
    pub forward: f32,
    /// Flame or blast sprites played over each particle's life.
    pub flipbook: Option<Flipbook>,
    /// Centre and half size of the shadow grid. Derived from the emitter when unset.
    pub volume: Option<([f32; 3], f32)>,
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
            radial: 0.,
            distort: 0.,
            shadow: 0.,
            scatter: [1.; 3],
            forward: 0.,
            flipbook: None,
            volume: None,
        }
    }
}

const GRID: u32 = 32;

impl Emitter {
    /// Centre and half size of the cube that holds this emitter's smoke, in world units.
    pub fn volume_bounds(&self) -> ([f32; 3], f32) {
        if let Some(v) = self.volume {
            return v;
        }
        let life = self.lifetime[1].max(self.lifetime[0]);
        let drag = self.drag.max(0.);
        let travel = |v: f32, g: f32| {
            if drag > 1e-3 {
                g / drag * life + (v - g / drag) * (1. - (-drag * life).exp()) / drag
            } else {
                v * life + 0.5 * g * life * life
            }
        };
        let rmax = self.radius.into_iter().fold(0f32, f32::max);
        let wander = self.turbulence.abs() * 0.35 * life;
        let mut lo = [0f32; 3];
        let mut hi = [0f32; 3];
        for axis in 0..3 {
            let a = travel(self.velocity[axis] - self.spread[axis], self.gravity[axis]);
            let b = travel(self.velocity[axis] + self.spread[axis], self.gravity[axis]);
            let margin = self.extent[axis] + rmax + wander;
            lo[axis] = self.origin[axis] + a.min(b).min(0.) - margin;
            hi[axis] = self.origin[axis] + a.max(b).max(0.) + margin;
        }
        let centre = [0, 1, 2].map(|i| 0.5 * (lo[i] + hi[i]));
        let half = (0..3)
            .map(|i| 0.5 * (hi[i] - lo[i]))
            .fold(0f32, f32::max)
            .clamp(0.5, 8.);
        (centre, half)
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

/// The nearest point lights, already scaled by exposure.
/// Position and range, then colour times candela over pi.
#[derive(Clone, Copy, Default)]
pub struct Lights {
    pub position: [[f32; 4]; 3],
    pub color: [[f32; 4]; 3],
    pub count: u32,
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
    light_position: [[f32; 4]; 3],
    light_color: [[f32; 4]; 3],
    volume: [f32; 4],
    shadow: [f32; 4],
    scatter: [f32; 4],
    flip: [f32; 4],
    fx: [f32; 4],
}

mod sort;

/// A flipbook on the GPU. Shared by every pool that uses the same kind.
pub struct Atlas {
    pub(crate) view: wgpu::TextureView,
    _texture: wgpu::Texture,
}

impl Atlas {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, book: Option<&Flipbook>) -> Self {
        use wgpu::{util::DeviceExt, *};
        let (pixels, width, height) = match book {
            Some(book) => flipbook::generate(book),
            None => (vec![255; 4], 1, 1),
        };
        let texture = device.create_texture_with_data(
            queue,
            &TextureDescriptor {
                label: Some("Particle flipbook"),
                size: Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            },
            util::TextureDataOrder::LayerMajor,
            &pixels,
        );
        Self {
            view: texture.create_view(&Default::default()),
            _texture: texture,
        }
    }
}

/// What forces a pool to be rebuilt when an emitter changes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PoolKey {
    capacity: NonZeroU32,
    points: bool,
    emissive: bool,
    haze: bool,
    volume: bool,
    flipbook: Option<(FlipbookKind, u32, u32)>,
}

impl PoolKey {
    pub fn of(e: &Emitter) -> Self {
        Self {
            capacity: e.capacity,
            points: e.points,
            emissive: e.emissive,
            haze: e.distort > 0.,
            volume: e.shadow > 0. && !e.emissive && !e.points && e.distort <= 0.,
            flipbook: e.flipbook.map(|f| f.key()),
        }
    }
    pub fn sorted(&self) -> bool {
        !self.emissive && !self.points && !self.haze
    }
}

pub struct Targets<'a> {
    pub color: &'a wgpu::TextureView,
    pub depth: &'a wgpu::TextureView,
    /// Offsets texture for emitters with `distort > 0`.
    pub haze: Option<&'a wgpu::TextureView>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey {
    format: wgpu::TextureFormat,
    points: bool,
    haze: bool,
    volume: bool,
    sorted: bool,
}

impl PipelineKey {
    fn new(format: wgpu::TextureFormat, key: PoolKey) -> Self {
        Self {
            format,
            points: key.points,
            haze: key.haze,
            volume: key.volume,
            sorted: key.sorted(),
        }
    }
}

struct ParticlePipelines {
    sampler: wgpu::Sampler,
    sim_layout: wgpu::BindGroupLayout,
    draw_layout: wgpu::BindGroupLayout,
    compute: wgpu::ComputePipeline,
    volume: Option<[wgpu::ComputePipeline; 3]>,
    sort: Option<sort::SortPipelines>,
    render: wgpu::RenderPipeline,
}

struct ParticleBindings {
    depth: wgpu::TextureView,
    simulate: wgpu::BindGroup,
    draw: wgpu::BindGroup,
}

pub struct ParticlePool {
    bindings: Option<ParticleBindings>,
    sort: Option<sort::AlphaSort>,
    state: wgpu::Buffer,
    params: wgpu::Buffer,
    density: wgpu::Buffer,
    lit: wgpu::Buffer,
    atlas: Arc<Atlas>,
    pipelines: Arc<ParticlePipelines>,
    pub key: PoolKey,
    clock: SpawnClock,
    time: f32,
}

fn pack(v: [f32; 3], w: f32) -> [f32; 4] {
    [v[0], v[1], v[2], w]
}

fn layout_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
    ty: wgpu::BindingType,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty,
        count: None,
    }
}

fn storage(read_only: bool) -> wgpu::BindingType {
    wgpu::BindingType::Buffer {
        ty: wgpu::BufferBindingType::Storage { read_only },
        has_dynamic_offset: false,
        min_binding_size: None,
    }
}

impl ParticlePipelines {
    fn new(device: &wgpu::Device, key: PipelineKey) -> Self {
        use wgpu::{ShaderStages as S, *};
        let format = key.format;
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("Ocak particles"),
            source: ShaderSource::Wgsl(include_str!("particles.wgsl").into()),
        });
        let uniform = BindingType::Buffer {
            ty: BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        };
        let depth_texture = BindingType::Texture {
            sample_type: TextureSampleType::Depth,
            view_dimension: TextureViewDimension::D2,
            multisampled: false,
        };
        let sim_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Simulate particles"),
            entries: &[
                layout_entry(0, S::COMPUTE, uniform),
                layout_entry(1, S::COMPUTE, depth_texture),
                layout_entry(2, S::COMPUTE, storage(false)),
                layout_entry(5, S::COMPUTE, storage(false)),
                layout_entry(6, S::COMPUTE, storage(false)),
            ],
        });
        let draw_layout = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("Draw particles"),
            entries: &[
                layout_entry(0, S::VERTEX_FRAGMENT, uniform),
                layout_entry(1, S::FRAGMENT, depth_texture),
                layout_entry(
                    3,
                    S::FRAGMENT,
                    BindingType::Texture {
                        sample_type: TextureSampleType::Float { filterable: true },
                        view_dimension: TextureViewDimension::D2,
                        multisampled: false,
                    },
                ),
                layout_entry(
                    4,
                    S::FRAGMENT,
                    BindingType::Sampler(SamplerBindingType::Filtering),
                ),
                layout_entry(7, S::FRAGMENT, storage(true)),
            ],
        });
        let layout = |label, group: &BindGroupLayout| {
            device.create_pipeline_layout(&PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: &[Some(group)],
                immediate_size: 0,
            })
        };
        let sim_pipeline_layout = layout("Simulate particles", &sim_layout);
        let draw_pipeline_layout = layout("Draw particles", &draw_layout);
        let compute_pipeline = |entry: &'static str| {
            device.create_compute_pipeline(&ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&sim_pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let compute = compute_pipeline("simulate");
        let volume = key.volume.then(|| {
            [
                compute_pipeline("vol_clear"),
                compute_pipeline("vol_splat"),
                compute_pipeline("vol_march"),
            ]
        });
        let (target_format, blend, fragment) = if key.haze {
            let add = BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            };
            (
                haze::OFFSET_FORMAT,
                BlendState {
                    color: add,
                    alpha: add,
                },
                "haze",
            )
        } else if key.points {
            (
                format,
                BlendState::PREMULTIPLIED_ALPHA_BLENDING,
                "point_color",
            )
        } else {
            (format, BlendState::PREMULTIPLIED_ALPHA_BLENDING, "shade")
        };
        let render = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("Draw soft particles"),
            layout: Some(&draw_pipeline_layout),
            vertex: VertexState {
                module: &shader,
                entry_point: Some(if key.points { "point" } else { "billboard" }),
                compilation_options: Default::default(),
                buffers: &[Some(VertexBufferLayout {
                    array_stride: 32,
                    step_mode: VertexStepMode::Instance,
                    attributes: &vertex_attr_array![0 => Float32x4, 1 => Float32x4],
                })],
            },
            primitive: PrimitiveState {
                topology: if key.points {
                    PrimitiveTopology::PointList
                } else {
                    PrimitiveTopology::TriangleList
                },
                ..Default::default()
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some(fragment),
                compilation_options: Default::default(),
                targets: &[Some(ColorTargetState {
                    format: target_format,
                    blend: Some(blend),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            multisample: Default::default(),
            depth_stencil: None,
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&SamplerDescriptor {
            mag_filter: FilterMode::Linear,
            min_filter: FilterMode::Linear,
            ..Default::default()
        });
        Self {
            sampler,
            sim_layout,
            draw_layout,
            compute,
            volume,
            sort: key.sorted.then(|| sort::SortPipelines::new(device)),
            render,
        }
    }
}

impl ParticlePool {
    pub fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        emitter: &Emitter,
        atlas: Arc<Atlas>,
    ) -> Self {
        let key = PoolKey::of(emitter);
        let programs = ParticlePipelines::new(device, PipelineKey::new(format, key));
        Self::with_pipelines(device, key, atlas, Arc::new(programs))
    }

    fn with_pipelines(
        device: &wgpu::Device,
        key: PoolKey,
        atlas: Arc<Atlas>,
        pipelines: Arc<ParticlePipelines>,
    ) -> Self {
        use wgpu::*;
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
            u64::from(key.capacity.get()) * 32,
            BufferUsages::STORAGE | BufferUsages::VERTEX,
        );
        let params = buffer(
            "Particle parameters",
            size_of::<Parameters>() as u64,
            BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        );
        let cells = u64::from(GRID * GRID * GRID);
        let (density, lit) = if key.volume {
            (
                buffer("Smoke extinction grid", cells * 4, BufferUsages::STORAGE),
                buffer("Smoke light grid", cells * 16, BufferUsages::STORAGE),
            )
        } else {
            (
                buffer("Unused extinction grid", 16, BufferUsages::STORAGE),
                buffer("Unused light grid", 16, BufferUsages::STORAGE),
            )
        };
        let sort = pipelines
            .sort
            .as_ref()
            .map(|sort| sort::AlphaSort::new(device, key.capacity.get(), &params, &state, sort));
        Self {
            bindings: None,
            state,
            params,
            density,
            lit,
            atlas,
            pipelines,
            sort,
            key,
            clock: Default::default(),
            time: 0.,
        }
    }

    fn create_bindings(
        &self,
        device: &wgpu::Device,
        depth: &wgpu::TextureView,
    ) -> ParticleBindings {
        use wgpu::*;
        let uniform = BindGroupEntry {
            binding: 0,
            resource: self.params.as_entire_binding(),
        };
        let depth_entry = BindGroupEntry {
            binding: 1,
            resource: BindingResource::TextureView(depth),
        };
        let simulate = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Simulate particles"),
            layout: &self.pipelines.sim_layout,
            entries: &[
                uniform.clone(),
                depth_entry.clone(),
                BindGroupEntry {
                    binding: 2,
                    resource: self.state.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: self.density.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 6,
                    resource: self.lit.as_entire_binding(),
                },
            ],
        });
        let draw = device.create_bind_group(&BindGroupDescriptor {
            label: Some("Draw particles"),
            layout: &self.pipelines.draw_layout,
            entries: &[
                uniform,
                depth_entry,
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&self.atlas.view),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Sampler(&self.pipelines.sampler),
                },
                BindGroupEntry {
                    binding: 7,
                    resource: self.lit.as_entire_binding(),
                },
            ],
        });
        ParticleBindings {
            depth: depth.clone(),
            simulate,
            draw,
        }
    }

    /// Encode once per submission. Depth is the single-sample, reverse-Z opaque scene depth.
    pub fn frame(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &Targets,
        view: View,
        lights: &Lights,
        e: &Emitter,
        dt: f32,
        burst: u32,
        timestamps: Option<&wgpu::QuerySet>,
    ) {
        use wgpu::*;
        let target = if self.key.haze {
            let Some(haze) = targets.haze else { return };
            haze
        } else {
            targets.color
        };
        let [first, count, serial] = self.clock.advance(self.key.capacity, e.rate, dt, burst);
        self.time += dt;
        let book = e.flipbook.filter(|_| self.key.flipbook.is_some());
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
                e.radial,
            ],
            radius: pack(e.radius, e.stretch),
            color: e.color,
            light_position: lights.position,
            light_color: lights.color,
            volume: if self.key.volume {
                let (centre, half) = e.volume_bounds();
                pack(centre, half)
            } else {
                [0.; 4]
            },
            shadow: [
                e.shadow,
                lights.count as f32,
                if self.key.volume { 0.85 } else { 0. },
                0.,
            ],
            scatter: pack(e.scatter, e.forward),
            flip: book.map_or([0.; 4], |b| {
                let roll = b.kind == FlipbookKind::Blast;
                [
                    b.grid as f32,
                    b.frames() as f32,
                    b.motion,
                    if roll { 2. } else { 1. },
                ]
            }),
            fx: [e.distort, 1.7, 0., 0.],
        };
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&params));
        // A pool owns all of the bound resources except the camera depth view.
        if self
            .bindings
            .as_ref()
            .is_none_or(|b| &b.depth != targets.depth)
        {
            self.bindings = Some(self.create_bindings(device, targets.depth));
        }
        let bindings = self.bindings.as_ref().unwrap();
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("Particle simulation"),
                timestamp_writes: timestamps.map(|query_set| ComputePassTimestampWrites {
                    query_set,
                    beginning_of_pass_write_index: Some(0),
                    end_of_pass_write_index: Some(1),
                }),
            });
            pass.set_bind_group(0, &bindings.simulate, &[]);
            pass.set_pipeline(&self.pipelines.compute);
            pass.dispatch_workgroups(self.key.capacity.get().div_ceil(128), 1, 1);
            if let Some([clear, splat, march]) = &self.pipelines.volume {
                let cells = GRID * GRID * GRID / 64;
                pass.set_pipeline(clear);
                pass.dispatch_workgroups(cells, 1, 1);
                pass.set_pipeline(splat);
                pass.dispatch_workgroups(self.key.capacity.get().div_ceil(128), 1, 1);
                pass.set_pipeline(march);
                pass.dispatch_workgroups(cells, 1, 1);
            }
        }
        if let Some(sort) = &self.sort {
            sort.encode(encoder);
        }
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
        pass.set_pipeline(&self.pipelines.render);
        pass.set_bind_group(0, &bindings.draw, &[]);
        pass.set_vertex_buffer(
            0,
            self.sort
                .as_ref()
                .map_or(&self.state, |s| &s.ordered)
                .slice(..),
        );
        pass.draw(
            0..if self.key.points { 1 } else { 6 },
            0..self.key.capacity.get(),
        );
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
    #[test]
    fn plume_volume_covers_the_rising_smoke() {
        let smoke = Emitter {
            origin: [0., 0.7, 0.],
            velocity: [0., 1.28, 0.],
            spread: [0.2; 3],
            lifetime: [2.2, 3.8],
            drag: 0.25,
            ..Default::default()
        };
        let (centre, half) = smoke.volume_bounds();
        // Travel with drag: 1.28/0.25*(1-e^-0.95) = 3.1 m above the vent.
        assert!(centre[1] + half > 0.7 + 3.1, "top {}", centre[1] + half);
        assert!(centre[1] - half < 0.7, "bottom {}", centre[1] - half);
        assert!((0.5..=8.).contains(&half));
        let pinned = Emitter {
            volume: Some(([1., 2., 3.], 4.)),
            ..smoke
        };
        assert_eq!(pinned.volume_bounds(), ([1., 2., 3.], 4.));
    }
    #[test]
    fn dust_layers_share_pipelines_but_different_passes_do_not() {
        let key = |emitter: &Emitter| {
            PipelineKey::new(wgpu::TextureFormat::Rgba16Float, PoolKey::of(emitter))
        };
        let dust = Preset::Dust.effect();
        let mut cloud = dust.layers[0].emitter.clone();
        cloud.shadow = 0.;
        let motes = &dust.layers[1].emitter;
        assert_ne!(PoolKey::of(&cloud), PoolKey::of(motes));
        assert_eq!(key(&cloud), key(motes));
        cloud.shadow = 1.;
        assert_ne!(key(&cloud), key(motes));
        let fire = Preset::Fire.effect();
        let flame = &fire.layers[0].emitter;
        let embers = &fire.layers[1].emitter;
        assert_eq!(key(flame), key(embers));
        assert_ne!(key(flame), key(motes));
        assert_ne!(key(flame), key(&fire.layers[3].emitter));
        assert_ne!(
            key(motes),
            PipelineKey::new(wgpu::TextureFormat::Bgra8Unorm, PoolKey::of(motes)),
        );
    }

    #[test]
    fn pool_key_reacts_to_what_changes_the_pipeline() {
        let base = Emitter::default();
        let key = PoolKey::of(&base);
        assert!(key.sorted());
        assert_eq!(
            key,
            PoolKey::of(&Emitter {
                rate: 1.,
                ..base.clone()
            })
        );
        for changed in [
            Emitter {
                emissive: true,
                ..base.clone()
            },
            Emitter {
                distort: 0.01,
                ..base.clone()
            },
            Emitter {
                shadow: 1.,
                ..base.clone()
            },
            Emitter {
                flipbook: Some(Flipbook::flame()),
                ..base.clone()
            },
        ] {
            assert_ne!(key, PoolKey::of(&changed));
        }
        assert!(!PoolKey::of(&Emitter {
            distort: 0.01,
            ..base
        })
        .sorted());
    }
}

mod plugin;
pub use plugin::{ParticleCamera, ParticleEffect, ParticlePlugin};
