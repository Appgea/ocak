//! Ocak landscape: a realistic open landscape.
//!
//! - Seeded noise heightmap (eroded fBm + ridged mountains + a lake), chunked into meshes with
//!   three levels of detail and skirts.
//! - Terrain material: grass, rock and dirt (CC0 Poly Haven PBR textures), blended by slope, height
//!   and shoreline, with triplanar mapping so cliffs do not stretch.
//! - Scatter by slope and height masks: pine and oak trees (two levels of detail each), rocks and
//!   baked grass tufts that stream in around the camera. Everything is seeded and deterministic.
//! - Water: a custom shader with scrolling normal-mapped waves, fresnel, depth based colour from the
//!   height map, and shoreline foam.
//! - Physical atmosphere and sun, so distance gets aerial perspective.
//!
//! Run it (interactive, fly with WASD, mouse and Shift):
//! `cargo run --release --example ocak_landscape --features ocak,free_camera`
//!
//! Bench contract (both exit on their own):
//! - `-- --bench` prints `frame time average: X ms`.
//! - `-- --shoot DIR` writes one PNG per fixed view.
//! - Options: `--seed N`, `--size WxH`, `--views a,b,c`, `--no-grass`, `--no-trees`.

#[cfg(feature = "free_camera")]
use bevy::camera_controller::free_camera::{FreeCamera, FreeCameraPlugin};
use std::{
    collections::HashMap,
    f32::consts::{PI, TAU},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    app::AppExit,
    asset::RenderAssetUsages,
    camera::{visibility::VisibilityRange, Exposure, RenderTarget},
    core_pipeline::tonemapping::Tonemapping,
    image::{
        CompressedImageFormats, ImageAddressMode, ImageFilterMode, ImageSampler,
        ImageSamplerDescriptor, ImageType, MaterialMip,
    },
    light::{
        atmosphere::{Falloff, PhaseFunction, ScatteringMedium, ScatteringTerm}, light_consts::lux, Atmosphere, AtmosphereEnvironmentMapLight,
        CascadeShadowConfigBuilder, DirectionalLightShadowMap, NotShadowCaster, SunDisk,
    },
    mesh::{Indices, PrimitiveTopology},
    pbr::{AtmosphereSettings, ExtendedMaterial, MaterialExtension},
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        render_resource::{
            AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat, TextureViewDescriptor,
            TextureViewDimension,
        },
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
    },
    shader::ShaderRef,
    window::WindowResolution,
};

// ---------------------------------------------------------------------------------------------
// World constants
// ---------------------------------------------------------------------------------------------

/// World edge length in metres.
const WORLD: f32 = 2048.0;
const HALF: f32 = WORLD * 0.5;
/// Height grid points per side. Spacing is 2 m.
const GRID: usize = 1025;
/// Erosion runs on a grid with half the points per side (4 m cells). Gullies come out wider and
/// smoother than rills one cell wide, and the run is four times cheaper.
const ERO_N: usize = (GRID - 1) / 2 + 1;
const ERO_CELL: f32 = WORLD / (ERO_N as f32 - 1.0);
const CELL: f32 = WORLD / (GRID as f32 - 1.0);
/// Terrain chunks per side, and quads per chunk side at full detail.
const CHUNKS: usize = 16;
const CHUNK_QUADS: usize = 64;
const CHUNK_SIZE: f32 = WORLD / CHUNKS as f32;
/// The water surface height. The terrain is built around it.
const WATER_Y: f32 = 0.0;
/// Distances at which a terrain chunk drops to the next level of detail.
const LOD_DISTANCES: [f32; 3] = [260.0, 620.0, 1300.0];
/// Snow starts around this altitude (metres above the lake), with noise, wind and a slope check.
const SNOW_LINE: f32 = 880.0;
/// Trees thin out around this altitude and stop about 150 m above it.
const TREE_LINE: f32 = 640.0;
/// The coarse "regional" world: a much larger square (28 km) with 28 m cells. It is eroded once
/// and gives the near world its big valleys and the far ring its mountains.
const REG_HALF: f32 = 14336.0;
const REG_CELL: f32 = REG_HALF * 2.0 / (GRID as f32 - 1.0);
/// Grass is baked in cells of this size.
const GRASS_CELL: f32 = 32.0;
const GRASS_RADIUS: f32 = 150.0;

// ---------------------------------------------------------------------------------------------
// Small helpers: smoothstep, hash, random numbers, noise
// ---------------------------------------------------------------------------------------------

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn hash_u32(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x7feb_352d);
    h ^= h >> 15;
    h = h.wrapping_mul(0x846c_a68b);
    h ^= h >> 16;
    h
}

/// A value in [-1, 1] for an integer lattice point.
fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (x as u32).wrapping_mul(0x27d4_eb2d)
            ^ (y as u32).wrapping_mul(0x1656_67b1)
            ^ seed.wrapping_mul(0x9e37_79b1),
    );
    (h as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// Value noise with analytic derivatives: returns (value, d/dx, d/dy). Value is in [-1, 1].
fn noised(p: Vec2, seed: u32) -> Vec3 {
    let i = p.floor();
    let f = p - i;
    let (ix, iy) = (i.x as i32, i.y as i32);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    let k1 = b - a;
    let k2 = c - a;
    let k4 = a - b - c + d;
    let value = a + k1 * u.x + k2 * u.y + k4 * u.x * u.y;
    let deriv = du * Vec2::new(k1 + k4 * u.y, k2 + k4 * u.x);
    Vec3::new(value, deriv.x, deriv.y)
}

/// fBm where steep parts fade out finer octaves, which looks eroded.
fn fbm_eroded(mut p: Vec2, octaves: u32, seed: u32) -> f32 {
    let mut a = 0.5;
    let mut sum = 0.0;
    let mut d = Vec2::ZERO;
    for i in 0..octaves {
        let n = noised(p, seed.wrapping_add(i * 977));
        d += Vec2::new(n.y, n.z);
        sum += a * n.x / (1.0 + d.dot(d));
        a *= 0.5;
        p = Vec2::new(1.6 * p.x - 1.2 * p.y, 1.2 * p.x + 1.6 * p.y);
    }
    sum
}

/// Shape knobs for the mountains. `OCAK_TUNE="decay=0.4,wall0=0.4"` overrides the defaults, so the
/// shape can be tuned in the erosion lab without a rebuild.
fn tune(name: &str, default: f32) -> f32 {
    static MAP: std::sync::OnceLock<HashMap<String, f32>> = std::sync::OnceLock::new();
    let map = MAP.get_or_init(|| {
        let mut m = HashMap::new();
        if let Ok(v) = std::env::var("OCAK_TUNE") {
            for kv in v.split(',') {
                if let Some((k, val)) = kv.split_once('=') {
                    if let Ok(x) = val.parse::<f32>() {
                        m.insert(k.to_string(), x);
                    }
                }
            }
        }
        m
    });
    map.get(name).copied().unwrap_or(default)
}

/// Ridged multifractal in [0, 1]: crests where the noise crosses zero, and each octave is weighted
/// by the one before, so fine detail lives on the ridges and the lower slopes stay calm. The
/// crest is rounded afterwards (power above one on the sum), which gives broad shoulders, not spires.
fn ridged_mf(mut p: Vec2, octaves: f32, seed: u32) -> f32 {
    let mut amp = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    let mut weight = 1.0;
    // Each octave is 2 times finer; with decay 0.5 every octave would add the same slope, which
    // is noise. A smaller decay makes the fine octaves quieter, so the big forms stay big.
    let decay = tune("decay", 0.36);
    // `octaves` is fractional: the last octave fades in, so rows of the far ring that keep a
    // different number of octaves do not leave a step between them.
    for i in 0..octaves.ceil() as u32 {
        let fade = (octaves - i as f32).clamp(0.0, 1.0);
        let n = noised(p, seed.wrapping_add(i * 1319)).x;
        let r = 1.0 - n.abs();
        let r = r * r * (3.0 - 2.0 * r);
        sum += r * amp * weight * fade;
        norm += amp * fade;
        weight = (r * 1.8 - 0.35).clamp(0.12, 1.0);
        amp *= decay;
        p = Vec2::new(1.7 * p.x - 1.1 * p.y, 1.1 * p.x + 1.7 * p.y);
    }
    sum / norm
}

/// Wavelength of the first mountain octave, metres.
const MOUNTAIN_WAVE: f32 = 3800.0;
/// Centre of the valley (the lake sits near it).
const VALLEY: Vec2 = Vec2::new(-40.0, 40.0);

/// Number of mountain octaves whose wavelength is at least `min_wave` metres. Each octave is
/// about 2.02 times finer than the one before.
fn octaves_for(min_wave: f32) -> f32 {
    ((MOUNTAIN_WAVE / min_wave).ln() / 2.02f32.ln() + 1.0).clamp(2.0, 11.0)
}

/// Land before erosion and before the lake: a meadow valley, walls that climb to 0.5 to 1 km
/// inside the world, and ranges of 1.5 to 2.4 km further out. Returns the height and the hills
/// value, which the lake bed reuses. `octaves` is how many mountain octaves to keep: coarse grids
/// pass fewer, so they do not alias.
fn mountain_base(p: Vec2, seed: u32, octaves: f32) -> (f32, f32) {
    // Two warps: a slow one bends whole ranges, a faster one makes the ridge lines meander.
    let w1 = Vec2::new(
        noised(p * 0.00019, seed ^ 0x51).x,
        noised(p * 0.00019 + Vec2::splat(31.7), seed ^ 0x52).x,
    ) * tune("warp1", 1100.0);
    let w2 = Vec2::new(
        noised(p * 0.00075 + Vec2::splat(7.3), seed ^ 0x53).x,
        noised(p * 0.00075 + Vec2::splat(19.1), seed ^ 0x54).x,
    ) * tune("warp2", 260.0);
    let q = p + w1 + w2;
    let rel = q - VALLEY;
    let dist = rel.length();

    // 0 in the valley, 1 on the walls. The edge wobbles so the valley is not an oval.
    let edge = (rel / Vec2::new(1500.0, 1400.0)).length()
        + tune("wobble", 0.34) * noised(q * 0.0011, seed ^ 0x61).x
        + 0.14 * noised(q * 0.0034, seed ^ 0x62).x;
    let wall = smooth(tune("wall0", 0.60), tune("wall1", 1.70), edge);
    // Height of the ranges: low walls near the valley, big ranges 4 to 9 km away, higher north.
    let reach = smooth(1200.0, 7500.0, dist);
    let region = 0.5 + 0.5 * noised(q * 0.00021, seed ^ 0x74).x;
    let north = 1.0 + 0.30 * smooth(-500.0, -7000.0, q.y) - 0.28 * smooth(1500.0, 8000.0, q.y);
    let amp = lerp(tune("amp_near", 1800.0), tune("amp_far", 2000.0), reach) * (0.62 + 0.55 * region) * north;

    let r = ridged_mf(q * (1.0 / MOUNTAIN_WAVE), octaves, seed ^ 0x71);
    // Rounded crests, then a floor so the lowest ground between ranges is still foothills.
    let mountains = wall * amp * (0.10 + 0.95 * r.powf(tune("crest", 1.55)));

    let hills = fbm_eroded(q * 0.0042, 6, seed ^ 0x81);
    let meadow = 9.0 + hills * 48.0 * (0.4 + 0.6 * smooth(0.1, 0.7, edge));
    (meadow + mountains, hills)
}

/// Cut the lake into the eroded land and add fine bumps so the 2 m mesh is not glassy.
fn terrain_finish(land: f32, hills: f32, p: Vec2, seed: u32) -> f32 {
    // A lake with an uneven shore.
    let lake_center = Vec2::new(-60.0, 60.0);
    let d = ((p - lake_center) * Vec2::new(1.0, 1.35)).length()
        * (1.0 + 0.25 * noised(p * 0.0034, seed ^ 0x91).x);
    let basin = smooth(480.0, 200.0, d);
    let bed = -26.0 + hills * 14.0;
    let h = lerp(land, bed, basin);
    h + noised(p * 0.045, seed ^ 0xa1).x * 0.10 + noised(p * 0.13, seed ^ 0xa2).x * 0.04
}

/// A small deterministic random number generator.
#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x1234_5678_9abc_def1)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        hash_u32((self.0 >> 32) as u32)
    }
    fn f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        lerp(a, b, self.f32())
    }
}

// ---------------------------------------------------------------------------------------------
// Heightfield
// ---------------------------------------------------------------------------------------------

/// Fill a grid in parallel. `f(col, row)` gives the value of one cell.
fn par_grid<T: Copy + Default + Send>(f: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let mut out = vec![T::default(); GRID * GRID];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16);
    let rows_per = GRID.div_ceil(threads);
    let f = &f;
    std::thread::scope(|s| {
        for (ci, chunk) in out.chunks_mut(rows_per * GRID).enumerate() {
            s.spawn(move || {
                for (k, v) in chunk.iter_mut().enumerate() {
                    *v = f(k % GRID, ci * rows_per + k / GRID);
                }
            });
        }
    });
    out
}

/// Settings for the erosion run. `OCAK_ERO="iters=300,rain=0.01,..."` overrides them for tuning.
#[derive(Clone, Debug)]
struct ErosionConfig {
    iters: u32,
    dt: f32,
    rain: f32,
    evap: f32,
    kc: f32,
    ks: f32,
    kd: f32,
    talus_soft: f32,
    talus_hard: f32,
    thermal: f32,
    dmax: f32,
}

impl ErosionConfig {
    /// The coarse regional run (28 m cells): longer, and harder slopes are allowed to stand.
    fn regional() -> Self {
        let mut c = Self::from_env_var("OCAK_ERO_REG");
        if std::env::var("OCAK_ERO_REG").is_err() {
            c.iters = 450;
        }
        c
    }

    fn from_env() -> Self {
        Self::from_env_var("OCAK_ERO")
    }

    fn from_env_var(var: &str) -> Self {
        let mut c = Self {
            iters: 300,
            dt: 0.05,
            rain: 0.004,
            evap: 0.4,
            kc: 0.25,
            ks: 0.5,
            kd: 0.5,
            talus_soft: 0.85,
            talus_hard: 1.3,
            thermal: 0.2,
            dmax: 0.6,
        };
        if let Ok(v) = std::env::var(var) {
            for kv in v.split(',') {
                let Some((k, val)) = kv.split_once('=') else { continue };
                let Ok(x) = val.parse::<f32>() else { continue };
                match k {
                    "iters" => c.iters = x as u32,
                    "dt" => c.dt = x,
                    "rain" => c.rain = x,
                    "evap" => c.evap = x,
                    "kc" => c.kc = x,
                    "ks" => c.ks = x,
                    "kd" => c.kd = x,
                    "talus_soft" => c.talus_soft = x,
                    "talus_hard" => c.talus_hard = x,
                    "thermal" => c.thermal = x,
                    "dmax" => c.dmax = x,
                    _ => {}
                }
            }
        }
        c
    }
}

struct ErosionOutput {
    height: Vec<f32>,
    /// Summed water discharge per cell over the run.
    flow: Vec<f32>,
    gpu_ms: f32,
}

/// Hydraulic and thermal erosion on the GPU, on a second wgpu device so the render app is not
/// touched. Deterministic for one seed on one GPU. The result is read back to the CPU.
fn erode_on_gpu(
    h0: &[f32],
    n: usize,
    cell: f32,
    hscale: f32,
    seed: u32,
    cfg: &ErosionConfig,
) -> Result<ErosionOutput, String> {
    use bevy::render::{
        render_resource::{
            BindGroupEntry, BindGroupLayoutEntry, BindingResource, BindingType, BufferBindingType,
            BufferDescriptor, BufferUsages, CommandEncoderDescriptor, ComputePassDescriptor,
            MapMode, PipelineCompilationOptions, PipelineLayoutDescriptor, PollType,
            RawComputePipelineDescriptor, ShaderModuleDescriptor, ShaderSource, ShaderStages,
        },
        renderer::initialize_renderer,
        settings::{Backends, WgpuSettings},
    };
    let started = Instant::now();
    let mut settings = WgpuSettings::default();
    settings.limits.max_storage_buffers_per_shader_stage = 16;
    let backends = settings.backends.unwrap_or(Backends::all());
    let resources = bevy::tasks::block_on(initialize_renderer(backends, None, &settings));
    let (device, queue) = (resources.0, resources.1);
    let count = n * n;
    let bytes = |elem: usize| (count * elem) as u64;

    let make = |label: &str, elem: usize, extra: BufferUsages| {
        device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: bytes(elem),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST | extra,
            mapped_at_creation: false,
        })
    };
    let ubuf = device.create_buffer(&BufferDescriptor {
        label: Some("erosion params"),
        size: 80,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let b = make("b", 4, BufferUsages::empty());
    let d = make("d", 4, BufferUsages::empty());
    let s = make("s", 4, BufferUsages::empty());
    let s2 = make("s2", 4, BufferUsages::empty());
    let fl = make("fl", 16, BufferUsages::empty());
    let vel = make("vel", 8, BufferUsages::empty());
    let h2 = make("h2", 4, BufferUsages::empty());
    let acc = make("acc", 8, BufferUsages::empty());
    let h0b = make("h0", 4, BufferUsages::empty());
    let hard = make("hard", 4, BufferUsages::empty());
    let bufs = [&b, &d, &s, &s2, &fl, &vel, &h2, &acc, &h0b, &hard];
    queue.write_buffer(&b, 0, &h0.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());

    let entries: Vec<BindGroupLayoutEntry> = (0..11u32)
        .map(|i| BindGroupLayoutEntry {
            binding: i,
            visibility: ShaderStages::COMPUTE,
            ty: BindingType::Buffer {
                ty: if i == 0 {
                    BufferBindingType::Uniform
                } else {
                    BufferBindingType::Storage { read_only: false }
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect();
    let layout = device.create_bind_group_layout("erosion", &entries);
    let pl_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(layout.value())],
        immediate_size: 0,
    });
    let bg_entries: Vec<BindGroupEntry> = std::iter::once(BindGroupEntry {
        binding: 0,
        resource: ubuf.as_entire_binding(),
    })
    .chain(bufs.iter().enumerate().map(|(i, buf)| BindGroupEntry {
        binding: i as u32 + 1,
        resource: BindingResource::Buffer(buf.as_entire_buffer_binding()),
    }))
    .collect();
    let bind_group = device.create_bind_group("erosion", &layout, &bg_entries);
    let module = device.create_and_validate_shader_module(ShaderModuleDescriptor {
        label: Some("erosion"),
        source: ShaderSource::Wgsl(
            // OCAK_ERO_LIVE reads the shader from disk, so it can be tuned without a rebuild.
            std::env::var("OCAK_ERO_LIVE")
                .ok()
                .and_then(|_| {
                    std::fs::read_to_string(concat!(
                        env!("CARGO_MANIFEST_DIR"),
                        "/assets/shaders/ocak_landscape/erosion.wgsl"
                    ))
                    .ok()
                })
                .unwrap_or_else(|| include_str!("../../assets/shaders/ocak_landscape/erosion.wgsl").to_string())
                .into(),
        ),
    });
    let pipe = |entry: &str| {
        device.create_compute_pipeline(&RawComputePipelineDescriptor {
            label: Some(entry),
            layout: Some(&pl_layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        })
    };
    let (k_init, k_rain, k_flux, k_water) = (pipe("k_init"), pipe("k_rain"), pipe("k_flux"), pipe("k_water"));
    let (k_erode, k_advect, k_copy_s) = (pipe("k_erode"), pipe("k_advect"), pipe("k_copy_s"));
    let (k_thermal, k_copy_h, k_finish) = (pipe("k_thermal"), pipe("k_copy_h"), pipe("k_finish"));

    let groups = (n as u32).div_ceil(16);
    let write_params = |iter: u32| {
        let mut w: Vec<u8> = Vec::with_capacity(64);
        for v in [n as u32, iter, seed, 0] {
            w.extend_from_slice(&v.to_le_bytes());
        }
        for v in [
            cfg.dt, cfg.rain, cfg.evap, cfg.kc, cfg.ks, cfg.kd, cell, 9.81, cfg.talus_soft,
            cfg.talus_hard, cfg.thermal, cfg.dmax, hscale, 0.0, 0.0, 0.0,
        ] {
            w.extend_from_slice(&v.to_le_bytes());
        }
        queue.write_buffer(&ubuf, 0, &w);
    };
    let run = |pipes: &[&bevy::render::render_resource::ComputePipeline]| {
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        {
            let mut pass = enc.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_bind_group(0, &*bind_group, &[]);
            for p in pipes {
                pass.set_pipeline(p);
                pass.dispatch_workgroups(groups, groups, 1);
            }
        }
        queue.submit(std::iter::once(enc.finish()));
    };
    write_params(0);
    run(&[&k_init]);
    for it in 0..cfg.iters {
        write_params(it);
        run(&[
            &k_rain, &k_flux, &k_water, &k_erode, &k_advect, &k_copy_s, &k_thermal, &k_copy_h,
        ]);
        if it % 64 == 63 {
            let _ = device.poll(PollType::wait_indefinitely());
        }
    }
    // A few thermal passes to settle, then drop the remaining sediment.
    for it in 0..6 {
        write_params(cfg.iters + it);
        run(&[&k_thermal, &k_copy_h]);
    }
    run(&[&k_finish]);

    // Read back height and flow.
    let read = |src: &bevy::render::render_resource::Buffer, elem: usize| -> Vec<f32> {
        let staging = device.create_buffer(&BufferDescriptor {
            label: Some("staging"),
            size: bytes(elem),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        enc.copy_buffer_to_buffer(src, 0, &staging, 0, bytes(elem));
        queue.submit(std::iter::once(enc.finish()));
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(MapMode::Read, move |r| {
            tx.send(r).ok();
        });
        let _ = device.poll(PollType::wait_indefinitely());
        rx.recv().expect("map callback").expect("map buffer");
        let data = staging.slice(..).get_mapped_range().expect("mapped range");
        let out: Vec<f32> = data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        drop(data);
        staging.unmap();
        out
    };
    let height = read(&b, 4);
    let acc2 = read(&acc, 8);
    let flow: Vec<f32> = acc2.chunks_exact(2).map(|c| c[0]).collect();
    Ok(ErosionOutput {
        height,
        flow,
        gpu_ms: started.elapsed().as_secs_f32() * 1000.0,
    })
}

/// Maps derived from the erosion run, one value per height grid cell, all in 0..1.
struct TerrainMaps {
    /// Where water ran: gullies and streams.
    flow: Vec<f32>,
    /// Where eroded soil settled: fans and valley floors.
    deposit: Vec<f32>,
    /// Where erosion cut the ground down to rock.
    cut: Vec<f32>,
    /// 0.5 is flat, below is a ridge or convex, above is a hollow.
    concave: Vec<f32>,
}

impl TerrainMaps {
    fn blank() -> Self {
        let z = vec![0.0; GRID * GRID];
        Self {
            flow: z.clone(),
            deposit: z.clone(),
            cut: z,
            concave: vec![0.5; GRID * GRID],
        }
    }
}

/// Full grid to erosion grid: every second point, lightly filtered.
fn down2(src: &[f32]) -> Vec<f32> {
    let at = |x: i32, y: i32| src[y.clamp(0, GRID as i32 - 1) as usize * GRID + x.clamp(0, GRID as i32 - 1) as usize];
    let mut out = vec![0.0; ERO_N * ERO_N];
    for j in 0..ERO_N {
        for i in 0..ERO_N {
            let (x, y) = (2 * i as i32, 2 * j as i32);
            let mut s = 0.0;
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let w = (2 - dx.abs()) * (2 - dy.abs());
                    s += at(x + dx, y + dy) * w as f32;
                }
            }
            out[j * ERO_N + i] = s / 16.0;
        }
    }
    out
}

/// Erosion grid back to the full grid, bilinear.
fn up2(src: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; GRID * GRID];
    let at = |i: usize, j: usize| src[j.min(ERO_N - 1) * ERO_N + i.min(ERO_N - 1)];
    for y in 0..GRID {
        for x in 0..GRID {
            let (i, j) = (x / 2, y / 2);
            let (fx, fy) = ((x % 2) as f32 * 0.5, (y % 2) as f32 * 0.5);
            let a = lerp(at(i, j), at(i + 1, j), fx);
            let b = lerp(at(i, j + 1), at(i + 1, j + 1), fx);
            out[y * GRID + x] = lerp(a, b, fy);
        }
    }
    out
}

fn percentile(v: &[f32], q: f32) -> f32 {
    let mut s: Vec<f32> = v.iter().step_by(3).copied().collect();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f32 * q) as usize]
}

fn box_blur(src: &[f32], r: i32) -> Vec<f32> {
    // Separable box blur with a running sum, clamped edges.
    let n = GRID as i32;
    let mut tmp = vec![0.0f32; src.len()];
    let mut out = vec![0.0f32; src.len()];
    let w = (2 * r + 1) as f32;
    for y in 0..n {
        let row = (y * n) as usize;
        let mut sum = 0.0;
        for k in -r..=r {
            sum += src[row + k.clamp(0, n - 1) as usize];
        }
        for x in 0..n {
            tmp[row + x as usize] = sum / w;
            sum += src[row + (x + r + 1).clamp(0, n - 1) as usize];
            sum -= src[row + (x - r).clamp(0, n - 1) as usize];
        }
    }
    for x in 0..n {
        let mut sum = 0.0;
        for k in -r..=r {
            sum += tmp[(k.clamp(0, n - 1) * n + x) as usize];
        }
        for y in 0..n {
            out[(y * n + x) as usize] = sum / w;
            sum += tmp[((y + r + 1).clamp(0, n - 1) * n + x) as usize];
            sum -= tmp[((y - r).clamp(0, n - 1) * n + x) as usize];
        }
    }
    out
}

impl TerrainMaps {
    /// `cell` is the grid spacing in metres and `vs` the vertical scale of the erosion run (1 on
    /// the 2 to 4 m grids), so the same thresholds mean the same thing on the coarse regional grid.
    fn from_erosion(base: &[f32], eroded: &[f32], flow_raw: &[f32], final_h: &[f32], cell: f32, vs: f32) -> Self {
        // Flow: log-compress, scaled so the top 0.3% of cells saturate.
        let hi = percentile(flow_raw, 0.997).max(1e-6);
        let lo = percentile(flow_raw, 0.5).max(1e-7);
        let flow: Vec<f32> = flow_raw
            .iter()
            .map(|&f| (((f / lo).max(1.0)).ln() / (hi / lo).max(1.001).ln()).clamp(0.0, 1.0))
            .collect();
        let flow = box_blur(&flow, 1);
        // Net change from erosion: positive soil gain is deposit, loss is cut.
        let diff: Vec<f32> = eroded.iter().zip(base).map(|(a, b)| a - b).collect();
        let gain = |x: f32| (x / (6.0 * vs)).clamp(0.0, 1.0);
        let loss = |x: f32| (-x / (14.0 * vs)).clamp(0.0, 1.0);
        let deposit = box_blur(&diff.iter().map(|&x| gain(x)).collect::<Vec<_>>(), 1);
        let cut = box_blur(&diff.iter().map(|&x| loss(x)).collect::<Vec<_>>(), 1);
        // Curvature: height difference to a wide average. Hollows are above their surroundings.
        let wide = box_blur(final_h, 5);
        let concave: Vec<f32> = final_h
            .iter()
            .zip(&wide)
            .map(|(h, w)| (0.5 + (w - h) * 0.22 * CELL / cell).clamp(0.0, 1.0))
            .collect();
        Self { flow, deposit, cut, concave }
    }

    /// Without an erosion run: the same maps from the height alone (no flow, deposit or cut).
    fn from_height_only(h: &[f32], cell: f32) -> Self {
        let wide = box_blur(h, 5);
        let concave = h
            .iter()
            .zip(&wide)
            .map(|(h, w)| (0.5 + (w - h) * 0.22 * CELL / cell).clamp(0.0, 1.0))
            .collect();
        let mut m = Self::blank();
        m.concave = concave;
        m
    }

    /// RGBA8: flow, deposit, cut, concave.
    fn to_bytes(&self) -> Vec<u8> {
        let mut data = Vec::with_capacity(GRID * GRID * 4);
        for i in 0..GRID * GRID {
            for v in [self.flow[i], self.deposit[i], self.cut[i], self.concave[i]] {
                data.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
        }
        data
    }
}

/// Four GRID x GRID layers in one array texture, each with its own mip chain:
/// near erosion maps, near ecology, regional erosion maps, regional ecology.
fn map_array_image(layers: Vec<Vec<u8>>) -> Image {
    let count = layers.len() as u32;
    let mut all = Vec::new();
    let mut template: Option<Image> = None;
    for layer in layers {
        let img = grid_image(layer, TextureFormat::Rgba8Unorm);
        all.extend_from_slice(img.data.as_ref().expect("grid data"));
        template = Some(img);
    }
    let mut img = template.expect("at least one layer");
    img.data = Some(all);
    img.texture_descriptor.size.depth_or_array_layers = count;
    img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    img
}

/// A bright and a dark noise of the ground, used by the ecology rules below.
fn wind_dir() -> Vec2 {
    Vec2::new(0.86, 0.5)
}

/// Where the snow line sits at `p`: it wobbles by about 130 m.
fn snow_line_at(p: Vec2, seed: u32) -> f32 {
    SNOW_LINE + noised(p * 0.0011, seed ^ 0xb1).x * 110.0 + noised(p * 0.0047, seed ^ 0xb2).x * 35.0
}

/// How thickly trees stand, 0 to 1. Falls off with altitude (the tree line wobbles), steepness
/// (`slope` is 1 minus the normal's up part), and dry ground, and breaks into patches.
fn forest_density(p: Vec2, h: f32, slope: f32, moisture: f32, seed: u32) -> f32 {
    let patch = 0.5 + 0.5 * noised(p * 0.0055, seed ^ 0xc1).x + 0.25 * noised(p * 0.021, seed ^ 0xc2).x;
    let line = TREE_LINE + noised(p * 0.0021, seed ^ 0xc3).x * 80.0;
    let alt = 1.0 - smooth(line - 190.0, line + 70.0, h);
    let steep = 1.0 - smooth(0.25, 0.46, slope);
    smooth(tune("f0", 0.12), tune("f1", 0.46), patch * (0.65 + 0.55 * moisture)) * alt * steep * smooth(1.5, 3.5, h)
}

/// Ecology per cell, RGBA8: R snow (altitude over the snow line, plus what the wind piles into
/// hollows and lee slopes, minus what it scours off ridges; 0.5 is the line, 800 m full scale),
/// G forest density, B moisture, A unused. Used for the near world (2 m) and the regional one.
fn eco_map(h: &[f32], maps: &TerrainMaps, cell: f32, seed: u32) -> (Vec<u8>, Vec<f32>) {
    let n = GRID as i32;
    let half = (GRID as f32 - 1.0) * 0.5 * cell;
    let at = |x: i32, y: i32| h[(y.clamp(0, n - 1) * n + x.clamp(0, n - 1)) as usize];
    let wind = wind_dir();
    let mut forest_out = vec![0.0f32; GRID * GRID];
    let rows: Vec<[u8; 4]> = par_grid(|c, r| {
        let (x, y) = (c as i32, r as i32);
        let i = r * GRID + c;
        let p = Vec2::new(c as f32 * cell - half, r as f32 * cell - half);
        let hh = h[i];
        let gx = (at(x + 1, y) - at(x - 1, y)) / (2.0 * cell);
        let gz = (at(x, y + 1) - at(x, y - 1)) / (2.0 * cell);
        let slope = 1.0 - 1.0 / (1.0 + gx * gx + gz * gz).sqrt();
        // The surface faces down the slope. Wind blows along `wind`; lee faces point the same way.
        let face = Vec2::new(-gx, -gz);
        let lee = (face.dot(wind) / (face.length() + 0.05) * (face.length() * 4.0).min(1.0)).clamp(-1.0, 1.0);
        let c01 = (maps.concave[i] - 0.5) * 2.0;
        let accum = 0.55 * c01 + 0.5 * lee;
        let pot = (hh - snow_line_at(p, seed)) + 170.0 * accum;
        let moisture = (0.5
            + 0.25 * noised(p * 0.0032, seed ^ 0xd1).x
            + 0.5 * (maps.flow[i] - 0.4)
            + 0.25 * c01
            - 0.3 * smooth(100.0, 700.0, hh)
            - 0.15 * lee)
            .clamp(0.0, 1.0);
        let forest = forest_density(p, hh, slope, moisture, seed);
        let b = |v: f32| (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        [b(0.5 + pot / 800.0), b(forest), b(moisture), 255]
    })
    .into_iter()
    .collect::<Vec<[u8; 4]>>();
    let mut bytes = Vec::with_capacity(GRID * GRID * 4);
    for (i, px) in rows.iter().enumerate() {
        bytes.extend_from_slice(px);
        forest_out[i] = px[1] as f32 / 255.0;
    }
    (bytes, forest_out)
}

/// Catmull-Rom sample of a GRID x GRID array, `half` is the half size of the world it covers.
fn sample_cubic(data: &[f32], p: Vec2, half: f32) -> f32 {
    let cell = half * 2.0 / (GRID as f32 - 1.0);
    let g = (p + Vec2::splat(half)) / cell;
    let g = g.clamp(Vec2::splat(1.0), Vec2::splat(GRID as f32 - 3.0));
    let (ix, iy) = (g.x.floor() as i32, g.y.floor() as i32);
    let (fx, fy) = (g.x - ix as f32, g.y - iy as f32);
    let w = |t: f32| {
        [
            0.5 * (-t * t * t + 2.0 * t * t - t),
            0.5 * (3.0 * t * t * t - 5.0 * t * t + 2.0),
            0.5 * (-3.0 * t * t * t + 4.0 * t * t + t),
            0.5 * (t * t * t - t * t),
        ]
    };
    let (wx, wy) = (w(fx), w(fy));
    let mut sum = 0.0;
    for (j, wyj) in wy.iter().enumerate() {
        let row = ((iy + j as i32 - 1) as usize) * GRID;
        for (i, wxi) in wx.iter().enumerate() {
            sum += data[row + (ix + i as i32 - 1) as usize] * wxi * wyj;
        }
    }
    sum
}

/// A GRID x GRID RGBA8 image with a box-filtered mip chain and clamped edges.
fn grid_image(data: Vec<u8>, format: TextureFormat) -> Image {
    let mut img = Image::new(
        Extent3d {
            width: GRID as u32,
            height: GRID as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    // Mips: plain averages, these are data and not colour.
    let (mut w, mut h) = (GRID, GRID);
    let mut level = img.data.take().unwrap();
    let mut all = level.clone();
    let mut levels = 1;
    while w > 1 || h > 1 {
        let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
        let mut next = vec![0u8; nw * nh * 4];
        for y in 0..nh {
            for x in 0..nw {
                for c in 0..4 {
                    let mut sum = 0u32;
                    for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        let sx = (x * 2 + dx).min(w - 1);
                        let sy = (y * 2 + dy).min(h - 1);
                        sum += level[(sy * w + sx) * 4 + c] as u32;
                    }
                    next[(y * nw + x) * 4 + c] = ((sum + 2) / 4) as u8;
                }
            }
        }
        level = next;
        w = nw;
        h = nh;
        all.extend_from_slice(&level);
        levels += 1;
    }
    img.data = Some(all);
    img.texture_descriptor.mip_level_count = levels;
    img.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    img
}

#[derive(Resource)]
struct Heightfield {
    h: Vec<f32>,
    maps: TerrainMaps,
    /// Height before erosion, for before and after pictures.
    base: Vec<f32>,
    seed: u32,
    /// The regional world (28 km, 28 m cells): height before erosion, the change erosion made,
    /// and the maps made from it. The far ring and the shader's distant ground use these.
    reg_base: Vec<f32>,
    reg_delta: Vec<f32>,
    reg_maps: TerrainMaps,
    /// Ecology bytes (snow, forest, moisture) for the near and the regional world.
    eco: Vec<u8>,
    reg_eco: Vec<u8>,
    /// Forest density 0..1 per near cell, for tree scatter.
    forest: Vec<f32>,
}

impl Heightfield {
    fn generate(seed: u32) -> Self {
        let started = Instant::now();
        let ms = |t: &Instant| t.elapsed().as_secs_f32() * 1000.0;
        let skip = std::env::var("OCAK_DEBUG").is_ok_and(|v| v.contains("noerosion"));

        // ---- regional world: ranges to the horizon, eroded once on a coarse grid.
        let reg_world = |col: usize, row: usize| Vec2::new(col as f32 * REG_CELL - REG_HALF, row as f32 * REG_CELL - REG_HALF);
        let reg_oct = octaves_for(4.0 * REG_CELL);
        let reg_base = par_grid(|c, r| mountain_base(reg_world(c, r), seed, reg_oct).0);
        println!("regional base: {:.0} ms ({reg_oct:.1} octaves)", ms(&started));
        let mut reg_h = reg_base.clone();
        let mut reg_flow = None;
        if !skip {
            let cfg = ErosionConfig::regional();
            let vs = REG_CELL / 4.0;
            match erode_on_gpu(&reg_base, GRID, REG_CELL, vs, seed ^ 0x5eed, &cfg) {
                Ok(out) => {
                    println!("regional erosion: {} iterations in {:.0} ms", cfg.iters, out.gpu_ms);
                    let strength: f32 = std::env::var("OCAK_REG_STRENGTH")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(1.0);
                    reg_h = reg_base
                        .iter()
                        .zip(&out.height)
                        .map(|(b, e)| b + (e - b) * strength)
                        .collect();
                    reg_flow = Some(out.flow);
                }
                Err(e) => eprintln!("regional erosion failed: {e}"),
            }
        }
        let reg_delta: Vec<f32> = reg_h.iter().zip(&reg_base).map(|(a, b)| a - b).collect();
        let reg_maps = match reg_flow {
            Some(flow) => TerrainMaps::from_erosion(&reg_base, &reg_h, &flow, &reg_h, REG_CELL, REG_CELL / 4.0),
            None => TerrainMaps::from_height_only(&reg_h, REG_CELL),
        };
        println!("regional world: {:.0} ms", ms(&started));

        // ---- near world: the same land with every octave, plus the regional change, smooth.
        let world = |col: usize, row: usize| Vec2::new(col as f32 * CELL - HALF, row as f32 * CELL - HALF);
        let near_oct = octaves_for(8.0);
        let base_hills: Vec<(f32, f32)> = par_grid(|c, r| {
            let p = world(c, r);
            let (h, hills) = mountain_base(p, seed, near_oct);
            (h + sample_cubic(&reg_delta, p, REG_HALF), hills)
        });
        let base: Vec<f32> = base_hills.iter().map(|v| v.0).collect();
        println!("base heights: {:.0} ms", ms(&started));

        let cfg = ErosionConfig::from_env();
        let mut land = base.clone();
        let mut flow_raw = None;
        if !skip {
            let coarse = down2(&base);
            match erode_on_gpu(&coarse, ERO_N, ERO_CELL, 1.0, seed, &cfg) {
                Ok(out) => {
                    println!("erosion: {} iterations in {:.0} ms", cfg.iters, out.gpu_ms);
                    // Only the change carries over, so the 2 m detail of the base stays.
                    let delta: Vec<f32> = out.height.iter().zip(&coarse).map(|(a, b)| a - b).collect();
                    let delta = up2(&delta);
                    let strength: f32 = std::env::var("OCAK_ERO_STRENGTH")
                        .ok()
                        .and_then(|s| s.parse().ok())
                        .unwrap_or(3.0);
                    // Meadows stay smooth: erosion shows on slopes and on high ground.
                    let mask: Vec<f32> = (0..GRID * GRID)
                        .map(|i| {
                            let (x, y) = ((i % GRID) as i32, (i / GRID) as i32);
                            let at = |dx: i32, dy: i32| {
                                base[(y + dy).clamp(0, GRID as i32 - 1) as usize * GRID + (x + dx).clamp(0, GRID as i32 - 1) as usize]
                            };
                            let gx = (at(2, 0) - at(-2, 0)) / (4.0 * CELL);
                            let gy = (at(0, 2) - at(0, -2)) / (4.0 * CELL);
                            let slope = 1.0 - 1.0 / (1.0 + gx * gx + gy * gy).sqrt();
                            // Fade to nothing at the world edge, where the far ring takes over
                            // and has only the regional erosion.
                            let edge = (x.min(GRID as i32 - 1 - x)).min(y.min(GRID as i32 - 1 - y)) as f32 * CELL;
                            smooth(0.04, 0.16, slope).max(smooth(60.0, 160.0, base[i])) * smooth(30.0, 330.0, edge)
                        })
                        .collect();
                    let mask = box_blur(&mask, 6);
                    land = base
                        .iter()
                        .zip(&delta)
                        .zip(&mask)
                        .map(|((b, d), m)| b + d * strength * m)
                        .collect();
                    flow_raw = Some(up2(&out.flow));
                }
                Err(e) => eprintln!("erosion failed, using the uneroded land: {e}"),
            }
        }
        let eroded = land.clone();
        let h = par_grid(|c, r| {
            let i = r * GRID + c;
            terrain_finish(land[i], base_hills[i].1, world(c, r), seed)
        });
        let maps = match flow_raw {
            Some(flow) => TerrainMaps::from_erosion(&base, &eroded, &flow, &h, CELL, 1.0),
            None => TerrainMaps::from_height_only(&h, CELL),
        };
        let (eco, forest) = eco_map(&h, &maps, CELL, seed);
        let (reg_eco, _) = eco_map(&reg_h, &reg_maps, REG_CELL, seed);
        println!("heightfield maps: {:.0} ms", ms(&started));
        Self { h, maps, base, seed, reg_base, reg_delta, reg_maps, eco, reg_eco, forest }
    }

    /// Forest density (0..1) at a world position inside the world, bilinear.
    fn forest_at(&self, p: Vec2) -> f32 {
        let g = ((p + Vec2::splat(HALF)) / CELL).clamp(Vec2::ZERO, Vec2::splat(GRID as f32 - 1.001));
        let (x0, z0) = (g.x.floor(), g.y.floor());
        let (fx, fz) = (g.x - x0, g.y - z0);
        let (ix, iz) = (x0 as usize, z0 as usize);
        let f = |x: usize, z: usize| self.forest[z * GRID + x];
        lerp(lerp(f(ix, iz), f(ix + 1, iz), fx), lerp(f(ix, iz + 1), f(ix + 1, iz + 1), fx), fz)
    }

    fn at(&self, ix: i32, iz: i32) -> f32 {
        let ix = ix.clamp(0, GRID as i32 - 1) as usize;
        let iz = iz.clamp(0, GRID as i32 - 1) as usize;
        self.h[iz * GRID + ix]
    }

    /// Height at a world position, bilinear.
    fn sample(&self, p: Vec2) -> f32 {
        let g = (p + Vec2::splat(HALF)) / CELL;
        let x0 = g.x.floor();
        let z0 = g.y.floor();
        let (fx, fz) = (g.x - x0, g.y - z0);
        let (ix, iz) = (x0 as i32, z0 as i32);
        let a = lerp(self.at(ix, iz), self.at(ix + 1, iz), fx);
        let b = lerp(self.at(ix, iz + 1), self.at(ix + 1, iz + 1), fx);
        lerp(a, b, fz)
    }

    fn normal_at_index(&self, ix: i32, iz: i32) -> Vec3 {
        self.normal_at_index_step(ix, iz, 1)
    }

    /// Normal from differences over `s` cells. Coarse levels of detail use a wider step, which
    /// filters the detail they cannot show and avoids aliased shading on distant slopes.
    fn normal_at_index_step(&self, ix: i32, iz: i32, s: i32) -> Vec3 {
        let dx = self.at(ix + s, iz) - self.at(ix - s, iz);
        let dz = self.at(ix, iz + s) - self.at(ix, iz - s);
        let k = 2.0 * CELL * s as f32;
        Vec3::new(-dx / k, 1.0, -dz / k).normalize()
    }

    fn normal(&self, p: Vec2) -> Vec3 {
        let g = (p + Vec2::splat(HALF)) / CELL;
        self.normal_at_index(g.x.round() as i32, g.y.round() as i32)
    }

    /// Where grass grows. Matches the terrain shader's idea of a grass area.
    fn grass_mask(&self, p: Vec2) -> f32 {
        let h = self.sample(p);
        let slope = 1.0 - self.normal(p).y;
        (1.0 - smooth(0.15, 0.28, slope)) * smooth(1.3, 3.0, h - WATER_Y) * (1.0 - smooth(TREE_LINE + 100.0, TREE_LINE + 420.0, h))
    }
}

// ---------------------------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------------------------

/// The terrain material: grass, rock and dirt blended in the shader. With `mode` 1 it renders
/// plain rock (triplanar in world space) so scattered boulders match the cliffs.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct TerrainExt {
    /// Layers: 0 grass, 1 rock, 2 dirt, 3 snow, 4 scree. Base colour (sRGB).
    #[texture(100, dimension = "2d_array")]
    #[sampler(101)]
    diff: Handle<Image>,
    /// Normal maps (OpenGL).
    #[texture(102, dimension = "2d_array")]
    nor: Handle<Image>,
    /// R ambient occlusion, G roughness, B height.
    #[texture(103, dimension = "2d_array")]
    arm: Handle<Image>,
    /// Four layers: near erosion maps (flow, deposit, cut, concave), near ecology (snow,
    /// forest, moisture), regional erosion maps, regional ecology.
    #[texture(104, dimension = "2d_array")]
    maps: Handle<Image>,
    #[uniform(105)]
    params: TerrainParams,
    /// Far colour of the ground in rgb, tree canopy density in alpha.
    #[texture(106)]
    colors: Handle<Image>,
}

#[derive(ShaderType, Debug, Clone)]
struct TerrainParams {
    /// Metres per texture repeat: x grass, y rock, z dirt, w snow.
    tiling: Vec4,
    /// x scree, y rock detail, z large-scale variation, w half world size.
    tiling2: Vec4,
    /// x water level, y mode (0 terrain, 1 rock object), z snow line, w debug.
    levels: Vec4,
    /// x tree line, y half size of the regional world, z unused, w unused.
    alt: Vec4,
}

impl MaterialExtension for TerrainExt {
    fn fragment_shader() -> ShaderRef {
        "shaders/ocak_landscape/terrain.wesl".into()
    }
}

/// The water material extension.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct WaterExt {
    #[texture(100)]
    #[sampler(101)]
    normals: Handle<Image>,
    #[uniform(102)]
    params: WaterParams,
    #[texture(103, sample_type = "float", filterable = false)]
    heights: Handle<Image>,
    /// Far colour of the land, for the reflection of the shore and the mountains.
    #[texture(104)]
    colors: Handle<Image>,
}

#[derive(ShaderType, Debug, Clone)]
struct WaterParams {
    shallow_color: Vec4,
    deep_color: Vec4,
    foam_color: Vec4,
    /// x water level, y half world size, z grid points, w wave strength.
    levels: Vec4,
    /// Wave texture scales in metres per repeat (x, y, z) and w water clarity.
    waves: Vec4,
}

impl MaterialExtension for WaterExt {
    fn fragment_shader() -> ShaderRef {
        "shaders/ocak_landscape/water.wesl".into()
    }
}

type TerrainMaterial = ExtendedMaterial<StandardMaterial, TerrainExt>;
type WaterMaterial = ExtendedMaterial<StandardMaterial, WaterExt>;

fn material_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    })
}

/// Decode a JPEG and build a full mip chain on the CPU, filtered by colour space.
fn material_texture(bytes: &[u8], srgb: bool) -> Image {
    let mut img = Image::from_buffer(
        bytes,
        ImageType::Extension("jpg"),
        CompressedImageFormats::NONE,
        srgb,
        material_sampler(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .expect("decode texture");
    let kind = if srgb {
        MaterialMip::Srgb
    } else {
        MaterialMip::TangentNormal
    };
    let (mut w, mut h) = (img.width() as usize, img.height() as usize);
    let mut level = img.data.take().expect("texture data");
    let mut all = level.clone();
    let mut levels = 1;
    while w > 1 || h > 1 {
        level = kind.downsample(&level, w, h);
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        all.extend_from_slice(&level);
        levels += 1;
    }
    img.data = Some(all);
    img.texture_descriptor.mip_level_count = levels;
    img
}

/// Decode a 1k JPEG to RGBA8 pixels.
fn decode_rgba(bytes: &[u8], srgb: bool) -> Vec<u8> {
    let img = Image::from_buffer(
        bytes,
        ImageType::Extension("jpg"),
        CompressedImageFormats::NONE,
        srgb,
        ImageSampler::Default,
        RenderAssetUsages::MAIN_WORLD,
    )
    .expect("decode texture");
    assert_eq!((img.width(), img.height()), (1024, 1024), "layers must be 1k");
    img.data.expect("texture data")
}

/// A 2D array texture from equally sized RGBA8 layers, with a full mip chain per layer.
fn texture_array(layers: &[Vec<u8>], kind: MaterialMip, srgb: bool) -> Image {
    const S: usize = 1024;
    let mut all = Vec::new();
    let mut levels = 1;
    for layer in layers {
        let (mut w, mut h) = (S, S);
        let mut level = layer.clone();
        all.extend_from_slice(&level);
        levels = 1;
        while w > 1 || h > 1 {
            level = kind.downsample(&level, w, h);
            w = (w / 2).max(1);
            h = (h / 2).max(1);
            all.extend_from_slice(&level);
            levels += 1;
        }
    }
    let format = if srgb {
        TextureFormat::Rgba8UnormSrgb
    } else {
        TextureFormat::Rgba8Unorm
    };
    let mut img = Image::new_fill(
        Extent3d {
            width: S as u32,
            height: S as u32,
            depth_or_array_layers: layers.len() as u32,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    img.data = Some(all);
    img.texture_descriptor.mip_level_count = levels;
    img.sampler = material_sampler();
    img.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    img
}

macro_rules! layer_bytes {
    ($name:literal, $kind:literal) => {
        include_bytes!(concat!("../../assets/ocak_landscape/", $name, "_", $kind, ".jpg")) as &[u8]
    };
}

/// The three texture arrays of the terrain: colour, normals, and AO/roughness/height.
fn terrain_textures() -> (Image, Image, Image) {
    // Order must match the layer constants in terrain.wesl: grass, rock, dirt, snow, scree.
    let diff: Vec<Vec<u8>> = [
        layer_bytes!("grass", "diff"),
        layer_bytes!("rock", "diff"),
        layer_bytes!("dirt", "diff"),
        layer_bytes!("snow", "diff"),
        layer_bytes!("scree", "diff"),
    ]
    .iter()
    .map(|b| decode_rgba(b, true))
    .collect();
    let nor: Vec<Vec<u8>> = [
        layer_bytes!("grass", "nor_gl"),
        layer_bytes!("rock", "nor_gl"),
        layer_bytes!("dirt", "nor_gl"),
        layer_bytes!("snow", "nor_gl"),
        layer_bytes!("scree", "nor_gl"),
    ]
    .iter()
    .map(|b| decode_rgba(b, false))
    .collect();
    let arm_src = [
        layer_bytes!("grass", "arm"),
        layer_bytes!("rock", "arm"),
        layer_bytes!("dirt", "arm"),
        layer_bytes!("snow", "arm"),
        layer_bytes!("scree", "arm"),
    ];
    let disp_src = [
        layer_bytes!("grass", "disp"),
        layer_bytes!("rock", "disp"),
        layer_bytes!("dirt", "disp"),
        layer_bytes!("snow", "disp"),
        layer_bytes!("scree", "disp"),
    ];
    let arm: Vec<Vec<u8>> = arm_src
        .iter()
        .zip(disp_src.iter())
        .map(|(a, d)| {
            let mut a = decode_rgba(a, false);
            let d = decode_rgba(d, false);
            for (pa, pd) in a.chunks_exact_mut(4).zip(d.chunks_exact(4)) {
                pa[2] = pd[0];
            }
            a
        })
        .collect();
    (
        texture_array(&diff, MaterialMip::Srgb, true),
        texture_array(&nor, MaterialMip::TangentNormal, false),
        texture_array(&arm, MaterialMip::Linear, false),
    )
}

/// A tileable normal map from wrapped fBm noise. Ridged octaves give choppy crests.
fn wave_normal_map(seed: u32) -> Image {
    const N: usize = 256;
    let mut height = vec![0.0f32; N * N];
    for y in 0..N {
        for x in 0..N {
            let (u, v) = (x as f32 / N as f32, y as f32 / N as f32);
            let mut s = 0.0;
            let mut amp = 1.0;
            let mut period = 4.0;
            for o in 0..6u32 {
                let n = tile_noise(Vec2::new(u, v) * period, period as i32, seed.wrapping_add(o * 31));
                // Mix smooth and ridged so waves have crests but no regular lattice.
                let r = 1.0 - n.abs();
                s += amp * (0.5 * n + 0.5 * r * r);
                amp *= 0.55;
                period *= 2.0;
            }
            height[y * N + x] = s;
        }
    }
    let mut data = Vec::with_capacity(N * N * 4);
    for y in 0..N {
        for x in 0..N {
            let h = |dx: i32, dy: i32| {
                let xx = (x as i32 + dx).rem_euclid(N as i32) as usize;
                let yy = (y as i32 + dy).rem_euclid(N as i32) as usize;
                height[yy * N + xx]
            };
            let dx = (h(1, 0) - h(-1, 0)) * 3.2;
            let dy = (h(0, 1) - h(0, -1)) * 3.2;
            let n = Vec3::new(-dx, -dy, 1.0).normalize();
            data.extend_from_slice(&[
                ((n.x * 0.5 + 0.5) * 255.0) as u8,
                ((n.y * 0.5 + 0.5) * 255.0) as u8,
                ((n.z * 0.5 + 0.5) * 255.0) as u8,
                255,
            ]);
        }
    }
    let mut img = Image::new(
        Extent3d {
            width: N as u32,
            height: N as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    // Mips filtered as normals so the waves flatten with distance instead of shimmering.
    let (mut w, mut h) = (N, N);
    let mut level = img.data.take().unwrap();
    let mut all = level.clone();
    let mut levels = 1;
    while w > 1 || h > 1 {
        level = MaterialMip::TangentNormal.downsample(&level, w, h);
        w = (w / 2).max(1);
        h = (h / 2).max(1);
        all.extend_from_slice(&level);
        levels += 1;
    }
    img.data = Some(all);
    img.texture_descriptor.mip_level_count = levels;
    img.sampler = material_sampler();
    img
}

/// Value noise that repeats every `period` lattice cells.
fn tile_noise(p: Vec2, period: i32, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let (ix, iy) = (i.x as i32, i.y as i32);
    let u = f * f * (3.0 - 2.0 * f);
    let h = |x: i32, y: i32| hash2(x.rem_euclid(period), y.rem_euclid(period), seed);
    let a = lerp(h(ix, iy), h(ix + 1, iy), u.x);
    let b = lerp(h(ix, iy + 1), h(ix + 1, iy + 1), u.x);
    lerp(a, b, u.y)
}

fn height_texture(hf: &Heightfield) -> Image {
    let mut data = Vec::with_capacity(GRID * GRID * 4);
    for v in &hf.h {
        data.extend_from_slice(&v.to_le_bytes());
    }
    Image::new(
        Extent3d {
            width: GRID as u32,
            height: GRID as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::R32Float,
        RenderAssetUsages::RENDER_WORLD,
    )
}

// ---------------------------------------------------------------------------------------------
// Mesh building
// ---------------------------------------------------------------------------------------------

#[derive(Default, Clone)]
struct MeshData {
    pos: Vec<[f32; 3]>,
    nor: Vec<[f32; 3]>,
    col: Vec<[f32; 4]>,
    idx: Vec<u32>,
}

impl MeshData {
    fn vertex(&mut self, p: Vec3, c: Vec4) -> u32 {
        self.pos.push(p.to_array());
        self.col.push(c.to_array());
        self.nor.push([0.0, 1.0, 0.0]);
        (self.pos.len() - 1) as u32
    }
    fn tri(&mut self, a: u32, b: u32, c: u32) {
        self.idx.extend_from_slice(&[a, b, c]);
    }
    /// A triangle that always faces `outward`.
    fn tri_facing(&mut self, a: u32, b: u32, c: u32, outward: Vec3) {
        let (pa, pb, pc) = (
            Vec3::from(self.pos[a as usize]),
            Vec3::from(self.pos[b as usize]),
            Vec3::from(self.pos[c as usize]),
        );
        if (pb - pa).cross(pc - pa).dot(outward) >= 0.0 {
            self.tri(a, b, c);
        } else {
            self.tri(a, c, b);
        }
    }
    fn smooth_normals(&mut self) {
        let mut acc = vec![Vec3::ZERO; self.pos.len()];
        for t in self.idx.chunks_exact(3) {
            let (a, b, c) = (t[0] as usize, t[1] as usize, t[2] as usize);
            let (pa, pb, pc) = (
                Vec3::from(self.pos[a]),
                Vec3::from(self.pos[b]),
                Vec3::from(self.pos[c]),
            );
            let n = (pb - pa).cross(pc - pa);
            acc[a] += n;
            acc[b] += n;
            acc[c] += n;
        }
        for (n, a) in self.nor.iter_mut().zip(acc) {
            *n = a.try_normalize().unwrap_or(Vec3::Y).to_array();
        }
    }
    fn append(&mut self, other: &MeshData, transform: Mat4, tint: Vec4) {
        let base = self.pos.len() as u32;
        let normal_mat = Mat3::from_mat4(transform).inverse().transpose();
        for i in 0..other.pos.len() {
            self.pos
                .push(transform.transform_point3(Vec3::from(other.pos[i])).to_array());
            self.nor.push(
                (normal_mat * Vec3::from(other.nor[i]))
                    .normalize_or_zero()
                    .to_array(),
            );
            self.col
                .push((Vec4::from(other.col[i]) * tint).to_array());
        }
        self.idx.extend(other.idx.iter().map(|i| i + base));
    }
    fn into_mesh(self) -> Mesh {
        let uv: Vec<[f32; 2]> = self.pos.iter().map(|p| [p[0] * 0.1, p[2] * 0.1]).collect();
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::RENDER_WORLD,
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, self.pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, self.nor)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, self.col)
        .with_inserted_indices(Indices::U32(self.idx))
    }
}

fn lin(r: f32, g: f32, b: f32) -> Vec4 {
    Color::srgb(r, g, b).to_linear().to_vec4()
}

/// One terrain chunk at a level of detail. Vertices are in world space. Skirts hide cracks
/// between neighbours that use different levels.
fn build_chunk_mesh(hf: &Heightfield, cx: usize, cz: usize, lod: usize) -> Mesh {
    let step = 1usize << lod;
    let n = CHUNK_QUADS / step;
    let side = n + 1;
    let (gx0, gz0) = (cx * CHUNK_QUADS, cz * CHUNK_QUADS);
    let skirt = 6.0 * step as f32 + 3.0;

    // Filtered heights with a one vertex margin. Coarse levels average the cells they cover, so
    // fine bumps do not alias into a visible grid in the vertices or the normals.
    let fside = side + 2;
    let mut fh = vec![0.0f32; fside * fside];
    for j in 0..fside {
        for i in 0..fside {
            let ix = (gx0 + i * step) as i32 - step as i32;
            let iz = (gz0 + j * step) as i32 - step as i32;
            fh[j * fside + i] = if step == 1 {
                hf.at(ix, iz)
            } else {
                let r = (step / 2) as i32;
                let mut sum = 0.0;
                for dz in -r..=r {
                    for dx in -r..=r {
                        sum += hf.at(ix + dx, iz + dz);
                    }
                }
                sum / ((2 * r + 1) * (2 * r + 1)) as f32
            };
        }
    }
    let spacing = CELL * step as f32;
    let mut pos = Vec::with_capacity(side * side + 4 * side);
    let mut nor = Vec::with_capacity(side * side + 4 * side);
    for j in 0..side {
        for i in 0..side {
            let (ix, iz) = ((gx0 + i * step) as i32, (gz0 + j * step) as i32);
            let f = |di: usize, dj: usize| fh[(j + dj) * fside + i + di];
            let y = f(1, 1);
            let dx = f(2, 1) - f(0, 1);
            let dz = f(1, 2) - f(1, 0);
            pos.push([ix as f32 * CELL - HALF, y, iz as f32 * CELL - HALF]);
            nor.push(
                Vec3::new(-dx / (2.0 * spacing), 1.0, -dz / (2.0 * spacing))
                    .normalize()
                    .to_array(),
            );
        }
    }
    let mut idx: Vec<u32> = Vec::with_capacity(n * n * 6 + 4 * n * 6);
    let at = |i: usize, j: usize| (j * side + i) as u32;
    for j in 0..n {
        for i in 0..n {
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i, j + 1), at(i + 1, j + 1));
            idx.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
    // Skirts: copy each border vertex and drop it.
    let mut skirt_strip = |border: Vec<u32>, outward: Vec3| {
        let base = pos.len() as u32;
        for &v in &border {
            let mut p = pos[v as usize];
            p[1] -= skirt;
            pos.push(p);
            nor.push(nor[v as usize]);
        }
        for k in 0..border.len() - 1 {
            let (t0, t1) = (border[k], border[k + 1]);
            let (b0, b1) = (base + k as u32, base + k as u32 + 1);
            for tri in [[t0, t1, b0], [t1, b1, b0]] {
                let pa = Vec3::from(pos[tri[0] as usize]);
                let pb = Vec3::from(pos[tri[1] as usize]);
                let pc = Vec3::from(pos[tri[2] as usize]);
                if (pb - pa).cross(pc - pa).dot(outward) >= 0.0 {
                    idx.extend_from_slice(&tri);
                } else {
                    idx.extend_from_slice(&[tri[0], tri[2], tri[1]]);
                }
            }
        }
    };
    skirt_strip((0..side).map(|i| at(i, 0)).collect(), -Vec3::Z);
    skirt_strip((0..side).map(|i| at(i, n)).collect(), Vec3::Z);
    skirt_strip((0..side).map(|j| at(0, j)).collect(), -Vec3::X);
    skirt_strip((0..side).map(|j| at(n, j)).collect(), Vec3::X);

    let uv: Vec<[f32; 2]> = pos
        .iter()
        .map(|p| [(p[0] + HALF) / WORLD, (p[2] + HALF) / WORLD])
        .collect();
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::RENDER_WORLD,
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, nor)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
    .with_inserted_indices(Indices::U32(idx))
}

/// Height of the land beyond the world edge: it starts at the edge height and turns into big,
/// smooth mountain ranges that fade toward the horizon.
fn far_height(p: Vec2, seed: u32, hf: &Heightfield, octaves: f32) -> f32 {
    let d = (p.x.abs().max(p.y.abs()) - HALF).max(0.0);
    let inside = Vec2::new(p.x.clamp(-HALF, HALF), p.y.clamp(-HALF, HALF));
    // The same land as inside, with the regional erosion added, and fewer octaves far away.
    let land = |q: Vec2| mountain_base(q, seed, octaves).0 + sample_cubic(&hf.reg_delta, q, REG_HALF);
    let far = land(p);
    // The edge height, blurred over a wide window so the carried offset has no fine streaks.
    // Exact at the edge (a blur here leaves a step on steep slopes, and a crack shows through it).
    let edge_h = hf.sample(inside);
    let edge_plain = land(inside);
    // Carry the difference between the real edge and the plain noise outward, fading.
    let offset = edge_h - edge_plain;
    // The last stretch sinks a little, so the ring has no wall at its rim; haze hides the rest.
    let rim = smooth(0.6 * REG_HALF, REG_HALF, p.x.abs().max(p.y.abs()));
    // The ring starts a few metres under the world's edge, so a coarse level of detail on the
    // chunks (which can sit above or below the exact height) never opens a crack between them.
    let tuck = 7.0 * (1.0 - smooth(0.0, 160.0, d));
    (far + offset * (1.0 - smooth(0.0, 350.0, d))) * (1.0 - 0.55 * rim) - tuck
}

/// A ring of land around the world: square rings that grow geometrically, so detail is dense
/// near the edge and coarse at the horizon. The inner edge has a skirt that hides the seam.
fn build_far_ring(hf: &Heightfield, seed: u32) -> Mesh {
    const RINGS: usize = 140;
    const PER_SIDE: usize = 256;
    let outer = REG_HALF - 150.0;
    let ratio = (outer / HALF).powf(1.0 / RINGS as f32);
    let ring_pos = |k: usize, t: usize| -> Vec2 {
        let s = HALF * ratio.powi(k as i32);
        let side = (t / PER_SIDE) % 4;
        let u = (t % PER_SIDE) as f32 / PER_SIDE as f32;
        match side {
            0 => Vec2::new(-s + 2.0 * s * u, -s),
            1 => Vec2::new(s, -s + 2.0 * s * u),
            2 => Vec2::new(s - 2.0 * s * u, s),
            _ => Vec2::new(-s, s - 2.0 * s * u),
        }
    };
    let n = PER_SIDE * 4;
    let mut m = MeshData::default();
    let mut grid = vec![0u32; (RINGS + 1) * n];
    for k in 0..=RINGS {
        // Keep only the octaves this ring's vertex spacing can show.
        let s = HALF * ratio.powi(k as i32);
        let spacing = (s * (ratio - 1.0)).max(2.0 * s / PER_SIDE as f32);
        let octaves = octaves_for(spacing * 3.5);
        for t in 0..n {
            let p = ring_pos(k, t);
            grid[k * n + t] = m.vertex(Vec3::new(p.x, far_height(p, seed, hf, octaves), p.y), Vec4::ONE);
        }
    }
    for k in 0..RINGS {
        for t in 0..n {
            let t1 = (t + 1) % n;
            let (a, b) = (grid[k * n + t], grid[k * n + t1]);
            let (c, d) = (grid[(k + 1) * n + t], grid[(k + 1) * n + t1]);
            m.tri_facing(a, b, c, Vec3::Y);
            m.tri_facing(b, d, c, Vec3::Y);
        }
    }
    m.smooth_normals();
    // Skirt under the inner edge, with its own vertices so the normals stay clean.
    let mut top = Vec::new();
    let mut low = Vec::new();
    for t in 0..n {
        let p = ring_pos(0, t);
        let y = m.pos[grid[t] as usize][1];
        let nor = m.nor[grid[t] as usize];
        top.push(m.vertex(Vec3::new(p.x, y, p.y), Vec4::ONE));
        low.push(m.vertex(Vec3::new(p.x, y - 150.0, p.y), Vec4::ONE));
        m.nor[top[t] as usize] = nor;
        m.nor[low[t] as usize] = nor;
    }
    for t in 0..n {
        let t1 = (t + 1) % n;
        let c = Vec3::from(m.pos[top[t] as usize]);
        let out = Vec3::new(c.x, 0.0, c.z);
        m.tri_facing(top[t], top[t1], low[t], out);
        m.tri_facing(top[t1], low[t1], low[t], out);
    }
    m.into_mesh()
}

/// A linear albedo guess for the ground at each cell, with canopy density in alpha. The water
/// reflection and the far forest read it. Rules follow the terrain shader and the tree scatter.
fn far_color_map(hf: &Heightfield, seed: u32, snow_line: f32) -> Image {
    let rows = par_grid(|c, r| {
        let p = Vec2::new(c as f32 * CELL - HALF, r as f32 * CELL - HALF);
        let i = r * GRID + c;
        let h = hf.h[i];
        let slope = 1.0 - hf.normal_at_index(c as i32, r as i32).y;
        let (flow, deposit, cut) = (hf.maps.flow[i], hf.maps.deposit[i], hf.maps.cut[i]);
        let concave = hf.maps.concave[i];
        let big = 0.5 + 0.5 * noised(p * 0.0045, seed ^ 0xe1).x;
        let mut rock = smooth(0.20, 0.36, slope);
        rock = rock.max(cut * smooth(0.06, 0.2, slope) * 0.9);
        rock = rock.max(smooth(TREE_LINE + 260.0, TREE_LINE + 600.0, h + (big - 0.5) * 120.0) * 0.8);
        let scree = smooth(0.12, 0.30, slope) * (1.0 - smooth(0.34, 0.5, slope)) * (0.35 + 0.65 * deposit * 2.0).min(1.0);
        let dirt = (smooth(0.3, 0.75, flow) * (1.0 - smooth(0.15, 0.3, slope))).max(1.0 - smooth(0.2, 2.4, h));
        let line = snow_line_at(p, seed) - (concave - 0.5) * 140.0;
        let snow = smooth(line - 20.0, line + 35.0, h) * (1.0 - smooth(0.30, 0.62, slope));
        let grass = (1.0 - smooth(TREE_LINE + 100.0, TREE_LINE + 420.0, h)) * (1.0 - smooth(0.16, 0.30, slope));
        let mix3 = |g: Vec3, ro: Vec3, d: Vec3, s: Vec3| {
            let wsum = (grass + rock + dirt + scree).max(0.001);
            (g * grass + ro * rock + d * dirt + s * scree) / wsum
        };
        let ground = mix3(
            Vec3::new(0.13, 0.20, 0.045),
            Vec3::new(0.17, 0.165, 0.16),
            Vec3::new(0.15, 0.11, 0.07),
            Vec3::new(0.18, 0.16, 0.13),
        );
        let col = ground.lerp(Vec3::new(0.78, 0.80, 0.84), snow);
        // Canopy density: the same forest map the tree scatter uses.
        (col, hf.forest[i])
    });
    let srgb8 = |v: f32| {
        let s = if v <= 0.003_130_8 { 12.92 * v } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 };
        (s.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
    };
    let mut data = Vec::with_capacity(GRID * GRID * 4);
    for (col, canopy) in rows {
        data.extend_from_slice(&[srgb8(col.x), srgb8(col.y), srgb8(col.z), (canopy.clamp(0.0, 1.0) * 255.0 + 0.5) as u8]);
    }
    grid_image(data, TextureFormat::Rgba8UnormSrgb)
}

/// A tapered ring tube (trunk) from `y0` to `y1`, closed at the top.
fn add_trunk(m: &mut MeshData, r0: f32, r1: f32, y0: f32, y1: f32, sides: usize, c0: Vec4, c1: Vec4) {
    let base = m.pos.len() as u32;
    for i in 0..sides {
        let a = i as f32 / sides as f32 * TAU;
        let (s, c) = a.sin_cos();
        m.vertex(Vec3::new(c * r0, y0, s * r0), c0);
        m.vertex(Vec3::new(c * r1, y1, s * r1), c1);
    }
    let top = m.vertex(Vec3::new(0.0, y1 + 0.2, 0.0), c1);
    for i in 0..sides {
        let j = (i + 1) % sides;
        let (b0, t0) = (base + 2 * i as u32, base + 2 * i as u32 + 1);
        let (b1, t1) = (base + 2 * j as u32, base + 2 * j as u32 + 1);
        m.tri(b0, b1, t0);
        m.tri(b1, t1, t0);
        m.tri(t0, t1, top);
    }
}

/// One cone tier of a conifer: a ragged ring around an apex, with a drooping lower edge.
fn add_tier(m: &mut MeshData, rng: &mut Rng, y: f32, radius: f32, height: f32, ring: usize, inner: Vec4, outer: Vec4) {
    let apex = m.vertex(Vec3::new(0.0, y + height, 0.0), inner * 1.15);
    let base = m.pos.len() as u32;
    for i in 0..ring {
        let a = (i as f32 + rng.range(-0.25, 0.25)) / ring as f32 * TAU;
        let r = radius * rng.range(0.78, 1.12) * if i % 2 == 0 { 1.0 } else { 0.8 };
        let (s, c) = a.sin_cos();
        let col = outer * Vec4::new(rng.range(0.85, 1.12), rng.range(0.85, 1.12), rng.range(0.85, 1.1), 1.0);
        m.vertex(Vec3::new(c * r, y - r * 0.12 + rng.range(-0.1, 0.1), s * r), col);
    }
    let center = m.vertex(Vec3::new(0.0, y + height * 0.05, 0.0), inner * 0.7);
    for i in 0..ring {
        let j = (i + 1) % ring;
        m.tri(apex, base + j as u32, base + i as u32);
        m.tri(center, base + i as u32, base + j as u32);
    }
}

fn pine_mesh(seed: u64, tiers: usize, ring: usize, variant: usize) -> MeshData {
    let mut rng = Rng::new(seed);
    let mut m = MeshData::default();
    let height = 20.0 + variant as f32 * 3.0;
    let bark0 = lin(0.20, 0.13, 0.08);
    let bark1 = lin(0.16, 0.11, 0.07);
    add_trunk(&mut m, 0.45, 0.15, 0.0, height * 0.9, 7, bark0, bark1);
    let leaf_in = lin(0.075, 0.15, 0.06);
    let leaf_out = lin(0.13, 0.27, 0.09);
    let first = height * 0.16;
    for t in 0..tiers {
        let f = t as f32 / (tiers - 1).max(1) as f32;
        let y = lerp(first, height * 0.78, f);
        let radius = lerp(4.3, 0.9, f.powf(0.9)) * (0.9 + 0.1 * variant as f32);
        let h = lerp(5.0, 3.0, f);
        add_tier(&mut m, &mut rng, y, radius, h, ring, leaf_in, leaf_out);
    }
    m.smooth_normals();
    m
}

fn icosphere(subdiv: u32) -> (Vec<Vec3>, Vec<u32>) {
    let mesh: Mesh = Sphere::new(1.0).mesh().ico(subdiv).unwrap();
    let pos: Vec<Vec3> = mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap()
        .iter()
        .map(|p| Vec3::from(*p))
        .collect();
    let idx: Vec<u32> = match mesh.indices().unwrap() {
        Indices::U32(i) => i.clone(),
        Indices::U16(i) => i.iter().map(|&v| v as u32).collect(),
    };
    (pos, idx)
}

fn oak_mesh(seed: u64, subdiv: u32, blobs: usize) -> MeshData {
    let mut rng = Rng::new(seed);
    let mut m = MeshData::default();
    let trunk_h = rng.range(4.0, 5.5);
    add_trunk(&mut m, 0.5, 0.3, 0.0, trunk_h, 8, lin(0.22, 0.17, 0.12), lin(0.18, 0.14, 0.10));
    let (ico, idx) = icosphere(subdiv);
    for b in 0..blobs {
        let a = b as f32 / blobs as f32 * TAU + rng.range(-0.4, 0.4);
        let spread = if b == 0 { 0.0 } else { rng.range(2.0, 3.6) };
        let center = Vec3::new(
            a.cos() * spread,
            trunk_h + rng.range(0.5, 3.4) + if b == 0 { 1.5 } else { 0.0 },
            a.sin() * spread,
        );
        let radius = rng.range(2.6, 3.8);
        let phase = rng.range(0.0, 100.0);
        let tint = lin(rng.range(0.17, 0.24), rng.range(0.30, 0.42), rng.range(0.06, 0.10));
        let base = m.pos.len() as u32;
        for p in &ico {
            let n = noised(Vec2::new(p.x + p.z, p.y + p.z) * 2.1 + Vec2::splat(phase), 5).x;
            let r = radius * (1.0 + 0.22 * n);
            let q = center + *p * r * Vec3::new(1.0, 0.82, 1.0);
            // Darker inside the crown, lighter at the top.
            let shade = 0.55 + 0.6 * (p.y * 0.5 + 0.5);
            m.vertex(q, tint * Vec4::new(shade, shade, shade, 1.0));
        }
        m.idx.extend(idx.iter().map(|i| i + base));
    }
    m.smooth_normals();
    m
}

fn rock_mesh(seed: u64) -> MeshData {
    let mut rng = Rng::new(seed);
    let (ico, idx) = icosphere(3);
    let mut m = MeshData::default();
    let scale = Vec3::new(rng.range(0.9, 1.3), rng.range(0.55, 0.8), rng.range(0.8, 1.2));
    let phase = rng.range(0.0, 50.0);
    for p in &ico {
        let n1 = noised(Vec2::new(p.x + p.z * 0.7, p.y - p.z) * 1.4 + Vec2::splat(phase), 9).x;
        let n2 = noised(Vec2::new(p.x - p.y, p.z + p.y * 0.6) * 4.0 + Vec2::splat(phase), 11).x;
        let ridge = 1.0 - noised(Vec2::new(p.x + p.y, p.z) * 2.6 + Vec2::splat(phase), 13).x.abs();
        let r = 1.0 + 0.22 * n1 + 0.07 * n2 + 0.10 * ridge * ridge;
        let mut q = *p * r * scale;
        // Flat-ish bottom so it sits on the ground.
        q.y = q.y.max(-0.35);
        m.vertex(q, Vec4::ONE);
    }
    m.idx = idx;
    m.smooth_normals();
    m
}

/// One grass tuft: a few bent blades. Colours go from dark roots to light tips.
fn add_tuft(m: &mut MeshData, rng: &mut Rng, at: Vec3, size: f32, dry: f32) {
    let blades = 6;
    let root = lin(0.10, 0.18, 0.05);
    let tip_green = lin(0.38, 0.52, 0.14);
    let tip_dry = lin(0.55, 0.50, 0.22);
    let tip = tip_green.lerp(tip_dry, dry);
    for _ in 0..blades {
        let a = rng.range(0.0, TAU);
        let (s, c) = a.sin_cos();
        let dir = Vec3::new(c, 0.0, s);
        let side = Vec3::new(-s, 0.0, c);
        let off = dir * rng.range(0.0, 0.18) * size;
        let h = rng.range(0.35, 0.8) * size;
        let w = rng.range(0.025, 0.04) * size;
        let lean = dir * rng.range(0.05, 0.35) * h;
        let shade = rng.range(0.8, 1.15);
        let base = at + off;
        let v0 = m.vertex(base - side * w, root * shade);
        let v1 = m.vertex(base + side * w, root * shade);
        let mid = base + lean * 0.4 + Vec3::Y * h * 0.55;
        let v2 = m.vertex(mid - side * w * 0.65, tip.lerp(root, 0.5) * shade);
        let v3 = m.vertex(mid + side * w * 0.65, tip.lerp(root, 0.5) * shade);
        let v4 = m.vertex(base + lean + Vec3::Y * h, tip * shade);
        m.tri(v0, v1, v2);
        m.tri(v1, v3, v2);
        m.tri(v2, v3, v4);
        // Grass takes the lighting of the ground below: normals point mostly up.
        let n = [0.0, 1.0, 0.0];
        for v in [v0, v1, v2, v3, v4] {
            m.nor[v as usize] = n;
        }
    }
}

fn build_grass_cell(hf: &Heightfield, cx: i32, cz: i32, level: u8, seed: u32) -> Option<Mesh> {
    let spacing = if level == 0 { 0.6 } else { 1.5 };
    let size = if level == 0 { 0.9 } else { 1.7 };
    let n = (GRASS_CELL / spacing) as i32;
    let mut m = MeshData::default();
    let mut rng = Rng::new(hash_u32(cx as u32 ^ hash_u32(cz as u32 ^ seed)) as u64 + 99);
    let origin = Vec2::new(cx as f32, cz as f32) * GRASS_CELL;
    for j in 0..n {
        for i in 0..n {
            let p = origin + (Vec2::new(i as f32, j as f32) + Vec2::new(rng.f32(), rng.f32())) * spacing;
            if p.x.abs() > HALF - 4.0 || p.y.abs() > HALF - 4.0 {
                continue;
            }
            let mask = hf.grass_mask(p);
            let patch = 0.5 + 0.5 * noised(p * 0.04, seed ^ 0xb1).x;
            if rng.f32() > mask * (0.35 + 0.65 * patch) {
                continue;
            }
            let dry = (0.5 + 0.5 * noised(p * 0.015, seed ^ 0xb2).x).powf(2.0) * 0.8;
            let y = hf.sample(p) - 0.04;
            let tuft_size = size * rng.range(0.8, 1.3);
            add_tuft(&mut m, &mut rng, Vec3::new(p.x, y, p.y), tuft_size, dry);
        }
    }
    if m.pos.is_empty() {
        None
    } else {
        Some(m.into_mesh())
    }
}

// ---------------------------------------------------------------------------------------------
// Scene resources and components
// ---------------------------------------------------------------------------------------------

#[derive(Resource)]
struct Options {
    bench: bool,
    shoot: Option<PathBuf>,
    seed: u32,
    size: UVec2,
    views: Option<Vec<String>>,
    grass: bool,
    trees: bool,
}

impl Options {
    fn from_args() -> Self {
        let args: Vec<String> = std::env::args().collect();
        let value = |name: &str| {
            args.iter()
                .position(|a| a == name)
                .and_then(|i| args.get(i + 1).cloned())
        };
        let size = value("--size")
            .and_then(|s| {
                let (w, h) = s.split_once('x')?;
                Some(UVec2::new(w.parse().ok()?, h.parse().ok()?))
            })
            .unwrap_or(UVec2::new(1600, 900));
        Self {
            bench: args.iter().any(|a| a == "--bench"),
            shoot: value("--shoot").map(PathBuf::from),
            seed: value("--seed").and_then(|s| s.parse().ok()).unwrap_or(1337),
            size,
            views: value("--views").map(|v| v.split(',').map(String::from).collect()),
            grass: !args.iter().any(|a| a == "--no-grass"),
            trees: !args.iter().any(|a| a == "--no-trees"),
        }
    }
    fn headless_run(&self) -> bool {
        self.bench || self.shoot.is_some()
    }
}

#[derive(Component)]
struct LandscapeCamera;
#[derive(Component)]
struct Sun;

#[derive(Resource)]
struct Streaming {
    terrain_materials: Handle<TerrainMaterial>,
    grass_material: Handle<StandardMaterial>,
    chunks: Vec<ChunkState>,
    grass: HashMap<(i32, i32), GrassState>,
    pending: usize,
}

struct ChunkState {
    entity: Entity,
    lod: Option<usize>,
    meshes: [Option<Handle<Mesh>>; 4],
}

struct GrassState {
    entity: Entity,
    level: u8,
}

// ---------------------------------------------------------------------------------------------
// Views for the bench and the screenshots
// ---------------------------------------------------------------------------------------------

struct View {
    name: &'static str,
    /// World x, metres above ground or water, world z.
    eye: Vec3,
    /// World x, metres above ground, world z.
    target: Vec3,
    /// Sun elevation and azimuth in degrees.
    sun: Vec2,
    ev100: f32,
}

const VIEWS: &[View] = &[
    View {
        name: "lake_vista",
        eye: Vec3::new(-430.0, 38.0, 520.0),
        target: Vec3::new(-40.0, 60.0, -420.0),
        sun: Vec2::new(34.0, 215.0),
        ev100: 13.2,
    },
    View {
        name: "shore_grass",
        eye: Vec3::new(-480.0, 1.8, 60.0),
        target: Vec3::new(0.0, 40.0, 60.0),
        sun: Vec2::new(24.0, 140.0),
        ev100: 13.0,
    },
    View {
        name: "forest_ridge",
        eye: Vec3::new(520.0, 24.0, 300.0),
        target: Vec3::new(150.0, 20.0, -150.0),
        sun: Vec2::new(40.0, 250.0),
        ev100: 13.4,
    },
    View {
        name: "overview",
        eye: Vec3::new(0.0, 900.0, 1200.0),
        target: Vec3::new(0.0, 0.0, -150.0),
        sun: Vec2::new(48.0, 200.0),
        ev100: 13.8,
    },
    View {
        name: "golden_hour",
        eye: Vec3::new(120.0, 7.0, 420.0),
        target: Vec3::new(-20.0, 45.0, -300.0),
        sun: Vec2::new(5.5, 330.0),
        ev100: 10.8,
    },
    View {
        name: "mountains",
        eye: Vec3::new(300.0, 90.0, 800.0),
        target: Vec3::new(-100.0, 190.0, -800.0),
        sun: Vec2::new(30.0, 120.0),
        ev100: 13.6,
    },
    // New in terrain3: the ranges, seen the way a photographer sees them.
    View {
        name: "valley_east",
        eye: Vec3::new(-300.0, 2.0, 60.0),
        target: Vec3::new(600.0, 150.0, 60.0),
        sun: Vec2::new(30.0, 100.0),
        ev100: 13.6,
    },
    View {
        name: "wall_close",
        eye: Vec3::new(120.0, 30.0, -250.0),
        target: Vec3::new(0.0, 420.0, -1400.0),
        sun: Vec2::new(36.0, 235.0),
        ev100: 13.6,
    },
    // `OCAK_VIEW="ex,ey,ez,tx,ty,tz,sun_elev,sun_azim,ev100"` sets this one without a rebuild.
    View {
        name: "custom",
        eye: Vec3::new(0.0, 20.0, 600.0),
        target: Vec3::new(0.0, 100.0, -800.0),
        sun: Vec2::new(34.0, 215.0),
        ev100: 13.4,
    },
    View {
        name: "high_pano",
        eye: Vec3::new(380.0, 330.0, 560.0),
        target: Vec3::new(-300.0, 450.0, -3200.0),
        sun: Vec2::new(26.0, 70.0),
        ev100: 13.8,
    },
];

// ---------------------------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------------------------

/// `--erosion-lab DIR`: run only the height generation and write pictures of it. Fast to iterate.
fn erosion_lab(dir: &str) {
    let seed = std::env::args()
        .skip_while(|a| a != "--seed")
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1337);
    let t = Instant::now();
    let hf = Heightfield::generate(seed);
    println!("lab: generated in {:.0} ms", t.elapsed().as_secs_f32() * 1000.0);
    // Height profile of the far ring, going outward from the east edge, at z = 0.
    let profile: Vec<String> = (0..40)
        .map(|k| format!("{:.0}", far_height(Vec2::new(HALF + k as f32 * 40.0, 0.0), seed, &hf, 8.0)))
        .collect();
    println!("ring profile east (every 40 m): {}", profile.join(" "));
    std::fs::create_dir_all(dir).ok();
    let shade_at = |h: &[f32], cell: f32, hmax: f32| -> Vec<u8> {
        let n = GRID as i32;
        let at = |x: i32, y: i32| h[(y.clamp(0, n - 1) * n + x.clamp(0, n - 1)) as usize];
        let light = Vec3::new(-0.6, 0.55, -0.5).normalize();
        let mut out = Vec::with_capacity(GRID * GRID * 4);
        for y in 0..n {
            for x in 0..n {
                let dx = (at(x + 1, y) - at(x - 1, y)) / (2.0 * cell);
                let dz = (at(x, y + 1) - at(x, y - 1)) / (2.0 * cell);
                let nrm = Vec3::new(-dx, 1.0, -dz).normalize();
                let l = nrm.dot(light).clamp(0.0, 1.0).powf(0.8);
                let v = (l * 255.0) as u8;
                let tint = (at(x, y) / hmax).clamp(0.0, 1.0);
                out.extend_from_slice(&[
                    (v as f32 * (0.8 + 0.2 * tint)) as u8,
                    v,
                    (v as f32 * (1.0 - 0.1 * tint)) as u8,
                    255,
                ]);
            }
        }
        out
    };
    let save = |name: &str, data: Vec<u8>| {
        let img = Image::new(
            Extent3d {
                width: GRID as u32,
                height: GRID as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            data,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        );
        img.try_into_dynamic()
            .expect("convert")
            .save(format!("{dir}/{name}.png"))
            .expect("save");
    };
    let gray = |v: &[f32]| -> Vec<u8> {
        v.iter()
            .flat_map(|x| {
                let g = (x.clamp(0.0, 1.0) * 255.0) as u8;
                [g, g, g, 255]
            })
            .collect()
    };
    let shade = |h: &[f32]| shade_at(h, CELL, 900.0);
    save("shade_before", shade(&hf.base));
    save("shade_after", shade(&hf.h));
    let reg_after: Vec<f32> = hf.reg_base.iter().zip(&hf.reg_delta).map(|(a, b)| a + b).collect();
    save("reg_before", shade_at(&hf.reg_base, REG_CELL, 2400.0));
    save("reg_after", shade_at(&reg_after, REG_CELL, 2400.0));
    let hmax = reg_after.iter().cloned().fold(0.0f32, f32::max);
    let hmean = reg_after.iter().sum::<f32>() / reg_after.len() as f32;
    println!(
        "regional height: max {hmax:.0} m, mean {hmean:.0} m; near max {:.0} m",
        hf.h.iter().cloned().fold(0.0f32, f32::max)
    );
    // A 300x300 window at native size, scaled 3x with no smoothing: what gullies really look like.
    let (cx, cy) = std::env::var("OCAK_CROP")
        .ok()
        .and_then(|s| {
            let (a, b) = s.split_once(',')?;
            Some((a.parse::<usize>().ok()?, b.parse::<usize>().ok()?))
        })
        .unwrap_or((80, 40));
    for (name, h) in [("crop_before", &hf.base), ("crop_after", &hf.h)] {
        let full = shade(h);
        let mut out = Vec::new();
        for y in 0..340 {
            for x in 0..340 {
                let i = ((cy + y / 3) * GRID + cx + x / 3) * 4;
                out.extend_from_slice(&full[i..i + 4]);
            }
        }
        let img = Image::new(
            Extent3d { width: 340, height: 340, depth_or_array_layers: 1 },
            TextureDimension::D2,
            out,
            TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        );
        img.try_into_dynamic().expect("convert").save(format!("{dir}/{name}.png")).expect("save");
    }
    save("flow", gray(&hf.maps.flow));
    save("deposit", gray(&hf.maps.deposit));
    save("cut", gray(&hf.maps.cut));
    save("concave", gray(&hf.maps.concave));
    println!("lab: pictures written to {dir}");
}

fn main() {
    {
        let args: Vec<String> = std::env::args().collect();
        if let Some(i) = args.iter().position(|a| a == "--erosion-lab") {
            erosion_lab(args.get(i + 1).map(String::as_str).unwrap_or("lab"));
            return;
        }
    }
    let options = Options::from_args();
    let size = options.size;
    let mut app = App::new();
    app.insert_resource(ClearColor(Color::BLACK))
        .insert_resource(GlobalAmbientLight::NONE)
        .insert_resource(DirectionalLightShadowMap { size: 4096 })
        .insert_resource(options)
        .add_plugins((
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Ocak landscape".into(),
                        resolution: WindowResolution::new(size.x, size.y),
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    // Works when the binary is started directly, not only through cargo.
                    file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").into(),
                    ..default()
                }),
            #[cfg(feature = "free_camera")]
            FreeCameraPlugin,
        ))
        .add_plugins((
            MaterialPlugin::<TerrainMaterial>::default(),
            MaterialPlugin::<WaterMaterial>::default(),
        ))
        .add_systems(Startup, setup)
        .add_systems(
            Update,
            (stream_terrain, stream_grass, drive_views, wave_the_sun).chain(),
        );
    if app.world().resource::<Options>().bench {
        app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
    }
    app.run();
}

fn setup(
    mut commands: Commands,
    options: Res<Options>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut terrain_materials: ResMut<Assets<TerrainMaterial>>,
    mut water_materials: ResMut<Assets<WaterMaterial>>,
    mut std_materials: ResMut<Assets<StandardMaterial>>,
    mut scattering_mediums: ResMut<Assets<ScatteringMedium>>,
) {
    let started = Instant::now();
    let hf = Heightfield::generate(options.seed);
    println!("heightfield: {:.0} ms", started.elapsed().as_secs_f32() * 1000.0);

    // --- textures
    let (diff_img, nor_img, arm_img) = terrain_textures();
    let (diff, nor, arm) = (images.add(diff_img), images.add(nor_img), images.add(arm_img));
    let maps = images.add(map_array_image(vec![
        hf.maps.to_bytes(),
        hf.eco.clone(),
        hf.reg_maps.to_bytes(),
        hf.reg_eco.clone(),
    ]));
    let colors = images.add(far_color_map(&hf, options.seed, SNOW_LINE));
    println!("textures: {:.0} ms", started.elapsed().as_secs_f32() * 1000.0);

    let terrain_ext = |mode: f32| TerrainExt {
        diff: diff.clone(),
        nor: nor.clone(),
        arm: arm.clone(),
        maps: maps.clone(),
        colors: colors.clone(),
        params: TerrainParams {
            tiling: Vec4::new(2.5, 38.0, 1.5, 3.0),
            tiling2: Vec4::new(3.0, 3.4, 61.0, HALF),
            levels: Vec4::new(WATER_Y, mode, SNOW_LINE,{ let d = std::env::var("OCAK_DEBUG").unwrap_or_default(); if d.contains("flat") { 2.0 } else if d.contains("nonormal") { 1.0 } else { 0.0 } }),
            alt: Vec4::new(TREE_LINE, REG_HALF, 0.0, 0.0),
        },
    };
    let terrain_material = terrain_materials.add(TerrainMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.9,
            reflectance: 0.2,
            ..default()
        },
        extension: terrain_ext(0.0),
    });
    let rock_material = terrain_materials.add(TerrainMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.85,
            reflectance: 0.25,
            ..default()
        },
        extension: terrain_ext(1.0),
    });

    // --- terrain chunks
    let mut chunks = Vec::new();
    for cz in 0..CHUNKS {
        for cx in 0..CHUNKS {
            let center = Vec3::new(
                (cx as f32 + 0.5) * CHUNK_SIZE - HALF,
                0.0,
                (cz as f32 + 0.5) * CHUNK_SIZE - HALF,
            );
            let entity = commands
                .spawn((
                    Name::new(format!("terrain_{cx}_{cz}")),
                    MeshMaterial3d(terrain_material.clone()),
                    Transform::default(),
                    Visibility::Hidden,
                    ChunkPos { cx, cz, center },
                ))
                .id();
            chunks.push(ChunkState {
                entity,
                lod: None,
                meshes: [None, None, None, None],
            });
        }
    }

    // --- scatter
    let scatter_started = Instant::now();
    let tree_material = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.88,
        reflectance: 0.12,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    let (mut tree_count, mut rock_count) = (0, 0);
    if options.trees {
        tree_count = spawn_trees(&mut commands, &mut meshes, &tree_material, &hf, options.seed);
    }
    rock_count += spawn_rocks(&mut commands, &mut meshes, &rock_material, &hf, options.seed);
    println!(
        "scatter: {tree_count} trees, {rock_count} rocks in {:.0} ms",
        scatter_started.elapsed().as_secs_f32() * 1000.0
    );

    // --- grass material (cells are streamed)
    let grass_material = std_materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 0.75,
        reflectance: 0.15,
        double_sided: true,
        cull_mode: None,
        ..default()
    });

    // --- water
    let water_height = images.add(height_texture(&hf));
    let water_normals = images.add(wave_normal_map(options.seed));
    let water_material = water_materials.add(WaterMaterial {
        base: StandardMaterial {
            base_color: Color::srgb(0.02, 0.05, 0.06),
            perceptual_roughness: 0.04,
            reflectance: 0.5,
            alpha_mode: AlphaMode::Blend,
            ..default()
        },
        extension: WaterExt {
            normals: water_normals,
            heights: water_height,
            colors: colors.clone(),
            params: WaterParams {
                shallow_color: Vec4::new(0.07, 0.20, 0.17, 1.0),
                deep_color: Vec4::new(0.003, 0.028, 0.045, 1.0),
                foam_color: Vec4::new(0.9, 0.93, 0.95, 1.0),
                levels: Vec4::new(WATER_Y, HALF, GRID as f32, 1.0),
                waves: Vec4::new(43.0, 13.0, 3.7, 0.30),
            },
        },
    });
    // --- land beyond the world edge, so the horizon is mountains and not a grey plane
    if !std::env::var("OCAK_DEBUG").is_ok_and(|v| v.contains("noring")) {
        let ring_started = Instant::now();
        commands.spawn((
            Name::new("far_ring"),
            Mesh3d(meshes.add(build_far_ring(&hf, options.seed))),
            MeshMaterial3d(terrain_material.clone()),
            Transform::default(),
            NotShadowCaster,
        ));
        println!("far ring: {:.0} ms", ring_started.elapsed().as_secs_f32() * 1000.0);
    }

    commands.spawn((
        Name::new("water"),
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(WORLD * 0.5 + 50.0)))),
        MeshMaterial3d(water_material),
        Transform::from_xyz(0.0, WATER_Y, 0.0),
        NotShadowCaster,
    ));

    // --- sky and sun
    // Earth's air with more haze: the Mie (dust and moisture) term is boosted so mountains that
    // are a few km away lose contrast and turn blue, as they do in a photo of a valley.
    let haze: f32 = std::env::var("OCAK_HAZE").ok().and_then(|v| v.parse().ok()).unwrap_or(14.0);
    let earth = scattering_mediums.add(
        ScatteringMedium::new(
            256,
            256,
            [
                ScatteringTerm {
                    absorption: Vec3::ZERO,
                    scattering: Vec3::new(5.802e-6, 13.558e-6, 33.100e-6) * 1.3,
                    falloff: Falloff::Exponential { scale: 8.0 / 60.0 },
                    phase: PhaseFunction::Rayleigh,
                },
                ScatteringTerm {
                    absorption: Vec3::splat(0.444e-6) * haze,
                    scattering: Vec3::splat(3.996e-6) * haze,
                    falloff: Falloff::Exponential { scale: 1.2 / 60.0 },
                    phase: PhaseFunction::Mie { asymmetry: 0.76 },
                },
                ScatteringTerm {
                    absorption: Vec3::new(0.650e-6, 1.881e-6, 0.085e-6),
                    scattering: Vec3::ZERO,
                    falloff: Falloff::Tent { center: 0.75, width: 0.3 },
                    phase: PhaseFunction::Isotropic,
                },
            ],
        )
        .with_label("ocak_valley_air"),
    );
    commands.spawn(Atmosphere::earth(earth));
    commands.spawn((
        Sun,
        DirectionalLight {
            shadow_maps_enabled: std::env::var("OCAK_DEBUG").map_or(true, |v| !v.contains("noshadow")),
            shadow_depth_bias: 0.06,
            shadow_normal_bias: 3.0,
            illuminance: lux::RAW_SUNLIGHT,
            ..default()
        },
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            minimum_distance: 0.5,
            first_cascade_far_bound: 14.0,
            maximum_distance: 1200.0,
            overlap_proportion: 0.25,
        }
        .build(),
        Transform::default().looking_to(Vec3::new(0.3, -0.5, -0.6), Vec3::Y),
        SunDisk::EARTH,
    ));

    // --- camera
    let target = if options.headless_run() {
        let image = Image::new_target_texture(
            options.size.x,
            options.size.y,
            TextureFormat::Rgba8UnormSrgb,
            None,
        );
        let handle = images.add(image);
        commands.insert_resource(OffscreenTarget(handle.clone()));
        Some(RenderTarget::Image(handle.into()))
    } else {
        None
    };
    let mut camera = commands.spawn((
        LandscapeCamera,
        Camera3d::default(),
        Transform::from_xyz(-430.0, 40.0, 520.0).looking_at(Vec3::new(-40.0, 60.0, -420.0), Vec3::Y),
        Projection::Perspective(PerspectiveProjection {
            fov: 60f32.to_radians(),
            near: 0.1,
            far: 20_000.0,
            ..default()
        }),
        AtmosphereSettings {
            // The ranges are up to 20 km away, so the haze volume has to reach that far.
            aerial_view_lut_max_distance: 24.0e3,
            // More depth slices, so strong haze does not show as layers.
            aerial_view_lut_size: UVec3::new(48, 48, 128),
            ..default()
        },
        Exposure { ev100: 13.2 },
        Tonemapping::AcesFitted,
        Bloom::NATURAL,
        AtmosphereEnvironmentMapLight::default(),
        Msaa::Off,
        TemporalAntiAliasing::default(),
    ));
    if let Some(t) = target {
        camera.insert(t);
    }
    #[cfg(feature = "free_camera")]
    if !options.headless_run() {
        camera.insert(FreeCamera::default());
    }

    commands.insert_resource(Streaming {
        terrain_materials: terrain_material,
        grass_material,
        chunks,
        grass: HashMap::new(),
        pending: usize::MAX,
    });
    commands.insert_resource(hf);
    commands.insert_resource(Driver::new(&options));
    println!("setup done: {:.0} ms", started.elapsed().as_secs_f32() * 1000.0);
}

#[derive(Resource)]
struct OffscreenTarget(Handle<Image>);

#[derive(Component)]
struct ChunkPos {
    cx: usize,
    cz: usize,
    center: Vec3,
}

// ---------------------------------------------------------------------------------------------
// Trees and rocks
// ---------------------------------------------------------------------------------------------

fn spawn_trees(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<StandardMaterial>,
    hf: &Heightfield,
    seed: u32,
) -> usize {
    // Three species, two levels of detail each.
    let species: Vec<[Handle<Mesh>; 2]> = vec![
        [
            meshes.add(pine_mesh(11, 12, 14, 0).into_mesh()),
            meshes.add(pine_mesh(11, 5, 8, 0).into_mesh()),
        ],
        [
            meshes.add(pine_mesh(23, 13, 14, 1).into_mesh()),
            meshes.add(pine_mesh(23, 5, 8, 1).into_mesh()),
        ],
        [
            meshes.add(oak_mesh(37, 2, 7).into_mesh()),
            meshes.add(oak_mesh(37, 1, 4).into_mesh()),
        ],
    ];
    let near = VisibilityRange {
        start_margin: 0.0..0.0,
        end_margin: 380.0..440.0,
        use_aabb: false,
    };
    let far = VisibilityRange {
        start_margin: 380.0..440.0,
        // Beyond this the terrain shader draws the forest canopy itself.
        end_margin: 1000.0..1150.0,
        use_aabb: false,
    };
    let spacing = 7.0;
    let n = (WORLD / spacing) as i32 - 2;
    let mut count = 0;
    let mut rng = Rng::new(seed as u64 + 1);
    for j in 0..n {
        for i in 0..n {
            let p = Vec2::new(i as f32, j as f32) * spacing - Vec2::splat(HALF - spacing)
                + Vec2::new(rng.f32(), rng.f32()) * spacing;
            let h = hf.sample(p);
            if h < 2.5 || p.x.abs() > HALF - 6.0 || p.y.abs() > HALF - 6.0 {
                continue;
            }
            // Forest map: altitude, steepness and moisture decide how thick the trees stand.
            if rng.f32() > hf.forest_at(p) * 0.95 {
                continue;
            }
            // Pines like height, oaks like the lowlands.
            let oak_chance = 1.0 - smooth(40.0, 240.0, h);
            let kind = if rng.f32() < oak_chance * 0.7 {
                2
            } else {
                (rng.next_u32() % 2) as usize
            };
            // Trees shrink toward the tree line.
            let stunt = lerp(1.0, 0.5, smooth(TREE_LINE - 260.0, TREE_LINE + 40.0, h));
            let scale = rng.range(0.75, 1.35) * stunt;
            let yaw = rng.range(0.0, TAU);
            let transform = Transform {
                translation: Vec3::new(p.x, h - 0.25, p.y),
                rotation: Quat::from_rotation_y(yaw),
                scale: Vec3::new(scale, scale * rng.range(0.9, 1.15), scale),
            };
            for (lod, range) in [(0usize, near.clone()), (1, far.clone())] {
                let mut tree = commands.spawn((
                    Mesh3d(species[kind][lod].clone()),
                    MeshMaterial3d(material.clone()),
                    transform,
                    range,
                ));
                // Far trees are too small to shape a shadow; skipping them saves CPU and GPU.
                if lod == 1 {
                    tree.insert(NotShadowCaster);
                }
            }
            count += 1;
        }
    }
    count
}

fn spawn_rocks(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<TerrainMaterial>,
    hf: &Heightfield,
    seed: u32,
) -> usize {
    let variants: Vec<Handle<Mesh>> = (0..4)
        .map(|i| meshes.add(rock_mesh(100 + i).into_mesh()))
        .collect();
    let spacing = 12.0;
    let n = (WORLD / spacing) as i32 - 2;
    let mut rng = Rng::new(seed as u64 + 2);
    let mut count = 0;
    for j in 0..n {
        for i in 0..n {
            let p = Vec2::new(i as f32, j as f32) * spacing - Vec2::splat(HALF - spacing)
                + Vec2::new(rng.f32(), rng.f32()) * spacing;
            let h = hf.sample(p);
            if h < -1.5 {
                continue;
            }
            let slope = 1.0 - hf.normal(p).y;
            let cluster = 0.5 + 0.5 * noised(p * 0.012, seed ^ 0xd1).x;
            let shore = 1.0 - smooth(1.0, 14.0, h);
            let chance = 0.05 + 0.5 * smooth(0.04, 0.25, slope) + 0.2 * shore + 0.12 * cluster * cluster;
            if rng.f32() > chance * 0.55 {
                continue;
            }
            let size = if rng.f32() < 0.07 {
                rng.range(3.0, 7.0)
            } else {
                rng.range(0.4, 2.2)
            };
            let tilt = Quat::from_euler(EulerRot::YXZ, rng.range(0.0, TAU), rng.range(-0.2, 0.2), rng.range(-0.2, 0.2));
            // Small rocks vanish sooner. Big boulders stay visible across the valley.
            let reach = 220.0 + size * 260.0;
            let mut rock = commands.spawn((
                Mesh3d(variants[(rng.next_u32() % 4) as usize].clone()),
                MeshMaterial3d(material.clone()),
                Transform {
                    translation: Vec3::new(p.x, h - size * 0.12, p.y),
                    rotation: tilt,
                    scale: Vec3::splat(size) * Vec3::new(1.0, rng.range(0.8, 1.2), 1.0),
                },
                VisibilityRange {
                    start_margin: 0.0..0.0,
                    end_margin: reach..reach * 1.1,
                    use_aabb: false,
                },
            ));
            if size < 1.3 {
                rock.insert(NotShadowCaster);
            }
            count += 1;
        }
    }
    count
}

// ---------------------------------------------------------------------------------------------
// Streaming: terrain levels of detail and grass cells around the camera
// ---------------------------------------------------------------------------------------------

fn stream_terrain(
    mut commands: Commands,
    hf: Res<Heightfield>,
    mut streaming: ResMut<Streaming>,
    camera: Query<&GlobalTransform, With<LandscapeCamera>>,
    chunk_info: Query<&ChunkPos>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    let Ok(cam) = camera.single() else { return };
    let cam = cam.translation();
    let mut budget = 24usize;
    let mut pending = 0usize;
    let Streaming { chunks, .. } = &mut *streaming;
    // Nearest chunks first.
    let dists: Vec<f32> = chunks
        .iter()
        .map(|ch| {
            chunk_info
                .get(ch.entity)
                .map(|c| {
                    let d = (c.center - cam) * Vec3::new(1.0, 0.0, 1.0);
                    (d.length() - CHUNK_SIZE * 0.7).max(0.0)
                })
                .unwrap_or(f32::MAX)
        })
        .collect();
    let mut order: Vec<usize> = (0..chunks.len()).collect();
    order.sort_by(|&a, &b| dists[a].total_cmp(&dists[b]));
    for k in order {
        let d = dists[k];
        let lod = std::env::var("OCAK_LOD").ok().and_then(|v| v.parse().ok()).unwrap_or_else(|| LOD_DISTANCES.iter().position(|&t| d < t).unwrap_or(3));
        if chunks[k].lod == Some(lod) {
            continue;
        }
        if budget == 0 {
            pending += 1;
            continue;
        }
        budget -= 1;
        let Ok(info) = chunk_info.get(chunks[k].entity) else {
            continue;
        };
        let handle = chunks[k].meshes[lod]
            .get_or_insert_with(|| meshes.add(build_chunk_mesh(&hf, info.cx, info.cz, lod)))
            .clone();
        commands
            .entity(chunks[k].entity)
            .insert((Mesh3d(handle), Visibility::Inherited));
        chunks[k].lod = Some(lod);
    }
    streaming.pending = pending;
}

fn stream_grass(
    mut commands: Commands,
    options: Res<Options>,
    hf: Res<Heightfield>,
    mut streaming: ResMut<Streaming>,
    camera: Query<&GlobalTransform, With<LandscapeCamera>>,
    mut meshes: ResMut<Assets<Mesh>>,
) {
    if !options.grass {
        return;
    }
    let Ok(cam) = camera.single() else { return };
    let cam = cam.translation();
    let cam2 = Vec2::new(cam.x, cam.z);
    let reach = (GRASS_RADIUS / GRASS_CELL).ceil() as i32 + 1;
    let (ccx, ccz) = (
        (cam2.x / GRASS_CELL).floor() as i32,
        (cam2.y / GRASS_CELL).floor() as i32,
    );
    // Drop what is too far.
    let far = GRASS_RADIUS + GRASS_CELL;
    let stale: Vec<(i32, i32)> = streaming
        .grass
        .keys()
        .filter(|(x, z)| {
            let c = (Vec2::new(*x as f32, *z as f32) + Vec2::splat(0.5)) * GRASS_CELL;
            c.distance(cam2) > far
        })
        .copied()
        .collect();
    for key in stale {
        if let Some(state) = streaming.grass.remove(&key) {
            commands.entity(state.entity).despawn();
        }
    }
    // Wanted cells, nearest first.
    let mut wanted: Vec<((i32, i32), f32, u8)> = Vec::new();
    for dz in -reach..=reach {
        for dx in -reach..=reach {
            let key = (ccx + dx, ccz + dz);
            let c = (Vec2::new(key.0 as f32, key.1 as f32) + Vec2::splat(0.5)) * GRASS_CELL;
            let d = c.distance(cam2);
            if d > GRASS_RADIUS {
                continue;
            }
            wanted.push((key, d, if d < 55.0 { 0 } else { 1 }));
        }
    }
    wanted.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut budget = 6;
    let mut pending = 0;
    for (key, _, level) in wanted {
        if streaming.grass.get(&key).is_some_and(|s| s.level == level) {
            continue;
        }
        if budget == 0 {
            pending += 1;
            continue;
        }
        budget -= 1;
        if let Some(old) = streaming.grass.remove(&key) {
            commands.entity(old.entity).despawn();
        }
        let entity = match build_grass_cell(&hf, key.0, key.1, level, hf.seed) {
            Some(mesh) => commands
                .spawn((
                    Mesh3d(meshes.add(mesh)),
                    MeshMaterial3d(streaming.grass_material.clone()),
                    Transform::default(),
                    NotShadowCaster,
                ))
                .id(),
            None => commands.spawn(Transform::default()).id(),
        };
        streaming.grass.insert(key, GrassState { entity, level });
    }
    streaming.pending += pending;
}

// ---------------------------------------------------------------------------------------------
// Bench and screenshots
// ---------------------------------------------------------------------------------------------

#[derive(PartialEq, Clone, Copy)]
enum Phase {
    Settle,
    Capture,
    WaitFile,
    Measure,
    Done,
}

#[derive(Resource)]
struct Driver {
    views: Vec<usize>,
    index: usize,
    phase: Phase,
    frames: u32,
    measured: Vec<(f32, u32)>,
    gpu_samples: HashMap<String, Vec<f64>>,
    gpu_medians: HashMap<String, Vec<f64>>,
    sum_ms: f64,
    count: u32,
    last: Instant,
    shot_done: Arc<AtomicBool>,
    placed: bool,
    started: Instant,
    view_started: Instant,
}

impl Driver {
    fn new(options: &Options) -> Self {
        let views = match &options.views {
            Some(names) => names
                .iter()
                .filter_map(|n| VIEWS.iter().position(|v| v.name == n))
                .collect(),
            None => (0..VIEWS.len()).collect(),
        };
        Self {
            views,
            index: 0,
            phase: Phase::Settle,
            frames: 0,
            measured: Vec::new(),
            gpu_samples: HashMap::new(),
            gpu_medians: HashMap::new(),
            sum_ms: 0.0,
            count: 0,
            last: Instant::now(),
            shot_done: Arc::new(AtomicBool::new(false)),
            placed: false,
            started: Instant::now(),
            view_started: Instant::now(),
        }
    }
}

fn sun_direction(elevation_azimuth: Vec2) -> Vec3 {
    let (el, az) = (
        elevation_azimuth.x.to_radians(),
        elevation_azimuth.y.to_radians(),
    );
    // Azimuth 0 = north (-Z), 90 = east (+X).
    Vec3::new(el.cos() * az.sin(), el.sin(), -el.cos() * az.cos()).normalize()
}

/// Slowly nudges the sun in interactive mode so the atmosphere is visibly alive.
fn wave_the_sun(
    options: Res<Options>,
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mut sun: Query<&mut Transform, With<Sun>>,
) {
    if options.headless_run() {
        return;
    }
    let dir = if keys.pressed(KeyCode::KeyQ) {
        -1.0
    } else if keys.pressed(KeyCode::KeyE) {
        1.0
    } else {
        0.0
    };
    if dir != 0.0 {
        for mut t in &mut sun {
            t.rotate_x(dir * time.delta_secs() * 0.3);
        }
    }
}

fn drive_views(
    mut commands: Commands,
    options: Res<Options>,
    mut driver: ResMut<Driver>,
    streaming: Res<Streaming>,
    hf: Res<Heightfield>,
    target: Option<Res<OffscreenTarget>>,
    diagnostics: Res<bevy::diagnostic::DiagnosticsStore>,
    mut camera: Query<(&mut Transform, &mut Exposure), (With<LandscapeCamera>, Without<Sun>)>,
    mut sun: Query<&mut Transform, With<Sun>>,
    mut exit: MessageWriter<AppExit>,
) {
    if !options.headless_run() {
        // Interactive: put the sun and camera at the first view once.
        if !driver.placed {
            driver.placed = true;
            place_view(&VIEWS[0], &hf, &mut camera, &mut sun);
        }
        return;
    }
    if driver.phase == Phase::Done {
        return;
    }
    if driver.views.is_empty() || driver.index >= driver.views.len() {
        finish(&mut driver, &options, &mut exit);
        return;
    }
    let view = &VIEWS[driver.views[driver.index]];
    if !driver.placed {
        place_view(view, &hf, &mut camera, &mut sun);
        driver.placed = true;
        driver.view_started = Instant::now();
        driver.phase = Phase::Settle;
        driver.frames = 0;
    }
    let now = Instant::now();
    let dt = now.duration_since(driver.last).as_secs_f64() * 1000.0;
    driver.last = now;
    driver.frames += 1;

    match driver.phase {
        Phase::Settle => {
            // Wait for streaming to finish plus 90 frames so the sky and temporal AA settle.
            if driver.frames > 20 && streaming.pending > 0 {
                driver.frames = 20;
            }
            // The first view also waits for shaders to compile, which is asynchronous.
            let min_secs = if driver.index == 0 { 8.0 } else { 1.5 };
            if driver.frames >= 90 && driver.view_started.elapsed().as_secs_f32() >= min_secs {
                if options.shoot.is_some() {
                    driver.phase = Phase::Capture;
                } else {
                    driver.phase = Phase::Measure;
                    driver.frames = 0;
                    driver.sum_ms = 0.0;
                    driver.count = 0;
                }
            }
        }
        Phase::Capture => {
            let dir = options.shoot.clone().unwrap();
            std::fs::create_dir_all(&dir).ok();
            let path = dir.join(format!("{}.png", view.name));
            let _ = std::fs::remove_file(&path);
            let name = view.name;
            let done = driver.shot_done.clone();
            done.store(false, Ordering::SeqCst);
            let mut save = save_to_disk(path);
            commands
                .spawn(Screenshot::image(target.unwrap().0.clone()))
                .observe(move |captured: On<ScreenshotCaptured>| {
                    let data = captured.image.data.as_ref().map(|d| d.as_slice()).unwrap_or(&[]);
                    let mut sum = 0u64;
                    let mut n = 0u64;
                    for px in data.chunks_exact(4).step_by(7) {
                        sum += px[0] as u64 + px[1] as u64 + px[2] as u64;
                        n += 3;
                    }
                    let mean = if n > 0 { sum as f32 / n as f32 } else { 0.0 };
                    println!("shot {name}: mean pixel {mean:.1} of 255");
                    if mean < 3.0 {
                        eprintln!("shot {name} is blank, this run is void");
                    }
                    save(captured);
                    done.store(true, Ordering::SeqCst);
                });
            driver.phase = Phase::WaitFile;
            driver.frames = 0;
        }
        Phase::WaitFile => {
            if driver.shot_done.load(Ordering::SeqCst) && driver.frames > 10 {
                if options.bench {
                    driver.phase = Phase::Measure;
                    driver.frames = 0;
                    driver.sum_ms = 0.0;
                    driver.count = 0;
                } else {
                    next_view(&mut driver);
                }
            } else if driver.frames > 900 {
                eprintln!("screenshot for {} timed out", view.name);
                next_view(&mut driver);
            }
        }
        Phase::Measure => {
            driver.sum_ms += dt;
            driver.count += 1;
            // GPU timestamps: `render/<pass path>/elapsed_gpu`, in ms.
            for diag in diagnostics.iter() {
                let path = diag.path().as_str();
                if let Some(name) = path
                    .strip_prefix("render/")
                    .and_then(|r| r.strip_suffix("/elapsed_gpu"))
                    && let Some(v) = diag.value()
                {
                    driver.gpu_samples.entry(name.to_string()).or_default().push(v);
                }
            }
            if driver.frames >= 240 {
                let samples = std::mem::take(&mut driver.gpu_samples);
                for (name, mut v) in samples {
                    v.sort_by(|a, b| a.total_cmp(b));
                    let median = v[v.len() / 2];
                    driver.gpu_medians.entry(name).or_default().push(median);
                }
                let avg = (driver.sum_ms / driver.count.max(1) as f64) as f32;
                println!("view {}: {avg:.2} ms", view.name);
                let count = driver.count;
                driver.measured.push((avg, count));
                next_view(&mut driver);
            }
        }
        Phase::Done => {}
    }
}

fn next_view(driver: &mut Driver) {
    driver.index += 1;
    driver.placed = false;
    driver.frames = 0;
    driver.phase = Phase::Settle;
}

fn finish(driver: &mut Driver, options: &Options, exit: &mut MessageWriter<AppExit>) {
    driver.phase = Phase::Done;
    if options.bench && !driver.measured.is_empty() {
        let total: f32 = driver.measured.iter().map(|(a, _)| a).sum();
        println!(
            "frame time average: {:.2} ms",
            total / driver.measured.len() as f32
        );
        // Median GPU time per pass per view, averaged over views. Steady under shared GPU load.
        let mut names: Vec<_> = driver.gpu_medians.keys().cloned().collect();
        names.sort();
        let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len().max(1) as f64;
        if let Some(frame) = driver.gpu_medians.get("gpu_frame") {
            println!("gpu frame: {:.2} ms", mean(frame));
        }
        for name in names.iter().filter(|n| *n != "gpu_frame") {
            let m = mean(&driver.gpu_medians[name]);
            if m > 0.02 {
                println!("gpu pass {name}: {m:.2} ms");
            }
        }
    }
    println!(
        "total run: {:.1} s",
        driver.started.elapsed().as_secs_f32()
    );
    exit.write(AppExit::Success);
}

fn place_view(
    view: &View,
    hf: &Heightfield,
    camera: &mut Query<(&mut Transform, &mut Exposure), (With<LandscapeCamera>, Without<Sun>)>,
    sun: &mut Query<&mut Transform, With<Sun>>,
) {
    let custom_view;
    let view = if view.name == "custom" {
        let v: Vec<f32> = std::env::var("OCAK_VIEW")
            .unwrap_or_default()
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if v.len() >= 8 {
            custom_view = View {
                name: "custom",
                eye: Vec3::new(v[0], v[1], v[2]),
                target: Vec3::new(v[3], v[4], v[5]),
                sun: Vec2::new(v[6], v[7]),
                ev100: v.get(8).copied().unwrap_or(13.4),
            };
            &custom_view
        } else {
            view
        }
    } else {
        view
    };
    let ground = |x: f32, z: f32| hf.sample(Vec2::new(x, z)).max(WATER_Y);
    let eye = Vec3::new(
        view.eye.x,
        ground(view.eye.x, view.eye.z) + view.eye.y,
        view.eye.z,
    );
    let target = Vec3::new(
        view.target.x,
        ground(view.target.x, view.target.z) + view.target.y,
        view.target.z,
    );
    for (mut t, mut e) in camera.iter_mut() {
        *t = Transform::from_translation(eye).looking_at(target, Vec3::Y);
        e.ev100 = view.ev100;
    }
    for mut t in sun.iter_mut() {
        *t = Transform::default().looking_to(-sun_direction(view.sun), Vec3::Y);
    }
}

#[allow(dead_code)]
fn unused(_: f32) -> f32 {
    PI
}
