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
        atmosphere::ScatteringMedium, light_consts::lux, Atmosphere, AtmosphereEnvironmentMapLight,
        CascadeShadowConfigBuilder, DirectionalLightShadowMap, NotShadowCaster, SunDisk,
    },
    mesh::{Indices, PrimitiveTopology},
    pbr::{AtmosphereSettings, ExtendedMaterial, MaterialExtension},
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        render_resource::{AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat},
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
const CELL: f32 = WORLD / (GRID as f32 - 1.0);
/// Terrain chunks per side, and quads per chunk side at full detail.
const CHUNKS: usize = 16;
const CHUNK_QUADS: usize = 64;
const CHUNK_SIZE: f32 = WORLD / CHUNKS as f32;
/// The water surface height. The terrain is built around it.
const WATER_Y: f32 = 0.0;
/// Distances at which a terrain chunk drops to the next level of detail.
const LOD_DISTANCES: [f32; 3] = [260.0, 620.0, 1300.0];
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

/// Ridged fBm in [0, ~1]: sharp crests, used for mountains.
fn ridged_fbm(mut p: Vec2, octaves: u32, seed: u32) -> f32 {
    let mut a = 0.55;
    let mut sum = 0.0;
    let mut weight = 1.0;
    for i in 0..octaves {
        let n = noised(p, seed.wrapping_add(i * 1319));
        let mut r = 1.0 - n.x.abs();
        r *= r;
        sum += r * a * weight;
        weight = (r * 1.6).clamp(0.2, 1.0);
        a *= 0.5;
        p = Vec2::new(1.7 * p.x - 1.1 * p.y, 1.1 * p.x + 1.7 * p.y);
    }
    sum
}

/// The terrain height in metres at a world position. This is the single source of truth.
fn terrain_height(p: Vec2, seed: u32) -> f32 {
    let warp = Vec2::new(
        noised(p * 0.004, seed ^ 0x51).x,
        noised(p * 0.004 + Vec2::splat(31.7), seed ^ 0x52).x,
    ) * 60.0;
    let q = p + warp;

    // Distance from the middle: 0 in the valley, about 1 at the border.
    let rr = Vec2::new(q.x / 1000.0, q.y / 950.0);
    let edge = rr.length() + 0.22 * noised(q * 0.0016, seed ^ 0x61).x;
    let north = smooth(-150.0, -950.0, q.y);

    let m = smooth(0.40, 0.98, edge);
    let ridged = ridged_fbm(q * 0.0028, 6, seed ^ 0x71);
    // Higher toward the border, so the edge of the world is a wall and never a horizon gap.
    let wall = 0.75 + 0.8 * smooth(0.8, 1.25, edge);
    let mountains = m * wall * (90.0 + 330.0 * ridged * (0.45 + 0.55 * north));

    let hills = fbm_eroded(q * 0.0042, 6, seed ^ 0x81);
    let meadow = 9.0 + hills * 48.0 * (0.4 + 0.6 * smooth(0.1, 0.7, edge));

    let mut h = meadow + mountains;

    // A lake with an uneven shore.
    let lake_center = Vec2::new(-60.0, 60.0);
    let d = ((p - lake_center) * Vec2::new(1.0, 1.35)).length()
        * (1.0 + 0.25 * noised(p * 0.0034, seed ^ 0x91).x);
    let basin = smooth(480.0, 200.0, d);
    let bed = -26.0 + hills * 14.0;
    h = lerp(h, bed, basin);

    // Fine bumps so the 2 m mesh is not glassy.
    h += noised(p * 0.045, seed ^ 0xa1).x * 0.10 + noised(p * 0.13, seed ^ 0xa2).x * 0.04;
    h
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

#[derive(Resource)]
struct Heightfield {
    h: Vec<f32>,
    seed: u32,
}

impl Heightfield {
    fn generate(seed: u32) -> Self {
        let mut h = vec![0.0f32; GRID * GRID];
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16);
        let rows_per = GRID.div_ceil(threads);
        std::thread::scope(|s| {
            for (ci, chunk) in h.chunks_mut(rows_per * GRID).enumerate() {
                s.spawn(move || {
                    for (k, v) in chunk.iter_mut().enumerate() {
                        let row = ci * rows_per + k / GRID;
                        let col = k % GRID;
                        let p = Vec2::new(col as f32 * CELL - HALF, row as f32 * CELL - HALF);
                        *v = terrain_height(p, seed);
                    }
                });
            }
        });
        Self { h, seed }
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
        (1.0 - smooth(0.15, 0.28, slope)) * smooth(1.3, 3.0, h - WATER_Y) * (1.0 - smooth(150.0, 230.0, h))
    }
}

// ---------------------------------------------------------------------------------------------
// Materials
// ---------------------------------------------------------------------------------------------

/// The terrain material: grass, rock and dirt blended in the shader. With `mode` 1 it renders
/// plain rock (triplanar in world space) so scattered boulders match the cliffs.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
struct TerrainExt {
    #[texture(100)]
    #[sampler(101)]
    grass_diff: Handle<Image>,
    #[texture(102)]
    grass_nor: Handle<Image>,
    #[texture(103)]
    rock_diff: Handle<Image>,
    #[texture(104)]
    rock_nor: Handle<Image>,
    #[texture(105)]
    dirt_diff: Handle<Image>,
    #[texture(106)]
    dirt_nor: Handle<Image>,
    #[uniform(107)]
    params: TerrainParams,
}

#[derive(ShaderType, Debug, Clone)]
struct TerrainParams {
    /// Metres per texture repeat: x grass, y rock, z dirt, w large-scale variation.
    tiling: Vec4,
    /// x water level, y mode (0 terrain, 1 rock object), z snow line, w unused.
    levels: Vec4,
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
        eye: Vec3::new(-300.0, 1.8, 330.0),
        target: Vec3::new(-120.0, 4.0, 60.0),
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
];

// ---------------------------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------------------------

fn main() {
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
    let tex = |bytes: &[u8], srgb: bool, images: &mut Assets<Image>| {
        images.add(material_texture(bytes, srgb))
    };
    let (grass_diff, grass_nor, rock_diff, rock_nor, dirt_diff, dirt_nor) = (
        tex(include_bytes!("../../assets/ocak_landscape/grass_diff.jpg"), true, &mut images),
        tex(include_bytes!("../../assets/ocak_landscape/grass_nor_gl.jpg"), false, &mut images),
        tex(include_bytes!("../../assets/ocak_landscape/rock_diff.jpg"), true, &mut images),
        tex(include_bytes!("../../assets/ocak_landscape/rock_nor_gl.jpg"), false, &mut images),
        tex(include_bytes!("../../assets/ocak_landscape/dirt_diff.jpg"), true, &mut images),
        tex(include_bytes!("../../assets/ocak_landscape/dirt_nor_gl.jpg"), false, &mut images),
    );
    println!("textures: {:.0} ms", started.elapsed().as_secs_f32() * 1000.0);

    let terrain_ext = |mode: f32| TerrainExt {
        grass_diff: grass_diff.clone(),
        grass_nor: grass_nor.clone(),
        rock_diff: rock_diff.clone(),
        rock_nor: rock_nor.clone(),
        dirt_diff: dirt_diff.clone(),
        dirt_nor: dirt_nor.clone(),
        params: TerrainParams {
            tiling: Vec4::new(3.2, 4.0, 3.0, 61.0),
            levels: Vec4::new(WATER_Y, mode, 0.0, { let d = std::env::var("OCAK_DEBUG").unwrap_or_default(); if d.contains("flat") { 2.0 } else if d.contains("nonormal") { 1.0 } else { 0.0 } }),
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
            params: WaterParams {
                shallow_color: Vec4::new(0.07, 0.20, 0.17, 1.0),
                deep_color: Vec4::new(0.003, 0.028, 0.045, 1.0),
                foam_color: Vec4::new(0.9, 0.93, 0.95, 1.0),
                levels: Vec4::new(WATER_Y, HALF, GRID as f32, 1.0),
                waves: Vec4::new(43.0, 13.0, 3.7, 0.30),
            },
        },
    });
    commands.spawn((
        Name::new("water"),
        Mesh3d(meshes.add(Plane3d::new(Vec3::Y, Vec2::splat(WORLD * 0.5 + 50.0)))),
        MeshMaterial3d(water_material),
        Transform::from_xyz(0.0, WATER_Y, 0.0),
        NotShadowCaster,
    ));

    // --- sky and sun
    let earth = scattering_mediums.add(ScatteringMedium::earth(256, 256));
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
            aerial_view_lut_max_distance: 6.0e3,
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
        end_margin: 3000.0..3100.0,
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
            let slope = 1.0 - hf.normal(p).y;
            if h < 2.5 || h > 190.0 || slope > 0.13 {
                continue;
            }
            let forest = 0.5
                + 0.5 * noised(p * 0.0055, seed ^ 0xc1).x
                + 0.25 * noised(p * 0.021, seed ^ 0xc2).x;
            let density = smooth(0.50, 0.85, forest) * (1.0 - smooth(120.0, 190.0, h));
            if rng.f32() > density * 0.95 {
                continue;
            }
            // Pines like height, oaks like the lowlands.
            let oak_chance = 1.0 - smooth(18.0, 70.0, h);
            let kind = if rng.f32() < oak_chance * 0.7 {
                2
            } else {
                (rng.next_u32() % 2) as usize
            };
            let scale = rng.range(0.75, 1.35);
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
