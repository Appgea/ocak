//! The ocean material, the projected grid mesh and the small procedural textures.

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    mesh::{Indices, PrimitiveTopology},
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::{AsBindGroup, Extent3d, ShaderType, TextureDimension, TextureFormat},
    shader::ShaderRef,
};

const SURFACE_SHADER: &str = "shaders/ocak_ocean/ocean_surface.wesl";

pub type OceanMaterial = ExtendedMaterial<StandardMaterial, OceanExt>;

/// Everything the surface shader reads as numbers. Mirrors `OceanParams` in `ocean_surface.wesl`.
#[derive(ShaderType, Debug, Clone, Default)]
pub struct OceanShaderParams {
    pub lengths: Vec4,
    pub view: Vec4,
    pub water_deep: Vec4,
    pub water_shallow: Vec4,
    pub absorb: Vec4,
    pub bed: Vec4,
    pub misc: Vec4,
    pub wind: Vec4,
    pub grid: Vec4,
}

/// Extra grid on the sides, so waves that lean in do not open gaps.
pub const MARGIN_X: f32 = 0.3;
pub const MARGIN_Y: f32 = 0.08;
/// How far below the screen bottom the coarse extra rows go.
pub const EXTRA_REACH: f32 = 1.6;
/// Lowest and highest grid row in ndc.
pub const NDC_LO: f32 = 2.0 * (-MARGIN_Y - EXTRA_REACH) - 1.0;
pub const NDC_HI: f32 = 2.0 * (1.0 + MARGIN_Y) - 1.0;

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct OceanExt {
    #[uniform(100)]
    pub params: OceanShaderParams,
    #[texture(101, dimension = "2d_array")]
    #[sampler(102)]
    pub disp: Handle<Image>,
    #[texture(103, dimension = "2d_array")]
    #[sampler(104)]
    pub slope: Handle<Image>,
    #[texture(105)]
    #[sampler(106)]
    pub foam: Handle<Image>,
    #[texture(107)]
    #[sampler(108)]
    pub bed: Handle<Image>,
}

impl MaterialExtension for OceanExt {
    fn vertex_shader() -> ShaderRef {
        SURFACE_SHADER.into()
    }
    fn fragment_shader() -> ShaderRef {
        SURFACE_SHADER.into()
    }
    // The grid is made on the GPU from screen points, so it has no meaningful depth prepass
    // or shadow shape. The sea does not cast shadows.
    fn enable_prepass() -> bool {
        false
    }
    fn enable_shadows() -> bool {
        false
    }
}

/// A flat grid of points in `[-margin, 1 + margin]` on both axes. The vertex shader reads
/// them as screen positions. `cells` is the cell count on each axis.
pub fn projected_grid(cells: UVec2) -> Mesh {
    let margin = MARGIN_Y;
    let margin_x = MARGIN_X;
    // Waves lift the water toward the camera, so the bottom needs a coarse extra band that
    // reaches down to the water right under the camera.
    const EXTRA_ROWS: usize = 24;
    let (cx, cy) = (cells.x as usize, cells.y as usize);
    let mut positions = Vec::with_capacity((cx + 1) * (cy + 1 + EXTRA_ROWS));
    let mut rows: Vec<f32> = Vec::new();
    for e in 0..EXTRA_ROWS {
        let t = e as f32 / EXTRA_ROWS as f32; // 0 = lowest
        rows.push(-margin - EXTRA_REACH * (1.0 - t).powf(1.8));
    }
    for y in 0..=cy {
        rows.push(-margin + (1.0 + 2.0 * margin) * y as f32 / cy as f32);
    }
    for &v in &rows {
        for x in 0..=cx {
            let u = -margin_x + (1.0 + 2.0 * margin_x) * x as f32 / cx as f32;
            positions.push([u, v, 0.0]);
        }
    }
    let cy = rows.len() - 1;
    // UV x: how much coarser than the main rows this row is. The shader blurs waves to match.
    let main_step = (1.0 + 2.0 * margin) / (cells.y as f32);
    let mut uvs: Vec<[f32; 2]> = Vec::with_capacity(positions.len());
    for (ri, _) in rows.iter().enumerate() {
        let below = if ri == 0 { rows[1] - rows[0] } else { rows[ri] - rows[ri - 1] };
        let above = if ri + 1 < rows.len() { rows[ri + 1] - rows[ri] } else { below };
        let spacing = below.max(above) / main_step;
        for _ in 0..=cx {
            uvs.push([spacing.max(1.0), 0.0]);
        }
    }
    let normals = vec![[0.0, 1.0, 0.0]; positions.len()];
    let mut indices = Vec::with_capacity(cx * cy * 6);
    for y in 0..cy {
        for x in 0..cx {
            let i = (y * (cx + 1) + x) as u32;
            let w = (cx + 1) as u32;
            indices.extend_from_slice(&[i, i + 1, i + w, i + 1, i + w + 1, i + w]);
        }
    }
    Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    )
    .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
    .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
    .with_inserted_indices(Indices::U32(indices))
}

fn hash2(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x27d4_eb2d) ^ (y as u32).wrapping_mul(0x1656_67b1) ^ seed;
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Tileable value noise with `period` cells across the image.
fn value_noise(x: f32, y: f32, period: i32, seed: u32) -> f32 {
    let (xi, yi) = (x.floor(), y.floor());
    let (fx, fy) = (x - xi, y - yi);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let w = |i: i32, j: i32| hash2(i.rem_euclid(period), j.rem_euclid(period), seed);
    let (xi, yi) = (xi as i32, yi as i32);
    let a = w(xi, yi) + (w(xi + 1, yi) - w(xi, yi)) * sx;
    let b = w(xi, yi + 1) + (w(xi + 1, yi + 1) - w(xi, yi + 1)) * sx;
    a + (b - a) * sy
}

/// Tileable cellular noise: distance to the nearest of one random point per cell.
fn worley(x: f32, y: f32, period: i32, seed: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let mut best = 4.0f32;
    for j in -1..=1 {
        for i in -1..=1 {
            let (cx, cy) = (xi + i, yi + j);
            let px = cx as f32 + hash2(cx.rem_euclid(period), cy.rem_euclid(period), seed);
            let py = cy as f32 + hash2(cx.rem_euclid(period), cy.rem_euclid(period), seed ^ 0x55);
            best = best.min((px - x).powi(2) + (py - y).powi(2));
        }
    }
    best.sqrt()
}

/// A 512 px tileable foam pattern. R: lacy bubble clusters, G: softer large patches.
pub fn foam_texture() -> Image {
    const S: usize = 512;
    let mut data = vec![0u8; S * S * 4];
    for y in 0..S {
        for x in 0..S {
            let (u, v) = (x as f32 / S as f32, y as f32 / S as f32);
            // Bubbles: inverted cell distance at two scales, broken by value noise.
            let mut r = 0.0;
            let mut amp = 0.55;
            let mut period = 8;
            for o in 0..4 {
                let p = period as f32;
                let w = 1.0 - worley(u * p, v * p, period, 11 + o).min(1.0);
                let n = value_noise(u * p * 2.0, v * p * 2.0, period * 2, 31 + o);
                r += amp * (w * w * 0.7 + n * 0.3);
                amp *= 0.5;
                period *= 2;
            }
            let mut g = 0.0;
            let mut amp = 0.5;
            let mut period = 4;
            for o in 0..5 {
                let p = period as f32;
                g += amp * value_noise(u * p, v * p, period, 71 + o);
                amp *= 0.5;
                period *= 2;
            }
            let i = (y * S + x) * 4;
            data[i] = (r.clamp(0.0, 1.0) * 255.0) as u8;
            data[i + 1] = (g.clamp(0.0, 1.0) * 255.0) as u8;
            data[i + 2] = 0;
            data[i + 3] = 255;
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: S as u32,
            height: S as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 8,
        ..default()
    });
    image
}

/// f32 to IEEE half bits. Flushes tiny values to zero. Enough for sea floor heights.
fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = b & 0x7f_ffff;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7bff
    } else {
        sign | ((exp as u16) << 10) | (man >> 13) as u16
    }
}

/// A sea floor map: world Y of the floor on a `size` x `size` grid, from `height(x, z)`.
pub fn bed_texture(size: usize, origin: Vec2, extent: Vec2, height: impl Fn(f32, f32) -> f32) -> Image {
    let mut data = Vec::with_capacity(size * size * 2);
    for y in 0..size {
        for x in 0..size {
            let p = origin + extent * Vec2::new(x as f32, y as f32) / (size - 1) as f32;
            data.extend_from_slice(&f16_bits(height(p.x, p.y)).to_le_bytes());
        }
    }
    let mut image = Image::new(
        Extent3d {
            width: size as u32,
            height: size as u32,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::R16Float,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::linear();
    image
}
