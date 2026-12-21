//! Ocak showcase: a golden-hour villa, outdoors to indoors.
//!
//! Physically based sun and sky (atmosphere), Solari raytraced global illumination,
//! CC0 PBR materials (ambientCG), volumetric light shafts, AgX tonemapping, subtle bloom.
//!
//! Setup (downloads about 40 MB of CC0 textures, not committed):
//!
//! ```text
//! python ocak/showcase_assets.py
//! ```
//!
//! Run:
//!
//! ```text
//! cargo run --release --example ocak_showcase --no-default-features --features ocak,png,free_camera
//! ```
//!
//! Flags:
//! - none: interactive. Keys 1-6 jump to the six views, free camera with WASD + mouse.
//! - `--bench`: renders the six views offscreen and prints `frame time average: X ms`, then exits.
//! - `--shoot DIR`: writes one PNG per view into `DIR`, then exits.
//! - Both together: the bench window runs first, then the six shots.
//! - `--views a,b,c`: only these view names. `--size WxH`: render size, default 1920x1080.
//! - `--warmup N`: warm-up frames per view (Solari needs time to converge).

use std::{
    f32::consts::PI,
    path::PathBuf,
};

use bevy::{
    anti_alias::taa::TemporalAntiAliasing,
    camera::{CameraMainTextureUsages, Exposure, RenderTarget},
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::{DiagnosticPath, DiagnosticsStore},
    image::{
        ImageAddressMode, ImageFilterMode, ImageLoaderSettings, ImageSampler,
        ImageSamplerDescriptor,
    },
    light::{
        atmosphere::ScatteringMedium, light_consts::lux, Atmosphere, AtmosphereEnvironmentMapLight,
        CascadeShadowConfigBuilder, FogVolume, SunDisk, VolumetricFog, VolumetricLight,
    },
    mesh::{Indices, VertexAttributeValues},
    pbr::{AtmosphereSettings, CloudLayer},
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
    },
    solari::{
        prelude::{RaytracingMesh3d, SolariLighting, SolariPlugins},
        scene::SolariSunTint,
    },
    window::PresentMode,
    world_serialization::WorldInstanceReady,
};

// ---------------------------------------------------------------------------------------------
// Views
// ---------------------------------------------------------------------------------------------

struct ViewDef {
    name: &'static str,
    eye: Vec3,
    target: Vec3,
    fov_deg: f32,
    /// Exposure value at ISO 100.
    ev100: f32,
}

const VIEWS: [ViewDef; 6] = [
    ViewDef {
        name: "01_hero",
        eye: Vec3::new(3.5, 1.7, 16.5),
        target: Vec3::new(-0.8, 2.3, -1.0),
        fov_deg: 40.0,
        ev100: 12.5,
    },
    ViewDef {
        name: "02_doorway",
        eye: Vec3::new(1.0, 1.5, 5.0),
        target: Vec3::new(-0.5, 1.2, -4.0),
        fov_deg: 55.0,
        ev100: 12.0,
    },
    ViewDef {
        name: "03_interior",
        eye: Vec3::new(-3.4, 1.4, -5.3),
        target: Vec3::new(2.5, 0.9, -2.0),
        fov_deg: 62.0,
        ev100: 11.5,
    },
    ViewDef {
        name: "04_materials",
        eye: Vec3::new(5.4, 1.15, 5.6),
        target: Vec3::new(3.2, 0.8, 2.6),
        fov_deg: 50.0,
        ev100: 13.0,
    },
    ViewDef {
        name: "05_terrace_low",
        eye: Vec3::new(-2.5, 0.6, 9.5),
        target: Vec3::new(3.5, 1.5, 0.5),
        fov_deg: 55.0,
        ev100: 13.0,
    },
    ViewDef {
        name: "06_sunward",
        eye: Vec3::new(-3.0, 1.2, 8.0),
        target: Vec3::new(13.0, 3.6, 19.0),
        fov_deg: 62.0,
        ev100: 14.0,
    },
];

/// Direction from the scene toward the sun. Low, from the right and slightly toward the viewer.
const SUN_DIR: Vec3 = Vec3::new(0.83, 0.14, 0.54);

// ---------------------------------------------------------------------------------------------
// Entry
// ---------------------------------------------------------------------------------------------

#[derive(Resource, Clone)]
struct Args {
    bench: bool,
    shoot: Option<PathBuf>,
    views: Vec<usize>,
    size: UVec2,
    warmup: u32,
    first_warmup: u32,
    measure: u32,
}

fn parse_args() -> Args {
    let mut a = Args {
        bench: false,
        shoot: None,
        views: (0..VIEWS.len()).collect(),
        size: UVec2::new(1920, 1080),
        warmup: 90,
        first_warmup: 200,
        measure: 90,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--bench" => a.bench = true,
            "--shoot" => a.shoot = it.next().map(PathBuf::from),
            "--views" => {
                let list = it.next().unwrap_or_default();
                a.views = list
                    .split(',')
                    .filter_map(|n| VIEWS.iter().position(|v| v.name.contains(n)))
                    .collect();
            }
            "--size" => {
                let s = it.next().unwrap_or_default();
                if let Some((w, h)) = s.split_once('x') {
                    a.size = UVec2::new(w.parse().unwrap_or(1920), h.parse().unwrap_or(1080));
                }
            }
            "--warmup" => {
                a.warmup = it.next().and_then(|s| s.parse().ok()).unwrap_or(a.warmup);
                a.first_warmup = a.warmup * 2;
            }
            _ => {}
        }
    }
    a
}

/// Tuning knob: `SHOWCASE_<NAME>=value` overrides a default without rebuilding.
fn knob(name: &str, default: f32) -> f32 {
    std::env::var(format!("SHOWCASE_{name}"))
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn main() {
    let args = parse_args();
    let offscreen = args.bench || args.shoot.is_some();

    let mut app = App::new();
    app.insert_resource(args.clone())
        .insert_resource(GlobalAmbientLight::NONE)
        .insert_resource(ClearColor(Color::BLACK))
        .add_plugins((
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "Ocak showcase".into(),
                        resolution: if offscreen {
                            (640, 360).into()
                        } else {
                            (1600, 900).into()
                        },
                        present_mode: PresentMode::AutoNoVsync,
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    // Textures live in the repo's assets/ folder whatever the working directory.
                    file_path: concat!(env!("CARGO_MANIFEST_DIR"), "/assets").into(),
                    ..default()
                }),
            SolariPlugins,
            RenderDiagnosticsPlugin,
        ))
        .add_systems(Startup, (setup_scene, setup_camera).chain());

    if offscreen {
        app.add_systems(Update, drive_views);
    } else {
        app.add_plugins(FreeCameraPlugin)
            .add_systems(Update, jump_to_view);
    }
    app.run();
}

/// Fraction of sunlight left after crossing Earth's atmosphere at sea level, per color channel.
/// Same medium as `ScatteringMedium::earth`: Rayleigh, Mie and ozone. Raster shading reads this
/// from the atmosphere's lookup table; Solari does not, so the scene computes it once.
fn sun_transmittance(elevation: f32) -> Vec3 {
    const R: f64 = 6_360_000.0;
    const TOP: f64 = 6_460_000.0;
    let rayleigh = [5.802e-6, 13.558e-6, 33.1e-6];
    let mie = 4.44e-6;
    let ozone = [0.65e-6, 1.881e-6, 0.085e-6];
    let mu = (elevation as f64).sin();
    // Distance from the ground to the top of the atmosphere along the sun ray.
    let b = R * mu;
    let t_max = -b + (b * b + TOP * TOP - R * R).sqrt();
    let steps = 400;
    let dt = t_max / steps as f64;
    let mut tau = [0.0f64; 3];
    for i in 0..steps {
        let t = (i as f64 + 0.5) * dt;
        let r = (R * R + 2.0 * R * mu * t + t * t).sqrt();
        let h = r - R;
        let d_r = (-h / 8000.0).exp();
        let d_m = (-h / 1200.0).exp();
        let d_o = (1.0 - (h - 25_000.0).abs() / 15_000.0).max(0.0);
        for c in 0..3 {
            tau[c] += (rayleigh[c] * d_r + mie * d_m + ozone[c] * d_o) * dt;
        }
    }
    Vec3::new(
        (-tau[0]).exp() as f32,
        (-tau[1]).exp() as f32,
        (-tau[2]).exp() as f32,
    )
}

// ---------------------------------------------------------------------------------------------
// Meshes and materials
// ---------------------------------------------------------------------------------------------

/// Solari wants UVs, tangents and 32-bit indices.
fn finish(mut m: Mesh) -> Mesh {
    if !m.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
        m.generate_tangents().unwrap();
    }
    if let Some(Indices::U16(i)) = m.indices() {
        let v: Vec<u32> = i.iter().map(|&x| x as u32).collect();
        m.insert_indices(Indices::U32(v));
    }
    m
}

/// A box whose UVs follow world position, so a texture runs on across abutting boxes.
/// `tile` is the size in meters of one texture repeat.
fn box_mesh(size: Vec3, center: Vec3, tile: f32) -> Mesh {
    let mut m: Mesh = Cuboid::new(size.x, size.y, size.z).into();
    let (Some(VertexAttributeValues::Float32x3(pos)), Some(VertexAttributeValues::Float32x3(nor))) = (
        m.attribute(Mesh::ATTRIBUTE_POSITION).cloned(),
        m.attribute(Mesh::ATTRIBUTE_NORMAL).cloned(),
    ) else {
        unreachable!()
    };
    let uv: Vec<[f32; 2]> = pos
        .iter()
        .zip(&nor)
        .map(|(p, n)| {
            let w = Vec3::from(*p) + center;
            let (u, v) = if n[0].abs() > 0.5 {
                (w.z, -w.y)
            } else if n[1].abs() > 0.5 {
                (w.x, w.z)
            } else {
                (w.x, -w.y)
            };
            [u / tile, v / tile]
        })
        .collect();
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    finish(m)
}

struct Pbr {
    color: Handle<Image>,
    normal: Handle<Image>,
    orm: Handle<Image>,
}

fn load_pbr(asset_server: &AssetServer, name: &str) -> Pbr {
    let sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    });
    let load = |file: &str, srgb: bool| {
        let sampler = sampler.clone();
        asset_server
            .load_builder()
            .with_settings(move |s: &mut ImageLoaderSettings| {
                s.is_srgb = srgb;
                s.sampler = sampler.clone();
            })
            .load(format!("ocak_showcase/{name}/{file}.jpg"))
    };
    Pbr {
        color: load("color", true),
        normal: load("normal", false),
        orm: load("orm", false),
    }
}

fn textured(
    materials: &mut Assets<StandardMaterial>,
    pbr: &Pbr,
    tint: Color,
    roughness_scale: f32,
) -> Handle<StandardMaterial> {
    materials.add(StandardMaterial {
        base_color: tint,
        base_color_texture: Some(pbr.color.clone()),
        normal_map_texture: Some(pbr.normal.clone()),
        metallic_roughness_texture: Some(pbr.orm.clone()),
        occlusion_texture: Some(pbr.orm.clone()),
        perceptual_roughness: roughness_scale,
        metallic: 1.0,
        reflectance: 0.5,
        ..default()
    })
}

struct Mats {
    plaster: Handle<StandardMaterial>,
    floor: Handle<StandardMaterial>,
    grass: Handle<StandardMaterial>,
    paving: Handle<StandardMaterial>,
    rock: Handle<StandardMaterial>,
    roof: Handle<StandardMaterial>,
    wood: Handle<StandardMaterial>,
    dark_wood: Handle<StandardMaterial>,
    rust: Handle<StandardMaterial>,
    dirt: Handle<StandardMaterial>,
    fabric: Handle<StandardMaterial>,
    white: Handle<StandardMaterial>,
    cypress: Handle<StandardMaterial>,
    leaf: Handle<StandardMaterial>,
    hill: Handle<StandardMaterial>,
}

struct Scene<'a, 'w, 's> {
    commands: &'a mut Commands<'w, 's>,
    meshes: &'a mut Assets<Mesh>,
}

impl Scene<'_, '_, '_> {
    fn put(&mut self, mesh: Mesh, mat: &Handle<StandardMaterial>, t: Transform) -> Entity {
        let h = self.meshes.add(mesh);
        self.commands
            .spawn((
                Mesh3d(h.clone()),
                RaytracingMesh3d(h),
                MeshMaterial3d(mat.clone()),
                t,
            ))
            .id()
    }

    /// Axis-aligned box from min to max corner with world-space UVs.
    fn block(&mut self, min: Vec3, max: Vec3, mat: &Handle<StandardMaterial>, tile: f32) {
        let size = max - min;
        let center = (min + max) * 0.5;
        self.put(
            box_mesh(size, center, tile),
            mat,
            Transform::from_translation(center),
        );
    }

    /// A squashed, rotated sphere with tiled UVs: rocks, shrubs, tree crowns, hills.
    fn blob(&mut self, c: Vec3, scale: Vec3, yaw: f32, mat: &Handle<StandardMaterial>, uv_tiles: f32) {
        let mut m = Sphere::new(1.0).mesh().uv(48, 24);
        if let Some(VertexAttributeValues::Float32x2(uv)) = m.attribute_mut(Mesh::ATTRIBUTE_UV_0) {
            for t in uv.iter_mut() {
                t[0] *= uv_tiles * 2.0;
                t[1] *= uv_tiles;
            }
        }
        self.put(
            finish(m),
            mat,
            Transform::from_translation(c)
                .with_rotation(Quat::from_rotation_y(yaw))
                .with_scale(scale),
        );
    }

    /// Mediterranean cypress: a tall dark spindle.
    fn cypress(&mut self, base: Vec3, height: f32, mat: &Handle<StandardMaterial>) {
        let w = height * 0.11;
        self.blob(base + Vec3::Y * height * 0.5, Vec3::new(w, height * 0.5, w), 0.0, mat, 6.0);
    }

    /// Olive-like tree: trunk and a cluster of crowns.
    fn tree(&mut self, base: Vec3, size: f32, trunk: &Handle<StandardMaterial>, leaf: &Handle<StandardMaterial>, seed: f32) {
        let trunk_mesh = finish(Cylinder::new(0.14 * size, 2.2 * size).mesh().resolution(16).build());
        self.put(trunk_mesh, trunk, Transform::from_translation(base + Vec3::Y * 1.1 * size));
        for i in 0..6 {
            let a = seed + i as f32 * 1.05;
            let off = Vec3::new(a.cos() * 1.1, 2.6 + (i % 3) as f32 * 0.45, a.sin() * 1.1) * size;
            self.blob(base + off, Vec3::new(1.5, 1.0, 1.5) * size, a, leaf, 5.0);
        }
    }

    fn sphere(&mut self, c: Vec3, r: f32, mat: &Handle<StandardMaterial>) {
        let m = finish(Sphere::new(r).mesh().uv(96, 48));
        self.put(m, mat, Transform::from_translation(c));
    }
}

// ---------------------------------------------------------------------------------------------
// Ground dressing: macro color variation, dirt patches, grass clumps, flowers
// ---------------------------------------------------------------------------------------------

struct Rng(u32);

impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / 16777216.0
    }
    fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.next()
    }
}

fn hash01(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(374761393)
        ^ (y as u32).wrapping_mul(668265263)
        ^ seed.wrapping_mul(2246822519);
    h = (h ^ (h >> 13)).wrapping_mul(1274126177);
    h ^= h >> 16;
    (h & 0xFF_FFFF) as f32 / 16777216.0
}

/// Smooth value noise in 0..1.
fn vnoise(x: f32, y: f32, seed: u32) -> f32 {
    let (xf, yf) = (x.floor(), y.floor());
    let (fx, fy) = (x - xf, y - yf);
    let (sx, sy) = (fx * fx * (3.0 - 2.0 * fx), fy * fy * (3.0 - 2.0 * fy));
    let (xi, yi) = (xf as i32, yf as i32);
    let a = hash01(xi, yi, seed);
    let b = hash01(xi + 1, yi, seed);
    let c = hash01(xi, yi + 1, seed);
    let d = hash01(xi + 1, yi + 1, seed);
    let top = a + (b - a) * sx;
    let bottom = c + (d - c) * sx;
    top + (bottom - top) * sy
}

fn fbm(x: f32, y: f32, seed: u32) -> f32 {
    0.55 * vnoise(x, y, seed) + 0.3 * vnoise(x * 2.1, y * 2.1, seed + 1) + 0.15 * vnoise(x * 4.3, y * 4.3, seed + 2)
}

/// Where the ground is covered: house, terrace, path.
fn covered(x: f32, z: f32, pad: f32) -> bool {
    let house = x > -9.0 - pad && x < 9.0 + pad && z > -7.0 - pad && z < 6.6 + pad;
    let path = x > -2.4 - pad && x < 1.0 + pad && z > 3.5;
    house || path
}

/// Large-scale grass color: lush green, sun-dried yellow, and a few worn spots.
fn macro_tint(x: f32, z: f32) -> Vec3 {
    let big = fbm(x / 34.0, z / 34.0, 11);
    let mid = fbm(x / 9.0, z / 9.0, 23);
    let dry = ((big - 0.45) / 0.35).clamp(0.0, 1.0) * 0.7;
    let lush = Vec3::new(0.62, 1.0, 0.52);
    let sun_dried = Vec3::new(0.95, 1.05, 0.5);
    let mut c = lush.lerp(sun_dried, dry);
    let worn = ((mid - 0.66) / 0.2).clamp(0.0, 1.0);
    c = c.lerp(Vec3::new(0.95, 0.85, 0.6), worn * 0.4);
    c * (0.9 + 0.2 * fbm(x / 3.0, z / 3.0, 31))
}

/// A noisy flat disc with world-space UVs. `y` is the height above the ground.
fn patch_mesh(center: Vec3, radius: f32, seed: u32, tile: f32) -> Mesh {
    const N: usize = 40;
    let mut pos = vec![[0.0, 0.0, 0.0]];
    for i in 0..N {
        let a = i as f32 / N as f32 * 2.0 * PI;
        let r = radius * (0.6 + 0.8 * fbm(a.cos() * 1.7 + seed as f32, a.sin() * 1.7, seed));
        pos.push([a.cos() * r, 0.0, a.sin() * r]);
    }
    let mut idx = Vec::new();
    for i in 0..N {
        idx.extend([0, 1 + ((i + 1) % N) as u32, 1 + i as u32]);
    }
    let uv: Vec<[f32; 2]> = pos.iter().map(|p| [(p[0] + center.x) / tile, (p[2] + center.z) / tile]).collect();
    let n = pos.len();
    let mut m = Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::default(),
    );
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
    m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; n]);
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    m.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0, 0.0, 0.0, 1.0]; n]);
    m.insert_indices(Indices::U32(idx));
    m
}

/// A tuft of grass blades: bent, tapered, with soft up-leaning normals.
fn clump_mesh(seed: u32) -> Mesh {
    let mut rng = Rng(seed.wrapping_mul(7919).wrapping_add(13));
    let (mut pos, mut nor, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..9 {
        let yaw = rng.range(0.0, 2.0 * PI);
        let (s, c) = yaw.sin_cos();
        let off = Vec3::new(rng.range(-0.09, 0.09), 0.0, rng.range(-0.09, 0.09));
        let h = rng.range(0.09, 0.2);
        let w = rng.range(0.008, 0.013);
        let lean = rng.range(0.04, 0.2) * h;
        let right = Vec3::new(c, 0.0, -s);
        let fwd = Vec3::new(s, 0.0, c);
        let base = pos.len() as u32;
        let pts = [
            off - right * w,
            off + right * w,
            off + fwd * lean * 0.4 + Vec3::Y * h * 0.55 - right * w * 0.7,
            off + fwd * lean * 0.4 + Vec3::Y * h * 0.55 + right * w * 0.7,
            off + fwd * lean + Vec3::Y * h,
        ];
        let face = right.cross(Vec3::Y).normalize();
        let n = (face * 0.12 + Vec3::Y * 0.88).normalize();
        for (i, p) in pts.iter().enumerate() {
            pos.push(p.to_array());
            nor.push(n.to_array());
            uv.push([off.x * 3.0 + i as f32 * 0.02, p.y * 0.8 + off.z * 3.0]);
        }
        idx.extend([base, base + 1, base + 3, base, base + 3, base + 2, base + 2, base + 3, base + 4]);
    }
    let count = pos.len();
    let mut m = Mesh::new(
        bevy::mesh::PrimitiveTopology::TriangleList,
        bevy::asset::RenderAssetUsages::default(),
    );
    m.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
    m.insert_attribute(Mesh::ATTRIBUTE_NORMAL, nor);
    m.insert_attribute(Mesh::ATTRIBUTE_UV_0, uv);
    m.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[1.0, 0.0, 0.0, 1.0]; count]);
    m.insert_indices(Indices::U32(idx));
    m
}

fn ground_dressing(
    s: &mut Scene,
    materials: &mut Assets<StandardMaterial>,
    m: &Mats,
    plain: &StandardMaterial,
) {
    // Tinted ground tiles: one shared quad, one material per tile, world-aligned UVs, so the
    // 2.5 m grass texture runs on across tiles while the color drifts slowly (no visible repeat).
    const TILE: f32 = 1.5;
    let mut quad = Plane3d::default().mesh().size(TILE, TILE).build();
    if let Some(VertexAttributeValues::Float32x2(uv)) = quad.attribute_mut(Mesh::ATTRIBUTE_UV_0) {
        for t in uv.iter_mut() {
            t[0] *= TILE / 2.5;
            t[1] *= TILE / 2.5;
        }
    }
    let quad = s.meshes.add(finish(quad));
    let (nx, nz) = (60, 74);
    let (x0, z0) = (-45.0_f32, -48.0_f32);
    for i in 0..nx {
        for j in 0..nz {
            let (cx, cz) = (x0 + (i as f32 + 0.5) * TILE, z0 + (j as f32 + 0.5) * TILE);
            // Only the house and terrace are left bare; the path sits above the tiles.
            if cx.abs() < 8.8 + TILE * 0.5 && cz > -6.6 - TILE * 0.5 && cz < 6.3 + TILE * 0.5 {
                continue;
            }
            let t = macro_tint(cx, cz);
            let mut mat = plain.clone();
            mat.base_color = Color::srgb(t.x, t.y, t.z);
            mat.uv_transform = bevy::math::Affine2::from_translation(Vec2::new(
                (cx - TILE * 0.5) / 2.5,
                (cz - TILE * 0.5) / 2.5,
            ));
            let h = materials.add(mat);
            s.commands.spawn((
                Mesh3d(quad.clone()),
                RaytracingMesh3d(quad.clone()),
                MeshMaterial3d(h),
                Transform::from_xyz(cx, 0.004, cz),
            ));
        }
    }

    // Dirt patches: a wider greenish skirt under a darker core, so the edge fades a little.
    let mut skirt = plain.clone();
    skirt.base_color = Color::srgb(0.55, 0.62, 0.32);
    let skirt = materials.add(skirt);
    for (k, (x, z, r)) in [
        (-5.0, 10.0, 1.6), (5.5, 8.0, 1.2), (-8.0, 16.0, 2.2), (9.0, 14.0, 1.8), (-3.0, 24.0, 1.5),
        (7.0, 26.0, 2.0), (-12.0, -3.0, 2.2), (10.0, -4.0, 1.8), (-9.5, 2.5, 2.0), (9.5, -9.0, 2.2),
        (-11.0, -8.0, 2.0), (-2.3, 12.0, 0.9), (1.0, 18.0, 1.0), (-2.4, 28.0, 1.1), (14.0, 6.0, 2.6),
        (-16.0, 8.0, 2.4), (3.0, -14.0, 2.2),
    ]
    .into_iter()
    .enumerate()
    {
        let c = Vec3::new(x, 0.0, z);
        let seed = 100 + k as u32 * 7;
        s.put(finish(patch_mesh(c, r * 1.35, seed, 2.5)), &skirt, Transform::from_translation(c + Vec3::Y * 0.007));
        s.put(finish(patch_mesh(c, r, seed + 1, 2.0)), &m.dirt, Transform::from_translation(c + Vec3::Y * 0.010));
    }

    // Grass tufts, denser in meadow patches and thin on worn ground.
    let mut tufts = Vec::new();
    for (k, tint) in [(0.0, Vec3::new(0.8, 1.2, 0.5)), (1.0, Vec3::new(1.2, 1.2, 0.6)), (2.0, Vec3::new(0.65, 1.0, 0.45))]
        .into_iter()
        .enumerate()
    {
        let mut mat = plain.clone();
        mat.base_color = Color::srgb(tint.1.x, tint.1.y, tint.1.z);
        mat.normal_map_texture = None;
        mat.double_sided = true;
        mat.cull_mode = None;
        mat.perceptual_roughness = 0.8;
        tufts.push((s.meshes.add(clump_mesh(k as u32 + 1)), materials.add(mat)));
    }
    let mut rng = Rng(4242);
    let mut placed = 0;
    let mut tries = 0;
    while placed < 24000 && tries < 400000 {
        tries += 1;
        let (x, z) = (rng.range(-34.0, 34.0), rng.range(-8.0, 36.0));
        if covered(x, z, 0.3) {
            continue;
        }
        let meadow = fbm(x / 6.0, z / 6.0, 77);
        if rng.next() > ((meadow - 0.3) * 2.2).clamp(0.05, 1.0) {
            continue;
        }
        let dry = ((fbm(x / 34.0, z / 34.0, 11) - 0.42) / 0.3).clamp(0.0, 1.0);
        let v = if rng.next() < 0.2 + dry * 0.5 { 1 } else if rng.next() < 0.5 { 0 } else { 2 };
        let (mesh, mat) = &tufts[v];
        let sc = rng.range(0.8, 1.5);
        s.commands.spawn((
            Mesh3d(mesh.clone()),
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(x, 0.0, z)
                .with_rotation(Quat::from_rotation_y(rng.range(0.0, 2.0 * PI)))
                .with_scale(Vec3::new(sc, sc * rng.range(0.8, 1.3), sc)),
        ));
        placed += 1;
    }

    // Wildflowers in small drifts.
    let head = s.meshes.add(finish(Circle::new(0.05).mesh().resolution(7).build()));
    let stem = s.meshes.add(clump_mesh(9));
    let flower_mats: Vec<_> = [
        Color::srgb(0.95, 0.95, 0.9),
        Color::srgb(1.0, 0.85, 0.15),
        Color::srgb(0.75, 0.35, 0.8),
        Color::srgb(0.95, 0.4, 0.4),
    ]
    .into_iter()
    .map(|c| {
        materials.add(StandardMaterial {
            base_color: c,
            perceptual_roughness: 0.6,
            double_sided: true,
            cull_mode: None,
            ..default()
        })
    })
    .collect();
    let mut drifts = 0;
    while drifts < 24 {
        let (cx, cz) = (rng.range(-26.0, 26.0), rng.range(-12.0, 34.0));
        if covered(cx, cz, 1.5) {
            continue;
        }
        drifts += 1;
        let color = (rng.next() * 4.0) as usize % 4;
        for _ in 0..28 {
            let (x, z) = (cx + rng.range(-1.6, 1.6), cz + rng.range(-1.6, 1.6));
            if covered(x, z, 0.3) {
                continue;
            }
            let h = rng.range(0.12, 0.26);
            let tilt = Quat::from_rotation_x(-PI / 2.0 + rng.range(-0.25, 0.25)) * Quat::from_rotation_z(rng.range(0.0, 6.28));
            s.commands.spawn((
                Mesh3d(head.clone()),
                RaytracingMesh3d(head.clone()),
                MeshMaterial3d(flower_mats[color].clone()),
                Transform::from_xyz(x, h, z).with_rotation(tilt),
            ));
            s.commands.spawn((
                Mesh3d(stem.clone()),
                RaytracingMesh3d(stem.clone()),
                MeshMaterial3d(tufts[0].1.clone()),
                Transform::from_xyz(x, 0.0, z).with_scale(Vec3::new(0.3, h * 2.0, 0.3)),
            ));
        }
    }
}

/// A cumulus: a heap of noise-displaced spheres, flat on the bottom. Real geometry, so Solari
/// lights it, shadows from it, and bounces light off it. No alpha needed.
fn cloud_mesh(seed: u32, width: f32) -> Mesh {
    let mut rng = Rng(seed.wrapping_mul(2654435761).wrapping_add(7));
    let mut out: Option<Mesh> = None;
    let lumps = 48;
    for i in 0..lumps {
        let t = i as f32 / lumps as f32;
        // Bigger lumps in the middle, small puffs at the rim; a long, low heap.
        let ax = rng.range(-1.0, 1.0);
        let az = rng.range(-0.45, 0.45);
        let r2 = ax * ax + az * az;
        let size = width * rng.range(0.07, 0.17) * (1.0 - 0.55 * r2.min(1.0));
        let center = Vec3::new(
            ax * width * 0.8,
            (1.0 - r2.min(1.0)) * width * 0.1 * rng.range(0.3, 1.0) + size * 0.3,
            az * width * 0.5,
        );
        let mut m = Sphere::new(1.0).mesh().ico(4).unwrap();
        if let Some(VertexAttributeValues::Float32x3(p)) = m.attribute_mut(Mesh::ATTRIBUTE_POSITION) {
            for v in p.iter_mut() {
                let d = Vec3::from(*v);
                let w = center + d * size;
                let n = fbm(w.x / (width * 0.12) + t * 9.0, w.y / (width * 0.12) + w.z / (width * 0.2), seed + 5);
                let mut q = d * size * (0.78 + 0.5 * n);
                q.y *= 0.8;
                // Flat bottom.
                q.y = q.y.max(-size * 0.35);
                *v = (center + q).to_array();
            }
        }
        match &mut out {
            None => out = Some(m),
            Some(o) => o.merge(&m).unwrap(),
        }
    }
    let mut m = out.unwrap();
    m.compute_smooth_normals();
    finish(m)
}

fn clouds(s: &mut Scene, materials: &mut Assets<StandardMaterial>) {
    let mat = materials.add(StandardMaterial {
        base_color: Color::srgb(0.9, 0.84, 0.78),
        perceptual_roughness: 1.0,
        reflectance: 0.1,
        ..default()
    });
    // (azimuth degrees measured from +x toward +z, distance m, height m, width m).
    // The sun is at azimuth 33. Keep every cloud well away from it: a cloud on the sun line
    // shades the whole yard.
    for (k, (az, dist, h, w)) in [
        (-100.0_f32, 4200.0_f32, 900.0_f32, 520.0_f32),
        (-78.0, 5200.0, 1300.0, 700.0),
        (-122.0, 4800.0, 1000.0, 600.0),
        (-62.0, 3800.0, 650.0, 380.0),
        (-148.0, 5600.0, 1500.0, 800.0),
        (-30.0, 5400.0, 1200.0, 640.0),
        (-170.0, 4600.0, 1000.0, 560.0),
        (110.0, 4800.0, 1300.0, 700.0),
        (5.0, 6000.0, 1400.0, 700.0),
        (-108.0, 7500.0, 1800.0, 1000.0),
    ]
    .into_iter()
    .enumerate()
    {
        let a = az.to_radians();
        // 1.7 times farther and bigger: same size on screen, more air in front.
        let (dist, h, w) = (dist * 1.7, h * 1.7, w * 1.7);
        // Raster only (no RaytracingMesh3d): Solari still lights these pixels from the sky and
        // sun, but the cloud does not shadow itself or the ground, so no speckle.
        let mesh = s.meshes.add(cloud_mesh(k as u32 + 3, w));
        s.commands.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(a.cos() * dist, h, a.sin() * dist).with_rotation(Quat::from_rotation_y(k as f32 * 1.7)),
        ));
    }
}

// ---------------------------------------------------------------------------------------------
// The scene
// ---------------------------------------------------------------------------------------------

const WALL_TOP: f32 = 3.2;
const T: f32 = 0.3; // wall thickness

fn setup_scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    asset_server: Res<AssetServer>,
) {
    let tex = |n: &str| load_pbr(&asset_server, n);
    let m = Mats {
        plaster: textured(&mut materials, &tex("plaster"), Color::srgb(1.0, 0.93, 0.82), 1.0),
        floor: textured(&mut materials, &tex("floor"), Color::srgb(0.95, 0.80, 0.62), 1.0),
        grass: textured(&mut materials, &tex("grass"), Color::srgb(0.75, 1.0, 0.6), 1.0),
        paving: textured(&mut materials, &tex("paving"), Color::srgb(1.0, 0.95, 0.88), 1.0),
        rock: textured(&mut materials, &tex("rock"), Color::srgb(0.95, 0.92, 0.85), 1.0),
        roof: textured(&mut materials, &tex("roof"), Color::srgb(1.4, 1.3, 1.25), 1.0),
        wood: textured(&mut materials, &tex("wood"), Color::srgb(0.9, 0.68, 0.45), 1.0),
        dark_wood: textured(&mut materials, &tex("wood"), Color::srgb(0.38, 0.24, 0.14), 1.0),
        rust: textured(&mut materials, &tex("brass"), Color::WHITE, 1.0),
        dirt: textured(&mut materials, &tex("dirt"), Color::srgb(0.9, 0.85, 0.75), 1.0),
        fabric: textured(&mut materials, &tex("fabric"), Color::srgb(0.9, 0.55, 0.45), 1.0),
        cypress: textured(&mut materials, &tex("grass"), Color::srgb(0.3, 0.42, 0.18), 1.0),
        leaf: textured(&mut materials, &tex("grass"), Color::srgb(0.62, 0.75, 0.3), 1.0),
        hill: textured(&mut materials, &tex("grass"), Color::srgb(0.5, 0.55, 0.3), 1.0),
        white: materials.add(StandardMaterial {
            base_color: Color::srgb(0.9, 0.88, 0.84),
            perceptual_roughness: 0.35,
            ..default()
        }),
    };
    let mut s = Scene {
        commands: &mut commands,
        meshes: &mut meshes,
    };

    // ---- Sun, sky ----
    let sun_dir = SUN_DIR.normalize();
    s.commands.spawn((
        DirectionalLight {
            // The atmosphere tints the sun for the sky and fog; Solari needs the tint by hand.
            // White: the atmosphere colors the sky from this light, and tints the sun for raster
            // shading itself. Solari gets the transmitted sun color through SolariSunTint.
            color: Color::WHITE,
            illuminance: lux::RAW_SUNLIGHT * knob("SUN", 1.0),
            shadow_maps_enabled: true,
            ..default()
        },
        SolariSunTint({
            let t = sun_transmittance(sun_dir.y.asin());
            println!("sun transmittance rgb: {t:?}");
            let k = knob("TINT", 1.0);
            LinearRgba::rgb(t.x.powf(k), t.y.powf(k), t.z.powf(k))
        }),
        Transform::from_translation(sun_dir * 100.0).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder {
            num_cascades: 3,
            first_cascade_far_bound: 6.0,
            maximum_distance: 60.0,
            ..default()
        }
        .build(),
        VolumetricLight,
        SunDisk::EARTH,
    ));

    // Light haze over the whole yard. Shafts need a shadow-casting sun with VolumetricLight.
    s.commands.spawn((
        FogVolume {
            fog_color: Color::srgb(1.0, 0.85, 0.65),
            density_factor: knob("FOG", 0.008),
            scattering: 0.6,
            absorption: 0.05,
            scattering_asymmetry: 0.55,
            ..default()
        },
        Transform::from_translation(Vec3::new(0.0, 4.0, 0.0)).with_scale(Vec3::new(60.0, 10.0, 60.0)),
    ));
    // Dust in the house: this is what makes the sun beams through the openings visible.
    s.commands.spawn((
        FogVolume {
            fog_color: Color::srgb(1.0, 0.92, 0.8),
            density_factor: knob("DUST", 0.06),
            scattering: 0.8,
            absorption: 0.02,
            scattering_asymmetry: 0.7,
            ..default()
        },
        Transform::from_translation(Vec3::new(0.0, 1.6, -3.0)).with_scale(Vec3::new(8.0, 3.2, 6.0)),
    ));

    // ---- Ground ----
    let size = 8000.0;
    s.block(
        Vec3::new(-size, -0.6, -size),
        Vec3::new(size, 0.0, size),
        &m.grass,
        2.5,
    );
    // Dirt path from the yard edge to the terrace.
    s.block(Vec3::new(-2.0, -0.02, 4.0), Vec3::new(0.6, 0.012, 40.0), &m.dirt, 2.0);
    // Terrace slab in front of the house.
    s.block(Vec3::new(-8.5, -0.3, 0.15), Vec3::new(8.5, 0.02, 6.0), &m.paving, 1.6);
    let plain = materials.get(&m.grass).unwrap().clone();
    if knob("DRESS", 1.0) > 0.5 {
        ground_dressing(&mut s, &mut materials, &m, &plain);
    }

    // ---- House shell ----
    let (x0, x1) = (-4.15, 4.15);
    let (z0, z1) = (-6.15, 0.15);
    let wall = &m.plaster;
    let ptile = 2.0;
    // Interior floor (boards run along x).
    s.block(
        Vec3::new(x0 + T, -0.3, z0 + T),
        Vec3::new(x1 - T, 0.03, z1 - T),
        &m.floor,
        1.8,
    );
    // Back wall.
    s.block(Vec3::new(x0, 0.0, z0), Vec3::new(x1, WALL_TOP, z0 + T), wall, ptile);
    // Left wall.
    s.block(Vec3::new(x0, 0.0, z0), Vec3::new(x0 + T, WALL_TOP, z1), wall, ptile);
    // Right wall with a big opening (z -4.7..-1.5, up to 2.55) for the low sun.
    s.block(Vec3::new(x1 - T, 0.0, z0), Vec3::new(x1, WALL_TOP, -4.7), wall, ptile);
    s.block(Vec3::new(x1 - T, 0.0, -1.5), Vec3::new(x1, WALL_TOP, z1), wall, ptile);
    s.block(Vec3::new(x1 - T, 2.55, -4.7), Vec3::new(x1, WALL_TOP, -1.5), wall, ptile);
    // Front wall: door x -1.2..1.2 (h 2.5), windows x -3.4..-1.9 and 1.9..3.4 (y 0.9..2.4).
    let fz0 = z1 - T;
    s.block(Vec3::new(x0, 0.0, fz0), Vec3::new(-3.4, WALL_TOP, z1), wall, ptile);
    s.block(Vec3::new(-1.9, 0.0, fz0), Vec3::new(-1.2, WALL_TOP, z1), wall, ptile);
    s.block(Vec3::new(1.2, 0.0, fz0), Vec3::new(1.9, WALL_TOP, z1), wall, ptile);
    s.block(Vec3::new(3.4, 0.0, fz0), Vec3::new(x1, WALL_TOP, z1), wall, ptile);
    s.block(Vec3::new(-1.2, 2.5, fz0), Vec3::new(1.2, WALL_TOP, z1), wall, ptile);
    for (xa, xb) in [(-3.4, -1.9), (1.9, 3.4)] {
        s.block(Vec3::new(xa, 0.0, fz0), Vec3::new(xb, 0.9, z1), wall, ptile);
        s.block(Vec3::new(xa, 2.4, fz0), Vec3::new(xb, WALL_TOP, z1), wall, ptile);
        // Window frame and cross mullions.
        let c = (xa + xb) * 0.5;
        let fm = &m.dark_wood;
        s.block(Vec3::new(xa, 0.9, z1 - 0.1), Vec3::new(xa + 0.07, 2.4, z1 - 0.02), fm, 1.0);
        s.block(Vec3::new(xb - 0.07, 0.9, z1 - 0.1), Vec3::new(xb, 2.4, z1 - 0.02), fm, 1.0);
        s.block(Vec3::new(xa, 0.9, z1 - 0.1), Vec3::new(xb, 0.97, z1 - 0.02), fm, 1.0);
        s.block(Vec3::new(xa, 2.33, z1 - 0.1), Vec3::new(xb, 2.4, z1 - 0.02), fm, 1.0);
        s.block(Vec3::new(c - 0.025, 0.9, z1 - 0.1), Vec3::new(c + 0.025, 2.4, z1 - 0.02), fm, 1.0);
        s.block(Vec3::new(xa, 1.62, z1 - 0.1), Vec3::new(xb, 1.68, z1 - 0.02), fm, 1.0);
        // Stone sill.
        s.block(Vec3::new(xa - 0.08, 0.84, z1 - 0.05), Vec3::new(xb + 0.08, 0.9, z1 + 0.14), &m.rock, 1.2);
    }
    // Door frame (open double doors are swung out of the way: just the frame).
    let fm = &m.dark_wood;
    s.block(Vec3::new(-1.2, 0.0, z1 - 0.1), Vec3::new(-1.13, 2.5, z1 - 0.02), fm, 1.0);
    s.block(Vec3::new(1.13, 0.0, z1 - 0.1), Vec3::new(1.2, 2.5, z1 - 0.02), fm, 1.0);
    s.block(Vec3::new(-1.2, 2.43, z1 - 0.1), Vec3::new(1.2, 2.5, z1 - 0.02), fm, 1.0);
    // Right side opening frame.
    s.block(Vec3::new(x1 - 0.12, 0.0, -4.7), Vec3::new(x1 - 0.02, 2.55, -4.64), fm, 1.0);
    s.block(Vec3::new(x1 - 0.12, 0.0, -1.56), Vec3::new(x1 - 0.02, 2.55, -1.5), fm, 1.0);
    s.block(Vec3::new(x1 - 0.12, 2.49, -4.7), Vec3::new(x1 - 0.02, 2.55, -1.5), fm, 1.0);
    s.block(Vec3::new(x1 - 0.12, 0.0, -3.13), Vec3::new(x1 - 0.02, 2.55, -3.07), fm, 1.0);
    // Ceiling.
    s.block(Vec3::new(x0, WALL_TOP, z0), Vec3::new(x1, WALL_TOP + 0.15, z1), wall, ptile);

    // ---- Roof: two slopes, gables ----
    let a = 22f32.to_radians();
    let slab_len = 4.5 / a.cos();
    let slab = |tile: f32| box_mesh(Vec3::new(9.8, 0.14, slab_len), Vec3::ZERO, tile);
    // Slab centerline: touches the wall top at the outer wall plane.
    let y_at = |z_front: f32| WALL_TOP + 0.075 + (z1 - z_front) * a.tan();
    let mid_front = -1.0;
    s.put(
        slab(1.5),
        &m.roof,
        Transform::from_translation(Vec3::new(0.0, y_at(mid_front), mid_front))
            .with_rotation(Quat::from_rotation_x(a)),
    );
    // Back slope mirrors across z = -3.
    let mid_back = -5.0;
    s.put(
        slab(1.5),
        &m.roof,
        Transform::from_translation(Vec3::new(0.0, y_at(mid_front), mid_back))
            .with_rotation(Quat::from_rotation_x(-a)),
    );
    // Ridge cap.
    let ridge_y = y_at(mid_front) + (2.25 * a.sin()) + 0.06;
    s.block(
        Vec3::new(-4.9, ridge_y - 0.06, -3.15),
        Vec3::new(4.9, ridge_y + 0.06, -2.85),
        &m.roof,
        1.5,
    );
    // Gable ends.
    let gable_h = (z1 - -3.0) * a.tan() + 0.03;
    for x in [x0 + T * 0.5, x1 - T * 0.5] {
        let tri = Extrusion::new(
            Triangle2d::new(
                Vec2::new(-3.15, 0.0),
                Vec2::new(3.15, 0.0),
                Vec2::new(0.0, gable_h),
            ),
            T * 0.5,
        );
        let mesh = finish(Mesh::from(tri));
        s.put(
            mesh,
            &m.plaster,
            Transform::from_translation(Vec3::new(x, WALL_TOP, -3.0))
                .with_rotation(Quat::from_rotation_y(PI * 0.5)),
        );
    }

    // ---- Interior ----
    // Rug.
    s.block(Vec3::new(-2.6, 0.03, -4.4), Vec3::new(0.2, 0.05, -1.9), &m.fabric, 1.2);
    // Dining table and chairs.
    let (tx, tz) = (-1.2, -3.15);
    s.block(Vec3::new(tx - 0.9, 0.72, tz - 0.45), Vec3::new(tx + 0.9, 0.77, tz + 0.45), &m.wood, 1.0);
    for (dx, dz) in [(-0.82, -0.37), (0.82, -0.37), (-0.82, 0.37), (0.82, 0.37)] {
        s.block(
            Vec3::new(tx + dx - 0.035, 0.03, tz + dz - 0.035),
            Vec3::new(tx + dx + 0.035, 0.72, tz + dz + 0.035),
            &m.wood,
            1.0,
        );
    }
    for (dx, dz, face) in [(-0.4, 0.75, 1.0), (0.4, 0.75, 1.0), (-0.4, -0.75, -1.0), (0.4, -0.75, -1.0)] {
        let (cx, cz) = (tx + dx, tz + dz);
        s.block(Vec3::new(cx - 0.21, 0.43, cz - 0.21), Vec3::new(cx + 0.21, 0.47, cz + 0.21), &m.dark_wood, 1.0);
        for (lx, lz) in [(-0.19, -0.19), (0.19, -0.19), (-0.19, 0.19), (0.19, 0.19)] {
            s.block(
                Vec3::new(cx + lx - 0.02, 0.03, cz + lz - 0.02),
                Vec3::new(cx + lx + 0.02, 0.43, cz + lz + 0.02),
                &m.dark_wood,
                1.0,
            );
        }
        let bz = cz + face * 0.19;
        s.block(Vec3::new(cx - 0.21, 0.47, bz - 0.02), Vec3::new(cx + 0.21, 0.95, bz + 0.02), &m.dark_wood, 1.0);
    }
    // Sideboard against the back wall, with a warm lamp.
    s.block(Vec3::new(0.8, 0.0, z0 + T), Vec3::new(3.4, 0.85, z0 + T + 0.5), &m.dark_wood, 1.0);
    s.sphere(Vec3::new(1.4, 1.0, z0 + T + 0.25), 0.11, &m.white);
    let lamp = materials.add(StandardMaterial {
        base_color: Color::BLACK,
        emissive: LinearRgba::new(1.0, 0.55, 0.22, 1.0) * 12_000.0,
        ..default()
    });
    let mut s = Scene {
        commands: &mut commands,
        meshes: &mut meshes,
    };
    s.sphere(Vec3::new(2.6, 1.02, z0 + T + 0.25), 0.1, &lamp);
    // Fruit bowl on the table.
    s.sphere(Vec3::new(tx, 0.89, tz), 0.12, &m.rust);

    // ---- Terrace: pergola, table, rocks, material spheres ----
    let (px0, px1, pz0, pz1) = (-8.0, -3.6, 1.0, 5.4);
    for (x, z) in [(px0, pz0), (px1, pz0), (px0, pz1), (px1, pz1)] {
        s.block(Vec3::new(x - 0.1, 0.0, z - 0.1), Vec3::new(x + 0.1, 2.7, z + 0.1), &m.dark_wood, 1.0);
    }
    for z in [pz0, pz1] {
        s.block(Vec3::new(px0 - 0.4, 2.7, z - 0.1), Vec3::new(px1 + 0.4, 2.9, z + 0.1), &m.dark_wood, 1.0);
    }
    let mut x = px0 - 0.3;
    while x < px1 + 0.35 {
        s.block(Vec3::new(x - 0.04, 2.9, pz0 - 0.4), Vec3::new(x + 0.04, 2.98, pz1 + 0.4), &m.dark_wood, 1.0);
        x += 0.28;
    }
    // Outdoor table with the material spheres.
    s.block(Vec3::new(2.4, 0.72, 1.6), Vec3::new(4.8, 0.78, 3.4), &m.wood, 1.0);
    s.block(Vec3::new(2.5, 0.0, 1.7), Vec3::new(2.6, 0.72, 1.8), &m.dark_wood, 1.0);
    s.block(Vec3::new(4.6, 0.0, 1.7), Vec3::new(4.7, 0.72, 1.8), &m.dark_wood, 1.0);
    s.block(Vec3::new(2.5, 0.0, 3.2), Vec3::new(2.6, 0.72, 3.3), &m.dark_wood, 1.0);
    s.block(Vec3::new(4.6, 0.0, 3.2), Vec3::new(4.7, 0.72, 3.3), &m.dark_wood, 1.0);
    let metal = |materials: &mut Assets<StandardMaterial>, c: Color, r: f32, mtl: f32| {
        materials.add(StandardMaterial {
            base_color: c,
            metallic: mtl,
            perceptual_roughness: r,
            ..default()
        })
    };
    let chrome = metal(&mut materials, Color::srgb(0.95, 0.95, 0.96), 0.04, 1.0);
    let gold = metal(&mut materials, Color::srgb(1.0, 0.78, 0.34), 0.22, 1.0);
    let copper = metal(&mut materials, Color::srgb(0.95, 0.52, 0.38), 0.38, 1.0);
    let ceramic = metal(&mut materials, Color::srgb(0.75, 0.08, 0.06), 0.08, 0.0);
    let matte = metal(&mut materials, Color::srgb(0.75, 0.75, 0.72), 0.9, 0.0);
    let mut s = Scene {
        commands: &mut commands,
        meshes: &mut meshes,
    };
    let row = [&chrome, &gold, &copper, &ceramic, &matte, &m.rock];
    for (i, mat) in row.iter().enumerate() {
        let fx = 2.75 + i as f32 * 0.4;
        s.sphere(Vec3::new(fx, 0.78 + 0.16, 2.5), 0.16, mat);
    }
    s.sphere(Vec3::new(3.6, 0.78 + 0.12, 3.0), 0.12, &m.rust);

    // Rocks along the path (flattened spheres).
    for (i, (rx, rz, r)) in [
        (-3.6, 9.0, 0.5),
        (2.6, 10.5, 0.38),
        (-4.5, 14.0, 0.65),
        (3.6, 17.0, 0.5),
        (6.5, 7.5, 0.45),
        (7.6, 3.8, 0.38),
        (-11.0, 3.0, 0.8),
    ]
    .into_iter()
    .enumerate()
    {
        s.blob(
            Vec3::new(rx, r * 0.3, rz),
            Vec3::new(r * 1.3, r * 0.75, r),
            i as f32 * 1.3,
            &m.rock,
            2.0,
        );
    }

    // ---- Landscape: cypresses, olive trees, hedges, hills ----
    for (x, z, h) in [
        (-22.0, -12.0, 10.0),
        (20.0, -14.0, 9.5),
        (-3.0, 26.0, 7.0),
        (3.8, 27.0, 7.5),
        (-30.0, 20.0, 9.0),
    ] {
        s.cypress(Vec3::new(x, 0.0, z), h, &m.cypress);
    }
    // Poly Haven trees (CC0): real leaf geometry, 1 to 2 million triangles each.
    let ph = |name: &str, p: Vec3, scale: f32, yaw: f32| {
        (
            WorldAssetRoot(asset_server.load(
                GltfAssetLabel::Scene(0).from_asset(format!("ocak_showcase/models/{name}/{name}_1k.gltf")),
            )),
            Transform::from_translation(p)
                .with_scale(Vec3::splat(scale))
                .with_rotation(Quat::from_rotation_y(yaw)),
        )
    };
    // The sun comes from +x +z. A tall tree must keep its shadow line off the house: stay at
    // least 8 m from the line through the house along (0.83, 0.54).
    for (name, x, z, sc, yaw) in [
        ("island_tree_02", -9.5, 2.5, 1.5, 1.9),
        ("tree_small_02", -11.0, -8.0, 1.3, 0.7),
        ("island_tree_01", 9.5, -9.0, 1.5, 4.0),
        ("island_tree_02", -3.0, -12.0, 1.4, 3.1),
        ("island_tree_01", 2.0, -15.0, 1.3, 5.0),
        ("island_tree_02", -16.0, -9.0, 1.6, 2.7),
        ("island_tree_01", -10.0, 20.0, 1.4, 5.1),
    ] {
        s.commands.spawn(ph(name, Vec3::new(x, 0.0, z), sc, yaw)).observe(raytrace_gltf);
    }
    // Far trees toward the sun: silhouettes in view 06. Far enough that their shadows miss the house.
    // The sun sits at azimuth 33 degrees from +x. Keep them 9+ degrees off that line, or they
    // block the sun for the whole yard.
    s.cypress(Vec3::new(74.0, 0.0, 28.0), 13.0, &m.cypress);
    s.cypress(Vec3::new(62.0, 0.0, 22.0), 11.0, &m.cypress);
    s.tree(Vec3::new(56.0, 0.0, 52.0), 2.4, &m.dark_wood, &m.leaf, 1.0);
    s.tree(Vec3::new(84.0, 0.0, 84.0), 3.0, &m.dark_wood, &m.leaf, 3.0);
    // Hills on the horizon.
    // They sit about 5 times farther than a plain scene would put them (and are 5 times bigger,
    // so they look the same size). That is what lets the atmosphere's aerial perspective haze them.
    let far = knob("FAR", 5.0);
    for (x, z, sx, sy, sz) in [
        (-420.0, -520.0, 420.0, 70.0, 160.0),
        (180.0, -600.0, 520.0, 110.0, 200.0),
        (650.0, -300.0, 260.0, 60.0, 260.0),
        (-650.0, 100.0, 220.0, 50.0, 300.0),
        (-120.0, 700.0, 500.0, 40.0, 150.0),
    ] {
        s.blob(
            Vec3::new(x, -sy * 0.35, z) * far,
            Vec3::new(sx, sy, sz) * far,
            0.0,
            &m.hill,
            40.0 * far,
        );
    }
    // Off by default: the geometry clouds still read as toy puffs. SHOWCASE_CLOUDS=1 to see them.
    if knob("CLOUDS", 0.0) > 0.5 {
        clouds(&mut s, &mut materials);
    }
    // CC0 glTF props from the Khronos sample assets (see ocak/showcase_assets.py).
    let model = |name: &str| {
        WorldAssetRoot(
            asset_server.load(
                GltfAssetLabel::Scene(0).from_asset(format!("ocak_showcase/models/{name}/{name}.gltf")),
            ),
        )
    };
    s.commands
        .spawn((
            model("FlightHelmet"),
            Transform::from_translation(Vec3::new(tx - 0.3, 0.77, tz))
                .with_scale(Vec3::splat(0.55))
                .with_rotation(Quat::from_rotation_y(0.9)),
        ))
        .observe(raytrace_gltf);
    s.commands
        .spawn((
            model("Lantern"),
            Transform::from_translation(Vec3::new(3.9, 0.78, 3.0)).with_scale(Vec3::splat(0.03)),
        ))
        .observe(raytrace_gltf);
    s.commands
        .spawn((
            model("WaterBottle"),
            Transform::from_translation(Vec3::new(tx + 0.5, 0.77 + 0.15, tz + 0.1))
                .with_scale(Vec3::splat(0.9)),
        ))
        .observe(raytrace_gltf);
    s.commands
        .spawn((
            model("AntiqueCamera"),
            Transform::from_translation(Vec3::new(2.0, 0.85, z0 + T + 0.25))
                .with_scale(Vec3::splat(0.04))
                .with_rotation(Quat::from_rotation_y(-0.5)),
        ))
        .observe(raytrace_gltf);
    // A low dry-stone wall at the yard edge.
    s.block(Vec3::new(-14.0, 0.0, -0.2), Vec3::new(-8.8, 0.9, 0.2), &m.rock, 1.4);
    s.block(Vec3::new(8.8, 0.0, 0.0), Vec3::new(15.0, 0.8, 0.4), &m.rock, 1.4);
}

/// Makes every mesh of a loaded glTF scene Solari-ready: UVs, tangents, 32-bit indices, opaque.
fn raytrace_gltf(
    ready: On<WorldInstanceReady>,
    children: Query<&Children>,
    query: Query<(&Mesh3d, &MeshMaterial3d<StandardMaterial>)>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut commands: Commands,
) {
    for e in children.iter_descendants(ready.entity) {
        let Ok((Mesh3d(mesh_handle), MeshMaterial3d(mat_handle))) = query.get(e) else {
            continue;
        };
        commands.entity(e).insert(RaytracingMesh3d(mesh_handle.clone()));
        let mut mesh = meshes.get_mut(mesh_handle).unwrap();
        if !mesh.contains_attribute(Mesh::ATTRIBUTE_UV_0) {
            let n = mesh.count_vertices();
            mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0, 0.0]; n]);
            mesh.insert_attribute(Mesh::ATTRIBUTE_TANGENT, vec![[0.0, 0.0, 0.0, 0.0]; n]);
        }
        if !mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
            mesh.generate_tangents().unwrap();
        }
        if mesh.contains_attribute(Mesh::ATTRIBUTE_UV_1) {
            mesh.remove_attribute(Mesh::ATTRIBUTE_UV_1);
        }
        if let Some(Indices::U16(i)) = mesh.indices() {
            let v: Vec<u32> = i.iter().map(|&x| x as u32).collect();
            mesh.insert_indices(Indices::U32(v));
        }
        if let Some(mut mat) = materials.get_mut(mat_handle) {
            mat.alpha_mode = AlphaMode::Opaque;
            mat.specular_transmission = 0.0;
        }
    }
}

fn setup_camera(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut mediums: ResMut<Assets<ScatteringMedium>>,
    args: Res<Args>,
) {
    let medium = mediums.add(ScatteringMedium::earth(256, 256));
    commands.spawn(Atmosphere::earth(medium));

    let offscreen = args.bench || args.shoot.is_some();
    let first = &VIEWS[args.views.first().copied().unwrap_or(0)];

    let mut cam = commands.spawn((
        Camera3d::default(),
        Camera {
            clear_color: ClearColorConfig::Custom(Color::BLACK),
            ..default()
        },
        Projection::Perspective(PerspectiveProjection {
            fov: first.fov_deg.to_radians(),
            near: 0.05,
            ..default()
        }),
        Transform::from_translation(first.eye).looking_at(first.target, Vec3::Y),
        Exposure { ev100: first.ev100 },
        Tonemapping::AgX,
        Bloom {
            intensity: 0.06,
            ..Bloom::NATURAL
        },
        // Solari: these three are required.
        SolariLighting {
            denoise: knob("SHOWCASE_DENOISE", 1.0) > 0.5,
            restir: knob("SHOWCASE_RESTIR", 0.0) > 0.5,
            ..default()
        },
        CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        Msaa::Off,
        TemporalAntiAliasing::default(),
        // Sky: atmosphere drives both the visible sky and the ambient light Solari samples.
        AtmosphereSettings {
            // 32 slices over this range. The default 32 km gives hills at 1 km no haze at all.
            aerial_view_lut_max_distance: knob("AERIAL", 24000.0),
            // Volumetric sky clouds (ocak-clouds). They live in the sky-view LUT, so the sky,
            // the sun glow and the ambient light Solari samples all see them.
            // SHOWCASE_SKYCLOUDS=0 turns them off.
            clouds: (knob("SKYCLOUDS", 1.0) > 0.5).then(|| CloudLayer {
                coverage: knob("CLOUD_COVER", 0.4),
                cloud_type: 0.7,
                seed: 57,
                ..default()
            }),
            ..default()
        },
        AtmosphereEnvironmentMapLight::default(),
        VolumetricFog {
            ambient_intensity: 0.0,
            step_count: 64,
            jitter: 0.5,
            ..default()
        },
    ));

    if offscreen {
        let mut img = Image::new_target_texture(
            args.size.x,
            args.size.y,
            TextureFormat::Rgba8UnormSrgb,
            None,
        );
        img.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let handle = images.add(img);
        cam.insert(RenderTarget::Image(handle.clone().into()));
        cam.commands().insert_resource(Target(handle));
    } else {
        cam.insert(FreeCamera::default());
    }
}

#[derive(Resource)]
struct Target(Handle<Image>);

// ---------------------------------------------------------------------------------------------
// Driving: shoot and bench
// ---------------------------------------------------------------------------------------------

fn apply_view(
    v: &ViewDef,
    cam: &mut (Mut<Transform>, Mut<Exposure>, Mut<Projection>),
) {
    *cam.0 = Transform::from_translation(v.eye).looking_at(v.target, Vec3::Y);
    cam.1.ev100 = v.ev100 + knob("EV", 0.0);
    if let Projection::Perspective(p) = &mut *cam.2 {
        p.fov = v.fov_deg.to_radians();
    }
}

#[derive(Default)]
struct DriveState {
    idx: usize,
    frame: u32,
    waiting_shot: bool,
    times_ms: Vec<f64>,
    per_view: Vec<(String, f64)>,
    view_acc: Vec<f64>,
    started: bool,
    /// Set once the bench window is over and `--shoot` runs the views again.
    bench_done: bool,
}

fn drive_views(
    mut st: Local<DriveState>,
    args: Res<Args>,
    target: Option<Res<Target>>,
    shot_done: Option<Res<ShotDone>>,
    time: Res<Time<Real>>,
    diagnostics: Res<DiagnosticsStore>,
    cam: Single<(&mut Transform, &mut Exposure, &mut Projection), With<Camera3d>>,
    pending: Query<(), (With<WorldAssetRoot>, Without<Children>)>,
    mut commands: Commands,
) {
    let Some(target) = target else { return };
    let mut cam = cam.into_inner();
    let mut cam = (cam.0, cam.1, cam.2);
    if !st.started {
        st.started = true;
        apply_view(&VIEWS[args.views[0]], &mut cam);
    }
    if st.waiting_shot {
        if shot_done.is_none() {
            return;
        }
        commands.remove_resource::<ShotDone>();
        st.waiting_shot = false;
        st.frame = 0;
        st.idx += 1;
        if st.idx >= args.views.len() {
            commands.write_message(AppExit::Success);
            return;
        }
        apply_view(&VIEWS[args.views[st.idx]], &mut cam);
        return;
    }
    // Big glTF trees load slowly. Do not start counting warm-up until all of them are in.
    if !pending.is_empty() {
        st.frame = 0;
        return;
    }
    let warm = if st.idx == 0 && !st.bench_done {
        args.first_warmup
    } else {
        args.warmup
    };
    st.frame += 1;

    if args.bench && !st.bench_done {
        if st.frame > warm {
            st.view_acc.push(time.delta_secs_f64() * 1000.0);
        }
        if st.frame >= warm + args.measure {
            let avg = st.view_acc.iter().sum::<f64>() / st.view_acc.len().max(1) as f64;
            let name = VIEWS[args.views[st.idx]].name.to_string();
            println!("view {name}: {avg:.2} ms");
            let acc = std::mem::take(&mut st.view_acc);
            st.times_ms.extend(acc);
            st.per_view.push((name, avg));
            st.frame = 0;
            st.idx += 1;
            if st.idx >= args.views.len() {
                let avg = st.times_ms.iter().sum::<f64>() / st.times_ms.len() as f64;
                println!("frame time average: {avg:.2} ms");
                for p in [
                    "render/gpu_frame/elapsed_gpu",
                    "render/solari_lighting/presample_light_tiles/elapsed_gpu",
                    "render/solari_lighting/world_cache/elapsed_gpu",
                    "render/solari_lighting/lighting/elapsed_gpu",
                ] {
                    if let Some(v) = diagnostics
                        .get(&DiagnosticPath::new(p))
                        .and_then(|d| d.smoothed())
                    {
                        println!("gpu {p}: {v:.2} ms");
                    }
                }
                if args.shoot.is_some() {
                    // Bench and shoot together: shoot after the bench window.
                    st.bench_done = true;
                    st.idx = 0;
                } else {
                    commands.write_message(AppExit::Success);
                    return;
                }
            }
            apply_view(&VIEWS[args.views[st.idx]], &mut cam);
        }
    } else if let Some(dir) = &args.shoot {
        if st.frame == warm {
            std::fs::create_dir_all(dir).ok();
            let path = dir.join(format!("{}.png", VIEWS[args.views[st.idx]].name));
            st.waiting_shot = true;
            commands
                .spawn(Screenshot::image(target.0.clone()))
                .observe(save_to_disk(path))
                .observe(|_: On<ScreenshotCaptured>, mut commands: Commands| {
                    commands.insert_resource(ShotDone);
                });
        }
    }
}

#[derive(Resource)]
struct ShotDone;

fn jump_to_view(
    keys: Res<ButtonInput<KeyCode>>,
    cam: Single<(&mut Transform, &mut Exposure, &mut Projection), With<Camera3d>>,
) {
    let mut cam = cam.into_inner();
    let mut cam = (cam.0, cam.1, cam.2);
    let codes = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
    ];
    for (i, k) in codes.iter().enumerate() {
        if keys.just_pressed(*k) {
            apply_view(&VIEWS[i], &mut cam);
        }
    }
}
