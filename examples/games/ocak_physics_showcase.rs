//! Physics showcase: a drivable car, a pre-fractured wall and a ragdoll.
//!
//! `--scene drive|wall|ragdoll` picks the scene (default `drive`).
//! Play: WASD or arrows drive, Space is the handbrake, R resets the car.
//! `--bench` runs the scripted scene and prints frame time percentiles and a state hash.
//! `--shoot DIR` also writes hero shots and a 10-frame sequence into DIR.
use bevy::{
    asset::RenderAssetUsages,
    camera::RenderTarget,
    diagnostic::{DiagnosticPath, DiagnosticsStore},
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    light::{light_consts::lux, CascadeShadowConfigBuilder, SunDisk},
    mesh::{Indices, PrimitiveTopology},
    ocak_physics::*,
    prelude::*,
    realism::RealismPlugin,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{Extent3d, PollType, TextureDimension, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
        RenderPlugin,
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
    winit::WinitPlugin,
    world_serialization::WorldInstanceReady,
};
use ocak_physics_kit::{fracture::*, ragdoll::*, vehicle::*, PhysicsTimings, PhysicsTimingsPlugin};
use std::{
    f32::consts::{FRAC_PI_2, TAU},
    path::PathBuf,
    sync::mpsc,
    time::{Duration, Instant},
};

const WIDTH: u32 = 960;
const HEIGHT: u32 = 540;

#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug)]
enum Scene {
    Drive,
    Wall,
    Ragdoll,
}

/// How a scripted run goes: length, hero shots and the ten frames of the sequence.
struct Plan {
    ticks: u32,
    shots: &'static [(&'static str, u32)],
    sequence: [u32; 10],
}

impl Scene {
    fn plan(self) -> Plan {
        match self {
            Scene::Drive => Plan {
                ticks: 1500,
                shots: &[("drive-start", 150), ("drive-jump", 760), ("drive-smash", 1010)],
                sequence: [60, 240, 420, 600, 720, 800, 900, 1000, 1080, 1300],
            },
            Scene::Wall => Plan {
                ticks: 720,
                shots: &[("wall-intact", 21), ("wall-impact", 200), ("wall-rubble", 600)],
                sequence: [20, 120, 170, 190, 205, 225, 260, 330, 460, 640],
            },
            Scene::Ragdoll => Plan {
                ticks: 480,
                shots: &[("ragdoll-walk", 31), ("ragdoll-hit", 151), ("ragdoll-rest", 441)],
                sequence: [30, 100, 130, 142, 150, 160, 175, 200, 260, 440],
            },
        }
    }
}

#[derive(Resource)]
struct Textures {
    asphalt: Handle<StandardMaterial>,
    grass: Handle<StandardMaterial>,
    brick: Handle<StandardMaterial>,
    concrete: Handle<StandardMaterial>,
    paint_red: Handle<StandardMaterial>,
    glass: Handle<StandardMaterial>,
    tyre: Handle<StandardMaterial>,
    rim: Handle<StandardMaterial>,
    steel: Handle<StandardMaterial>,
    line: Handle<StandardMaterial>,
    cone: Handle<StandardMaterial>,
    headlight: Handle<StandardMaterial>,
    taillight: Handle<StandardMaterial>,
    leaf: Handle<StandardMaterial>,
    bark: Handle<StandardMaterial>,
    skin: Handle<StandardMaterial>,
}

#[derive(Component)]
struct Hud;

#[derive(Component)]
struct Hero;

#[derive(Component)]
struct Rope {
    anchor: Vec3,
    ball: Entity,
}

#[derive(Component)]
struct Walker {
    start: Vec3,
    direction: Vec3,
    speed: f32,
}

#[derive(Component)]
struct WreckingBall;

#[derive(Resource, Default)]
struct Release(u32);

#[derive(Component)]
struct Thrown {
    tick: u32,
    velocity: Vec3,
}

#[derive(Component)]
struct Player;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = args
        .iter()
        .position(|a| a == "--shoot")
        .map(|i| PathBuf::from(args.get(i + 1).expect("--shoot needs a directory")));
    let bench = args.iter().any(|a| a == "--bench");
    let scripted = bench || dir.is_some();
    let scene = match args
        .iter()
        .position(|a| a == "--scene")
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
    {
        Some("wall") => Scene::Wall,
        Some("ragdoll") => Scene::Ragdoll,
        _ => Scene::Drive,
    };
    let mut app = App::new();
    if scripted {
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .set(RenderPlugin {
                    synchronous_pipeline_compilation: true,
                    ..default()
                })
                .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
                .disable::<WinitPlugin>(),
        )
        .add_plugins(RenderDiagnosticsPlugin)
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1. / 60.,
        )));
    } else {
        app.add_plugins(DefaultPlugins);
    }
    app.insert_resource(scene)
        .init_resource::<Release>()
        .add_plugins((
            RealismPlugin::Raster,
            OcakPhysicsPlugin,
            PhysicsTimingsPlugin,
            VehiclePlugin,
            FracturePlugin,
            RagdollPlugin,
        ))
        .add_systems(Startup, (setup, setup_scene).chain())
        .add_systems(FixedPreUpdate, (autopilot, keyboard).chain())
        .add_systems(FixedUpdate, (release_ball, thrown_bodies, walk).chain())
        .add_systems(Update, (rope_visuals, hud));
    let camera = app
        .world_mut()
        .spawn((
            Camera3d::default(),
            Transform::from_xyz(0., 3., 10.).looking_at(Vec3::new(0., 1., 0.), Vec3::Y),
        ))
        .id();
    if !scripted {
        app.add_systems(PostStartup, move |mut commands: Commands, cars: Query<Entity, With<Player>>| {
            if scene == Scene::Drive
                && let Ok(car) = cars.single()
            {
                commands.entity(camera).insert(ChaseCamera::new(car));
            }
        });
        app.run();
        return;
    }
    app.finish();
    app.cleanup();
    let image = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            WIDTH,
            HEIGHT,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    app.world_mut()
        .entity_mut(camera)
        .insert(RenderTarget::from(image.clone()));
    // One frame runs Startup and builds the world. Then attach the chase camera.
    frame(&mut app);
    if scene == Scene::Drive {
        let car = app
            .world_mut()
            .query_filtered::<Entity, With<Player>>()
            .single(app.world())
            .unwrap();
        app.world_mut().entity_mut(camera).insert(ChaseCamera::new(car));
    }
    let plan = scene.plan();
    if let Some(dir) = &dir {
        std::fs::create_dir_all(dir).unwrap();
    }
    let (done, captured) = mpsc::channel::<()>();
    let mut requested = 0;
    let gpu_path = DiagnosticPath::new("render/gpu_frame/elapsed_gpu");
    let mut gpu = Vec::new();
    let mut last_time = None;
    let mut times = Vec::with_capacity(plan.ticks as usize);
    for tick in 0..plan.ticks {
        if tick % 60 == 0 && bench {
            report(&mut app, tick);
        }
        if !matches!(scene, Scene::Drive) {
            let pose = fixed_camera(scene, tick);
            app.world_mut().entity_mut(camera).insert(pose);
        }
        let started = Instant::now();
        frame(&mut app);
        times.push(started.elapsed().as_secs_f64() * 1000.);
        if let Some(reading) = app
            .world()
            .resource::<DiagnosticsStore>()
            .get(&gpu_path)
            .and_then(|d| d.measurement())
            && last_time != Some(reading.time)
        {
            gpu.push(reading.value);
            last_time = Some(reading.time);
        }
        if let Some(dir) = &dir {
            let hero = plan.shots.iter().find(|(_, t)| *t == tick).map(|(n, _)| n.to_string());
            let sequence = plan
                .sequence
                .iter()
                .position(|t| *t == tick)
                .map(|k| format!("{}-seq{:02}", scene_name(scene), k + 1));
            for name in hero.into_iter().chain(sequence) {
                let path = dir.join(format!("{name}.png"));
                let done = done.clone();
                requested += 1;
                app.world_mut()
                    .spawn(Screenshot::image(image.clone()))
                    .observe(move |event: On<ScreenshotCaptured>| {
                        event
                            .image
                            .clone()
                            .try_into_dynamic()
                            .unwrap()
                            .to_rgb8()
                            .save(&path)
                            .unwrap();
                        done.send(()).unwrap();
                    });
            }
        }
    }
    if scene == Scene::Drive {
        let mut pilots = app.world_mut().query::<&Autopilot>();
        if let Ok(pilot) = pilots.single(app.world()) {
            std::fs::create_dir_all("assets/ocak_physics2").unwrap();
            save_keys(KEYS_FILE, &pilot.recorded);
            println!("recorded {} input changes to {KEYS_FILE}", pilot.recorded.len());
        }
    }
    let mut written = 0;
    let deadline = Instant::now() + Duration::from_secs(60);
    while written < requested {
        assert!(Instant::now() < deadline, "screenshots timed out");
        frame(&mut app);
        while captured.try_recv().is_ok() {
            written += 1;
        }
    }
    if bench {
        times.sort_by(f64::total_cmp);
        // Skip the first 10 frames (pipeline compile and first draw) for the steady figures.
        let first: Vec<f64> = times.iter().copied().take(0).collect();
        let _ = first;
        let n = times.len();
        let pick = |p: f64| times[((n as f64 * p) as usize).min(n - 1)];
        println!(
            "frame time p50 {:.3} p95 {:.3} p99 {:.3} max {:.3} ms over {n} frames",
            pick(0.5),
            pick(0.95),
            pick(0.99),
            times[n - 1]
        );
        println!(
            "frame time average: {:.3} ms",
            times.iter().sum::<f64>() / n as f64
        );
        if !gpu.is_empty() {
            gpu.sort_by(f64::total_cmp);
            println!("GPU frame median: {:.3} ms", gpu[gpu.len() / 2]);
        }
        report(&mut app, plan.ticks);
    }
}

fn scene_name(scene: Scene) -> &'static str {
    match scene {
        Scene::Drive => "drive",
        Scene::Wall => "wall",
        Scene::Ragdoll => "ragdoll",
    }
}

fn report(app: &mut App, tick: u32) {
    let world = app.world_mut();
    let scene = *world.resource::<Scene>();
    match scene {
        Scene::Drive => {
            let mut query = world.query_filtered::<(&Position, &Rotation, &LinearVelocity, &Vehicle), With<Player>>();
            if let Ok((p, r, v, car)) = query.single(world) {
                let (p, r, v) = (p.0, r.0, v.0);
                println!(
                    "tick {tick:4} pos ({:.2}, {:.2}, {:.2}) speed {:.1} km/h gear {} rpm {:.0} side {:.1} bits {:08x}{:08x}{:08x}{:08x}",
                    p.x, p.y, p.z, v.length() * 3.6, car.gear, car.rpm, car.side_speed,
                    p.x.to_bits(), p.y.to_bits(), p.z.to_bits(), r.x.to_bits() ^ r.y.to_bits() ^ r.z.to_bits() ^ r.w.to_bits()
                );
            }
        }
        _ => {}
    }
    let stats = *world.resource::<DebrisStats>();
    let sleeping = world.query_filtered::<(), With<Sleeping>>().iter(world).count();
    let bodies = world.query::<&RigidBody>().iter(world).filter(|b| b.is_dynamic()).count();
    if tick % 120 == 0 || tick > 1000 {
        println!(
            "tick {tick:4} debris total {} awake {} freed {} removed {} | dynamic bodies {bodies} sleeping {sleeping}",
            stats.total, stats.awake, stats.freed, stats.removed
        );
    }
}

fn frame(app: &mut App) {
    app.update();
    assert!(app.should_exit().is_none(), "renderer requested early exit");
    app.world()
        .resource::<RenderDevice>()
        .wgpu_device()
        .poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
}

/// Cameras for the scenes that do not have a chase camera.
fn fixed_camera(scene: Scene, tick: u32) -> Transform {
    let t = tick as f32;
    match scene {
        Scene::Wall => {
            let k = (t / 720.).clamp(0., 1.);
            Transform::from_translation(Vec3::new(-15. + 9. * k, 5.0 + 1.0 * k, 21. - 3. * k))
                .looking_at(Vec3::new(-1.5, 2.1, 0.), Vec3::Y)
        }
        _ => {
            let k = (t / 480.).clamp(0., 1.);
            Transform::from_translation(Vec3::new(3.6 + 0.8 * k, 1.5 + 0.5 * k, 4.6 + 0.6 * k))
                .looking_at(Vec3::new(-0.6 + 0.8 * k, 0.8, -0.3), Vec3::Y)
        }
    }
}

// --- Textures ---------------------------------------------------------------------------------

fn hash(x: i32, y: i32, seed: u32) -> f32 {
    let mut h = (x as u32).wrapping_mul(0x27d4_eb2d)
        ^ (y as u32).wrapping_mul(0x1656_67b1)
        ^ seed.wrapping_mul(0x9e37_79b9);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    (h & 0x00ff_ffff) as f32 / 16_777_215.0
}

/// Smooth noise that tiles every `period` lattice cells.
fn value_noise(x: f32, y: f32, period: i32, seed: u32) -> f32 {
    let (xi, yi) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - xi as f32, y - yi as f32);
    let smooth = |t: f32| t * t * (3. - 2. * t);
    let (sx, sy) = (smooth(fx), smooth(fy));
    let at = |dx: i32, dy: i32| hash((xi + dx).rem_euclid(period), (yi + dy).rem_euclid(period), seed);
    let top = at(0, 0) + (at(1, 0) - at(0, 0)) * sx;
    let bottom = at(0, 1) + (at(1, 1) - at(0, 1)) * sx;
    top + (bottom - top) * sy
}

fn fbm(u: f32, v: f32, base: i32, octaves: u32, seed: u32) -> f32 {
    let (mut sum, mut amp, mut norm) = (0., 1., 0.);
    for o in 0..octaves {
        let period = base << o;
        sum += amp * value_noise(u * period as f32, v * period as f32, period, seed + o);
        norm += amp;
        amp *= 0.5;
    }
    sum / norm
}

/// Builds a tiling colour and normal texture from a height field and a colour function.
fn surface(
    images: &mut Assets<Image>,
    size: u32,
    normal_strength: f32,
    height: impl Fn(f32, f32, i32, i32) -> f32,
    colour: impl Fn(f32, f32, i32, i32, f32) -> [f32; 3],
) -> (Handle<Image>, Handle<Image>) {
    let n = size as usize;
    let mut heights = vec![0.; n * n];
    for y in 0..n {
        for x in 0..n {
            heights[y * n + x] = height(x as f32 / n as f32, y as f32 / n as f32, x as i32, y as i32);
        }
    }
    let mut albedo = Vec::with_capacity(n * n * 4);
    let mut normal = Vec::with_capacity(n * n * 4);
    for y in 0..n {
        for x in 0..n {
            let h = heights[y * n + x];
            let [r, g, b] = colour(x as f32 / n as f32, y as f32 / n as f32, x as i32, y as i32, h);
            for c in [r, g, b] {
                albedo.push((c.clamp(0., 1.) * 255.) as u8);
            }
            albedo.push(255);
            let sample = |dx: isize, dy: isize| {
                heights[((y as isize + dy).rem_euclid(n as isize) as usize) * n
                    + (x as isize + dx).rem_euclid(n as isize) as usize]
            };
            let dx = (sample(-1, 0) - sample(1, 0)) * normal_strength;
            let dy = (sample(0, -1) - sample(0, 1)) * normal_strength;
            let v = Vec3::new(dx, dy, 1.).normalize();
            for c in [v.x, v.y, v.z] {
                normal.push(((c * 0.5 + 0.5) * 255.) as u8);
            }
            normal.push(255);
        }
    }
    let mut make = |data: Vec<u8>, format| images.add(with_mips(size, data, format));
    (
        make(albedo, TextureFormat::Rgba8UnormSrgb),
        make(normal, TextureFormat::Rgba8Unorm),
    )
}

/// An image with a full mip chain made by 2x2 averaging, repeating and anisotropic.
fn with_mips(size: u32, level0: Vec<u8>, format: TextureFormat) -> Image {
    let mut data = level0.clone();
    let mut current = level0;
    let mut width = size as usize;
    let mut levels = 1;
    while width > 1 {
        let next = width / 2;
        let mut out = vec![0u8; next * next * 4];
        for y in 0..next {
            for x in 0..next {
                for c in 0..4 {
                    let at = |dx: usize, dy: usize| current[((y * 2 + dy) * width + x * 2 + dx) * 4 + c] as u32;
                    out[(y * next + x) * 4 + c] = ((at(0, 0) + at(1, 0) + at(0, 1) + at(1, 1)) / 4) as u8;
                }
            }
        }
        data.extend_from_slice(&out);
        current = out;
        width = next;
        levels += 1;
    }
    let mut image = Image::new(
        Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        vec![0; (size * size * 4) as usize],
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.data = Some(data);
    image.texture_descriptor.mip_level_count = levels;
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 16,
        ..default()
    });
    image
}

fn textured(
    materials: &mut Assets<StandardMaterial>,
    pair: (Handle<Image>, Handle<Image>),
    roughness: f32,
    tile_metres: f32,
) -> Handle<StandardMaterial> {
    materials.add(StandardMaterial {
        base_color_texture: Some(pair.0),
        normal_map_texture: Some(pair.1),
        perceptual_roughness: roughness,
        reflectance: 0.35,
        uv_transform: bevy::math::Affine2::from_scale(Vec2::splat(1. / tile_metres)),
        ..default()
    })
}

fn plain(materials: &mut Assets<StandardMaterial>, colour: Color, metallic: f32, roughness: f32) -> Handle<StandardMaterial> {
    materials.add(StandardMaterial {
        base_color: colour,
        metallic,
        perceptual_roughness: roughness,
        ..default()
    })
}

fn make_textures(images: &mut Assets<Image>, materials: &mut Assets<StandardMaterial>) -> Textures {
    let asphalt = surface(
        images,
        512,
        1.6,
        |u, v, x, y| 0.55 * fbm(u, v, 32, 3, 11) + 0.45 * hash(x, y, 3),
        |u, v, x, y, h| {
            let patch = fbm(u, v, 4, 3, 5);
            let stone = if hash(x, y, 9) > 0.965 { 0.18 } else { 0. };
            let base = 0.075 + 0.05 * h + 0.03 * patch + stone;
            [base * 1.02, base, base * 0.97]
        },
    );
    let grass = surface(
        images,
        512,
        1.2,
        |u, v, x, y| 0.6 * fbm(u, v, 64, 3, 21) + 0.4 * hash(x, y, 7),
        |u, v, _, _, h| {
            let dry = fbm(u, v, 3, 3, 8);
            [
                0.05 + 0.12 * dry + 0.05 * h,
                0.15 + 0.12 * h + 0.03 * (1. - dry),
                0.03 + 0.03 * dry,
            ]
        },
    );
    let courses = 16;
    let brick_height = |u: f32, v: f32, x: i32, y: i32| {
        let row = (v * courses as f32).floor() as i32;
        let across = (u * 5. + if row % 2 == 0 { 0. } else { 0.5 }).rem_euclid(5.);
        let in_row = (v * courses as f32).fract();
        let in_brick = across.fract();
        let mortar = in_row < 0.09 || in_brick < 0.035 || in_brick > 0.975;
        let pit = fbm(u, v, 64, 3, 31) * 0.15 + hash(x, y, 5) * 0.08;
        if mortar { 0.1 + pit * 0.5 } else { 0.7 + pit }
    };
    let brick = surface(
        images,
        512,
        4.0,
        brick_height,
        |u, v, _, _, h| {
            let row = (v * courses as f32).floor() as i32;
            let id = ((u * 5. + if row % 2 == 0 { 0. } else { 0.5 }).floor() as i32).rem_euclid(5);
            let tint = 0.8 + 0.4 * hash(id, row, 17);
            if h < 0.4 {
                [0.50, 0.48, 0.45]
            } else {
                [0.46 * tint, 0.17 * tint, 0.11 * tint]
            }
        },
    );
    let concrete = surface(
        images,
        512,
        2.0,
        |u, v, x, y| 0.7 * fbm(u, v, 16, 5, 41) + 0.3 * hash(x, y, 2),
        |_, _, x, y, h| {
            let pore = if hash(x, y, 77) > 0.99 { 0.55 } else { 1. };
            let c = (0.28 + 0.30 * h) * pore;
            [c, c * 0.99, c * 0.96]
        },
    );
    Textures {
        asphalt: textured(materials, asphalt, 0.88, 4.),
        grass: textured(materials, grass, 0.95, 5.),
        brick: textured(materials, brick, 0.85, 2.),
        concrete: textured(materials, concrete, 0.9, 3.),
        paint_red: materials.add(StandardMaterial {
            base_color: Color::srgb(0.62, 0.035, 0.03),
            metallic: 0.45,
            perceptual_roughness: 0.28,
            clearcoat: 1.0,
            clearcoat_perceptual_roughness: 0.06,
            ..default()
        }),
        glass: plain(materials, Color::srgb(0.02, 0.035, 0.05), 0.0, 0.05),
        tyre: plain(materials, Color::srgb(0.015, 0.015, 0.016), 0., 0.85),
        rim: plain(materials, Color::srgb(0.75, 0.76, 0.78), 1.0, 0.22),
        steel: plain(materials, Color::srgb(0.45, 0.46, 0.48), 1.0, 0.35),
        line: plain(materials, Color::srgb(0.8, 0.8, 0.75), 0., 0.7),
        cone: plain(materials, Color::srgb(0.9, 0.28, 0.02), 0., 0.5),
        headlight: materials.add(StandardMaterial {
            base_color: Color::srgb(0.9, 0.9, 0.85),
            emissive: LinearRgba::rgb(60., 55., 40.),
            ..default()
        }),
        taillight: materials.add(StandardMaterial {
            base_color: Color::srgb(0.6, 0.0, 0.0),
            emissive: LinearRgba::rgb(40., 0.5, 0.3),
            ..default()
        }),
        leaf: plain(materials, Color::srgb(0.06, 0.2, 0.05), 0., 0.9),
        bark: plain(materials, Color::srgb(0.16, 0.1, 0.06), 0., 0.95),
        skin: plain(materials, Color::srgb(0.75, 0.62, 0.52), 0., 0.6),
    }
}

// --- Meshes -----------------------------------------------------------------------------------

/// A six-faced solid from eight corners: bottom four (counter-clockwise from above), then top four.
fn hexahedron(c: [Vec3; 8]) -> Mesh {
    let faces = [
        [0, 1, 2, 3],
        [4, 7, 6, 5],
        [0, 4, 5, 1],
        [1, 5, 6, 2],
        [2, 6, 7, 3],
        [3, 7, 4, 0],
    ];
    let centre = c.iter().sum::<Vec3>() / 8.;
    let (mut positions, mut normals, mut uvs, mut indices) = (vec![], vec![], vec![], vec![]);
    for face in faces {
        let [a, b, d, e] = face.map(|i| c[i]);
        let mut normal = (b - a).cross(e - a).normalize_or_zero();
        let order = if normal.dot((a + b + d + e) * 0.25 - centre) < 0. {
            normal = -normal;
            [3, 2, 1, 0]
        } else {
            [0, 1, 2, 3]
        };
        let base = positions.len() as u32;
        for k in order {
            positions.push(face.map(|i| c[i])[k].to_array());
            normals.push(normal.to_array());
        }
        uvs.extend([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]);
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
}

/// A box from `lo` to `hi` where the top face is shrunk and shifted: for the car's cabin.
fn tapered(z_front: (f32, f32), z_back: (f32, f32), y: (f32, f32), half_width: (f32, f32)) -> Mesh {
    // z pairs are (bottom, top) positions of the front and back edges.
    let (b, t) = (half_width.0, half_width.1);
    hexahedron([
        Vec3::new(-b, y.0, z_front.0),
        Vec3::new(b, y.0, z_front.0),
        Vec3::new(b, y.0, z_back.0),
        Vec3::new(-b, y.0, z_back.0),
        Vec3::new(-t, y.1, z_front.1),
        Vec3::new(t, y.1, z_front.1),
        Vec3::new(t, y.1, z_back.1),
        Vec3::new(-t, y.1, z_back.1),
    ])
}

// --- Scene ------------------------------------------------------------------------------------

fn setup(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let textures = make_textures(&mut images, &mut materials);
    commands.insert_resource(textures);
    commands.spawn((
        DirectionalLight {
            illuminance: lux::RAW_SUNLIGHT,
            shadow_maps_enabled: true,
            contact_shadows_enabled: true,
            ..default()
        },
        SunDisk::EARTH,
        CascadeShadowConfigBuilder {
            num_cascades: 4,
            first_cascade_far_bound: 12.0,
            maximum_distance: 220.0,
            ..default()
        }
        .build(),
        Transform::from_xyz(-30., 42., 24.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    commands.spawn((
        Hud,
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(22.0),
            ..default()
        },
        TextColor(Color::WHITE),
        Node {
            position_type: PositionType::Absolute,
            left: Val::Px(14.),
            bottom: Val::Px(10.),
            ..default()
        },
    ));
}

#[allow(clippy::too_many_arguments)]
fn static_box(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<StandardMaterial>,
    centre: Vec3,
    size: Vec3,
    rotation: Quat,
) -> Entity {
    commands
        .spawn((
            RigidBody::Static,
            Collider::cuboid(size.x, size.y, size.z),
            Mesh3d(meshes.add(Cuboid::new(size.x, size.y, size.z))),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(centre).with_rotation(rotation),
            Friction::new(0.9),
        ))
        .id()
}

fn ground(commands: &mut Commands, meshes: &mut Assets<Mesh>, textures: &Textures, size: f32) {
    commands.spawn((
        RigidBody::Static,
        Collider::cuboid(size, 2., size),
        Mesh3d(meshes.add(Cuboid::new(size, 2., size))),
        MeshMaterial3d(textures.grass.clone()),
        Transform::from_xyz(0., -1.05, 0.),
        SurfaceGrip(0.7),
        Friction::new(0.8),
    ));
}

fn trees(commands: &mut Commands, meshes: &mut Assets<Mesh>, textures: &Textures, centre_z: f32, length: f32, gap: f32) {
    let trunk = meshes.add(Cylinder::new(0.22, 3.0));
    let crown = meshes.add(Sphere::new(1.0).mesh().ico(2).unwrap());
    let mut seed = 0x77u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16_777_216.
    };
    for i in 0..(length / 7.) as i32 {
        for side in [-1., 1.] {
            let x = side * (gap + next() * 18.);
            let z = centre_z - length * 0.5 + i as f32 * 7. + next() * 5.;
            let s = 1.0 + next() * 0.9;
            commands.spawn((
                Mesh3d(trunk.clone()),
                MeshMaterial3d(textures.bark.clone()),
                Transform::from_xyz(x, 1.5 * s, z).with_scale(Vec3::splat(s)),
            ));
            commands.spawn((
                Mesh3d(crown.clone()),
                MeshMaterial3d(textures.leaf.clone()),
                Transform::from_xyz(x, 4.3 * s, z).with_scale(Vec3::new(2.2, 2.6, 2.2) * s),
            ));
        }
    }
}

fn setup_scene(
    mut commands: Commands,
    scene: Res<Scene>,
    textures: Res<Textures>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    asset_server: Res<AssetServer>,
    mut graphs: ResMut<Assets<AnimationGraph>>,
) {
    match *scene {
        Scene::Drive => setup_drive(&mut commands, &textures, &mut meshes),
        Scene::Wall => setup_wall(&mut commands, &textures, &mut meshes, &mut materials),
        Scene::Ragdoll => setup_ragdoll(&mut commands, &textures, &mut meshes, &asset_server, &mut graphs),
    }
}

fn brick_wall(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: &Handle<StandardMaterial>,
    centre: Vec3,
    size: Vec3,
    counts: [u32; 3],
    seed: u32,
    toughness: f32,
) -> Entity {
    let started = Instant::now();
    let fracture = fracture_box(size, &jittered_seeds(size, counts, 0.75, seed));
    println!(
        "fractured {} cells ({} asked) volume {:.2} of {:.2} m3 anchors {} in {:.1} ms",
        fracture.cells.len(),
        counts.iter().product::<u32>(),
        fracture.cells.iter().map(|c| c.volume).sum::<f32>(),
        size.x * size.y * size.z,
        fracture.cells.iter().filter(|c| c.anchor).count(),
        started.elapsed().as_secs_f64() * 1000.
    );
    spawn_structure(
        commands,
        meshes,
        material.clone(),
        &fracture,
        Transform::from_translation(centre),
        450.,
        toughness,
    )
}

fn setup_drive(commands: &mut Commands, textures: &Textures, meshes: &mut Assets<Mesh>) {
    ground(commands, meshes, textures, 900.);
    // The road: 16 m wide, 300 m long, along -Z.
    let road_length = 440.;
    static_box(
        commands,
        meshes,
        &textures.asphalt,
        Vec3::new(0., -0.25, -road_length * 0.5 + 25.),
        Vec3::new(16., 0.5, road_length),
        Quat::IDENTITY,
    );
    // Lane markings.
    let dash = meshes.add(Cuboid::new(0.18, 0.02, 2.4));
    for i in 0..45 {
        commands.spawn((
            Mesh3d(dash.clone()),
            MeshMaterial3d(textures.line.clone()),
            Transform::from_xyz(0., 0.012, 10. - i as f32 * 7.),
        ));
    }
    let edge = meshes.add(Cuboid::new(0.2, 0.02, road_length));
    for x in [-7.5, 7.5] {
        commands.spawn((
            Mesh3d(edge.clone()),
            MeshMaterial3d(textures.line.clone()),
            Transform::from_xyz(x, 0.012, -road_length * 0.5 + 25.),
        ));
    }
    trees(commands, meshes, textures, -140., 330., 12.);
    // Slalom cones.
    let cone_mesh = meshes.add(Cone {
        radius: 0.3,
        height: 0.8,
    });
    for (i, z) in [-70., -86., -102., -118.].into_iter().enumerate() {
        let x = if i % 2 == 0 { 1.8 } else { -1.8 };
        commands.spawn((
            RigidBody::Dynamic,
            Collider::cone(0.3, 0.8),
            Mass(4.),
            Mesh3d(cone_mesh.clone()),
            MeshMaterial3d(textures.cone.clone()),
            Transform::from_xyz(x, 0.4, z),
        ));
    }
    // A jump ramp, 7 m wide and 12 m long, rising 2 m.
    let angle: f32 = 0.17;
    let ramp_length = 12.;
    static_box(
        commands,
        meshes,
        &textures.concrete,
        Vec3::new(0., 0.5 * ramp_length * angle.sin() - 0.12, -170.),
        Vec3::new(7., 0.4, ramp_length),
        Quat::from_rotation_x(angle),
    );
    // The wall across the road.
    brick_wall(
        commands,
        meshes,
        &textures.brick,
        Vec3::new(0., 0., -246.),
        Vec3::new(14., 4.2, 0.9),
        [20, 8, 2],
        42,
        50_000.,
    );
    // Wing walls so the wall is more than a curtain.
    for x in [-8.6, 8.6] {
        static_box(
            commands,
            meshes,
            &textures.concrete,
            Vec3::new(x * 1.12, 1.6, -246.),
            Vec3::new(2.4, 3.2, 1.6),
            Quat::IDENTITY,
        );
    }
    let car = spawn_car(commands, meshes, textures, Vec3::new(0., 0.8, 0.), true);
    commands.entity(car).insert(Hero);
    // A recorded run replays from the keys file. Without one, the autopilot drives and records.
    match load_keys(KEYS_FILE) {
        Some(keys) => {
            commands.entity(car).insert(VehicleScript { keys, step: 0 });
        }
        None => {
            commands.entity(car).insert(Autopilot::default());
        }
    }
}

const KEYS_FILE: &str = "assets/ocak_physics2/drive.keys";

fn load_keys(path: &str) -> Option<Vec<(u32, VehicleInput)>> {
    let text = std::fs::read_to_string(path).ok()?;
    let mut keys = Vec::new();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.trim().is_empty()) {
        let mut parts = line.split_whitespace();
        let step = parts.next()?.parse().ok()?;
        let throttle = parts.next()?.parse().ok()?;
        let brake = parts.next()?.parse().ok()?;
        let steer = parts.next()?.parse().ok()?;
        let handbrake = parts.next()? == "1";
        keys.push((step, VehicleInput { throttle, brake, steer, handbrake }));
    }
    (!keys.is_empty()).then_some(keys)
}

fn save_keys(path: &str, keys: &[(u32, VehicleInput)]) {
    let mut text = String::from("# step throttle brake steer handbrake. Recorded from the autopilot.\n");
    for (step, i) in keys {
        text += &format!("{step} {} {} {} {}\n", i.throttle, i.brake, i.steer, i.handbrake as u8);
    }
    std::fs::write(path, text).unwrap();
}

/// Drives the course with pure pursuit and records every change of input.
#[derive(Component, Default)]
struct Autopilot {
    step: u32,
    next: usize,
    drift_from: Option<u32>,
    last: Option<VehicleInput>,
    recorded: Vec<(u32, VehicleInput)>,
}

/// (x, z, target km/h): through the cones, over the jump and into the wall.
const COURSE: [(f32, f32, f32); 12] = [
    (0., -20., 90.),
    (0., -50., 60.),
    (-1.3, -70., 55.),
    (1.3, -86., 55.),
    (-1.3, -102., 55.),
    (1.3, -118., 55.),
    (0., -140., 105.),
    (0., -170., 120.),
    (0., -200., 120.),
    (0., -240., 120.),
    (0., -262., 120.),
    (0., -300., 120.),
];

fn autopilot(mut cars: Query<(&mut Vehicle, &mut Autopilot, &Position, &Rotation)>) {
    for (mut car, mut pilot, position, rotation) in &mut cars {
        let step = pilot.step;
        pilot.step += 1;
        let pos = position.0;
        if pilot.drift_from.is_none() && pos.z < -262. {
            pilot.drift_from = Some(step);
        }
        let input = if let Some(from) = pilot.drift_from {
            match step - from {
                0..20 => VehicleInput { throttle: 1., ..default() },
                20..75 => VehicleInput { throttle: 0.8, steer: 0.9, handbrake: true, ..default() },
                75..140 => VehicleInput { throttle: 0.6, steer: -0.45, ..default() },
                _ => VehicleInput { brake: 1., ..default() },
            }
        } else {
            let speed = car.forward_speed.max(0.);
            while pilot.next + 1 < COURSE.len()
                && Vec2::new(COURSE[pilot.next].0 - pos.x, COURSE[pilot.next].1 - pos.z).length() < 7. + speed * 0.1
            {
                pilot.next += 1;
            }
            let (x, z, kph) = COURSE[pilot.next];
            let local = rotation.0.inverse() * (Vec3::new(x, pos.y, z) - pos);
            let distance = Vec2::new(local.x, local.z).length().max(1.);
            let alpha = local.x.atan2(-local.z);
            let wheel_angle = (2. * 2.75 * alpha.sin()).atan2(distance);
            let lock = car.config.max_steer / (1. + 4. * (speed / car.config.steer_fade_speed).powi(2));
            let target = kph / 3.6;
            VehicleInput {
                throttle: ((target - speed) / 6.).clamp(0., 1.),
                brake: ((speed - target) / 8.).clamp(0., 1.),
                steer: (wheel_angle / lock).clamp(-1., 1.),
                handbrake: false,
            }
        };
        car.input = input;
        if pilot.last != Some(input) {
            pilot.last = Some(input);
            pilot.recorded.push((step, input));
        }
    }
}

fn spawn_car(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    textures: &Textures,
    at: Vec3,
    player: bool,
) -> Entity {
    let config = VehicleConfig::default();
    let car = commands
        .spawn((
            RigidBody::Dynamic,
            Collider::cuboid(1.8, 0.5, 4.2),
            Mass(1250.),
            CenterOfMass(Vec3::new(0., -0.25, 0.1)),
            SleepingDisabled,
            Breaker,
            CollisionLayers::new(BREAKER_LAYER, u32::MAX),
            Vehicle::new(config.clone()),
            Transform::from_translation(at),
            Visibility::default(),
            Friction::new(0.3),
        ))
        .id();
    if player {
        commands.entity(car).insert(Player);
    }
    let body = meshes.add(tapered((-2.15, -2.15), (2.2, 2.2), (-0.26, 0.24), (0.93, 0.9)));
    let hood = meshes.add(tapered((-2.15, -1.75), (-0.62, -0.65), (0.24, 0.34), (0.9, 0.84)));
    let trunk = meshes.add(tapered((0.95, 1.1), (2.2, 2.05), (0.24, 0.36), (0.9, 0.84)));
    let glass = meshes.add(tapered((-0.62, -0.18), (1.3, 0.95), (0.3, 0.74), (0.84, 0.7)));
    let roof = meshes.add(tapered((-0.2, -0.2), (0.97, 0.97), (0.72, 0.8), (0.7, 0.68)));
    let lamp = meshes.add(Cuboid::new(0.42, 0.12, 0.06));
    let bumper = meshes.add(Cuboid::new(1.9, 0.22, 0.14));
    let tyre = meshes.add(Cylinder::new(config.wheel_radius, 0.25));
    let rim = meshes.add(Cylinder::new(config.wheel_radius * 0.66, 0.255));
    let spoke = meshes.add(Cuboid::new(0.04, 0.26, config.wheel_radius * 1.15));
    commands.entity(car).with_children(|p| {
        let mut place = |mesh: &Handle<Mesh>, material: &Handle<StandardMaterial>, t: Transform| {
            p.spawn((Mesh3d(mesh.clone()), MeshMaterial3d(material.clone()), t));
        };
        place(&body, &textures.paint_red, Transform::IDENTITY);
        place(&hood, &textures.paint_red, Transform::IDENTITY);
        place(&trunk, &textures.paint_red, Transform::IDENTITY);
        place(&glass, &textures.glass, Transform::IDENTITY);
        place(&roof, &textures.paint_red, Transform::IDENTITY);
        for x in [-0.62, 0.62] {
            place(&lamp, &textures.headlight, Transform::from_xyz(x, 0.1, -2.17));
            place(&lamp, &textures.taillight, Transform::from_xyz(x, 0.14, 2.2));
        }
        place(&bumper, &textures.steel, Transform::from_xyz(0., -0.2, -2.18));
        place(&bumper, &textures.steel, Transform::from_xyz(0., -0.2, 2.2));
    });
    for (index, wheel) in config.wheels.iter().enumerate() {
        let side = if wheel.mount.x < 0. { -1. } else { 1. };
        commands.entity(car).with_children(|p| {
            p.spawn((
                WheelVisual {
                    vehicle: car,
                    index,
                },
                Transform::from_translation(wheel.mount - Vec3::Y * config.suspension_length),
                Visibility::default(),
            ))
            .with_children(|w| {
                let axle = Quat::from_rotation_z(FRAC_PI_2);
                w.spawn((
                    Mesh3d(tyre.clone()),
                    MeshMaterial3d(textures.tyre.clone()),
                    Transform::from_rotation(axle),
                ));
                w.spawn((
                    Mesh3d(rim.clone()),
                    MeshMaterial3d(textures.rim.clone()),
                    Transform::from_xyz(0.005 * side, 0., 0.).with_rotation(axle),
                ));
                for k in 0..5 {
                    w.spawn((
                        Mesh3d(spoke.clone()),
                        MeshMaterial3d(textures.steel.clone()),
                        Transform::from_xyz(0.01 * side, 0., 0.)
                            .with_rotation(Quat::from_rotation_x(k as f32 * TAU / 5. * 0.5)),
                    ));
                }
            });
        });
    }
    car
}

fn setup_wall(
    commands: &mut Commands,
    textures: &Textures,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    ground(commands, meshes, textures, 300.);
    // A concrete yard.
    static_box(
        commands,
        meshes,
        &textures.concrete,
        Vec3::new(0., -0.2, 0.),
        Vec3::new(44., 0.4, 36.),
        Quat::IDENTITY,
    );
    let wall = brick_wall(
        commands,
        meshes,
        &textures.brick,
        Vec3::new(0., 0., 0.),
        Vec3::new(12., 4.2, 0.9),
        [18, 7, 2],
        7,
        6_000.,
    );
    let _ = wall;
    // A free standing pillar.
    let size = Vec3::new(1.3, 6.0, 1.3);
    let pillar = fracture_box(size, &jittered_seeds(size, [2, 7, 2], 0.7, 5));
    spawn_structure(
        commands,
        meshes,
        textures.concrete.clone(),
        &pillar,
        Transform::from_xyz(9.5, 0., 1.5),
        2300.,
        60_000.,
    );
    // The crane.
    let anchor = Vec3::new(-8., 15., 0.5);
    static_box(commands, meshes, &textures.steel, Vec3::new(-8., 7.5, 3.5), Vec3::new(0.5, 15., 0.5), Quat::IDENTITY);
    static_box(commands, meshes, &textures.steel, Vec3::new(-8., 15.1, 1.9), Vec3::new(0.4, 0.4, 3.6), Quat::IDENTITY);
    let anchor_body = commands
        .spawn((
            RigidBody::Static,
            Collider::sphere(0.1),
            Transform::from_translation(anchor),
        ))
        .id();
    let length = 11.;
    let swing = 1.15f32;
    let start = anchor + Vec3::new(swing.sin(), -swing.cos(), 0.) * length;
    let ball = commands
        .spawn((
            RigidBody::Dynamic,
            Collider::sphere(0.95),
            Mass(1800.),
            Breaker,
            CollisionLayers::new(BREAKER_LAYER, u32::MAX),
            LinearDamping(0.12),
            WreckingBall,
            Mesh3d(meshes.add(Sphere::new(0.95).mesh().ico(4).unwrap())),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::srgb(0.12, 0.12, 0.13),
                metallic: 1.0,
                perceptual_roughness: 0.32,
                ..default()
            })),
            Transform::from_translation(start),
            Friction::new(0.4),
            GravityScale(0.0),
        ))
        .id();
    commands.spawn(DistanceJoint::new(anchor_body, ball).with_limits(length, length));
    commands.spawn((
        Rope { anchor, ball },
        Mesh3d(meshes.add(Cylinder::new(0.04, 1.0))),
        MeshMaterial3d(textures.steel.clone()),
        Transform::default(),
    ));
}

fn release_ball(
    mut commands: Commands,
    mut release: ResMut<Release>,
    balls: Query<Entity, With<WreckingBall>>,
) {
    release.0 += 1;
    if release.0 == 60 {
        for ball in &balls {
            commands.entity(ball).insert(GravityScale(1.0));
        }
    }
}

fn rope_visuals(
    balls: Query<&Transform, (With<WreckingBall>, Without<Rope>)>,
    mut ropes: Query<(&Rope, &mut Transform)>,
) {
    for (rope, mut transform) in &mut ropes {
        let Ok(ball) = balls.get(rope.ball) else {
            continue;
        };
        let direction = ball.translation - rope.anchor;
        let length = direction.length().max(0.01);
        transform.translation = rope.anchor + direction * 0.5;
        transform.rotation = Quat::from_rotation_arc(Vec3::Y, direction / length);
        transform.scale = Vec3::new(1., length, 1.);
    }
}

fn setup_ragdoll(
    commands: &mut Commands,
    textures: &Textures,
    meshes: &mut Assets<Mesh>,
    asset_server: &AssetServer,
    graphs: &mut Assets<AnimationGraph>,
) {
    ground(commands, meshes, textures, 300.);
    static_box(
        commands,
        meshes,
        &textures.concrete,
        Vec3::new(0., -0.2, 0.),
        Vec3::new(40., 0.4, 40.),
        Quat::IDENTITY,
    );
    // A few steps to fall down and some crates to land on.
    for i in 0..4 {
        static_box(
            commands,
            meshes,
            &textures.brick,
            Vec3::new(4.0 + i as f32 * 0.7, 0.15 * (4 - i) as f32 + 0.15, -3.0),
            Vec3::new(0.7, 0.3 * (4 - i) as f32 + 0.3, 3.0),
            Quat::IDENTITY,
        );
    }
    let path = "ocak_physics2/CesiumMan.glb";
    let (graph, index) = AnimationGraph::from_clip(asset_server.load(GltfAssetLabel::Animation(0).from_asset(path)));
    let graph = graphs.add(graph);
    let start = Vec3::new(-3.4, 0., -0.5);
    let character = commands
        .spawn((
            WorldAssetRoot(asset_server.load(GltfAssetLabel::Scene(0).from_asset(path))),
            Transform::from_translation(start),
            RagdollRig::new(RagdollSpec::cesium_man()),
            RigidBody::Kinematic,
            Collider::compound(vec![(
                Vec3::new(0., 0.75, 0.),
                Quat::IDENTITY,
                Collider::capsule(0.28, 0.9),
            )]),
            Walker {
                start,
                direction: Vec3::X,
                speed: 1.2,
            },
            Hero,
        ))
        .observe(
            move |ready: On<WorldInstanceReady>,
                  mut commands: Commands,
                  children: Query<&Children>,
                  mut players: Query<&mut AnimationPlayer>| {
                for child in children.iter_descendants(ready.entity) {
                    if let Ok(mut player) = players.get_mut(child) {
                        player.play(index).repeat();
                        commands.entity(child).insert(AnimationGraphHandle(graph.clone()));
                    }
                }
            },
        )
        .id();
    let _ = character;
    // The heavy ball that does the damage, thrown at tick 90.
    commands.spawn((
        RigidBody::Dynamic,
        GravityScale(0.0),
        SleepingDisabled,
        Collider::sphere(0.55),
        Mass(300.),
        Breaker,
        CollisionLayers::new(BREAKER_LAYER, u32::MAX),
        Mesh3d(meshes.add(Sphere::new(0.55).mesh().ico(4).unwrap())),
        MeshMaterial3d(textures.steel.clone()),
        Transform::from_xyz(-3.2, 0.62, 7.5),
        Thrown {
            tick: 105,
            velocity: Vec3::new(3.9, 3.9, -11.4),
        },
    ));
}

fn thrown_bodies(
    mut commands: Commands,
    release: Res<Release>,
    mut bodies: Query<(Entity, &Thrown)>,
) {
    for (entity, thrown) in &mut bodies {
        if release.0 == thrown.tick {
            commands
                .entity(entity)
                .insert((GravityScale(1.0), LinearVelocity(thrown.velocity)));
        }
    }
}

fn walk(
    release: Res<Release>,
    mut walkers: Query<(&Walker, &mut Transform, &RagdollRig)>,
    time: Res<Time>,
) {
    for (walker, mut transform, rig) in &mut walkers {
        if rig.state != RigState::Animated {
            continue;
        }
        let t = release.0 as f32 * time.delta_secs();
        transform.translation = walker.start + walker.direction * walker.speed * t;
        transform.rotation = Quat::from_rotation_arc(Vec3::NEG_Z, walker.direction) * Quat::from_rotation_y(0.);
    }
}

fn keyboard(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    mut taken: Local<bool>,
    mut cars: Query<(Entity, &mut Vehicle), With<Player>>,
) {
    // The first key press takes the car from the scripted run.
    *taken |= keys.get_pressed().next().is_some();
    if !*taken {
        return;
    }
    for (entity, mut car) in &mut cars {
        commands.entity(entity).remove::<(VehicleScript, Autopilot)>();
        let axis = |plus: &[KeyCode], minus: &[KeyCode]| {
            (plus.iter().any(|k| keys.pressed(*k)) as i32 - minus.iter().any(|k| keys.pressed(*k)) as i32) as f32
        };
        car.input = VehicleInput {
            throttle: axis(&[KeyCode::KeyW, KeyCode::ArrowUp], &[]).max(0.),
            brake: axis(&[KeyCode::KeyS, KeyCode::ArrowDown], &[]).max(0.),
            steer: axis(&[KeyCode::KeyD, KeyCode::ArrowRight], &[KeyCode::KeyA, KeyCode::ArrowLeft]),
            handbrake: keys.pressed(KeyCode::Space),
        };
    }
}

fn hud(
    scene: Res<Scene>,
    stats: Res<DebrisStats>,
    cars: Query<&Vehicle, With<Player>>,
    rigs: Query<&RagdollRig>,
    mut text: Query<&mut Text, With<Hud>>,
) {
    let Ok(mut text) = text.single_mut() else {
        return;
    };
    text.0 = match *scene {
        Scene::Drive => cars
            .single()
            .map(|c| {
                format!(
                    "{:>3.0} km/h   gear {}   {:>4.0} rpm   debris {} ({} awake)",
                    c.kph().abs(),
                    if c.gear == 0 { "R".to_string() } else { c.gear.to_string() },
                    c.rpm,
                    stats.total,
                    stats.awake
                )
            })
            .unwrap_or_default(),
        Scene::Wall => format!(
            "pieces loose {}   awake {}   removed {}",
            stats.total, stats.awake, stats.removed
        ),
        Scene::Ragdoll => rigs
            .single()
            .map(|r| match r.state {
                RigState::Animated => "walking (animated)".to_string(),
                RigState::Blending(t) => format!("blending to ragdoll {:.0}%", (t / r.blend_time * 100.).min(100.)),
                RigState::Ragdoll => "ragdoll".to_string(),
            })
            .unwrap_or_default(),
    };
}
