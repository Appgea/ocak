//! Ocak ocean: an open sea that looks like a photo.
//!
//! FFT waves (Tessendorf 2001, JONSWAP spectrum, three cascades), foam from the wave Jacobian,
//! Bevy's atmosphere for sky, sun and reflections, a floating boat on the CPU copy of the sea.
//!
//! Run: `cargo run --release --example ocak_ocean --no-default-features --features ocak,png,free_camera`
//!
//! Keys: 1-6 pick a scene, Space pauses time. Fly with the free camera (WASD, mouse, shift).
//! Bench contract: `--bench` prints `frame time average: X ms` and exits.
//! `--shoot DIR` writes one PNG per scene and exits. Extra: `--size 1280x720`, `--scenes a,b`,
//! `--msaa 0|4`, `--no-ocean` (hide the sea, to measure the rest).

#[path = "ocak_ocean/boat.rs"]
mod boat;
#[path = "ocak_ocean/ocean/mod.rs"]
mod ocean;

use std::{collections::HashMap, f32::consts::PI, path::PathBuf};

use bevy::{
    asset::RenderAssetUsages,
    camera::{Exposure, Hdr, RenderTarget},
    camera_controller::free_camera::{FreeCamera, FreeCameraPlugin},
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::DiagnosticsStore,
    light::{
        atmosphere::{Falloff, PhaseFunction, ScatteringMedium, ScatteringTerm}, light_consts::lux, Atmosphere, AtmosphereEnvironmentMapLight,
        CascadeShadowConfigBuilder, SunDisk,
    },
    mesh::{Indices, PrimitiveTopology},
    pbr::AtmosphereSettings,
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        gpu_readback::{ReadbackComplete, ReadbackOnce},
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot},
    },
    window::WindowResolution,
};
use boat::{spawn_boat, step_boat, Boat};
use ocean::{Ocean, OceanPlugin, OceanSeaFloor, OceanSettings, OceanTextures};

/// Seconds of sea time per frame in bench and shoot runs, so every run sees the same waves.
const DT: f32 = 1.0 / 30.0;
const ISLAND_CENTER: Vec2 = Vec2::new(40.0, 330.0);

/// One look: sea state, sun, sky, camera.
#[derive(Clone)]
struct Scene {
    name: &'static str,
    t0: f32,
    wind: f32,
    wind_dir: f32,
    fetch: f32,
    amplitude: f32,
    choppiness: f32,
    sun_elevation: f32,
    sun_azimuth: f32,
    /// Fraction of full sunlight that reaches the sea (overcast < 1).
    sun_strength: f32,
    /// Cloud deck thickness: grey scattering added to the air. 0 = clear, 0.003 = heavy overcast.
    cloud: f32,
    ev100: f32,
    camera: Vec3,
    /// Yaw degrees (0 = looking along -Z, 90 = -X... see `look`), pitch degrees.
    yaw: f32,
    pitch: f32,
    boat: bool,
    island: bool,
    underwater: bool,
    foam_threshold: f32,
    foam_strength: f32,
    deep: Vec3,
}

fn scenes() -> Vec<Scene> {
    let base = Scene {
        name: "",
        t0: 20.0,
        wind: 9.0,
        wind_dir: 35.0,
        fetch: 120_000.0,
        amplitude: 1.0,
        choppiness: 1.0,
        sun_elevation: 40.0,
        sun_azimuth: 120.0,
        sun_strength: 1.0,
        cloud: 0.0,
        ev100: 13.0,
        camera: Vec3::new(0.0, 6.0, 0.0),
        yaw: 90.0,
        pitch: -6.0,
        boat: false,
        island: false,
        underwater: false,
        foam_threshold: 0.7,
        foam_strength: 1.0,
        deep: Vec3::new(0.008, 0.045, 0.06),
    };
    vec![
        Scene {
            name: "calm_noon",
            wind: 4.5,
            fetch: 40_000.0,
            sun_elevation: 55.0,
            sun_azimuth: 40.0,
            camera: Vec3::new(0.0, 6.5, 0.0),
            yaw: 15.0,
            pitch: -7.0,
            ..base.clone()
        },
        Scene {
            name: "stormy",
            t0: 55.0,
            wind: 23.0,
            wind_dir: 70.0,
            fetch: 450_000.0,
            choppiness: 1.25,
            sun_elevation: 24.0,
            sun_azimuth: 100.0,
            cloud: 0.0009,
            ev100: 12.0,
            camera: Vec3::new(0.0, 10.0, 0.0),
            yaw: 70.0,
            pitch: -9.0,
            foam_threshold: 0.88,
            foam_strength: 1.15,
            deep: Vec3::new(0.012, 0.03, 0.035),
            ..base.clone()
        },
        Scene {
            name: "golden_hour",
            t0: 80.0,
            wind: 8.0,
            wind_dir: 20.0,
            fetch: 100_000.0,
            sun_elevation: 5.0,
            sun_azimuth: 250.0,
            ev100: 12.2,
            camera: Vec3::new(0.0, 4.0, 0.0),
            yaw: 240.0,
            pitch: 1.5,
            ..base.clone()
        },
        Scene {
            name: "boat",
            t0: 40.0,
            wind: 10.0,
            wind_dir: 20.0,
            sun_elevation: 28.0,
            sun_azimuth: 300.0,
            ev100: 13.0,
            camera: Vec3::new(14.0, 4.5, 16.0),
            yaw: 0.0,
            pitch: -8.0,
            boat: true,
            ..base.clone()
        },
        Scene {
            name: "shore",
            t0: 30.0,
            wind: 6.0,
            wind_dir: 10.0,
            fetch: 60_000.0,
            sun_elevation: 38.0,
            sun_azimuth: 90.0,
            ev100: 13.0,
            camera: Vec3::new(-10.0, 9.0, 170.0),
            yaw: 80.0,
            pitch: -12.0,
            island: true,
            ..base.clone()
        },
        Scene {
            name: "underwater",
            t0: 60.0,
            wind: 9.0,
            sun_elevation: 52.0,
            sun_azimuth: 200.0,
            ev100: 13.0,
            camera: Vec3::new(0.0, -4.0, 0.0),
            yaw: 200.0,
            pitch: 38.0,
            underwater: true,
            ..base.clone()
        },
        Scene {
            name: "swell_low_sun",
            t0: 120.0,
            wind: 13.0,
            wind_dir: 60.0,
            fetch: 250_000.0,
            sun_elevation: 14.0,
            sun_azimuth: 230.0,
            ev100: 12.6,
            cloud: 0.00012,
            camera: Vec3::new(0.0, 7.5, 0.0),
            yaw: 212.0,
            pitch: -5.0,
            ..base.clone()
        },
    ]
}

/// Yaw is an azimuth like the sun's: 0 looks along +X, 90 along +Z.
fn look(yaw: f32, pitch: f32) -> Quat {
    Quat::from_rotation_y(-(yaw + 90.0).to_radians()) * Quat::from_rotation_x(pitch.to_radians())
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Play,
    Bench,
    Shoot,
    /// Compare the CPU sea with the GPU sea and print the error.
    Verify,
}

#[derive(Resource)]
struct Run {
    mode: Mode,
    scenes: Vec<Scene>,
    index: usize,
    frame: u32,
    out: Option<PathBuf>,
    size: UVec2,
    msaa: u32,
    no_ocean: bool,
    /// Frame times in ms, per scene.
    times: Vec<Vec<f32>>,
    gpu: HashMap<String, (f32, u32)>,
    paused: bool,
    media: Handle<ScatteringMedium>,
    target: Option<Handle<Image>>,
    done: bool,
}

#[derive(Component)]
struct Sun;
#[derive(Component)]
struct MainCamera;
#[derive(Component)]
struct IslandRoot;
#[derive(Component)]
struct BoatSlot;
#[derive(Component)]
struct UnderBox;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let flag = |name: &str| args.iter().any(|a| a == name);
    let value = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let mode = if flag("--verify") {
        Mode::Verify
    } else if flag("--bench") {
        Mode::Bench
    } else if value("--shoot").is_some() {
        Mode::Shoot
    } else {
        Mode::Play
    };
    let size = value("--size")
        .and_then(|s| {
            let (w, h) = s.split_once('x')?;
            Some(UVec2::new(w.parse().ok()?, h.parse().ok()?))
        })
        .unwrap_or(UVec2::new(1280, 720));
    let mut all = scenes();
    if let Some(list) = value("--scenes") {
        let names: Vec<&str> = list.split(',').collect();
        all.retain(|s| names.contains(&s.name));
    } else {
        // The underwater scene is not finished (the atmosphere breaks below sea level), so it
        // only runs when asked for by name.
        all.retain(|s| !s.underwater);
    }
    let run = Run {
        mode,
        times: vec![Vec::new(); all.len()],
        scenes: all,
        index: 0,
        frame: 0,
        out: value("--shoot").map(PathBuf::from),
        size,
        msaa: value("--msaa").and_then(|m| m.parse().ok()).unwrap_or(4),
        no_ocean: flag("--no-ocean"),
        gpu: HashMap::new(),
        paused: false,
        media: Handle::default(),
        target: None,
        done: false,
    };
    if let Some(dir) = &run.out {
        std::fs::create_dir_all(dir).expect("cannot make the shot folder");
    }
    let (w, h) = if mode == Mode::Play {
        (size.x, size.y)
    } else {
        (320, 180)
    };

    App::new()
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(GlobalAmbientLight::NONE)
        .add_plugins((
            DefaultPlugins.set(WindowPlugin {
                primary_window: Some(Window {
                    title: "Ocak ocean".into(),
                    resolution: WindowResolution::new(w, h),
                    present_mode: bevy::window::PresentMode::AutoNoVsync,
                    ..default()
                }),
                ..default()
            }),
            FreeCameraPlugin,
            RenderDiagnosticsPlugin,
            OceanPlugin::default(),
        ))
        .insert_resource(run)
        .add_systems(PreStartup, make_sea_floor)
        .add_systems(Startup, setup)
        .add_systems(Update, (drive, keys).chain())
        .add_systems(PostUpdate, boats.before(TransformSystems::Propagate))
        .run();
}

/// The sea floor map has to exist before the ocean starts.
fn make_sea_floor(mut commands: Commands, run: Res<Run>, mut images: ResMut<Assets<Image>>) {
    if !run.scenes.iter().any(|s| s.island) {
        return;
    }
    let origin = ISLAND_CENTER - Vec2::splat(360.0);
    let extent = Vec2::splat(720.0);
    let image = ocean::material::bed_texture(512, origin, extent, island_height);
    commands.insert_resource(OceanSeaFloor {
        origin,
        extent,
        image: images.add(image),
    });
}

fn island_height(x: f32, z: f32) -> f32 {
    let d = Vec2::new(x, z) - ISLAND_CENTER;
    let r = d.length();
    let n = |s: f32| {
        ((x * 0.031 * s).sin() * (z * 0.027 * s).cos() + (x * 0.071 * s + 1.3).sin() * 0.5
            + (z * 0.053 * s + 0.7).cos() * 0.5)
            * 0.5
    };
    let shape = 26.0 * (-(r / 105.0).powi(2)).exp();
    (shape + 3.5 * n(1.0) + 1.2 * n(3.1) - 9.0 - r * 0.045).max(-60.0)
}

fn island_mesh() -> Mesh {
    let cells = 220usize;
    let half = 360.0;
    let mut pos = Vec::new();
    let mut col = Vec::new();
    for j in 0..=cells {
        for i in 0..=cells {
            let x = ISLAND_CENTER.x - half + 2.0 * half * i as f32 / cells as f32;
            let z = ISLAND_CENTER.y - half + 2.0 * half * j as f32 / cells as f32;
            let h = island_height(x, z);
            pos.push([x, h, z]);
            // Wet sand under the water line, dry sand, then grass and rock up the hill.
            let c = if h < 0.3 {
                [0.30, 0.26, 0.19, 1.0]
            } else if h < 2.2 {
                [0.62, 0.55, 0.40, 1.0]
            } else if h < 11.0 {
                [0.22, 0.30, 0.11, 1.0]
            } else {
                [0.30, 0.27, 0.23, 1.0]
            };
            col.push(c);
        }
    }
    let w = (cells + 1) as u32;
    let mut idx = Vec::new();
    for j in 0..cells as u32 {
        for i in 0..cells as u32 {
            let a = j * w + i;
            idx.extend_from_slice(&[a, a + w, a + 1, a + 1, a + w, a + w + 1]);
        }
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_COLOR, col)
        .with_inserted_indices(Indices::U32(idx))
        .with_computed_smooth_normals()
}

fn setup(
    mut commands: Commands,
    mut run: ResMut<Run>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut media: ResMut<Assets<ScatteringMedium>>,
) {
    let first = run.scenes[0].clone();
    run.media = media.add(ScatteringMedium::earth(256, 256));

    commands.spawn(Atmosphere::earth(run.media.clone()));
    commands.spawn((
        Sun,
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: lux::RAW_SUNLIGHT,
            ..default()
        },
        CascadeShadowConfigBuilder {
            num_cascades: 3,
            maximum_distance: 220.0,
            first_cascade_far_bound: 25.0,
            ..default()
        }
        .build(),
        Transform::default(),
        SunDisk::EARTH,
    ));

    let mut camera = commands.spawn((
        MainCamera,
        Camera3d::default(),
        Hdr,
        Transform::from_translation(first.camera).with_rotation(look(first.yaw, first.pitch)),
        AtmosphereSettings::default(),
        Exposure {
            ev100: first.ev100,
        },
        Tonemapping::AcesFitted,
        Bloom::NATURAL,
        AtmosphereEnvironmentMapLight::default(),
        if run.msaa == 0 { Msaa::Off } else { Msaa::Sample4 },
    ));
    if run.mode == Mode::Play {
        camera.insert(FreeCamera::default());
    } else {
        let mut image = Image::new_target_texture(
            run.size.x,
            run.size.y,
            TextureFormat::Rgba8UnormSrgb,
            None,
        );
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let handle = images.add(image);
        camera.insert(RenderTarget::Image(handle.clone().into()));
        run.target = Some(handle);
    }

    // Island and boat exist for every run. Scenes show or hide them.
    let island = commands
        .spawn((
            IslandRoot,
            Mesh3d(meshes.add(island_mesh())),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::WHITE,
                perceptual_roughness: 0.95,
                ..default()
            })),
            Visibility::Hidden,
        ))
        .id();
    let _ = island;
    let b = spawn_boat(
        &mut commands,
        &mut meshes,
        &mut materials,
        Vec3::new(0.0, 0.0, 0.0),
        PI * 0.5,
    );
    commands.entity(b).insert((BoatSlot, Visibility::Hidden));
    // The body of water around an underwater camera, so there is something to see below the surface.
    commands.spawn((
        UnderBox,
        Mesh3d(meshes.add(Cuboid::new(700.0, 320.0, 700.0))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.012, 0.075, 0.105),
            unlit: true,
            double_sided: true,
            cull_mode: None,
            ..default()
        })),
        Transform::from_xyz(0.0, -100.0, 0.0),
        Visibility::Hidden,
    ));
}

/// Earth's air plus a grey, forward-scattering cloud deck. Thick cloud hides the sun and greys the sky.
fn medium_for(cloud: f32) -> ScatteringMedium {
    let mut terms = ScatteringMedium::earth(256, 256).terms.to_vec();
    if cloud > 0.0 {
        terms.push(ScatteringTerm {
            absorption: Vec3::splat(cloud * 0.03),
            scattering: Vec3::splat(cloud),
            falloff: Falloff::Exponential { scale: 2.0 / 60.0 },
            phase: PhaseFunction::Mie { asymmetry: 0.3 },
        });
    }
    ScatteringMedium::new(256, 256, terms).with_label("ocean_air")
}

fn apply_scene(
    s: &Scene,
    settings: &mut OceanSettings,
    sun: &mut Transform,
    light: &mut DirectionalLight,
    cam: (&mut Transform, &mut Exposure),
    media_assets: &mut Assets<ScatteringMedium>,
    atmo: &mut Atmosphere,
) {
    settings.wind_speed = s.wind;
    settings.wind_dir_deg = s.wind_dir;
    settings.fetch = s.fetch;
    settings.amplitude = s.amplitude;
    settings.choppiness = s.choppiness;
    settings.foam_strength = s.foam_strength;
    settings.foam_threshold = s.foam_threshold;
    settings.deep_color = s.deep;
    settings.sea_floor = s.island;
    let e = s.sun_elevation.to_radians();
    let a = s.sun_azimuth.to_radians();
    let to_sun = Vec3::new(e.cos() * a.cos(), e.sin(), e.cos() * a.sin());
    *sun = Transform::from_translation(to_sun * 100.0).looking_at(Vec3::ZERO, Vec3::Y);
    light.illuminance = lux::RAW_SUNLIGHT * s.sun_strength;
    cam.0.translation = s.camera;
    cam.0.rotation = look(s.yaw, s.pitch);
    cam.1.ev100 = s.ev100;
    atmo.medium = media_assets.add(medium_for(s.cloud));
}

#[allow(clippy::too_many_arguments)]
fn drive(
    mut run: ResMut<Run>,
    mut commands: Commands,
    time: Res<Time>,
    diagnostics: Res<DiagnosticsStore>,
    mut settings: ResMut<OceanSettings>,
    mut sun: Single<(&mut Transform, &mut DirectionalLight), (With<Sun>, Without<MainCamera>)>,
    mut cam: Single<(&mut Transform, &mut Exposure), With<MainCamera>>,
    mut atmo: Single<(&mut Atmosphere, &mut GlobalTransform)>,
    mut media: ResMut<Assets<ScatteringMedium>>,
    mut island: Single<&mut Visibility, (With<IslandRoot>, Without<BoatSlot>, Without<UnderBox>)>,
    mut under: Single<&mut Visibility, (With<UnderBox>, Without<IslandRoot>, Without<BoatSlot>)>,
    mut boat: Single<(&mut Visibility, &mut Transform, &mut Boat), (With<BoatSlot>, Without<MainCamera>, Without<Sun>)>,
    mut ocean_vis: Query<(&Name, &mut Visibility), (Without<IslandRoot>, Without<BoatSlot>, Without<UnderBox>)>,
    mut exit: MessageWriter<AppExit>,
    textures: Res<OceanTextures>,
) {
    if run.done {
        return;
    }
    let s = run.scenes[run.index].clone();
    let (mut sun_tf, mut sun_light) = sun.into_inner();
    let (mut cam_tf, mut cam_exp) = cam.into_inner();
    let per_scene = match run.mode {
        Mode::Play => u32::MAX,
        Mode::Shoot => 130,
        Mode::Bench => 200,
        Mode::Verify => u32::MAX,
    };
    if run.frame == 0 {
        apply_scene(
            &s,
            &mut settings,
            &mut sun_tf,
            &mut sun_light,
            (&mut cam_tf, &mut cam_exp),
            &mut media,
            &mut atmo.0,
        );
        // Keep the camera outside the planet when it dives.
        let drop = if s.underwater { 60.0 } else { 0.0 };
        *atmo.1 = GlobalTransform::from_translation(-Vec3::Y * (atmo.0.inner_radius + drop));
        *island.as_mut() = if s.island { Visibility::Visible } else { Visibility::Hidden };
        *under.as_mut() = if s.underwater { Visibility::Visible } else { Visibility::Hidden };
        *boat.0 = if s.boat { Visibility::Visible } else { Visibility::Hidden };
        if s.boat {
            *boat.1 = Transform::from_xyz(0.0, 1.0, 0.0).with_rotation(Quat::from_rotation_y(0.3));
            boat.2.vel = Vec3::ZERO;
            boat.2.ang_vel = Vec3::ZERO;
            boat.2.heading = (s.wind_dir + 75.0).to_radians() * -1.0 + PI;
        }
        for (name, mut v) in &mut ocean_vis {
            if name.as_str() == "Ocean" && run.no_ocean {
                *v = Visibility::Hidden;
            }
        }
        if run.mode != Mode::Play {
            settings.time = s.t0;
        }
        println!("scene {} ({}/{})", s.name, run.index + 1, run.scenes.len());
    }
    if run.mode == Mode::Verify {
        settings.time = s.t0;
        if run.frame == 90 {
            commands
                .spawn(ReadbackOnce::texture(textures.disp.clone()))
                .observe(verify_callback);
        }
    } else if run.mode != Mode::Play {
        settings.time = s.t0 + run.frame as f32 * DT;
    } else if !run.paused {
        settings.time += time.delta_secs();
    }
    // The camera in boat scenes looks at the boat from a fixed spot beside its path.
    if s.boat && run.mode != Mode::Play {
        let target = boat.1.translation + Vec3::Y * 1.5;
        let pos = boat.1.translation + Vec3::new(9.0, 0.0, 11.0);
        cam_tf.translation = Vec3::new(pos.x, s.camera.y, pos.z);
        cam_tf.look_at(target, Vec3::Y);
    }

    // Collect timings after warm-up.
    if run.mode == Mode::Bench && run.frame >= 80 {
        let idx = run.index;
        run.times[idx].push(time.delta_secs() * 1000.0);
        for d in diagnostics.iter() {
            let p = d.path().to_string();
            if p.ends_with("elapsed_gpu") {
                if let Some(v) = d.value() {
                    let e = run.gpu.entry(format!("{}:{}", s.name, p)).or_insert((0.0, 0));
                    e.0 += v as f32;
                    e.1 += 1;
                }
            }
        }
    }

    if run.mode == Mode::Shoot && run.frame == 100 {
        if let Some(dir) = &run.out {
            let path = dir.join(format!("{:02}_{}.png", run.index + 1, s.name));
            if let Some(target) = &run.target {
                commands
                    .spawn(Screenshot::image(target.clone()))
                    .observe(save_to_disk(path));
            }
        }
    }

    run.frame += 1;
    if run.frame >= per_scene {
        run.frame = 0;
        run.index += 1;
        if run.index >= run.scenes.len() {
            run.done = true;
            if run.mode == Mode::Bench {
                report(&run);
            }
            exit.write(AppExit::Success);
        }
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as f32;
    if exp == 0 {
        sign * man * 2f32.powi(-24)
    } else {
        sign * (1.0 + man / 1024.0) * 2f32.powi(exp - 15)
    }
}

/// Reads the GPU displacement texture back and compares it with the CPU sea.
fn verify_callback(
    event: On<ReadbackComplete>,
    mut ocean: ResMut<Ocean>,
    settings: Res<OceanSettings>,
    mut exit: MessageWriter<AppExit>,
) {
    const N: usize = ocean::spectrum::N;
    let bytes = &event.data;
    println!("readback: {} bytes", bytes.len());
    let px = |layer: usize, x: usize, y: usize| -> Vec3 {
        let i = ((layer * N + y) * N + x) * 8;
        let h = |k: usize| f16_to_f32(u16::from_le_bytes([bytes[i + k * 2], bytes[i + k * 2 + 1]]));
        Vec3::new(h(0), h(1), h(2))
    };
    let sample = |p: Vec2| -> Vec3 {
        let mut sum = Vec3::ZERO;
        for c in 0..3 {
            let u = p / settings.lengths[c] * N as f32;
            let (fx, fy) = (u.x.floor(), u.y.floor());
            let (tx, ty) = (u.x - fx, u.y - fy);
            let ix = |v: f32| (v as i64).rem_euclid(N as i64) as usize;
            let a = px(c, ix(fx), ix(fy)).lerp(px(c, ix(fx + 1.0), ix(fy)), tx);
            let b = px(c, ix(fx), ix(fy + 1.0)).lerp(px(c, ix(fx + 1.0), ix(fy + 1.0)), tx);
            sum += a.lerp(b, ty);
        }
        sum
    };
    let gpu_height = |x: f32, z: f32| -> f32 {
        let target = Vec2::new(x, z);
        let mut p = target;
        for _ in 0..6 {
            let d = sample(p);
            p = target - Vec2::new(d.x, d.z);
        }
        sample(p).y
    };
    // Height statistics straight from the texture.
    let mut var = 0.0f64;
    for c in 0..3 {
        let (mut s, mut s2) = (0.0f64, 0.0f64);
        for y in 0..N {
            for x in 0..N {
                let h = px(c, x, y).y as f64;
                s += h;
                s2 += h * h;
            }
        }
        let n = (N * N) as f64;
        var += s2 / n - (s / n) * (s / n);
    }
    let hs_gpu = 4.0 * var.sqrt();
    let hs_formula = ocean::spectrum::significant_height(&settings.key());
    println!("significant wave height: texture {hs_gpu:.3} m, JONSWAP formula {hs_formula:.3} m");

    let t = settings.time;
    let (mut sum2, mut max_err, mut n) = (0.0f64, 0.0f32, 0);
    let mut rng = 12345u32;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng >> 8) as f32 / (1u32 << 24) as f32
    };
    for _ in 0..4000 {
        let (x, z) = (next() * 1000.0 - 500.0, next() * 1000.0 - 500.0);
        let g = gpu_height(x, z);
        let c = ocean.height_at(x, z, t) - settings.sea_level;
        let e = (g - c).abs();
        sum2 += (e * e) as f64;
        max_err = max_err.max(e);
        n += 1;
    }
    println!(
        "CPU vs GPU height over {n} points: rms error {:.4} m, max error {:.4} m",
        (sum2 / n as f64).sqrt(),
        max_err
    );
    exit.write(AppExit::Success);
}

fn report(run: &Run) {
    let mut all = Vec::new();
    for (i, t) in run.times.iter().enumerate() {
        let avg = t.iter().sum::<f32>() / t.len().max(1) as f32;
        println!("scene {}: {:.3} ms ({} frames)", run.scenes[i].name, avg, t.len());
        all.extend_from_slice(t);
    }
    let avg = all.iter().sum::<f32>() / all.len().max(1) as f32;
    let mut gpu: Vec<_> = run.gpu.iter().collect();
    gpu.sort_by(|a, b| a.0.cmp(b.0));
    for (k, (sum, n)) in gpu {
        println!("gpu {k}: {:.3} ms", sum / *n as f32);
    }
    println!("frame time average: {avg:.3} ms");
}

fn keys(keyboard: Res<ButtonInput<KeyCode>>, mut run: ResMut<Run>) {
    if run.mode != Mode::Play {
        return;
    }
    let digits = [
        KeyCode::Digit1,
        KeyCode::Digit2,
        KeyCode::Digit3,
        KeyCode::Digit4,
        KeyCode::Digit5,
        KeyCode::Digit6,
        KeyCode::Digit7,
    ];
    for (i, k) in digits.iter().enumerate() {
        if keyboard.just_pressed(*k) && i < run.scenes.len() {
            run.index = i;
            run.frame = 0;
        }
    }
    if keyboard.just_pressed(KeyCode::Space) {
        run.paused = !run.paused;
    }
    // In play mode `drive` applies a scene when frame is 0; make sure it ticks past 0 afterwards.
}

fn boats(
    run: Res<Run>,
    settings: Res<OceanSettings>,
    mut ocean: ResMut<Ocean>,
    mut boats: Query<(&mut Boat, &mut Transform, &Visibility)>,
) {
    for (mut b, mut tf, vis) in &mut boats {
        if *vis == Visibility::Hidden {
            continue;
        }
        let steps = 4;
        let dt = if run.mode == Mode::Play { 1.0 / 60.0 } else { DT } / steps as f32;
        for _ in 0..steps {
            step_boat(&mut b, &mut tf, &mut ocean, settings.time, dt);
        }
    }
}
