//! Four deterministic volumetric cloud studies. Press 1 through 4 to change views.
use std::{path::PathBuf, time::Instant};

use bevy::{
    camera::{Exposure, RenderTarget},
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::DiagnosticsStore,
    light::{atmosphere::ScatteringMedium, light_consts::lux, Atmosphere, SunDisk},
    pbr::{AtmosphereSettings, CloudLayer},
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
        RenderPlugin,
    },
};

const NAMES: [&str; 4] = ["noon-cumulus", "golden-hour", "overcast", "through-a-gap"];

#[derive(Resource, Default)]
struct Study {
    view: usize,
    frame: usize,
    bench: bool,
    dir: Option<PathBuf>,
    target: Option<Handle<Image>>,
    start: Option<Instant>,
    seconds: f64,
    waiting: bool,
    clear: bool,
    gpu: Vec<f64>,
}

fn main() {
    let args: Vec<_> = std::env::args_os().collect();
    let dir = args
        .iter()
        .position(|a| a == "--shoot")
        .map(|i| PathBuf::from(args.get(i + 1).expect("--shoot requires a directory")));
    if let Some(dir) = &dir {
        std::fs::create_dir_all(dir).unwrap();
    }
    App::new()
        .insert_resource(Study {
            dir,
            bench: args.iter().any(|a| a == "--bench"),
            clear: args.iter().any(|a| a == "--clear"),
            ..default()
        })
        .add_plugins(DefaultPlugins.set(RenderPlugin {
            synchronous_pipeline_compilation: true,
            ..default()
        }))
        .add_plugins(RenderDiagnosticsPlugin)
        .add_systems(Startup, setup)
        .add_systems(Update, run)
        .run();
}

fn setup(
    mut commands: Commands,
    mut media: ResMut<Assets<ScatteringMedium>>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut study: ResMut<Study>,
) {
    commands.spawn(Atmosphere::earth(
        media.add(ScatteringMedium::earth(256, 256)),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: lux::RAW_SUNLIGHT,
            ..default()
        },
        SunDisk::EARTH,
    ));
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(80000.0, 80000.0))),
        MeshMaterial3d(materials.add(Color::srgb(0.27, 0.31, 0.21))),
    ));
    let mut camera = commands.spawn((
        Camera3d::default(),
        AtmosphereSettings::default(),
        Exposure { ev100: 13.0 },
        Tonemapping::AcesFitted,
        Msaa::Off,
    ));
    if study.bench || study.dir.is_some() {
        let mut image = Image::new_target_texture(1920, 1080, TextureFormat::Bgra8UnormSrgb, None);
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let handle = images.add(image);
        camera.insert(RenderTarget::Image(handle.clone().into()));
        study.target = Some(handle);
    }
}

fn run(
    mut commands: Commands,
    mut study: ResMut<Study>,
    mut camera: Single<(&mut AtmosphereSettings, &mut Transform), With<Camera3d>>,
    mut sun: Single<&mut Transform, (With<DirectionalLight>, Without<Camera3d>)>,
    keyboard: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    diagnostics: Res<DiagnosticsStore>,
    mut exit: MessageWriter<AppExit>,
) {
    if study.waiting {
        return;
    }
    let automatic = study.target.is_some();
    if !automatic {
        for (i, key) in [
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
        ]
        .into_iter()
        .enumerate()
        {
            if keyboard.just_pressed(key) {
                study.view = i;
                study.frame = 0;
            }
        }
    }
    if study.view == NAMES.len() {
        if study.bench {
            println!(
                "frame time average: {:.4} ms",
                study.seconds * 1000.0 / (4.0 * 48.0)
            );
            if !study.gpu.is_empty() {
                study.gpu.sort_by(f64::total_cmp);
                println!("GPU frame median: {:.4} ms", study.gpu[study.gpu.len() / 2]);
            }
        }
        exit.write(AppExit::Success);
        return;
    }
    if study.frame == 0 {
        let (coverage, kind, pitch, azimuth, elevation) = [
            (0.56, 0.94, 0.28, 1.3, 1.02),
            (0.54, 0.8, 0.19, 0.07, 0.12),
            (0.98, 0.30, 0.20, -0.6, 0.62),
            (0.49, 0.96, 1.12, -1.7, 0.84),
        ][study.view];
        let (settings, transform) = &mut *camera;
        settings.clouds = (!study.clear).then(|| CloudLayer {
            coverage,
            cloud_type: kind,
            seed: 41,
            ..default()
        });
        **transform = Transform::from_xyz(0.0, 42.0, 0.0)
            .looking_to(Vec3::new(0.0, f32::tan(pitch), -1.0), Vec3::Y);
        **sun = Transform::from_translation(Vec3::new(
            f32::sin(azimuth) * f32::cos(elevation),
            f32::sin(elevation),
            -f32::cos(azimuth) * f32::cos(elevation),
        ))
        .looking_at(Vec3::ZERO, Vec3::Y);
    }
    if !automatic {
        if let Some(c) = &mut camera.0.clouds {
            c.time = time.elapsed_secs();
        }
        study.frame = 1;
        return;
    }
    study.frame += 1;
    if study.frame == 64 {
        study.start = Some(Instant::now());
    }
    if study.frame > 64 {
        for d in diagnostics
            .iter()
            .filter(|d| d.path().as_str() == "render/gpu_frame/elapsed_gpu")
        {
            if let Some(value) = d.value() {
                study.gpu.push(value);
            }
        }
    }
    if study.frame < 112 {
        return;
    }
    study.seconds += study.start.unwrap().elapsed().as_secs_f64();
    if let Some(dir) = &study.dir {
        let path = dir.join(format!("{}.png", NAMES[study.view]));
        commands
            .spawn(Screenshot::image(study.target.clone().unwrap()))
            .observe(save_to_disk(path))
            .observe(|_: On<ScreenshotCaptured>, mut study: ResMut<Study>| {
                study.waiting = false;
            });
        study.waiting = true;
    }
    study.view += 1;
    study.frame = 0;
}
