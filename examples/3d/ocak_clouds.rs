//! Four deterministic volumetric cloud studies. Press 1 through 4 to change views.
use std::{collections::BTreeMap, path::PathBuf, time::Instant};

use bevy::{
    camera::{Exposure, RenderTarget},
    core_pipeline::tonemapping::Tonemapping,
    diagnostic::DiagnosticsStore,
    light::{
        atmosphere::ScatteringMedium, light_consts::lux, Atmosphere, AtmosphereEnvironmentMapLight,
        SunDisk,
    },
    mesh::VertexAttributeValues,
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
    abba: bool,
    block: usize,
    dir: Option<PathBuf>,
    target: Option<Handle<Image>>,
    start: Option<Instant>,
    seconds: f64,
    waiting: bool,
    clear: bool,
    sky_width: u32,
    gpu: BTreeMap<String, Vec<f64>>,
    gpu_by_view: [BTreeMap<String, Vec<f64>>; 4],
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
            bench: args.iter().any(|a| a == "--bench" || a == "--abba"),
            abba: args.iter().any(|a| a == "--abba"),
            clear: args.iter().any(|a| a == "--clear"),
            sky_width: args
                .iter()
                .position(|a| a == "--sky-width")
                .map_or(640, |i| {
                    args.get(i + 1)
                        .and_then(|v| v.to_str())
                        .and_then(|v| v.parse::<u32>().ok())
                        .expect("--sky-width requires a pixel count")
                        .clamp(128, 2048)
                }),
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

fn foothills() -> Mesh {
    let mut terrain = Plane3d::default()
        .mesh()
        .size(42000.0, 42000.0)
        .subdivisions(220)
        .build();
    if let Some(VertexAttributeValues::Float32x3(vertices)) =
        terrain.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    {
        for [x, y, z] in vertices {
            let distant = ((-*z - 1400.0) / 6500.0).clamp(0.0, 1.0);
            let mut height = 0.0;
            let mut p = Vec2::new(*x, *z) / 3900.0;
            for octave in 0..5 {
                height += (p.x.sin() * 0.58 + (p.y * 1.3 + p.x.sin()).cos() * 0.42).abs()
                    * 0.49_f32.powi(octave);
                p = Vec2::new(p.x * 1.67 - p.y * 1.24, p.x * 1.24 + p.y * 1.67) + Vec2::splat(1.7);
            }
            *y = height * distant * 930.0 - 20.0;
        }
    }
    terrain.compute_smooth_normals();
    terrain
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
        Mesh3d(meshes.add(foothills())),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.27, 0.31, 0.21),
            perceptual_roughness: 0.98,
            reflectance: 0.18,
            ..default()
        })),
    ));
    let mut camera = commands.spawn((
        Camera3d::default(),
        AtmosphereSettings {
            sky_view_lut_size: UVec2::new(study.sky_width, study.sky_width / 2),
            ..default()
        },
        AtmosphereEnvironmentMapLight::default(),
        Projection::Perspective(PerspectiveProjection {
            far: 90000.0,
            ..default()
        }),
        Exposure { ev100: 13.0 },
        Tonemapping::AcesFitted,
        Msaa::Off,
    ));
    if study.bench || study.dir.is_some() {
        let (width, height) = if study.bench {
            (1920, 1080)
        } else {
            (1280, 720)
        };
        let mut image =
            Image::new_target_texture(width, height, TextureFormat::Bgra8UnormSrgb, None);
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
    let (warmup, samples, blocks) = if study.abba {
        (24, 16, 16)
    } else {
        (64, 48, 1)
    };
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
                study.seconds * 1000.0 / (NAMES.len() * samples * blocks) as f64
            );
            for (name, samples) in &mut study.gpu {
                samples.sort_by(f64::total_cmp);
                let median = samples[samples.len() / 2];
                if name == "gpu_frame" {
                    println!("gpu frame: {median:.4} ms");
                } else {
                    println!("gpu pass {name}: {median:.4} ms");
                }
            }
            for (scene, passes) in NAMES.iter().zip(&mut study.gpu_by_view) {
                for (pass, samples) in passes {
                    samples.sort_by(f64::total_cmp);
                    println!("view {scene} {pass}: {:.4} ms", samples[samples.len() / 2]);
                }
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
        let cloudy = if study.abba {
            matches!(study.block % 4, 1 | 2)
        } else {
            !study.clear
        };
        settings.clouds = cloudy.then(|| CloudLayer {
            coverage,
            cloud_type: kind,
            seed: [99, 57, 13, 57][study.view],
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
    if study.frame == warmup {
        study.start = Some(Instant::now());
    }
    if study.frame > warmup {
        for d in diagnostics.iter() {
            if let Some(name) = d
                .path()
                .as_str()
                .strip_prefix("render/")
                .and_then(|s| s.strip_suffix("/elapsed_gpu"))
                && let Some(value) = d.value()
            {
                study.gpu.entry(name.to_string()).or_default().push(value);
                if matches!(
                    name,
                    "gpu_frame" | "atmosphere_luts" | "render_sky" | "main_opaque_pass_3d"
                ) {
                    let view = study.view;
                    study.gpu_by_view[view]
                        .entry(name.to_string())
                        .or_default()
                        .push(value);
                }
            }
        }
    }
    if study.frame < warmup + samples {
        return;
    }
    study.seconds += study.start.unwrap().elapsed().as_secs_f64();
    if study.abba {
        let view = study.view;
        let block = study.block;
        for (pass, mut values) in core::mem::take(&mut study.gpu_by_view[view]) {
            values.sort_by(f64::total_cmp);
            println!(
                "block {} {block} {pass}: {:.4} ms",
                NAMES[view],
                values[values.len() / 2]
            );
        }
        study.block = (block + 1) % blocks;
        study.frame = 0;
        if study.block != 0 {
            return;
        }
    }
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
