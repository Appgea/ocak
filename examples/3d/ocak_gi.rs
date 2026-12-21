//! Raster probe lighting in the Solari reference rooms.
use argh::FromArgs;
use bevy::{
    app::ScheduleRunnerPlugin,
    camera::{CameraMainTextureUsages, Hdr, RenderTarget},
    diagnostic::DiagnosticsStore,
    pbr::software_probes::{ProbeGeometry, SoftwareProbePlugin, SoftwareProbeVolume},
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{TextureFormat, TextureUsages},
        settings::{WgpuFeatures, WgpuSettings},
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    solari::{
        pathtracer::{Pathtracer, PathtracingPlugin},
        prelude::*,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::{path::PathBuf, time::Instant};

/// Render one fixed Solari view.
#[derive(Resource, FromArgs)]
struct Args {
    /// window, panels or metal
    #[argh(option)]
    scene: Option<String>,
    /// output directory
    #[argh(option)]
    shoot: Option<PathBuf>,
    /// update frames after startup warmup
    #[argh(option, default = "128")]
    frames: u32,
    /// disable probe lighting
    #[argh(switch)]
    no_gi: bool,
    /// run stock Solari lighting
    #[argh(switch)]
    solari: bool,
    /// run the hardware path tracer
    #[argh(switch)]
    reference: bool,
    /// measure at 1920 by 1080
    #[argh(switch)]
    full_hd: bool,
    /// report frame time
    #[argh(switch)]
    bench: bool,
}

#[derive(Resource)]
struct Target(Handle<Image>);

fn main() {
    let args: Args = argh::from_env();
    let Some(scene) = args.scene.as_deref() else {
        for scene in ["window", "panels", "metal"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(std::env::args_os().skip(1))
                .args(["--scene", scene])
                .status()
                .unwrap();
            assert!(status.success(), "Capture failed for {scene}");
        }
        return;
    };
    assert!(matches!(scene, "window" | "panels" | "metal"));
    assert!(
        args.bench || args.shoot.is_some(),
        "Specify --bench or --shoot DIR"
    );
    assert!((1..=1_000_000).contains(&args.frames));
    if let Some(dir) = &args.shoot {
        std::fs::create_dir_all(dir).unwrap();
    }
    let rt = args.solari || args.reference;
    assert!(!(args.reference && args.solari || args.no_gi && rt));
    let settings = if rt {
        WgpuSettings {
            features: SolariPlugins::required_wgpu_features(),
            ..default()
        }
    } else {
        WgpuSettings {
            disabled_features: Some(WgpuFeatures::EXPERIMENTAL_RAY_QUERY),
            ..default()
        }
    };
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(bevy::render::RenderPlugin {
                render_creation: settings.into(),
                synchronous_pipeline_compilation: true,
                ..default()
            })
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .disable::<WinitPlugin>(),
    )
    .add_plugins((
        ScheduleRunnerPlugin::run_loop(std::time::Duration::ZERO),
        RenderDiagnosticsPlugin,
    ));
    if rt {
        app.add_plugins(SolariPlugins);
    }
    if args.reference {
        app.add_plugins(PathtracingPlugin);
    }
    if !rt && !args.no_gi {
        app.add_plugins(SoftwareProbePlugin);
    }
    app.insert_resource(bevy::light::GlobalAmbientLight::NONE);
    app.insert_resource(args)
        .add_systems(Startup, setup)
        .add_systems(Update, capture)
        .run();
}

fn setup(
    mut commands: Commands,
    args: Res<Args>,
    device: Res<bevy::render::renderer::RenderDevice>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    assert_eq!(
        device
            .features()
            .contains(WgpuFeatures::EXPERIMENTAL_RAY_QUERY),
        args.reference || args.solari
    );
    let scene = args.scene.as_deref().unwrap();
    let target = images.add(Image::new_target_texture(
        if args.full_hd { 1920 } else { 320 },
        if args.full_hd { 1080 } else { 192 },
        TextureFormat::Rgba8UnormSrgb,
        None,
    ));
    let mut camera = commands.spawn((
        Hdr,
        Camera3d::default(),
        RenderTarget::Image(target.clone().into()),
        Camera {
            clear_color: ClearColorConfig::Custom(Color::BLACK),
            ..default()
        },
        Transform::from_xyz(0., 1.65, 3.65).looking_at(Vec3::new(0., 1.35, -1.), Vec3::Y),
        Msaa::Off,
    ));
    if args.reference || args.solari {
        camera.insert(CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING));
        if args.reference {
            camera.insert(Pathtracer::default());
        } else {
            camera.insert(SolariLighting::default());
        }
    }
    commands.insert_resource(Target(target));
    if !(args.no_gi || args.reference || args.solari) {
        commands.spawn((
            SoftwareProbeVolume::room(&mut images),
            Transform::from_xyz(0., 2., 0.).with_scale(Vec3::new(8.02, 4.02, 8.02)),
        ));
    }
    let cube = meshes.add(
        Cuboid::default()
            .mesh()
            .build()
            .with_generated_tangents()
            .unwrap(),
    );
    let sphere = meshes.add(
        Sphere::new(1.)
            .mesh()
            .uv(48, 32)
            .with_generated_tangents()
            .unwrap(),
    );
    let plaster = materials.add(Color::srgb(0.76, 0.73, 0.68));
    let blue = materials.add(Color::srgb(0.22, 0.45, 0.60));
    let copper = materials.add(StandardMaterial {
        base_color: Color::srgb(0.94, 0.65, 0.43),
        metallic: if scene == "metal" { 1. } else { 0. },
        perceptual_roughness: 0.17,
        ..default()
    });
    let panel = materials.add(StandardMaterial {
        emissive_exposure_weight: 1.,
        emissive: LinearRgba::rgb(8500., 7000., 5500.),
        ..default()
    });
    let mut place = |mesh: &Handle<Mesh>,
                     mat: &Handle<StandardMaterial>,
                     position: [f32; 3],
                     size: [f32; 3]| {
        let mut entity = commands.spawn((
            if mesh == &sphere {
                ProbeGeometry::Ellipsoid { radii: Vec3::ONE }
            } else {
                ProbeGeometry::Box {
                    half_size: Vec3::splat(0.5),
                }
            },
            MeshMaterial3d(mat.clone()),
            Transform::from_translation(position.into()).with_scale(size.into()),
        ));
        if !args.reference {
            entity.insert(Mesh3d(mesh.clone()));
        }
        if args.reference || args.solari {
            entity.insert(RaytracingMesh3d(mesh.clone()));
        }
    };
    let floor = if scene == "metal" { &copper } else { &plaster };
    place(&cube, floor, [0., -0.1, 0.], [8., 0.2, 8.]);
    for (pos, size) in [
        ([0., 4.1, 0.], [8., 0.2, 8.]),
        ([0., 2., -4.1], [8., 4., 0.2]),
        ([0., 2., 4.1], [8., 4., 0.2]),
        ([4.1, 2., 0.], [0.2, 4., 8.]),
    ] {
        place(&cube, &plaster, pos, size);
    }
    if scene == "window" {
        for (pos, size) in [
            ([-4.1, 0.6, 0.], [0.2, 1.2, 8.]),
            ([-4.1, 3.8, 0.], [0.2, 0.4, 8.]),
            ([-4.1, 2.4, -2.5], [0.2, 2.4, 3.]),
            ([-4.1, 2.4, 2.5], [0.2, 2.4, 3.]),
        ] {
            place(&cube, &blue, pos, size);
        }
    } else {
        place(&cube, &blue, [-4.1, 2., 0.], [0.2, 4., 8.]);
        place(&cube, &panel, [-1.4, 3.92, -0.5], [2., 0.08, 1.4]);
        place(&cube, &panel, [2., 2.8, -3.96], [1., 0.5, 0.08]);
    }
    place(&sphere, &copper, [-0.8, 0.9, -1.], [0.9; 3]);
    place(&cube, &blue, [1., 0.45, -1.9], [1., 0.9, 1.]);
    place(&sphere, &copper, [1., 1.35, -1.9], [0.45; 3]);
    if scene == "window" {
        commands.spawn((
            DirectionalLight {
                illuminance: 45000.,
                shadow_maps_enabled: true,
                ..default()
            },
            Transform::default().looking_to(Vec3::new(1., -0.38, -0.45), Vec3::Y),
        ));
    }
}

fn capture(
    mut commands: Commands,
    target: Res<Target>,
    args: Res<Args>,
    diagnostics: Res<DiagnosticsStore>,

    mut frame: Local<u32>,
    mut start: Local<Option<Instant>>,
) {
    *frame += 1;
    if *frame == 64 {
        *start = Some(Instant::now());
    }
    if *frame != 64 + args.frames {
        return;
    }
    if args.bench {
        println!(
            "frame time average: {:.4} ms",
            start.unwrap().elapsed().as_secs_f64() * 1000. / f64::from(args.frames)
        );
        for d in diagnostics
            .iter()
            .filter(|d| d.path().as_str().ends_with("/elapsed_gpu"))
        {
            let mut values: Vec<_> = d.values().copied().collect();
            values.sort_by(f64::total_cmp);
            if let Some(v) = values.get(values.len() / 2) {
                println!("gpu {} {:.6} ms", d.path(), v);
            }
        }
    }
    let path = args
        .shoot
        .as_ref()
        .map(|dir| dir.join(format!("{}.png", args.scene.as_deref().unwrap())));
    commands.spawn(Screenshot::image(target.0.clone())).observe(
        move |event: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
            let image = event.image.clone().try_into_dynamic().unwrap();
            let rgb = image.into_rgb8();
            let (lo, hi) = rgb
                .pixels()
                .map(|p| p.0.iter().map(|&v| u16::from(v)).sum::<u16>())
                .fold((765, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
            assert!(hi - lo > 12, "Invalid flat screenshot");
            if let Some(path) = &path {
                rgb.save(path).unwrap();
            }
            exit.write(AppExit::Success);
        },
    );
}
