//! Capture a fixed ray-traced room to an offscreen sRGB image.
#[path = "solari_reference/filter.rs"]
mod filter;

use argh::FromArgs;
use bevy::{
    app::ScheduleRunnerPlugin,
    camera::{CameraMainTextureUsages, RenderTarget},
    diagnostic::DiagnosticsStore,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{Screenshot, ScreenshotCaptured},
    },
    solari::{
        pathtracer::{Pathtracer, PathtracerSamplesPerFrame, PathtracingPlugin},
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
    /// paths per pixel per reference update
    #[argh(option, default = "std::num::NonZeroU32::MIN")]
    samples_per_frame: std::num::NonZeroU32,
    /// capture exposed linear RGB to a Radiance HDR file
    #[argh(switch)]
    hdr: bool,
    /// harness-side spatial filter radius in pixels (0, 1 or 2)
    #[argh(option, default = "0")]
    filter_radius: u32,
    /// use reference renderer
    #[argh(switch)]
    reference: bool,
    /// report frame time
    #[argh(switch)]
    bench: bool,
    /// enable reservoir reuse
    #[argh(switch)]
    restir: bool,
    /// filter Solari lighting with the engine denoiser
    #[argh(switch)]
    denoise: bool,
    /// render at 1920 by 1080
    #[argh(switch)]
    full_hd: bool,
    /// also capture the preceding frame in the shoot directory
    #[argh(switch)]
    pair: bool,
    /// apply temporal anti-aliasing to the real-time result
    #[argh(switch)]
    taa: bool,
    /// temporal confidence limit
    #[argh(option)]
    cap: Option<f32>,
    /// maximum initial path length
    #[argh(option)]
    bounces: Option<u32>,
    /// direct samples per cache update
    #[argh(option)]
    cache_samples: Option<u32>,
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
    assert!(args.cap.is_none_or(|cap| cap.is_finite() && cap >= 1.0));
    assert!(args.bounces.is_none_or(|n| n > 0));
    assert!(args.cache_samples.is_none_or(|n| n > 0));
    if let Some(dir) = &args.shoot {
        std::fs::create_dir_all(dir).unwrap();
    }
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(bevy::render::RenderPlugin {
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
        SolariPlugins,
        RenderDiagnosticsPlugin,
    ));
    if args.reference {
        app.insert_resource(PathtracerSamplesPerFrame(args.samples_per_frame))
            .add_plugins(PathtracingPlugin);
    }
    assert!(args.filter_radius <= 2);
    if args.filter_radius > 0 {
        assert!(!args.reference, "Filter applies only to real-time captures");
        app.add_plugins(filter::SpatialFilter(args.filter_radius));
    }
    app.insert_resource(args)
        .add_systems(Startup, setup)
        .add_systems(Update, capture)
        .run();
}

fn setup(
    mut commands: Commands,
    args: Res<Args>,
    mut images: ResMut<Assets<Image>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let scene = args.scene.as_deref().unwrap();
    let target = images.add(Image::new_target_texture(
        if args.full_hd { 1920 } else { 320 },
        if args.full_hd { 1080 } else { 192 },
        if args.hdr {
            TextureFormat::Rgba16Float
        } else {
            TextureFormat::Rgba8UnormSrgb
        },
        None,
    ));
    let mut camera = commands.spawn((
        Camera3d::default(),
        RenderTarget::Image(target.clone().into()),
        Camera {
            clear_color: ClearColorConfig::Custom(Color::BLACK),
            ..default()
        },
        Transform::from_xyz(0., 1.65, 3.65).looking_at(Vec3::new(0., 1.35, -1.), Vec3::Y),
        CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        Msaa::Off,
    ));
    if args.hdr {
        camera.insert(bevy::core_pipeline::tonemapping::Tonemapping::None);
    }
    if args.reference {
        camera.insert(Pathtracer::default());
    } else {
        let mut light = SolariLighting {
            restir: args.restir,
            denoise: args.denoise,
            ..default()
        };
        if let Some(v) = args.cap {
            light.confidence_weight_cap = v;
        }
        if let Some(v) = args.bounces {
            light.max_bounces = v;
        }
        if let Some(v) = args.cache_samples {
            light.world_cache_direct_light_sample_count = v;
        }
        camera.insert(light);
        if args.taa {
            camera.insert(bevy::anti_alias::taa::TemporalAntiAliasing::default());
        }
    }
    commands.insert_resource(Target(target));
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
        emissive: LinearRgba::rgb(8500., 7000., 5500.),
        ..default()
    });
    let mut place = |mesh: &Handle<Mesh>,
                     mat: &Handle<StandardMaterial>,
                     position: [f32; 3],
                     size: [f32; 3]| {
        let mut entity = commands.spawn((
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_translation(position.into()).with_scale(size.into()),
        ));
        if !args.reference {
            entity.insert(Mesh3d(mesh.clone()));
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
                shadow_maps_enabled: false,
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
    mut tracer: Query<&mut Pathtracer>,
    mut frame: Local<u32>,
    mut start: Local<Option<Instant>>,
) {
    *frame += 1;
    if matches!(*frame, 65 | 66) {
        for mut settings in &mut tracer {
            settings.reset = *frame == 65;
        }
    }
    if *frame == 64 {
        *start = Some(Instant::now());
    }
    let preceding = args.pair && *frame + 1 == 64 + args.frames;
    if !preceding && *frame != 64 + args.frames {
        return;
    }
    if args.bench && !preceding {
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
    let hdr = args.hdr;
    let extension = if hdr { "hdr" } else { "png" };
    let path = args.shoot.as_ref().map(|dir| {
        dir.join(format!(
            "{}{}.{extension}",
            args.scene.as_deref().unwrap(),
            if preceding { "-previous" } else { "" }
        ))
    });
    commands.spawn(Screenshot::image(target.0.clone())).observe(
        move |event: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
            let image = event.image.clone().try_into_dynamic().unwrap();
            if hdr {
                let rgb = image.into_rgb32f();
                let mut low = f32::INFINITY;
                let mut high = f32::NEG_INFINITY;
                for &value in rgb.as_raw() {
                    assert!(value.is_finite(), "Nonfinite HDR channel");
                    low = low.min(value);
                    high = high.max(value);
                }
                assert!(high - low > 0.001, "Invalid flat HDR screenshot");
                println!("HDR channel range: {low:.5} to {high:.5}");
                if let Some(path) = path.as_ref() {
                    rgb.save(path).unwrap();
                }
                if !preceding {
                    exit.write(AppExit::Success);
                }
                return;
            }
            let rgb = image.into_rgb8();
            let (lo, hi) = rgb
                .pixels()
                .map(|p| p.0.iter().map(|&v| u16::from(v)).sum::<u16>())
                .fold((765, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
            assert!(hi - lo > 12, "Invalid flat screenshot");
            if let Some(path) = &path {
                rgb.save(path).unwrap();
            }
            if !preceding {
                exit.write(AppExit::Success);
            }
        },
    );
}
