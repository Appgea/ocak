use bevy::{
    camera::{CameraMainTextureUsages, RenderTarget},
    diagnostic::DiagnosticsStore,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{PipelineCache, PollType, TextureFormat, TextureUsages},
        renderer::{RenderAdapterInfo, RenderDevice},
        view::screenshot::{Screenshot, ScreenshotCaptured},
        RenderApp, RenderPlugin,
    },
    solari::prelude::{RaytracingMesh3d, SolariLighting, SolariPlugins},
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::{collections::BTreeMap, path::PathBuf, time::Instant};

fn main() {
    let mut args = std::env::args_os().skip(1);
    let mut bench = false;
    let mut shots = None;
    let mut raster = false;
    let mut cache_dir: Option<PathBuf> = None;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--bench") => bench = true,
            Some("--shoot") => shots = Some(PathBuf::from(args.next().expect("--shoot needs DIR"))),
            Some("--raster") => raster = true,
            Some("--cache-dir") => {
                cache_dir = Some(PathBuf::from(args.next().expect("--cache-dir needs DIR")))
            },
            _ => panic!("expected --bench, --shoot DIR, --raster or --cache-dir"),
        }
    }
    assert!(bench || shots.is_some(), "use --bench or --shoot DIR");
    // The wgpu pipeline cache lives in this folder (Vulkan only); no folder,
    // nothing is read or written.
    if let Some(dir) = &cache_dir {
        // SAFETY: no other thread exists yet in `main`.
        unsafe { std::env::set_var(bevy::render::render_resource::PIPELINE_CACHE_DIR_ENV, dir) };
    }
    let mut app = App::new();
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
    );
    if !raster {
        app.add_plugins(SolariPlugins);
    }
    app.add_plugins(RenderDiagnosticsPlugin);
    app.finish();
    app.cleanup();
    let world = app.world_mut();
    let info = world.resource::<RenderAdapterInfo>();
    println!("gpu adapter: {} ({:?})", info.name, info.backend);
    let device = world.resource::<RenderDevice>().clone();
    assert!(
        raster
            || device
                .features()
                .contains(SolariPlugins::required_wgpu_features()),
        "backend lacks required Solari features"
    );
    let target = setup_scene(world, raster);
    for _ in 0..96 {
        update(&mut app, &device);
    }
    if bench {
        let cache = app
            .sub_app(RenderApp)
            .world()
            .resource::<PipelineCache>();
        let (shaders, pipelines) = cache.creation_time();
        println!("pipelines created: {}", cache.pipelines().count());
        println!(
            "shader module creation: {:.1} ms",
            shaders.as_secs_f64() * 1000.
        );
        println!(
            "pipeline creation: {:.1} ms",
            pipelines.as_secs_f64() * 1000.
        );
        measure(&mut app, &device, raster);
    }
    // Keep running so the pipeline cache file can be written: it happens once
    // creating has been quiet for five seconds (see bevy_render).
    if cache_dir.is_some() && bench {
        let start = std::time::Instant::now();
        while start.elapsed() < std::time::Duration::from_secs(7) {
            update(&mut app, &device);
        }
    }
    if let Some(dir) = shots {
        capture(&mut app, &device, target, dir);
    }
}

fn setup_scene(world: &mut World, raster: bool) -> Handle<Image> {
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            384,
            240,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let mut camera = world.spawn((
        Camera3d::default(),
        RenderTarget::from(target.clone()),
        Msaa::Off,
        Transform::from_xyz(4., 3., 5.).looking_at(Vec3::new(0., 0.6, 0.), Vec3::Y),
    ));
    if !raster {
        camera.insert((
            SolariLighting::default(),
            CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        ));
    }
    for (size, pos, color) in [
        (
            Vec3::new(9., 0.2, 9.),
            Vec3::new(0., -0.1, 0.),
            Color::srgb(0.65, 0.6, 0.54),
        ),
        (
            Vec3::new(1.4, 2., 1.),
            Vec3::new(-1., 1., 0.),
            Color::srgb(0.78, 0.2, 0.12),
        ),
        (
            Vec3::ONE,
            Vec3::new(0.9, 0.5, 0.3),
            Color::srgb(0.12, 0.42, 0.72),
        ),
    ] {
        let mesh = Cuboid::from_size(size)
            .mesh()
            .build()
            .with_generated_tangents()
            .unwrap();
        let mesh = world.resource_mut::<Assets<Mesh>>().add(mesh);
        let material = world.resource_mut::<Assets<StandardMaterial>>().add(color);
        let mut entity = world.spawn((
            Mesh3d(mesh.clone()),
            MeshMaterial3d(material),
            Transform::from_translation(pos),
        ));
        if !raster {
            entity.insert(RaytracingMesh3d(mesh));
        }
    }
    world.spawn((
        DirectionalLight {
            illuminance: 18000.,
            shadow_maps_enabled: raster,
            ..default()
        },
        Transform::from_xyz(3., 6., 2.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    target
}

fn update(app: &mut App, device: &RenderDevice) {
    app.update();
    device
        .wgpu_device()
        .poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
}

fn measure(app: &mut App, device: &RenderDevice, raster: bool) {
    let mut samples = BTreeMap::<String, Vec<f64>>::new();
    let mut last = BTreeMap::new();
    let start = Instant::now();
    for _ in 0..96 {
        update(app, device);
        for diag in app.world().resource::<DiagnosticsStore>().iter() {
            let Some(path) = diag
                .path()
                .as_str()
                .strip_prefix("render/")
                .and_then(|p| p.strip_suffix("/elapsed_gpu"))
            else {
                continue;
            };
            if let Some(m) = diag.measurement() {
                if last.insert(path.to_owned(), m.time) != Some(m.time) {
                    samples.entry(path.to_owned()).or_default().push(m.value);
                }
            }
        }
    }
    println!(
        "frame time average: {:.4} ms",
        start.elapsed().as_secs_f64() * 1000. / 96.
    );
    assert!(
        samples.contains_key("gpu_frame"),
        "no hardware GPU frame measurements"
    );
    assert!(
        raster || samples.keys().any(|p| p.contains("solari_lighting")),
        "no Solari timings"
    );
    for (path, mut values) in samples {
        values.sort_by(f64::total_cmp);
        let median = (values[values.len() / 2] + values[(values.len() - 1) / 2]) * 0.5;
        if path == "gpu_frame" {
            println!("gpu frame: {median:.5} ms");
            println!("gpu frame samples: {}", values.len());
        } else {
            println!("gpu pass {path}: {median:.5} ms");
        }
    }
}

fn capture(app: &mut App, device: &RenderDevice, target: Handle<Image>, dir: PathBuf) {
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("blocks.png");
    let (send, done) = std::sync::mpsc::channel();
    app.world_mut().spawn(Screenshot::image(target)).observe(
        move |event: On<ScreenshotCaptured>| {
            event
                .image
                .clone()
                .try_into_dynamic()
                .unwrap()
                .to_rgb8()
                .save(&path)
                .unwrap();
            send.send(()).unwrap();
        },
    );
    for _ in 0..120 {
        update(app, device);
        if done.try_recv().is_ok() {
            return;
        }
    }
    panic!("offscreen screenshot timed out");
}
