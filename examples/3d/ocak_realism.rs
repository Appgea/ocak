//! Offscreen daylight comparison. Run with --stock, --raster or the automatic preset.
use bevy::{
    camera::RenderTarget,
    diagnostic::{DiagnosticPath, DiagnosticsStore},
    mesh::Indices,
    pbr::software_probes::{ProbeGeometry, SoftwareProbeVolume},
    prelude::*,
    realism::RealismPlugin,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{PollType, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
        RenderPlugin,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::{path::PathBuf, time::Instant};

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let shoot = args
        .iter()
        .position(|a| a == "--shoot")
        .map(|i| PathBuf::from(args.get(i + 1).expect("--shoot needs a directory")));
    if let Some(dir) = &shoot {
        std::fs::create_dir_all(dir).unwrap();
    }
    let stock = args.iter().any(|a| a == "--stock");
    let mut app = App::new();
    #[cfg(all(feature = "dlss", not(feature = "force_disable_dlss")))]
    app.insert_resource(bevy::anti_alias::dlss::DlssProjectId(
        bevy_asset::uuid::uuid!("3fbb592a-6c39-4364-b6fc-14e94e4a8656"),
    ));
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
    .add_systems(Startup, courtyard);
    if stock {
        app.world_mut().spawn((
            DirectionalLight::default(),
            Transform::from_xyz(-4., 6., 3.).looking_at(Vec3::ZERO, Vec3::Y),
        ));
    } else {
        let use_probes = args.iter().any(|a| a == "--probes");
        if use_probes {
            app.add_systems(Startup, courtyard_probes);
        }
        app.add_plugins(if use_probes {
            RealismPlugin::RasterProbes
        } else if args.iter().any(|a| a == "--raster") {
            RealismPlugin::Raster
        } else {
            RealismPlugin::Auto
        });
    }
    app.finish();
    app.cleanup();
    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            640,
            360,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let camera = app
        .world_mut()
        .spawn((Camera3d::default(), RenderTarget::from(target.clone())))
        .id();
    let gpu = DiagnosticPath::new("render/gpu_frame/elapsed_gpu");
    let mut samples = Vec::new();
    let mut last_time = None;
    let mut elapsed = 0.0;
    for (name, eye, aim) in [
        ("courtyard", Vec3::new(8., 4., 11.), Vec3::new(0., 1.4, 0.)),
        ("arcade", Vec3::new(3.2, 1.7, 6.), Vec3::new(-2., 1.4, -3.)),
    ] {
        app.world_mut()
            .entity_mut(camera)
            .insert(Transform::from_translation(eye).looking_at(aim, Vec3::Y));
        for _ in 0..48 {
            frame(&mut app);
        }
        let start = Instant::now();
        for _ in 0..48 {
            frame(&mut app);
            if let Some(reading) = app
                .world()
                .resource::<DiagnosticsStore>()
                .get(&gpu)
                .and_then(|d| d.measurement())
                && last_time != Some(reading.time)
            {
                samples.push(reading.value);
                last_time = Some(reading.time);
            }
        }
        elapsed += start.elapsed().as_secs_f64();
        if let Some(dir) = &shoot {
            let path = dir.join(format!("{name}.png"));
            let (done, captured) = std::sync::mpsc::sync_channel(1);
            app.world_mut()
                .spawn(Screenshot::image(target.clone()))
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
            let deadline = Instant::now() + std::time::Duration::from_secs(60);
            while captured.try_recv().is_err() {
                assert!(Instant::now() < deadline, "screenshot timed out");
                frame(&mut app);
            }
        }
    }
    println!("frame time average: {:.3} ms", elapsed * 1000. / 96.);
    if !samples.is_empty() {
        samples.sort_by(f64::total_cmp);
        println!("GPU frame median: {:.3} ms", samples[samples.len() / 2]);
    }
    println!(
        "Solari active: {}",
        app.world()
            .get::<bevy::solari::prelude::SolariLighting>(camera)
            .is_some()
    );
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

fn solid(mut mesh: Mesh) -> Mesh {
    mesh.generate_tangents().unwrap();
    let indices = mesh.indices().unwrap().iter().map(|i| i as u32).collect();
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

fn courtyard_probes(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    commands.spawn((
        SoftwareProbeVolume::room(&mut images),
        Transform::from_xyz(-1., 2., 0.).with_scale(Vec3::new(16., 5., 18.)),
    ));
}

fn courtyard(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let block = meshes.add(solid(Cuboid::default().mesh().build()));
    let sphere = meshes.add(solid(Sphere::new(1.).mesh().uv(48, 32)));
    let stone = materials.add(Color::srgb(0.69, 0.61, 0.51));
    let clay = materials.add(Color::srgb(0.58, 0.24, 0.14));
    let mut slab = |position, size, material: &Handle<StandardMaterial>| {
        commands.spawn((
            ProbeGeometry::Box {
                half_size: Vec3::splat(0.5),
            },
            Mesh3d(block.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(position).with_scale(size),
        ));
    };
    slab(Vec3::new(0., -0.15, 0.), Vec3::new(38., 0.3, 36.), &stone);
    slab(Vec3::new(-5., 2., -1.), Vec3::new(0.4, 4., 13.), &clay);
    slab(Vec3::new(-3.3, 4., -1.), Vec3::new(4., 0.35, 13.), &stone);
    for z in -2..=2 {
        slab(
            Vec3::new(-1.6, 2., z as f32 * 2.8),
            Vec3::new(0.48, 4., 0.48),
            &stone,
        );
    }
    for (i, (metal, rough)) in [(0., 0.85), (1., 0.18), (0., 0.24)].into_iter().enumerate() {
        commands.spawn((
            ProbeGeometry::Ellipsoid { radii: Vec3::ONE },
            Mesh3d(sphere.clone()),
            MeshMaterial3d(materials.add(StandardMaterial {
                base_color: Color::srgb(0.70, 0.46, 0.28),
                metallic: metal,
                perceptual_roughness: rough,
                ..default()
            })),
            Transform::from_xyz(0.5, 1., i as f32 * 2.6 - 2.6),
        ));
    }
}
