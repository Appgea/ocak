//! Offscreen comparison of a coastal scan rendered with meshlets or whole-mesh LODs.
use anyhow::{ensure, Result};
use bevy::{
    app::PluginsState,
    asset::UntypedAssetId,
    camera::{CameraMainTextureUsages, RenderTarget},
    diagnostic::DiagnosticsStore,
    gltf::GltfAssetLabel,
    pbr::experimental::meshlet::{MeshletMesh, MeshletMesh3d, MeshletPlugin},
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{PollType, TextureFormat, TextureUsages},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
        RenderPlugin,
    },
    solari::prelude::{RaytracingMesh3d, SolariLighting, SolariPlugins},
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    time::{Duration, Instant},
};

const SOURCE: &str = "ocak_meshlets/coast_land_rocks_02.gltf";
const VIEWS: [(&str, Vec3, Vec3); 2] = [
    ("field", Vec3::new(14., 9., 16.), Vec3::new(-1., 0., -15.)),
    (
        "detail",
        Vec3::new(2.4, 1.65, 3.8),
        Vec3::new(0., 0.55, -1.),
    ),
];

fn tick(app: &mut App) -> Result<()> {
    app.update();
    if let Some(exit) = app.should_exit() {
        anyhow::bail!("renderer requested exit: {exit:?}");
    }
    app.world()
        .resource::<RenderDevice>()
        .wgpu_device()
        .poll(PollType::Wait {
            submission_index: None,
            timeout: Some(Duration::from_secs(60)),
        })?;
    Ok(())
}

fn main() -> Result<()> {
    let mut regular = false;
    let mut solari = false;
    let mut daylight = false;
    let mut shots = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--regular" => regular = true,
            "--solari" => solari = true,
            "--daylight" => daylight = true,
            "--bench" => (),
            "--shoot" => {
                shots =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        anyhow::anyhow!("--shoot needs a directory")
                    })?))
            }
            _ => anyhow::bail!("unknown argument {arg}"),
        }
    }
    if let Some(dir) = &shots {
        std::fs::create_dir_all(dir)?;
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
    app.add_plugins(RenderDiagnosticsPlugin);
    if solari {
        app.add_plugins(SolariPlugins);
    }
    if !regular {
        app.add_plugins(MeshletPlugin {
            cluster_buffer_slots: 1 << 20,
        });
    }
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();

    let world = app.world_mut();
    let server = world.resource::<AssetServer>().clone();
    let target = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            1920,
            1080,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let camera = world
        .spawn((
            Camera3d::default(),
            Msaa::Off,
            RenderTarget::Image(target.clone().into()),
            Transform::default(),
        ))
        .id();
    if solari {
        world.entity_mut(camera).insert((
            SolariLighting::default(),
            CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        ));
    }
    world.insert_resource(ClearColor(Color::srgb(0.52, 0.65, 0.75)));
    world.insert_resource(GlobalAmbientLight {
        brightness: 550.,
        ..default()
    });
    world.spawn((
        DirectionalLight {
            illuminance: if daylight {
                bevy::light::light_consts::lux::FULL_DAYLIGHT
            } else {
                22000.
            },
            shadow_maps_enabled: daylight,
            ..default()
        },
        Transform::from_xyz(-6., 5., 2.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let diffuse: Handle<Image> =
        server.load("ocak_meshlets/textures/coast_land_rocks_02_diff_1k.jpg");
    let mut required = vec![UntypedAssetId::from(diffuse.id())];
    let material = world
        .resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color_texture: Some(diffuse),
            perceptual_roughness: 0.88,
            ..default()
        });
    let lods = regular.then(|| {
        [SOURCE, "ocak_meshlets/mid.glb", "ocak_meshlets/far.glb"].map(|file| {
            let handle: Handle<Mesh> = server.load(
                GltfAssetLabel::Primitive {
                    mesh: 0,
                    primitive: 0,
                }
                .from_asset(file),
            );
            required.push(handle.id().into());
            handle
        })
    });
    let baked = (!regular).then(|| {
        let handle: Handle<MeshletMesh> =
            server.load("ocak_meshlets/coast_land_rocks_02.meshlet_mesh");
        required.push(handle.id().into());
        handle
    });
    // Solari traces regular mesh geometry. Share the far LOD for secondary rays.
    let proxy = solari.then(|| {
        let handle: Handle<Mesh> = server.load(
            GltfAssetLabel::Primitive {
                mesh: 0,
                primitive: 0,
            }
            .from_asset("ocak_meshlets/far.glb"),
        );
        required.push(handle.id().into());
        handle
    });
    let mut patches = vec![];
    for z in 0..8 {
        for x in 0..10 {
            let position = Vec3::new((x - 5) as f32 * 4.65, 0., -(z as f32) * 9.9);
            let mut patch = world.spawn((
                MeshMaterial3d(material.clone()),
                Transform::from_translation(position),
            ));
            if let Some(baked) = &baked {
                patch.insert(MeshletMesh3d(baked.clone()));
            }
            patches.push((patch.id(), position));
        }
    }
    let start = Instant::now();
    while !required
        .iter()
        .all(|id| server.is_loaded_with_dependencies(*id))
    {
        for id in &required {
            if let Some(bevy::asset::LoadState::Failed(e)) = server.get_load_state(*id) {
                anyhow::bail!("{e}");
            }
        }
        ensure!(
            start.elapsed().as_secs() < 120,
            "timed out loading coastal assets"
        );
        tick(&mut app)?;
    }
    if let Some(proxy) = proxy {
        {
            let mut meshes = app.world_mut().resource_mut::<Assets<Mesh>>();
            let mut mesh = meshes
                .get_mut(&proxy)
                .ok_or_else(|| anyhow::anyhow!("missing raytracing proxy"))?;
            if !mesh.contains_attribute(Mesh::ATTRIBUTE_TANGENT) {
                mesh.generate_tangents()?;
            }
            if let Some(indices) = mesh.indices_mut() {
                if matches!(indices, bevy::mesh::Indices::U16(_)) {
                    *indices = bevy::mesh::Indices::U32(indices.iter().map(|i| i as u32).collect());
                }
            }
        }
        for &(entity, _) in &patches {
            app.world_mut()
                .entity_mut(entity)
                .insert(RaytracingMesh3d(proxy.clone()));
        }
    }
    let mut total = Duration::ZERO;
    for (name, eye, aim) in VIEWS {
        app.world_mut()
            .entity_mut(camera)
            .insert(Transform::from_translation(eye).looking_at(aim, Vec3::Y));
        if let Some(lods) = &lods {
            for &(entity, position) in &patches {
                let d = position.distance(eye);
                let lod = if d < 8. {
                    0
                } else if d < 24. {
                    1
                } else {
                    2
                };
                app.world_mut()
                    .entity_mut(entity)
                    .insert(Mesh3d(lods[lod].clone()));
            }
        }
        for _ in 0..32 {
            tick(&mut app)?;
        }
        let mut last_seen: BTreeMap<_, _> = app
            .world()
            .resource::<DiagnosticsStore>()
            .iter()
            .filter_map(|d| Some((d.path().to_string(), d.measurement()?.time)))
            .collect();
        let mut samples = BTreeMap::<String, Vec<f64>>::new();
        let start = Instant::now();
        for _ in 0..60 {
            tick(&mut app)?;
            for d in app.world().resource::<DiagnosticsStore>().iter() {
                let path = d.path().to_string();
                if path.ends_with("elapsed_gpu")
                    && (path.contains("meshlet") || path.contains("gpu_frame"))
                {
                    if let Some(m) = d.measurement() {
                        if last_seen.insert(path.clone(), m.time) != Some(m.time) {
                            samples.entry(path).or_default().push(m.value);
                        }
                    }
                }
            }
        }
        let elapsed = start.elapsed();
        total += elapsed;
        println!(
            "{name} frame average {:.3} ms",
            elapsed.as_secs_f64() * 1000. / 60.
        );
        for (path, mut values) in samples {
            values.sort_by(f64::total_cmp);
            println!("{name} {path} median {:.3} ms", values[values.len() / 2]);
        }
        if let Some(memory) = app
            .world()
            .resource::<RenderDevice>()
            .wgpu_device()
            .generate_allocator_report()
        {
            println!(
                "{name} GPU allocator: {:.1} MiB in use, {:.1} MiB reserved",
                memory.total_allocated_bytes as f64 / 1048576.,
                memory.total_reserved_bytes as f64 / 1048576.
            );
        }
        if let Some(dir) = &shots {
            let path = dir.join(format!("{name}.png"));
            let (send, recv) = std::sync::mpsc::channel();
            app.world_mut()
                .spawn(Screenshot::image(target.clone()))
                .observe(move |event: On<ScreenshotCaptured>| {
                    let result = event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .map_err(|e| e.to_string())
                        .and_then(|image| image.save(&path).map_err(|e| e.to_string()));
                    send.send(result).unwrap();
                });
            let deadline = Instant::now() + Duration::from_secs(60);
            loop {
                tick(&mut app)?;
                if let Ok(result) = recv.try_recv() {
                    result.map_err(anyhow::Error::msg)?;
                    break;
                }
                ensure!(Instant::now() < deadline, "timed out reading screenshot");
            }
        }
    }
    println!(
        "frame time average: {:.3} ms",
        total.as_secs_f64() * 1000. / 120.
    );
    Ok(())
}
