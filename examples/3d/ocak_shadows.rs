//! Offscreen raster shadow comparisons in an asset-free sunset scene.
use bevy::{
    asset::RenderAssetUsages,
    camera::RenderTarget,
    diagnostic::DiagnosticsStore,
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    pbr::ContactShadows,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{Extent3d, PollType, TextureDimension, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{save_to_disk, Screenshot},
        RenderPlugin,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use std::{collections::BTreeMap, path::PathBuf, time::Instant};

#[derive(Resource, Default)]
struct Settings {
    soft: bool,
    contact: bool,
    no_blend: bool,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut settings = Settings::default();
    let mut output = None;
    let mut export = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => (),
            "--export-mesh" => {
                export = Some(PathBuf::from(args.next().expect("expected output file")))
            }
            "--shoot" => {
                output = Some(PathBuf::from(
                    args.next().expect("expected output directory"),
                ))
            }
            "--pcss" => settings.soft = true,
            "--contact" => settings.contact = true,
            "--no-blend" => settings.no_blend = true,
            _ => panic!("unknown argument {arg}"),
        }
    }
    if let Some(dir) = &output {
        std::fs::create_dir_all(dir).unwrap();
    }
    let mut app = App::new();
    app.insert_resource(DirectionalLightShadowMap { size: 2048 })
        .add_plugins(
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
        .add_systems(Startup, scene);
    while app.plugins_state() == bevy::app::PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let target: RenderTarget = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            1920,
            1080,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ))
        .into();
    let mut camera = app.world_mut().spawn((
        Camera3d::default(),
        target.clone(),
        Msaa::Off,
        Projection::Perspective(PerspectiveProjection {
            far: 3000.,
            ..default()
        }),
    ));
    if settings.contact {
        camera.insert(ContactShadows::default());
    }
    let camera = camera.id();
    app.insert_resource(settings);
    if let Some(path) = export {
        frame(&mut app);
        export_mesh(app.world_mut(), path);
        return;
    }
    let mut elapsed = 0.;
    let mut timings = BTreeMap::<String, Vec<f64>>::new();
    for (name, eye, aim) in [
        ("yard", Vec3::new(8., 3., 15.), Vec3::new(0., 1., 0.)),
        ("shift", Vec3::new(8.025, 3., 15.), Vec3::new(0.025, 1., 0.)),
        ("valley", Vec3::new(24., 20., 42.), Vec3::new(0., 2., -85.)),
    ] {
        app.world_mut()
            .entity_mut(camera)
            .insert(Transform::from_translation(eye).looking_at(aim, Vec3::Y));
        for _ in 0..40 {
            frame(&mut app);
        }
        let start = Instant::now();
        for _ in 0..60 {
            frame(&mut app);
            for d in app.world().resource::<DiagnosticsStore>().iter() {
                let key = d.path().to_string();
                if key.ends_with("elapsed_gpu") {
                    if let Some(ms) = d.value() {
                        timings.entry(key).or_default().push(ms);
                    }
                }
            }
        }
        elapsed += start.elapsed().as_secs_f64();
        if let Some(dir) = &output {
            let path = dir.join(format!("{name}.png"));
            let request = app
                .world_mut()
                .spawn(Screenshot::image(target.as_image().unwrap().clone()))
                .observe(save_to_disk(path.clone()))
                .id();
            let start = Instant::now();
            while app.world().get_entity(request).is_ok() {
                assert!(start.elapsed().as_secs() < 60, "screenshot timed out");
                frame(&mut app);
            }
            assert!(path.is_file(), "missing screenshot {}", path.display());
        }
    }
    if let Some(report) = app
        .world()
        .resource::<RenderDevice>()
        .wgpu_device()
        .generate_allocator_report()
    {
        println!(
            "gpu allocations: {:.2} MiB",
            report.total_allocated_bytes as f64 / 1048576.
        );
    }
    println!("frame time average: {:.3} ms", elapsed * 1000. / 180.);
    for (pass, mut ms) in timings {
        ms.sort_by(f64::total_cmp);
        let median = ms[ms.len() / 2];
        if pass == "render/gpu_frame/elapsed_gpu" {
            println!("gpu frame: {median:.4} ms");
        } else {
            println!("gpu pass {pass}: {median:.4} ms");
        }
    }
}

fn frame(app: &mut App) {
    app.update();
    app.world()
        .resource::<RenderDevice>()
        .wgpu_device()
        .poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
}

fn scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    settings: Res<Settings>,
) {
    let mut cascade = CascadeShadowConfigBuilder {
        maximum_distance: 2100.,
        first_cascade_far_bound: 16.,
        ..default()
    };
    if settings.no_blend {
        cascade.overlap_proportion = 0.;
    }
    commands.spawn((
        DirectionalLight {
            shadow_maps_enabled: true,
            illuminance: 20000.,
            soft_shadow_size: settings.soft.then_some(10.0),
            contact_shadows_enabled: settings.contact,
            ..default()
        },
        cascade.build(),
        Transform::default().looking_to(Vec3::new(-0.75, -0.28, -0.45), Vec3::Y),
    ));
    let cube = meshes.add(Cuboid::default());
    let stone = materials.add(Color::srgb(0.76, 0.65, 0.48));
    let wood = materials.add(Color::srgb(0.31, 0.16, 0.08));
    let roof = materials.add(Color::srgb(0.5, 0.17, 0.09));
    let grass = materials.add(Color::srgb(0.45, 0.50, 0.32));
    let mut block = |pos: Vec3, size: Vec3, angle: f32, mat: &Handle<StandardMaterial>| {
        commands.spawn((
            Mesh3d(cube.clone()),
            MeshMaterial3d(mat.clone()),
            Transform::from_translation(pos)
                .with_scale(size)
                .with_rotation(Quat::from_rotation_z(angle)),
        ));
    };
    block(
        Vec3::new(0., -0.1, -850.),
        Vec3::new(2600., 0.2, 2500.),
        0.,
        &grass,
    );
    block(Vec3::new(-2., 1.5, -2.), Vec3::new(5., 3., 5.), 0., &stone);
    for sign in [-1., 1.] {
        block(
            Vec3::new(-2. + sign * 1.35, 3.55, -2.),
            Vec3::new(3.2, 0.18, 5.6),
            -sign * 0.4,
            &roof,
        );
    }
    for i in 0..68 {
        block(
            Vec3::new(-7. + i as f32 * 0.19, 0.57, 3.),
            Vec3::new(0.076, 1.14, 0.1),
            0.,
            &wood,
        );
    }
    for y in [0.24, 0.86] {
        block(
            Vec3::new(-0.65, y, 2.93),
            Vec3::new(12.9, 0.085, 0.09),
            0.,
            &wood,
        );
    }
    for (y, width, height, x) in [
        (0.43, 0.16, 0.86, -0.14),
        (0.43, 0.16, 0.86, 0.14),
        (1.15, 0.48, 0.68, 0.),
        (1.68, 0.28, 0.34, 0.),
    ] {
        block(
            Vec3::new(2. + x, y, 4.6),
            Vec3::new(width, height, 0.28),
            0.,
            &stone,
        );
    }
    for i in 0..80 {
        let z = -15. - 25. * i as f32;
        for side in [-1., 1.] {
            block(
                Vec3::new(side * (8. + (i % 5) as f32 * 3.), 3., z),
                Vec3::new(4., 6., 4.),
                0.,
                &stone,
            );
        }
    }
    block(
        Vec3::new(4., 1.4, 0.),
        Vec3::new(0.25, 2.8, 0.25),
        0.,
        &wood,
    );
    let mut rgba = Vec::new();
    for y in 0..64 {
        for x in 0..64 {
            let u = (x % 16) as f32 - 8.;
            let v = (y % 16) as f32 - 8.;
            rgba.extend([
                74,
                119,
                51,
                if u * u / 18. + v * v / 51. < 1. {
                    255
                } else {
                    0
                },
            ]);
        }
    }
    let mask = images.add(Image::new(
        Extent3d {
            width: 64,
            height: 64,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ));
    let leaves = materials.add(StandardMaterial {
        base_color_texture: Some(mask),
        alpha_mode: AlphaMode::Mask(0.5),
        cull_mode: None,
        double_sided: true,
        ..default()
    });
    let card = meshes.add(Rectangle::new(2.8, 2.1));
    for i in 0..5 {
        commands.spawn((
            Mesh3d(card.clone()),
            MeshMaterial3d(leaves.clone()),
            Transform::from_xyz(4., 3., 0.).with_rotation(Quat::from_rotation_y(i as f32 * 0.64)),
        ));
    }
}

fn export_mesh(world: &mut World, path: PathBuf) {
    use bevy::mesh::VertexAttributeValues;
    let mut query = world.query::<(&Mesh3d, &MeshMaterial3d<StandardMaterial>, &GlobalTransform)>();
    let meshes = world.resource::<Assets<Mesh>>();
    let materials = world.resource::<Assets<StandardMaterial>>();
    let mut vertices = Vec::new();
    for (mesh, material, transform) in query.iter(world) {
        let mesh = meshes.get(&mesh.0).unwrap();
        let material = materials.get(&material.0).unwrap();
        let positions = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let normals = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .unwrap()
            .as_float3()
            .unwrap();
        let Some(VertexAttributeValues::Float32x2(uvs)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)
        else {
            panic!("missing UVs")
        };
        let color = material.base_color.to_srgba();
        let alpha_mask = if matches!(material.alpha_mode, AlphaMode::Mask(_)) {
            1.0
        } else {
            0.0
        };
        let normal_matrix = transform.affine().matrix3.inverse().transpose();
        for index in mesh.indices().unwrap().iter() {
            let p = transform.transform_point(Vec3::from_array(positions[index]));
            let n = (normal_matrix * Vec3::from_array(normals[index])).normalize();
            vertices.push([
                p.x,
                p.y,
                p.z,
                n.x,
                n.y,
                n.z,
                uvs[index][0],
                uvs[index][1],
                color.red,
                color.green,
                color.blue,
                alpha_mask,
            ]);
        }
    }
    serde_json::to_writer(std::fs::File::create(path).unwrap(), &vertices).unwrap();
}
