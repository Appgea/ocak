//! Offscreen raster shadow comparisons in an asset-free sunset scene.
use bevy::{
    asset::RenderAssetUsages,
    camera::RenderTarget,
    diagnostic::DiagnosticsStore,
    light::{CascadeShadowConfig, Cascades, DirectionalLightShadowMap, SimulationLightSystems},
    math::Vec3A,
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
    depth_bias: Option<f32>,
    normal_bias: Option<f32>,
    soft_size: Option<f32>,
    contact_length: Option<f32>,
    contact_thickness: Option<f32>,
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mut settings = Settings::default();
    let mut output = None;
    let mut export = None;
    let mut vsm_probe = false;
    let mut unsnapped = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => (),
            "--vsm-probe" => vsm_probe = true,
            "--export-mesh" => {
                export = Some(PathBuf::from(args.next().expect("expected output file")))
            }
            "--shoot" => {
                output = Some(PathBuf::from(
                    args.next().expect("expected output directory"),
                ))
            }
            "--daylight" => {
                settings.soft = true;
                settings.contact = true;
            }
            "--pcss" => settings.soft = true,
            "--contact" => settings.contact = true,
            "--contact-length" => settings.contact_length = Some(value(&mut args, &arg)),
            "--contact-thickness" => settings.contact_thickness = Some(value(&mut args, &arg)),
            "--no-blend" => settings.no_blend = true,
            "--no-snap" => unsnapped = true,
            "--depth-bias" => settings.depth_bias = Some(value(&mut args, &arg)),
            "--normal-bias" => settings.normal_bias = Some(value(&mut args, &arg)),
            "--soft-size" => {
                settings.soft_size = Some(value(&mut args, &arg));
                settings.soft = true;
            }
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
    if unsnapped {
        app.add_systems(
            PostUpdate,
            remove_texel_snap
                .after(SimulationLightSystems::UpdateDirectionalLightCascades)
                .before(SimulationLightSystems::UpdateLightFrusta),
        );
    }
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
        let mut contacts = bevy::daylight::camera_shadows();
        contacts.length = settings.contact_length.unwrap_or(contacts.length);
        contacts.thickness = settings.contact_thickness.unwrap_or(contacts.thickness);
        camera.insert(contacts);
    }
    let camera = camera.id();
    app.insert_resource(settings);
    if let Some(path) = export {
        frame(&mut app);
        serde_json::to_writer(
            std::fs::File::create(path).unwrap(),
            &scene_vertices(app.world_mut()),
        )
        .unwrap();
        return;
    }
    if vsm_probe {
        frame(&mut app);
        let mesh = scene_vertices(app.world_mut());
        drop(app);
        let script = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("ocak/shadow_pages.py");
        let mut command = std::process::Command::new("python");
        command.arg(script).arg("-");
        if let Some(dir) = output {
            command.arg("--shoot").arg(dir);
        }
        let mut child = command
            .stdin(std::process::Stdio::piped())
            .spawn()
            .expect("launch the Python raster probe");
        serde_json::to_writer(child.stdin.take().unwrap(), &mesh).unwrap();
        assert!(child.wait().unwrap().success(), "raster probe failed");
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

fn value(args: &mut impl Iterator<Item = String>, flag: &str) -> f32 {
    let n: f32 = args
        .next()
        .expect("expected a number")
        .parse()
        .expect("invalid number");
    assert!(
        n.is_finite() && n >= 0.0,
        "{flag} requires a finite nonnegative number"
    );
    n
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

/// Restore the fractional part of the cascade centre for the unsnapped control.
fn remove_texel_snap(
    cameras: Query<(&GlobalTransform, &Projection)>,
    mut lights: Query<(&GlobalTransform, &CascadeShadowConfig, &mut Cascades)>,
) {
    for (light, config, mut cascades) in &mut lights {
        let world_from_light = Mat4::from_quat(light.rotation());
        for (&entity, slices) in &mut cascades.cascades {
            let Ok((camera, projection)) = cameras.get(entity) else {
                continue;
            };
            let light_from_camera = world_from_light.transpose() * camera.to_matrix();
            let mut near = config.minimum_distance;
            for (slice, &far) in slices.iter_mut().zip(&config.bounds) {
                let mut min = Vec3A::splat(f32::MAX);
                let mut max = Vec3A::splat(f32::MIN);
                for corner in projection.get_frustum_corners(-near, -far) {
                    let point = light_from_camera.transform_point3a(corner);
                    min = min.min(point);
                    max = max.max(point);
                }
                let centre = (min + max) * 0.5;
                let texels = centre / slice.texel_size;
                let shift = (texels - texels.floor()) * slice.texel_size;
                let shift = Vec4::new(shift.x, shift.y, 0.0, 0.0);
                slice.world_from_cascade.w_axis += world_from_light * shift;
                slice.clip_from_world.w_axis -= slice.clip_from_cascade * shift;
                near = far * (1.0 - config.overlap_proportion);
            }
        }
    }
}

#[derive(serde::Deserialize)]
struct Fixture {
    materials: BTreeMap<String, [f32; 3]>,
    boxes: Vec<(String, [f32; 3], [f32; 3], f32)>,
    leaf_cards: Vec<[f32; 6]>,
}

fn scene(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    settings: Res<Settings>,
) {
    let (mut sun, mut cascade) = bevy::daylight::sun();
    if let Some(bias) = settings.depth_bias {
        sun.shadow_depth_bias = bias;
    }
    if let Some(bias) = settings.normal_bias {
        sun.shadow_normal_bias = bias;
    }
    if let Some(size) = settings.soft_size {
        sun.soft_shadow_size = Some(size);
    }
    if !settings.soft {
        sun.soft_shadow_size = None;
    }
    sun.contact_shadows_enabled = settings.contact;
    if settings.no_blend {
        cascade.overlap_proportion = 0.;
    }
    commands.spawn((
        sun,
        cascade,
        Transform::default().looking_to(Vec3::new(-0.75, -0.28, -0.45), Vec3::Y),
    ));
    let cube = meshes.add(Cuboid::default());
    let fixture: Fixture =
        serde_json::from_str(include_str!("../../ocak/shadow_fixture.json")).unwrap();
    let palette: BTreeMap<_, _> = fixture
        .materials
        .into_iter()
        .map(|(name, [r, g, b])| (name, materials.add(Color::srgb(r, g, b))))
        .collect();
    for (material, position, size, angle) in fixture.boxes {
        commands.spawn((
            Mesh3d(cube.clone()),
            MeshMaterial3d(palette[&material].clone()),
            Transform::from_translation(Vec3::from_array(position))
                .with_scale(Vec3::from_array(size))
                .with_rotation(Quat::from_rotation_z(angle)),
        ));
    }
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
    let card = meshes.add(Rectangle::new(1.0, 1.0));
    for [x, y, z, width, height, angle] in fixture.leaf_cards {
        commands.spawn((
            Mesh3d(card.clone()),
            MeshMaterial3d(leaves.clone()),
            Transform::from_xyz(x, y, z)
                .with_scale(Vec3::new(width, height, 1.0))
                .with_rotation(Quat::from_rotation_y(angle)),
        ));
    }
}

fn scene_vertices(world: &mut World) -> Vec<[f32; 12]> {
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
    vertices
}
