//! A procedural courtyard for testing alpha-masked shadows and thin glass.
use bevy::{
    asset::RenderAssetUsages,
    camera::{CameraMainTextureUsages, Exposure, RenderTarget},
    diagnostic::{DiagnosticPath, DiagnosticsStore},
    mesh::Indices,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
    },
    solari::{
        pathtracer::{Pathtracer, PathtracingPlugin},
        prelude::{RaytracingMesh3d, SolariLighting, SolariPlugins},
    },
};
use std::{path::PathBuf, time::Instant};

#[derive(Resource, Default)]
struct Options {
    bench: bool,
    shoot: Option<PathBuf>,
    opaque: bool,
    mask_only: bool,
    path: bool,
}
fn main() {
    let mut args = std::env::args().skip(1);
    let mut opts = Options::default();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => opts.bench = true,
            "--mask-only" => opts.mask_only = true,
            "--opaque" => opts.opaque = true,
            "--pathtracer" => opts.path = true,
            "--shoot" => {
                let dir = PathBuf::from(args.next().expect("--shoot needs a directory"));
                std::fs::create_dir_all(&dir).unwrap();
                opts.shoot = Some(dir);
            }
            _ => panic!("unknown option {arg}"),
        }
    }
    let synchronous_pipeline_compilation = opts.bench || opts.shoot.is_some();
    App::new()
        .insert_resource(opts)
        .add_plugins((
            DefaultPlugins.set(bevy::render::RenderPlugin {
                synchronous_pipeline_compilation,
                ..default()
            }),
            SolariPlugins,
            PathtracingPlugin,
            RenderDiagnosticsPlugin,
        ))
        .add_systems(Startup, setup)
        .add_systems(Update, measure)
        .run();
}

fn ray_mesh(mut mesh: Mesh) -> Mesh {
    mesh.generate_tangents().unwrap();
    if let Some(Indices::U16(i)) = mesh.indices() {
        mesh.insert_indices(Indices::U32(i.iter().copied().map(u32::from).collect()));
    }
    mesh
}

fn leaves() -> Image {
    let mut pixels = Vec::new();
    for y in 0..96 {
        for x in 0..96 {
            let u = (x as f32 + 0.5) / 96.;
            let v = (y as f32 + 0.5) / 96.;
            let stem = 0.45 + v * 0.12;
            let mut covered = (u - stem).abs() < 0.012;
            for row in 0..4 {
                for side in [-1., 1.] {
                    let dx = (u - stem) * side;
                    let dy = v - 0.17 - row as f32 * 0.20;
                    let along = (dx * 0.91 + dy * 0.42) / 0.36;
                    covered |= (0.0..1.0).contains(&along)
                        && (dy * 0.91 - dx * 0.42).abs()
                            < (along * std::f32::consts::PI).sin() * 0.083;
                }
            }
            pixels.extend([72, 131 + (v * 47.) as u8, 41, if covered { 255 } else { 0 }]);
        }
    }
    Image::new(
        Extent3d {
            width: 96,
            height: 96,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}
#[derive(Resource)]
struct Target(Handle<Image>);
fn setup(
    mut commands: Commands,
    opts: Res<Options>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let cube = meshes.add(ray_mesh(Cuboid::default().into()));
    let card = meshes.add(ray_mesh(Rectangle::default().into()));
    let stone = materials.add(Color::srgb(0.76, 0.69, 0.54));
    let terracotta = materials.add(Color::srgb(0.82, 0.34, 0.17));
    let wood = materials.add(Color::srgb(0.32, 0.20, 0.11));
    let leaf = materials.add(StandardMaterial {
        base_color_texture: Some(images.add(leaves())),
        alpha_mode: if opts.opaque {
            AlphaMode::Opaque
        } else {
            AlphaMode::Mask(0.45)
        },
        cull_mode: None,
        double_sided: true,
        ..default()
    });
    let pane = materials.add(StandardMaterial {
        base_color: Color::srgb(0.46, 0.87, 0.95),
        specular_transmission: if opts.opaque || opts.mask_only {
            0.
        } else {
            1.
        },
        thickness: 0.,
        perceptual_roughness: 0.02,
        cull_mode: None,
        double_sided: true,
        ..default()
    });
    let mut place = |mesh: &Handle<Mesh>,
                     mat: &Handle<StandardMaterial>,
                     translation: Vec3,
                     scale: Vec3,
                     rotation: Quat| {
        let mut e = commands.spawn((
            RaytracingMesh3d(mesh.clone()),
            MeshMaterial3d(mat.clone()),
            Transform {
                translation,
                scale,
                rotation,
            },
        ));
        if !opts.path {
            e.insert(Mesh3d(mesh.clone()));
        }
    };
    let up = Quat::IDENTITY;
    place(
        &cube,
        &stone,
        Vec3::new(0., -0.1, 0.),
        Vec3::new(12., 0.2, 9.),
        up,
    );
    for (x, y, w, h) in [
        (0., 0.46, 4., 0.92),
        (0., 3.12, 4., 0.34),
        (-1.78, 1.94, 0.44, 2.1),
        (1.78, 1.94, 0.44, 2.1),
    ] {
        place(
            &cube,
            &stone,
            Vec3::new(x + 2., y, -2.),
            Vec3::new(w, h, 0.26),
            up,
        );
    }
    place(
        &card,
        &pane,
        Vec3::new(2., 1.94, -2.),
        Vec3::new(3.12, 2.05, 1.),
        up,
    );
    // A stepped garden wall behind the window gives transmitted camera rays a visible target.
    for (x, height) in [(0.8, 1.1), (1.7, 0.85), (2.6, 0.6)] {
        place(
            &cube,
            &terracotta,
            Vec3::new(x, height / 2., -4.),
            Vec3::new(0.86, height, 0.35),
            up,
        );
    }
    for x in [0.45, 2., 3.55] {
        place(
            &cube,
            &wood,
            Vec3::new(x, 1.94, -1.98),
            Vec3::new(0.075, 2.08, 0.18),
            up,
        );
    }
    place(
        &cube,
        &wood,
        Vec3::new(-2., 1.1, -0.5),
        Vec3::new(0.14, 2.2, 0.14),
        up,
    );
    for n in 0..42 {
        let angle = n as f32 * 2.4;
        let z = (n as f32 + 0.5) / 21. - 1.;
        let r = (1. - z * z).sqrt();
        place(
            &card,
            &leaf,
            Vec3::new(
                -2. + angle.cos() * r,
                2.25 + z * 0.85,
                -0.5 + angle.sin() * r,
            ),
            Vec3::splat(1.05),
            Quat::from_euler(EulerRot::YXZ, angle, 0.5 + z, angle.sin() * 0.5),
        );
    }
    commands.spawn((
        DirectionalLight {
            illuminance: 45000.,
            ..default()
        },
        Transform::from_xyz(-3., 8., -6.).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let mut cam = commands.spawn((
        Camera3d::default(),
        Exposure { ev100: 12. },
        Msaa::Off,
        CameraMainTextureUsages::default().with(TextureUsages::STORAGE_BINDING),
        Transform::from_xyz(4., 4.7, 8.5).looking_at(Vec3::new(0., 1.15, -0.35), Vec3::Y),
    ));
    if opts.path {
        cam.insert(Pathtracer::default());
    } else {
        cam.insert(SolariLighting::default());
    }
    if opts.bench || opts.shoot.is_some() {
        let mut img = Image::new_target_texture(640, 400, TextureFormat::Rgba8UnormSrgb, None);
        img.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let handle = images.add(img);
        cam.insert(RenderTarget::Image(handle.clone().into()));
        commands.insert_resource(Target(handle));
    }
}
fn measure(
    mut commands: Commands,
    opts: Res<Options>,
    target: Option<Res<Target>>,
    diagnostics: Res<DiagnosticsStore>,
    mut count: Local<u32>,
    mut start: Local<Option<Instant>>,
    mut gpu: Local<Vec<f64>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Some(target) = target else { return };
    *count += 1;
    if *count == 160 {
        *start = Some(Instant::now());
    }
    if (161..=224).contains(&*count) {
        if let Some(ms) = diagnostics
            .get(&DiagnosticPath::new("render/gpu_frame/elapsed_gpu"))
            .and_then(|d| d.value())
        {
            gpu.push(ms);
        }
    }
    if *count != 224 {
        return;
    }
    println!(
        "frame time average: {:.3} ms",
        start.unwrap().elapsed().as_secs_f64() * 1000. / 64.
    );
    gpu.sort_by(f64::total_cmp);
    if let Some(ms) = gpu.get(gpu.len() / 2) {
        println!("gpu frame median: {ms:.3} ms");
    }
    if let Some(dir) = &opts.shoot {
        let name = format!(
            "{}-{}.png",
            if opts.path { "path" } else { "realtime" },
            if opts.opaque {
                "opaque"
            } else if opts.mask_only {
                "mask"
            } else {
                "filtered"
            }
        );
        commands
            .spawn(Screenshot::image(target.0.clone()))
            .observe(save_to_disk(dir.join(name)))
            .observe(
                |_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                    exit.write(AppExit::Success);
                },
            );
    } else {
        exit.write(AppExit::Success);
    }
}
