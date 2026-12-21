use bevy::{
    camera::{Hdr, RenderTarget},
    diagnostic::DiagnosticsStore,
    light::GlobalAmbientLight,
    post_process::bloom::Bloom,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        pipelined_rendering::PipelinedRenderingPlugin,
        render_resource::{PollType, TextureFormat},
        renderer::RenderDevice,
        view::{
            screenshot::{Screenshot, ScreenshotCaptured},
            Tonemapping,
        },
        RenderPlugin,
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
};
use ocak_particles::{Emitter, ParticleCamera, ParticleEffect, ParticlePlugin, Preset};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    time::{Duration, Instant},
};

const VIEWS: [&str; 8] = [
    "fire",
    "sparks",
    "dust",
    "million",
    "smoke",
    "explosion",
    "aftermath",
    "rain",
];
const WIDTH: u32 = 768;
const HEIGHT: u32 = 448;

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let value = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .map(|i| args.get(i + 1).expect("missing argument").as_str())
    };
    if let Some(dir) = value("--atlas") {
        // Debug: write each flipbook as a picture. Red is heat, green is density.
        std::fs::create_dir_all(dir).unwrap();
        for (name, book) in [
            ("flame", ocak_particles::Flipbook::flame()),
            ("blast", ocak_particles::Flipbook::blast()),
        ] {
            let (pixels, w, h) = ocak_particles::generate_flipbook(&book);
            let mut heat = image::RgbImage::new(w, h);
            let mut flow = image::RgbImage::new(w, h);
            for (i, p) in pixels.chunks_exact(4).enumerate() {
                let (x, y) = (i as u32 % w, i as u32 / w);
                heat.put_pixel(x, y, image::Rgb([p[0], p[1], 0]));
                flow.put_pixel(x, y, image::Rgb([p[2], p[3], 128]));
            }
            heat.save(format!("{dir}/{name}_atlas.png")).unwrap();
            flow.save(format!("{dir}/{name}_flow.png")).unwrap();
        }
        return;
    }
    let Some(name) = value("--view") else {
        let mut total = 0.0;
        for name in VIEWS {
            let child = std::process::Command::new(std::env::current_exe().unwrap())
                .args(&args)
                .args(["--view", name])
                .stderr(std::process::Stdio::inherit())
                .output()
                .unwrap();
            assert!(child.status.success(), "{name} failed");
            for line in String::from_utf8(child.stdout).unwrap().lines() {
                if let Some(time) = line.strip_prefix("frame time average: ") {
                    total += time.trim_end_matches(" ms").parse::<f64>().unwrap();
                    println!("{name} wall mean: {time}");
                } else {
                    println!("{line}");
                }
            }
        }
        if args.iter().any(|a| a == "--bench") {
            println!("frame time average: {:.3} ms", total / VIEWS.len() as f64);
        }
        return;
    };
    assert!(VIEWS.contains(&name));
    let bench = args.iter().any(|a| a == "--bench");
    let flag = |f: &str| args.iter().any(|a| a == f);
    let classic = flag("--classic");
    let style = Look {
        light: !classic && !flag("--no-light"),
        haze: !classic && !flag("--no-haze"),
        shadow: !classic && !flag("--no-shadow"),
        flipbook: !classic && !flag("--no-flipbook"),
    };
    let shoot = value("--shoot")
        .map(PathBuf::from)
        .or_else(|| (!bench).then(|| PathBuf::from("particle-shots")));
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
            .disable::<PipelinedRenderingPlugin>(),
    )
    .add_plugins((ParticlePlugin, RenderDiagnosticsPlugin))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
        1. / 60.,
    )));
    app.finish();
    app.cleanup();
    let world = app.world_mut();
    let image = world
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            WIDTH,
            HEIGHT,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    let (eye, look) = match name {
        "fire" => (Vec3::new(2.2, 1.55, 4.65), Vec3::new(0., 1.36, 0.)),
        "sparks" => (Vec3::new(3.2, 1.2, 4.6), Vec3::new(0., 0.7, 0.)),
        "dust" => (Vec3::new(-4.2, 2.2, 6.7), Vec3::new(0., 1.9, -0.5)),
        "smoke" => (Vec3::new(2.6, 1.5, 5.2), Vec3::new(0., 1.9, 0.)),
        "aftermath" => (Vec3::new(6.5, 2.4, 12.5), Vec3::new(0., 2.6, 0.)),
        "explosion" => (Vec3::new(4.2, 1.9, 7.4), Vec3::new(0., 1.9, 0.)),
        "rain" => (Vec3::new(3., 1.4, 5.6), Vec3::new(0., 1.5, 0.)),
        _ => (Vec3::new(0., 0., 12.), Vec3::ZERO),
    };
    world.spawn((
        Camera3d::default(),
        Camera {
            clear_color: ClearColorConfig::Custom(Color::srgb(0.027, 0.037, 0.056)),
            ..default()
        },
        RenderTarget::Image(image.clone().into()),
        Hdr,
        Msaa::Off,
        Bloom {
            intensity: if flag("--no-bloom") { 0. } else { 0.16 },
            ..Bloom::NATURAL
        },
        ParticleCamera,
        bevy::camera::ShadowLodOrigin,
        Tonemapping::AcesFitted,
        Transform::from_translation(eye).looking_at(look, Vec3::Y),
    ));
    if name != "million" {
        workshop(world, name, &style);
    }
    match name {
        "fire" if style.is_classic() => fire_classic(world),
        "fire" => fire(world, &style),
        "smoke" => smoke(world, &style),
        "explosion" | "aftermath" => explosion(world, &style),
        "rain" => rain(world),
        "sparks" => sparks(
            world,
            if args.iter().any(|a| a == "--no-bounce") {
                0.
            } else {
                0.68
            },
        ),
        "dust" => dust(world),
        _ => million(world),
    }
    let device = world.resource::<RenderDevice>().clone();
    let step = |app: &mut App| {
        app.update();
        device
            .wgpu_device()
            .poll(PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
    };
    let settle = value("--steps").map_or(
        match name {
            "explosion" => 38,
            "aftermath" => 150,
            _ => 180,
        },
        |n| n.parse().expect("--steps takes a number"),
    );
    for _ in 0..settle {
        step(&mut app);
    }
    if let Some(dir) = shoot {
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("{name}.png"));
        let (send, recv) = std::sync::mpsc::sync_channel(1);
        app.world_mut().spawn(Screenshot::image(image)).observe(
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
        let start = Instant::now();
        loop {
            step(&mut app);
            if recv.try_recv().is_ok() {
                break;
            }
            assert!(
                start.elapsed() < Duration::from_secs(30),
                "screenshot timed out"
            );
        }
    }
    if bench {
        let mut gpu: BTreeMap<String, Vec<f64>> = BTreeMap::new();
        let mut last = BTreeMap::new();
        let start = Instant::now();
        for _ in 0..120 {
            step(&mut app);
            for d in app.world().resource::<DiagnosticsStore>().iter() {
                let key = d.path().as_str();
                if ((key.contains("particle") && key.ends_with("/elapsed_gpu"))
                    || key == "render/gpu_frame/elapsed_gpu")
                    && let Some(m) = d.measurement()
                {
                    if last.insert(key.to_owned(), m.time) != Some(m.time) {
                        gpu.entry(key.to_owned()).or_default().push(m.value);
                    }
                }
            }
        }
        println!("view {name}, {WIDTH}x{HEIGHT}");
        println!(
            "frame time average: {:.3} ms",
            start.elapsed().as_secs_f64() * 1000. / 120.
        );
        for (key, mut values) in gpu {
            values.sort_by(f64::total_cmp);
            println!(
                "{key} median: {:.3} ms ({} samples)",
                values[values.len() / 2],
                values.len()
            );
        }
    }
}

fn effect(w: &mut World, emitter: Emitter, burst_total: u32) {
    w.spawn(ParticleEffect {
        emitter,
        burst_total,
    });
}
fn material(w: &mut World, color: Color, metallic: f32, rough: f32) -> Handle<StandardMaterial> {
    w.resource_mut::<Assets<StandardMaterial>>()
        .add(StandardMaterial {
            base_color: color,
            metallic,
            perceptual_roughness: rough,
            ..default()
        })
}
fn block(
    w: &mut World,
    cube: &Handle<Mesh>,
    mat: &Handle<StandardMaterial>,
    at: Vec3,
    size: Vec3,
    angle: f32,
) {
    w.spawn((
        Mesh3d(cube.clone()),
        MeshMaterial3d(mat.clone()),
        Transform::from_translation(at)
            .with_scale(size)
            .with_rotation(Quat::from_rotation_y(angle)),
    ));
}
fn masonry(w: &mut World) -> Handle<Image> {
    use bevy::render::render_resource::{Extent3d, TextureDimension};
    let mut pixels = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128u32 {
        for x in 0..128u32 {
            let hash = ocak_particles::stream_seed(x, y);
            let grain = (hash & 31) as f32;
            let vein = ((x as f32 * 0.13 + (y as f32 * 0.12).sin() * 2.8).sin()
                + (y as f32 * 0.16 + x as f32 * 0.071).cos())
                * 14.;
            let pit = if hash % 41 == 0 { 53. } else { 0. };
            let value = (197. + grain + vein - pit) as u8;
            pixels.extend_from_slice(&[value, value, value, 255]);
        }
    }
    w.resource_mut::<Assets<Image>>().add(Image::new(
        Extent3d {
            width: 128,
            height: 128,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        pixels,
        TextureFormat::Rgba8UnormSrgb,
        default(),
    ))
}

struct Look {
    light: bool,
    haze: bool,
    shadow: bool,
    flipbook: bool,
}
impl Look {
    fn is_classic(&self) -> bool {
        !(self.light || self.haze || self.shadow || self.flipbook)
    }
}

fn workshop(w: &mut World, name: &str, look: &Look) {
    let cube = w.resource_mut::<Assets<Mesh>>().add(Cuboid::default());
    let metal = material(w, Color::srgb(0.22, 0.23, 0.24), 0.65, 0.42);
    let joint = material(w, Color::srgb(0.18, 0.17, 0.16), 0.05, 0.9);
    let slab = material(w, Color::srgb(0.31, 0.33, 0.34), 0.12, 0.61);
    let bricks: Vec<_> = (0..7)
        .map(|i| {
            let f = i as f32 / 7.;
            material(
                w,
                Color::srgb(0.34 + 0.12 * f, 0.25 + 0.07 * f, 0.20 + 0.056 * f),
                0.,
                0.92,
            )
        })
        .collect();
    let grain = masonry(w);
    for handle in bricks.iter().chain([&slab]) {
        w.resource_mut::<Assets<StandardMaterial>>()
            .get_mut(handle)
            .unwrap()
            .base_color_texture = Some(grain.clone());
    }
    block(
        w,
        &cube,
        &joint,
        Vec3::new(0., -0.18, 0.),
        Vec3::new(22., 0.32, 22.),
        0.,
    );
    for z in -4..4 {
        for x in -5..5 {
            block(
                w,
                &cube,
                &slab,
                Vec3::new(
                    x as f32 * 1.52 + (z % 2) as f32 * 0.76,
                    -0.08,
                    z as f32 * 1.02,
                ),
                Vec3::new(1.51, 0.16, 1.01),
                0.,
            );
        }
    }
    for row in 0..16 {
        for col in -10..10 {
            let x = col as f32 * 0.86 + (row % 2) as f32 * 0.43;
            if name == "dust" && (-3.5..-0.7).contains(&x) && (5..13).contains(&row) {
                continue;
            }
            block(
                w,
                &cube,
                &bricks[((row * 37 + col * 13i32).unsigned_abs() as usize) % 7],
                Vec3::new(x, row as f32 * 0.32 + 0.16, -3.3),
                Vec3::new(0.85, 0.31, 0.26),
                0.,
            );
        }
    }
    for x in [-4.3, 2.9] {
        block(
            w,
            &cube,
            &metal,
            Vec3::new(x, 2.5, -3.04),
            Vec3::new(0.14, 5., 0.19),
            0.,
        );
    }
    let daylight = matches!(name, "dust" | "smoke" | "aftermath");
    let sun_z = match name {
        "smoke" => 2.5,
        "dust" | "aftermath" => -6.,
        _ => 3.,
    };
    let sun = if daylight {
        Color::srgb(1., 0.83, 0.58)
    } else {
        Color::srgb(0.68, 0.79, 1.)
    };
    w.spawn((
        DirectionalLight {
            color: sun,
            illuminance: if daylight {
                9500.
            } else if name == "fire" && look.light {
                450.
            } else {
                1700.
            },
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-4., 6., sun_z).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    w.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.72, 0.78, 1.),
        brightness: if daylight { 540. } else { 150. },
        ..default()
    });
    if name == "fire" {
        let coal = material(w, Color::srgb(0.13, 0.08, 0.06), 0.05, 0.91);
        block(
            w,
            &cube,
            &metal,
            Vec3::new(0., 0.15, 0.),
            Vec3::new(2.4, 0.3, 1.65),
            0.,
        );
        let clinker = w
            .resource_mut::<Assets<Mesh>>()
            .add(Sphere::new(0.5).mesh().ico(1).unwrap());
        for i in 0..19 {
            let t = i as f32 * 2.39996;
            let r = 0.18 * (i as f32).sqrt();
            block(
                w,
                &clinker,
                &coal,
                Vec3::new(
                    r * t.cos(),
                    0.34 + (i % 3) as f32 * 0.047,
                    r * t.sin() * 0.72,
                ),
                Vec3::new(0.66, 0.18, 0.23),
                t,
            );
        }
    }
    let own_light = matches!(name, "fire") && look.light;
    if !matches!(name, "dust" | "smoke" | "explosion" | "aftermath" | "rain") && !own_light {
        w.spawn((
            PointLight {
                color: Color::srgb(1., 0.42, 0.095),
                intensity: if name == "fire" { 145000. } else { 10000. },
                range: 10.,
                shadow_maps_enabled: true,
                ..default()
            },
            Transform::from_xyz(0., 0.85, 0.),
        ));
    }
}

fn fire_classic(w: &mut World) {
    effect(
        w,
        Emitter {
            capacity: 768u32.try_into().unwrap(),
            rate: 165.,
            origin: [0., 0.7, 0.],
            extent: [0.29, 0.06, 0.2],
            velocity: [0.1, 1.28, 0.],
            spread: [0.23, 0.14, 0.21],
            lifetime: [2.2, 3.8],
            turbulence: 0.72,
            drag: 0.25,
            radius: [0.24, 0.55, 0.89],
            color: [
                [0.19, 0.14, 0.12, 0.27],
                [0.35, 0.33, 0.32, 0.33],
                [0.48, 0.48, 0.49, 0.],
            ],
            ..default()
        },
        0,
    );
    for i in 0..5 {
        let a = i as f32 * 2.4;
        effect(
            w,
            Emitter {
                seed: ocak_particles::stream_seed(97, i),
                rate: 124.,
                origin: [0.34 * a.cos(), 0.48, 0.27 * a.sin()],
                extent: [0.16, 0.08, 0.13],
                velocity: [-0.12 * a.cos(), 1.72, -0.10 * a.sin()],
                spread: [0.21, 0.4, 0.18],
                gravity: [0., 0.45, 0.],
                lifetime: [0.4, 0.91],
                turbulence: 1.9,
                stretch: 0.069,
                radius: [0.19, 0.14, 0.018],
                emissive: true,
                color: [
                    [2.4, 0.88, 0.11, 0.42],
                    [2.5, 0.32, 0.023, 0.46],
                    [0.78, 0.027, 0.002, 0.],
                ],
                ..default()
            },
            0,
        );
    }
    effect(
        w,
        Emitter {
            rate: 39.,
            origin: [0., 0.54, 0.],
            extent: [0.35, 0.1, 0.29],
            velocity: [0., 1.72, 0.],
            spread: [0.56, 0.61, 0.52],
            turbulence: 1.3,
            emissive: true,
            radius: [0.012, 0.011, 0.002],
            stretch: 0.011,
            color: [
                [5., 1.6, 0.32, 1.],
                [2.2, 0.46, 0.06, 0.94],
                [0.75, 0.07, 0.002, 0.],
            ],
            ..default()
        },
        0,
    );
}
fn sparks(w: &mut World, bounce: f32) {
    effect(
        w,
        Emitter {
            rate: 575.,
            origin: [-0.49, 0.74, 0.],
            extent: [0.022; 3],
            velocity: [1.55, 2.95, 0.],
            spread: [2.8, 2.8, 2.4],
            lifetime: [1.25, 2.3],
            gravity: [0., -9.8, 0.],
            drag: 0.34,
            turbulence: 0.1,
            bounce,
            radius: [0.013, 0.011, 0.006],
            stretch: 0.020,
            emissive: true,
            color: [
                [7., 4.7, 1.1, 1.],
                [4.2, 0.92, 0.057, 0.96],
                [0.88, 0.075, 0.004, 0.],
            ],
            ..default()
        },
        0,
    );
}
fn dust(w: &mut World) {
    for i in 0..10 {
        let f = i as f32 / 9.;
        effect(
            w,
            Emitter {
                capacity: 128u32.try_into().unwrap(),
                seed: ocak_particles::stream_seed(41, i),
                rate: 30.,
                origin: [-2.0 + 2.7 * f, 3.5 - 2.95 * f, -3.0 + 4.4 * f],
                extent: [0.54, 0.37, 0.36],
                velocity: [0.035, -0.028, 0.015],
                spread: [0.05; 3],
                drag: 0.8,
                turbulence: 0.082,
                lifetime: [2.6, 4.0],
                radius: [0.27, 0.48, 0.56],
                color: [
                    [0.72, 0.58, 0.41, 0.],
                    [0.78, 0.67, 0.51, 0.16],
                    [0.75, 0.68, 0.59, 0.],
                ],
                ..default()
            },
            0,
        );
    }
    effect(
        w,
        Emitter {
            capacity: 1024u32.try_into().unwrap(),
            rate: 460.,
            origin: [-0.5, 1.9, -0.8],
            extent: [1.7, 1.45, 2.],
            velocity: [0.04, -0.035, 0.],
            spread: [0.04; 3],
            turbulence: 0.11,
            radius: [0.012, 0.016, 0.009],
            color: [
                [1., 0.94, 0.79, 0.],
                [1., 0.94, 0.79, 0.9],
                [1., 0.94, 0.79, 0.],
            ],
            ..default()
        },
        0,
    );
}
fn million(w: &mut World) {
    effect(
        w,
        Emitter {
            capacity: 1_000_000u32.try_into().unwrap(),
            rate: 0.,
            extent: [4.1, 2.2, 1.7],
            origin: [0.; 3],
            velocity: [0.; 3],
            spread: [0.3; 3],
            lifetime: [60., 75.],
            drag: 0.08,
            turbulence: 0.83,
            bounce: 0.,
            points: true,
            emissive: true,
            color: [
                [0.055, 0.32, 0.89, 0.32],
                [0.64, 0.18, 0.55, 0.46],
                [0.94, 0.61, 0.18, 0.],
            ],
            ..default()
        },
        1_000_000,
    );
}

fn fire(w: &mut World, look: &Look) {
    let mut fx = Preset::Fire.effect().seed(97).shadows(true).haze(look.haze);
    fx = fx.self_shadow(look.shadow).light(look.light);
    if !look.flipbook {
        fx = fx.layer("flame", |e| e.flipbook = None);
    }
    fx.spawn_in(w, Transform::from_xyz(0., 0.3, 0.));
}
fn smoke(w: &mut World, look: &Look) {
    Preset::Smoke
        .effect()
        .seed(5)
        .self_shadow(look.shadow)
        .layer("smoke", |e| {
            e.rate = 60.;
            e.velocity = [0.1, 1.5, 0.];
            e.color = [
                [0.62, 0.60, 0.58, 0.34],
                [0.72, 0.70, 0.68, 0.38],
                [0.76, 0.76, 0.77, 0.],
            ];
            e.forward = if look.shadow { 0.4 } else { 0. };
        })
        .spawn_in(w, Transform::from_xyz(0., 0., 0.));
}
fn explosion(w: &mut World, look: &Look) {
    Preset::Explosion
        .effect()
        .seed(11)
        .haze(look.haze)
        .self_shadow(look.shadow)
        .light(look.light)
        .shadows(true)
        .spawn_in(w, Transform::from_xyz(0., 0.3, 0.));
}
fn rain(w: &mut World) {
    w.spawn((
        PointLight {
            color: Color::srgb(0.7, 0.8, 1.),
            intensity: 90000.,
            range: 14.,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-1.5, 3.4, 0.5),
    ));
    Preset::Rain
        .effect()
        .seed(3)
        .spawn_in(w, Transform::from_xyz(0., 0., 0.));
}
