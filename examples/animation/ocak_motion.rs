//! A fixed-clock motion matching course. Run ocak/bake_motion.py before starting.
#[path = "motion/actor.rs"]
mod actor;
#[path = "motion/bench.rs"]
mod bench;

use actor::{ground, path, Actor, Library, DT, HORIZONS, NAMES, PARENT};
use bevy::{
    app::PluginsState,
    camera::RenderTarget,
    diagnostic::{DiagnosticPath, DiagnosticsStore},
    prelude::*,
    render::{
        render_resource::{PollType, TextureFormat},
        renderer::RenderDevice,
        view::{
            screenshot::{save_to_disk, Screenshot},
            Tonemapping,
        },
        RenderPlugin,
    },
    window::ExitCondition,
};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Resource)]
struct Display {
    actor: Actor,
    time: f32,
}

#[derive(Resource)]
struct Rig {
    model: Entity,
    bones: Vec<Entity>,
    armature: Quat,
    camera: Entity,
    label: Entity,
}

fn course(world: &mut World, target: Handle<Image>) {
    let camera = world
        .spawn((
            Camera3d::default(),
            RenderTarget::Image(target.into()),
            Tonemapping::None,
            Msaa::Off,
            Transform::default(),
        ))
        .id();
    world.insert_resource(ClearColor(Color::srgb_u8(33, 46, 54)));
    world.insert_resource(GlobalAmbientLight {
        color: Color::srgb_u8(219, 232, 248),
        brightness: 260.0,
        ..default()
    });
    world.spawn((
        DirectionalLight {
            illuminance: 5600.0,
            shadow_maps_enabled: true,
            ..default()
        },
        Transform::from_xyz(-4.0, 8.0, 3.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));
    let material = |world: &mut World, r, g, b| {
        world
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial {
                base_color: Color::srgb_u8(r, g, b),
                perceptual_roughness: 0.88,
                ..default()
            })
    };
    let deck = material(world, 107, 130, 130);
    let tread = material(world, 141, 148, 132);
    let stripe = material(world, 236, 190, 103);
    let floor = material(world, 60, 78, 87);
    fn block(world: &mut World, size: Vec3, at: Vec3, angle: f32, m: &Handle<StandardMaterial>) {
        let mesh = world
            .resource_mut::<Assets<Mesh>>()
            .add(Cuboid::from_size(size));
        world.spawn((
            Mesh3d(mesh),
            MeshMaterial3d(m.clone()),
            Transform::from_translation(at).with_rotation(Quat::from_rotation_x(angle)),
        ));
    }
    block(
        world,
        Vec3::new(120.0, 0.2, 120.0),
        Vec3::new(0.0, -0.6, 0.0),
        0.0,
        &floor,
    );
    let width = 1.65;
    let mut slab = |start: f32, end: f32, y: f32, m: &Handle<StandardMaterial>| {
        let h = y + 0.46;
        block(
            world,
            Vec3::new(width, h, end - start),
            Vec3::new(0.0, y - h * 0.5, (start + end) * 0.5),
            0.0,
            m,
        );
    };
    slab(-4.0, 1.5, 0.0, &deck);
    slab(3.5, 4.1, 0.44, &deck);
    for i in 0..6 {
        let z = 4.1 + i as f32 * 0.42;
        slab(
            z,
            if i == 5 { 12.0 } else { z + 0.42 },
            0.53 + i as f32 * 0.09,
            &tread,
        );
    }
    let angle = -0.22_f32.atan();
    let up = Quat::from_rotation_x(angle) * Vec3::Y;
    block(
        world,
        Vec3::new(width, 0.46, 2.0 / angle.cos()),
        Vec3::new(0.0, 0.22, 2.5) - up * 0.23,
        angle,
        &deck,
    );
    for i in 0..6 {
        let z = 4.1 + i as f32 * 0.42 + 0.016;
        block(
            world,
            Vec3::new(width, 0.002, 0.028),
            Vec3::new(0.0, ground(z).0 + 0.001, z),
            0.0,
            &stripe,
        );
    }
    let label = world
        .spawn((
            Text::new(""),
            TextFont::from_font_size(17.0),
            TextColor(Color::srgb_u8(232, 246, 241)),
            Node {
                position_type: PositionType::Absolute,
                top: px(14),
                left: px(18),
                ..default()
            },
            UiTargetCamera(camera),
        ))
        .id();
    let scene = world
        .resource::<AssetServer>()
        .load(GltfAssetLabel::Scene(0).from_asset("ocak_motion/CesiumMan.glb"));
    let model = world
        .spawn((WorldAssetRoot(scene), Transform::IDENTITY))
        .id();
    world.insert_resource(Rig {
        model,
        bones: Vec::new(),
        armature: Quat::IDENTITY,
        camera,
        label,
    });
}

fn bind(world: &mut World) -> bool {
    let mut named = world.query::<(Entity, &Name, &GlobalTransform)>();
    let mut bones = [None; actor::BONES];
    let mut armature = None;
    for (entity, name, global) in named.iter(world) {
        if let Some(i) = NAMES.iter().position(|n| *n == name.as_str()) {
            bones[i] = Some(entity);
        }
        if name.as_str() == "Armature" {
            armature = Some(global.rotation());
        }
    }
    if bones.iter().any(Option::is_none) || armature.is_none() {
        return false;
    }
    let mut rig = world.resource_mut::<Rig>();
    rig.bones = bones.into_iter().flatten().collect();
    rig.armature = armature.unwrap();
    true
}

fn show(
    display: Res<Display>,
    rig: Res<Rig>,
    mut transforms: Query<&mut Transform>,
    mut labels: Query<&mut Text>,
    mut gizmos: Gizmos,
) {
    if rig.bones.is_empty() {
        return;
    }
    let a = &display.actor;
    let facing = Quat::from_rotation_y(a.yaw);
    *transforms.get_mut(rig.model).unwrap() =
        Transform::from_translation(a.root).with_rotation(facing);
    for (i, &entity) in rig.bones.iter().enumerate() {
        let joint = a.pose[i];
        let (p, r) = if i == 0 {
            let inv = rig.armature.inverse();
            (inv * joint.p, inv * joint.r)
        } else {
            let parent = a.pose[PARENT[i]];
            (
                parent.r.inverse() * (joint.p - parent.p),
                parent.r.inverse() * joint.r,
            )
        };
        let mut transform = transforms.get_mut(entity).unwrap();
        transform.translation = p;
        transform.rotation = r;
    }
    let center = a.root + Vec3::new(0.0, 0.65, 0.18);
    *transforms.get_mut(rig.camera).unwrap() =
        Transform::from_translation(center + Vec3::new(-2.2, 0.78, 1.22))
            .looking_at(center, Vec3::Y);
    let surface = if a.root.z < 1.5 {
        "Flat"
    } else if a.root.z < 3.5 {
        "Slope"
    } else {
        "Stairs"
    };
    labels.get_mut(rig.label).unwrap().0 = format!(
        "{surface}   /   {:.2} s\nDatabase frame {}\nFoot contact   L {:3.0}%   R {:3.0}%",
        display.time,
        a.chosen,
        a.weights[1] * 100.0,
        a.weights[0] * 100.0
    );
    let color = Color::srgb_u8(102, 244, 218);
    let marker = |time| {
        let mut p = path(time).0;
        p.y = ground(p.z).0 + 0.022;
        p
    };
    let mut last = marker(display.time);
    for h in HORIZONS {
        let next = marker(display.time + h);
        gizmos.line(last, next, color);
        gizmos.line(next - Vec3::X * 0.06, next + Vec3::X * 0.06, color);
        last = next;
    }
    for (i, bone) in [3, 7].into_iter().enumerate() {
        if a.weights[i] > 0.75 {
            let foot = a.root + facing * a.pose[bone].p;
            let (y, n) = ground(foot.z);
            let p = Vec3::new(foot.x, y + 0.007, foot.z);
            gizmos.line(p, p + n * 0.15, color);
        }
    }
}

fn update(app: &mut App) {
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

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let bench = args.iter().any(|s| s == "--bench");
    let shots = args
        .iter()
        .position(|s| s == "--shoot")
        .map(|i| PathBuf::from(args.get(i + 1).expect("--shoot DIR")))
        .or_else(|| (!bench).then(|| PathBuf::from("target/ocak-motion-shots")));
    if let Some(dir) = &shots {
        std::fs::create_dir_all(dir).unwrap();
    }
    let assets = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets")
        .canonicalize()
        .unwrap();
    let lib = Library::load(
        &std::fs::read(assets.join("ocak_motion/walk.bin"))
            .expect("Run python ocak/bake_motion.py"),
    );
    if bench {
        bench::cpu_bench(&lib);
    }
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .build()
            .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
            .set(AssetPlugin {
                file_path: assets.to_string_lossy().into_owned(),
                ..default()
            })
            .set(WindowPlugin {
                primary_window: None,
                exit_condition: ExitCondition::DontExit,
                ..default()
            })
            .set(RenderPlugin {
                synchronous_pipeline_compilation: true,
                ..default()
            }),
    );
    if bench {
        app.add_plugins(bevy::render::diagnostic::RenderDiagnosticsPlugin);
    }
    app.insert_resource(Display {
        actor: Actor::new(&lib, 0),
        time: 0.0,
    })
    .add_systems(Update, show);
    while app.plugins_state() == PluginsState::Adding {
        bevy::tasks::tick_global_task_pools_on_main_thread();
    }
    app.finish();
    app.cleanup();
    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            768,
            432,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    course(app.world_mut(), target.clone());
    let start = Instant::now();
    loop {
        update(&mut app);
        if bind(app.world_mut()) {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "Cesium skeleton failed to load"
        );
    }
    let mut total = Duration::ZERO;
    let mut frames = 0;
    let gpu_path = DiagnosticPath::new("render/gpu_frame/elapsed_gpu");
    let mut last_gpu = None;
    let mut gpu_total = 0.0;
    let mut gpu_samples = 0u32;
    for tick in 0..510 {
        let start = Instant::now();
        let t = tick as f32 * DT;
        let mut display = app.world_mut().resource_mut::<Display>();
        display.time = t;
        display.actor.step(&lib, t);
        let shot = match tick {
            78 => Some("01-flat"),
            188 => Some("02-slope"),
            467 => Some("03-stairs"),
            _ => None,
        };
        if let (Some(dir), Some(name)) = (&shots, shot) {
            app.world_mut()
                .spawn(Screenshot::image(target.clone()))
                .observe(save_to_disk(dir.join(format!("{name}.png"))));
        }
        update(&mut app);
        if tick >= 30 && shot.is_none() {
            total += start.elapsed();
            frames += 1;
            if bench {
                if let Some(sample) = app
                    .world()
                    .resource::<DiagnosticsStore>()
                    .get(&gpu_path)
                    .and_then(|d| d.measurement())
                    .filter(|m| Some(m.time) != last_gpu)
                {
                    gpu_total += sample.value;
                    gpu_samples += 1;
                    last_gpu = Some(sample.time);
                }
            }
        }
    }
    for _ in 0..4 {
        update(&mut app);
    }
    if bench {
        if gpu_samples > 0 {
            println!(
                "gpu frame: {:.3} ms ({gpu_samples} timestamps)",
                gpu_total / f64::from(gpu_samples)
            );
        }
        println!(
            "frame time average: {:.3} ms",
            total.as_secs_f64() * 1000.0 / f64::from(frames)
        );
    }
}
