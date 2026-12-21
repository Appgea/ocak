//! A fixed-step physics workshop. Pass --bench or --shoot DIR for the scripted views.
use bevy::{
    camera::RenderTarget,
    diagnostic::{DiagnosticPath, DiagnosticsStore},
    ocak_physics::*,
    prelude::*,
    realism::RealismPlugin,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{PollType, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
        RenderPlugin,
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
    winit::WinitPlugin,
};
use ocak_physics_kit::{PhysicsTimings, PhysicsTimingsPlugin};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Component)]
struct Vehicle;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = args
        .iter()
        .position(|a| a == "--shoot")
        .map(|i| PathBuf::from(args.get(i + 1).expect("--shoot needs a directory")));
    let soaking = args.iter().any(|a| a == "--soak");
    let bench = args.iter().any(|a| a == "--bench") || soaking;
    let eye = Vec3::new(19., 17., 26.);
    let view = Transform::from_translation(eye).looking_at(Vec3::new(0., 2., 0.), Vec3::Y);
    let mut app = App::new();
    if bench || dir.is_some() {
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
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1. / 60.,
        )));
    } else {
        app.add_plugins(DefaultPlugins);
    }
    app.add_plugins((RealismPlugin::Raster, OcakPhysicsPlugin, PhysicsTimingsPlugin))
        .add_systems(Startup, setup)
        .add_systems(FixedUpdate, suspension);
    let camera = app.world_mut().spawn((Camera3d::default(), view)).id();
    if !bench && dir.is_none() {
        app.run();
        return;
    }
    app.finish();
    app.cleanup();
    let image = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            960,
            540,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    app.world_mut()
        .entity_mut(camera)
        .insert(RenderTarget::from(image.clone()));
    if let Some(seconds) = args
        .iter()
        .position(|a| a == "--soak")
        .map(|i| args.get(i + 1).and_then(|s| s.parse::<f32>().ok()).expect("--soak needs seconds"))
    {
        soak(&mut app, (seconds * 60.) as usize);
        return;
    }
    let tick = Duration::from_secs_f64(1. / 60.);
    while app.world().resource::<Time<Fixed>>().elapsed() < tick * 30 {
        frame(&mut app);
    }
    let start = Instant::now();
    let path = DiagnosticPath::new("render/gpu_frame/elapsed_gpu");
    let mut gpu = Vec::new();
    let mut last_time = None;
    for _ in 0..120 {
        frame(&mut app);
        if let Some(reading) = app
            .world()
            .resource::<DiagnosticsStore>()
            .get(&path)
            .and_then(|d| d.measurement())
            && last_time != Some(reading.time)
        {
            gpu.push(reading.value);
            last_time = Some(reading.time);
        }
    }
    if bench {
        println!(
            "frame time average: {:.3} ms",
            start.elapsed().as_secs_f64() * 1000. / 120.
        );
        if !gpu.is_empty() {
            gpu.sort_by(f64::total_cmp);
            println!("GPU frame median: {:.3} ms", gpu[gpu.len() / 2]);
        }
    }
    if let Some(dir) = dir {
        std::fs::create_dir_all(&dir).unwrap();
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO));
        for (name, pose) in [
            ("workshop", view),
            (
                "pile",
                Transform::from_xyz(0., 7., 10.).looking_at(Vec3::new(-8., 3., -2.), Vec3::Y),
            ),
        ] {
            app.world_mut().entity_mut(camera).insert(pose);
            for _ in 0..12 {
                frame(&mut app);
            }
            let path = dir.join(format!("{name}.png"));
            let (done, captured) = std::sync::mpsc::sync_channel(1);
            app.world_mut()
                .spawn(Screenshot::image(image.clone()))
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
            let deadline = Instant::now() + Duration::from_secs(60);
            while captured.try_recv().is_err() {
                assert!(Instant::now() < deadline, "screenshot timed out");
                frame(&mut app);
            }
        }
    }
}

/// Runs `frames` frames from the very first one and prints frame time percentiles, the physics
/// step time on its own, and the slowest frames with their physics phases.
fn soak(app: &mut App, frames: usize) {
    let mut wall = Vec::with_capacity(frames);
    let mut phases: Vec<[f32; 5]> = Vec::with_capacity(frames);
    for _ in 0..frames {
        let started = Instant::now();
        frame(app);
        wall.push(started.elapsed().as_secs_f64() * 1000.);
        let t = *app.world().resource::<PhysicsTimings>();
        phases.push([t.broad_phase, t.narrow_phase, t.solver, t.finish, t.total]);
    }
    println!("first frames (ms): {:.1?}", &wall[..8.min(wall.len())]);
    let skip = 10.min(frames / 2);
    let percentiles = |label: &str, values: &[f64]| {
        let mut v = values.to_vec();
        v.sort_by(f64::total_cmp);
        let at = |p: f64| v[((v.len() as f64 * p) as usize).min(v.len() - 1)];
        println!(
            "{label}: p50 {:.3} p95 {:.3} p99 {:.3} p99.9 {:.3} max {:.3} ms over {} frames",
            at(0.5),
            at(0.95),
            at(0.99),
            at(0.999),
            v[v.len() - 1],
            v.len()
        );
    };
    percentiles("frame wall (after 10)", &wall[skip..]);
    let physics: Vec<f64> = phases[skip..].iter().map(|p| p[4] as f64).collect();
    percentiles("physics step (after 10)", &physics);
    let over = wall[skip..].iter().filter(|t| **t > 1000. / 60.).count();
    println!("frames over 16.67 ms: {over} of {}", frames - skip);
    println!("frame time average: {:.3} ms", wall[skip..].iter().sum::<f64>() / (frames - skip) as f64);
    let mut order: Vec<usize> = (skip..frames).collect();
    order.sort_by(|a, b| wall[*b].total_cmp(&wall[*a]));
    for &i in order.iter().take(5) {
        let p = phases[i];
        println!(
            "slow frame {i}: wall {:.1} ms | physics {:.1} (broad {:.1}, narrow {:.1}, solver {:.1}, finish {:.1})",
            wall[i], p[4], p[0], p[1], p[2], p[3]
        );
    }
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
fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let cube = meshes.add(Cuboid::default());
    let sphere = meshes.add(Sphere::new(1.0));
    let paints = [
        (0.23, 0.28, 0.32),
        (0.85, 0.37, 0.10),
        (0.06, 0.48, 0.55),
        (0.67, 0.70, 0.70),
    ]
    .map(|(r, g, b)| {
        materials.add(StandardMaterial {
            base_color: Color::srgb(r, g, b),
            metallic: 0.32,
            perceptual_roughness: 0.4,
            ..default()
        })
    });
    let block = |commands: &mut Commands, pos, size: Vec3, rotation, body, paint: usize| {
        commands
            .spawn((
                body,
                Collider::cuboid(1., 1., 1.),
                Mesh3d(cube.clone()),
                MeshMaterial3d(paints[paint].clone()),
                Transform::from_translation(pos)
                    .with_scale(size)
                    .with_rotation(rotation),
            ))
            .id()
    };
    let flat = Quat::IDENTITY;
    block(
        &mut commands,
        Vec3::new(0., -0.4, 0.),
        Vec3::new(46., 0.8, 31.),
        flat,
        RigidBody::Static,
        0,
    );
    let mut seed = PLAYGROUND_SEED;
    for y in 0..10 {
        for x in 0..10 {
            for z in 0..10 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let offset = ((seed >> 16) as f32 / 65535.0 - 0.5) * 0.06;
                block(
                    &mut commands,
                    Vec3::new(
                        -11. + x as f32 * 0.68 + offset,
                        0.4 + y as f32 * 0.68,
                        -5. + z as f32 * 0.68,
                    ),
                    Vec3::splat(0.62),
                    flat,
                    RigidBody::Dynamic,
                    1 + y % 2,
                );
            }
        }
    }
    for i in 0..28 {
        let tilt = if i == 0 { -0.37 } else { 0. };
        block(
            &mut commands,
            Vec3::new(-11. + i as f32 * 0.55, 0.9, 6.0),
            Vec3::new(0.20, 1.8, 0.78),
            Quat::from_rotation_z(tilt),
            RigidBody::Dynamic,
            1 + i % 3,
        );
    }
    let mut previous = block(
        &mut commands,
        Vec3::new(-2., 8., -3.),
        Vec3::ONE,
        flat,
        RigidBody::Static,
        0,
    );
    let link = Vec3::new(0.54, -0.43, 0.);
    for i in 1..=9 {
        let radius = if i == 9 { 0.86 } else { 0.24 };
        let current = commands
            .spawn((
                RigidBody::Dynamic,
                Collider::sphere(1.),
                Mesh3d(sphere.clone()),
                MeshMaterial3d(paints[3].clone()),
                Transform::from_translation(Vec3::new(-2., 8., -3.) + link * i as f32)
                    .with_scale(Vec3::splat(radius)),
            ))
            .id();
        commands.spawn(
            SphericalJoint::new(previous, current)
                .with_local_anchor1(link * 0.5)
                .with_local_anchor2(-link * 0.5),
        );
        previous = current;
    }
    for i in 0..8 {
        let h = 0.55 * (8 - i) as f32;
        block(
            &mut commands,
            Vec3::new(5. + i as f32 * 0.8, h * 0.5, -4.),
            Vec3::new(0.8, h, 3.),
            flat,
            RigidBody::Static,
            3,
        );
    }
    let torso_pos = Vec3::new(5.5, 6.5, -4.);
    let torso = block(
        &mut commands,
        torso_pos,
        Vec3::new(0.54, 0.8, 0.32),
        flat,
        RigidBody::Dynamic,
        2,
    );
    commands.entity(torso).insert(LinearVelocity(Vec3::X * 2.5));
    for (offset, size, anchor) in [
        (Vec3::Y * 0.61, Vec3::splat(0.36), Vec3::Y * 0.40),
        (
            Vec3::new(-0.4, 0., 0.),
            Vec3::new(0.19, 0.66, 0.20),
            Vec3::new(-0.28, 0.30, 0.),
        ),
        (
            Vec3::new(0.4, 0., 0.),
            Vec3::new(0.19, 0.66, 0.20),
            Vec3::new(0.28, 0.30, 0.),
        ),
        (
            Vec3::new(-0.16, -0.84, 0.),
            Vec3::new(0.23, 0.82, 0.24),
            Vec3::new(-0.16, -0.40, 0.),
        ),
        (
            Vec3::new(0.16, -0.84, 0.),
            Vec3::new(0.23, 0.82, 0.24),
            Vec3::new(0.16, -0.40, 0.),
        ),
    ] {
        let limb = block(
            &mut commands,
            torso_pos + offset,
            size,
            flat,
            RigidBody::Dynamic,
            1,
        );
        commands.spawn(
            SphericalJoint::new(torso, limb)
                .with_local_anchor1(anchor)
                .with_local_anchor2(anchor - offset),
        );
    }
    block(
        &mut commands,
        Vec3::new(12., 0.85, 4.),
        Vec3::new(6., 0.35, 3.8),
        Quat::from_rotation_z(0.24),
        RigidBody::Static,
        3,
    );
    let car = block(
        &mut commands,
        Vec3::new(6., 1.0, 4.),
        Vec3::new(1.8, 0.48, 1.1),
        flat,
        RigidBody::Dynamic,
        2,
    );
    commands.entity(car).insert(Vehicle);
}

fn suspension(
    spatial: SpatialQuery,
    mut cars: Query<(Entity, &Position, &Rotation, Forces), With<Vehicle>>,
) {
    for (entity, pos, rot, mut forces) in &mut cars {
        let filter = SpatialQueryFilter::from_excluded_entities([entity]);
        for x in [-0.68, 0.68] {
            for z in [-0.43, 0.43] {
                let mount = pos.0 + rot.0 * Vec3::new(x, 0., z);
                if let Some(hit) = spatial.cast_ray(mount, Dir3::NEG_Y, 0.8, true, &filter) {
                    let lift = ((0.8 - hit.distance) * 32.
                        - forces.velocity_at_point(mount).y * 4.)
                        .max(0.);
                    forces.apply_force_at_point(Vec3::Y * lift, mount);
                    if pos.0.x < 14. {
                        forces.apply_force(rot.0 * Vec3::X * 0.7);
                    }
                }
            }
        }
    }
}
