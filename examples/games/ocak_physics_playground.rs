//! A fixed-step physics workshop. Pass --bench or --shoot DIR to run the scripted view.
use bevy::{
    app::AppExit,
    camera::RenderTarget,
    ocak_physics::*,
    prelude::*,
    realism::RealismPlugin,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
    },
    time::TimeUpdateStrategy,
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

#[derive(Resource)]
struct Run {
    bench: bool,
    dir: Option<PathBuf>,
    image: Option<Handle<Image>>,
    start: Option<Instant>,
    ticks: u32,
}

#[derive(Component)]
struct Vehicle;

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = args
        .iter()
        .position(|a| a == "--shoot")
        .map(|i| PathBuf::from(args.get(i + 1).expect("--shoot needs a directory")));
    if let Some(dir) = &dir {
        std::fs::create_dir_all(dir).unwrap();
    }
    let bench = args.iter().any(|a| a == "--bench");
    let mut app = App::new();
    if bench || dir.is_some() {
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )));
    }
    app.add_plugins((DefaultPlugins, RealismPlugin::Raster, OcakPhysicsPlugin))
        .insert_resource(Run {
            bench,
            dir,
            image: None,
            start: None,
            ticks: 0,
        })
        .add_systems(Startup, setup)
        .add_systems(
            FixedUpdate,
            (suspension, |mut run: ResMut<Run>| run.ticks += 1),
        )
        .add_systems(Last, capture)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    mut run: ResMut<Run>,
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
    let mut block = |commands: &mut Commands, pos, size: Vec3, rotation, body, paint: usize| {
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
    let mut camera = commands.spawn((
        Camera3d::default(),
        Transform::from_xyz(19., 17., 26.).looking_at(Vec3::new(0., 2., 0.), Vec3::Y),
    ));
    if run.bench || run.dir.is_some() {
        let image = images.add(Image::new_target_texture(
            960,
            540,
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Rgba8UnormSrgb),
        ));
        camera.insert(RenderTarget::Image(image.clone().into()));
        run.image = Some(image);
    }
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

fn capture(mut commands: Commands, mut run: ResMut<Run>, mut exit: MessageWriter<AppExit>) {
    if run.image.is_none() {
        return;
    }
    if run.ticks == 30 {
        run.start = Some(Instant::now());
    }
    if run.ticks != 150 {
        return;
    }
    if run.bench {
        println!(
            "frame time average: {:.3} ms",
            run.start.unwrap().elapsed().as_secs_f64() * 1000. / 120.
        );
    }
    let image = run.image.take().unwrap();
    if let Some(dir) = &run.dir {
        commands
            .spawn(Screenshot::image(image))
            .observe(save_to_disk(dir.join("workshop.png")))
            .observe(
                |_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                    exit.write(AppExit::Success);
                },
            );
    } else {
        exit.write(AppExit::Success);
    }
}
