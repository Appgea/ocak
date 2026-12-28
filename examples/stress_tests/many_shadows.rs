//! A wide land with very many objects under one sun, to test what visibility and shadows cost.
//!
//! Nearly all objects stand still and a few of them walk. The camera glides slowly over the land, so
//! every frame sees new objects at its edges and the shadow maps move along.
//!
//! `cargo run --release --example many_shadows -- --help` lists the options.

mod offscreen_bench;

use std::{f32::consts::TAU, path::PathBuf};

use argh::FromArgs;
use bevy::{
    diagnostic::{FrameTimeDiagnosticsPlugin, LogDiagnosticsPlugin},
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap},
    mesh::ConeAnchor,
    prelude::*,
    window::{PresentMode, WindowResolution},
    winit::WinitSettings,
};

#[derive(FromArgs, Resource)]
/// very many objects under one sun
struct Args {
    /// measure a fixed offscreen flight and exit
    #[argh(switch)]
    bench: bool,

    /// write the last picture of the flight to this directory
    #[argh(option)]
    shoot: Option<PathBuf>,

    /// the number of objects
    #[argh(option, default = "100_000")]
    count: usize,

    /// how many objects in a thousand walk around
    #[argh(option, default = "10")]
    moving: usize,

    /// how far from the camera shadows reach, in meters
    #[argh(option, default = "400.0")]
    reach: f32,

    /// the side of each shadow map in pixels
    #[argh(option, default = "2048")]
    shadow_map: usize,

    /// into how many shadow maps the view is split
    #[argh(option, default = "4")]
    cascades: usize,

    /// keep the camera where it is
    #[argh(switch)]
    still: bool,
}

/// The side of a tile of the land in meters.
const TILE: f32 = 7.0;

/// Seconds that pass in one frame of a measured flight, so that every run shows the same pictures.
const STEP: f32 = 1.0 / 60.0;

fn main() {
    let args: Args = argh::from_env();
    offscreen_bench::limit_threads();
    let mut app = App::new();
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "many_shadows".into(),
                present_mode: PresentMode::AutoNoVsync,
                resolution: WindowResolution::new(1920, 1080).with_scale_factor_override(1.0),
                ..default()
            }),
            ..default()
        }),
        FrameTimeDiagnosticsPlugin::default(),
        LogDiagnosticsPlugin::default(),
    ))
    .insert_resource(WinitSettings::continuous())
    .insert_resource(ClearColor(Color::srgb(0.80, 0.84, 0.90)))
    .insert_resource(DirectionalLightShadowMap {
        size: args.shadow_map,
    })
    .add_systems(Startup, setup)
    .add_systems(Update, walk);
    if !args.still {
        app.add_systems(Update, glide);
    }
    if args.bench || args.shoot.is_some() {
        offscreen_bench::install(&mut app, args.shoot.clone());
    }
    app.insert_resource(args).run();
}

/// Goes around in a circle.
#[derive(Component)]
struct Walker {
    center: Vec3,
    radius: f32,
    angle: f32,
    speed: f32,
}

/// A number from 0 to 1 that depends on nothing but its arguments.
fn chance(x: i32, z: i32, salt: u32) -> f32 {
    let mut hash = (x as u32).wrapping_mul(0x9E37_79B1)
        ^ (z as u32).wrapping_mul(0x85EB_CA77)
        ^ salt.wrapping_mul(0xC2B2_AE3D);
    hash = (hash ^ (hash >> 15)).wrapping_mul(0x2C1B_3C6D);
    hash = (hash ^ (hash >> 12)).wrapping_mul(0x297A_2D39);
    (hash ^ (hash >> 15)) as f32 / u32::MAX as f32
}

/// Like [`chance`], but neighbors have similar numbers. Patches are about `size` tiles wide.
fn patches(x: i32, z: i32, size: i32, salt: u32) -> f32 {
    let (left, top) = (x.div_euclid(size), z.div_euclid(size));
    let ease = |rest: i32| {
        let t = rest as f32 / size as f32;
        t * t * (3.0 - 2.0 * t)
    };
    let (across, down) = (ease(x.rem_euclid(size)), ease(z.rem_euclid(size)));
    let row = |z| chance(left, z, salt).lerp(chance(left + 1, z, salt), across);
    row(top).lerp(row(top + 1), down)
}

fn setup(
    mut commands: Commands,
    args: Res<Args>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let mut paint = |red, green, blue| {
        materials.add(StandardMaterial {
            base_color: Color::srgb(red, green, blue),
            perceptual_roughness: 0.95,
            reflectance: 0.2,
            ..default()
        })
    };
    let leaves = [
        paint(0.26, 0.42, 0.20),
        paint(0.34, 0.50, 0.22),
        paint(0.20, 0.36, 0.24),
        paint(0.62, 0.50, 0.20),
    ];
    let walls = [
        paint(0.90, 0.85, 0.74),
        paint(0.82, 0.72, 0.58),
        paint(0.86, 0.86, 0.84),
    ];
    let roofs = [paint(0.66, 0.27, 0.18), paint(0.52, 0.24, 0.18)];
    let clothes = [
        paint(0.75, 0.16, 0.14),
        paint(0.16, 0.30, 0.62),
        paint(0.92, 0.80, 0.42),
    ];
    let bark = paint(0.36, 0.26, 0.18);
    let stone = paint(0.55, 0.55, 0.54);
    let grass = paint(0.47, 0.56, 0.30);

    let trunk = meshes.add(Cylinder::new(0.18, 1.6).mesh().resolution(6));
    let fir = meshes.add(
        Cone::new(1.5, 5.0)
            .mesh()
            .resolution(9)
            .anchor(ConeAnchor::Base),
    );
    let crown = meshes.add(Sphere::new(1.7).mesh().ico(1).unwrap());
    let house = meshes.add(Cuboid::new(4.0, 3.0, 5.0));
    let roof = meshes.add(
        Cone::new(3.9, 2.4)
            .mesh()
            .resolution(4)
            .anchor(ConeAnchor::Base),
    );
    let chimney = meshes.add(Cuboid::new(0.6, 1.6, 0.6));
    let rock = meshes.add(Sphere::new(0.6).mesh().ico(1).unwrap());
    let person = meshes.add(
        Capsule3d::new(0.3, 1.1)
            .mesh()
            .longitudes(8)
            .latitudes(4)
            .rings(0),
    );

    // The land is round. Its tiles are filled from the middle outwards, until all objects stand.
    let side = (args.count as f32).sqrt().ceil() as i32;
    let mut tiles: Vec<_> = (-side..=side)
        .flat_map(|x| (-side..=side).map(move |z| (x, z)))
        .collect();
    tiles.sort_by_key(|&(x, z)| (x * x + z * z, x, z));

    let walkers = args.count * args.moving / 1000;
    let mut left = args.count - walkers;
    let mut place = |mesh: &Handle<Mesh>, material: &Handle<StandardMaterial>, at: Transform| {
        if left > 0 {
            left -= 1;
            commands.spawn((Mesh3d(mesh.clone()), MeshMaterial3d(material.clone()), at));
        }
        left > 0
    };

    let mut width = 0.0f32;
    for (x, z) in tiles {
        // Two roads in every village cross at each tenth tile.
        let village = patches(x, z, 24, 1) > 0.62;
        if village && (x.rem_euclid(10) == 0 || z.rem_euclid(10) == 0) {
            continue;
        }
        let middle = vec3(x as f32, 0.0, z as f32) * TILE;
        width = width.max(middle.length() + TILE);
        let pick = |salt, among: usize| (chance(x, z, salt) * among as f32) as usize % among;

        let more = if village {
            let quarter = Quat::from_rotation_y(pick(2, 4) as f32 * TAU / 4.0);
            let size = 0.8 + 0.4 * chance(x, z, 3);
            let corner = |offset: Vec3| {
                Transform::from_translation(middle + quarter * (offset * size))
                    .with_rotation(quarter)
                    .with_scale(Vec3::splat(size))
            };
            place(&house, &walls[pick(4, 3)], corner(vec3(0.0, 1.5, 0.0)));
            // A cone with four sides has its corners on the axes.
            let turned = corner(vec3(0.0, 3.0, 0.0))
                * Transform::from_rotation(Quat::from_rotation_y(TAU / 8.0));
            place(&roof, &roofs[pick(5, 2)], turned);
            place(&chimney, &stone, corner(vec3(1.1, 4.6, 1.2)))
        } else if chance(x, z, 6) < 0.25 + 0.75 * patches(x, z, 11, 7) {
            let size = 0.7 + 0.8 * chance(x, z, 8);
            let shift = vec3(chance(x, z, 9) - 0.5, 0.0, chance(x, z, 10) - 0.5) * TILE * 0.7;
            let tree = |height: f32| {
                Transform::from_translation(middle + shift + Vec3::Y * height * size)
                    .with_rotation(Quat::from_rotation_y(TAU * chance(x, z, 11)))
                    .with_scale(Vec3::splat(size))
            };
            place(&trunk, &bark, tree(0.8));
            if patches(x, z, 17, 12) > 0.5 {
                place(&fir, &leaves[pick(13, 3)], tree(1.2))
            } else {
                place(&crown, &leaves[pick(13, 4)], tree(2.7))
            }
        } else {
            let lying = Transform::from_translation(middle + vec3(1.0, 0.1, -1.5))
                .with_rotation(Quat::from_rotation_y(TAU * chance(x, z, 14)))
                .with_scale(vec3(1.4, 0.8, 1.0) * (0.5 + chance(x, z, 15)));
            place(&rock, &stone, lying)
        };
        if !more {
            break;
        }
    }

    for i in 0..walkers as i32 {
        // More of them walk in the middle of the land, where the camera is.
        let from_middle = width * chance(i, 0, 16) * 0.7;
        let center = Quat::from_rotation_y(TAU * chance(i, 0, 17)) * (Vec3::X * from_middle);
        commands.spawn((
            Mesh3d(person.clone()),
            MeshMaterial3d(clothes[i as usize % 3].clone()),
            Walker {
                center: center + Vec3::Y * 0.85,
                radius: 2.0 + 8.0 * chance(i, 0, 18),
                angle: TAU * chance(i, 0, 19),
                speed: 0.1 + 0.3 * chance(i, 0, 20),
            },
        ));
    }

    commands.spawn((
        Mesh3d(meshes.add(Circle::new(width + 2000.0).mesh().resolution(64))),
        MeshMaterial3d(grass),
        Transform::from_rotation(Quat::from_rotation_x(-TAU / 4.0)),
    ));

    commands.spawn((
        DirectionalLight {
            color: Color::srgb(1.0, 0.90, 0.74),
            illuminance: 11_000.0,
            shadow_maps_enabled: true,
            ..default()
        },
        CascadeShadowConfigBuilder {
            first_cascade_far_bound: args.reach / 8.0,
            maximum_distance: args.reach,
            num_cascades: args.cascades,
            ..default()
        }
        .build(),
        Transform::default().looking_to(vec3(-0.75, -0.55, -0.35), Vec3::Y),
    ));

    commands.spawn((
        Camera3d::default(),
        AmbientLight {
            color: Color::srgb(0.72, 0.82, 1.0),
            brightness: 450.0,
            ..default()
        },
        DistanceFog {
            color: Color::srgb(0.80, 0.84, 0.90),
            directional_light_color: Color::srgba(1.0, 0.88, 0.7, 0.35),
            directional_light_exponent: 20.0,
            falloff: FogFalloff::from_visibility_squared(1500.0),
        },
        Transform::from_xyz(-20.0, 38.0, 120.0).looking_at(vec3(0.0, 0.0, 0.0), Vec3::Y),
    ));
}

/// The time to move on in this frame.
fn step(time: &Time, args: &Args) -> f32 {
    if args.bench || args.shoot.is_some() {
        STEP
    } else {
        time.delta_secs()
    }
}

fn walk(time: Res<Time>, args: Res<Args>, mut walkers: Query<(&mut Transform, &mut Walker)>) {
    let step = step(&time, &args);
    for (mut transform, mut walker) in &mut walkers {
        walker.angle += walker.speed * step;
        let around = Quat::from_rotation_y(walker.angle);
        *transform =
            Transform::from_translation(walker.center + around * (Vec3::X * walker.radius))
                .with_rotation(around);
    }
}

/// Flies ahead at 4 meters a second and turns slowly.
fn glide(time: Res<Time>, args: Res<Args>, mut camera: Single<&mut Transform, With<Camera3d>>) {
    let step = step(&time, &args);
    camera.rotate_y(0.01 * step);
    let ahead = camera.forward().with_y(0.0).normalize();
    camera.translation += ahead * (4.0 * step);
}
