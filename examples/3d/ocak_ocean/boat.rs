//! A small boat that floats on the CPU ocean: eight buoyancy points, a rigid body, a sail.
//! It shows how to use `Ocean::height_at` for gameplay.

use super::ocean::Ocean;
use bevy::{
    asset::RenderAssetUsages,
    mesh::{Indices, PrimitiveTopology},
    prelude::*,
};

#[derive(Component)]
pub struct Boat {
    pub vel: Vec3,
    pub ang_vel: Vec3,
    /// Direction the boat tries to sail, radians around Y, 0 = -Z.
    pub heading: f32,
    pub thrust: f32,
}

const MASS: f32 = 650.0;
const POINTS: [Vec3; 8] = [
    Vec3::new(-0.85, -0.3, -2.7),
    Vec3::new(0.85, -0.3, -2.7),
    Vec3::new(-1.0, -0.3, -0.9),
    Vec3::new(1.0, -0.3, -0.9),
    Vec3::new(-1.0, -0.3, 1.0),
    Vec3::new(1.0, -0.3, 1.0),
    Vec3::new(-0.8, -0.3, 2.8),
    Vec3::new(0.8, -0.3, 2.8),
];
const INERTIA: Vec3 = Vec3::new(2560.0, 2700.0, 360.0);

impl Boat {
    pub fn new(heading: f32, thrust: f32) -> Self {
        Self {
            vel: Vec3::ZERO,
            ang_vel: Vec3::ZERO,
            heading,
            thrust,
        }
    }
}

/// One fixed step of boat physics. Water height comes from `ocean.height_at(x, z, t)`.
pub fn step_boat(boat: &mut Boat, tf: &mut Transform, ocean: &mut Ocean, t: f32, dt: f32) {
    let g = 9.81;
    let k = MASS * g / (POINTS.len() as f32 * 0.45);
    let c = 1.1 * (k * MASS / POINTS.len() as f32).sqrt();
    let mut force = Vec3::new(0.0, -MASS * g, 0.0);
    let mut torque = Vec3::ZERO;
    let rot = tf.rotation;
    for p in POINTS {
        let r = rot * p;
        let world = tf.translation + r;
        let h = ocean.height_at(world.x, world.z, t);
        let depth = h - world.y;
        if depth > 0.0 {
            let vp = boat.vel + boat.ang_vel.cross(r);
            let f = (k * depth.min(1.4) - c * vp.y).max(0.0);
            let f = Vec3::new(0.0, f, 0.0);
            force += f;
            torque += r.cross(f);
            // Water drag at each point.
            let drag = Vec3::new(vp.x, 0.0, vp.z) * (-90.0);
            force += drag;
            torque += r.cross(drag);
        }
    }
    // Sail thrust along the heading, with a keel that resists sideways slip.
    let fwd = Quat::from_rotation_y(boat.heading) * Vec3::NEG_Z;
    let hull_fwd = (rot * Vec3::NEG_Z) * Vec3::new(1.0, 0.0, 1.0);
    let hull_fwd = hull_fwd.normalize_or(fwd);
    force += fwd * boat.thrust;
    let side = Vec3::Y.cross(hull_fwd);
    force += -side * side.dot(boat.vel) * 1800.0;
    // Steer the hull toward the heading.
    let err = hull_fwd.cross(fwd).y;
    torque += Vec3::Y * (err * 1800.0 - boat.ang_vel.y * 1400.0);
    // Roll and pitch damping, as water resists the hull turning.
    torque += -boat.ang_vel * Vec3::new(450.0, 0.0, 380.0);

    boat.vel += force / MASS * dt;
    let local = rot.inverse() * torque;
    let alpha = rot * (local / INERTIA);
    boat.ang_vel += alpha * dt;
    tf.translation += boat.vel * dt;
    let w = boat.ang_vel * dt;
    if w.length_squared() > 0.0 {
        tf.rotation = (Quat::from_scaled_axis(w) * tf.rotation).normalize();
    }
}

fn hull_mesh() -> Mesh {
    // Half section from keel to gunwale: (fraction of half beam, height).
    let half: [(f32, f32); 6] = [
        (0.0, -0.62),
        (0.3, -0.55),
        (0.62, -0.38),
        (0.88, -0.05),
        (1.0, 0.4),
        (1.05, 0.85),
    ];
    let mut prof: Vec<(f32, f32)> = half.iter().skip(1).rev().map(|&(x, y)| (-x, y)).collect();
    prof.extend(half.iter().copied());
    let stations = 30;
    let mut pos: Vec<[f32; 3]> = Vec::new();
    let mut uv: Vec<[f32; 2]> = Vec::new();
    for i in 0..=stations {
        let s = i as f32 / stations as f32 * 2.0 - 1.0; // -1 stern .. 1 bow
        let width = if s > 0.0 {
            1.1 * (1.0 - s.powf(2.2)).max(0.0).powf(0.55)
        } else {
            1.1 * (1.0 - 0.28 * s.abs().powi(3))
        };
        let sheer = if s > 0.0 { 0.55 * s.powi(3) } else { 0.18 * s * s };
        let draft = 1.0 - 0.7 * s.max(0.0).powi(2);
        for &(xf, y) in &prof {
            let yy = if y < 0.0 { y * draft } else { y } + sheer;
            pos.push([xf * width, yy, -s * 3.5]);
            uv.push([xf, s]);
        }
    }
    let n = prof.len() as u32;
    let mut idx = Vec::new();
    for i in 0..stations as u32 {
        for j in 0..n - 1 {
            let a = i * n + j;
            let b = a + 1;
            let c = a + n;
            let d = c + 1;
            idx.extend_from_slice(&[a, b, c, b, d, c]);
        }
        // Deck strip between the two gunwales.
        let a = i * n;
        let b = a + n - 1;
        idx.extend_from_slice(&[a, a + n, b, b, a + n, b + n]);
    }
    // Close the transom at the stern.
    for j in 1..n - 1 {
        idx.extend_from_slice(&[0, j + 1, j]);
    }
    Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, pos)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uv)
        .with_inserted_indices(Indices::U32(idx))
        .with_computed_smooth_normals()
}

/// Spawn the boat. Returns the root entity.
pub fn spawn_boat(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
    at: Vec3,
    heading: f32,
) -> Entity {
    let wood = materials.add(StandardMaterial {
        base_color: Color::srgb(0.38, 0.22, 0.12),
        perceptual_roughness: 0.55,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    let white = materials.add(StandardMaterial {
        base_color: Color::srgb(0.86, 0.84, 0.78),
        perceptual_roughness: 0.9,
        double_sided: true,
        cull_mode: None,
        ..default()
    });
    let dark = materials.add(StandardMaterial {
        base_color: Color::srgb(0.12, 0.09, 0.07),
        perceptual_roughness: 0.7,
        ..default()
    });
    let hull = meshes.add(hull_mesh());
    let cabin = meshes.add(Cuboid::new(1.3, 0.75, 1.9));
    let mast = meshes.add(Cylinder::new(0.06, 5.2));
    // A triangle sail, billowed a little to the side.
    let sail = meshes.add(
        Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default())
            .with_inserted_attribute(
                Mesh::ATTRIBUTE_POSITION,
                vec![
                    [0.0, 0.0, -0.9],
                    [0.18, 1.9, -0.8],
                    [0.0, 3.8, -0.75],
                    [0.0, 0.0, 1.9],
                    [0.2, 1.1, 1.0],
                ],
            )
            .with_inserted_indices(Indices::U32(vec![0, 1, 3, 1, 4, 3, 1, 2, 4]))
            .with_computed_smooth_normals(),
    );
    commands
        .spawn((
            Name::new("Boat"),
            Boat::new(heading, 900.0),
            Transform::from_translation(at).with_rotation(Quat::from_rotation_y(heading)),
            Visibility::default(),
        ))
        .with_children(|p| {
            p.spawn((Mesh3d(hull), MeshMaterial3d(wood.clone())));
            p.spawn((
                Mesh3d(cabin),
                MeshMaterial3d(white.clone()),
                Transform::from_xyz(0.0, 1.2, 0.9),
            ));
            p.spawn((
                Mesh3d(mast),
                MeshMaterial3d(dark),
                Transform::from_xyz(0.0, 3.0, -0.8),
            ));
            p.spawn((
                Mesh3d(sail),
                MeshMaterial3d(white),
                Transform::from_xyz(0.0, 1.25, 0.0).with_rotation(Quat::from_rotation_y(0.12)),
            ));
        })
        .id()
}
