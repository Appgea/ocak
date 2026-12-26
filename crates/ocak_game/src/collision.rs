//! A small collision world for kinematic characters and cameras.
//!
//! Level geometry is a list of oriented boxes. A ramp is a tilted box, a stair is a few stacked
//! boxes, a wall is a thin tall box. That covers a blockout level, and it stays exact, fast and
//! deterministic without a physics engine. Meshes can opt in by adding a `Solid` box that matches them.
//!
//! Why no physics crate: the controller needs only "push this capsule out of the level" and
//! "cast a camera ray". Both are a few lines on boxes. A full rigid body engine adds a large
//! dependency, nondeterministic solver order and a version lock to the Bevy release.

use bevy::prelude::*;

/// A solid oriented box in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolidBox {
    /// Box centre.
    pub center: Vec3,
    /// Box rotation.
    pub rotation: Quat,
    /// Half the size along each local axis.
    pub half: Vec3,
}

impl SolidBox {
    /// An axis aligned box from its centre and full size.
    pub fn aligned(center: Vec3, size: Vec3) -> Self {
        Self { center, rotation: Quat::IDENTITY, half: size * 0.5 }
    }

    /// A box with a rotation.
    pub fn new(center: Vec3, rotation: Quat, size: Vec3) -> Self {
        Self { center, rotation, half: size * 0.5 }
    }

    fn to_local(&self, p: Vec3) -> Vec3 {
        self.rotation.inverse() * (p - self.center)
    }

    /// Signed distance from a point to the box surface. Negative inside.
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        box_distance(self.to_local(p).abs() - self.half)
    }

    /// Outward direction at a point: away from the box outside, towards the nearest face inside.
    pub fn normal_at(&self, p: Vec3) -> Vec3 {
        let local = self.to_local(p);
        let q = local.abs() - self.half;
        let outside = q.max(Vec3::ZERO);
        let n_local = if outside.length_squared() > 1e-12 {
            outside * local.signum()
        } else if q.x >= q.y && q.x >= q.z {
            Vec3::X * local.x.signum()
        } else if q.y >= q.z {
            Vec3::Y * local.y.signum()
        } else {
            Vec3::Z * local.z.signum()
        };
        (self.rotation * n_local).normalize_or_zero()
    }

    /// True if `surface` lies on a face that points up at least as much as `min_normal_y`.
    /// This includes the edges of that face, so a capsule perched on a ledge corner still counts as standing on the top.
    pub fn on_walkable_top(&self, surface: Vec3, min_normal_y: f32) -> bool {
        let local = self.to_local(surface);
        let mut best = (0, 0.0_f32);
        for axis in 0..3 {
            let up = (self.rotation * Vec3::AXES[axis]).y;
            if up.abs() > best.1.abs() {
                best = (axis, up);
            }
        }
        let (axis, up) = best;
        if up.abs() < min_normal_y {
            return false;
        }
        (local[axis] * up.signum() - self.half[axis]).abs() < 2e-3
    }

    /// Like `ray_cast` with no inflation, but also returns the outward normal of the face that was hit.
    pub fn ray_cast_normal(&self, origin: Vec3, dir: Vec3, max: f32) -> Option<(f32, Vec3)> {
        let o = self.to_local(origin);
        let d = self.rotation.inverse() * dir;
        let (mut t_min, mut t_max) = (0.0_f32, max);
        let mut enter_axis = None;
        for axis in 0..3 {
            let (oa, da, ha) = (o[axis], d[axis], self.half[axis]);
            if da.abs() < 1e-8 {
                if oa.abs() > ha {
                    return None;
                }
            } else {
                let (mut t0, mut t1) = ((-ha - oa) / da, (ha - oa) / da);
                let sign = if da > 0.0 { -1.0 } else { 1.0 };
                if t0 > t1 {
                    core::mem::swap(&mut t0, &mut t1);
                }
                if t0 > t_min {
                    t_min = t0;
                    enter_axis = Some((axis, sign));
                }
                t_max = t_max.min(t1);
                if t_min > t_max {
                    return None;
                }
            }
        }
        // A ray that starts inside the box has no entry face.
        let (axis, sign) = enter_axis?;
        Some((t_min, self.rotation * (Vec3::AXES[axis] * sign)))
    }

    /// Distance along a ray to the box grown by `inflate` on every side, if the ray hits it.
    ///
    /// Growing the box by a radius gives a sphere cast. Corners come out square, so the cast
    /// stops slightly early at corners. That is the safe side for a camera.
    pub fn ray_cast(&self, origin: Vec3, dir: Vec3, max: f32, inflate: f32) -> Option<f32> {
        let o = self.to_local(origin);
        let d = self.rotation.inverse() * dir;
        let half = self.half + Vec3::splat(inflate);
        let (mut t_min, mut t_max) = (0.0_f32, max);
        for axis in 0..3 {
            let (oa, da, ha) = (o[axis], d[axis], half[axis]);
            if da.abs() < 1e-8 {
                if oa.abs() > ha {
                    return None;
                }
            } else {
                let (mut t0, mut t1) = ((-ha - oa) / da, (ha - oa) / da);
                if t0 > t1 {
                    core::mem::swap(&mut t0, &mut t1);
                }
                t_min = t_min.max(t0);
                t_max = t_max.min(t1);
                if t_min > t_max {
                    return None;
                }
            }
        }
        Some(t_min)
    }
}

/// A capsule: a segment from `bottom` to `top` grown by `radius`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Capsule {
    /// Centre of the bottom sphere.
    pub bottom: Vec3,
    /// Centre of the top sphere.
    pub top: Vec3,
    /// Radius.
    pub radius: f32,
}

/// One place where a capsule overlaps the level.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// Direction to push the capsule out, unit length.
    pub normal: Vec3,
    /// How far it overlaps, in metres.
    pub depth: f32,
    /// The point on the capsule axis that is closest to the box.
    pub axis_point: Vec3,
    /// The point on the box surface that is closest to the capsule axis.
    pub surface: Vec3,
    /// The surface point is on a walkable top face, possibly at its edge.
    pub top_support: bool,
}

/// Every solid in the level.
#[derive(Resource, Clone, Debug, Default)]
pub struct CollisionWorld {
    /// The boxes.
    pub boxes: Vec<SolidBox>,
}

impl CollisionWorld {
    /// A world from a list of boxes.
    pub fn new(boxes: Vec<SolidBox>) -> Self {
        Self { boxes }
    }

    /// Find where `capsule` overlaps the level. At most one contact per box.
    /// `walkable_y` is the smallest face normal height that counts as walkable ground.
    pub fn contacts(&self, capsule: &Capsule, walkable_y: f32) -> Vec<Contact> {
        self.iter_contacts(*capsule, walkable_y).collect()
    }

    pub(crate) fn iter_contacts(&self, capsule: Capsule, walkable_y: f32) -> impl Iterator<Item = Contact> + '_ {
        self.boxes.iter().filter_map(move |solid| capsule_vs_box(&capsule, solid, walkable_y))
    }

    /// True if the capsule overlaps anything by more than `tolerance`.
    pub fn overlaps(&self, capsule: &Capsule, tolerance: f32) -> bool {
        self.iter_contacts(*capsule, 2.0).any(|c| c.depth > tolerance)
    }

    /// The highest surface straight below `origin` within `max`, with its normal. Used to measure a ledge.
    pub fn floor_below(&self, origin: Vec3, max: f32) -> Option<(f32, Vec3)> {
        self.boxes
            .iter()
            .filter_map(|b| b.ray_cast_normal(origin, -Vec3::Y, max))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map(|(t, normal)| (origin.y - t, normal))
    }

    /// Distance along a ray to the first hit, with the ray grown into a sphere of `radius`.
    pub fn ray_cast(&self, origin: Vec3, dir: Vec3, max: f32, radius: f32) -> Option<f32> {
        let dir = dir.normalize_or_zero();
        if dir == Vec3::ZERO {
            return None;
        }
        self.boxes
            .iter()
            .filter_map(|b| b.ray_cast(origin, dir, max, radius))
            .min_by(f32::total_cmp)
    }
}

// q is the signed gap on each axis. Outside, measure the distance to the nearest
// point. Inside, use the signed gap to the nearest face.
fn box_distance(q: Vec3) -> f32 {
    q.max(Vec3::ZERO).length() + q.max_element().min(0.0)
}

#[inline]
fn closest_fraction(distance: impl Fn(f32) -> f32) -> f32 {
    let (mut lo, mut hi) = (0.0_f32, 1.0_f32);
    for _ in 0..22 {
        let a = lo + (hi - lo) / 3.0;
        let b = hi - (hi - lo) / 3.0;
        if distance(a) < distance(b) {
            hi = b;
        } else {
            lo = a;
        }
    }
    (lo + hi) * 0.5
}

/// Overlap of a capsule with one box, found by minimising the box's signed distance along the capsule axis.
/// The signed distance of a convex set is convex, so a ternary search finds the closest point.
pub fn capsule_vs_box(capsule: &Capsule, solid: &SolidBox, walkable_y: f32) -> Option<Contact> {
    let axis = capsule.top - capsule.bottom;
    let at = |t: f32| capsule.bottom + axis * t;
    // Quick reject with a bounding sphere around the box.
    let reach = solid.half.length() + capsule.radius + axis.length();
    if (solid.center - capsule.bottom).length_squared() > reach * reach {
        return None;
    }
    // An upright capsule over an aligned box keeps the same X and Z distances.
    // Test the nearest height first, but keep the same search and tie breaking on contact.
    let fraction = if solid.rotation == Quat::IDENTITY && axis.x == 0.0 && axis.z == 0.0 {
        let q = (capsule.bottom - solid.center).abs() - solid.half;
        let distance = |height: f32| box_distance(Vec3::new(q.x, height - solid.half.y, q.z));
        let y0 = capsule.bottom.y - solid.center.y;
        let y1 = at(1.0).y - solid.center.y;
        // Project the centre onto the segment, including a reversed or zero-length axis.
        let nearest = 0.0_f32.max(y0.min(y1)).min(y0.max(y1)).abs();
        if distance(nearest) >= capsule.radius {
            return None;
        }
        closest_fraction(|t| distance((at(t).y - solid.center.y).abs()))
    } else {
        closest_fraction(|t| solid.signed_distance(at(t)))
    };
    let point = at(fraction);
    let distance = solid.signed_distance(point);
    let depth = capsule.radius - distance;
    if depth <= 0.0 {
        return None;
    }
    let normal = solid.normal_at(point);
    let surface = point - normal * distance;
    Some(Contact {
        normal,
        depth,
        axis_point: point,
        surface,
        top_support: solid.on_walkable_top(surface, walkable_y),
    })
}

/// Marks an entity as level geometry. The box is the entity's own transform: its scale is the
/// full size of the box. Add it next to a `Mesh3d` of a unit cuboid, or alone for an invisible wall.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Solid;

/// Collect the active `Solid` entities whenever the level changes.
pub fn build_world(
    solids: Query<(Entity, Ref<GlobalTransform>), With<Solid>>,
    mut built: Local<Vec<Entity>>,
    mut world: ResMut<CollisionWorld>,
) {
    if solids.count() == built.len()
        && (built.is_empty() || built.len() == world.boxes.len())
        && solids.iter().zip(built.iter()).all(|((entity, transform), id)| {
            entity == *id && !transform.is_changed()
        })
    {
        return;
    }
    built.clear();
    world.boxes.clear();
    for (entity, transform) in &solids {
        let (scale, rotation, translation) = transform.to_scale_rotation_translation();
        built.push(entity);
        world.boxes.push(SolidBox::new(translation, rotation, scale.abs()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn floor() -> SolidBox {
        SolidBox::aligned(Vec3::new(0.0, -0.5, 0.0), Vec3::new(20.0, 1.0, 20.0))
    }

    #[test]
    fn signed_distance_outside_inside_and_surface() {
        let b = SolidBox::aligned(Vec3::ZERO, Vec3::splat(2.0));
        assert!((b.signed_distance(Vec3::new(3.0, 0.0, 0.0)) - 2.0).abs() < 1e-5);
        assert!((b.signed_distance(Vec3::new(0.0, 0.5, 0.0)) + 0.5).abs() < 1e-5);
        assert!(b.signed_distance(Vec3::new(1.0, 0.0, 0.0)).abs() < 1e-5);
        // Corner distance is the diagonal.
        let corner = b.signed_distance(Vec3::new(2.0, 2.0, 2.0));
        assert!((corner - 3.0_f32.sqrt()).abs() < 1e-5);
    }

    #[test]
    fn signed_distance_follows_rotation() {
        let b = SolidBox::new(Vec3::ZERO, Quat::from_rotation_z(core::f32::consts::FRAC_PI_4), Vec3::splat(2.0));
        // A rotated unit square reaches sqrt(2) along the axes.
        assert!(b.signed_distance(Vec3::new(1.2, 0.0, 0.0)) < 0.0);
        assert!(b.signed_distance(Vec3::new(1.5, 0.0, 0.0)) > 0.0);
    }

    #[test]
    fn normal_points_out_of_the_nearest_face() {
        let b = SolidBox::aligned(Vec3::ZERO, Vec3::splat(2.0));
        assert!((b.normal_at(Vec3::new(0.0, 1.2, 0.0)) - Vec3::Y).length() < 1e-5);
        assert!((b.normal_at(Vec3::new(0.0, 0.9, 0.0)) - Vec3::Y).length() < 1e-5);
        assert!((b.normal_at(Vec3::new(-0.9, 0.0, 0.1)) + Vec3::X).length() < 1e-5);
    }

    #[test]
    fn capsule_on_floor_pushes_up() {
        let capsule = Capsule {
            bottom: Vec3::new(0.0, 0.3, 0.0),
            top: Vec3::new(0.0, 1.5, 0.0),
            radius: 0.35,
        };
        let c = capsule_vs_box(&capsule, &floor(), 0.7).expect("0.05 overlap");
        assert!((c.depth - 0.05).abs() < 1e-3, "{}", c.depth);
        assert!((c.normal - Vec3::Y).length() < 1e-3);
    }

    #[test]
    fn capsule_above_floor_has_no_contact() {
        let capsule = Capsule { bottom: Vec3::new(0.0, 0.4, 0.0), top: Vec3::new(0.0, 1.6, 0.0), radius: 0.35 };
        assert!(capsule_vs_box(&capsule, &floor(), 0.7).is_none());
    }

    #[test]
    fn capsule_beside_wall_pushes_sideways() {
        let wall = SolidBox::aligned(Vec3::new(1.0, 1.0, 0.0), Vec3::new(0.2, 2.0, 4.0));
        let capsule = Capsule { bottom: Vec3::new(0.7, 0.4, 0.0), top: Vec3::new(0.7, 1.6, 0.0), radius: 0.35 };
        let c = capsule_vs_box(&capsule, &wall, 0.7).unwrap();
        assert!(c.normal.x < -0.99);
        // The wall face is at x = 0.9, the capsule axis at 0.7 with radius 0.35.
        assert!((c.depth - 0.15).abs() < 1e-3);
        assert!(!c.top_support, "a wall face is not ground");
    }

    #[test]
    fn upright_contacts_keep_the_same_point_as_the_oriented_box_search() {
        let block = SolidBox::aligned(Vec3::new(1.0, -0.5, 2.0), Vec3::new(2.0, 1.0, 2.0));
        // q and -q represent the same rotation. The second takes the general path.
        let oriented = SolidBox { rotation: -Quat::IDENTITY, ..block };
        for (x, z) in [(0.8, 2.1), (2.12, 1.89), (2.2, 3.2), (2.4, 3.4)] {
            for (lo, hi) in [(0.1, 1.4), (-1.6, -1.2), (-2.0, 0.6), (0.6, -2.0), (-0.4, -0.4)] {
                let capsule = Capsule { bottom: Vec3::new(x, lo, z), top: Vec3::new(x, hi, z), radius: 0.35 };
                assert_eq!(capsule_vs_box(&capsule, &block, 0.7), capsule_vs_box(&capsule, &oriented, 0.7));
            }
        }
    }

    #[test]
    fn capsule_deep_inside_a_box_is_pushed_out() {
        let block = SolidBox::aligned(Vec3::ZERO, Vec3::splat(2.0));
        let capsule = Capsule { bottom: Vec3::new(0.0, -0.2, 0.0), top: Vec3::new(0.0, 0.2, 0.0), radius: 0.1 };
        let c = capsule_vs_box(&capsule, &block, 0.7).unwrap();
        assert!(c.depth > 1.0);
    }

    #[test]
    fn a_corner_touch_on_a_ledge_top_counts_as_standing() {
        let ledge = SolidBox::aligned(Vec3::new(0.0, 0.15, -3.0), Vec3::new(6.0, 0.3, 2.0));
        // Sphere centre 0.2 in front of the ledge's front edge (z = -2), resting on the edge.
        let capsule = Capsule { bottom: Vec3::new(0.0, 0.55, -1.8), top: Vec3::new(0.0, 1.8, -1.8), radius: 0.35 };
        let c = capsule_vs_box(&capsule, &ledge, 0.7).expect("touching the edge");
        assert!(c.top_support, "the edge belongs to the top face");
        assert!(c.normal.y < 0.99, "the contact normal is tilted: {}", c.normal);
        // A capsule whose axis ends below the edge touches the front face, which is not ground.
        let low = Capsule { bottom: Vec3::new(0.0, 0.1, -1.8), top: Vec3::new(0.0, 0.25, -1.8), radius: 0.35 };
        assert!(!capsule_vs_box(&low, &ledge, 0.7).unwrap().top_support);
    }

    #[test]
    fn ray_cast_normal_reports_the_face() {
        let b = SolidBox::aligned(Vec3::new(0.0, 0.5, 0.0), Vec3::splat(1.0));
        let (t, n) = b.ray_cast_normal(Vec3::new(0.0, 5.0, 0.0), -Vec3::Y, 20.0).unwrap();
        assert!((t - 4.0).abs() < 1e-5 && (n - Vec3::Y).length() < 1e-5);
        let (t, n) = b.ray_cast_normal(Vec3::new(-5.0, 0.5, 0.0), Vec3::X, 20.0).unwrap();
        assert!((t - 4.5).abs() < 1e-5 && (n + Vec3::X).length() < 1e-5);
    }

    #[test]
    fn floor_below_finds_the_highest_surface() {
        let world = CollisionWorld::new(vec![floor(), SolidBox::aligned(Vec3::new(0.0, 0.15, 0.0), Vec3::new(2.0, 0.3, 2.0))]);
        let (y, n) = world.floor_below(Vec3::new(0.0, 2.0, 0.0), 5.0).unwrap();
        assert!((y - 0.3).abs() < 1e-5 && n.y > 0.99);
        let (y, _) = world.floor_below(Vec3::new(5.0, 2.0, 0.0), 5.0).unwrap();
        assert!(y.abs() < 1e-5);
        assert!(world.floor_below(Vec3::new(5.0, 2.0, 0.0), 1.0).is_none());
    }

    #[test]
    fn ray_cast_hits_and_misses() {
        let wall = SolidBox::aligned(Vec3::new(0.0, 1.0, -5.0), Vec3::new(4.0, 2.0, 0.5));
        let hit = wall.ray_cast(Vec3::new(0.0, 1.0, 0.0), -Vec3::Z, 20.0, 0.0).unwrap();
        assert!((hit - 4.75).abs() < 1e-4);
        assert!(wall.ray_cast(Vec3::new(10.0, 1.0, 0.0), -Vec3::Z, 20.0, 0.0).is_none());
        assert!(wall.ray_cast(Vec3::new(0.0, 1.0, 0.0), -Vec3::Z, 3.0, 0.0).is_none());
        // Growing the box makes the cast stop earlier and catch near misses.
        let wide = wall.ray_cast(Vec3::new(2.2, 1.0, 0.0), -Vec3::Z, 20.0, 0.3).unwrap();
        assert!((wide - 4.45).abs() < 1e-4);
    }

    #[test]
    fn world_ray_cast_returns_nearest() {
        let world = CollisionWorld::new(vec![
            SolidBox::aligned(Vec3::new(0.0, 0.0, -10.0), Vec3::splat(2.0)),
            SolidBox::aligned(Vec3::new(0.0, 0.0, -4.0), Vec3::splat(2.0)),
        ]);
        let hit = world.ray_cast(Vec3::ZERO, -Vec3::Z, 50.0, 0.0).unwrap();
        assert!((hit - 3.0).abs() < 1e-4);
    }

    #[test]
    fn capsule_that_only_touches_the_floor_has_no_contact() {
        // The floor top is at y = 0 and the bottom sphere centre sits exactly one radius above
        // it, so the overlap is exactly zero: touching is not overlapping.
        let capsule = Capsule {
            bottom: Vec3::new(0.0, 0.35, 0.0),
            top: Vec3::new(0.0, 1.5, 0.0),
            radius: 0.35,
        };
        let contact = capsule_vs_box(&capsule, &floor(), 0.7);
        // A float rounding of the depth to a hair above zero is still a touch, not an overlap.
        assert!(contact.map_or(true, |c| c.depth < 1e-4), "{:?}", contact);
        assert!(!CollisionWorld::new(vec![floor()]).overlaps(&capsule, 1e-4));
    }

    #[test]
    fn zero_size_box_collides_like_a_solid_point() {
        // A box with zero extent has q = p - half = p, so its signed distance is the plain
        // distance to its centre: a capsule whose bottom sphere is 0.3 m away with radius 0.4 m
        // overlaps by 0.4 - 0.3 = 0.1 m and the surface point is the box centre itself.
        let zero = SolidBox::aligned(Vec3::ZERO, Vec3::ZERO);
        let capsule = Capsule {
            bottom: Vec3::new(0.0, 0.3, 0.0),
            top: Vec3::new(0.0, 1.5, 0.0),
            radius: 0.4,
        };
        let contact = capsule_vs_box(&capsule, &zero, 0.7).expect("point body contact");
        assert!((contact.depth - 0.1).abs() < 1e-3, "{}", contact.depth);
        assert!(contact.normal.distance(Vec3::Y) < 1e-3, "{:?}", contact.normal);
        assert!(contact.surface.distance(Vec3::ZERO) < 1e-3, "{:?}", contact.surface);
        // Past the radius there is nothing left to hit.
        let far = Capsule { bottom: Vec3::new(0.0, 0.5, 0.0), top: Vec3::new(0.0, 1.5, 0.0), radius: 0.4 };
        assert!(capsule_vs_box(&far, &zero, 0.7).is_none());
    }

    fn level() -> App {
        let mut app = App::new();
        app.init_resource::<CollisionWorld>().add_systems(Update, build_world);
        app.world_mut().spawn((Solid, GlobalTransform::from(
            Transform::from_xyz(0.0, -0.5, 0.0).with_scale(Vec3::new(20.0, 1.0, 20.0)),
        )));
        app
    }

    fn door(z: f32, width: f32) -> GlobalTransform {
        Transform::from_xyz(0.0, 1.5, z).with_scale(Vec3::new(width, 3.0, 0.5)).into()
    }

    fn view_distance(app: &App) -> Option<f32> {
        app.world().resource::<CollisionWorld>().ray_cast(Vec3::Y, -Vec3::Z, 8.0, 0.25)
    }

    #[test]
    fn opening_a_door_lets_the_player_through() {
        use crate::controller::{CharacterInput, CharacterState, ControllerConfig, step_character};
        let mut app = level();
        let gate = app.world_mut().spawn((Solid, door(-3.0, 6.0))).id();
        app.update();
        let mut hero = CharacterState::at(Vec3::ZERO);
        let move_ahead = |app: &App, hero: &mut CharacterState| {
            let input = CharacterInput { wish: -Vec3::Z, ..default() };
            let cfg = ControllerConfig::default();
            let world = app.world().resource::<CollisionWorld>();
            for _ in 0..60 {
                step_character(hero, &input, &cfg, world, 1.0 / 60.0);
            }
        };
        move_ahead(&app, &mut hero);
        assert!(hero.feet.z > -2.75 && hero.feet.z < -2.3);
        app.world_mut().entity_mut(gate).remove::<Solid>();
        app.update();
        move_ahead(&app, &mut hero);
        assert!(hero.feet.z < -5.0, "still blocked at {:?}", hero.feet);
        assert!(hero.grounded);
    }

    #[test]
    fn closing_a_stationary_door_stops_the_camera() {
        let mut app = level();
        let gate = app.world_mut().spawn(door(-3.0, 6.0)).id();
        app.update();
        assert_eq!(view_distance(&app), None);
        app.world_mut().entity_mut(gate).insert(Solid);
        app.update();
        assert_eq!(view_distance(&app), Some(2.5));
    }

    #[test]
    fn despawning_the_last_wall_clears_the_way() {
        let mut app = App::new();
        app.init_resource::<CollisionWorld>().add_systems(Update, build_world);
        let gate = app.world_mut().spawn((Solid, door(-2.0, 6.0))).id();
        app.update();
        assert_eq!(view_distance(&app), Some(1.5));
        app.world_mut().despawn(gate);
        app.update();
        assert_eq!(view_distance(&app), None);
    }

    #[test]
    fn swapping_active_doors_preserves_only_the_current_wall() {
        use bevy::ecs::entity_disabling::Disabled;
        let mut app = level();
        let near = app.world_mut().spawn((Solid, door(-2.0, 6.0))).id();
        let far = app.world_mut().spawn((Solid, door(-5.0, 6.0), Disabled)).id();
        app.update();
        assert_eq!(view_distance(&app), Some(1.5));
        app.world_mut().entity_mut(near).insert(Disabled);
        app.world_mut().entity_mut(far).remove::<Disabled>();
        app.update();
        assert_eq!(view_distance(&app), Some(4.5));
        app.world_mut().entity_mut(far).insert(door(-4.0, 6.0));
        app.update();
        assert_eq!(view_distance(&app), Some(3.5));
    }

    #[test]
    fn a_mirrored_door_still_blocks_the_camera() {
        let mut app = level();
        app.world_mut().spawn((Solid, door(-3.0, -6.0)));
        app.update();
        assert_eq!(view_distance(&app), Some(2.5));
    }
}
