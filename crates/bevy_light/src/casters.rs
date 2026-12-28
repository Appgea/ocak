//! Finds out what can throw a shadow of a [`DirectionalLight`] on something that a camera sees.
//!
//! A cascade is a square around its part of the view, large enough for every direction that the camera may turn to.
//! More than half of what lies in the square throws its shadow beside the view, and need not be drawn. And what is
//! drawn, such as the ground, need not fill all of the shadow map.

use core::f32::consts::SQRT_2;

use bevy_camera::Projection;
use bevy_math::{Affine3A, Mat4, URect, Vec2, Vec3A};
use bevy_shape::HalfSpace;
use bevy_transform::components::GlobalTransform;
use smallvec::SmallVec;

use crate::{cascade::Cascade, CascadeShadowConfig, DirectionalLight};

/// Three corners of each side of a frustum, numbered as in
/// [`CameraProjection::get_frustum_corners`](bevy_camera::CameraProjection::get_frustum_corners). The near end may
/// be a single point.
const SIDES: [[usize; 3]; 6] = [
    [0, 1, 2],
    [4, 5, 6],
    [4, 5, 0],
    [5, 6, 1],
    [6, 7, 2],
    [7, 4, 3],
];

/// The two corners of each edge.
const EDGES: [[usize; 2]; 12] = [
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
];

/// Returns planes that have everything before them which can throw a shadow on what the camera sees in this cascade.
/// `None` if that is not known, then the whole cascade counts.
pub(crate) fn planes_around_casters(
    light: &DirectionalLight,
    light_transform: &GlobalTransform,
    config: &CascadeShadowConfig,
    number: usize,
    cascade: &Cascade,
    projection: &Projection,
    camera_transform: &GlobalTransform,
) -> Option<SmallVec<[HalfSpace; 12]>> {
    // The search for the size of a soft shadow has no limit.
    #[cfg(feature = "experimental_pbr_pcss")]
    if light.soft_shadow_size.is_some() {
        return None;
    }
    // What is nearer than the shadows should begin still looks for them in the first cascade.
    let first_near = match projection {
        Projection::Perspective(_) => 0.0,
        Projection::Orthographic(projection) => projection.near.min(config.minimum_distance),
        Projection::Custom(_) => return None,
    };
    let (near, far) = near_and_far(config, number, first_near)?;

    // Seen from the camera the numbers are small, so there they are more exact.
    let Affine3A {
        matrix3: rotation,
        translation: camera,
    } = camera_transform.affine();
    let corners = projection
        .get_frustum_corners(-near, -far)
        .map(|corner| rotation * corner);

    // The shader gets the bias with a factor for the worst case, which is a diagonal.
    let normal_bias = light.shadow_normal_bias * SQRT_2;
    let margin = reach_of_shader(
        normal_bias,
        light.shadow_depth_bias,
        cascade.texel_size,
        camera,
    );
    let to_light = light_transform.rotation() * Vec3A::Z;
    let mut planes = planes_around(&corners, to_light, margin);
    for plane in &mut planes {
        let normal = plane.normal();
        *plane = HalfSpace::new(normal.extend(plane.d() - normal.dot(camera)));
    }
    Some(planes)
}

/// Returns the part of the shadow map of a cascade, in texels, in which the shader can look for shadows on what the
/// camera sees. Nothing outside of it needs to be drawn. `None` if that is not known, then the whole map counts.
///
/// This is not for lights with soft shadows, and not for a world with a [`TransmittedShadowReceiver`], which looks
/// deeper. The biases are those that the shader gets.
///
/// [`TransmittedShadowReceiver`]: crate::TransmittedShadowReceiver
pub fn seen_part_of_shadow_map(
    clip_from_view: &Mat4,
    camera_transform: &GlobalTransform,
    config: &CascadeShadowConfig,
    number: usize,
    cascade: &Cascade,
    normal_bias: f32,
    depth_bias: f32,
    map_size: u32,
) -> Option<URect> {
    let [x, y, z, w] = [
        clip_from_view.x_axis,
        clip_from_view.y_axis,
        clip_from_view.z_axis,
        clip_from_view.w_axis,
    ];
    if [x.y, x.w, y.x, y.w] != [0.0; 4] {
        return None;
    }
    let first_near = match (z.w, w.w) {
        (-1.0, 0.0) => 0.0,
        // The near end has the depth one.
        (0.0, 1.0) if x.z == 0.0 && y.z == 0.0 => ((w.z - 1.0) / z.z).min(config.minimum_distance),
        _ => return None,
    };
    let (near, far) = near_and_far(config, number, first_near)?;

    let camera = camera_transform.translation_vec3a();
    // The map can be smaller than the cascade was made for.
    let texel = 2.0 / (cascade.clip_from_cascade.x_axis.x * map_size as f32);
    let margin = reach_of_shader(
        normal_bias,
        depth_bias,
        texel.max(cascade.texel_size),
        camera,
    ) / texel;
    let (mut from, mut to) = (Vec2::INFINITY, Vec2::NEG_INFINITY);
    for depth in [-near, -far] {
        let scale = z.w * depth + w.w;
        for (side, height) in [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] {
            let corner = Vec3A::new(
                (side * scale - z.x * depth - w.x) / x.x,
                (height * scale - z.y * depth - w.y) / y.y,
                depth,
            );
            let corner = camera_transform.affine().transform_point3a(corner);
            let place = cascade.clip_from_world.project_point3a(corner);
            let place = Vec2::new(0.5 + 0.5 * place.x, 0.5 - 0.5 * place.y) * map_size as f32;
            from = from.min(place);
            to = to.max(place);
        }
    }
    if !(from.is_finite() && to.is_finite() && margin.is_finite()) {
        return None;
    }
    let end = Vec2::splat(map_size as f32);
    let from = (from - margin).floor().clamp(Vec2::ZERO, end);
    let to = (to + margin).ceil().clamp(from, end);
    Some(URect::from_corners(from.as_uvec2(), to.as_uvec2()))
}

/// Where the part of the view for a cascade begins and ends. Neighbors overlap.
fn near_and_far(
    config: &CascadeShadowConfig,
    number: usize,
    first_near: f32,
) -> Option<(f32, f32)> {
    let far = *config.bounds.get(number)?;
    let near = match number {
        0 => first_near,
        _ => (1.0 - config.overlap_proportion) * config.bounds[number - 1],
    };
    Some((near, far))
}

/// How far from a fragment the shader looks for its shadow: the filters use up to five texels, and one of them a bit
/// more than a centimeter.
fn reach_of_shader(normal_bias: f32, depth_bias: f32, texel: f32, camera: Vec3A) -> f32 {
    (normal_bias.abs() + 6.0) * texel + depth_bias.abs() + 0.02 + 1e-5 * camera.abs().max_element()
}

/// Returns planes around the space that `corners` cover when they are drawn out toward the light without end.
fn planes_around(corners: &[Vec3A; 8], to_light: Vec3A, margin: f32) -> SmallVec<[HalfSpace; 12]> {
    let size = corners.iter().fold(0.0, |size: f32, corner| {
        size.max(corner.abs().max_element())
    });
    let slack = 1e-5 * size;

    let mut planes = SmallVec::<[HalfSpace; 12]>::new();
    // Every plane that does not turn its back on the light or on a corner is right, wherever it comes from.
    let mut add = |normal: Vec3A, corner: usize| {
        let Some(normal) = normal.try_normalize() else {
            return;
        };
        for normal in [normal, -normal] {
            let distance = -normal.dot(corners[corner]);
            let known = planes
                .iter()
                .any(|plane: &HalfSpace| plane.normal().dot(normal) > 1.0 - 1e-6);
            if normal.dot(to_light) >= -1e-6
                && corners.iter().all(|&c| normal.dot(c) + distance >= -slack)
                && !known
                && planes.len() < 12
            {
                planes.push(HalfSpace::new(normal.extend(distance + slack + margin)));
            }
        }
    };
    for [a, b, c] in SIDES {
        add((corners[b] - corners[a]).cross(corners[c] - corners[a]), a);
    }
    // The outline that the light sees consists of edges.
    for [a, b] in EDGES {
        let edge = (corners[b] - corners[a]).normalize_or_zero();
        let normal = edge.cross(to_light);
        // The direction of a tiny difference is not exact enough.
        if normal.length_squared() > 1e-6 {
            add(normal, a);
        }
    }
    planes
}

#[cfg(test)]
mod tests {
    use bevy_camera::{CameraProjection, OrthographicProjection, PerspectiveProjection};
    use bevy_math::{Mat3A, Quat, Rect, Vec3, Vec3Swizzles};

    use bevy_asset::Handle;
    use bevy_camera::{
        primitives::{Aabb, CascadesFrusta, Frustum},
        visibility::{
            check_visibility_cpu_culling, CascadesVisibleEntities, InheritedVisibility, Visibility,
            VisibilityIndex,
        },
        Camera,
    };
    use bevy_ecs::{prelude::*, system::RunSystemOnce};
    use bevy_mesh::Mesh3d;
    use bevy_shape::ViewFrustum;
    use bevy_transform::components::Transform;

    use crate::{
        cascade::calculate_cascade, check_dir_light_mesh_visibility, Cascades,
        TransmittedShadowReceiver,
    };

    use super::*;

    struct Random(u32);

    impl Random {
        /// A number from zero to one.
        fn part(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 17;
            self.0 ^= self.0 << 5;
            (self.0 >> 8) as f32 / (1 << 24) as f32
        }

        fn between(&mut self, from: f32, to: f32) -> f32 {
            from + (to - from) * self.part()
        }

        fn direction(&mut self) -> Vec3A {
            loop {
                let v = Vec3A::new(self.part(), self.part(), self.part()) * 2.0 - 1.0;
                if (0.01..1.0).contains(&v.length_squared()) {
                    return v.normalize();
                }
            }
        }
    }

    fn holds(planes: &[HalfSpace], point: Vec3A) -> bool {
        planes
            .iter()
            .all(|plane| plane.normal().dot(point) + plane.d() >= 0.0)
    }

    /// A point of the slice, with its place between left and right, bottom and top, near and far from zero to one.
    fn inside(corners: &[Vec3A; 8], [x, y, z]: [f32; 3]) -> Vec3A {
        let end = |c: usize| {
            let right = corners[c].lerp(corners[c + 1], y);
            let left = corners[c + 3].lerp(corners[c + 2], y);
            left.lerp(right, x)
        };
        end(0).lerp(end(4), z)
    }

    /// Whether the ray from `point` away from the light goes through the slice, tried at many places.
    fn shades(planes_of_slice: &[HalfSpace], point: Vec3A, to_light: Vec3A) -> bool {
        let (mut from, mut to) = (0.0_f32, f32::INFINITY);
        for plane in planes_of_slice {
            let distance = plane.normal().dot(point) + plane.d();
            let speed = plane.normal().dot(-to_light);
            if speed.abs() < 1e-9 {
                if distance < 0.0 {
                    return false;
                }
            } else if speed > 0.0 {
                from = from.max(-distance / speed);
            } else {
                to = to.min(-distance / speed);
            }
        }
        from <= to
    }

    fn slices(random: &mut Random) -> [Vec3A; 8] {
        let rotation = Mat3A::from_quat(Quat::from_rotation_arc(
            Vec3::Z,
            Vec3::from(random.direction()),
        ));
        let near = random.between(0.0, 5.0) * random.part().round();
        let far = near + random.between(0.5, 100.0);
        let corners = if random.part() < 0.5 {
            PerspectiveProjection {
                fov: random.between(0.2, 2.0),
                aspect_ratio: random.between(0.4, 2.5),
                ..Default::default()
            }
            .get_frustum_corners(-near, -far)
        } else {
            let half = Vec3::new(random.between(1.0, 40.0), random.between(1.0, 40.0), 0.0);
            OrthographicProjection {
                area: Rect::from_corners(-half.truncate(), half.truncate()),
                ..OrthographicProjection::default_3d()
            }
            .get_frustum_corners(-near, -far)
        };
        corners.map(|corner| rotation * corner)
    }

    #[test]
    fn everything_that_shades_the_view_is_before_the_planes() {
        let mut random = Random(77);
        for _ in 0..2000 {
            let corners = slices(&mut random);
            let to_light = random.direction();
            let margin = random.part();
            let planes = planes_around(&corners, to_light, margin);
            for _ in 0..50 {
                let place = [(); 3].map(|_| random.part());
                let shaded = inside(&corners, place);
                let moved = random.direction() * margin * random.part();
                let caster = shaded + moved + to_light * random.between(0.0, 300.0);
                assert!(holds(&planes, caster), "{corners:?} {to_light} {caster}");
            }
        }
    }

    #[test]
    fn what_shades_nothing_is_behind_a_plane() {
        let mut random = Random(99);
        let (mut shades_nothing, mut wrong) = (0, 0);
        for _ in 0..2000 {
            let corners = slices(&mut random);
            let to_light = random.direction();
            let planes = planes_around(&corners, to_light, 0.0);
            // Without a light that draws them out, the planes are the sides of the slice.
            let sides = planes_around(&corners, Vec3A::ZERO, 0.0);
            for _ in 0..50 {
                let caster = inside(&corners, [(); 3].map(|_| random.between(-1.0, 2.0)))
                    + to_light * random.between(0.0, 50.0);
                if !shades(&sides, caster, to_light) {
                    shades_nothing += 1;
                    wrong += u32::from(holds(&planes, caster));
                }
            }
        }
        // Only what is as good as on a plane may be judged wrongly.
        assert!(shades_nothing > 20_000);
        assert!(wrong * 1000 < shades_nothing, "{wrong} of {shades_nothing}");
    }

    #[test]
    fn a_light_along_a_side_needs_no_plane_twice() {
        let corners = OrthographicProjection {
            area: Rect::new(-1.0, -1.0, 1.0, 1.0),
            ..OrthographicProjection::default_3d()
        }
        .get_frustum_corners(-1.0, -3.0);
        assert_eq!(planes_around(&corners, Vec3A::Z, 0.0).len(), 5);
        assert_eq!(planes_around(&corners, Vec3A::NEG_Y, 0.0).len(), 5);
        assert_eq!(
            planes_around(&corners, Vec3A::ONE.normalize(), 0.0).len(),
            9
        );
    }

    #[test]
    fn world_space() {
        let light = DirectionalLight::default();
        let light_transform = GlobalTransform::from(
            bevy_transform::components::Transform::default().looking_to(Vec3::NEG_Y, Vec3::X),
        );
        let config = CascadeShadowConfig {
            bounds: vec![10.0, 40.0],
            overlap_proportion: 0.2,
            minimum_distance: 0.1,
        };
        let camera = GlobalTransform::from_xyz(5000.0, 2.0, -3000.0);
        let projection = Projection::Perspective(PerspectiveProjection::default());
        let cascade = Cascade {
            texel_size: 0.01,
            ..Default::default()
        };
        let holds = |number, x: f32, y: f32, z: f32| {
            let planes = planes_around_casters(
                &light,
                &light_transform,
                &config,
                number,
                &cascade,
                &projection,
                &camera,
            );
            holds(&planes.unwrap(), Vec3A::new(5000.0 + x, y, -3000.0 + z))
        };
        // The camera looks along -z and sees 45 degrees, and the light comes from above.
        assert!(holds(0, 0.0, 2.0, -5.0) && holds(0, 0.0, 500.0, -5.0));
        assert!(holds(0, 1.9, 9.0, -5.0) && !holds(0, 2.7, 9.0, -5.0));
        assert!(holds(0, 0.0, 9.0, 0.0) && !holds(0, 0.0, 9.0, 0.7));
        assert!(!holds(0, 0.0, -9.0, -5.0));
        assert!(holds(0, 0.0, 9.0, -10.0) && !holds(0, 0.0, 9.0, -10.7));
        assert!(!holds(1, 0.0, 9.0, -7.3) && holds(1, 0.0, 9.0, -8.0));
    }

    #[test]
    fn the_shader_reads_only_the_seen_part() {
        let mut random = Random(5);
        let (mut part_of_maps, mut maps) = (0.0, 0.0);
        for _ in 0..1000 {
            let projection = if random.part() < 0.7 {
                Projection::Perspective(PerspectiveProjection {
                    fov: random.between(0.2, 2.0),
                    aspect_ratio: random.between(0.4, 2.5),
                    ..Default::default()
                })
            } else {
                let half = Vec3::new(random.between(1.0, 40.0), random.between(1.0, 40.0), 0.0);
                Projection::Orthographic(OrthographicProjection {
                    near: random.between(-20.0, 1.0),
                    area: Rect::from_corners(-half.truncate(), half.truncate()),
                    ..OrthographicProjection::default_3d()
                })
            };
            let turn = |to: Vec3A| Quat::from_rotation_arc(Vec3::Z, Vec3::from(to));
            let camera = GlobalTransform::from(
                bevy_transform::components::Transform::from_translation(
                    (random.direction() * random.between(0.0, 3000.0)).into(),
                )
                .with_rotation(turn(random.direction())),
            );
            let to_light = random.direction();
            let world_from_light = Mat4::from_quat(turn(to_light));
            let config = CascadeShadowConfig {
                bounds: vec![
                    random.between(3.0, 20.0),
                    50.0,
                    random.between(100.0, 400.0),
                ],
                overlap_proportion: 0.2,
                minimum_distance: 0.1,
            };
            let number = (random.part() * 3.0) as usize;
            let nearest = match &projection {
                Projection::Orthographic(projection) => projection.near.min(0.1),
                _ => 0.0,
            };
            let (near, far) = near_and_far(&config, number, nearest).unwrap();
            let size = 512 << (random.part() * 4.0) as u32;
            let cascade = calculate_cascade(
                projection.get_frustum_corners(-near.max(0.1), -far),
                size as f32,
                world_from_light,
                world_from_light.inverse() * camera.to_matrix(),
            );
            let (normal_bias, depth_bias) = (random.between(0.0, 5.0), random.between(0.0, 0.1));
            let part = seen_part_of_shadow_map(
                &projection.get_clip_from_view(),
                &camera,
                &config,
                number,
                &cascade,
                normal_bias,
                depth_bias,
                size,
            )
            .unwrap();
            assert!(part.max.max_element() <= size);
            part_of_maps += part.size().as_vec2().element_product() / (size * size) as f32;
            maps += 1.0;

            let corners = projection
                .get_frustum_corners(-near, -far)
                .map(|corner| camera.affine().transform_point3a(corner));
            for _ in 0..100 {
                let place = [(); 3].map(|_| random.between(-0.1, 1.1).clamp(0.0, 1.0));
                let seen = inside(&corners, place)
                    + random.direction() * normal_bias * cascade.texel_size
                    + to_light * depth_bias;
                let on_map = cascade.clip_from_world.project_point3a(seen).xy();
                let on_map = (on_map * Vec2::new(0.5, -0.5) + 0.5) * size as f32;
                let filter = Vec2::new(random.between(-5.0, 5.0), random.between(-5.0, 5.0));
                let read = (on_map + filter).clamp(Vec2::ZERO, Vec2::splat(size as f32));
                assert!(
                    read.cmpge(part.min.as_vec2()).all() && read.cmple(part.max.as_vec2()).all(),
                    "{read} is not in {part:?} of {size}, {projection:?}"
                );
            }
        }
        // The point of it all is that something is left out.
        assert!(part_of_maps < 0.8 * maps, "{part_of_maps} of {maps}");
    }

    /// What throws its shadow beside the view counts only if something may look for its shadow there.
    #[test]
    fn what_lets_light_through_looks_beside_the_view() {
        let mut world = World::new();
        world.init_resource::<VisibilityIndex>();
        let camera = world.spawn((Camera::default(), Projection::default())).id();
        let whole_cascade = Frustum(ViewFrustum::from_clip_from_world(&Mat4::orthographic_rh(
            -50.0, 50.0, -50.0, 50.0, -50.0, 50.0,
        )));
        let light = world
            .spawn((
                DirectionalLight {
                    shadow_maps_enabled: true,
                    ..Default::default()
                },
                GlobalTransform::from(Transform::default().looking_to(Vec3::NEG_Y, Vec3::X)),
                InheritedVisibility::VISIBLE,
                CascadeShadowConfig {
                    bounds: vec![10.0],
                    overlap_proportion: 0.2,
                    minimum_distance: 0.1,
                },
                Cascades {
                    cascades: [(camera, vec![Cascade::default()])].into_iter().collect(),
                },
                CascadesFrusta {
                    frusta: [(camera, vec![whole_cascade])].into_iter().collect(),
                },
            ))
            .id();
        let mut mesh = |x| {
            let aabb = Aabb::from_min_max(Vec3::NEG_ONE, Vec3::ONE);
            let place = GlobalTransform::from_xyz(x, 5.0, -5.0);
            let mesh = Mesh3d(Handle::default());
            let shown = (Visibility::Visible, InheritedVisibility::VISIBLE);
            world.spawn((mesh, aabb, place, shown)).id()
        };
        let (above, beside) = (mesh(0.0), mesh(20.0));

        let casters = |world: &mut World| {
            world.run_system_once(check_visibility_cpu_culling).unwrap();
            world
                .run_system_once(check_dir_light_mesh_visibility)
                .unwrap();
            let casters = world.get::<CascadesVisibleEntities>(light).unwrap();
            let casters = &casters.entities[&camera][0].entities;
            [above, beside].map(|mesh| casters.contains(&mesh))
        };
        assert_eq!(casters(&mut world), [true, false]);
        world.spawn(TransmittedShadowReceiver);
        assert_eq!(casters(&mut world), [true, true]);
    }
}
