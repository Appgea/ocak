//! Finds out what can throw a shadow of a [`DirectionalLight`] on something that a camera sees.
//!
//! A cascade is a square around its part of the view, large enough for every direction that the camera may turn to.
//! More than half of what lies in the square throws its shadow beside the view, and need not be drawn.

use bevy_camera::Projection;
use bevy_math::{Affine3A, Vec3A};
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
    let far = *config.bounds.get(number)?;
    let near = if number > 0 {
        (1.0 - config.overlap_proportion) * config.bounds[number - 1]
    } else {
        // What is nearer than the shadows should begin still looks for them in the first cascade.
        match projection {
            Projection::Perspective(_) => 0.0,
            Projection::Orthographic(projection) => projection.near.min(config.minimum_distance),
            Projection::Custom(_) => return None,
        }
    };

    // Seen from the camera the numbers are small, so there they are more exact.
    let Affine3A {
        matrix3: rotation,
        translation: camera,
    } = camera_transform.affine();
    let corners = projection
        .get_frustum_corners(-near, -far)
        .map(|corner| rotation * corner);

    // How far from the fragment the shader looks for its shadow: the filters use up to five texels, and one of them
    // a bit more than a centimeter.
    let margin = (light.shadow_normal_bias.abs() + 6.0) * cascade.texel_size
        + light.shadow_depth_bias.abs()
        + 0.02
        + 1e-5 * camera.abs().max_element();
    let to_light = light_transform.rotation() * Vec3A::Z;
    let mut planes = planes_around(&corners, to_light, margin);
    for plane in &mut planes {
        let normal = plane.normal();
        *plane = HalfSpace::new(normal.extend(plane.d() - normal.dot(camera)));
    }
    Some(planes)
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
    use bevy_math::{Mat3A, Quat, Rect, Vec3};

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
}
