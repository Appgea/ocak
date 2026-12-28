use core::borrow::Borrow;

use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{component::Component, entity::EntityHashMap, reflect::ReflectComponent};
use bevy_math::{Affine3A, Mat3A, Mat4, Vec3, Vec3A, Vec4};
use bevy_mesh::{Mesh, VertexAttributeValues};
use bevy_reflect::prelude::*;
use bevy_shape::{Aabb3d, BoundingVolume, HalfSpace, ViewFrustum};

pub trait MeshAabb {
    /// Compute the Axis-Aligned Bounding Box of the mesh vertices in model space,
    /// or return [`Mesh::final_aabb`] if it is not `None`.
    ///
    /// Returns `None` if `self` doesn't have [`Mesh::ATTRIBUTE_POSITION`] of
    /// type [`VertexAttributeValues::Float32x3`], or if `self` doesn't have any vertices.
    fn get_aabb(&self) -> Option<Aabb>;
}

impl MeshAabb for Mesh {
    fn get_aabb(&self) -> Option<Aabb> {
        if let Some(aabb) = self.final_aabb {
            // use precomputed extents
            return Some(aabb.into());
        }

        let Ok(VertexAttributeValues::Float32x3(values)) =
            self.try_attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return None;
        };

        Aabb::enclosing(values.iter().map(|p| Vec3::from_slice(p)))
    }
}

/// An axis-aligned bounding box, defined by:
/// - a center,
/// - the distances from the center to each faces along the axis,
///   the faces are orthogonal to the axis.
///
/// It is typically used as a component on an entity to represent the local space
/// occupied by this entity, with faces orthogonal to its local axis.
///
/// This component is notably used during "frustum culling", a process to determine
/// if an entity should be rendered by a [`Camera`] if its bounding box intersects
/// with the camera's [`Frustum`].
///
/// It will be added automatically by the systems in [`CalculateBounds`] to entities that:
/// - could be subject to frustum culling, for example with a [`Mesh3d`]
///   or `Sprite` component,
/// - don't have the [`NoFrustumCulling`] component.
///
/// It won't be updated automatically if the space occupied by the entity changes,
/// for example if the vertex positions of a [`Mesh3d`] are updated.
///
/// [`Camera`]: crate::Camera
/// [`NoFrustumCulling`]: crate::visibility::NoFrustumCulling
/// [`CalculateBounds`]: crate::visibility::VisibilitySystems::CalculateBounds
/// [`Mesh3d`]: bevy_mesh::Mesh
#[derive(Component, Clone, Copy, Debug, Default, Reflect, PartialEq)]
#[reflect(Component, Default, Debug, PartialEq, Clone)]
#[component(summary_tick)]
pub struct Aabb {
    pub center: Vec3A,
    pub half_extents: Vec3A,
}

impl Aabb {
    #[inline]
    pub fn from_min_max(minimum: Vec3, maximum: Vec3) -> Self {
        let minimum = Vec3A::from(minimum);
        let maximum = Vec3A::from(maximum);
        let center = 0.5 * (maximum + minimum);
        let half_extents = 0.5 * (maximum - minimum);
        Self {
            center,
            half_extents,
        }
    }

    /// Returns a bounding box enclosing the specified set of points.
    ///
    /// Returns `None` if the iterator is empty.
    ///
    /// # Examples
    ///
    /// ```
    /// # use bevy_math::{Vec3, Vec3A};
    /// # use bevy_camera::primitives::Aabb;
    /// let bb = Aabb::enclosing([Vec3::X, Vec3::Z * 2.0, Vec3::Y * -0.5]).unwrap();
    /// assert_eq!(bb.min(), Vec3A::new(0.0, -0.5, 0.0));
    /// assert_eq!(bb.max(), Vec3A::new(1.0, 0.0, 2.0));
    /// ```
    pub fn enclosing<T: Borrow<Vec3>>(iter: impl IntoIterator<Item = T>) -> Option<Self> {
        let mut iter = iter.into_iter().map(|p| *p.borrow());
        let mut min = iter.next()?;
        let mut max = min;
        for v in iter {
            min = Vec3::min(min, v);
            max = Vec3::max(max, v);
        }
        Some(Self::from_min_max(min, max))
    }

    /// Calculate the relative radius of the AABB with respect to a plane
    #[inline]
    pub fn relative_radius(&self, p_normal: &Vec3A, world_from_local: &Mat3A) -> f32 {
        // NOTE: dot products on Vec3A use SIMD and even with the overhead of conversion are net faster than Vec3
        let half_extents = self.half_extents;
        Vec3A::new(
            p_normal.dot(world_from_local.x_axis),
            p_normal.dot(world_from_local.y_axis),
            p_normal.dot(world_from_local.z_axis),
        )
        .abs()
        .dot(half_extents)
    }

    #[inline]
    pub fn min(&self) -> Vec3A {
        self.center - self.half_extents
    }

    #[inline]
    pub fn max(&self) -> Vec3A {
        self.center + self.half_extents
    }

    /// Check if the AABB is at the front side of the bisecting plane.
    /// Referenced from: [AABB Plane intersection](https://gdbooks.gitbooks.io/3dcollisions/content/Chapter2/static_aabb_plane.html)
    #[inline]
    pub fn is_in_half_space(&self, half_space: &HalfSpace, world_from_local: &Affine3A) -> bool {
        // transform the half-extents into world space.
        let half_extents_world = world_from_local.matrix3.abs() * self.half_extents.abs();
        // collapse the half-extents onto the plane normal.
        let p_normal = half_space.normal();
        let r = half_extents_world.dot(p_normal.abs());
        let aabb_center_world = world_from_local.transform_point3a(self.center);
        let signed_distance = p_normal.dot(aabb_center_world) + half_space.d();
        signed_distance > r
    }

    /// Optimized version of [`Self::is_in_half_space`] when the AABB is already in world space.
    /// Use this when `world_from_local` would be the identity transform.
    #[inline]
    pub fn is_in_half_space_identity(&self, half_space: &HalfSpace) -> bool {
        let p_normal = half_space.normal();
        let r = self.half_extents.abs().dot(p_normal.abs());
        let signed_distance = p_normal.dot(self.center) + half_space.d();
        signed_distance > r
    }
}

impl From<Aabb3d> for Aabb {
    fn from(aabb: Aabb3d) -> Self {
        Self {
            center: aabb.center(),
            half_extents: aabb.half_size(),
        }
    }
}

impl From<Aabb> for Aabb3d {
    fn from(aabb: Aabb) -> Self {
        Self {
            min: aabb.min(),
            max: aabb.max(),
        }
    }
}

impl From<Sphere> for Aabb {
    #[inline]
    fn from(sphere: Sphere) -> Self {
        Self {
            center: sphere.center,
            half_extents: Vec3A::splat(sphere.radius),
        }
    }
}

/// A sphere, defined by a center and a radius.
///
/// This is typically used as a component on an entity to represent the local
/// space occupied by this entity, as an alternative to [`Aabb`]. The *frustum
/// culling* process uses this component to determine whether an entity is in
/// the view of a [`crate::Camera`].
///
/// Bevy will automatically add this component to point and spot lights, as
/// their ranges are most easily approximated by a sphere. The engine will keep
/// this entity updated as the range and/or transform of such lights changes.
///
/// If both [`Aabb`] and [`Sphere`] are present on an entity, [`Aabb`] takes
/// precedence.
#[derive(Component, Clone, Copy, Debug, Default, Reflect)]
#[reflect(Component, Clone, Debug, Default)]
#[component(summary_tick)]
pub struct Sphere {
    /// The center of the sphere.
    ///
    /// If this is used as a component, [`Self::center`] is in local space. That
    /// is, it doesn't take the world-space position of the object into account.
    pub center: Vec3A,

    /// The radius of the sphere.
    ///
    /// If this is used as a component, [`Self::radius`] is in local space. That
    /// is, it doesn't take the world-space scale of the object into account.
    pub radius: f32,
}

impl Sphere {
    /// Returns true if this sphere intersects the given oriented bounding box.
    ///
    /// The oriented bounding box (OBB) to test against is produced by
    /// transforming the given AABB according to the supplied matrix.
    #[inline]
    pub fn intersects_obb(&self, aabb: &Aabb, world_from_local: &Affine3A) -> bool {
        let aabb_center_world = world_from_local.transform_point3a(aabb.center);
        let v = aabb_center_world - self.center;
        let d_sq = v.length_squared();
        let d = d_sq.sqrt();
        let relative_radius_unscaled = aabb.relative_radius(&v, &world_from_local.matrix3);
        d_sq <= self.radius * d + relative_radius_unscaled
    }
}

/// A frustum component is used on an entity with a [`Camera`] component to
/// determine which entities will be considered for rendering by this camera.
/// All entities with an [`Aabb`] component that are not contained by (or crossing
/// the boundary of) the frustum will not be rendered, and not be used in rendering computations.
///
/// This process is called frustum culling, and entities can opt out of it using
/// the [`NoFrustumCulling`] component.
///
/// The frustum component is typically added automatically for cameras, either [`Camera2d`] or [`Camera3d`].
/// It is usually updated automatically by [`update_frusta`] from the
/// [`CameraProjection`] component and [`GlobalTransform`] of the camera entity.
///
/// [`Camera`]: crate::Camera
/// [`NoFrustumCulling`]: crate::visibility::NoFrustumCulling
/// [`update_frusta`]: crate::visibility::update_frusta
/// [`CameraProjection`]: crate::CameraProjection
/// [`GlobalTransform`]: bevy_transform::components::GlobalTransform
/// [`Camera2d`]: crate::Camera2d
/// [`Camera3d`]: crate::Camera3d
#[derive(Component, Clone, Copy, Debug, Default, Deref, DerefMut, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct Frustum(pub ViewFrustum);

impl Frustum {
    /// Checks if a sphere intersects the frustum.
    #[inline]
    pub fn intersects_sphere(&self, sphere: &Sphere, intersect_far: bool) -> bool {
        let sphere_center = sphere.center.extend(1.0);
        let max = if intersect_far {
            ViewFrustum::FAR_PLANE_IDX
        } else {
            ViewFrustum::NEAR_PLANE_IDX
        };
        for half_space in &self.half_spaces[..=max] {
            if half_space.normal_d().dot(sphere_center) + sphere.radius <= 0.0 {
                return false;
            }
        }
        true
    }

    /// Checks if an Oriented Bounding Box (obb) intersects the frustum.
    #[inline]
    pub fn intersects_obb(
        &self,
        aabb: &Aabb,
        world_from_local: &Affine3A,
        intersect_near: bool,
        intersect_far: bool,
    ) -> bool {
        let aabb_center_world = world_from_local.transform_point3a(aabb.center).extend(1.0);

        for (idx, half_space) in self.half_spaces.into_iter().enumerate() {
            if (idx == ViewFrustum::NEAR_PLANE_IDX && !intersect_near)
                || (idx == ViewFrustum::FAR_PLANE_IDX && !intersect_far)
            {
                continue;
            }
            let p_normal = half_space.normal();
            let relative_radius = aabb.relative_radius(&p_normal, &world_from_local.matrix3);
            if half_space.normal_d().dot(aabb_center_world) + relative_radius <= 0.0 {
                return false;
            }
        }
        true
    }

    /// Prepares this frustum for testing many boxes with [`FrustumCuller::intersects_obb`].
    ///
    /// The near and far planes are left out of the tests when the matching argument is `false`.
    pub fn culler(&self, intersect_near: bool, intersect_far: bool) -> FrustumCuller {
        // A plane without a normal and with a positive distance rejects nothing.
        let mut planes = [Vec4::W; 8];
        for (idx, half_space) in self.half_spaces.iter().enumerate() {
            if (idx == ViewFrustum::NEAR_PLANE_IDX && !intersect_near)
                || (idx == ViewFrustum::FAR_PLANE_IDX && !intersect_far)
            {
                continue;
            }
            planes[idx] = half_space.normal_d();
        }
        FrustumCuller::new(planes)
    }

    /// Optimized version of [`Frustum::intersects_obb`]
    /// where the transform is [`Affine3A::IDENTITY`] and both `intersect_near` and `intersect_far` are `true`.
    #[inline]
    pub fn intersects_obb_identity(&self, aabb: &Aabb) -> bool {
        let aabb_center_world = aabb.center.extend(1.0);
        for half_space in self.half_spaces.iter() {
            let p_normal = half_space.normal();
            let relative_radius = aabb.half_extents.abs().dot(p_normal.abs());
            if half_space.normal_d().dot(aabb_center_world) + relative_radius <= 0.0 {
                return false;
            }
        }
        true
    }

    /// Check if the frustum contains the entire Axis-Aligned Bounding Box (AABB).
    /// Referenced from: [Frustum Culling](https://learnopengl.com/Guest-Articles/2021/Scene/Frustum-Culling)
    #[inline]
    pub fn contains_aabb(&self, aabb: &Aabb, world_from_local: &Affine3A) -> bool {
        for half_space in &self.half_spaces {
            if !aabb.is_in_half_space(half_space, world_from_local) {
                return false;
            }
        }
        true
    }

    /// Optimized version of [`Self::contains_aabb`] when the AABB is already in world space.
    /// Use this when `world_from_local` would be [`Affine3A::IDENTITY`].
    #[inline]
    pub fn contains_aabb_identity(&self, aabb: &Aabb) -> bool {
        for half_space in &self.half_spaces {
            if !aabb.is_in_half_space_identity(half_space) {
                return false;
            }
        }
        true
    }
}

/// The planes of a [`Frustum`], laid out so that a box is tested against four planes at a time.
///
/// Create one with [`Frustum::culler`] when many boxes are tested against the same frustum.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrustumCuller {
    /// Each matrix holds four planes. Its columns are the x, y and z parts of the four normals,
    /// and the four distances.
    planes: [Mat4; 3],
    /// How many of the matrices have planes.
    fours: usize,
}

impl FrustumCuller {
    /// The most planes that it can hold.
    pub(crate) const MOST_PLANES: usize = 12;

    /// Everything intersects this.
    pub(crate) const EVERYTHING: Self = Self {
        planes: [Mat4::from_cols(Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ONE); 3],
        fours: 0,
    };

    /// Takes up to [`Self::MOST_PLANES`] planes, each as its normal and its distance.
    pub(crate) fn new(planes: impl IntoIterator<Item = Vec4>) -> Self {
        let mut culler = Self::EVERYTHING;
        for (number, plane) in planes.into_iter().enumerate() {
            let four = &mut culler.planes[number / 4];
            for (axis, part) in plane.to_array().into_iter().enumerate() {
                four.col_mut(axis)[number % 4] = part;
            }
            culler.fours = number / 4 + 1;
        }
        culler
    }

    #[inline]
    fn fours(&self) -> &[Mat4] {
        &self.planes[..self.fours]
    }

    /// The normal and the distance of a plane.
    #[inline]
    pub(crate) fn plane(&self, number: usize) -> [f32; 4] {
        let planes = &self.planes[number / 4];
        [planes.x_axis, planes.y_axis, planes.z_axis, planes.w_axis].map(|part| part[number % 4])
    }

    /// Finds the planes that go through an axis-aligned box, one bit each. Returns `None` if one of the planes has
    /// the whole box behind it. A box counts as cut if this is too close to call, so everything in a box that is not
    /// cut gets the same answer from the other tests.
    #[inline]
    pub(crate) fn cuts(&self, center: Vec3A, half_extents: Vec3A) -> Option<u16> {
        let mut cuts = 0;
        for (four, planes) in self.fours().iter().enumerate() {
            let x = planes.x_axis * center.x;
            let y = planes.y_axis * center.y;
            let z = planes.z_axis * center.z;
            let distance = x + y + z + planes.w_axis;
            let radius = planes.x_axis.abs() * half_extents.x
                + planes.y_axis.abs() * half_extents.y
                + planes.z_axis.abs() * half_extents.z;
            // Rounding errors are at least ten times smaller than this.
            let error = (x.abs() + y.abs() + z.abs() + planes.w_axis.abs() + radius) * 1e-5;
            if (distance + radius).cmplt(-error).any() {
                return None;
            }
            cuts |= (!(distance - radius).cmpgt(error)).bitmask() << (4 * four);
        }
        Some(cuts as u16)
    }

    /// Checks if a sphere intersects the frustum, like [`Frustum::intersects_sphere`].
    #[inline]
    pub fn intersects_sphere(&self, sphere: &Sphere) -> bool {
        let center = sphere.center;
        self.fours().iter().all(|planes| {
            let signed_distance = planes.x_axis * center.x
                + planes.y_axis * center.y
                + planes.z_axis * center.z
                + planes.w_axis;
            !(signed_distance + sphere.radius).cmple(Vec4::ZERO).any()
        })
    }

    /// Checks if a box intersects the frustum, like [`Frustum::intersects_obb`].
    #[inline]
    pub fn intersects_obb(&self, obb: &WorldObb) -> bool {
        for planes in self.fours() {
            // The dot products of a vector with the four normals.
            let dot = |v: Vec3A| planes.x_axis * v.x + planes.y_axis * v.y + planes.z_axis * v.z;
            let relative_radius = dot(obb.half_axes.x_axis).abs()
                + dot(obb.half_axes.y_axis).abs()
                + dot(obb.half_axes.z_axis).abs();
            let signed_distance = dot(obb.center) + planes.w_axis;
            if (signed_distance + relative_radius).cmple(Vec4::ZERO).any() {
                return false;
            }
        }
        true
    }
}

/// An [`Aabb`] moved to world space, where it is an oriented bounding box.
#[derive(Clone, Copy, Debug)]
pub struct WorldObb {
    pub(crate) center: Vec3A,
    /// The axes of the box, each as long as the half extent along it.
    pub(crate) half_axes: Mat3A,
}

impl WorldObb {
    /// Moves `aabb` to world space.
    #[inline]
    pub fn new(aabb: &Aabb, world_from_local: &Affine3A) -> Self {
        let axes = &world_from_local.matrix3;
        Self {
            center: world_from_local.transform_point3a(aabb.center),
            half_axes: Mat3A::from_cols(
                axes.x_axis * aabb.half_extents.x,
                axes.y_axis * aabb.half_extents.y,
                axes.z_axis * aabb.half_extents.z,
            ),
        }
    }
}

pub struct CubeMapFace {
    pub target: Vec3,
    pub up: Vec3,
}

// Cubemap faces are [+X, -X, +Y, -Y, +Z, -Z], per https://www.w3.org/TR/webgpu/#texture-view-creation
// Note: Cubemap coordinates are left-handed y-up, unlike the rest of Bevy.
// See https://registry.khronos.org/vulkan/specs/1.2/html/chap16.html#_cube_map_face_selection
//
// For each cubemap face, we take care to specify the appropriate target/up axis such that the rendered
// texture using Bevy's right-handed y-up coordinate space matches the expected cubemap face in
// left-handed y-up cubemap coordinates.
pub const CUBE_MAP_FACES: [CubeMapFace; 6] = [
    // +X
    CubeMapFace {
        target: Vec3::X,
        up: Vec3::Y,
    },
    // -X
    CubeMapFace {
        target: Vec3::NEG_X,
        up: Vec3::Y,
    },
    // +Y
    CubeMapFace {
        target: Vec3::Y,
        up: Vec3::Z,
    },
    // -Y
    CubeMapFace {
        target: Vec3::NEG_Y,
        up: Vec3::NEG_Z,
    },
    // +Z (with left-handed conventions, pointing forwards)
    CubeMapFace {
        target: Vec3::NEG_Z,
        up: Vec3::Y,
    },
    // -Z (with left-handed conventions, pointing backwards)
    CubeMapFace {
        target: Vec3::Z,
        up: Vec3::Y,
    },
];

pub fn face_index_to_name(face_index: usize) -> &'static str {
    match face_index {
        0 => "+x",
        1 => "-x",
        2 => "+y",
        3 => "-y",
        4 => "+z",
        5 => "-z",
        _ => "invalid",
    }
}

#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct CubemapFrusta {
    pub frusta: [Frustum; 6],
}

impl CubemapFrusta {
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &Frustum> {
        self.frusta.iter()
    }
    pub fn iter_mut(&mut self) -> impl DoubleEndedIterator<Item = &mut Frustum> {
        self.frusta.iter_mut()
    }
}

/// Cubemap layout defines the order of images in a packed cubemap image.
#[derive(Default, Reflect, Debug, Clone, Copy)]
pub enum CubemapLayout {
    /// layout in a vertical cross format
    /// ```text
    ///    +y
    /// -x -z +x
    ///    -y
    ///    +z
    /// ```
    #[default]
    CrossVertical = 0,
    /// layout in a horizontal cross format
    /// ```text
    ///    +y
    /// -x -z +x +z
    ///    -y
    /// ```
    CrossHorizontal = 1,
    /// layout in a vertical sequence
    /// ```text
    ///   +x
    ///   -x
    ///   +y
    ///   -y
    ///   -z
    ///   +z
    /// ```
    SequenceVertical = 2,
    /// layout in a horizontal sequence
    /// ```text
    /// +x -x +y -y -z +z
    /// ```
    SequenceHorizontal = 3,
}

#[derive(Component, Debug, Default, Reflect, Clone)]
#[reflect(Component, Default, Debug, Clone)]
pub struct CascadesFrusta {
    pub frusta: EntityHashMap<Vec<Frustum>>,
}

#[cfg(test)]
mod tests {
    use core::f32::consts::PI;

    use bevy_math::{ops, EulerRot, Quat};
    use bevy_transform::components::GlobalTransform;

    use crate::{CameraProjection, PerspectiveProjection};

    use super::*;

    // A big, offset frustum
    fn big_frustum() -> Frustum {
        Frustum(ViewFrustum {
            half_spaces: [
                HalfSpace::new(Vec4::new(-0.9701, -0.2425, -0.0000, 7.7611)),
                HalfSpace::new(Vec4::new(-0.0000, 1.0000, -0.0000, 4.0000)),
                HalfSpace::new(Vec4::new(-0.0000, -0.2425, -0.9701, 2.9104)),
                HalfSpace::new(Vec4::new(-0.0000, -1.0000, -0.0000, 4.0000)),
                HalfSpace::new(Vec4::new(-0.0000, -0.2425, 0.9701, 2.9104)),
                HalfSpace::new(Vec4::new(0.9701, -0.2425, -0.0000, -1.9403)),
            ],
        })
    }

    #[test]
    fn intersects_sphere_big_frustum_outside() {
        // Sphere outside frustum
        let frustum = big_frustum();
        let sphere = Sphere {
            center: Vec3A::new(0.9167, 0.0000, 0.0000),
            radius: 0.7500,
        };
        assert!(!frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn intersects_sphere_big_frustum_intersect() {
        // Sphere intersects frustum boundary
        let frustum = big_frustum();
        let sphere = Sphere {
            center: Vec3A::new(7.9288, 0.0000, 2.9728),
            radius: 2.0000,
        };
        assert!(frustum.intersects_sphere(&sphere, true));
    }

    // A frustum
    fn frustum() -> Frustum {
        Frustum(ViewFrustum {
            half_spaces: [
                HalfSpace::new(Vec4::new(-0.9701, -0.2425, -0.0000, 0.7276)),
                HalfSpace::new(Vec4::new(-0.0000, 1.0000, -0.0000, 1.0000)),
                HalfSpace::new(Vec4::new(-0.0000, -0.2425, -0.9701, 0.7276)),
                HalfSpace::new(Vec4::new(-0.0000, -1.0000, -0.0000, 1.0000)),
                HalfSpace::new(Vec4::new(-0.0000, -0.2425, 0.9701, 0.7276)),
                HalfSpace::new(Vec4::new(0.9701, -0.2425, -0.0000, 0.7276)),
            ],
        })
    }

    #[test]
    fn intersects_sphere_frustum_surrounding() {
        // Sphere surrounds frustum
        let frustum = frustum();
        let sphere = Sphere {
            center: Vec3A::new(0.0000, 0.0000, 0.0000),
            radius: 3.0000,
        };
        assert!(frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn intersects_sphere_frustum_contained() {
        // Sphere is contained in frustum
        let frustum = frustum();
        let sphere = Sphere {
            center: Vec3A::new(0.0000, 0.0000, 0.0000),
            radius: 0.7000,
        };
        assert!(frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn intersects_sphere_frustum_intersects_plane() {
        // Sphere intersects a plane
        let frustum = frustum();
        let sphere = Sphere {
            center: Vec3A::new(0.0000, 0.0000, 0.9695),
            radius: 0.7000,
        };
        assert!(frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn intersects_sphere_frustum_intersects_2_planes() {
        // Sphere intersects 2 planes
        let frustum = frustum();
        let sphere = Sphere {
            center: Vec3A::new(1.2037, 0.0000, 0.9695),
            radius: 0.7000,
        };
        assert!(frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn intersects_sphere_frustum_intersects_3_planes() {
        // Sphere intersects 3 planes
        let frustum = frustum();
        let sphere = Sphere {
            center: Vec3A::new(1.2037, -1.0988, 0.9695),
            radius: 0.7000,
        };
        assert!(frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn intersects_sphere_frustum_dodges_1_plane() {
        // Sphere avoids intersecting the frustum by 1 plane
        let frustum = frustum();
        let sphere = Sphere {
            center: Vec3A::new(-1.7020, 0.0000, 0.0000),
            radius: 0.7000,
        };
        assert!(!frustum.intersects_sphere(&sphere, true));
    }

    // A long frustum.
    fn long_frustum() -> Frustum {
        Frustum(ViewFrustum {
            half_spaces: [
                HalfSpace::new(Vec4::new(-0.9998, -0.0222, -0.0000, -1.9543)),
                HalfSpace::new(Vec4::new(-0.0000, 1.0000, -0.0000, 45.1249)),
                HalfSpace::new(Vec4::new(-0.0000, -0.0168, -0.9999, 2.2718)),
                HalfSpace::new(Vec4::new(-0.0000, -1.0000, -0.0000, 45.1249)),
                HalfSpace::new(Vec4::new(-0.0000, -0.0168, 0.9999, 2.2718)),
                HalfSpace::new(Vec4::new(0.9998, -0.0222, -0.0000, 7.9528)),
            ],
        })
    }

    #[test]
    fn intersects_sphere_long_frustum_outside() {
        // Sphere outside frustum
        let frustum = long_frustum();
        let sphere = Sphere {
            center: Vec3A::new(-4.4889, 46.9021, 0.0000),
            radius: 0.7500,
        };
        assert!(!frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn intersects_sphere_long_frustum_intersect() {
        // Sphere intersects frustum boundary
        let frustum = long_frustum();
        let sphere = Sphere {
            center: Vec3A::new(-4.9957, 0.0000, -0.7396),
            radius: 4.4094,
        };
        assert!(frustum.intersects_sphere(&sphere, true));
    }

    #[test]
    fn sphere_intersects_obb_identical_center() {
        let sphere_at_origin = Sphere {
            center: Vec3A::ZERO,
            radius: 1.0,
        };
        let aabb_at_origin = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::splat(0.5),
        };
        assert!(
            sphere_at_origin.intersects_obb(&aabb_at_origin, &Affine3A::IDENTITY),
            "Should intersect when centers are exactly identical"
        );
    }

    #[test]
    fn sphere_intersects_obb_at_edge() {
        // Zero-radius sphere (a point) exactly on the edge of an OBB
        let point_sphere = Sphere {
            center: Vec3A::new(1.0, 0.0, 0.0),
            radius: 0.0,
        };
        let aabb = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::X, // Width of 1, height/depth 0
        };
        assert!(
            point_sphere.intersects_obb(&aabb, &Affine3A::IDENTITY),
            "Zero radius sphere (point) on the boundary should count as an intersection"
        );
    }

    #[test]
    fn sphere_intersects_obb_zero_extents_inside() {
        // OBB with zero extents (a point) inside a sphere
        let sphere = Sphere {
            center: Vec3A::ZERO,
            radius: 10.0,
        };
        let point_aabb = Aabb {
            center: Vec3A::new(1.0, 1.0, 1.0),
            half_extents: Vec3A::ZERO,
        };
        assert!(
            sphere.intersects_obb(&point_aabb, &Affine3A::IDENTITY),
            "Sphere should intersect an AABB with zero extents if the point is inside"
        );
    }

    #[test]
    fn sphere_intersects_obb_rotated_zeros() {
        // Rotated zero-extent OBB
        let sphere = Sphere {
            center: Vec3A::new(5.0, 0.0, 0.0),
            radius: 1.0,
        };
        let point_aabb = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::ZERO,
        };

        // Rotate and translate the "point" OBB so it sits inside the sphere
        let transform = Affine3A::from_rotation_translation(
            Quat::from_rotation_y(PI),
            Vec3::new(5.0, 0.0, 0.0),
        );

        assert!(
            sphere.intersects_obb(&point_aabb, &transform),
            "Should intersect rotated point OBB"
        );
    }

    #[test]
    fn aabb_enclosing() {
        assert_eq!(Aabb::enclosing([] as [Vec3; 0]), None);
        assert_eq!(
            Aabb::enclosing(vec![Vec3::ONE]).unwrap(),
            Aabb::from_min_max(Vec3::ONE, Vec3::ONE)
        );
        assert_eq!(
            Aabb::enclosing(&[Vec3::Y, Vec3::X, Vec3::Z][..]).unwrap(),
            Aabb::from_min_max(Vec3::ZERO, Vec3::ONE)
        );
        assert_eq!(
            Aabb::enclosing([
                Vec3::NEG_X,
                Vec3::X * 2.0,
                Vec3::NEG_Y * 5.0,
                Vec3::Z,
                Vec3::ZERO
            ])
            .unwrap(),
            Aabb::from_min_max(Vec3::new(-1.0, -5.0, 0.0), Vec3::new(2.0, 0.0, 1.0))
        );
    }

    // A frustum with an offset for testing the [`Frustum::contains_aabb`] algorithm.
    fn contains_aabb_test_frustum() -> Frustum {
        let proj = PerspectiveProjection {
            fov: 90.0_f32.to_radians(),
            aspect_ratio: 1.0,
            near: 1.0,
            far: 100.0,
            ..PerspectiveProjection::default()
        };
        proj.compute_frustum(&GlobalTransform::from_translation(Vec3::new(2.0, 2.0, 0.0)))
    }

    fn contains_aabb_test_frustum_with_rotation() -> Frustum {
        let half_extent_world = (((49.5 * 49.5) * 0.5) as f32).sqrt() + 0.5f32.sqrt();
        let near = 50.5 - half_extent_world;
        let far = near + 2.0 * half_extent_world;
        let fov = 2.0 * ops::atan(half_extent_world / near);
        let proj = PerspectiveProjection {
            aspect_ratio: 1.0,
            near,
            far,
            fov,
            ..PerspectiveProjection::default()
        };
        proj.compute_frustum(&GlobalTransform::IDENTITY)
    }

    #[test]
    fn aabb_inside_frustum() {
        let frustum = contains_aabb_test_frustum();
        let aabb = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::new(0.99, 0.99, 49.49),
        };
        let model = Affine3A::from_translation(Vec3::new(2.0, 2.0, -50.5));
        assert!(frustum.contains_aabb(&aabb, &model));
    }

    #[test]
    fn aabb_intersect_frustum() {
        let frustum = contains_aabb_test_frustum();
        let aabb = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::new(0.99, 0.99, 49.6),
        };
        let model = Affine3A::from_translation(Vec3::new(2.0, 2.0, -50.5));
        assert!(!frustum.contains_aabb(&aabb, &model));
    }

    #[test]
    fn aabb_outside_frustum() {
        let frustum = contains_aabb_test_frustum();
        let aabb = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::new(0.99, 0.99, 0.99),
        };
        let model = Affine3A::from_translation(Vec3::new(0.0, 0.0, 49.6));
        assert!(!frustum.contains_aabb(&aabb, &model));
    }

    #[test]
    fn aabb_inside_frustum_rotation() {
        let frustum = contains_aabb_test_frustum_with_rotation();
        let aabb = Aabb {
            center: Vec3A::new(0.0, 0.0, 0.0),
            half_extents: Vec3A::new(0.99, 0.99, 49.49),
        };

        let model = Affine3A::from_rotation_translation(
            Quat::from_rotation_x(PI / 4.0),
            Vec3::new(0.0, 0.0, -50.5),
        );
        assert!(frustum.contains_aabb(&aabb, &model));
    }

    #[test]
    fn aabb_intersect_frustum_rotation() {
        let frustum = contains_aabb_test_frustum_with_rotation();
        let aabb = Aabb {
            center: Vec3A::new(0.0, 0.0, 0.0),
            half_extents: Vec3A::new(0.99, 0.99, 49.6),
        };

        let model = Affine3A::from_rotation_translation(
            Quat::from_rotation_x(PI / 4.0),
            Vec3::new(0.0, 0.0, -50.5),
        );
        assert!(!frustum.contains_aabb(&aabb, &model));
    }

    #[test]
    fn test_identity_optimized_equivalence() {
        let cases = vec![
            (
                Aabb {
                    center: Vec3A::ZERO,
                    half_extents: Vec3A::splat(1.0),
                },
                HalfSpace::new(Vec4::new(1.0, 0.0, 0.0, -0.5)),
            ),
            (
                Aabb {
                    center: Vec3A::new(2.0, -1.0, 0.5),
                    half_extents: Vec3A::new(1.0, 2.0, 0.5),
                },
                HalfSpace::new(Vec4::new(1.0, 1.0, 1.0, -1.0).normalize()),
            ),
            (
                Aabb {
                    center: Vec3A::new(1.0, 1.0, 1.0),
                    half_extents: Vec3A::ZERO,
                },
                HalfSpace::new(Vec4::new(0.0, 0.0, 1.0, -2.0)),
            ),
        ];
        for (aabb, half_space) in cases {
            let general = aabb.is_in_half_space(&half_space, &Affine3A::IDENTITY);
            let identity = aabb.is_in_half_space_identity(&half_space);
            assert_eq!(general, identity,);
        }
    }

    #[test]
    fn intersects_obb_identity_matches_standard_true_true() {
        let frusta = [frustum(), long_frustum(), big_frustum()];
        let aabbs = [
            Aabb {
                center: Vec3A::ZERO,
                half_extents: Vec3A::new(0.5, 0.5, 0.5),
            },
            Aabb {
                center: Vec3A::new(1.0, 0.0, 0.5),
                half_extents: Vec3A::new(0.9, 0.9, 0.9),
            },
            Aabb {
                center: Vec3A::new(100.0, 100.0, 100.0),
                half_extents: Vec3A::new(1.0, 1.0, 1.0),
            },
        ];
        for fr in &frusta {
            for aabb in &aabbs {
                let standard = fr.intersects_obb(aabb, &Affine3A::IDENTITY, true, true);
                let optimized = fr.intersects_obb_identity(aabb);
                assert_eq!(standard, optimized);
            }
        }
    }

    #[test]
    fn culler_matches_frustum() {
        let mut seen = [0, 0];
        for fr in [frustum(), long_frustum(), big_frustum()] {
            for i in 0..2000 {
                // Boxes of many sizes and rotations, spread around the frusta.
                let at = |step: f32| (i as f32 * step).fract() * 2.0 - 1.0;
                let aabb = Aabb {
                    center: Vec3A::new(at(0.31), at(0.47), at(0.59)),
                    half_extents: Vec3A::new(at(0.13).abs(), at(0.17).abs(), at(0.23).abs()),
                };
                let world_from_local = Affine3A::from_scale_rotation_translation(
                    Vec3::new(1.0 + at(0.37), 1.5, 1.0 + at(0.41)),
                    Quat::from_euler(EulerRot::XYZ, at(0.61) * 3.0, at(0.67) * 3.0, at(0.71)),
                    Vec3::new(at(0.733), at(0.377), at(0.839)) * 12.0,
                );
                let obb = WorldObb::new(&aabb, &world_from_local);
                let sphere = Sphere {
                    center: world_from_local.translation,
                    radius: at(0.29).abs(),
                };
                for far in [true, false] {
                    assert_eq!(
                        fr.culler(true, far).intersects_sphere(&sphere),
                        fr.intersects_sphere(&sphere, far)
                    );
                }
                for (near, far) in [(true, true), (true, false), (false, true), (false, false)] {
                    let expected = fr.intersects_obb(&aabb, &world_from_local, near, far);
                    assert_eq!(fr.culler(near, far).intersects_obb(&obb), expected);
                    seen[usize::from(expected)] += 1;
                }
            }
        }
        assert!(seen.iter().all(|count| *count > 500), "{seen:?}");
    }
}
