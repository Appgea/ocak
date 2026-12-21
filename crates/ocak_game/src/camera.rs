//! A third-person orbit camera that follows a target, smooths its motion and never sits inside a wall.
//!
//! Collision pulls the camera in at once, so it never shows the inside of a wall. When the way is
//! clear again it eases back out, so a doorway does not make it jump.

use bevy::prelude::*;

use crate::actions::ActionState;
use crate::collision::CollisionWorld;
use crate::settings::Settings;

/// Camera rig state and tuning. Put it on the camera entity.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct OrbitCamera {
    /// Horizontal angle in radians. 0 looks down -Z.
    pub yaw: f32,
    /// Vertical angle in radians. Negative looks down.
    pub pitch: f32,
    /// Wanted distance from the focus point.
    pub distance: f32,
    /// Closest the camera may come, even inside a wall.
    pub min_distance: f32,
    /// Distance right now after collision and smoothing.
    pub current_distance: f32,
    /// Lowest pitch (looking down).
    pub min_pitch: f32,
    /// Highest pitch (looking up).
    pub max_pitch: f32,
    /// Radius of the sphere swept against the level.
    pub collision_radius: f32,
    /// Height above the target's feet that the camera looks at.
    pub focus_height: f32,
    /// Time in seconds for the focus to catch up with the target. 0 follows exactly.
    pub follow_time: f32,
    /// Time in seconds to ease back out after a wall stops blocking.
    pub recover_time: f32,
    /// The smoothed point the camera orbits.
    pub focus: Vec3,
    /// True once `focus` holds a real position.
    pub started: bool,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self {
            yaw: 0.0,
            pitch: -0.28,
            distance: 4.6,
            min_distance: 0.6,
            current_distance: 4.6,
            min_pitch: -1.3,
            max_pitch: 0.8,
            collision_radius: 0.25,
            focus_height: 1.45,
            follow_time: 0.07,
            recover_time: 0.35,
            focus: Vec3::ZERO,
            started: false,
        }
    }
}

/// Marks the entity the camera follows.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct CameraTarget;

/// How much of a gap a smoothing filter closes in `dt` for a time constant `tau`. 1 when `tau` is 0.
pub fn smoothing_factor(tau: f32, dt: f32) -> f32 {
    if tau <= 0.0 { 1.0 } else { 1.0 - (-dt / tau).exp() }
}

impl OrbitCamera {
    /// Turn the camera by a look delta in radians. `invert_y` flips up and down.
    pub fn apply_look(&mut self, look: Vec2, invert_y: bool) {
        self.yaw = (self.yaw - look.x).rem_euclid(core::f32::consts::TAU);
        let dy = if invert_y { look.y } else { -look.y };
        self.pitch = (self.pitch + dy).clamp(self.min_pitch, self.max_pitch);
    }

    /// The view rotation.
    pub fn rotation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }

    /// Follow `target_feet` and return the camera transform for this frame.
    pub fn update(&mut self, target_feet: Vec3, world: &CollisionWorld, dt: f32) -> Transform {
        let wanted_focus = target_feet + Vec3::Y * self.focus_height;
        if !self.started {
            self.focus = wanted_focus;
            self.started = true;
        } else {
            self.focus = self.focus.lerp(wanted_focus, smoothing_factor(self.follow_time, dt));
        }
        let rotation = self.rotation();
        let back = rotation * Vec3::Z;
        // How far back is free?
        let free = world
            .ray_cast(self.focus, back, self.distance, self.collision_radius)
            .unwrap_or(self.distance)
            .clamp(self.min_distance, self.distance);
        if free < self.current_distance {
            self.current_distance = free;
        } else {
            let k = smoothing_factor(self.recover_time, dt);
            self.current_distance += (free - self.current_distance) * k;
        }
        Transform::from_translation(self.focus + back * self.current_distance).with_rotation(rotation)
    }
}

/// Plugin-side system: turn with the look input and follow the target.
pub fn drive_camera(
    time: Res<Time>,
    world: Res<CollisionWorld>,
    actions: Res<ActionState>,
    settings: Res<Settings>,
    target: Query<&Transform, (With<CameraTarget>, Without<OrbitCamera>)>,
    mut cameras: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    let Some(target) = target.iter().next() else { return };
    for (mut rig, mut transform) in &mut cameras {
        rig.apply_look(actions.look, settings.invert_y);
        *transform = rig.update(target.translation, &world, time.delta_secs());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::SolidBox;

    fn open_world() -> CollisionWorld {
        CollisionWorld::new(vec![SolidBox::aligned(Vec3::new(0.0, -0.5, 0.0), Vec3::new(200.0, 1.0, 200.0))])
    }

    #[test]
    fn camera_sits_behind_and_above_the_target() {
        let mut cam = OrbitCamera::default();
        let t = cam.update(Vec3::ZERO, &open_world(), 1.0 / 60.0);
        assert!(t.translation.z > 3.0, "behind a target that faces -Z: {}", t.translation);
        assert!(t.translation.y > cam.focus_height, "above the focus");
        let forward = t.rotation * -Vec3::Z;
        let to_focus = (cam.focus - t.translation).normalize();
        assert!((forward - to_focus).length() < 1e-4, "looks at the focus");
        assert!((t.translation.distance(cam.focus) - cam.distance).abs() < 1e-4);
    }

    #[test]
    fn mouse_look_turns_and_clamps_pitch() {
        let mut cam = OrbitCamera::default();
        cam.apply_look(Vec2::new(0.5, 0.0), false);
        assert!((cam.yaw - (core::f32::consts::TAU - 0.5)).abs() < 1e-5, "mouse right turns right (yaw falls)");
        cam.apply_look(Vec2::new(0.0, 100.0), false);
        assert_eq!(cam.pitch, cam.min_pitch, "mouse down looks down, clamped");
        cam.apply_look(Vec2::new(0.0, -100.0), false);
        assert_eq!(cam.pitch, cam.max_pitch);
        cam.apply_look(Vec2::new(0.0, 100.0), true);
        assert_eq!(cam.pitch, cam.max_pitch, "inverted: mouse down looks up");
    }

    #[test]
    fn wall_behind_pulls_the_camera_in_at_once() {
        let mut boxes = open_world().boxes;
        boxes.push(SolidBox::aligned(Vec3::new(0.0, 2.0, 3.0), Vec3::new(10.0, 4.0, 0.5)));
        let world = CollisionWorld::new(boxes);
        let mut cam = OrbitCamera { pitch: 0.0, ..Default::default() };
        let t = cam.update(Vec3::ZERO, &world, 1.0 / 60.0);
        // Wall face at z = 2.75. Focus at z = 0. Camera stops one radius short.
        assert!(t.translation.z < 2.75, "not inside the wall: {}", t.translation.z);
        assert!(t.translation.z > 2.2, "close to the wall: {}", t.translation.z);
        assert!(cam.current_distance < cam.distance);
    }

    #[test]
    fn camera_eases_back_out_after_the_wall_is_gone() {
        let mut boxes = open_world().boxes;
        boxes.push(SolidBox::aligned(Vec3::new(0.0, 2.0, 3.0), Vec3::new(10.0, 4.0, 0.5)));
        let blocked = CollisionWorld::new(boxes);
        let mut cam = OrbitCamera { pitch: 0.0, ..Default::default() };
        cam.update(Vec3::ZERO, &blocked, 1.0 / 60.0);
        let near = cam.current_distance;
        let open = open_world();
        let mut last = near;
        for _ in 0..10 {
            cam.update(Vec3::ZERO, &open, 1.0 / 60.0);
            assert!(cam.current_distance >= last, "never moves closer while the way is clear");
            last = cam.current_distance;
        }
        assert!(last > near + 0.1, "moved out");
        assert!(last < cam.distance, "but gradually");
        for _ in 0..300 {
            cam.update(Vec3::ZERO, &open, 1.0 / 60.0);
        }
        assert!((cam.current_distance - cam.distance).abs() < 0.01);
    }

    #[test]
    fn camera_stays_above_the_ground_when_looking_up_from_below() {
        let mut cam = OrbitCamera { pitch: cam_max_up(), ..Default::default() };
        let t = cam.update(Vec3::ZERO, &open_world(), 1.0 / 60.0);
        assert!(t.translation.y >= cam.collision_radius - 1e-3, "above floor: {}", t.translation.y);
    }

    fn cam_max_up() -> f32 {
        OrbitCamera::default().max_pitch
    }

    #[test]
    fn camera_inside_a_wall_keeps_the_minimum_distance() {
        let boxes = vec![SolidBox::aligned(Vec3::new(0.0, 1.5, 0.0), Vec3::splat(4.0))];
        let mut cam = OrbitCamera::default();
        cam.update(Vec3::ZERO, &CollisionWorld::new(boxes), 1.0 / 60.0);
        assert!((cam.current_distance - cam.min_distance).abs() < 1e-4);
    }

    #[test]
    fn focus_follows_with_smoothing() {
        let mut cam = OrbitCamera::default();
        cam.update(Vec3::ZERO, &open_world(), 1.0 / 60.0);
        cam.update(Vec3::new(2.0, 0.0, 0.0), &open_world(), 1.0 / 60.0);
        assert!(cam.focus.x > 0.0 && cam.focus.x < 2.0, "partway: {}", cam.focus.x);
        for _ in 0..120 {
            cam.update(Vec3::new(2.0, 0.0, 0.0), &open_world(), 1.0 / 60.0);
        }
        assert!((cam.focus.x - 2.0).abs() < 0.01);
    }

    #[test]
    fn smoothing_factor_is_frame_rate_independent() {
        // Two half steps close the same gap as one full step.
        let one = smoothing_factor(0.1, 0.02);
        let two = 1.0 - (1.0 - smoothing_factor(0.1, 0.01)).powi(2);
        assert!((one - two).abs() < 1e-5);
        assert_eq!(smoothing_factor(0.0, 0.016), 1.0);
    }
}
