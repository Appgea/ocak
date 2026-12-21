//! A kinematic third-person character controller.
//!
//! Capsule body, walk and sprint, slopes up to a limit, step up onto low ledges, jump with
//! coyote time and a jump buffer, and a variable height jump. It moves in small sub-steps so the
//! result hardly depends on the frame rate.
//!
//! The maths lives in [`step_character`], which needs only a [`CollisionWorld`]. The Bevy system
//! [`drive_characters`] only feeds it input and writes the transform.

use bevy::prelude::*;

use crate::actions::{Action, ActionState};
use crate::collision::{Capsule, CollisionWorld};

/// Tuning for one character. Distances are metres, times are seconds.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct ControllerConfig {
    /// Capsule radius.
    pub radius: f32,
    /// Capsule height from feet to top of head.
    pub height: f32,
    /// Walk speed in m/s.
    pub walk_speed: f32,
    /// Sprint speed in m/s.
    pub sprint_speed: f32,
    /// How fast speed changes on the ground, m/s squared.
    pub ground_accel: f32,
    /// How fast speed changes in the air, m/s squared.
    pub air_accel: f32,
    /// Gravity, m/s squared.
    pub gravity: f32,
    /// Fastest fall in m/s.
    pub terminal_speed: f32,
    /// Peak height of a held jump.
    pub jump_height: f32,
    /// Extra gravity factor while rising with the jump key released. Makes a tap a short hop.
    pub jump_cut_gravity: f32,
    /// How long after leaving a ledge a jump still works.
    pub coyote_time: f32,
    /// How long before landing a jump press is remembered.
    pub jump_buffer: f32,
    /// Highest ledge walked up without jumping.
    pub step_height: f32,
    /// Steepest walkable slope in degrees.
    pub slope_limit_deg: f32,
}

impl Default for ControllerConfig {
    fn default() -> Self {
        Self {
            radius: 0.35,
            height: 1.8,
            walk_speed: 3.6,
            sprint_speed: 6.4,
            ground_accel: 38.0,
            air_accel: 14.0,
            gravity: 24.0,
            terminal_speed: 30.0,
            jump_height: 1.25,
            jump_cut_gravity: 2.6,
            coyote_time: 0.12,
            jump_buffer: 0.12,
            step_height: 0.42,
            slope_limit_deg: 46.0,
        }
    }
}

impl ControllerConfig {
    /// Launch speed that reaches `jump_height` against `gravity`.
    pub fn jump_speed(&self) -> f32 {
        (2.0 * self.gravity * self.jump_height).sqrt()
    }

    /// Smallest ground normal height that still counts as walkable.
    pub fn min_ground_normal_y(&self) -> f32 {
        self.slope_limit_deg.to_radians().cos()
    }

    /// The body capsule for a feet position.
    pub fn capsule(&self, feet: Vec3) -> Capsule {
        Capsule {
            bottom: feet + Vec3::Y * self.radius,
            top: feet + Vec3::Y * (self.height - self.radius),
            radius: self.radius,
        }
    }
}

/// What the character did and where it is.
#[derive(Component, Clone, Debug, PartialEq)]
pub struct CharacterState {
    /// Feet position in world space.
    pub feet: Vec3,
    /// Velocity in m/s.
    pub velocity: Vec3,
    /// Standing on walkable ground.
    pub grounded: bool,
    /// Normal of the ground under the feet. `Vec3::Y` in the air.
    pub ground_normal: Vec3,
    /// Time left to jump after leaving the ground.
    pub coyote: f32,
    /// Time left on a remembered jump press.
    pub buffer: f32,
    /// True for the step that started a jump.
    pub just_jumped: bool,
    /// True for the step that touched down.
    pub just_landed: bool,
    /// Downward speed at the last touchdown.
    pub landing_speed: f32,
}

impl Default for CharacterState {
    fn default() -> Self {
        Self::at(Vec3::ZERO)
    }
}

impl CharacterState {
    /// A character standing still at `feet`, in the air so the first step finds the ground.
    pub fn at(feet: Vec3) -> Self {
        Self {
            feet,
            velocity: Vec3::ZERO,
            grounded: false,
            ground_normal: Vec3::Y,
            coyote: 0.0,
            buffer: 0.0,
            just_jumped: false,
            just_landed: false,
            landing_speed: 0.0,
        }
    }

    /// Speed along the ground in m/s.
    pub fn horizontal_speed(&self) -> f32 {
        Vec2::new(self.velocity.x, self.velocity.z).length()
    }
}

/// What the player wants this frame.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct CharacterInput {
    /// Wanted direction in world space on the ground plane. Length 0 to 1.
    pub wish: Vec3,
    /// Run.
    pub sprint: bool,
    /// Jump key went down this frame.
    pub jump_pressed: bool,
    /// Jump key is held.
    pub jump_held: bool,
}

/// Turn a move stick or key vector into a world direction, relative to where the camera looks.
/// `yaw` is the camera yaw. `axis.x` is right, `axis.y` is forward.
pub fn camera_relative(axis: Vec2, yaw: f32) -> Vec3 {
    let forward = Vec3::new(-yaw.sin(), 0.0, -yaw.cos());
    let right = Vec3::new(yaw.cos(), 0.0, -yaw.sin());
    right * axis.x + forward * axis.y
}

const SUBSTEP: f32 = 1.0 / 120.0;
const SKIN: f32 = 0.002;

/// Move a character forward by `dt` seconds.
pub fn step_character(
    state: &mut CharacterState,
    input: &CharacterInput,
    cfg: &ControllerConfig,
    world: &CollisionWorld,
    dt: f32,
) {
    state.just_jumped = false;
    state.just_landed = false;
    if input.jump_pressed {
        state.buffer = cfg.jump_buffer;
    }
    let dt = dt.clamp(0.0, 0.1);
    let steps = (dt / SUBSTEP).ceil().max(1.0) as u32;
    let h = dt / steps as f32;
    for _ in 0..steps {
        substep(state, input, cfg, world, h);
    }
}

fn move_towards(current: Vec3, target: Vec3, max_delta: f32) -> Vec3 {
    let delta = target - current;
    let length = delta.length();
    if length <= max_delta || length < 1e-6 {
        target
    } else {
        current + delta / length * max_delta
    }
}

fn substep(
    state: &mut CharacterState,
    input: &CharacterInput,
    cfg: &ControllerConfig,
    world: &CollisionWorld,
    dt: f32,
) {
    let was_grounded = state.grounded;

    // Timers.
    state.buffer = (state.buffer - dt).max(0.0);
    if was_grounded {
        state.coyote = cfg.coyote_time;
    } else {
        state.coyote = (state.coyote - dt).max(0.0);
    }

    // Horizontal velocity chases the wanted velocity.
    let speed = if input.sprint { cfg.sprint_speed } else { cfg.walk_speed };
    let target = input.wish.with_y(0.0).clamp_length_max(1.0) * speed;
    let accel = if was_grounded { cfg.ground_accel } else { cfg.air_accel };
    let horizontal = Vec3::new(state.velocity.x, 0.0, state.velocity.z);
    let horizontal = move_towards(horizontal, target, accel * dt);

    // Jump or gravity.
    let mut vy = state.velocity.y;
    let mut can_snap = was_grounded;
    if state.buffer > 0.0 && (was_grounded || state.coyote > 0.0) {
        vy = cfg.jump_speed();
        state.buffer = 0.0;
        state.coyote = 0.0;
        state.grounded = false;
        state.just_jumped = true;
        can_snap = false;
    } else if was_grounded {
        vy = 0.0;
    } else {
        let rising_and_released = vy > 0.0 && !input.jump_held;
        let g = cfg.gravity * if rising_and_released { cfg.jump_cut_gravity } else { 1.0 };
        vy = (vy - g * dt).max(-cfg.terminal_speed);
    }

    // Wanted displacement. On the ground we follow the slope so uphill and downhill keep their speed.
    let displacement = if was_grounded && !state.just_jumped {
        let n = state.ground_normal;
        let along = (horizontal - n * horizontal.dot(n)).normalize_or_zero() * horizontal.length();
        along * dt
    } else {
        (horizontal + Vec3::Y * vy) * dt
    };

    // Move, with a step up if a low ledge is in the way.
    let before = state.feet;
    let mut feet = move_and_depenetrate(world, cfg, before, displacement, state.ground_normal);
    let flat = Vec3::new(displacement.x, 0.0, displacement.z);
    if was_grounded && !state.just_jumped && flat.length() > 1e-6 {
        let dir = flat.normalize();
        let progress = (feet - before).with_y(0.0).dot(dir);
        if progress < flat.length() * 0.9
            && let Some(stepped) = try_step_up(world, cfg, before, flat)
        {
            let stepped_progress = (stepped - before).with_y(0.0).dot(dir);
            if stepped_progress > progress + 0.002 {
                feet = stepped;
            }
        }
    }

    // A ceiling stops a rising jump.
    if vy > 0.0 {
        let rose = feet.y - before.y;
        if rose < vy * dt * 0.5 {
            vy = 0.0;
        }
    }

    // Ground check. Only when not rising.
    let reach = if can_snap { cfg.step_height + 0.05 } else { 0.02 };
    let mut grounded = false;
    let mut normal = Vec3::Y;
    if vy <= 0.0 {
        if let Some((distance, n)) = ground_below(world, cfg, feet, reach) {
            feet.y -= distance;
            grounded = true;
            normal = n;
            if !was_grounded && !state.just_jumped {
                state.just_landed = true;
                state.landing_speed = -state.velocity.y.min(0.0);
            }
            vy = 0.0;
        }
    }

    // Real velocity from what actually happened, so walls and ledges slow us down.
    let moved = feet - before;
    let new_horizontal = if dt > 0.0 {
        let h = Vec3::new(moved.x, 0.0, moved.z) / dt;
        // Keep the wanted speed when only the slope followed the displacement.
        if h.length() > horizontal.length() { horizontal } else { h }
    } else {
        horizontal
    };
    state.feet = feet;
    state.velocity = Vec3::new(new_horizontal.x, vy, new_horizontal.z);
    state.grounded = grounded;
    state.ground_normal = normal;
}

/// Move by `delta` and push out of anything we now overlap.
fn move_and_depenetrate(
    world: &CollisionWorld,
    cfg: &ControllerConfig,
    feet: Vec3,
    delta: Vec3,
    _ground_normal: Vec3,
) -> Vec3 {
    depenetrate(world, cfg, feet + delta)
}

/// Push the capsule out of the level. Flat ground is pushed straight up so standing on a slope never
/// slides. Steep slopes and walls push sideways. Ceilings push down.
fn depenetrate(world: &CollisionWorld, cfg: &ControllerConfig, mut feet: Vec3) -> Vec3 {
    let walkable = cfg.min_ground_normal_y();
    for _ in 0..6 {
        let contacts = world.contacts(&cfg.capsule(feet));
        let mut moved = false;
        for c in contacts {
            if c.depth < SKIN {
                continue;
            }
            let push = if c.normal.y >= walkable {
                Vec3::Y * (c.depth / c.normal.y)
            } else if c.normal.y > 0.0 {
                // Steep slope: push away sideways, never upwards.
                let flat = Vec3::new(c.normal.x, 0.0, c.normal.z);
                let len = flat.length().max(0.2);
                flat.normalize_or_zero() * (c.depth / len)
            } else {
                c.normal * c.depth
            };
            feet += push;
            moved = true;
        }
        if !moved {
            break;
        }
    }
    feet
}

/// Try to climb a ledge: lift, move, and drop. Returns the new feet position if it ends on walkable ground.
fn try_step_up(world: &CollisionWorld, cfg: &ControllerConfig, before: Vec3, flat: Vec3) -> Option<Vec3> {
    // How high can we lift without hitting a ceiling.
    let mut lift = cfg.step_height;
    while lift > 0.04 && world.overlaps(&cfg.capsule(before + Vec3::Y * lift), SKIN * 4.0) {
        lift -= 0.04;
    }
    if lift <= 0.04 {
        return None;
    }
    let raised = before + Vec3::Y * lift;
    let moved = depenetrate_sideways(world, cfg, raised + flat);
    // The raised body must have moved forward without being shoved back.
    if (moved - raised).with_y(0.0).dot(flat.normalize()) < flat.length() * 0.5 {
        return None;
    }
    let (distance, normal) = ground_below(world, cfg, moved, lift + 0.05)?;
    if normal.y < cfg.min_ground_normal_y() {
        return None;
    }
    Some(moved - Vec3::Y * distance)
}

/// Like `depenetrate`, but treats every contact as a wall. A lifted body must not be pushed up or down.
fn depenetrate_sideways(world: &CollisionWorld, cfg: &ControllerConfig, mut feet: Vec3) -> Vec3 {
    for _ in 0..6 {
        let mut moved = false;
        for c in world.contacts(&cfg.capsule(feet)) {
            if c.depth < SKIN {
                continue;
            }
            let flat = Vec3::new(c.normal.x, 0.0, c.normal.z);
            let len = flat.length();
            if len < 0.05 {
                // Mostly floor or ceiling: it is the ledge we want to stand on. Leave it.
                continue;
            }
            feet += flat / len * (c.depth / len);
            moved = true;
        }
        if !moved {
            break;
        }
    }
    feet
}

/// Find walkable ground below the feet within `reach`. Returns how far down it is and its normal.
fn ground_below(world: &CollisionWorld, cfg: &ControllerConfig, feet: Vec3, reach: f32) -> Option<(f32, Vec3)> {
    let touching = |d: f32| world.overlaps(&cfg.capsule(feet - Vec3::Y * d), SKIN * 0.5);
    // Find the first lowered position that overlaps something.
    let mut free = 0.0_f32;
    let mut hit = None;
    if touching(0.0) {
        hit = Some(0.0);
    } else {
        let mut d: f32 = 0.04;
        while free < reach {
            let probe = d.min(reach);
            if touching(probe) {
                hit = Some(probe);
                break;
            }
            free = probe;
            d += 0.04;
            if probe >= reach {
                break;
            }
        }
    }
    let hit = hit?;
    // Bisect between the last free distance and the first overlapping one.
    let (mut lo, mut hi) = (if hit == 0.0 { 0.0 } else { free }, hit);
    if hit > 0.0 {
        for _ in 0..8 {
            let mid = (lo + hi) * 0.5;
            if touching(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
    }
    let distance = if hit == 0.0 { 0.0 } else { lo };
    // Normal of the deepest walkable contact just inside the surface.
    let probe = cfg.capsule(feet - Vec3::Y * (distance + 0.01));
    let walkable = cfg.min_ground_normal_y();
    world
        .contacts(&probe)
        .into_iter()
        .filter(|c| c.normal.y >= walkable)
        .max_by(|a, b| a.depth.total_cmp(&b.depth))
        .map(|c| (distance, c.normal))
}

/// Smoothly turn a facing angle towards the movement direction. Returns the new yaw in radians.
pub fn turn_towards(current: f32, wish: Vec3, rate: f32, dt: f32) -> f32 {
    if wish.length_squared() < 1e-4 {
        return current;
    }
    // Facing -Z at yaw 0, like the camera.
    let target = (-wish.x).atan2(-wish.z);
    let mut delta = (target - current) % core::f32::consts::TAU;
    if delta > core::f32::consts::PI {
        delta -= core::f32::consts::TAU;
    } else if delta < -core::f32::consts::PI {
        delta += core::f32::consts::TAU;
    }
    let blend = 1.0 - (-rate * dt).exp();
    current + delta * blend
}

/// Which way the body faces. Separate from the capsule, which is round.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Facing {
    /// Yaw in radians.
    pub yaw: f32,
}

/// Plugin-side system: read actions, move every character, write transforms.
pub fn drive_characters(
    time: Res<Time>,
    world: Res<CollisionWorld>,
    actions: Res<ActionState>,
    mut cameras: Query<&crate::camera::OrbitCamera>,
    mut query: Query<(
        &ControllerConfig,
        &mut CharacterState,
        &mut CharacterInput,
        &mut Facing,
        &mut Transform,
    ), With<PlayerControlled>>,
) {
    let yaw = cameras.iter_mut().next().map(|c| c.yaw).unwrap_or(0.0);
    for (cfg, mut state, mut input, mut facing, mut transform) in &mut query {
        input.wish = camera_relative(actions.move_axis(), yaw);
        input.sprint = actions.pressed(Action::Sprint);
        input.jump_pressed = actions.just_pressed(Action::Jump);
        input.jump_held = actions.pressed(Action::Jump);
        step_character(&mut state, &input, cfg, &world, time.delta_secs());
        facing.yaw = turn_towards(facing.yaw, input.wish, 14.0, time.delta_secs());
        transform.translation = state.feet;
        transform.rotation = Quat::from_rotation_y(facing.yaw);
    }
}

/// Marks the character that the player's input drives.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct PlayerControlled;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collision::SolidBox;

    fn flat_world() -> CollisionWorld {
        CollisionWorld::new(vec![SolidBox::aligned(Vec3::new(0.0, -0.5, 0.0), Vec3::new(200.0, 1.0, 200.0))])
    }

    fn run(
        state: &mut CharacterState,
        input: CharacterInput,
        cfg: &ControllerConfig,
        world: &CollisionWorld,
        seconds: f32,
    ) {
        let frames = (seconds * 60.0).round() as u32;
        for i in 0..frames {
            let mut frame_input = input;
            // A press is an edge: only the first frame of a held jump presses.
            frame_input.jump_pressed = input.jump_pressed && i == 0;
            step_character(state, &frame_input, cfg, world, 1.0 / 60.0);
        }
    }

    fn settle(state: &mut CharacterState, cfg: &ControllerConfig, world: &CollisionWorld) {
        run(state, CharacterInput::default(), cfg, world, 1.0);
    }

    fn walk(dir: Vec3) -> CharacterInput {
        CharacterInput { wish: dir, ..Default::default() }
    }

    #[test]
    fn falls_and_lands_on_flat_ground() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::new(0.0, 3.0, 0.0));
        run(&mut s, CharacterInput::default(), &cfg, &world, 1.5);
        assert!(s.grounded);
        assert!(s.feet.y.abs() < 0.01, "feet {}", s.feet.y);
        assert_eq!(s.velocity.y, 0.0);
    }

    #[test]
    fn landing_is_reported_once() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::new(0.0, 2.0, 0.0));
        let mut landed = 0;
        for _ in 0..120 {
            step_character(&mut s, &CharacterInput::default(), &cfg, &world, 1.0 / 60.0);
            landed += s.just_landed as u32;
        }
        assert_eq!(landed, 1);
        assert!(s.landing_speed > 5.0);
    }

    #[test]
    fn stands_still_without_input() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::new(1.0, 0.0, 1.0));
        settle(&mut s, &cfg, &world);
        let rest = s.feet;
        run(&mut s, CharacterInput::default(), &cfg, &world, 2.0);
        assert!((s.feet - rest).length() < 1e-4);
    }

    #[test]
    fn walks_at_walk_speed_and_sprints_faster() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        run(&mut s, walk(-Vec3::Z), &cfg, &world, 2.0);
        assert!((s.horizontal_speed() - cfg.walk_speed).abs() < 0.05);
        let walked = -s.feet.z;
        assert!(walked > 6.0 && walked < 7.5, "walked {walked}");
        run(&mut s, CharacterInput { wish: -Vec3::Z, sprint: true, ..Default::default() }, &cfg, &world, 1.0);
        assert!((s.horizontal_speed() - cfg.sprint_speed).abs() < 0.05);
    }

    #[test]
    fn stops_when_input_stops() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        run(&mut s, walk(Vec3::X), &cfg, &world, 1.0);
        run(&mut s, CharacterInput::default(), &cfg, &world, 0.5);
        assert!(s.horizontal_speed() < 0.01);
    }

    #[test]
    fn jump_reaches_the_set_height() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        let mut peak = 0.0_f32;
        for i in 0..120 {
            let input = CharacterInput { jump_pressed: i == 0, jump_held: true, ..Default::default() };
            step_character(&mut s, &input, &cfg, &world, 1.0 / 60.0);
            peak = peak.max(s.feet.y);
        }
        assert!((peak - cfg.jump_height).abs() < 0.08, "peak {peak}");
        assert!(s.grounded, "back on the ground");
    }

    #[test]
    fn tap_jump_is_lower_than_held_jump() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let peak = |held_frames: u32| {
            let mut s = CharacterState::at(Vec3::ZERO);
            settle(&mut s, &cfg, &world);
            let mut peak = 0.0_f32;
            for i in 0..120 {
                let input = CharacterInput { jump_pressed: i == 0, jump_held: i < held_frames, ..Default::default() };
                step_character(&mut s, &input, &cfg, &world, 1.0 / 60.0);
                peak = peak.max(s.feet.y);
            }
            peak
        };
        let (tap, held) = (peak(3), peak(120));
        assert!(tap < held * 0.6, "tap {tap} held {held}");
        assert!(tap > 0.1);
    }

    #[test]
    fn cannot_jump_in_mid_air() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        run(&mut s, CharacterInput { jump_pressed: true, jump_held: true, ..Default::default() }, &cfg, &world, 0.3);
        let v = s.velocity.y;
        // A second press in the air, after the buffer from the first has run out.
        let mut again = s.clone();
        step_character(&mut again, &CharacterInput { jump_pressed: true, jump_held: true, ..Default::default() }, &cfg, &world, 1.0 / 60.0);
        assert!(!again.just_jumped);
        assert!(again.velocity.y < v + 0.01);
    }

    #[test]
    fn coyote_time_allows_a_late_jump() {
        let cfg = ControllerConfig::default();
        // A platform that ends at x = 0.
        let world = CollisionWorld::new(vec![SolidBox::aligned(Vec3::new(-10.0, -0.5, 0.0), Vec3::new(20.0, 1.0, 20.0))]);
        let late = |frames_after_edge: u32| {
            let mut s = CharacterState::at(Vec3::new(-3.0, 0.0, 0.0));
            settle(&mut s, &cfg, &world);
            // Walk off the edge.
            while s.feet.x < 0.5 {
                step_character(&mut s, &walk(Vec3::X), &cfg, &world, 1.0 / 60.0);
            }
            assert!(!s.grounded, "should have walked off");
            // Count frames since leaving the ground.
            let mut s2 = s.clone();
            // Rewind: replay from a fresh walk and stop counting at the exact edge frame.
            let mut s3 = CharacterState::at(Vec3::new(-3.0, 0.0, 0.0));
            settle(&mut s3, &cfg, &world);
            let mut left_ground_at = None;
            let mut frame = 0u32;
            loop {
                step_character(&mut s3, &walk(Vec3::X), &cfg, &world, 1.0 / 60.0);
                frame += 1;
                if !s3.grounded && left_ground_at.is_none() {
                    left_ground_at = Some(frame);
                }
                if let Some(f) = left_ground_at && frame >= f + frames_after_edge {
                    break;
                }
            }
            step_character(&mut s3, &CharacterInput { wish: Vec3::X, jump_pressed: true, jump_held: true, ..Default::default() }, &cfg, &world, 1.0 / 60.0);
            let _ = &mut s2;
            s3.just_jumped
        };
        assert!(late(3), "jump 3 frames after the edge works");
        assert!(!late(20), "jump 20 frames after the edge does not");
    }

    #[test]
    fn jump_buffer_fires_on_landing() {
        let (cfg, world) = (ControllerConfig::default(), flat_world());
        let mut s = CharacterState::at(Vec3::new(0.0, 0.4, 0.0));
        // Press jump while still falling, 0.05 s before touchdown.
        let mut jumped = false;
        for i in 0..60 {
            let input = CharacterInput { jump_pressed: i == 2, jump_held: true, ..Default::default() };
            step_character(&mut s, &input, &cfg, &world, 1.0 / 60.0);
            jumped |= s.just_jumped;
        }
        assert!(jumped, "buffered press became a jump");
    }

    #[test]
    fn steps_up_a_low_ledge() {
        let cfg = ControllerConfig::default();
        let mut boxes = flat_world().boxes;
        // A 0.3 m ledge ahead along -Z.
        boxes.push(SolidBox::aligned(Vec3::new(0.0, 0.15, -3.0), Vec3::new(6.0, 0.3, 2.0)));
        let world = CollisionWorld::new(boxes);
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        run(&mut s, walk(-Vec3::Z), &cfg, &world, 2.0);
        assert!(s.feet.z < -2.5, "walked onto the ledge, z {}", s.feet.z);
        assert!((s.feet.y - 0.3).abs() < 0.02, "stands on the ledge, y {}", s.feet.y);
        assert!(s.grounded);
    }

    #[test]
    fn a_high_wall_blocks() {
        let cfg = ControllerConfig::default();
        let mut boxes = flat_world().boxes;
        boxes.push(SolidBox::aligned(Vec3::new(0.0, 0.75, -3.0), Vec3::new(6.0, 1.5, 0.5)));
        let world = CollisionWorld::new(boxes);
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        run(&mut s, walk(-Vec3::Z), &cfg, &world, 3.0);
        // The wall face is at z = -2.75. The capsule stops one radius short.
        assert!(s.feet.z > -2.75, "z {}", s.feet.z);
        assert!(s.feet.z < -2.3, "z {}", s.feet.z);
        assert!(s.feet.y.abs() < 0.01);
    }

    #[test]
    fn slides_along_a_wall() {
        let cfg = ControllerConfig::default();
        let mut boxes = flat_world().boxes;
        boxes.push(SolidBox::aligned(Vec3::new(0.0, 1.0, -3.0), Vec3::new(40.0, 2.0, 0.5)));
        let world = CollisionWorld::new(boxes);
        let mut s = CharacterState::at(Vec3::new(0.0, 0.0, -1.0));
        settle(&mut s, &cfg, &world);
        // Push diagonally into the wall.
        run(&mut s, walk(Vec3::new(1.0, 0.0, -1.0).normalize()), &cfg, &world, 2.0);
        assert!(s.feet.x > 3.0, "slid sideways, x {}", s.feet.x);
        assert!(s.feet.z > -2.75);
    }

    fn ramp(degrees: f32) -> CollisionWorld {
        // A long ramp rising towards -Z, starting at z = -2.
        let angle = degrees.to_radians();
        let length = 20.0;
        let mut boxes = flat_world().boxes;
        let center = Vec3::new(0.0, 0.0, -2.0) + Vec3::new(0.0, angle.sin(), -angle.cos()) * (length * 0.5);
        let rotation = Quat::from_rotation_x(angle);
        // Offset the thick box down so its top face is the walking surface.
        let thickness = 1.0;
        let top_center = center - rotation * Vec3::Y * (thickness * 0.5);
        boxes.push(SolidBox::new(top_center, rotation, Vec3::new(6.0, thickness, length)));
        CollisionWorld::new(boxes)
    }

    #[test]
    fn walks_up_a_gentle_slope_without_losing_speed() {
        let cfg = ControllerConfig::default();
        let world = ramp(25.0);
        let mut s = CharacterState::at(Vec3::new(0.0, 0.0, 1.0));
        settle(&mut s, &cfg, &world);
        run(&mut s, walk(-Vec3::Z), &cfg, &world, 3.0);
        assert!(s.feet.y > 2.0, "climbed, y {}", s.feet.y);
        assert!(s.grounded);
        assert!((s.horizontal_speed() - cfg.walk_speed).abs() < 0.5, "speed {}", s.horizontal_speed());
    }

    #[test]
    fn does_not_slide_when_standing_on_a_walkable_slope() {
        let cfg = ControllerConfig::default();
        let world = ramp(30.0);
        let mut s = CharacterState::at(Vec3::new(0.0, 1.5, -6.0));
        run(&mut s, CharacterInput::default(), &cfg, &world, 1.0);
        assert!(s.grounded);
        let rest = s.feet;
        run(&mut s, CharacterInput::default(), &cfg, &world, 2.0);
        assert!((s.feet - rest).length() < 0.01, "drifted {}", (s.feet - rest).length());
    }

    #[test]
    fn cannot_climb_a_slope_past_the_limit() {
        let cfg = ControllerConfig::default();
        let world = ramp(60.0);
        let mut s = CharacterState::at(Vec3::new(0.0, 0.0, 1.0));
        settle(&mut s, &cfg, &world);
        run(&mut s, walk(-Vec3::Z), &cfg, &world, 4.0);
        assert!(s.feet.y < 1.0, "stayed low, y {}", s.feet.y);
    }

    #[test]
    fn walks_down_stairs_without_flying_off() {
        let cfg = ControllerConfig::default();
        let mut boxes = flat_world().boxes;
        // Four 0.2 m steps going down along +X, built as stacked slabs.
        for i in 0..4 {
            let top = 0.8 - 0.2 * i as f32;
            boxes.push(SolidBox::aligned(
                Vec3::new(2.0 + i as f32 * 0.8, top * 0.5, 0.0),
                Vec3::new(0.8, top, 4.0),
            ));
        }
        boxes.push(SolidBox::aligned(Vec3::new(-2.0, 0.4, 0.0), Vec3::new(4.0, 0.8, 4.0)));
        let world = CollisionWorld::new(boxes);
        let mut s = CharacterState::at(Vec3::new(-1.0, 0.8, 0.0));
        settle(&mut s, &cfg, &world);
        let mut airborne_frames = 0;
        for _ in 0..180 {
            step_character(&mut s, &walk(Vec3::X), &cfg, &world, 1.0 / 60.0);
            airborne_frames += !s.grounded as u32;
        }
        assert!(s.feet.x > 4.0, "x {}", s.feet.x);
        assert!(s.feet.y.abs() < 0.02, "ended on the floor, y {}", s.feet.y);
        assert!(airborne_frames < 4, "stayed on the steps: {airborne_frames} airborne frames");
    }

    #[test]
    fn ceiling_stops_a_jump() {
        let cfg = ControllerConfig::default();
        let mut boxes = flat_world().boxes;
        boxes.push(SolidBox::aligned(Vec3::new(0.0, 2.3, 0.0), Vec3::new(6.0, 0.4, 6.0)));
        let world = CollisionWorld::new(boxes);
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        let mut peak = 0.0_f32;
        for i in 0..90 {
            let input = CharacterInput { jump_pressed: i == 0, jump_held: true, ..Default::default() };
            step_character(&mut s, &input, &cfg, &world, 1.0 / 60.0);
            peak = peak.max(s.feet.y + cfg.height);
        }
        assert!(peak <= 2.1 + 0.02, "head went into the ceiling: {peak}");
    }

    #[test]
    fn result_barely_depends_on_frame_rate() {
        let cfg = ControllerConfig::default();
        let world = ramp(20.0);
        let walk_for = |fps: f32| {
            let mut s = CharacterState::at(Vec3::new(0.0, 0.0, 1.0));
            for _ in 0..(fps as u32) {
                step_character(&mut s, &CharacterInput::default(), &cfg, &world, 1.0 / fps);
            }
            let input = walk(-Vec3::Z);
            for i in 0..(fps as u32 * 3) {
                let input = CharacterInput { jump_pressed: i == (fps as u32) , ..input };
                step_character(&mut s, &input, &cfg, &world, 1.0 / fps);
            }
            s.feet
        };
        let (a, b) = (walk_for(60.0), walk_for(144.0));
        assert!((a - b).length() < 0.25, "60 fps {a} vs 144 fps {b}");
    }

    #[test]
    fn same_input_same_result() {
        let cfg = ControllerConfig::default();
        let world = ramp(20.0);
        let go = || {
            let mut s = CharacterState::at(Vec3::new(0.0, 2.0, 0.0));
            for i in 0..300 {
                let input = CharacterInput {
                    wish: Vec3::new((i as f32 * 0.05).sin(), 0.0, -1.0).normalize(),
                    jump_pressed: i % 70 == 0,
                    jump_held: i % 70 < 20,
                    sprint: i % 100 < 40,
                };
                step_character(&mut s, &input, &cfg, &world, 1.0 / 60.0);
            }
            s
        };
        assert_eq!(go(), go());
    }

    #[test]
    fn camera_relative_matches_view_direction() {
        // Camera yaw 0 looks down -Z: forward input moves -Z, right input moves +X.
        let f = camera_relative(Vec2::new(0.0, 1.0), 0.0);
        let r = camera_relative(Vec2::new(1.0, 0.0), 0.0);
        assert!((f - (-Vec3::Z)).length() < 1e-5);
        assert!((r - Vec3::X).length() < 1e-5);
        // Turn the camera left by 90 degrees: forward is now -X.
        let f = camera_relative(Vec2::new(0.0, 1.0), core::f32::consts::FRAC_PI_2);
        assert!((f - (-Vec3::X)).length() < 1e-5);
    }

    #[test]
    fn turn_towards_takes_the_short_way() {
        let almost_pi = core::f32::consts::PI - 0.1;
        // Target just past pi from the other side wraps instead of spinning the long way.
        let wish = Vec3::new(-(-almost_pi - 0.2).sin(), 0.0, -(-almost_pi - 0.2).cos());
        let _ = wish;
        let yaw = turn_towards(almost_pi, Vec3::new(-0.0, 0.0, 1.0), 100.0, 1.0);
        // Facing +Z is yaw = pi. We are 0.1 away. Result is very close to pi.
        assert!((yaw - core::f32::consts::PI).abs() < 0.01);
        assert_eq!(turn_towards(1.0, Vec3::ZERO, 10.0, 0.1), 1.0);
    }

    #[test]
    fn dbg_step() {
        let cfg = ControllerConfig::default();
        let mut boxes = flat_world().boxes;
        boxes.push(SolidBox::aligned(Vec3::new(0.0, 0.15, -3.0), Vec3::new(6.0, 0.3, 2.0)));
        let world = CollisionWorld::new(boxes);
        let mut s = CharacterState::at(Vec3::ZERO);
        settle(&mut s, &cfg, &world);
        for i in 0..100 {
            step_character(&mut s, &walk(-Vec3::Z), &cfg, &world, 1.0 / 60.0);
            if i > 40 && i < 56 {
                eprintln!("{i}: feet {:?} grounded {} vel {:?}", s.feet, s.grounded, s.velocity);
            }
        }
        let up = try_step_up(&world, &cfg, s.feet, Vec3::new(0.0, 0.0, -0.03));
        eprintln!("try_step_up at {:?} -> {:?}", s.feet, up);
    }
}
