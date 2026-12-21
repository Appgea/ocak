//! Raycast-suspension cars on top of the physics world.
//!
//! Each wheel casts a ray down from its mount point. The ray length gives a spring and damper
//! force. An anti-roll bar couples the two wheels of an axle. The tyre force comes from a
//! Pacejka-style friction curve on slip ratio and slip angle, limited by a friction circle.
//! The engine has a torque curve and an automatic gearbox. The handbrake locks the rear wheels
//! and cuts their sideways grip, so the car drifts.
//!
//! Forward is -Z, right is +X, up is +Y in the car's local space.
//! Add [`VehiclePlugin`], spawn a [`RigidBody::Dynamic`] with a [`Collider`], a [`Vehicle`] and
//! a [`VehicleScript`] (optional). Set [`Vehicle::input`] each fixed step or give a script.
//! Everything runs in `FixedUpdate` at the fixed step, so a scripted run is repeatable.

use super::*;
use bevy::{prelude::*, transform::TransformSystems};

/// One tyre force curve: `peak * sin(shape * atan(bx - curvature * (bx - atan(bx))))`, `x` = slip.
#[derive(Clone, Copy, Debug)]
pub struct TyreCurve {
    /// Slope near zero slip. Higher is a sharper tyre.
    pub stiffness: f32,
    /// Shape factor. Around 1.3 for sideways, 1.7 for lengthwise.
    pub shape: f32,
    /// Grip coefficient. The force at the peak is `peak` times the load.
    pub peak: f32,
    /// Curvature factor. Lower values give a flatter, more forgiving peak.
    pub curvature: f32,
}

impl TyreCurve {
    /// Normalised force (about -peak..peak) for a slip value.
    pub fn force(&self, slip: f32) -> f32 {
        let bx = self.stiffness * slip;
        self.peak * (self.shape * (bx - self.curvature * (bx - bx.atan())).atan()).sin()
    }
}

/// Where a wheel sits and what it does.
#[derive(Clone, Copy, Debug)]
pub struct WheelConfig {
    /// Top of the suspension in the car's local space.
    pub mount: Vec3,
    /// Turns with the steering.
    pub steer: bool,
    /// Gets engine torque.
    pub drive: bool,
    /// Locked by the handbrake.
    pub rear: bool,
}

/// All the numbers that make one car feel different from another.
#[derive(Clone, Debug)]
pub struct VehicleConfig {
    /// One entry per wheel.
    pub wheels: Vec<WheelConfig>,
    /// Tyre radius in metres.
    pub wheel_radius: f32,
    /// Wheel plus its share of the driveline, kg m².
    pub wheel_inertia: f32,
    /// Engine and flywheel inertia in kg m². It is felt at the wheels times the gear ratio squared,
    /// so low gears are heavy and calm, and high gears are light.
    pub engine_inertia: f32,
    /// Suspension length when fully extended, metres.
    pub suspension_length: f32,
    /// Spring rate, N/m per wheel.
    pub spring: f32,
    /// Damping while compressing, N s/m.
    pub damper_bump: f32,
    /// Damping while extending, N s/m.
    pub damper_rebound: f32,
    /// Anti-roll bar stiffness in N per metre of left-right compression difference.
    pub anti_roll: f32,
    /// Lengthwise tyre curve over slip ratio.
    pub longitudinal: TyreCurve,
    /// Sideways tyre curve over slip angle in radians.
    pub lateral: TyreCurve,
    /// Engine torque (Nm) against rpm. Sorted by rpm.
    pub engine_curve: Vec<(f32, f32)>,
    /// Engine speed when the clutch slips, rpm.
    pub idle_rpm: f32,
    /// Fuel cut above this engine speed, rpm.
    pub redline_rpm: f32,
    /// Forward gear ratios, first gear first.
    pub gears: Vec<f32>,
    /// Reverse gear ratio.
    pub reverse_gear: f32,
    /// Differential ratio.
    pub final_drive: f32,
    /// Share of engine torque that reaches the wheels.
    pub drivetrain_efficiency: f32,
    /// Total brake torque at the wheels, split 60% front and 40% rear.
    pub brake_torque: f32,
    /// Rear sideways grip while the handbrake is held (1 is full grip).
    pub handbrake_lateral: f32,
    /// Steering lock in radians at standstill.
    pub max_steer: f32,
    /// Speed in m/s where the steering lock has dropped to a fifth.
    pub steer_fade_speed: f32,
    /// How quickly the wheels follow the steering input, rad/s.
    pub steer_rate: f32,
    /// Air drag: force is `drag * v^2`.
    pub drag: f32,
    /// Downforce: force is `downforce * v^2`.
    pub downforce: f32,
    /// Rolling resistance as a fraction of wheel load.
    pub rolling_resistance: f32,
}

impl Default for VehicleConfig {
    /// A rear-drive sports saloon, about 1250 kg, 3.0 m wheelbase, 0.34 m wheels.
    fn default() -> Self {
        let mut wheels = Vec::new();
        for (z, steer, drive, rear) in [(-1.35, true, false, false), (1.40, false, true, true)] {
            for x in [-0.82, 0.82] {
                wheels.push(WheelConfig {
                    mount: Vec3::new(x, -0.05, z),
                    steer,
                    drive,
                    rear,
                });
            }
        }
        Self {
            wheels,
            wheel_radius: 0.34,
            wheel_inertia: 1.6,
            engine_inertia: 0.22,
            suspension_length: 0.30,
            spring: 36_000.0,
            damper_bump: 2_400.0,
            damper_rebound: 3_400.0,
            anti_roll: 9_000.0,
            longitudinal: TyreCurve {
                stiffness: 11.0,
                shape: 1.65,
                peak: 1.15,
                curvature: 0.2,
            },
            lateral: TyreCurve {
                stiffness: 8.5,
                shape: 1.35,
                peak: 1.1,
                curvature: -0.4,
            },
            engine_curve: vec![
                (1000.0, 220.0),
                (2000.0, 280.0),
                (3500.0, 340.0),
                (5000.0, 360.0),
                (6500.0, 320.0),
                (7300.0, 240.0),
            ],
            idle_rpm: 1000.0,
            redline_rpm: 7200.0,
            gears: vec![3.2, 2.2, 1.65, 1.3, 1.05, 0.85],
            reverse_gear: 3.2,
            final_drive: 3.4,
            drivetrain_efficiency: 0.85,
            brake_torque: 5_200.0,
            handbrake_lateral: 0.45,
            max_steer: 0.5,
            steer_fade_speed: 30.0,
            steer_rate: 4.0,
            drag: 0.42,
            downforce: 0.35,
            rolling_resistance: 0.012,
        }
    }
}

impl VehicleConfig {
    /// Engine torque in Nm at an engine speed, interpolated along the curve.
    pub fn engine_torque(&self, rpm: f32) -> f32 {
        let curve = &self.engine_curve;
        let Some(first) = curve.first() else {
            return 0.0;
        };
        if rpm <= first.0 {
            return first.1;
        }
        for pair in curve.windows(2) {
            if rpm <= pair[1].0 {
                let t = (rpm - pair[0].0) / (pair[1].0 - pair[0].0);
                return pair[0].1 + (pair[1].1 - pair[0].1) * t;
            }
        }
        curve.last().map_or(0.0, |p| p.1)
    }
}

/// What the driver asks for. Each value is clamped when used.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VehicleInput {
    /// 0 to 1.
    pub throttle: f32,
    /// 0 to 1. Also reverses the car once it is nearly stopped.
    pub brake: f32,
    /// -1 (left) to 1 (right).
    pub steer: f32,
    /// Locks the rear wheels.
    pub handbrake: bool,
}

/// What each wheel did on the last step.
#[derive(Clone, Copy, Debug, Default)]
pub struct WheelState {
    /// Spin in rad/s. Positive rolls forward.
    pub omega: f32,
    /// Total spin angle for drawing the wheel.
    pub spin_angle: f32,
    /// Steering angle in radians, positive to the right.
    pub steer_angle: f32,
    /// Suspension length now, metres.
    pub length: f32,
    /// Whether the ray hit the ground.
    pub grounded: bool,
    /// Load on the tyre in newtons.
    pub load: f32,
    /// Slip ratio of the last step.
    pub slip_ratio: f32,
    /// Slip angle of the last step in radians.
    pub slip_angle: f32,
}

/// A car. Put it on a dynamic body with a collider and the car's mass.
#[derive(Component, Clone, Debug)]
pub struct Vehicle {
    /// Tuning.
    pub config: VehicleConfig,
    /// Driver input for the next step.
    pub input: VehicleInput,
    /// Per-wheel results.
    pub wheels: Vec<WheelState>,
    /// Current gear, 0 is reverse, 1 is first.
    pub gear: usize,
    /// Engine speed in rpm.
    pub rpm: f32,
    /// Speed along the car's forward direction, m/s.
    pub forward_speed: f32,
    /// Sideways speed, m/s. Large values mean the car is drifting.
    pub side_speed: f32,
    /// Steps until the gearbox may shift again.
    shift_timer: u32,
}

impl Vehicle {
    /// A car with the given tuning.
    pub fn new(config: VehicleConfig) -> Self {
        let wheels = config
            .wheels
            .iter()
            .map(|_| WheelState {
                length: config.suspension_length,
                ..default()
            })
            .collect();
        Self {
            config,
            input: default(),
            wheels,
            gear: 1,
            rpm: 1000.0,
            forward_speed: 0.0,
            side_speed: 0.0,
            shift_timer: 0,
        }
    }

    /// Speed in km/h along the forward direction.
    pub fn kph(&self) -> f32 {
        self.forward_speed * 3.6
    }

    /// Number of wheels touching the ground.
    pub fn grounded_wheels(&self) -> usize {
        self.wheels.iter().filter(|w| w.grounded).count()
    }
}

impl Default for Vehicle {
    fn default() -> Self {
        Self::new(VehicleConfig::default())
    }
}

/// Multiplies tyre grip on this collider. Use values below 1 for grass, gravel or ice.
#[derive(Component, Clone, Copy, Debug)]
pub struct SurfaceGrip(pub f32);

/// Plays back driver input by fixed step number. The same script gives the same run.
#[derive(Component, Clone, Debug, Default)]
pub struct VehicleScript {
    /// `(first step, input)` pairs in order. An input holds until the next entry.
    pub keys: Vec<(u32, VehicleInput)>,
    /// Steps played so far.
    pub step: u32,
}

impl VehicleScript {
    /// The input that applies at a step.
    pub fn input_at(&self, step: u32) -> VehicleInput {
        self.keys
            .iter()
            .take_while(|(first, _)| *first <= step)
            .last()
            .map_or_else(VehicleInput::default, |(_, input)| *input)
    }
}

/// Draws a wheel from the car's wheel state. Put it on a child of the car.
#[derive(Component, Clone, Copy, Debug)]
pub struct WheelVisual {
    /// The car entity.
    pub vehicle: Entity,
    /// Index into [`Vehicle::wheels`].
    pub index: usize,
}

/// A camera that follows a car from behind and slides toward its direction of travel.
#[derive(Component, Clone, Debug)]
pub struct ChaseCamera {
    /// The car to follow.
    pub target: Entity,
    /// Metres behind the car.
    pub distance: f32,
    /// Metres above the car.
    pub height: f32,
    /// Metres ahead of the car to look at.
    pub look_ahead: f32,
    /// Higher follows faster. Per second.
    pub follow_rate: f32,
    heading: Vec3,
}

impl ChaseCamera {
    /// A camera behind a car.
    pub fn new(target: Entity) -> Self {
        Self {
            target,
            distance: 7.0,
            height: 2.6,
            look_ahead: 4.0,
            follow_rate: 3.5,
            heading: Vec3::NEG_Z,
        }
    }
}

/// Installs the car systems. Needs [`OcakPhysicsPlugin`].
pub struct VehiclePlugin;

impl Plugin for VehiclePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(FixedUpdate, (play_scripts, drive_vehicles).chain())
            .add_systems(PostUpdate, (update_wheel_visuals, chase_camera).chain().before(TransformSystems::Propagate));
    }
}

fn play_scripts(mut cars: Query<(&mut Vehicle, &mut VehicleScript)>) {
    for (mut car, mut script) in &mut cars {
        // An empty script leaves the input to the game (a player, for example).
        if script.keys.is_empty() {
            continue;
        }
        car.input = script.input_at(script.step);
        script.step += 1;
    }
}

fn approach(value: f32, target: f32, step: f32) -> f32 {
    let delta = target - value;
    if delta.abs() <= step {
        target
    } else {
        value + step * delta.signum()
    }
}

/// The largest force that stops a slip speed this step without reversing it.
fn stop_limit(slip_speed: f32, inverse_mass: f32, dt: f32) -> f32 {
    slip_speed.abs() / (dt * inverse_mass.max(1e-6))
}

#[allow(clippy::type_complexity)]
fn drive_vehicles(
    spatial: SpatialQuery,
    time: Res<Time>,
    grips: Query<&SurfaceGrip>,
    mut cars: Query<(Entity, &Position, &Rotation, &ComputedMass, Forces, &mut Vehicle)>,
) {
    let dt = time.delta_secs();
    if dt <= 0.0 {
        return;
    }
    for (entity, position, rotation, mass, mut forces, mut car) in &mut cars {
        let filter = SpatialQueryFilter::from_excluded_entities([entity]);
        let car = &mut *car;
        let cfg = &car.config;
        let rot = rotation.0;
        let up = rot * Vec3::Y;
        let down = Dir3::new(-up).unwrap_or(Dir3::NEG_Y);
        let radius = cfg.wheel_radius;
        let wheel_count = cfg.wheels.len();
        let body_velocity = forces.linear_velocity();
        let forward = rot * Vec3::NEG_Z;
        car.forward_speed = body_velocity.dot(forward);
        car.side_speed = body_velocity.dot(rot * Vec3::X);
        let input = VehicleInput {
            throttle: car.input.throttle.clamp(0.0, 1.0),
            brake: car.input.brake.clamp(0.0, 1.0),
            steer: car.input.steer.clamp(-1.0, 1.0),
            handbrake: car.input.handbrake,
        };

        // Pass 1: ray casts and spring forces.
        let mut hits = Vec::with_capacity(wheel_count);
        let mut spring = vec![0.0_f32; wheel_count];
        let mut compression = vec![0.0_f32; wheel_count];
        for (i, wheel) in cfg.wheels.iter().enumerate() {
            let origin = position.0 + rot * wheel.mount;
            let hit = spatial.cast_ray(
                origin,
                down,
                cfg.suspension_length + radius,
                true,
                &filter,
            );
            if let Some(hit) = hit {
                let length = (hit.distance - radius).clamp(0.0, cfg.suspension_length);
                let squeeze = cfg.suspension_length - length;
                compression[i] = squeeze;
                let hub = origin + *down * length;
                let squeeze_speed = -forces.velocity_at_point(hub).dot(up);
                let damper = if squeeze_speed > 0.0 {
                    cfg.damper_bump
                } else {
                    cfg.damper_rebound
                };
                // Stiff bump stop over the last 4 cm of travel.
                let stop = (0.04 - length).max(0.0) * cfg.spring * 12.0;
                spring[i] = (cfg.spring * squeeze + damper * squeeze_speed + stop).max(0.0);
                hits.push(Some((hit, length, hub)));
            } else {
                hits.push(None);
            }
            car.wheels[i].grounded = hit.is_some();
            car.wheels[i].length = hits[i].as_ref().map_or(cfg.suspension_length, |h| h.1);
        }
        // Anti-roll bar: pairs of wheels with the same z.
        for i in 0..wheel_count {
            for j in (i + 1)..wheel_count {
                let (a, b) = (&cfg.wheels[i], &cfg.wheels[j]);
                if (a.mount.z - b.mount.z).abs() < 0.01 && a.mount.x < b.mount.x {
                    let transfer = (compression[i] - compression[j]) * cfg.anti_roll;
                    if hits[i].is_some() {
                        spring[i] += transfer;
                    }
                    if hits[j].is_some() {
                        spring[j] -= transfer;
                    }
                    spring[i] = spring[i].max(0.0);
                    spring[j] = spring[j].max(0.0);
                }
            }
        }

        // Gearbox and engine.
        let driven: Vec<usize> = (0..wheel_count).filter(|&i| cfg.wheels[i].drive).collect();
        let driven_omega = if driven.is_empty() {
            0.0
        } else {
            driven.iter().map(|&i| car.wheels[i].omega).sum::<f32>() / driven.len() as f32
        };
        let reversing = car.gear == 0;
        let want_reverse = input.brake > 0.1 && input.throttle < 0.05 && car.forward_speed < 0.8;
        let want_forward = input.throttle > 0.05 && car.forward_speed > -0.8;
        if car.shift_timer > 0 {
            car.shift_timer -= 1;
        }
        if want_reverse && !reversing {
            car.gear = 0;
            car.shift_timer = 20;
        } else if reversing && want_forward {
            car.gear = 1;
            car.shift_timer = 20;
        }
        let ratio = if car.gear == 0 {
            cfg.reverse_gear
        } else {
            cfg.gears[(car.gear - 1).min(cfg.gears.len() - 1)]
        } * cfg.final_drive;
        car.rpm = (driven_omega.abs() * ratio * 60.0 / core::f32::consts::TAU)
            .clamp(cfg.idle_rpm, cfg.redline_rpm + 400.0);
        if car.gear > 0 && car.shift_timer == 0 {
            if car.rpm > cfg.redline_rpm * 0.88 && car.gear < cfg.gears.len() {
                car.gear += 1;
                car.shift_timer = 18;
            } else if car.rpm < cfg.redline_rpm * 0.42 && car.gear > 1 {
                car.gear -= 1;
                car.shift_timer = 18;
            }
        }
        let pedal = if car.gear == 0 { input.brake } else { input.throttle };
        let cut = car.rpm > cfg.redline_rpm;
        let engine_torque = if cut || car.shift_timer > 8 {
            0.0
        } else {
            cfg.engine_torque(car.rpm) * pedal
        };
        let drive_each = if driven.is_empty() {
            0.0
        } else {
            engine_torque * ratio * cfg.drivetrain_efficiency / driven.len() as f32
                * if car.gear == 0 { -1.0 } else { 1.0 }
        };

        // Steering.
        let speed = car.forward_speed.abs();
        let lock = cfg.max_steer / (1.0 + 4.0 * (speed / cfg.steer_fade_speed).powi(2));
        let steer_target = input.steer * lock;

        // Pass 2: tyre forces and wheel spin.
        let quarter_mass = mass.value() / wheel_count as f32;
        let inverse_mass = 1.0 / quarter_mass;
        for (i, wheel) in cfg.wheels.iter().enumerate() {
            let state = &mut car.wheels[i];
            let inertia = cfg.wheel_inertia
                + if wheel.drive {
                    cfg.engine_inertia * ratio * ratio / driven.len().max(1) as f32
                } else {
                    0.0
                };
            if wheel.steer {
                state.steer_angle = approach(state.steer_angle, steer_target, cfg.steer_rate * dt);
            }
            let Some((hit, length, hub)) = hits[i] else {
                // In the air the wheel spins freely and slows down a little.
                let mut omega = state.omega + drive_each * dt / inertia * if wheel.drive { 1.0 } else { 0.0 };
                if input.brake > 0.0 || (input.handbrake && wheel.rear) {
                    omega = approach(omega, 0.0, cfg.brake_torque * 0.25 / inertia * dt);
                }
                state.omega = omega;
                state.spin_angle += omega * dt;
                state.load = 0.0;
                state.slip_ratio = 0.0;
                state.slip_angle = 0.0;
                continue;
            };
            let normal = hit.normal;
            let load = spring[i];
            state.load = load;
            let grip = grips.get(hit.entity).map_or(1.0, |g| g.0);
            let steer_rot = Quat::from_rotation_y(-state.steer_angle);
            let wheel_forward = rot * steer_rot * Vec3::NEG_Z;
            let heading = (wheel_forward - normal * wheel_forward.dot(normal)).normalize_or_zero();
            let side = heading.cross(normal);
            let velocity = forces.velocity_at_point(hub);
            let v_long = velocity.dot(heading);
            let v_side = velocity.dot(side);

            let locked = input.handbrake && wheel.rear;
            let slip_speed = state.omega * radius - v_long;
            let slip_ratio = slip_speed / v_long.abs().max(1.5);
            let slip_angle = (v_side / v_long.abs().max(1.5)).atan();
            state.slip_ratio = slip_ratio;
            state.slip_angle = slip_angle;

            let mut fx = cfg.longitudinal.force(slip_ratio) * load * grip;
            let side_grip = if locked { cfg.handbrake_lateral } else { 1.0 };
            let mut fy = -cfg.lateral.force(slip_angle) * load * grip * side_grip;
            // Friction circle: the tyre cannot push harder than its grip in any direction.
            let limit = cfg.lateral.peak.max(cfg.longitudinal.peak) * load * grip;
            let total = (fx * fx + fy * fy).sqrt();
            if total > limit && total > 0.0 {
                let scale = limit / total;
                fx *= scale;
                fy *= scale;
            }
            // Never push harder than needed to stop the slip within one step.
            let wheel_inverse = radius * radius / inertia + inverse_mass;
            let fx_cap = stop_limit(slip_speed, wheel_inverse, dt) * 0.9;
            let fy_cap = stop_limit(v_side, inverse_mass, dt) * 0.9;
            fx = fx.clamp(-fx_cap, fx_cap);
            fy = fy.clamp(-fy_cap, fy_cap);
            // Rolling resistance.
            fx -= v_long.clamp(-1.0, 1.0) * cfg.rolling_resistance * load;

            let spring_force = normal * load;
            let tyre_force = heading * fx + side * fy;
            forces.apply_force_at_point(spring_force + tyre_force, hub);

            // Wheel spin: engine, tyre reaction and brakes.
            let drive = if wheel.drive { drive_each } else { 0.0 };
            let mut omega = state.omega + (drive - fx * radius) / inertia * dt;
            let brake_share = if wheel.rear { 0.4 } else { 0.6 } / (wheel_count as f32 / 2.0);
            let brake = input.brake * cfg.brake_torque * brake_share
                * if car.gear == 0 && want_reverse { 0.0 } else { 1.0 };
            omega = approach(omega, 0.0, brake / inertia * dt);
            if locked {
                omega = 0.0;
            }
            state.omega = omega;
            state.spin_angle += omega * dt;
            let _ = length;
        }

        // Air drag and downforce, along the velocity.
        let speed_sq = body_velocity.length_squared();
        if speed_sq > 0.01 {
            let direction = body_velocity / speed_sq.sqrt();
            forces.apply_force(-direction * cfg.drag * speed_sq - up * cfg.downforce * speed_sq);
        }
    }
}

fn update_wheel_visuals(
    cars: Query<&Vehicle>,
    mut wheels: Query<(&WheelVisual, &mut Transform)>,
) {
    for (visual, mut transform) in &mut wheels {
        let Ok(car) = cars.get(visual.vehicle) else {
            continue;
        };
        let (Some(state), Some(config)) = (
            car.wheels.get(visual.index),
            car.config.wheels.get(visual.index),
        ) else {
            continue;
        };
        transform.translation = config.mount - Vec3::Y * state.length;
        transform.rotation =
            Quat::from_rotation_y(-state.steer_angle) * Quat::from_rotation_x(-state.spin_angle);
    }
}

fn chase_camera(
    time: Res<Time>,
    cars: Query<(&Transform, &Vehicle), Without<ChaseCamera>>,
    velocities: Query<&LinearVelocity>,
    mut cameras: Query<(&mut ChaseCamera, &mut Transform)>,
) {
    let dt = time.delta_secs();
    for (mut chase, mut transform) in &mut cameras {
        let Ok((car, _)) = cars.get(chase.target) else {
            continue;
        };
        let mut facing = car.rotation * Vec3::NEG_Z;
        facing.y = 0.0;
        let facing = facing.normalize_or(Vec3::NEG_Z);
        // Drift: blend toward the real direction of travel once the car is moving fast.
        let mut travel = velocities.get(chase.target).map_or(Vec3::ZERO, |v| v.0);
        travel.y = 0.0;
        let heading = if travel.length() > 6.0 && travel.normalize().dot(facing) > 0.0 {
            facing.lerp(travel.normalize(), 0.5).normalize_or(facing)
        } else {
            facing
        };
        let blend = 1.0 - (-chase.follow_rate * dt).exp();
        chase.heading = chase.heading.lerp(heading, blend).normalize_or(heading);
        let goal = car.translation - chase.heading * chase.distance + Vec3::Y * chase.height;
        transform.translation = if dt > 0.0 {
            transform.translation.lerp(goal, 1.0 - (-8.0 * dt).exp())
        } else {
            goal
        };
        let look = car.translation + chase.heading * chase.look_ahead + Vec3::Y * 0.8;
        transform.look_at(look, Vec3::Y);
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use bevy::{time::TimeUpdateStrategy, transform::TransformPlugin};
    use core::time::Duration;

    fn world() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            bevy::asset::AssetPlugin::default(),
            bevy::mesh::MeshPlugin,
            OcakPhysicsPlugin,
            VehiclePlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )));
        app.finish();
        app.cleanup();
        app.world_mut().spawn((
            RigidBody::Static,
            Collider::cuboid(400., 1., 400.),
            Transform::from_xyz(0., -0.5, 0.),
        ));
        app
    }

    fn spawn_car(app: &mut App, script: VehicleScript) -> Entity {
        app.world_mut()
            .spawn((
                RigidBody::Dynamic,
                Collider::cuboid(1.8, 0.5, 4.2),
                Mass(1250.0),
                CenterOfMass(Vec3::new(0.0, -0.25, 0.1)),
                SleepingDisabled,
                Vehicle::default(),
                script,
                Transform::from_xyz(0., 0.8, 0.),
            ))
            .id()
    }

    fn run(app: &mut App, steps: u32) {
        for _ in 0..steps {
            app.update();
        }
    }

    fn pose(app: &App, car: Entity) -> (Vec3, Quat, Vec3) {
        let w = app.world();
        (
            w.get::<Position>(car).unwrap().0,
            w.get::<Rotation>(car).unwrap().0,
            w.get::<LinearVelocity>(car).unwrap().0,
        )
    }

    #[test]
    fn car_settles_at_rest_height_and_stays_put() {
        let mut app = world();
        let car = spawn_car(&mut app, default());
        run(&mut app, 240);
        let (p, _, v) = pose(&app, car);
        std::println!("settled {p:?} speed {v:?}");
        // Mount is 0.05 m below the origin, wheel radius 0.34, spring sag about 0.09 m.
        assert!(p.y > 0.55 && p.y < 0.75, "ride height {}", p.y);
        assert!(p.x.abs() < 0.05 && p.z.abs() < 0.2, "car crept to {p:?}");
        assert!(v.length() < 0.1, "still moving at {v:?}");
        let vehicle = app.world().get::<Vehicle>(car).unwrap();
        assert_eq!(vehicle.grounded_wheels(), 4);
    }

    #[test]
    fn throttle_accelerates_and_handbrake_drifts() {
        let mut app = world();
        let go = VehicleInput {
            throttle: 1.0,
            ..default()
        };
        let drift = VehicleInput {
            throttle: 1.0,
            steer: 0.8,
            handbrake: true,
            ..default()
        };
        let car = spawn_car(
            &mut app,
            VehicleScript {
                keys: vec![(0, go), (420, drift)],
                step: 0,
            },
        );
        run(&mut app, 400);
        let speed = pose(&app, car).2.length();
        let gear = app.world().get::<Vehicle>(car).unwrap().gear;
        std::println!("speed after 6.7 s: {:.1} m/s ({:.0} km/h) gear {gear}", speed, speed * 3.6);
        assert!(speed > 28.0 && speed < 75.0, "speed {speed}");
        assert!(gear >= 3, "gear {gear}");
        run(&mut app, 90);
        let vehicle = app.world().get::<Vehicle>(car).unwrap();
        std::println!(
            "after handbrake: side {:.1} forward {:.1}",
            vehicle.side_speed, vehicle.forward_speed
        );
        assert!(vehicle.side_speed.abs() > 3.0, "no drift: {}", vehicle.side_speed);
    }

    #[test]
    fn scripted_run_repeats_exactly() {
        let run_once = || {
            let mut app = world();
            let keys = vec![
                (
                    0,
                    VehicleInput {
                        throttle: 1.0,
                        ..default()
                    },
                ),
                (
                    150,
                    VehicleInput {
                        throttle: 0.6,
                        steer: 0.5,
                        ..default()
                    },
                ),
                (
                    260,
                    VehicleInput {
                        throttle: 1.0,
                        steer: -0.4,
                        handbrake: true,
                        ..default()
                    },
                ),
                (
                    330,
                    VehicleInput {
                        brake: 1.0,
                        ..default()
                    },
                ),
            ];
            let car = spawn_car(&mut app, VehicleScript { keys, step: 0 });
            run(&mut app, 480);
            let (p, r, v) = pose(&app, car);
            (p.to_array().map(f32::to_bits), r.to_array().map(f32::to_bits), v.to_array().map(f32::to_bits))
        };
        let first = run_once();
        let second = run_once();
        assert_eq!(first, second);
    }
}
