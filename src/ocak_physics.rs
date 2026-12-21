//! Physics runs in metres at 60 fixed steps per second.
//! Add [`OcakPhysicsPlugin`] after the engine plugins. Spawn a [`RigidBody`]
//! and a [`Collider`] on the same entity. Render transforms are interpolated.
//! Read [`Position`] and [`Rotation`] when comparing simulation states.

use crate::prelude::{App, Fixed, IntoScheduleConfigs, Plugin, PluginGroup, ResMut, Resource, Time};
pub use avian3d::prelude::*;

extern crate alloc;
extern crate std;

pub mod fracture;
#[cfg(feature = "bevy_animation")]
pub mod ragdoll;
pub mod vehicle;

/// The playground uses this seed for repeatable starting positions.
pub const PLAYGROUND_SEED: u32 = 0x0ca4;

/// Installs the fixed-step simulation, spatial queries and render interpolation.
pub struct OcakPhysicsPlugin;

impl Plugin for OcakPhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Time::<Fixed>::from_hz(60.0))
            .add_plugins(
                PhysicsPlugins::default().set(PhysicsInterpolationPlugin::interpolate_all()),
            )
            .init_resource::<PhysicsTimings>()
            .add_systems(
                PhysicsSchedule,
                (
                    mark_start.in_set(PhysicsStepSystems::First),
                    mark_broad_phase
                        .after(PhysicsStepSystems::BroadPhase)
                        .before(PhysicsStepSystems::NarrowPhase),
                    mark_narrow_phase
                        .after(PhysicsStepSystems::NarrowPhase)
                        .before(PhysicsStepSystems::Solver),
                    mark_solver
                        .after(PhysicsStepSystems::Solver)
                        .before(PhysicsStepSystems::Sleeping),
                    mark_end.in_set(PhysicsStepSystems::Last),
                ),
            );
    }
}

/// How long each part of the last physics step took, in milliseconds.
/// Read it from a benchmark to see where a slow frame went.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct PhysicsTimings {
    /// Start of the step to the end of the broad phase.
    pub broad_phase: f32,
    /// Contact generation.
    pub narrow_phase: f32,
    /// Contact and joint solving.
    pub solver: f32,
    /// Sleeping, finalising and writing back.
    pub finish: f32,
    /// The whole step.
    pub total: f32,
    /// Steps run so far.
    pub steps: u64,
    start: Option<std::time::Instant>,
    mark: Option<std::time::Instant>,
}

fn lap(timings: &mut PhysicsTimings) -> f32 {
    let now = std::time::Instant::now();
    let previous = timings.mark.replace(now).unwrap_or(now);
    (now - previous).as_secs_f32() * 1000.0
}

fn mark_start(mut timings: ResMut<PhysicsTimings>) {
    let now = std::time::Instant::now();
    timings.start = Some(now);
    timings.mark = Some(now);
    timings.steps += 1;
}

fn mark_broad_phase(mut timings: ResMut<PhysicsTimings>) {
    timings.broad_phase = lap(&mut timings);
}

fn mark_narrow_phase(mut timings: ResMut<PhysicsTimings>) {
    timings.narrow_phase = lap(&mut timings);
}

fn mark_solver(mut timings: ResMut<PhysicsTimings>) {
    timings.solver = lap(&mut timings);
}

fn mark_end(mut timings: ResMut<PhysicsTimings>) {
    timings.finish = lap(&mut timings);
    timings.total = timings
        .start
        .map_or(0.0, |s| s.elapsed().as_secs_f32() * 1000.0);
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;
    use crate::{ecs::system::RunSystemOnce, prelude::*, time::TimeUpdateStrategy};
    use core::time::Duration;

    fn simulation() -> App {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            crate::asset::AssetPlugin::default(),
            crate::mesh::MeshPlugin,
            OcakPhysicsPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )));
        app.finish();
        app.cleanup();
        app
    }

    #[test]
    fn falling_body_replays_the_same_transforms() {
        let replay = || {
            let mut app = simulation();
            app.world_mut().spawn((
                RigidBody::Static,
                Collider::cuboid(8., 1., 8.),
                Transform::from_xyz(0., -0.5, 0.),
            ));
            let body = app
                .world_mut()
                .spawn((
                    RigidBody::Dynamic,
                    Collider::cuboid(1., 1., 1.),
                    Transform::from_xyz(0., 3., 0.),
                ))
                .id();
            let mut poses = std::vec::Vec::new();
            for _ in 0..120 {
                app.update();
                let transform = app.world().get::<Transform>(body).unwrap();
                poses.push((transform.translation, transform.rotation));
            }
            assert!((poses.last().unwrap().0.y - 0.5).abs() < 0.03);
            poses
        };
        assert_eq!(replay(), replay());
    }

    #[test]
    fn ray_hits_the_nearest_surface() {
        let mut app = simulation();
        let body = app
            .world_mut()
            .spawn((
                RigidBody::Static,
                Collider::cuboid(2., 2., 2.),
                Transform::default(),
            ))
            .id();
        for _ in 0..3 {
            app.update();
        }
        let hit = app
            .world_mut()
            .run_system_once(|query: SpatialQuery| {
                query.cast_ray(
                    Vec3::Y * 4.,
                    Dir3::NEG_Y,
                    8.,
                    true,
                    &SpatialQueryFilter::default(),
                )
            })
            .unwrap()
            .unwrap();
        assert_eq!(hit.entity, body);
        assert!((hit.distance - 3.).abs() < 0.001);
    }

    #[test]
    fn hanging_weight_stops_at_distance_limit() {
        let mut app = simulation();
        let anchor = app
            .world_mut()
            .spawn((RigidBody::Static, Transform::default()))
            .id();
        let weight = app
            .world_mut()
            .spawn((
                RigidBody::Dynamic,
                Collider::sphere(0.1),
                Transform::from_xyz(0., -0.5, 0.),
            ))
            .id();
        app.world_mut()
            .spawn(DistanceJoint::new(anchor, weight).with_limits(0.3, 1.2));
        for _ in 0..120 {
            app.update();
        }
        let distance = app.world().get::<Position>(weight).unwrap().0.length();
        assert!((distance - 1.2).abs() < 0.02, "distance {distance}");
    }
}
