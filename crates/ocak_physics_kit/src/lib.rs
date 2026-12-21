//! Ocak physics kit: the parts of a physics-heavy game that need more than a rigid body.
//!
//! - [`vehicle`]: a raycast-suspension car with spring and damper, anti-roll bar, tyre friction
//!   curves, an engine torque curve, an automatic gearbox, a handbrake, a chase camera and a
//!   scripted input replay that repeats exactly.
//! - [`fracture`]: Voronoi-fractured walls and pillars made once at load time. Fast heavy bodies
//!   free the pieces they hit. Pieces that lose their path to the ground fall. Loose pieces
//!   sleep and a budget removes the oldest.
//! - [`ragdoll`]: capsule bones joined with limited joints on a skinned character, with a blend
//!   from the playing animation.
//! - [`PhysicsTimingsPlugin`]: how long each part of the physics step took, for benchmarks.
//!
//! Add the engine's `OcakPhysicsPlugin` first, then the plugin of each part you use.
//! See `examples/games/ocak_physics_showcase.rs`.

pub mod fracture;
pub mod ragdoll;
pub mod vehicle;

pub use bevy::ocak_physics::*;

use bevy::prelude::*;
use std::time::Instant;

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
    start: Option<Instant>,
    mark: Option<Instant>,
}

/// Fills [`PhysicsTimings`] on every physics step. Add it after `OcakPhysicsPlugin`.
pub struct PhysicsTimingsPlugin;

impl Plugin for PhysicsTimingsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PhysicsTimings>().add_systems(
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

fn lap(timings: &mut PhysicsTimings) -> f32 {
    let now = Instant::now();
    let previous = timings.mark.replace(now).unwrap_or(now);
    (now - previous).as_secs_f32() * 1000.0
}

fn mark_start(mut timings: ResMut<PhysicsTimings>) {
    let now = Instant::now();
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
