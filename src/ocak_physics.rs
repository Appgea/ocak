//! Physics runs in metres at 60 fixed steps per second.
//! Add [`OcakPhysicsPlugin`] after the engine plugins. Spawn a [`RigidBody`]
//! and a [`Collider`] on the same entity. Render transforms are interpolated.
//! Read [`Position`] and [`Rotation`] when comparing simulation states.

pub use avian3d::prelude::*;
use avian3d::interpolation::PhysicsInterpolationPlugin;
use crate::prelude::{App, Fixed, Plugin, PluginGroup, Time};

/// The playground uses this seed for repeatable starting positions.
pub const PLAYGROUND_SEED: u32 = 0x0ca4;

/// Installs the fixed-step simulation, spatial queries and render interpolation.
pub struct OcakPhysicsPlugin;

impl Plugin for OcakPhysicsPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Time::<Fixed>::from_hz(60.0))
            .add_plugins(PhysicsPlugins::default().set(PhysicsInterpolationPlugin::interpolate_all()));
    }
}
