use super::{CharacterState, ControllerConfig, SKIN};
use bevy::{ocak_physics::*, prelude::*};

pub(super) fn resolve(
    entity: Entity,
    cfg: &ControllerConfig,
    previous: &CharacterState,
    state: &mut CharacterState,
    dt: f32,
    spatial: &SpatialQuery,
    bodies: &mut Query<(&RigidBody, &mut LinearVelocity)>,
) {
    let shape = Collider::capsule(cfg.radius, (cfg.height - 2.0 * cfg.radius).max(0.0));
    let center = Vec3::Y * (cfg.height * 0.5);
    let filter = SpatialQueryFilter::from_excluded_entities([entity]);
    let ground = |feet: Vec3, distance| {
        spatial
            .cast_shape(
                &shape,
                feet + center + Vec3::Y * SKIN,
                Quat::IDENTITY,
                Dir3::NEG_Y,
                &ShapeCastConfig::from_max_distance(distance),
                &filter,
            )
            .filter(|hit| hit.normal1.y >= cfg.min_ground_normal_y())
    };
    if previous.grounded
        && let Some(hit) = ground(previous.feet, 0.04)
        && let Ok((_, velocity)) = bodies.get(hit.entity)
    {
        state.feet += velocity.0 * dt;
    }
    let delta = state.feet - previous.feet;
    let mut remaining = delta;
    let mut feet = previous.feet;
    for _ in 0..3 {
        let Ok(direction) = Dir3::new(remaining) else {
            break;
        };
        let Some(hit) = spatial.cast_shape(
            &shape,
            feet + center,
            Quat::IDENTITY,
            direction,
            &ShapeCastConfig::from_max_distance(remaining.length()),
            &filter,
        ) else {
            feet += remaining;
            break;
        };
        let travel = direction * (hit.distance - SKIN).max(0.0);
        feet += travel;
        remaining -= travel;
        let inward = remaining.dot(hit.normal1).min(0.0);
        if let Ok((body, mut velocity)) = bodies.get_mut(hit.entity)
            && *body == RigidBody::Dynamic
            && dt > 0.0
        {
            let closing = (delta / dt - velocity.0).dot(-hit.normal1).max(0.0);
            velocity.0 -= hit.normal1 * closing;
        }
        if inward >= -f32::EPSILON {
            break;
        }
        remaining -= hit.normal1 * inward;
    }
    state.feet = feet;
    if state.velocity.y <= 0.0
        && let Some(hit) = ground(state.feet, 0.04)
    {
        state.feet.y -= hit.distance - 2.0 * SKIN;
        state.just_landed = !previous.grounded;
        state.grounded = true;
        state.ground_normal = hit.normal1;
        state.velocity.y = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        actions::{Action, ActionState},
        collision::CollisionWorld,
        controller::drive_characters,
        PlayerBundle,
    };
    use bevy::time::TimeUpdateStrategy;
    use std::time::Duration;

    fn simulation() -> (App, Entity) {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            TransformPlugin,
            bevy::asset::AssetPlugin::default(),
            bevy::mesh::MeshPlugin,
            OcakPhysicsPlugin,
        ))
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(
            1.0 / 60.0,
        )))
        .init_resource::<ActionState>()
        .init_resource::<CollisionWorld>()
        .add_systems(Update, drive_characters);
        app.finish();
        app.cleanup();
        let player = app.world_mut().spawn(PlayerBundle::default()).id();
        (app, player)
    }

    #[test]
    fn moving_platform_carries_an_idle_player() {
        let (mut app, player) = simulation();
        let platform = app
            .world_mut()
            .spawn((
                RigidBody::Kinematic,
                Collider::cuboid(8., 1., 4.),
                Transform::from_xyz(0., -0.5, 0.),
                LinearVelocity(Vec3::X),
            ))
            .id();
        for _ in 0..121 {
            app.update();
        }
        let state = app.world().get::<CharacterState>(player).unwrap();
        let x = app.world().get::<Position>(platform).unwrap().0.x;
        assert!(x > 1.8 && state.grounded && state.feet.y.abs() < 0.03);
        assert!(
            (state.feet.x - x).abs() < 0.08,
            "player {} platform {x}",
            state.feet.x
        );
    }

    #[test]
    fn walking_pushes_a_dynamic_box() {
        let (mut app, player) = simulation();
        app.world_mut().spawn((
            RigidBody::Static,
            Collider::cuboid(40., 1., 10.),
            Transform::from_xyz(0., -0.5, 0.),
        ));
        let body = app
            .world_mut()
            .spawn((
                RigidBody::Dynamic,
                Collider::cuboid(1., 1., 1.),
                Transform::from_xyz(2., 0.5, 0.),
            ))
            .id();
        app.world_mut()
            .resource_mut::<ActionState>()
            .set(Action::MoveRight, 1.);
        for _ in 0..120 {
            app.update();
        }
        let x = app.world().get::<Position>(body).unwrap().0.x;
        let feet = app.world().get::<CharacterState>(player).unwrap().feet;
        assert!(
            x > 3.0 && feet.x > 1.5 && feet.x < x,
            "player {} box {x}",
            feet.x
        );
    }
}
