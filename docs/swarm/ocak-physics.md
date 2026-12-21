# Ocak physics playground

Ocak games can opt into Avian rigid bodies and a 60 Hz simulation. The playground puts 1,000 loose blocks, dominoes, a jointed pendulum, a six-piece ragdoll and a four-ray suspension car in one scene.

Decided: use Avian 0.8.0. Its published manifest targets Bevy 0.20. Both engines use the workspace ECS. The two camera views use the realism branch's raster daylight preset.

## Run it

From this checkout in PowerShell:

```powershell
$env:CARGO_BUILD_JOBS = '6'
$env:RUSTC_WRAPPER = 'sccache'
cargo run --release --no-default-features --features ocak,ocak_physics,png --example ocak_physics_playground
cargo run --release --no-default-features --features ocak,ocak_physics,png --example ocak_physics_playground -- --bench --shoot docs/swarm/shots/ocak-physics
cargo test --lib --no-default-features --features ocak_physics ocak_physics::tests
cargo test -p ocak_game --lib --features ocak_physics controller::physics_contact::tests
```

The scripted run warms up for 30 fixed steps, measures 120 frames, then holds simulation time still while capturing both views at step 150. The GPU median comes from the hardware frame timer when available. The frame average includes physics and the wait for GPU completion.

## Use it in a game

Enable the engine's `ocak_physics` feature and add `OcakPhysicsPlugin` after the engine plugins. Import physics types from `bevy::ocak_physics` (or `ocak::ocak_physics` if you renamed the dependency). Spawn a `RigidBody`, `Collider` and `Transform` on each object. Sleeping and render interpolation are enabled by the plugin.

Use `Collider::convex_hull_from_mesh` for moving props and `Collider::trimesh_from_mesh` for detailed static geometry. Both return an option. Handle unsuitable mesh data when importing assets. Use `SpatialQuery::cast_ray` and `cast_shape` for immediate queries. Attach `CollisionEventsEnabled` to a collider to receive `CollisionStart` and `CollisionEnd`. The playground connects bodies with `SphericalJoint`. The joint test uses `DistanceJoint::with_limits`.

For the game kit, enable the feature on **ocak_game**. Its plugin installs physics and its existing controller sweeps a capsule against physics colliders. Level geometry in the kit's collision world still participates. The player transform is at the feet. Give moving platforms a physics body, a collider and a velocity.

Cargo reads registry patches from the consuming workspace root. In a separate product, copy the Bevy subcrate entries from this checkout's `[patch.crates-io]` table into that root, pointing them at the same Ocak checkout (or the same Git revision as the engine). The registry Bevy facade used by Avian then reexports the same ECS, math and mesh types as Ocak. Check `cargo tree -d` for duplicate Bevy subcrates.

## Replay limits

The pile uses seed 0x0ca4. Initial transforms and entity creation order are fixed. The same-build replay test compares every translation and rotation for 120 updates and checks the final resting height. Queries and gameplay inputs must be submitted in the same order on the same simulation ticks. Avian's enhanced determinism feature is enabled. Cross-machine lockstep, bit-identical GPU pixels and replay across solver or compiler upgrades have not been verified.
