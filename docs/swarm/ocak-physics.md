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
cargo test --release --lib --no-default-features --features ocak,ocak_physics,png ocak_physics::tests
cargo test --release -p ocak_game --lib --features ocak_physics
cargo test --release -p ocak_game --lib
```

The scripted run warms up for 30 fixed steps, measures 120 frames, then holds simulation time still while capturing both views at step 150. The GPU median comes from the hardware frame timer when available. The frame average includes physics and the wait for GPU completion.

## Use it in a game

Enable the engine's `ocak_physics` feature and add `OcakPhysicsPlugin` after the engine plugins. Import physics types from `bevy::ocak_physics` (or `ocak::ocak_physics` if you renamed the dependency). Spawn a `RigidBody`, `Collider` and `Transform` on each object. Sleeping and render interpolation are enabled by the plugin.

Use `Collider::convex_hull_from_mesh` for moving props and `Collider::trimesh_from_mesh` for detailed static geometry. Both return an option. Handle unsuitable mesh data when importing assets. Use `SpatialQuery::cast_ray` and `cast_shape` for immediate queries. Attach `CollisionEventsEnabled` to a collider to receive `CollisionStart` and `CollisionEnd`. The playground connects bodies with `SphericalJoint`. The joint test uses `DistanceJoint::with_limits`.

For the game kit, enable the feature on **ocak_game**. Its plugin installs physics and its existing controller sweeps a capsule against physics colliders. Level geometry in the kit's collision world still participates. The player transform is at the feet. Give moving platforms a physics body, a collider and a velocity.

Cargo reads registry patches from the consuming workspace root. In a separate product, copy the Bevy subcrate entries from this checkout's `[patch.crates-io]` table into that root, pointing them at the same Ocak checkout (or the same Git revision as the engine). The registry Bevy facade used by Avian then reexports the same ECS, math and mesh types as Ocak. Check `cargo tree -d` for duplicate Bevy subcrates.

## Replay limits

The pile uses seed 0x0ca4. Initial transforms and entity creation order are fixed. The same-build replay test compares every translation and rotation for 120 updates and checks the final resting height. Queries and gameplay inputs must be submitted in the same order on the same simulation ticks. Avian's enhanced determinism feature is enabled. Cross-machine lockstep, bit-identical GPU pixels and replay across solver or compiler upgrades have not been verified.

## Measurements and views

On the RTX 4080 at 960�540, the full workshop ran under the 16.67 ms budget in three of four release runs. Each run measured 120 frames with the stack, dominoes, pendulum, ragdoll and car active in the same scene.

| Run | Average frame (ms) | Median GPU frame (ms) |
| --- | ---: | ---: |
| First, with capture after timing | 53.969 | 4.438 |
| Repeat 1 | 9.081 | 1.415 |
| Repeat 2 | 9.759 | 1.424 |
| Repeat 3 | 13.598 | 1.447 |

The shared PC showed substantial variation. These are averages over the first part of the simulation. Sustained 60 fps and worst-case frame times remain unverified.

![Domino run, jointed ball, ragdoll at the foot of the stairs and suspension car on the ramp](shots/ocak-physics/workshop.png)

![Ten layers of 100 dynamic blocks at simulation step 150](shots/ocak-physics/pile.png)

Both captures are 960�540. The committed PNGs use 256 colors to keep them small. A second capture differed from the committed images by less than 1.2 intensity levels per channel on average (0�255 scale).

## Verification

Three release engine tests passed. The falling body replay matched at all 120 updates, the ray hit the nearest surface and the hanging weight stayed within 2 cm of its joint limit. All 100 game-kit tests passed with physics enabled, including the moving platform and box push. With physics disabled, all 98 existing game-kit tests passed.

The best next step is a longer run on an idle machine that records 99th-percentile frame time and physics step time separately. That would show whether active contact solving or another part of the frame accounts for the slowest frames.
