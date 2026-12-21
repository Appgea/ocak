# ocak-physics2: a drivable car, a breaking wall and a ragdoll

**Outcome:** you can now drive a raycast-suspension car through a slalom, off a ramp and through a pre-fractured brick wall. A wrecking ball breaks another wall. A walking character is knocked into a ragdoll by a thrown ball. All three run, are checked by tests or repeat runs, and have pictures.

Branch: `swarm/ocak-physics2` (on top of `swarm/ocak-physics`).

## What a stranger can do now

- Drive a car (WASD or arrows, Space = handbrake). First key press takes the car from the scripted run.
- Watch a scripted run that ends the same way every time (same final position, bit for bit).
- See a 14 m brick wall (320 Voronoi pieces) break when the car hits it.
- See a 1.8 t wrecking ball on a rope break a 252 piece wall and a pillar.
- See CesiumMan walk, get hit, go limp (13 jointed bones with limits) and lie down.
- Reuse the code: `crates/ocak_physics_kit` has `vehicle`, `fracture` and `ragdoll` modules, each with a plugin.

## How to see it

Build once (run from the repo root):

```
cargo build --release -p ocak_physics_kit --example ocak_physics_showcase --example ocak_physics_playground
```

Run (from the repo root; `BEVY_ASSET_ROOT=.` lets the ragdoll find its model):

```
BEVY_ASSET_ROOT=. target/release/examples/ocak_physics_showcase.exe --scene drive
BEVY_ASSET_ROOT=. target/release/examples/ocak_physics_showcase.exe --scene wall
BEVY_ASSET_ROOT=. target/release/examples/ocak_physics_showcase.exe --scene ragdoll
```

- `--bench` runs headless-style and prints frame times and the final car state.
- `--shoot DIR` writes hero shots and a 10-frame sequence into `DIR`.
- `python ocak/physics_shots.py RAW_DIR OUT_DIR` turns those into the committed PNGs (needs Pillow).
- Soak test of 1,000 bodies: `target/release/examples/ocak_physics_playground.exe --soak 30`.
- Tests: `cargo test --release -p ocak_physics_kit --lib` (7 pass).

## Pictures

All in `docs/swarm/shots/ocak-physics2/`. Sequences are 5x2 sheets of 10 frames.

- Drive: `drive-start.png`, `drive-jump.png`, `drive-smash.png`, `drive-sequence.png`
- Wall: `wall-intact.png`, `wall-impact.png`, `wall-rubble.png`, `wall-sequence.png`
- Ragdoll: `ragdoll-walk.png`, `ragdoll-hit.png`, `ragdoll-rest.png`, `ragdoll-sequence.png`

## Numbers

Measured on a shared PC (RTX 4080, other agents building at the same time), 960x540 offscreen, release.

- **Replay is exact:** the scripted drive run was run three times. Tick 1500 gave the same position (37.05, 0.55, -353.88) and the same state bits every time.
- **Car:** 0 to 56 km/h in about 4 s, 77 km/h at the wall, jump ramp reaches about 3.2 m high.
- **Drive scene frame time (1500 frames):** p50 about 11 ms, p95 16 to 21 ms, p99 22 to 29 ms. GPU median about 2 ms. First frame 300 to 540 ms.
- **Wall scene (720 frames):** p50 9 to 17 ms depending on machine load. 42 pieces freed on the first hit.
- **Fracture cost:** 320 pieces cut in 25 ms, 252 in 19 ms. Total volume of the pieces equals the box volume.
- **1,000 bodies, 30 s soak (item 1):**
  - Physics step: p50 0.35 to 0.45 ms, p95 3.5 to 4.3 ms, p99 6 to 8 ms, max 10 to 20 ms.
  - Frame: p50 9.7 to 10.8 ms, p95 14 to 17 ms, p99 16 to 19 ms in the quiet runs. The loaded runs were worse.
  - **Cause of the old 54 ms spike:** the first frames. They took 213, 409, 103 ms, then 29, 58 ms. That is pipeline and asset start-up, not physics. After frame 10 the physics step never goes above 20 ms, and the slowest frames show 0.4 ms of physics, so they are rendering or other programs on the PC.
  - **Avian `parallel` feature** (`ocak_physics_parallel`): tried, back to back, 2 runs each. It was slower: physics p50 0.50 to 0.53 ms against 0.33 to 0.36 ms, and more frames over 16.7 ms. At 1,000 bodies the thread hand-off costs more than it saves. It stays off. Avian 0.8 has no SIMD feature to try.

## What was built

- `vehicle`: ray suspension with spring and two-way damper, bump stop, anti-roll bar, tyre grip from slip curves with a friction circle, engine torque curve, 6-speed automatic plus reverse, brakes, handbrake that locks the rear and cuts side grip (drift), chase camera, scripted input keyed by tick.
- `fracture`: Voronoi cutting of a box into convex pieces ahead of play, mesh and collider per piece, inner faces darker, support check from the ground (anything cut off falls), breakers pay energy for pieces they free, cracks spread two rings to neighbours, freed pieces ignore the breaker for 0.45 s so a car is not stopped by its own rubble, debris budget of 160 pieces (sleeping and oldest go first).
- `ragdoll`: 13 capsule bones on CesiumMan's joints, joint limits set from the rest pose, a smooth 0.35 s blend from the animation into physics, hit detection by contact force on a kinematic hurtbox.
- Looks: procedural brick, asphalt, grass and concrete with normal maps and mips, clear-coat car paint, sun with cascade shadows, daylight sky.
- Timing hooks: `PhysicsTimings` splits a step into broad phase, narrow phase, solver and finish.

## Attribution

`assets/ocak_physics2/CesiumMan.glb` is from the Khronos glTF Sample Assets (Cesium), **CC BY 4.0**. Size 438 KB. Everything else is generated by code.

## Decided

- Decided: gameplay code lives in a new crate `crates/ocak_physics_kit`, because `derive(Component)` does not work inside the `bevy` facade crate.
- Decided: `drive.keys` is a recorded autopilot run, committed, so the replay does not depend on the autopilot. Delete it to re-record after changing the car or the track.
- Decided: Avian `parallel` stays off (see numbers).
- Decided: wall toughness is tuned per scene (50,000 for the road wall, 6,000 for the crane wall) so the hit looks right.
- Decided: I built with the real cargo and a retry loop, because the shared build shim kept queueing or killing builds on this PC.

## Not finished

- The car is a box-and-wheels model with a pink-ish paint. No interior, no sound, no skid marks or smoke.
- A very slow breaker (under about 4 m/s) can never free a piece, because its energy is below the cost. A car creeping into the wall just stops.
- Ragdoll has no get-up blend back to animation. Bone limits were set by eye and checked on one hit only.
- The ragdoll camera is fixed and the character is small in frame.
- Wall frame time (p50 up to 17 ms) is higher than drive; I did not profile it. It was measured while the PC was loaded.
- `OCAK_FRACTURE_LOG=1` still prints a debug line per hit step.
- The 1,000-body soak has no number from a quiet machine at 60 fps with a window; only offscreen runs.

## Best next step

Profile the wall scene on a quiet machine and cut the cost of freed pieces (merge sleeping rubble into a few static bodies). Then add get-up for the ragdoll.
