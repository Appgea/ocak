# ocak-gamekit: the starter every new Ocak game copies

**Outcome:** a new crate, `crates/ocak_game`, gives a game input actions, a character, a camera, game states, menus,
settings, save and load, and a volume mix. A playable level, `examples/games/ocak_starter.rs`, uses all of it. 98 unit
tests pass.

## What a stranger can now do

- Add `ocak_game` and `OcakGamePlugin`, spawn a `PlayerBundle` and an `OrbitCamera`, mark level boxes `Solid`. Done:
  walk, jump, orbit, pause, change settings, rebind keys, quick save and load.
- Copy `examples/games/ocak_starter.rs` as the template for a new game.
- Run a deterministic bot through the level for pictures and a bench, with one command.

## How to see it

```
cargo run -p ocak_game --release --example ocak_starter                       # play it
cargo run -p ocak_game --release --example ocak_starter -- --bench            # prints frame time average, exits
cargo run -p ocak_game --release --example ocak_starter -- --shoot DIR        # one PNG per view, exits
cargo run -p ocak_game --release --example ocak_starter -- --bench --shoot DIR --size 960x540
cargo test -p ocak_game --lib                                                 # 98 tests
```

Controls: WASD move, Space jump, Shift sprint, mouse look, F5 quick save, F9 quick load, Esc pause. Gamepad: left stick,
right stick, A, Start. All of it can be rebound in Pause > Settings > Controls and is saved.

`--bench` and `--shoot` render to an offscreen image, ignore the real keyboard, and run a bot at a fixed 60 fps clock.
The bot walks to waypoints, so changing the level does not break the run. It ends with a check that quick save and quick
load put the player back where they were. A failed check exits with an error code.

## Screenshots

In `docs/swarm/shots/ocak-gamekit/`:

| File | What it shows |
|---|---|
| `01_menu.png` | Main menu over the level, camera drifting round the player |
| `02_spawn.png` | The player at spawn with the HUD |
| `03_stairs.png` | Walking up six 0.2 m steps without jumping |
| `04_jump.png` | A sprint jump off the platform to a stepping stone |
| `05_ramp.png` | Walking up a 25 degree ramp |
| `06_camera_wall.png` | Back to a wall: the camera is pulled in, not inside the wall |
| `07_pause.png` | Pause menu |
| `08_settings.png` | Settings: volume, quality (changed to Medium), sensitivity |
| `09_controls.png` | Key binding list |

## What is in the crate

| Module | What it does |
|---|---|
| `actions` | `Action`, `Binding` (key, mouse button, gamepad button, stick direction), `InputMap`, `ActionState`. Rebinding swaps on a clash, so no input drives two actions. Dead zone on sticks. |
| `collision` | Oriented boxes as level geometry. Capsule against box with a signed distance field. Ray cast with a radius for the camera. |
| `controller` | Kinematic capsule: slopes to 46 degrees, steps up to 0.42 m, jump with coyote time (0.12 s), jump buffer (0.12 s), variable jump height, air control, edge perching. Fixed 1/120 s substeps, so the result hardly depends on frame rate. |
| `camera` | Orbit camera: smoothed follow, pitch clamp, invert Y, sphere cast against the level. It pulls in at once and eases back out. |
| `state` | `GameState` Boot, Menu, Playing, Paused as plain transition rules, and `BootGate` that waits for assets. |
| `menu` | Menu logic with no drawing: pages, selection wrap, sliders, key capture. |
| `ui` | Draws the menu, HUD, splash and toast. Mouse works without the picking crate. |
| `settings`, `save` | Versioned JSON. Atomic writes (temp file, then rename). Newer files are refused. Save v1 upgrades to v2. |
| `audio` | Master through `GlobalVolume`, music and effects buses that follow their sliders while playing. Generated blips and a looping chord, so a new game has sound with no asset files. |
| `input` | Reads devices, or a script. Locks the cursor while playing. |

## Numbers

- Unit tests: 98 pass (`cargo test -p ocak_game --lib`, about 0.3 s).
- Controller checks: walk speed, jump height 1.25 m (within 0.08), tap jump under 60% of held jump, coyote jump works
  3 frames after an edge and fails 20 frames after, step up 0.3 and 0.4 m ledges, blocked by a 0.5 m ledge, climbs a 25
  degree ramp at full ground speed, stays put on a 30 degree ramp, cannot climb 60 degrees, walks down stairs without
  going airborne, 60 fps and 144 fps end within 0.25 m of each other, same input gives the same result.
- Bench (`--bench`, release, RTX 4080, PBR with 3 cascade sun shadows and 4x MSAA, 1280x720 offscreen, about 980 measured
  frames of the bot run). The PC was shared with other agents, so wall time is noisy:
  three `--bench` runs gave a frame time average of 1.96, 2.25 and 2.49 ms (median 1.94 to 2.40 ms, worst 4.8 to 11.4 ms).
  Earlier runs made while other agents were rendering read 4 to 16 ms, so treat these as a loose guide, not an engine
  number. The save and load check passed in every run, with the player restored to 0.0000 m.

## Decided

- Decided: no physics crate. The controller needs "push a capsule out of boxes" and "cast a camera ray", which are short
  on boxes and exact. A rigid body engine adds a big dependency and a solver whose order changes results, and it locks
  us to a Bevy release. Meshes join the level by adding a `Solid` box.
- Decided: new code is a workspace crate `crates/ocak_game` named `ocak_*`, not a rename of any upstream crate. It
  depends on the `bevy` package with the `ocak` feature plus PNG, audio, gamepad and serde.
- Decided: the example lives in `examples/games/` but is built by the `ocak_game` crate (`-p ocak_game --example`). A
  root dev-dependency would change feature unification for every other example in the repo.
- Decided: new root feature `ocak_game` lists those features, for products that want the same set.
- Decided: Ocak has no picking crate by default, so menu mouse input tests each row's laid out box itself.
- Decided: the bench and the pictures use PBR with shadows, not Solari, so the starter runs on any GPU. It does not
  turn Solari off for a game that wants it.

## Unfinished

- Scene loading: `BootGate` waits for any asset handle and shows a progress bar, but the example loads no files, so only
  the mechanism is tested, not a real glTF load.
- Key capture and gamepad menus are covered by logic tests, not by the scripted run, which drives actions only.
- The player is a capsule with a visor, not an animated character. There is no animation blending, footsteps by surface
  or moving platforms.
- Capsule against box only. A mesh collider or a heightfield terrain would need a second shape in `collision`.
- Gamepad was tested for the bindings and the dead zone, not with a physical pad.
- The quality preset sets shadow map size and MSAA only. Solari, SSAO and render scale are not yet part of it.
- `--bench` frame times include real wall clock under shared GPU load. Use `ocak/ab.py` GPU medians for an engine A/B.

## Best next step

Add a second collision shape (triangle mesh from a glTF, plus a heightfield for `ocak-terrain`) behind the same
`CollisionWorld` API, then make the starter load its level from a glTF through `BootGate`. That turns the blockout into
the real template for a shipped level.
