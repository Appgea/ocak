# Player-driven character motion

The starter can now drive a skinned Quaternius character with the same stick, keyboard, camera and collision course as the game kit.

## Try it

Run from the repository root in PowerShell.

```powershell
$env:CARGO_BUILD_JOBS = "6"
$env:RUSTC_WRAPPER = "sccache"
python -m pip install numpy scipy
python -B ocak/bake_locomotion.py
$env:CARGO_PROFILE_DEV_DEBUG = "0"
$env:CARGO_PROFILE_DEV_INCREMENTAL = "false"
cargo build -j 1 --config profile.dev.package.bevy_pbr.opt-level=0 -p ocak_game --example ocak_starter
& ./target/debug/examples/ocak_starter.exe --motion
```

Choose New Game. Use WASD to move, Shift to sprint, Space to jump and the mouse to orbit the character. Reverse direction while sprinting to pivot.

```powershell
& ./target/debug/examples/ocak_starter.exe --motion --bench --size 768x432 --shoot docs/swarm/shots/ocak-animation2
cargo run --release -p ocak_motion --bin ocak_motion_cpu -- --motion
```

## Motion source

Decided: use one mannequin and 14 authored clips from the CC0 Quaternius Universal Animation Library. A reversal chains the moving portions of two authored 90-degree turns. The source GLB and both baked outputs stay local. The downloader pins the source revision and verifies its SHA-256 digest. [Creator and license](https://quaternius.com/packs/universalanimationlibrary.html)

The bake produces 1,192 poses. The search covers 886 ground poses. The controller selects the remaining 306 jump and landing poses from the character's grounded state. It predicts three trajectory samples from current and desired velocity. Feet query the game kit geometry.

## CPU measurements

A release build ran the same 180-tick course for 100 independent actors on one thread. In walk-only, multi-clip, multi-clip, walk-only order, the four runs took 0.127, 0.132, 0.136 and 0.127 ms per tick. The two multi-clip searches took 0.002005 and 0.001985 ms per query. This measures the pose search, blending and foot solver, excluding the game kit, renderer and skinning.

The flat-ground test accelerated from rest to 3.6 m/s, then to 6.4 m/s, then braked. Peak horizontal toe drift rounded to 0.000 cm over 34 speed-changing samples with at least 95% plant weight. This figure excludes partial contacts, airborne frames and uneven ground.

## Sequence proof

These five offline images use the solved joint transforms from that test and the baked mannequin skin. They show [idle](shots/ocak-animation2/solver-030.png), [acceleration](shots/ocak-animation2/solver-110.png), [sprint](shots/ocak-animation2/solver-180.png), [braking](shots/ocak-animation2/solver-254.png) and [stopped](shots/ocak-animation2/solver-380.png).

A separate CPU run drove the character at 1.6 m/s over level ground, a 22% slope and six 9 cm steps. Horizontal toe drift rounded to 0.000 cm in each section, across 69, 15 and 27 firm-contact samples respectively. The CPU course uses analytic surface heights.

## Game-kit replay

Two final runs produced the same root positions, yaw and pose-frame trace across 1,329 measured frames. Both ended with signature `4c680553d331cc15`. Save/load restored the same position in both runs. The 768 × 432 capture averaged 22.217 ms per frame on the shared RTX 4080 PC. Running without capture averaged 22.553 ms. These are elapsed frame times.

| Measured interval | Result |
| --- | --- |
| All 731 firm-contact foot samples | Peak horizontal toe drift rounded to 0.000 cm |
| 84 firm-contact samples during speed changes | Peak rounded to 0.000 cm |
| 130 firm-contact samples on stairs, including the pause on a tread | Peak rounded to 0.000 cm |
| Grounded part of the U-turn after braking below 0.1 m/s | 164.3° of rotation with 0.00 cm horizontal travel |

Follow the character through [idle](shots/ocak-animation2/01-idle.png), [stairs](shots/ocak-animation2/02-stairs.png), [jump](shots/ocak-animation2/03-jump.png), [slope](shots/ocak-animation2/04-slope.png), [braking](shots/ocak-animation2/05-stop.png), [sprint](shots/ocak-animation2/06-sprint.png) and [pivot](shots/ocak-animation2/07-pivot.png). These frames came from the daylight game camera.

## Unfinished

Partial plants and the instant of release are outside the skate metric. A previous replay without the stair pause recorded no firm contacts on that crossing. The best next step is to measure each moving foot from touchdown through toe release on a longer staircase. The library includes strafes, but the live controller faces its travel direction. The U-turn uses two 90° turns. A native 180° clip and a human playtest would give a better basis for judging how the reversal feels.
