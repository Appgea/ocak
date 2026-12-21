# Player-driven character motion

The starter can now drive a skinned Quaternius character with the same stick, keyboard, camera and collision course as the game kit.

## Try it

Run from the repository root in PowerShell.

```powershell
$env:CARGO_BUILD_JOBS = "8"
$env:RUSTC_WRAPPER = "sccache"
python -m pip install numpy scipy
python -B ocak/bake_locomotion.py
cargo run -p ocak_game --example ocak_starter -- --motion
```

Choose New Game. Use WASD to move, Shift to sprint, Space to jump and the mouse to orbit the character. Reverse direction while sprinting to pivot.

```powershell
cargo run -p ocak_game --example ocak_starter -- --motion --bench --size 768x432 --shoot docs/swarm/shots/ocak-animation2
cargo run --release -p ocak_motion --bin ocak_motion_cpu -- --motion
```

## Motion source

Decided: use one mannequin and 14 authored clips from the CC0 Quaternius Universal Animation Library. A reversal chains the moving portions of two authored 90-degree turns. The source GLB and both baked outputs stay local. The downloader pins the source revision and verifies its SHA-256 digest. [Creator and license](https://quaternius.com/packs/universalanimationlibrary.html)

The bake produces 1,192 poses. The search covers 886 ground poses. The controller selects the remaining 306 jump and landing poses from the character's grounded state. It predicts three trajectory samples from current and desired velocity. Feet query the game kit geometry.

## CPU measurements

A release build ran the same 180-tick course for 100 independent actors on one thread. In walk-only, multi-clip, multi-clip, walk-only order, the four runs took 0.127, 0.132, 0.136 and 0.127 ms per tick. The two multi-clip searches took 0.002005 and 0.001985 ms per query. This measures the pose search, blending and foot solver, excluding the game kit, renderer and skinning.
