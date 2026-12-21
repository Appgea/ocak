# Grounded character motion

A skinned character follows a scripted path across level ground, a 22% grade and six 9 cm steps. You can replay the course, inspect the selected motion frame and benchmark 100 independent characters.

![Level ground at 1.30 seconds](shots/ocak-animation/01-flat.png)
![Uphill at 3.13 seconds](shots/ocak-animation/02-slope.png)
![Stairs at 7.78 seconds](shots/ocak-animation/03-stairs.png)

The three cyan ticks mark the requested path 0.2, 0.4 and 0.6 seconds ahead. The overlay shows the last selected database frame and each foot's plant weight. All three shots show left-foot support.

## Reproduce from the repo root

Run these commands in PowerShell. The bake downloads one checksum-verified model into the ignored asset directory. Both render modes exit automatically.

```powershell
$env:CARGO_BUILD_JOBS = "6"
$env:RUSTC_WRAPPER = "sccache"
python -m pip install numpy scipy
python ocak/bake_motion.py
cargo test -p ocak_motion --lib --example ocak_motion -- --nocapture
cargo run --release -p ocak_motion --bin ocak_motion_cpu
cargo run -p ocak_motion --example ocak_motion -- --shoot docs/swarm/shots/ocak-animation
cargo run -p ocak_motion --example ocak_motion -- --bench
```

## How the character moves

Decided: use Cesium Man's licensed walk and a fixed 60 Hz simulation. Three cadences and three curved or straight root tracks produce 1,116 searchable poses from one authored gait. The example draws the original skinned mesh and writes joint transforms after evaluating the pose.

Every sixth tick, an exact SIMD scan compares normalized trajectory, foot position, foot velocity and hip velocity features. Ties use the earliest row. A jump to a different sequence preserves joint offsets and relative velocities, then decays them over 180 ms. Two-bone leg IK uses finite downward rays, world-space anchors, blended contact, ground normals and a pelvis height correction. The spine and neck share a clamped look direction.

The core math and feature search live in `crates/ocak_motion`. The rig mapping, controller and ground adapter live in `examples/animation/motion/actor.rs`. The adapter uses the same distance-and-normal result as the game kit's ray query. [Motion matching talk](https://www.gdcvault.com/play/1023280/Motion-Matching-and-The-Road) · [Inertialization talk](https://www.gdcvault.com/play/1025165/Inertialization)

## Measurements

Four consecutive release CPU runs measured a median of **2.53 µs per query** over 1,116 rows (range 2.519–3.280 µs). Updating 100 characters on one thread took **0.129 ms per tick**, or **0.00129 ms per character**. Each run advanced 180 ticks, including search every sixth tick, pose evaluation and IK. The separate search loop timed 3,000 queries. These CPU figures exclude rendering, ECS transform propagation and GPU skinning.

The 600-tick replay found 60 full-contact ankle samples on flat ground, 78 on the slope and 173 beyond the slope. At plant weights above 99%, peak ankle-to-anchor error was 1.19 cm. Two independent replays selected the same frames. This metric measures ankle error. Toe clearance and sole slip during partial contact remain unmeasured.

On the RTX 4080 at 768 × 432 using Vulkan, the course averaged **1.041 ms per GPU frame** over 477 hardware timestamps. Wall time averaged 49.753 ms in the same capture-free dev-profile run. The earlier run with screenshots averaged 78.830 ms wall time. The machine was shared. Both wall timers include a GPU wait and exclude the first 30 ticks and three scheduled capture ticks.

## Limits and next step

The sampler targets this 19-joint rig. The single walk provides limited stride variation. The example uses its own analytic course collider. The next step is to feed the game kit controller's predicted trajectory and collision hits into the solver, then test starts, stops and sharp turns with separately authored clips.

The model and walk are Cesium Man by Cesium, © 2017, licensed under CC BY 4.0. The bake resamples the walk and the demo alters its timing, trajectory and pose. The screenshots depict the modified poses. [Asset and credits](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
