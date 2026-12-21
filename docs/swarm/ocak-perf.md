# Ocak frame cost on Windows

The light and mesh stress scenes now produce repeatable pictures, frame averages, and GPU pass timings.

Decided: use a fixed perspective camera at 960 × 540 in two procedural scenes. One draws a sphere lit by 100,000 colored point lights. The other distributes 120,000 meshes around the camera with shadows enabled. Both run without an asset download.

## Run it

In PowerShell at the repository root:

```powershell
$env:CARGO_BUILD_JOBS = "6"
$env:RUSTC_WRAPPER = "sccache"
$env:WGPU_BACKEND = "vulkan"
$env:BEVY_ASSET_ROOT = (Get-Location).Path
cargo build --release --example many_cubes --example many_lights --no-default-features --features ocak
.\target\release\examples\many_lights.exe --bench --shoot target\shots\lights
.\target\release\examples\many_cubes.exe --bench --shoot target\shots\meshes --instance-count 120000 --shadows
```

Each command warms up for 90 frames, times 120 frames, prints the frame average and recent median GPU timestamp spans, saves a full-resolution PNG, and exits. Leave out both benchmark flags to run interactively.

## Baseline

On the RTX 4080 the light scene averaged 48.54 ms per frame. Its median GPU span was 5.75 ms, including 4.88 ms for the opaque pass and 0.51 ms for clustering. The mesh scene averaged 36.52 ms per frame. Its median GPU span was 1.64 ms, including 0.31 ms for opaque drawing, 0.28 ms for clustering and 0.18 ms for early mesh preprocessing. These are single runs on a shared machine.

![Fixed camera inside the sphere of colored lights](shots/ocak-perf-many_lights.png)

![Fixed camera looking out at the field of meshes](shots/ocak-perf-many_cubes.png)
