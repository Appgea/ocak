# Ocak frame cost on Windows

Skipping point light shading where attenuation is zero cut the opaque GPU pass by 64% in the 100,000-light scene. Every pixel matched.

Decided: use a fixed perspective camera at 960 × 540 in two procedural scenes. One draws a sphere lit by 100,000 colored point lights. The other distributes 120,000 meshes around the camera with shadows enabled. Both run without an asset download.

## A B B A results

The shader already computes attenuation from the light's range. A zero result now skips the diffuse and specular calculations. The existing falloff stays in effect at the range boundary.

| Milliseconds on the RTX 4080 | A | B | B | A |
| --- | ---: | ---: | ---: | ---: |
| Lights, opaque GPU pass | 0.5386 | 0.1905 | 0.1905 | 0.5110 |
| Lights, whole GPU span | 0.7608 | 0.3584 | 0.3574 | 0.7250 |
| Lights, average frame time | 52.31 | 22.49 | 30.06 | 42.41 |
| Meshes, opaque GPU pass | 0.0389 | 0.0389 | 0.0358 | 0.0379 |
| Meshes, whole GPU span | 0.3338 | 0.3369 | 0.3267 | 0.3072 |
| Meshes, average frame time | 44.39 | 39.03 | 39.93 | 29.66 |

The light scene used 52% less GPU time across its timestamped frame. The shadowed mesh control showed no clear improvement. Other processes shared the CPU and GPU during testing.

All four full-resolution PNGs in each scene were byte-identical. Both scenes had zero RMSE and zero changed pixels. The evidence includes every GPU pass median and each PNG's SHA-256 digest. [Full measurements](ocak-perf-results.json)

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

## Menus, text and characters

Two runs each on 24 December 2026, engine at 3fb37c850, RTX 4080 with driver 610.88, Vulkan, 960 by 540. All values are milliseconds per frame, first run / second run.

| Scene | Frame | Main | Extract | Render | GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12,100 buttons, an icon on every fourth | 36.45 / 29.57 | 9.26 / 6.72 | 6.17 / 4.91 | 30.15 / 24.61 | 0.191 / 0.217 |
| The same with text | 81.31 / 76.96 | 27.38 / 27.22 | 26.85 / 27.05 | 54.46 / 49.83 | 0.982 / 0.217 |
| With text and an icon on every button | 87.49 / 74.84 | 32.64 / 24.11 | 31.05 / 23.70 | 56.32 / 50.97 | 0.212 / 1.079 |
| Glyphs, UI and 2D text | 9.60 / 16.15 | 1.89 / 3.19 | 0.79 / 1.37 | 8.79 / 14.71 | 0.187 / 0.191 |
| 1,000 animated foxes | 5.23 / 4.17 | 3.82 / 3.20 | 0.60 / 0.42 | 4.57 / 3.71 | 0.642 / 0.634 |

Frame, main, extract and render are wall times, so a wait inside a stage counts towards it. Main and render overlap, so they do not add up to the frame. Other builds ran on this PC: compare two versions in A B B A order, never against this table. GPU is the median span of the timed passes.

Both runs of a scene write the same `view.png`. The menu costs the processor far more than the graphics card.

The `ocak` feature alone has no hover on the buttons. Add `bevy_ui_widgets,bevy_picking` to measure with hover: same pictures, but every button carries two more components.

```powershell
cargo build --release --example many_buttons --example many_glyphs --example many_foxes --no-default-features --features ocak
.\target\release\examples\many_buttons.exe --bench --shoot target\shots\buttons
.\target\release\examples\many_buttons.exe --text --bench --shoot target\shots\buttons-text
.\target\release\examples\many_buttons.exe --text --image-freq 1 --bench --shoot target\shots\buttons-text-icons
.\target\release\examples\many_glyphs.exe --bench --shoot target\shots\glyphs
.\target\release\examples\many_foxes.exe --bench --shoot target\shots\foxes
```

Look at `view.png` before you trust a number. UI goes only to a camera on the primary window or one with `IsDefaultUiCamera`. Without that marker the offscreen menu is empty and the frame looks ten times cheaper.

## CPU profile

Tracy captured both scenes in release builds. Across the final 110 invocations, median light preparation took 1.25 ms, camera visibility took 1.13 ms and light extraction took 0.60 ms in the light scene. The camera saw 7,456 of the 100,000 lights. In the mesh scene camera visibility took 1.57 ms, directional shadow visibility took 1.51 ms and writing the indirect draw parameters took 0.78 ms. These are inclusive system durations and can overlap across threads.

To repeat, add `trace_tracy` to the build features, start the Tracy 0.15 capture tool, then run either example with the same flags in a second terminal:

```powershell
cargo build --release --example many_cubes --example many_lights --no-default-features --features ocak,trace_tracy
.\tracy-capture.exe -a 127.0.0.1 -p 17681 -f -o scene.tracy
# In the terminal that launches the example
$env:TRACY_PORT = "17681"
$env:RUST_LOG = "info"
```

## Repeat the comparison

Use a clean checkout and the PowerShell environment above. Each binary includes its own shader.

```powershell
foreach ($side in 'A','B') {
    $revision = if ($side -eq 'A') { '23a5ae128' } else { '14ce8df84' }
    git switch --detach $revision
    cargo build --release --example many_cubes --example many_lights --no-default-features --features ocak
    if ($LASTEXITCODE) { throw "Build failed" }
    New-Item "target/$side" -ItemType Directory -Force | Out-Null
    Copy-Item target/release/examples/many_cubes.exe,target/release/examples/many_lights.exe "target/$side"
}
git switch swarm/ocak-perf
foreach ($scene in 'many_lights','many_cubes') {
    $i = 0
    foreach ($side in 'A','B','B','A') {
        $flags = @()
        if ($scene -eq 'many_cubes') { $flags = '--instance-count','120000','--shadows' }
        & ".\target\$side\$scene.exe" --bench --shoot "target/proof/$scene-$i-$side" @flags
        if ($LASTEXITCODE) { throw "Benchmark failed" }
        $i++
    }
}
Get-FileHash target/proof/*/view.png
```

## Next step

Measure a moving indoor camera with fewer, larger overlapping lights. That would show how often the early return helps when most pixels in a cluster lie inside a light's range. Solari and other GPU vendors remain unmeasured.
