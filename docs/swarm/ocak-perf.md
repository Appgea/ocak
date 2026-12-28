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

## The 20 to 50 ms frames were other programs

Measured on 25 December 2026, engine at 6a549bf8b. On a quiet PC the mesh scene takes 4.17 / 6.25 ms per frame and the light scene 4.42 / 3.13 ms (two runs each). The tables above come from a PC that ran builds at the same time. Even now, two runs of one version differ by up to 40%, so only a comparison in A B B A order counts.

One median frame of each scene, from `trace_chrome`, in milliseconds from its start. The PC was not fully quiet, which made the mesh scene about twice as slow as above. The parts cover the whole frame.

| Mesh scene, all threads, 9.32 ms | From | To | What it does |
| --- | ---: | ---: | --- |
| Main thread | 0.00 | 0.97 | Early schedules |
| | 0.97 | 7.43 | `PostUpdate`, 6.21 of it waiting for the pool |
| | 7.68 | 8.31 | Render world setup before the extract schedule |
| | 8.31 | 9.19 | Extract |
| Render thread | 0.00 | 4.75 | Prepare and queue, 3.66 of the schedule waiting for the pool |
| | 4.75 | 8.12 | Encode and submit, 0.69 of it the submit |
| | 8.25 | 9.23 | Idle during extract |
| Compute pool | 4.0 | 5.5 | Camera visibility, 6.96 ms of work over all threads |
| | 5.6 | 7.1 | Directional shadow visibility, 8.52 ms of work over all threads |

| Light scene, 4 threads, 5.41 ms | From | To | What it does |
| --- | ---: | ---: | --- |
| Main thread | 0.00 | 0.66 | Early schedules |
| | 0.66 | 3.49 | `PostUpdate`, 2.77 of it waiting for the pool |
| | 3.60 | 4.82 | Waiting for the render thread |
| | 4.82 | 5.34 | Extract |
| Render thread | 0.00 | 3.44 | Prepare and queue, 2.93 of it waiting for the pool |
| | 3.45 | 4.66 | Encode and submit |
| | 4.66 | 5.37 | Idle |
| Compute pool | | | Visibility 1.67 ms of work, `prepare_lights` 0.45, `extract_lights` 0.23 |

The largest cost of the engine is testing objects against the view, and after it the light list. Two changes:

- Boxes and spheres are tested against four planes of the view at a time.
- The sorted light list and its GPU buffer stay as they are while no light changes.

Every picture stays byte-identical. The mesh scene uses a little less CPU. In the light scene no gain is shown.

Each row is eight pairs of runs, old and new in turns, with no run left out. The PC was not quiet, so frame times swing by a factor of two. The CPU cycles of the whole process swing less, but they also count threads that spin while they wait.

| Old to new | Median cycles | Lowest cycles | Pairs with fewer cycles | Median frame |
| --- | ---: | ---: | ---: | ---: |
| Mesh scene, all threads | 154.5 to 151.1 M (-2%) | -7.5% | 7 of 8 | 9.26 to 8.15 ms (-12%) |
| Mesh scene, 4 threads | 120.4 to 109.5 M (-9%) | -0.2% | 7 of 8 | 14.74 to 17.32 ms (+18%) |
| Light scene, all threads | 72.7 to 75.4 M (+4%) | +34% | 2 of 8 | 3.97 to 3.92 ms (-1%) |
| Light scene, 4 threads | 61.8 to 58.0 M (-6%) | -15% | 5 of 8 | 6.40 to 6.12 ms (-4%) |

- Mesh scene: fewer cycles in 14 of 16 pairs. The size of the gain is open, and a shorter frame is not shown.
- Light scene: fewer cycles in 7 of 16 pairs. No gain shown.

An earlier version of this page, and the title of commit 22d754bb7, said the light scene takes about a fifth less time. That came from two pairs: 4.42, 3.47, 2.45 and 3.13 ms, in the order old, new, new, old. The eight pairs did not confirm it.

The benchmarks now keep their window hidden, because they draw into a picture. Set `BENCH_THREADS=4` to share four threads between the task pools, which is closer to a phone.

## Very many objects, sun shadows and the games

Measured on 28 December 2026: the engine at 191f4c462 (before) against this one (now). Each scene ran before, now, now, before, so there are two numbers for each. RTX 4080, Vulkan, 960 × 540, nothing else running. Cycles are the processor cycles of all threads together, in millions a frame.

| Scene | Frame before, ms | Frame now, ms | Cycles before | Cycles now |
| --- | ---: | ---: | ---: | ---: |
| 100,000 objects, sun shadows, camera glides | 9.00, 6.03 | 3.62, 3.99 | 191, 136 | 42, 44 |
| 120,000 cubes at rest, sun shadows | 3.08, 9.03 | 1.97, 1.61 | 74, 136 | 20, 15 |
| 120,000 turning cubes, sun shadows | 36.84, 25.06 | 11.19, 9.98 | 588, 713 | 344, 316 |
| 100,000 lights | 2.56, 2.30 | 0.82, 1.28 | 44, 39 | 8, 13 |
| 300 objects, sun shadows | 4.32, 2.53 | 1.19, 1.25 | 40, 24 | 11, 12 |

A weak graphics chip is limited by its own work. Graphics time of a frame of the real games on the AMD chip inside the processor (`WGPU_POWER_PREF=low`), at 1080 × 1920 with four samples a pixel, at b48656b94 and with the clouds of kural 51c70d3b:

| Game | Before, ms | Now, ms |
| --- | ---: | ---: |
| Climb | 55.2, 55.5 | 44.4, 44.7 |
| Sur | 30.5, 33.5 | 27.1, 26.9 |
| Balon | 24.0, 22.6 | 19.6, 19.9 |
| Lokum | 20.7, 21.7 | 19.0, 18.6 |
| Sektir | 14.3, 17.7 | 12.9, 12.1 |

What made the difference. The message of every commit has its own numbers.

- 79d945c36: objects are kept in groups of 64. A view asks a group first, and a group in which nothing moved keeps its answer.
- acd1c3240: an object that nobody sees sends nothing to the graphics card when it moves.
- 1825cf3a6: queries skip tables that did not change.
- 554085dcf: one submission a frame, small writes gathered in one buffer, bind groups kept over frames.
- da574a5bf: a cascade draws only what can throw a shadow on the part of the view it is for.
- 16a5e3e69: a large thing such as the ground fills only the part of a shadow map that the view can read.
- 86f337615: one pass clears all shadow maps of a view.
- b8da7931c: a camera with `JoinedPasses` adds the bloom, sets the tones and draws the UI in one pass, right into the window.
- b48656b94: a pixel that faces away from the sun does not look up its shadow.

The pictures stay the same: under 0.1% RMSE and no pixel past a step of 6% in the scenes at rest and in Balon, Climb, Lokum, Sektir and Sur. The turning cubes never repeat exactly: old against new differs as much as old against old. The clouds of kural 51c70d3b change up to 0.29% RMSE, with at most 0.05% of the pixels past a step of 6%.

`many_shadows` is a land with 100,000 objects under one sun. Ten of a thousand walk, and the camera glides.

```powershell
cargo build --release --example many_cubes --example many_lights --example many_shadows --no-default-features --features ocak
.\target\release\examples\many_shadows.exe --bench --shoot target\shots\land
.\target\release\examples\many_shadows.exe --bench --count 300
.\target\release\examples\many_cubes.exe --bench --instance-count 120000 --shadows --rotate-cubes
```

To compare two builds, keep both programs. This runs them in the order old, new, new, old and prints times and processor cycles:

```powershell
python tools\bench_pair.py old\many_shadows.exe new\many_shadows.exe 2 -- --count 300
```

![A town of 100,000 objects under one sun](shots/ocak-perf-many_shadows.png)

The driver of the AMD chip is slow at clearing one layer of an array. One shadow map of 2048 with only the ground in it cost 0.5 ms, two cost 2.4, three 3.4 and four 4.2 to 4.4 (`many_shadows --bench --count 1 --cascades N`). Since 86f337615 one pass clears all maps of a view together. There 120,000 cubes with sun shadows now take 2.5 and 2.4 ms a frame instead of 4.0 and 4.0, and their shadow pass 0.3 ms instead of 2.7. Chips that draw in tiles, as in phones, still clear each map where it is drawn.

Tried on the AMD chip and left out, because it costs more than it gives or nearly the same: a depth prepass (Sur 30.5 to 34.9 ms, Climb 53.1 to 58.3), not storing the samples of the picture after they are resolved, a black clear color.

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
