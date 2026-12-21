# ocak-integrate

Twelve finished swarm branches now sit on one branch, `swarm/ocak-integrate`. It builds, its tests pass, and every new example rendered a real picture at 1280x720 on the RTX 4080.

Branch: `swarm/ocak-integrate` (starts at `origin/main`, 12 feature merges plus one docs-only merge, nothing pushed to main).

## What a stranger can do now

Each feature has its own note in `docs/swarm/`. This is the one-line version and the command to see it. Run from the repo root. Set `$env:WGPU_BACKEND='vulkan'` first on this PC.

| Feature | Command |
| --- | --- |
| Windows bench and GPU timestamps (winbench) | `python ocak/ab.py ocak/bench --a stock --b stock --env WGPU_BACKEND=vulkan` |
| Point-light range culling (perf) | `cargo run --release --example many_lights --no-default-features --features ocak -- --bench` |
| Solari vs path tracer harness (solari) | `python ocak/solari_compare.py target/release/examples/solari_reference.exe target/solari-compare` |
| Solari denoiser, opt-in (denoise) | `SolariLighting { denoise: true, ..default() }`, harness flag `--denoise` |
| Daylight preset (realism) | `cargo run --release --example ocak_realism --no-default-features --features ocak,png -- --bench --shoot DIR` |
| GPU particles and fire, smoke, haze, explosions (particles, vfx) | `cargo run --release -p ocak_particles --example showcase -- --shoot DIR` |
| Remote control of a running game (remote) | `cargo run --release --example lighting --no-default-features --features ocak_dev`, then `python docs/swarm/ocak-remote-demo.py DIR` |
| Game starter kit (gamekit) | `cargo run --release -p ocak_game --example ocak_starter` |
| Foliage and tinted glass in Solari (solari-alpha) | `cargo run --release --example solari_alpha --no-default-features --features ocak,png -- --shoot DIR` |
| Open landscape (terrain) | `cargo run --release --example ocak_landscape --no-default-features --features ocak,png,free_camera -- --shoot DIR --size 1280x720` |
| Flagship villa (showcase, showcase2) | `python ocak/showcase_assets.py` once, then `cargo run --release --example ocak_showcase --no-default-features --features ocak,png,free_camera -- --shoot DIR --size 1280x720` |

Also merged: `ocak-research` (notes only, no code).

## Merge order and conflicts

| Merge | Result |
| --- | --- |
| winbench, perf, solari | clean |
| denoise | conflict in `examples/3d/solari_reference.rs` and `ocak/solari_sweep.py` |
| realism, particles | clean |
| remote | `README.md` sections side by side |
| gamekit | `README.md` sections side by side |
| showcase | `README.md` sections side by side |
| solari-alpha | `Cargo.toml` example list and `crates/bevy_solari/src/pathtracer/node.rs` |
| vfx, terrain | clean |
| showcase2, research | clean |

How each conflict was resolved. No feature was dropped.

- **Solari reference harness (denoise vs solari).** Both branches had added the same file. The Solari branch had `--hdr` and a harness-side spatial filter (`--filter-radius`). The denoise branch had `--denoise`, `--full-hd` and `--pair`. The merged file has all five. The two denoisers are separate: `--filter-radius` is a post filter inside the harness, `--denoise` turns on the engine denoiser. `--pair` skips the exit on the earlier frame in both the PNG and the HDR path. I ran PNG only.
- **`ocak/solari_sweep.py`.** The denoise copy was an older version of the Solari one with nothing new. I kept the Solari version and added four presets: `denoise`, `denoise-taa`, `restir-denoise-taa`, `bounce2-denoise-taa`.
- **`README.md`.** Sections kept in order: daylight preset, remote control, Windows bench, game kit, showcase.
- **`Cargo.toml`.** Both example entries (`solari_reference`, `solari_alpha`) kept.
- **`pathtracer/node.rs`.** The Solari branch added a `batch` parameter, the alpha branch added a `query_pipelines` local. Both are used, so both stay.

## Tests

- `cargo check --workspace --no-default-features --features ocak`: clean. The only warnings are missing-docs lines in `bevy_image/src/material_mips.rs`, which came from main.
- `cargo test --release -p ocak_game --lib`: 98 passed.
- `cargo test --release -p ocak_particles --lib`: 18 passed.
- `cargo test --release -p bevy_internal --features ocak_dev --lib ocak_remote::tests`: 2 passed.
- `python -m unittest test_ab` in `ocak/`: 4 passed.

## Solari defaults vs denoiser: re-measured together

The Solari branch tuned two bounces, a 5x5 harness filter and TAA. The denoise branch added an engine denoiser. I ran the merged harness on the three fixed scenes against the saved path-traced references (`docs/swarm/shots/ocak-solari/*-reference.png`), 320x192, 128 frames. Lower RMSE and higher SSIM are better. Data: `docs/swarm/data/ocak-integrate-solari-compare.csv`.

| Scene | Preset | RMSE | SSIM |
| --- | --- | ---: | ---: |
| window | default (3 bounces) | 0.2262 | 0.109 |
| window | 2 bounces, filter 2, TAA | 0.0849 | 0.452 |
| window | 2 bounces, engine denoise, TAA | 0.0423 | 0.878 |
| window | 2 bounces, filter 2 + denoise, TAA | 0.0448 | 0.918 |
| panels | default | 0.1369 | 0.131 |
| panels | 2 bounces, filter 2, TAA | 0.0271 | 0.816 |
| panels | 2 bounces, engine denoise, TAA | 0.0153 | 0.975 |
| panels | 2 bounces, filter 2 + denoise, TAA | 0.0147 | 0.978 |
| metal | default | 0.1292 | 0.155 |
| metal | 2 bounces, filter 2, TAA | 0.0362 | 0.835 |
| metal | 2 bounces, engine denoise, TAA | 0.0282 | 0.957 |
| metal | 2 bounces, filter 2 + denoise, TAA | 0.0287 | 0.959 |

Both features still help. The Solari-only numbers match what its branch reported (window 0.2256 to 0.0858). The engine denoiser roughly halves the error of the harness filter, and the harness filter on top adds almost nothing. So the engine denoiser replaces the harness filter, and the harness filter is a measuring tool only.

Cost at 1080p (`--full-hd`, window scene, order A B B A, GPU timestamps, median of the Solari passes): default 0.56 ms, filter preset 0.49 ms, denoise preset 0.95 ms. The denoiser adds about 0.4 ms at 1080p. Wall-clock frame times in the same runs swung from 2.3 to 7.8 ms with other agents rendering, so I did not use them. GPU frame time (`gpu_frame`) was 0.97 and 1.00 ms for default, 1.35 and 1.24 for filter, 1.50 and 1.47 for denoise.

At 320x192 the Solari passes are only 0.10 to 0.15 ms, so the difference there is lost in noise. One metal run read 0.53 ms for denoise. It was an outlier, and the second run did not repeat it.

The 2.3 ms figures in the Solari branch's tables match the wall frame time my runs print (2.34 ms), not the pass time (about 0.1 ms here). I read them as wall time. I did not change that note.

## Gallery

One shot per feature, in `docs/swarm/shots/ocak-integrate/`. All are from this branch at 1280x720 unless noted.

- `showcase-villa.jpg`, `showcase-interior.jpg`: flagship villa with real trees and the denoised interior (showcase + showcase2 + denoise + Solari).
- `terrain-lake.jpg`: landscape, lake view.
- `particles-fire-explosion.jpg`: fire and explosion (particles + vfx).
- `gamekit-starter.jpg`: the starter level and the settings menu.
- `realism-daylight.jpg`: daylight preset, 640x360.
- `solari-alpha-leaves-glass.jpg`: leaf shadows and tinted window, 640x400.
- `solari-denoise.jpg`: raw Solari, denoised, path-traced reference (left to right), 320x192 upscaled.
- `remote-control.jpg`: before and after, driven by `ocak/remote.py` in a running game. The demo took 2.56 s on this run.
- `perf-many-lights.jpg`: the 100,000-light scene, copied from the perf branch.

## Numbers from the other branches

Quoted from each branch's note, not re-run here.

- perf: opaque pass in the many-lights scene dropped 64%, every pixel matched.
- winbench: same-executable control medians 1.98 and 1.97 ms GPU, so the noise floor is about 1%.
- showcase bench on this branch (Solari with denoiser, 1280x720, merged): not taken. The `--bench` run printed 6 to 9 ms per view before showcase2 was merged. Run it again on a quiet machine before quoting a number.

## Things that need a look before landing on main

1. **Showcase bench and shoot are exclusive.** In `examples/showcase/ocak_showcase.rs` `--bench` is checked first, so `--bench --shoot DIR` writes no PNGs. The repo's bench contract says both flags should work together. I used `--shoot` alone for the pictures. Not fixed here because it is the showcase owner's file.
2. **Showcase2 assets are large.** The Poly Haven trees are about 450 MB and the whole `assets/ocak_showcase` folder is 533 MB on disk. They are gitignored and downloaded by `ocak/showcase_assets.py`. The scene needs them, so it is not a CI example. Memory: the flagship render is the biggest process on the PC.
3. **Starter menu title is slightly clipped** by the menu box (`ocak_starter`, `01_menu.png`). Cosmetic.
4. **Solari alpha is still noisy** in shadow, as its own note says. The showcase trees do not use it yet.
5. **Showcase2 clouds are off by default** and its note calls them not good enough. Leave them off.
6. **`ocak_game` feature profile and `ocak_dev`** add dependencies. Neither is in the default `ocak` set, so main's trimmed build is unchanged. I did not compare binary size.
7. **`bevy_image` missing-docs warnings** are from main, not from this work.

## Not merged

Finished after my list was written and not on it. Left alone on purpose.

- `swarm/ocak-clouds`
- `swarm/ocak-gi`
- `swarm/ocak-physics`

Not finished when I checked (no note on the branch): `ocak-camera`, `ocak-skin`.

## Unfinished

- No full-flagship re-bench after merging. The six views render, but the numbers above do not include a new frame time for them.
- The remote demo ran on `lighting` only, not on the showcase.
- I did not run the DX12 raster bench or the 100,000-light bench again.

## Best next step

Merge `ocak-clouds`, `ocak-gi` and `ocak-physics` the same way, re-run `cargo check --workspace` and the shoot of each example, then review this branch as one change. Start with item 1 above, which is a small fix.
