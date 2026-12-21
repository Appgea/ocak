# Ocak research: what to build next, ranked

Outcome: two ranked lists of 12. Realism first, then game-dev productivity. No code changed.

## Matters now

- Ocak already has real-time ray-traced light (Solari). Its best gains are quality and cost, not new features.
- Two big gaps block "super realistic" games: no non-RT fallback for GI, and no skin or hair shading.
- The fastest productivity win is Windows GPU timing. The A/B tool and the Metal timers only work on a Mac today.

## What Ocak has today (checked in this worktree)

- Feature set: `Cargo.toml`, `[features] ocak = [...]` lists `bevy_solari`, `3d_bevy_render`, `ui_api`, `scene`, `jpeg`, `hdr`. It does not list `meshlet`, `dlss`, `bevy_remote`, or any physics crate.
- Solari real-time GI and direct light: `crates/bevy_solari/src/realtime/` (`mod.rs`, `restir.wesl`, `world_cache_update.wesl`, `presample_light_tiles.wesl`, `resolve_dlss_rr_textures.wesl`).
- ReSTIR is off by default: `crates/bevy_solari/src/realtime/mod.rs` (`restir: bool`, "Defaults to `false`").
- Solari needs a ray-tracing GPU. Without it the plugin does not load: `realtime/mod.rs` (message "SolariLightingPlugin not loaded. GPU lacks support...").
- Path tracer, used as a reference: `crates/bevy_solari/src/pathtracer/`.
- Meshlet (Nanite-like) renderer exists but is not in `ocak`: `crates/bevy_pbr/src/meshlet/` (26 files), example `examples/3d/meshlet.rs`, feature `meshlet` in `Cargo.toml`.
- Other realism pieces: SSR `crates/bevy_pbr/src/ssr/`, contact shadows `crates/bevy_pbr/src/contact_shadows.rs`, volumetric fog `crates/bevy_light/src/volumetric.rs`, atmosphere `crates/bevy_light/src/atmosphere.rs`, irradiance volumes `crates/bevy_light/src/probe.rs`, LTC area lights `crates/bevy_pbr/src/ltc/`, transmission `crates/bevy_pbr/src/transmission.wesl`.
- Camera exposure: `crates/bevy_camera/src/camera.rs:233`. Only an `ev100` value. No aperture, shutter, or ISO.
- Dev loop: `ocak/ab.py` (A/B tool). It sets its cache to `Path.home() / 'Library/Caches/ocak-ab'` (a macOS path). It also reports GPU medians from Metal timestamps only (`render/gpu_frame/elapsed_gpu`, per `README.md`).
- Not present: GI for non-RT GPUs (no SSGI, SDFGI, or VoxelGI), virtual shadow maps, subsurface scattering (only transmission), hair shading, water, clouds, world streaming or cell loading, editor or inspector, physics, navmesh, GPU particles, PCG.

## Other engines, as far as I could check

- UE5 MegaLights: replaces shadow maps, ray-traced shadows, and VSM projection for many shadowed area lights. Source: Epic docs, https://dev.epicgames.com/documentation/unreal-engine/megalights-in-unreal-engine
- UE5 VSM: casts shadows from full Nanite geometry, with a per-light CPU, memory and GPU cost. Same Epic page.
- UE5 Lumen Lite (5.8 beta): a medium GI setting, about 2x faster than Lumen high quality. From a translated Japanese 5.8 note. Verify in English: https://dev.epicgames.com/documentation/unreal-engine/unreal-engine-5-8-release-notes
- UE5 hair: strands at LOD 0, cards at other LODs. Grooms bind to the skeleton. Known bug: strands do not block light into subsurface profiles. Source: Epic hair docs, https://dev.epicgames.com/documentation/unreal-engine/hair-rendering-and-simulation-in-unreal-engine
- Unity HDRP 17: path tracer gained disc and tube area lights. Adaptive Probe Volumes got a new bake backend. Source: https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@17.0/manual/whats-new-17.html
- Godot 4 SDFGI: multi-bounce and half-resolution GI buffers, with per-frame convergence settings. Sources: https://docs.godotengine.org/en/4.5/tutorials/3d/global_illumination/using_sdfgi.html and https://docs.godotengine.org/en/4.4/tutorials/3d/global_illumination/using_sdfgi.html
- Frostbite, id Tech, Decima, RE Engine: I did not check their talks in this run. Items below that cite them come from memory and are marked "(memory)".

Unchecked: exact UE 5.7 Nanite changes, and Unity physical camera details. Search gave nothing usable for either.

---

## (a) Realism: ranked by look gained per engineer-day

1. **Solari quality and cost tuning with the path tracer as reference.**
   - Other engine: MegaLights and Lumen tune direct and indirect light together (Epic docs above).
   - Ocak today: ReSTIR off by default, `realtime/mod.rs`. Path tracer exists, `pathtracer/`.
   - Proposal: sweep `restir`, `confidence_weight_cap`, and bounce count on 3 Mese-style interiors. Pick the best quality per ms. Keep the default that wins.
   - Crate: `bevy_solari`.
   - Measure: RMSE vs path-traced reference (after denoise), and GPU ms per pass from `ab.py`. Target: lower RMSE at equal ms.

2. **Turn on Windows GPU timestamps.**
   - Other engine: every shipping engine profiles per pass.
   - Ocak today: only Metal has per-pass timers (`README.md`, "Judge by numbers").
   - Proposal: wire D3D12/Vulkan timestamp queries into the same `render/gpu_frame` path. Lets this RTX 4080 PC give GPU medians, not noisy wall-clock.
   - Crate: `bevy_render` (`diagnostic/`).
   - Measure: GPU ms vs PIX capture of the same frame, within 5%.

3. **Physical camera: aperture, shutter, ISO.**
   - Other engine: Unity HDRP has a physical camera. Unreal exposes the same EV model.
   - Ocak today: only `ev100` at `crates/bevy_camera/src/camera.rs:233`.
   - Proposal: add `aperture`, `shutter_speed`, `iso` fields. Derive `ev100` from them. Keep `ev100` working.
   - Crate: `bevy_camera`.
   - Measure: unit test (known sun EV 15 gives the same exposure). Shot RMSE unchanged for old scenes.

4. **Skin subsurface scattering (screen-space separable blur, Jimenez-style).**
   - Other engine: MetaHuman skin is subsurface-profile shaded (Unreal, from memory).
   - Ocak today: no SSS. Only transmission, `crates/bevy_pbr/src/transmission.wesl`.
   - Proposal: a diffuse SSS pass on materials tagged `skin`, using an `ExtendedMaterial` in `bevy_pbr/src/extended_material.rs`.
   - Crate: `bevy_pbr`.
   - Measure: shoot a glTF head (CC0 sample) with and without SSS. RMSE vs path tracer is the check. Also GPU ms.

5. **Non-RT GI fallback.**
   - Other engine: Lumen and SDFGI run without hardware RT. Godot 4 SDFGI is the example above.
   - Ocak today: Solari refuses to load without RT (`realtime/mod.rs`). Irradiance volumes exist but are baked (`bevy_light/src/probe.rs`).
   - Proposal: a baked or screen-space GI path for non-RT GPUs. Start with the existing irradiance volume, fed by the path tracer bake.
   - Crate: `bevy_pbr` (`light_probe/`) plus `bevy_light`.
   - Measure: frame time on a non-RT GPU, and RMSE vs Solari on the same view.

6. **Meshlet (Nanite-like) geometry in the Ocak profile.**
   - Other engine: UE5 Nanite, with VSM casting shadows from full-detail geometry (Epic).
   - Ocak today: `crates/bevy_pbr/src/meshlet/` exists but `meshlet` is not in `ocak`.
   - Proposal: add an `ocak_meshlet` feature. Shoot a 10M-triangle scene with and without it.
   - Crate: `bevy_pbr` (`meshlet/`).
   - Measure: GPU ms and triangle count per view. Check RMSE is unchanged on a small scene.

7. **Virtual shadow maps for non-RT shadows.**
   - Other engine: MegaLights and VSM (Epic).
   - Ocak today: cascades only, `crates/bevy_light/src/cascade.rs`. Solari replaces shadow maps entirely.
   - Proposal: page-based shadow atlas for point and spot lights. Only needed for the non-RT path from item 5.
   - Crate: `bevy_pbr` (`shadow` code).
   - Measure: shadow RMSE vs ray-traced shadow reference. GPU ms.

8. **Card-based hair shading (Kajiya-Kay or Marschner-style).**
   - Other engine: UE5 groom and MetaHuman hair (Epic docs above).
   - Ocak today: no hair. `pbr_material.rs` mentions hair only in comments.
   - Proposal: a hair material with a strand-shading model on cards. Target one head.
   - Crate: `bevy_pbr`.
   - Measure: RMSE vs path-traced reference on a hair card set. GPU ms.

9. **DLSS ray reconstruction on the RTX profile.**
   - Other engine: NVIDIA DLSS RR is standard in UE and HDRP (memory).
   - Ocak today: `resolve_dlss_rr_textures.wesl` exists. The `dlss` feature is not in `ocak` (`Cargo.toml`).
   - Proposal: add `dlss` to a `ocak_strategy_rtx` profile. Measure on this PC.
   - Crate: `bevy_anti_alias` (`dlss/`) and `bevy_solari`.
   - Measure: GPU ms and RMSE vs a 4K reference. Needs an RTX GPU.

10. **Ocean and water surface.**
    - Other engine: UE5 Water plugin, Unity HDRP water (memory).
    - Ocak today: no water crate. Only `transmission` and SSR.
    - Proposal: FFT or Gerstner water material with Fresnel, SSR, and depth fog. Use the existing atmosphere sky for reflections.
    - Crate: `bevy_pbr` (new material).
    - Measure: shot of a shoreline vs a real photo reference (manual). GPU ms.

11. **Volumetric clouds.**
    - Other engine: UE5 Volumetric Clouds, HDRP clouds (memory).
    - Ocak today: atmosphere and volumetric fog exist. No clouds.
    - Proposal: a raymarched cloud layer on the atmosphere LUT.
    - Crate: `bevy_pbr` (`atmosphere/`).
    - Measure: GPU ms on a 1080p view. RMSE vs a reference sky image.

12. **Area light and contact shadow quality in the raster path.**
    - Other engine: MegaLights for many area lights (Epic).
    - Ocak today: LTC area lights and PCSS exist (`bevy_pbr/src/ltc/`, `examples/3d/pcss.rs`).
    - Proposal: tile-based light sampling from Solari's `presample_light_tiles.wesl` for the raster path.
    - Crate: `bevy_pbr` (`cluster/`).
    - Measure: frame time with 500 area lights. RMSE vs the path tracer.

---

## (b) Game-dev productivity: ranked by time saved per engineer-day

1. **Windows A/B tool.** `ocak/ab.py` line with `Path.home() / 'Library/Caches/ocak-ab'` is a macOS path. Make the cache path per-OS. Measure: `python ocak/ab.py` runs unmodified on this PC.

2. **Live agent control over the remote protocol.** Other engines have live editor scripting (Unreal Remote Control, Godot remote debugger; memory). Ocak has `bevy_remote` but it is not in `ocak`. Proposal: add `bevy_remote` to a dev profile. Measure: an agent can move a light and get a shot in under 5 s.

3. **Shared bench crate.** Every product re-writes the `--bench` and `--shoot` contract. Proposal: a small `ocak/bench` helper. Measure: lines of product code for the contract, before and after.

4. **Golden shot test.** Ocak's `tests/` only covers ECS, not pictures. Proposal: a script that runs `--shoot` and compares each view to a stored reference with the `ab.py` thresholds (2% RMSE). Measure: one command, pass or fail, under 5 min.

5. **Reflection inspector overlay.** No scene editor exists. Godot and Unreal have inspectors (memory). `bevy_feathers` and `bevy_reflect` exist. Proposal: a live panel that edits any reflected component. Measure: change a light intensity in the running app with no code edit.

6. **Shader hot reload check.** A `dev` feature exists in `Cargo.toml`. Verify shader edits show in under 1 s and measure it. Measure: save-to-pixel time.

7. **Scene round-trip test.** `bevy_world_serialization` (`scene` feature) saves and loads scenes. Proposal: a test that saves, reloads, and diffs. Measure: zero diff on the Mese scene.

8. **glTF Solari flag.** Solari needs `RaytracingMesh3d` on every mesh by hand. Proposal: auto-add it from a glTF import option. Measure: count of manual lines in a product before and after.

9. **Cell-based world streaming.** Unreal World Partition and Unity streaming (memory). Ocak loads whole scenes (`bevy_world_serialization`). Proposal: grid cells that load and unload. Measure: load time and resident memory on a 4 km map.

10. **Physics decision.** No physics crate in `Cargo.toml`. Products must add one. Proposal: a feature for an existing Rust physics crate, after the owner picks it. This is a choice, so I am not picking one here. Measure: a 1000-body scene at 60 fps.

11. **PCG-style scatter graph.** Unreal PCG (memory). Ocak has no scatter tool. Proposal: a node graph that places instances on a surface. Measure: time to place 1M instances.

12. **GPU particles.** Niagara (memory). Ocak has no particle system. Proposal: GPU particle crate, minimal. Measure: 100k particles at 60 fps on this PC.

---

## How to see the research

- Read the cited files above from this worktree.
- Repeat the Solari checks: `grep -n "restir" crates/bevy_solari/src/realtime/mod.rs`.
- Repeat the feature check: `grep -n "^ocak = " -A16 Cargo.toml`.

## Unfinished

- Frostbite, id Tech, Decima, and RE Engine were not checked against sources.
- No pictures or numbers were generated. This is a plan, not a measured result.
- Some items use memory and are marked as such.

## Best next step

Item 2 of part (a): add Windows GPU timestamps. It gives every other agent steady numbers on this PC.
