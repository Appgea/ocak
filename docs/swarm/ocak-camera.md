# ocak-camera: a physical cine camera for Ocak

**Outcome:** `OcakCineCamera` is a film-style camera. You set focal length, f-stop, shutter, ISO and focus in real units. Field of view, exposure, bokeh, motion blur and grain follow.

## What a stranger can now do

- Spawn one component, `OcakCineCamera`, and get a camera that behaves like a cinema body.
- Exposure follows `EV100 = log2(N² / t · 100 / S)`. The same EV gives the same brightness at f/1.4 1/2000 s, f/8 1/60 s and f/8 1/3840 s ISO 6400. Measured below.
- Pull focus with autofocus on a target entity, or on the mesh under the center of the frame. The pull is smoothed, like a focus puller.
- Get real aperture-shaped bokeh: blade count, cat's-eye toward the frame edge, 2x anamorphic squeeze.
- Switch to auto exposure: histogram meter, metering mask (average, center, spot, custom), EV compensation. It aims at middle gray.
- Get lens faults that fade as the lens stops down (vignette, chromatic aberration) and film grain that grows with ISO.
- Every lens part is optional. `CineLens::clean()` turns the faults off.

```rust
app.add_plugins((DefaultPlugins, OcakCineCameraPlugin));
commands.spawn((
    OcakCineCamera {
        focal_length_mm: 85.0,
        aperture: 1.4,
        shutter_speed_s: 1.0 / 2000.0,
        iso: 100.0,
        focus: CineFocus::Target(hero),
        ..default()
    },
    Transform::from_xyz(0.0, 1.5, 12.0),
));
```

Code: `crates/bevy_post_process/src/cine/` (component, plugin, math with tests).
Use `ocak::post_process::cine::*`. Autofocus on the center needs the `mesh_picking` feature.

## See it

Build once, then run. Windows, Git Bash:

```
cargo build --release --example ocak_cine_camera --no-default-features --features "ocak,png,mesh_picking,smaa_luts"
./target/release/examples/ocak_cine_camera.exe --shoot out --width 1280 --height 720
./target/release/examples/ocak_cine_camera.exe --bench --width 1280 --height 720
./target/release/examples/ocak_cine_camera.exe            # window, keys in the file header
python ocak/shot_stats.py out                              # brightness and grain numbers
```

`--view 06` runs one view. `--bokeh gaussian|hex|polygon` forces a depth of field mode. Both `--bench` and `--shoot` render offscreen and exit on their own (about 30 s for ten views).

## Shots

Shots are in `docs/swarm/shots/ocak-camera/`, 960 px wide. The camera settings are printed on each picture.

| Shot | What it shows |
|:--|:--|
| `01_f1_4_portrait` | 85 mm f/1.4 1/2000 s. Hero sharp, lights and far sculpture melt into bokeh. |
| `02_f8_deep` | f/8 1/60 s. Same exposure, deep focus. |
| `03_pan_1_30s_motion_blur` | 35 mm f/8 1/30 s ISO 50, panning 40 deg/s. Lights streak. |
| `04_autofocus_pull_midway` | Focus pull from hero to far sculpture, 8 frames in. |
| `05_autofocus_pull_far` | Pull finished. Sculpture sharp, hero soft. |
| `06_bokeh_5_blades_cats_eye` | 5 blade aperture, cat's-eye 0.9. Lights are pentagons. |
| `07_bokeh_anamorphic_2x` | 2x anamorphic. Wider view, tall oval bokeh. |
| `08_manual_overexposed` | f/2.8 1/48 s ISO 100, EV 8.6, 3.3 stops over. Manual mode follows the numbers. |
| `09_auto_exposure_spot` | Same camera numbers, auto exposure with a spot meter. Brightness recovered. |
| `10_iso_6400_grain` | f/8 1/3840 s ISO 6400. Same EV as shot 02, with heavy grain. |

## Numbers

Measured on the RTX 4080 box with `ocak/shot_stats.py` at 1280x720 (center patch luma 0 to 255, noise is the standard deviation of the grain on flat ground).

| Shot | EV100 | Center luma | Noise |
|:--|--:|--:|--:|
| 01 f/1.4 1/2000 s ISO 100 | 11.9 | 79.2 | 0.80 |
| 02 f/8 1/60 s ISO 100 | 11.9 | 81.7 | 1.00 |
| 10 f/8 1/3840 s ISO 6400 | 11.9 | 81.9 | 6.73 |
| 08 f/2.8 1/48 s ISO 100 | 8.6 | 177.0 | 1.48 |
| 09 same as 08, auto exposure, spot | auto | 120.1 | 1.24 |

- Three different triples with the same EV100 land within 3 luma levels. That proves the exposure math end to end.
- ISO 6400 has 8x the grain noise of ISO 100. The grain is 0.35 stops standard deviation, capped.
- Auto exposure takes the 3.3-stop-over start (luma 177) down to 120. It aims the metered average at middle gray, 0.18.

Frame time, `--bench` at 1280x720, all ten views, wall clock, A B B A order with other agents rendering (so noisy):

| Bokeh mode | Runs (ms) |
|:--|:--|
| Gaussian | 4.4, 5.4, 5.7 |
| Polygon gather (new) | 5.3, 6.0, 4.8 |
| Hexagon (existing) | 10.2, 8.2 |

The new polygon gather costs about the same as Gaussian here and about half of the existing hex bokeh. These are wall-clock numbers, not GPU timestamps. I did not get a quiet machine for a GPU per-pass number.

Unit tests: `cargo test --release -p bevy_post_process --lib --features cine_raycast`. Result: 13 passed, 0 failed. They cover EV100 (sunny 16, one-stop steps, shutter inverse), FOV and focal length round trip, shutter fraction, circle of confusion, hyperfocal and DOF limits, lens fade with aperture, grain with ISO, focus smoothing and the middle gray constant.

## What was missing before, compared with UE5 Cine Camera and HDRP

Already in Bevy 0.20: `Exposure` (EV100), `PhysicalCameraParameters` (EV100 from f-stop, shutter, ISO), histogram `AutoExposure` with mask and curve, Gaussian and fixed hexagon DOF, `MotionBlur` (a plain shutter angle), `Bloom`, `Tonemapping`, `ChromaticAberration`, `Vignette`, `LensDistortion`.

Missing, and what I did about it:

| Gap | UE5 / HDRP has | Now |
|:--|:--|:--|
| One camera object with real units | Cine Camera, Physical Camera | `OcakCineCamera` |
| Focal length and sensor set the FOV | yes | done, horizontal fit, anamorphic aware |
| Shutter speed drives blur | shutter angle | done: shutter / frame time |
| ISO has an effect | grain | done: film grain scaled by ISO |
| Blade count shapes bokeh | yes | done (polygon gather) |
| Cat's-eye bokeh | barrel clipping | done, strength control |
| Anamorphic bokeh | anamorphism | done, squeeze factor |
| Autofocus, focus smoothing | tracking focus | done: target entity, center ray |
| Metering modes, EV bias | spot, center, mask, bias | done, aims at middle gray |
| Lens faults tied to aperture | yes | vignette and chromatic aberration fade as the lens stops down |
| Film grain | yes | new `FilmGrain` post effect |
| Foreground bleed (near blur over sharp) | yes | **not done** |
| Lens flares, ghosts, diffraction spikes | yes | not done |
| Curve-mapped exposure, ND filters, filmback presets | yes | not done |
| Focus breathing, camera shake, rolling shutter | UE5 | not done |

## Engine changes

- `bevy_post_process::cine`: component, plugin, math and tests.
- `DepthOfFieldMode::Polygon` plus `blade_count`, `blade_rotation`, `anamorphic_squeeze`, `cats_eye` on `DepthOfField`. One gather pass. Each tap is weighted by whether its own blur reaches the pixel, so sharp edges stay sharp.
- `FilmGrain` in the effect stack (same pass as vignette and aberration, no extra pass).
- Fix: a camera that loses `AutoExposure` now stops metering. Before, it kept its last exposure.
- `cine_raycast` feature on `bevy_post_process`, turned on by `mesh_picking`.

## Decided

- Decided: the cine camera lives in `bevy_post_process` and is its own plugin, so cameras that do not use it cost nothing.
- Decided: FOV uses the sensor width and the render aspect ratio (horizontal fit). A 2x anamorphic sees twice the width.
- Decided: in `Auto` mode the physical EV100 is still the pre-exposure. The meter works on top of it.
- Decided: auto exposure aims at middle gray (0.18). Bevy's stock curve aims at 1.0, which looks white.
- Decided: lens faults scale by `2^(-stops closed / 2)` from f/1.4. Looks right, not measured against a real lens.
- Decided: motion blur uses the simulated frame time. The example fixes it at 1/60 s so shots repeat on every machine.
- Decided: the example uses raster PBR, not Solari, so the depth prepass DOF needs is plain.
- Decided: I deleted my own 3.4 GB build cache on C: when the disk was full, and moved my build directory to D:.

## Unfinished

- Near-field bleed. A blurred object in front of a sharp background still has a hard outer edge.
- The gather has 192 taps at most. Huge blurs of tiny highlights can look dotted. A mip pyramid or a temporal pass would fix it.
- Cat's-eye clipping is a clean lemon shape, but the bokeh edge is noisy at 5 blades (see shot 06).
- Center-ray autofocus uses the CPU mesh ray cast. It is fine for demos, slow for huge scenes. A depth-buffer readback would scale better.
- No GPU timestamps for the new pass.
- Not wired into any product's feature list. `ocak_strategy` is unchanged.

## Best next step

Add near-field bleed to the polygon gather (one more weight term from the tap's depth and a max-CoC tile), then take GPU per-pass timings with `ocak/ab.py` once the machine is quiet.
