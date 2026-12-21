# Volumetric clouds

Ocak renders seeded volumetric clouds, backlit edges and ground shadows in four 1080p sky studies.

Add `CloudLayer::default()` to the camera's `AtmosphereSettings.clouds` using `Some(...)`. Set coverage, cloud type, density, base altitude, thickness, seed, wind and elapsed time on the layer. The example uses keys 1–4 to switch views.

Run these commands in Git Bash from the repository root.

```bash
export CARGO_BUILD_JOBS=6 RUSTC_WRAPPER=sccache
cargo build --example ocak_clouds --no-default-features --features ocak,png
cargo run --example ocak_clouds --no-default-features --features ocak,png
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --shoot target/cloud-shots
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --bench
```

Decided: use the atmosphere's sky-view lookup table so the sky and environment lighting share the same clouds. Each camera keeps its own history. After the first frame, one in four texels above the horizon gets a fresh cloud ray. A separate ground projection covers 32 km around the camera. All noise and terrain are procedural.

## Shader study

![Four isolated shader renders](shots/ocak-clouds/shader-study.png)

The RTX 4080 generated the 64³ noise volume and rendered four 768 × 432 studies with the production density and scattering shader. The test harness supplied simplified atmosphere lighting. These images verify the cloud shapes and backlighting in isolation. They do not verify Ocak's final sky, terrain shadows or temporal reconstruction.

## Engine captures

| Noon cumulus | Golden hour |
| --- | --- |
| ![Noon cumulus](shots/ocak-clouds/noon-cumulus.png) | ![Golden hour](shots/ocak-clouds/golden-hour.png) |
| **Overcast** | **Through a gap** |
| ![Overcast](shots/ocak-clouds/overcast.png) | ![Through a gap](shots/ocak-clouds/through-a-gap.png) |

Ocak captured each view at 1280 × 720 with a 640 × 320 sky texture. The committed PNGs are 896 × 504. Against clear-sky captures, RMS pixel differences were 27.3, 22.8, 38.9 and 66.2 on an 8-bit RGB scale.

## Timing

On the RTX 4080 Vulkan backend, the first 400 × 200 sky texture test returned GPU frame medians of 10.40, 9.08, 7.43 and 11.08 ms in clear, cloudy, cloudy and clear order. The atmosphere lookup pass took 2.42, 2.43, 1.74 and 2.48 ms. Concurrent jobs made the whole-frame result too noisy to establish the cloud cost. At 640 × 320 the four whole-frame medians were 1.33, 4.31, 7.72 and 8.54 ms. The average cloudy-minus-clear difference was 1.08 ms. Summing the sky, atmosphere and opaque pass medians gave a 0.50 ms difference. The upward view alone showed a 2.51 ms difference across those three passes. The large swings in the clear runs limit confidence in individual deltas.

## Limits

The cloud layer follows a locally flat surface. Only the first directional light casts cloud shadows. Cloud interiors use an approximate partial shadow column. Distant cloud edges in the original sky texture look soft in a 1080p frame.
