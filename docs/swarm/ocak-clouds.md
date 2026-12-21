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

These captures came from Ocak's 1920 × 1080 render target and were reduced to 960 × 540 for this report. With the original 400 × 200 sky texture, the cloud-versus-clear RMS pixel difference was 26.8, 31.0, 58.6 and 66.4 respectively on an 8-bit RGB scale.

## Timing

On the RTX 4080 Vulkan backend, the first 400 × 200 sky texture test returned GPU frame medians of 10.40, 9.08, 7.43 and 11.08 ms in clear, cloudy, cloudy and clear order. The atmosphere lookup pass took 2.42, 2.43, 1.74 and 2.48 ms. Concurrent jobs made the whole-frame result too noisy to establish the cloud cost. The next measurement compares the larger sky texture per view.

## Limits

The cloud layer follows a locally flat surface. Only the first directional light casts cloud shadows. Cloud interiors use an approximate partial shadow column. Distant cloud edges in the original sky texture look soft in a 1080p frame.
