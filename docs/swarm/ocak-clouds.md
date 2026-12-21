# Volumetric clouds

Ocak renders seeded volumetric clouds, backlit edges and ground shadows in four sky studies.

Add `CloudLayer::default()` to the camera's `AtmosphereSettings.clouds` using `Some(...)`. Set coverage, cloud type, density, base altitude, thickness, seed, wind and elapsed time on the layer. The example uses keys 1–4 to switch views.

Run these commands in Git Bash from the repository root.

```bash
export CARGO_BUILD_JOBS=6 RUSTC_WRAPPER=sccache
cargo build --example ocak_clouds --no-default-features --features ocak,png
cargo run --example ocak_clouds --no-default-features --features ocak,png
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --shoot target/cloud-shots
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --bench
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --abba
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

At 1920 × 1080 with a 640 × 320 sky texture, the median added GPU frame time was **0.23 ms** across 16 paired comparisons on the RTX 4080 (Vulkan). The three passes that directly sample or build clouds added **0.22 ms** together. The aggregate met the 1.5 ms target. The golden-hour whole-frame median exceeded it.

| View | Whole frame delta | Atmosphere, sky and opaque pass delta |
| --- | ---: | ---: |
| Noon cumulus | -1.20 ms | -0.36 ms |
| Golden hour | +2.72 ms | +1.07 ms |
| Overcast | +0.58 ms | +0.36 ms |
| Through a gap | +0.08 ms | +0.08 ms |

Each view stayed fixed for four clear/cloud/cloud/clear cycles. Each block warmed up for 24 frames, then recorded 16 frames. For each cycle, subtract the mean of the two clear block medians from the mean of the two cloudy block medians. Negative differences reflect contention on this shared machine. [All 64 block medians](shots/ocak-clouds/gpu-timestamps.csv).

An earlier comparison with four separate processes gave a +1.08 ms whole-frame delta and +0.50 ms across the three affected passes. The two clear whole-frame medians varied from 1.33 to 8.54 ms in that run.

## Limits and next step

The cloud layer follows a locally flat surface. Only the first directional light casts cloud shadows. Cloud interiors use an approximate partial shadow column. The upward view has soft edges, and the timed camera and weather are stationary. Next, repeat golden hour on an idle GPU while moving the camera and wind, and check the reprojected edges for trailing.

Run the paired test with:
```bash
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --abba
```
