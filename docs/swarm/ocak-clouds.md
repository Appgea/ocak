# Volumetric clouds

Ocak has an opt-in cloud layer and four sky studies. Engine verification is pending.

Add `CloudLayer::default()` to the camera's `AtmosphereSettings.clouds` using `Some(...)`. Set coverage, cloud type, density, base altitude, thickness, seed, wind and elapsed time on the layer. The example uses keys 1–4 to switch views.

Run these commands in Git Bash from the repository root.

```bash
export CARGO_BUILD_JOBS=8 RUSTC_WRAPPER=sccache
cargo build --example ocak_clouds --no-default-features --features ocak,png
cargo run --example ocak_clouds --no-default-features --features ocak,png
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --shoot target/cloud-shots
cargo run --example ocak_clouds --no-default-features --features ocak,png -- --bench
```

Decided: use the atmosphere's sky-view lookup table so the sky and environment lighting share the same clouds. Each camera keeps its own history. After the first frame, one in four texels above the horizon gets a fresh cloud ray. A separate ground projection covers 32 km around the camera. All noise and terrain are procedural.

## Shader study

![Four isolated shader renders](shots/ocak-clouds/shader-study.png)

The RTX 4080 generated the 64³ noise volume and rendered four 768 × 432 studies with the production density and scattering shader. The test harness supplied simplified atmosphere lighting. These images verify the cloud shapes and backlighting in isolation. They do not verify Ocak's final sky, terrain shadows or temporal reconstruction.

## Still to verify

Capture the four in-engine views at 1920 × 1080. Compare GPU timestamps with clouds off, on, on and off using the same build and camera sequence. Add `--clear` to the benchmark command for the off runs. The 1.5 ms target is unverified.
