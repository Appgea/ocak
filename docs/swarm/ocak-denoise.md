# Solari denoising

A camera can now filter noisy ray-traced light before tonemapping without DLSS.

Set `SolariLighting { denoise: true, ..default() }` on the camera. The switch works with and without ReSTIR. Each enabled view owns its history. A resolution change recreates it. The camera's existing `reset` flag discards it. DLSS Ray Reconstruction takes precedence on cameras that use it.

## See it

Run from the repository root in PowerShell. The bench uses a procedural scene, NumPy and Pillow. The offscreen image captures and GPU timings come from the reference harness by `swarm/ocak-solari`.

```powershell
$env:CARGO_BUILD_JOBS = '8'
$env:RUSTC_WRAPPER = 'sccache'
$env:WGPU_BACKEND = 'vulkan'
cargo build --example solari_reference --no-default-features --features ocak,png
$exe = '.\target\debug\examples\solari_reference.exe'
python ocak/denoise_bench.py $exe target/denoise-window
python ocak/denoise_bench.py $exe target/denoise-metal --scene metal --restir-taa --quality-only
```

The room tests raw Solari. The metal floor tests the same ReSTIR and temporal anti-aliasing choices as the daylight preset. Quality captures use 320 × 192 pixels, 64 warmup updates and 128 measurement updates. The path tracer requests 16 paths per pixel on each of the 128 updates after reset. Reference RMSE measures RGB differences in normalized display sRGB. Static RMSE compares two consecutive captures in one process. Lower is better for both.

## What changed

Solari's world cache already accumulates indirect light. Optional ReSTIR reuses light samples across frames and neighbors. Both lighting paths finish by adding emission and writing exposed radiance to the HDR view target. The filter runs immediately after that write.

The temporal pass removes emission and divides by a floored albedo. Motion vectors locate the previous pixel. World-space tangent-plane distance and normal agreement reject incompatible history. Neighbor luminance and running variance limit the old signal before a blend of up to 40 frames. The spatial pass weights a five-by-five binomial kernel by plane distance, normals and luminance variance. It reapplies albedo and emission after filtering. Two RGBA32Uint images cost about 63.3 MiB per enabled 1080p view.

The variance-guided filter follows [Schied et al.](https://research.nvidia.com/publication/2017-07_spatiotemporal-variance-guided-filtering-real-time-reconstruction-path-traced). The material demodulation and geometry checks draw on [NVIDIA's denoiser guidance](https://github.com/NVIDIA-RTX/NRD). The local reprojection bounds draw on [AMD's FidelityFX Denoiser](https://gpuopen.com/manuals/fidelityfx_sdk/techniques/denoiser/). The shader is an original implementation.

## Measured on the RTX 4080

| Fixed view | Reference RMSE, off → on | Consecutive-frame RMSE, off → on |
| --- | --- | --- |
| Sunlit room | 0.22552 → 0.05724 | 0.22587 → 0.00507 |
| Metal floor with ReSTIR and TAA | 0.05599 → 0.02909 | 0.00672 → 0.00083 |

The sunlit wall retains some fine grain, but the large bright flecks disappear. The metal floor keeps its reflection boundary. Inspect the corresponding crops at native size.

| View | Before | After | Path-traced reference |
| --- | --- | --- | --- |
| Sunlit room | ![Before](shots/ocak-denoise/before.png) | ![After](shots/ocak-denoise/after.png) | ![Reference](shots/ocak-denoise/reference.png) |
| Metal floor | ![Before](shots/ocak-denoise/metal-before.png) | ![After](shots/ocak-denoise/metal-after.png) | ![Reference](shots/ocak-denoise/metal-reference.png) |

At 1920 × 1080 with ReSTIR and TAA, GPU timestamps for the two enabled runs in off/on/on/off order were 1.007 and 1.035 ms. Reproduce with:

~~~powershell
python ocak/denoise_bench.py $exe target/denoise-restir --restir-taa --timing-only
~~~

Without ReSTIR and TAA, the first pair took 4.427 and 0.429 ms. Two further pairs took 10.86–10.91 ms on the shared machine. These are timestamps for both filter passes together. End-to-end frame timings also varied too much to attribute their differences to the filter.

Decided: keep the filter opt-in. The two fixed views show lower error, but the raw lighting runs missed the 1.5 ms budget. The separate daylight courtyard build did not complete, so its appearance is unverified. Next, repeat the GPU timings on an idle card with clocks logged and test camera pans past moving foreground objects for trails.
