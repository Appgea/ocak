# Solari against the path tracer

Three fixed views compare real-time lighting with the engine’s path tracer. The global defaults remain unchanged.

## Run the comparison

From the repository root in PowerShell, with Vulkan ray queries, Python, NumPy and Pillow available:

```powershell
$env:CARGO_BUILD_JOBS='6'
$env:RUSTC_WRAPPER='sccache'
cargo build --example solari_reference --no-default-features --features ocak,png
python ocak/solari_sweep.py target/debug/examples/solari_reference.exe target/solari-measure
```

For a single capture, run:

```powershell
target/debug/examples/solari_reference.exe --scene window --bench --shoot target/window --frames 128
```

## Method

RTX 4080, Vulkan, NVIDIA driver 610.88. All scenes are procedural. Each offscreen camera renders 320 × 192 pixels. Real-time shots follow 64 startup updates and 128 measurement updates. References use the same camera, exposure and display transform. RMSE compares normalized sRGB channels. SSIM averages disjoint 8 × 8 luma windows. Lower RMSE and higher SSIM are better.

Times use GPU timestamp queries. Each cell averages the available runs’ trailing medians. Lighting time sums presampling, world-cache and shading passes. GPU frame time also includes postprocessing. Runs use forward then reverse preset order. Other work shares the GPU.

The baseline disables ReSTIR, caps confidence at 8, traces up to 3 bounces and requests 32 direct samples per world-cache update. Each preset changes only its named settings. Cap 4 enables ReSTIR. TAA uses the engine’s temporal anti-aliasing pass.

## Window

Reference capture: reference-spp-32768. Successive-reference RGB RMSE: 0.01805.

Measured Pareto front (RMSE and GPU frame time): restir, cap4, bounce2, restir-taa. The right-hand image shows cap4, the lowest RMSE within the measured baseline frame time.

![Reference, baseline and selected result for window](shots/ocak-solari/window.png)

| Preset | Runs | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Lighting ms | Frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 2 | 0.2258 | 0.1093 | 0.3098 | 0.1423 | 0.5878 | 1.0399 | 2.3096 |
| restir | 2 | 0.1355 | 0.2164 | 0.7670 | 0.1418 | 0.5883 | 1.4971 | 2.7889 |
| cap4 | 2 | 0.1416 | 0.1892 | 0.6072 | 0.1147 | 0.4716 | 1.1935 | 2.2595 |
| bounce2 | 2 | 0.2213 | 0.1126 | 0.2263 | 0.1275 | 0.5100 | 0.8637 | 2.0188 |
| cache16 | 2 | 0.2259 | 0.1092 | 0.3113 | 0.1444 | 0.5960 | 1.0516 | 2.3951 |
| taa | 2 | 0.1593 | 0.5228 | 0.3144 | 0.1469 | 0.7363 | 1.1976 | 2.5180 |
| restir-taa | 2 | 0.0829 | 0.7079 | 0.7854 | 0.1490 | 0.5862 | 1.5206 | 2.8636 |
| cache16-taa | 2 | 0.1581 | 0.5228 | 0.3103 | 0.1418 | 0.5903 | 1.0424 | 2.3818 |

## Panels

Reference capture: reference-spp-8192. Successive-reference RGB RMSE: 0.01939.

Measured Pareto front (RMSE and GPU frame time): restir, cap4, bounce2. The right-hand image shows bounce2, the lowest RMSE within the measured baseline frame time.

![Reference, baseline and selected result for panels](shots/ocak-solari/panels.png)

| Preset | Runs | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Lighting ms | Frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 1 | 0.1372 | 0.1292 | 0.0901 | 0.0317 | 0.1444 | 0.2662 | 0.7588 |
| restir | 1 | 0.0772 | 0.3309 | 0.2744 | 0.0307 | 0.1434 | 0.4485 | 1.0322 |
| cap4 | 1 | 0.0759 | 0.3201 | 0.5970 | 0.0645 | 0.3512 | 1.0127 | 1.8657 |
| bounce2 | 1 | 0.1345 | 0.1365 | 0.0399 | 0.0164 | 0.0758 | 0.1321 | 0.4372 |
| cache16 | 1 | 0.1370 | 0.1304 | 0.0922 | 0.0317 | 0.1423 | 0.2662 | 0.9155 |

## Metal

Reference capture: reference-1024. Successive-reference RGB RMSE: 0.02758.

Measured Pareto front (RMSE and GPU frame time): default. The right-hand image shows default, the lowest RMSE within the measured baseline frame time.

![Reference, baseline and selected result for metal](shots/ocak-solari/metal.png)

| Preset | Runs | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Lighting ms | Frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 1 | 0.1315 | 0.1459 | 0.4065 | 0.1413 | 0.6513 | 1.1991 | 2.3931 |

## Limits and next step

Decided: keep the current lighting defaults until matched runs confirm a repeatable gain across all three views. These measurements cover static cameras at low resolution. Camera motion, HDR output and vendor ray reconstruction are unmeasured.
