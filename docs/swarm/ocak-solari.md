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

Reference capture: reference-spp-2097152. Successive-reference RGB RMSE: 0.00428.

Measured Pareto front (RMSE and GPU frame time): restir, cap4, restir-taa, bounce2-taa. The right-hand image shows cap4, the lowest RMSE within the measured baseline frame time.

![Reference, baseline and selected result for window](shots/ocak-solari/window.png)

| Preset | Runs | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Lighting ms | Frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 2 | 0.2260 | 0.1090 | 0.3098 | 0.1423 | 0.5878 | 1.0399 | 2.3096 |
| restir | 2 | 0.1350 | 0.2244 | 0.7670 | 0.1418 | 0.5883 | 1.4971 | 2.7889 |
| cap4 | 2 | 0.1412 | 0.1937 | 0.6072 | 0.1147 | 0.4716 | 1.1935 | 2.2595 |
| bounce2 | 2 | 0.2214 | 0.1127 | 0.2263 | 0.1275 | 0.5100 | 0.8637 | 2.0188 |
| cache16 | 2 | 0.2260 | 0.1089 | 0.3113 | 0.1444 | 0.5960 | 1.0516 | 2.3951 |
| taa | 2 | 0.1595 | 0.6051 | 0.3144 | 0.1469 | 0.7363 | 1.1976 | 2.5180 |
| restir-taa | 2 | 0.0819 | 0.8478 | 0.7854 | 0.1490 | 0.5862 | 1.5206 | 2.8636 |
| bounce2-taa | 2 | 0.1583 | 0.6113 | 0.1075 | 0.0584 | 0.2529 | 0.4188 | 1.0977 |
| cache16-taa | 2 | 0.1582 | 0.6058 | 0.3103 | 0.1418 | 0.5903 | 1.0424 | 2.3818 |

## Panels

Reference capture: reference-spp-32768. Successive-reference RGB RMSE: 0.00411.

Measured Pareto front (RMSE and GPU frame time): taa, restir-taa. The right-hand image shows restir-taa, the lowest RMSE within the measured baseline frame time.

![Reference, baseline and selected result for panels](shots/ocak-solari/panels.png)

| Preset | Runs | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Lighting ms | Frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 2 | 0.1370 | 0.1303 | 0.0783 | 0.0282 | 0.1382 | 0.2447 | 0.7281 |
| restir | 2 | 0.0768 | 0.3355 | 0.2381 | 0.0241 | 0.1167 | 0.3789 | 0.9641 |
| cap4 | 2 | 0.0756 | 0.3240 | 0.4029 | 0.0471 | 0.2432 | 0.6932 | 1.3798 |
| bounce2 | 2 | 0.1343 | 0.1374 | 0.0609 | 0.0256 | 0.1193 | 0.2058 | 0.6886 |
| cache16 | 2 | 0.1370 | 0.1310 | 0.0681 | 0.0241 | 0.1050 | 0.1971 | 1.2221 |
| taa | 2 | 0.0467 | 0.7979 | 0.0451 | 0.0169 | 0.0732 | 0.1352 | 0.4675 |
| restir-taa | 2 | 0.0292 | 0.9354 | 0.1213 | 0.0174 | 0.0722 | 0.2109 | 0.5509 |
| bounce2-taa | 2 | 0.0469 | 0.8001 | 0.1295 | 0.0548 | 0.2545 | 0.4388 | 1.0916 |
| cache16-taa | 2 | 0.0466 | 0.7979 | 0.0425 | 0.0154 | 0.0655 | 0.1234 | 1.0235 |

## Metal

Reference capture: reference-spp-65536. Successive-reference RGB RMSE: 0.00437.

Measured Pareto front (RMSE and GPU frame time): bounce2, bounce2-taa, cache16-taa. The right-hand image shows bounce2-taa, the lowest RMSE within the measured baseline frame time.

![Reference, baseline and selected result for metal](shots/ocak-solari/metal.png)

| Preset | Runs | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Lighting ms | Frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 2 | 0.1291 | 0.1553 | 0.2243 | 0.0794 | 0.3666 | 0.6702 | 1.4305 |
| restir | 2 | 0.1074 | 0.2649 | 0.6026 | 0.0799 | 0.3907 | 1.0732 | 1.8852 |
| cap4 | 2 | 0.1074 | 0.2628 | 0.5053 | 0.0251 | 0.2033 | 0.7337 | 1.1853 |
| bounce2 | 2 | 0.1143 | 0.1964 | 0.0374 | 0.0184 | 0.0850 | 0.1408 | 0.4772 |
| cache16 | 2 | 0.1293 | 0.1548 | 0.0666 | 0.0271 | 0.2012 | 0.2949 | 1.0286 |
| taa | 2 | 0.0581 | 0.8014 | 0.0666 | 0.0251 | 0.1464 | 0.2381 | 0.7992 |
| restir-taa | 2 | 0.0528 | 0.8594 | 0.6175 | 0.0845 | 0.4613 | 1.1633 | 1.9645 |
| bounce2-taa | 2 | 0.0519 | 0.8302 | 0.0932 | 0.0394 | 0.1828 | 0.3154 | 0.8663 |
| cache16-taa | 2 | 0.0581 | 0.8012 | 0.0476 | 0.0179 | 0.0753 | 0.1408 | 0.4982 |

## Limits and next step

Decided: keep the current lighting defaults until matched runs confirm a repeatable gain across all three views. These measurements cover static cameras at low resolution. Camera motion, HDR output and vendor ray reconstruction are unmeasured.
