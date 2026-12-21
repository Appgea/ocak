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

Reference capture: reference-2048. Successive-reference RGB RMSE: 0.03487.

Measured Pareto front (RMSE and GPU frame time): restir, cap4, bounce2, taa, restir-taa. The right-hand image shows bounce2, the lowest RMSE within the measured baseline frame time.

![Reference, baseline and selected result for window](shots/ocak-solari/window.png)

| Preset | Runs | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Lighting ms | Frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 1 | 0.2253 | 0.1030 | 0.3113 | 0.1423 | 0.5857 | 1.0394 | 2.3091 |
| restir | 1 | 0.1367 | 0.1889 | 0.7680 | 0.1423 | 0.5919 | 1.5022 | 2.8058 |
| cap4 | 1 | 0.1427 | 0.1701 | 0.7823 | 0.1485 | 0.5908 | 1.5217 | 2.7976 |
| bounce2 | 1 | 0.2206 | 0.1057 | 0.2642 | 0.1495 | 0.5837 | 0.9974 | 2.2559 |
| cache16 | 1 | 0.2250 | 0.1028 | 0.3113 | 0.1423 | 0.5857 | 1.0394 | 2.3101 |
| taa | 1 | 0.1597 | 0.3803 | 0.3113 | 0.1423 | 0.5919 | 1.0455 | 2.3839 |
| restir-taa | 1 | 0.0865 | 0.4879 | 0.7875 | 0.1495 | 0.5868 | 1.5237 | 2.8641 |

## Limits and next step

Decided: keep the current lighting defaults until matched runs confirm a repeatable gain across all three views. These measurements cover static cameras at low resolution. Camera motion, HDR output and vendor ray reconstruction are unmeasured.
