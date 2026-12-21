# Solari against the path tracer

Two bounces, a 5 by 5 spatial filter and TAA gave these fresh baseline-to-candidate results: window 0.2256 to 0.0858 (2.308 to 2.450 GPU ms), panels 0.1370 to 0.0275 (1.639 to 1.613 GPU ms), metal 0.1291 to 0.0359 (2.858 to 2.134 GPU ms).

## Reproduce the comparison

Run in PowerShell from the repository root with a Vulkan ray-query GPU. The script needs Python, NumPy and Pillow.

~~~powershell
$env:CARGO_BUILD_JOBS='6'
$env:RUSTC_WRAPPER='sccache'
cargo build --example solari_reference --no-default-features --features ocak,png
$exe='target/debug/examples/solari_reference.exe'
python ocak/solari_sweep.py $exe target/solari-measure
python ocak/solari_sweep.py $exe target/solari-measure --confirm bounce2-filter2-taa
~~~

To reproduce the three linear HDR references and one real-time view, run

~~~powershell
& $exe --scene panels --frames 128 --bounces 2 --filter-radius 2 --taa --bench --shoot target/panels
& $exe --scene panels --frames 128 --samples-per-frame 256 --reference --hdr --shoot target/panels-hdr
& $exe --scene metal --frames 256 --samples-per-frame 256 --reference --hdr --shoot target/metal-hdr
& $exe --scene window --frames 8192 --samples-per-frame 256 --reference --hdr --shoot target/window-hdr
~~~

Omit `--scene` to capture all three views. The sweep writes individual images, logs, GPU pass timings, comparisons and scores to the output directory. Use `--reuse` to resume the same settings.

## Measurements

NVIDIA RTX 4080, Vulkan driver 610.88, 320 by 192 pixels. Geometry and materials are procedural. The window room receives sunlight through a left-wall opening. The second room has two emissive panels and no sun. The third uses those panels with a polished metal floor and spheres.

Real-time captures use 64 warmup updates and 128 measured updates. The path tracer resets after warmup. Each reference doubles its paths per pixel until its normalized display RGB RMSE against the preceding reference falls below 0.005. Both estimates use the same sample sequence. This measures stability under doubling. It does not bound the error against infinite samples. The PNGs use the same camera and display transform as real time. The Radiance HDR files store exposed linear RGB before tone mapping.

RMSE uses all sRGB channels in [0,1]. SSIM averages disjoint 8 by 8 luma windows, using Rec. 709 coefficients and constants 0.01 and 0.03. Lower RMSE and higher SSIM indicate a closer match.

Times are GPU timestamp measurements in milliseconds. Each cell averages two runs' trailing medians. Lighting comprises shading, light-tile presampling and world-cache updates. The frame includes rasterization, lighting and postprocessing. A zero in a filter or TAA column means that pass was disabled. Each preset ran in both directions within its collection group. Other agents shared the GPU. Small time differences may change the observed Pareto front.

The baseline disables ReSTIR, uses confidence cap 8, three bounces and 32 direct samples per cache update. Cap 4 enables ReSTIR. Cache 16 halves those direct samples. TAA uses the engine's temporal anti-aliasing. Filters 1 and 2 use 3 by 3 and 5 by 5 spatial neighborhoods before TAA. They weight nearby linear radiance by depth, material and surface normal.

## Window

The reference reached 2,097,152 paths per pixel with a successive RMSE of 0.00428. [Full PNG](shots/ocak-solari/window-reference.png) and [linear HDR](shots/ocak-solari/window-reference.hdr).

The observed Pareto front includes bounce6-taa, restir-taa, bounce2-taa, bounce2-filter2-taa, cache8-filter2-taa. The right view shows cache8-filter2-taa, the lowest-error capture within the baseline GPU frame time.

![Path tracer, default Solari and selected preset](shots/ocak-solari/window.png)

| Preset | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Spatial filter ms | TAA ms | GPU frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 0.2260 | 0.1090 | 0.3098 | 0.1423 | 0.5878 | 0.0000 | 0.0000 | 2.3096 |
| restir | 0.1350 | 0.2244 | 0.7670 | 0.1418 | 0.5883 | 0.0000 | 0.0000 | 2.7889 |
| cap4 | 0.1412 | 0.1937 | 0.6072 | 0.1147 | 0.4716 | 0.0000 | 0.0000 | 2.2595 |
| bounce2 | 0.2214 | 0.1127 | 0.2263 | 0.1275 | 0.5100 | 0.0000 | 0.0000 | 2.0188 |
| bounce6-taa | 0.1588 | 0.6045 | 0.0553 | 0.0189 | 0.1024 | 0.0000 | 0.0056 | 0.6170 |
| cache16 | 0.2260 | 0.1089 | 0.3113 | 0.1444 | 0.5960 | 0.0000 | 0.0000 | 2.3951 |
| taa | 0.1595 | 0.6051 | 0.3144 | 0.1469 | 0.7363 | 0.0000 | 0.0425 | 2.5180 |
| restir-taa | 0.0819 | 0.8478 | 0.7854 | 0.1490 | 0.5862 | 0.0000 | 0.0415 | 2.8636 |
| bounce2-taa | 0.1583 | 0.6113 | 0.1075 | 0.0584 | 0.2529 | 0.0000 | 0.0174 | 1.0977 |
| cache16-taa | 0.1582 | 0.6058 | 0.3103 | 0.1418 | 0.5903 | 0.0000 | 0.0420 | 2.3818 |
| filter1 | 0.1404 | 0.2154 | 0.2499 | 0.1219 | 0.4849 | 0.0421 | 0.0000 | 1.9656 |
| filter2 | 0.1151 | 0.2747 | 0.2150 | 0.0978 | 0.5233 | 0.0812 | 0.0000 | 2.2559 |
| bounce2-filter2-taa | 0.0868 | 0.4543 | 0.1505 | 0.0809 | 0.3384 | 0.0646 | 0.0246 | 1.6307 |
| bounce2-cache16 | 0.2220 | 0.1128 | 0.1475 | 0.0840 | 0.3410 | 0.0000 | 0.0000 | 1.4136 |
| bounce2-cache8 | 0.2221 | 0.1124 | 0.0645 | 0.0364 | 0.2171 | 0.0000 | 0.0000 | 1.2078 |
| cache8-filter2-taa | 0.0861 | 0.4479 | 0.1761 | 0.0881 | 0.5105 | 0.0662 | 0.0410 | 1.8371 |

## Panels

The reference reached 32,768 paths per pixel with a successive RMSE of 0.00411. [Full PNG](shots/ocak-solari/panels-reference.png) and [linear HDR](shots/ocak-solari/panels-reference.hdr).

The observed Pareto front includes taa, restir-taa, bounce2-filter2-taa, cache8-filter2-taa. The right view shows restir-taa, the lowest-error capture within the baseline GPU frame time.

![Path tracer, default Solari and selected preset](shots/ocak-solari/panels.png)

| Preset | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Spatial filter ms | TAA ms | GPU frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 0.1370 | 0.1303 | 0.0783 | 0.0282 | 0.1382 | 0.0000 | 0.0000 | 0.7281 |
| restir | 0.0768 | 0.3355 | 0.2381 | 0.0241 | 0.1167 | 0.0000 | 0.0000 | 0.9641 |
| cap4 | 0.0756 | 0.3240 | 0.4029 | 0.0471 | 0.2432 | 0.0000 | 0.0000 | 1.3798 |
| bounce2 | 0.1343 | 0.1374 | 0.0609 | 0.0256 | 0.1193 | 0.0000 | 0.0000 | 0.6886 |
| bounce6-taa | 0.0466 | 0.7980 | 0.3635 | 0.1039 | 0.5765 | 0.0000 | 0.0328 | 2.0710 |
| cache16 | 0.1370 | 0.1310 | 0.0681 | 0.0241 | 0.1050 | 0.0000 | 0.0000 | 1.2221 |
| taa | 0.0467 | 0.7979 | 0.0451 | 0.0169 | 0.0732 | 0.0000 | 0.0041 | 0.4675 |
| restir-taa | 0.0292 | 0.9354 | 0.1213 | 0.0174 | 0.0722 | 0.0000 | 0.0041 | 0.5509 |
| bounce2-taa | 0.0469 | 0.8001 | 0.1295 | 0.0548 | 0.2545 | 0.0000 | 0.0148 | 1.0916 |
| cache16-taa | 0.0466 | 0.7979 | 0.0425 | 0.0154 | 0.0655 | 0.0000 | 0.0041 | 1.0235 |
| filter1 | 0.0564 | 0.4483 | 0.3046 | 0.1044 | 0.5606 | 0.0362 | 0.0000 | 2.0204 |
| filter2 | 0.0456 | 0.5762 | 0.4372 | 0.1500 | 0.6820 | 0.1167 | 0.0000 | 2.6752 |
| bounce2-filter2-taa | 0.0273 | 0.8140 | 0.2033 | 0.0778 | 0.3891 | 0.0639 | 0.0241 | 1.5795 |
| bounce2-cache16 | 0.1343 | 0.1379 | 0.2842 | 0.1254 | 0.6410 | 0.0000 | 0.0000 | 2.4105 |
| bounce2-cache8 | 0.1344 | 0.1375 | 0.2852 | 0.1213 | 0.7183 | 0.0000 | 0.0000 | 2.3854 |
| cache8-filter2-taa | 0.0267 | 0.8173 | 0.4470 | 0.1541 | 1.0552 | 0.1157 | 0.0604 | 3.3925 |

## Metal

The reference reached 65,536 paths per pixel with a successive RMSE of 0.00437. [Full PNG](shots/ocak-solari/metal-reference.png) and [linear HDR](shots/ocak-solari/metal-reference.hdr).

The observed Pareto front includes bounce2, bounce2-taa, cache16-taa, filter2, cache8-filter2-taa. The right view shows filter2, the lowest-error capture within the baseline GPU frame time.

![Path tracer, default Solari and selected preset](shots/ocak-solari/metal.png)

| Preset | RMSE | SSIM | Shade ms | Presample ms | Cache ms | Spatial filter ms | TAA ms | GPU frame ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| default | 0.1291 | 0.1553 | 0.2243 | 0.0794 | 0.3666 | 0.0000 | 0.0000 | 1.4305 |
| restir | 0.1074 | 0.2649 | 0.6026 | 0.0799 | 0.3907 | 0.0000 | 0.0000 | 1.8852 |
| cap4 | 0.1074 | 0.2628 | 0.5053 | 0.0251 | 0.2033 | 0.0000 | 0.0000 | 1.1853 |
| bounce2 | 0.1143 | 0.1964 | 0.0374 | 0.0184 | 0.0850 | 0.0000 | 0.0000 | 0.4772 |
| bounce6-taa | 0.0610 | 0.7971 | 0.5622 | 0.1516 | 0.6804 | 0.0000 | 0.0420 | 2.7295 |
| cache16 | 0.1293 | 0.1548 | 0.0666 | 0.0271 | 0.2012 | 0.0000 | 0.0000 | 1.0286 |
| taa | 0.0581 | 0.8014 | 0.0666 | 0.0251 | 0.1464 | 0.0000 | 0.0067 | 0.7992 |
| restir-taa | 0.0528 | 0.8594 | 0.6175 | 0.0845 | 0.4613 | 0.0000 | 0.0256 | 1.9645 |
| bounce2-taa | 0.0519 | 0.8302 | 0.0932 | 0.0394 | 0.1828 | 0.0000 | 0.0108 | 0.8663 |
| cache16-taa | 0.0581 | 0.8012 | 0.0476 | 0.0179 | 0.0753 | 0.0000 | 0.0046 | 0.4982 |
| filter1 | 0.0611 | 0.4786 | 0.4357 | 0.1459 | 0.6810 | 0.0508 | 0.0000 | 2.6015 |
| filter2 | 0.0496 | 0.6096 | 0.1331 | 0.0481 | 0.2724 | 0.0342 | 0.0000 | 1.1453 |
| bounce2-filter2-taa | 0.0361 | 0.8324 | 0.3128 | 0.1388 | 0.7557 | 0.1069 | 0.0512 | 2.8078 |
| bounce2-cache16 | 0.1143 | 0.1956 | 0.1915 | 0.0794 | 0.3671 | 0.0000 | 0.0000 | 1.4479 |
| bounce2-cache8 | 0.1144 | 0.1954 | 0.3410 | 0.1449 | 0.6154 | 0.0000 | 0.0000 | 2.3813 |
| cache8-filter2-taa | 0.0328 | 0.8163 | 0.4362 | 0.1413 | 0.6164 | 0.1161 | 0.0430 | 2.6685 |

## Repeatability

Fresh holdout captures ran in baseline, candidate, candidate, baseline order. Each cell averages the two runs for the named preset. The sweep and holdout use independent GPU timings. A machine interruption split the last metal holdout between the two candidate captures. The final candidate and baseline ran after recovery, so interpret that timing pair with extra caution.

| Scene | Candidate | Baseline RMSE | Candidate RMSE | Baseline frame ms | Candidate frame ms |
|---|---|---:|---:|---:|---:|
| window | bounce2-cache16 | 0.2256 | 0.2214 | 2.2963 | 2.2574 |
| panels | bounce2-cache16 | 0.1371 | 0.1342 | 1.6492 | 1.6497 |
| metal | bounce2-cache16 | 0.1292 | 0.1143 | 2.4381 | 2.3900 |
| window | bounce2-cache8 | 0.2262 | 0.2221 | 2.3127 | 0.8100 |
| panels | bounce2-cache8 | 0.1371 | 0.1343 | 1.5002 | 2.3982 |
| metal | bounce2-cache8 | 0.1292 | 0.1144 | 2.1396 | 2.3711 |
| window | bounce2-filter2-taa | 0.2256 | 0.0858 | 2.3081 | 2.4499 |
| panels | bounce2-filter2-taa | 0.1370 | 0.0275 | 1.6389 | 1.6133 |
| metal | bounce2-filter2-taa | 0.1291 | 0.0359 | 2.8580 | 2.1335 |
| window | bounce2 | 0.2261 | 0.2215 | 2.5518 | 2.4054 |
| panels | bounce2 | 0.1371 | 0.1345 | 3.2645 | 3.2712 |
| metal | bounce2 | 0.1292 | 0.1146 | 3.0423 | 2.4305 |

[Individual sweep captures and scores](shots/ocak-solari/sweep.csv) and [individual GPU pass times](shots/ocak-solari/passes.csv).

## Limits and next step

The polished floor below the large sphere remains too dark. At x=103 through 120 and y=166 through 175 in the original metal PNG, the mean red channel was 0.214 for the path tracer, 0.012 for default Solari and 0.010 at six bounces with TAA in the forward run. Raising the bounce limit did little for this reflection.

Decided: keep the current lighting defaults. The sweep covers three static cameras at low resolution. The spatial filter is available in the example. Two bounces and 16 cache samples reduced the sum of the three lighting passes in the independent holdout: 1.039 to 0.999 ms in the window room, 0.767 to 0.712 ms for panels, and 1.212 to 1.124 ms for metal. The panels' whole-frame time was effectively tied. Camera motion, disocclusion and full-resolution cost are unfinished. Next, repeat the best settings at game resolution during a camera pan and measure temporal flicker together with GPU frame time.
