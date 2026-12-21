# Raster sunset shadows

The daylight preset gave the test house 41% less shadow motion error than upstream PCSS at the same light size. A separate virtual shadow prototype drew finer distant detail, with more shimmer on moving edges.

Decided: use the existing cascade stabilization, blend band, PCSS shader and contact ray march as the starting point. The scene uses generated geometry and a generated alpha mask. It needs no downloaded assets.

## Reproduce

From the repository root in PowerShell:

```powershell
$env:CARGO_BUILD_JOBS = "8"
$env:RUSTC_WRAPPER = "sccache"
cargo build --example ocak_shadows --no-default-features --features ocak,png
$bench = ".\target\debug\examples\ocak_shadows.exe"
& $bench --bench --shoot target/shadows/base
& $bench --bench --no-snap --shoot target/shadows/no-snap
& $bench --bench --no-blend --shoot target/shadows/no-blend
& $bench --bench --pcss --shoot target/shadows/soft
& $bench --bench --daylight --shoot target/shadows/daylight
python ocak/shadow_trials.py $bench
cargo test -p bevy_light --lib cascade_moves_in_whole_shadow_texels
```

With the Ocak feature enabled, a game can add the preset to a directional light and each receiving camera. One world unit is one metre.

```rust
commands.spawn((
    bevy::daylight::sun(),
    Transform::default().looking_to(Vec3::new(-0.75, -0.28, -0.45), Vec3::Y),
));
commands.spawn((Camera3d::default(), bevy::daylight::camera_shadows()));
```

The preset sets a 20,000 lux sun, four cascades from a first split at 16 m to a final split at 2,100 m, and a 20% blend band. Its PCSS size is 3. Its screen-space contact ray is 20 cm long with 5 cm assumed thickness and 12 steps. The camera component enables the required depth prepass. To diagnose acne or separated feet on a suspect surface, change one setting at a time with `--depth-bias N` or `--normal-bias N`. To vary the penumbra, use `--soft-size N`.

The yard looks over the fence at the house. The shift view translates both eye and target 2.5 cm to the right. The valley looks along the distant rows of buildings. Each view warms up for 40 frames and measures 60. The GPU frame time spans the first and last recorded GPU timestamp. The allocator reading counts live allocations reported by wgpu. Driver overhead and allocations outside that allocator are excluded.

## Native Ocak measurements

The RTX 4080 rendered all three Vulkan views at 1920 × 1080. The native cascade regression passed in isolation. Each table cell below contains two independent run medians from a serial A B B A comparison. Each median covers 180 measured frames. Other swarm jobs used the GPU during these trials.

A final Cargo build from the committed engine source reproduced all three daylight PNGs byte for byte. It measured 0.694 GPU ms in a single run and reproduced the wall motion error of 1.017. The repeated comparisons below show the timing spread.

[Download all 36 native timing and memory readings](shots/ocak-shadows/native-timings.csv).

| Comparison | A: GPU frame ms | B: GPU frame ms | A → B: wgpu allocation MiB |
| --- | ---: | ---: | ---: |
| Unsnapped → snapped, PCF | 1.066, 1.029 | 0.416, 0.832 | 135.13 → 135.13 |
| No overlap → 20% overlap, PCF | 0.371, 0.628 | 0.595, 0.538 | 135.13 → 135.13 |
| Blended PCF → upstream PCSS | 0.775, 0.890 | 0.578, 0.793 | 135.13 → 135.13 |
| Upstream PCSS → add contact rays | 0.773, 1.047 | 1.337, 1.215 | 135.13 → 143.66 |

The blend and PCSS frame times overlap across runs. Contact rays and their depth prepass added 8.53 MiB of wgpu allocations. Windows reported 506.06 MiB peak dedicated process memory without contact rays and 504.27 MiB with them. Those driver readings do not resolve the extra texture allocation.

![Native PCF yard](shots/ocak-shadows/native-yard.png)

The 16 m transition crosses the fence. Disabling overlap leaves a harder edge across the slats. In the valley, PCF blurs distant shadows and upstream PCSS preserves thinner outlines with visible steps.

![Native cascade blend on the fence](shots/ocak-shadows/native-blend.png)
![Native distant building shadows](shots/ocak-shadows/native-range.png)

The leaf and foot crops show the upstream PCSS filter. The narrower leaf shadows also pick up grain. At the figure's feet the daylight setting leaves visible speckle. Zero bias causes stripes. Exaggerated bias detaches the shadow. The outside panels of the bias strip are deliberate stress cases, captured with `--depth-bias 0 --normal-bias 0` and `--depth-bias 0.25 --normal-bias 8`.

![Native filters on leaves](shots/ocak-shadows/native-penumbra.png)
![Native filters at the character's feet](shots/ocak-shadows/native-feet.png)
![Native bias stress cases beside the default](shots/ocak-shadows/native-bias.png)

After reprojecting the same wall points, PCF gave a mean RGB change of 0.686/255 and a 95th percentile of 2.411. Upstream PCSS with contacts gave 3.186 and 16.148. Both renders used the existing stable cascades. The filter leaves a larger temporal residual even with cascade snapping.

The `--no-snap` control restores the fractional light-space offset after the engine positions each cascade. With the same PCF filter and camera movement, this raised the mean RGB change to 7.939 and the 95th percentile to 31.963. Enabling existing texel snapping reduced the mean by 91%.

![Native PCF with snapping disabled](shots/ocak-shadows/native-unsnapped-motion.png)
![Native PCF through a camera move](shots/ocak-shadows/native-motion.png)
![Native upstream daylight through a camera move](shots/ocak-shadows/native-daylight-motion.png)

The new non-temporal directional PCSS filter keeps its eight weighted taps fixed in light space. The blocker search still adjusts the sampling radius. Temporal filtering still uses its rotating pattern. At light size 10 with the new filter and contacts, the same wall's mean motion error fell from 3.186 to 0.942 and its 95th percentile from 16.148 to 3.735. The figure's foot loses most of the speckle. Some bands appear along the long ground shadow.

In a separate A B B A run, the upstream filter took 1.397 and 1.110 GPU ms per frame. The fixed filter took 1.165 and 1.870 GPU ms. Both allocated 143.66 MiB. The timing spread is too large to claim a speed change. For this isolated comparison the benchmark executable differed only in its embedded shadow shader.

With the fixed shader at light size 10, the blended PCF comparison measured 0.4905 and 2.3235 GPU ms against 0.6656 and 0.9411 for PCSS. In the contact-ray comparison, PCSS alone took 0.7342 and 0.6963 GPU ms. Adding contacts took 0.8223 and 0.8131 GPU ms and raised live allocations from 135.13 to 143.66 MiB. Peak dedicated process memory rose from 500.68 to 504.26 MiB. Contacts darken the fence crossbars but leave stippling around thin slats.

![Old and new PCSS on the figure](shots/ocak-shadows/native-kernel.png)
![Old and new PCSS on the wall](shots/ocak-shadows/native-kernel-wall.png)
![Light-space PCSS through the same camera move](shots/ocak-shadows/native-fixed-motion.png)
![Fence crossbars with and without contact rays](shots/ocak-shadows/native-contact-fence.png)

In the 268 × 118 fence crop, 20 cm rays with 5 cm assumed thickness darkened 2,558 pixels by over ten RGB levels. Shortening the rays to 10 cm with 2.5 cm thickness left only 39 such pixels. The 16 cm and 4 cm settings left 2,310 pixels and still showed stippling. The preset keeps 20 cm to pick up the crossbars. To compare in your scene, run the example with `--daylight --soft-size 10 --contact-length 0.16 --contact-thickness 0.04`.

![Fence contacts at three ray lengths and thicknesses](shots/ocak-shadows/native-contact-length.png)

Light size 10 spread the figure’s ground shadow into visible bands. Light size 0.1 left a hard edge along its length. The preset uses size 3 to keep the feet attached and soften the farther edge. With contacts, its mean wall motion error fell from upstream’s 1.725 to 1.017/255. Its 95th percentile fell from 8.574 to 4.139. Reproduce this strip with `--soft-size 0.1`, `--soft-size 3` and `--soft-size 10`.

At size 3, blended PCF measured 0.733 and 0.747 GPU ms against 0.878 and 0.939 for PCSS. In the contact-ray comparison, PCSS alone took 0.773 and 0.895 GPU ms. The full preset took 1.528 and 1.435 GPU ms and used 143.66 MiB of live wgpu allocations. PCSS alone used 135.13 MiB.

![Character shadow with three PCSS light sizes](shots/ocak-shadows/native-light-size.png)
![Upstream filter at size 3 through the camera move](shots/ocak-shadows/native-upstream-size3-motion.png)
![Final preset through the camera move](shots/ocak-shadows/native-preset-motion.png)

## Virtual pages on the RTX 4080

The standalone raster probe reads the same house, fence, ground, leaf cards and distant buildings as the native benchmark. It also accepts exported Ocak triangles. Five world-centred directional levels each expose a 16,384 × 16,384 depth map. They share 2,304 physical 128 × 128 tiles. Visible camera depth requests all four filter taps. Moving the figure invalidates pages at both its old and new positions. The design follows the page marking and cache model in [Epic’s Virtual Shadow Maps](https://dev.epicgames.com/documentation/unreal-engine/virtual-shadow-maps-in-unreal-engine?application_version=5.9).

Run these commands from the repository root with Python and OpenGL 4.3. All geometry and textures are generated for this example and use the repository license.

```powershell
python -m pip install moderngl numpy pillow
python ocak/shadow_pages.py --dense-reference --shoot target/dense-A
python ocak/shadow_pages.py --shoot target/virtual-B
python ocak/shadow_pages.py --shoot target/virtual-B2
python ocak/shadow_pages.py --dense-reference --shoot target/dense-A2
& $bench --vsm-probe --shoot target/virtual-ocak-mesh
```

At 1920 × 1080 the dense reference redrew five 2k maps in 0.137 GPU ms. The virtual map redrew zero pages in a stationary yard. In the initial version, warm page marking took 1.25–1.35 GPU ms, its raster pass 0.001 ms and its resolve 0.040 ms. The dense resolve took 0.019 ms. These are medians over 12 warm frames in each of the two runs. OpenGL timer queries cover each pass independently. They exclude the CPU page allocator and its synchronous readback.

| Change | Needed pages | Pages redrawn | Initial per-page raster GPU ms |
| --- | ---: | ---: | ---: |
| Enter the yard | 468 | 468 | 2.00–2.74 |
| Translate camera 2.5 cm | 470 | 2 | 0.002 |
| Move the figure 2 m | 469 | 4 | 0.005–0.006 |
| Switch to the valley | 1,160 | 972 | 5.93–6.02 |

Windows reported 145.57 MiB of dedicated process video memory for the dense reference and 195.79 MiB for virtual pages after the last resolve. The physical virtual atlas is 6,144 × 6,144. Before skipping repeated depth requests, a warm frame took 0.75–0.81 ms wall time for dense maps and 2.61–3.13 ms for virtual pages. Every cached image matched a full redraw at the same physical tile addresses, byte for byte.

With the sun, camera and caster fixed, the prototype now reuses the visible page set. In a separate A B B A run, repeatedly marking those pages took 2.217 and 2.138 ms per warm frame. Reuse took 0.416 and 0.384 ms. Each cached image still matched a forced full redraw. Moving the camera or figure triggers fresh marking.

Dirty tiles now clear in one instanced draw and render in a second draw. Four clip planes contain each instance within its physical tile. In a separate A B B A run, cold yard raster time fell from 1.98–2.98 to 0.305 GPU ms. For the 972-page valley change it fell from 4.48–6.33 to 0.593–0.604 GPU ms. A two-page camera update took 0.004 GPU ms in both versions. These are raster times only. Marking visible pages during a continuous 2.5 cm camera walk still took 0.88–1.03 GPU ms in two trials. At most 15 of 2,073,600 pixels changed between the old and batched rasterizers in any of the four views. Cached frames still matched forced full redraws exactly.

![Yard under the virtual shadow map](shots/ocak-shadows/vsm-yard.png)

The following pairs use the same camera, geometry, material, four-tap filter and clip coverage. The left image uses full 2k maps. The right uses 16k virtual maps. These pairs isolate the prototype's resolution advantage. The native Ocak benchmark uses view-fitted cascades and different shading.

![Alpha-cut leaf shadows on the house](shots/ocak-shadows/vsm-leaves.png)
![Fence slats](shots/ocak-shadows/vsm-fence.png)
![Character feet](shots/ocak-shadows/vsm-feet.png)
![Distant building shadows](shots/ocak-shadows/vsm-distant.png)

A camera move can change the appearance of a shadow even when every cached page is correct. The following strips project the same 51,200 points on the house wall into both views. The last panel magnifies the absolute RGB difference eight times. The 2k map gave a mean change of 0.253 on the 0–255 scale. The sharper virtual map gave 2.751. The 95th percentiles were 1.437 and 20.325 respectively. These residuals include image sampling and reprojection error. This test gives no evidence that the sharper map reduces shimmer.

![Dense-map wall after camera reprojection](shots/ocak-shadows/dense-motion.png)
![Virtual-map wall after camera reprojection](shots/ocak-shadows/vsm-motion.png)

```powershell
python ocak/shadow_motion.py target/dense-A --out target/dense-motion.png
python ocak/shadow_motion.py target/virtual-B --out target/virtual-motion.png
```

The prototype currently targets this fixture and one fixed sun. It instances the scene once per dirty page and reads page requests back to the CPU when the camera or figure moves. It has no production PBR integration, rotating-sun invalidation, streaming or animated foliage. The next step is GPU-side page allocation and per-page caster culling before considering a game default.

The `--vsm-probe` route also ran with triangles exported directly from Ocak. It rendered 468 pages on entry, one on the 2.5 cm move, four on the character move and 973 on the valley cut. Each warm cached output matched its forced redraw. The last valley raster took 0.588 GPU ms and the process used 195.79 MiB of dedicated video memory.
