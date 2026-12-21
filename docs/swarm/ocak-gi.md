# Diffuse bounce lighting without hardware ray tracing

Ocak can light a raster room from an emissive mesh or reflected sunlight using a software-updated irradiance volume.

## What to use

Add `SoftwareProbePlugin` after the renderer, or select `RealismPlugin::RasterProbes` for the daylight preset. Spawn one probe volume, scale it to cover the receiving surfaces, and tag the meshes that contribute light or block it. Other meshes in the volume receive light automatically.

```rust
use bevy::{pbr::software_probes::*, prelude::*};

fn room(mut commands: Commands, mut images: ResMut<Assets<Image>>) {
    commands.spawn((
        SoftwareProbeVolume::room(&mut images),
        Transform::from_xyz(0., 2., 0.).with_scale(Vec3::new(8.02, 4.02, 8.02)),
    ));
}
```

Add `ProbeGeometry::Box { half_size: Vec3::splat(0.5) }` to a unit cube, or `ProbeGeometry::Ellipsoid { radii: Vec3::ONE }` to a unit sphere. Dimensions are local. Hierarchy transforms, diffuse color, metallic fraction, emissive color and the brightest directional light are read each update. Supply physically scaled linear emissive radiance. Use `emissive_exposure_weight: 1.` for the visible emitter to follow camera exposure.

## Choice

Decided: keep Bevy's three filtered texture samples per shaded pixel. Update one slice of its irradiance volume in compute each frame. Simple artist-authored occluders give a small room a cheap world-space lighting representation, including emitters outside the camera view.

Bevy already has irradiance volumes for baked directional diffuse light, local reflection probes and environment maps for image-based lighting, screen-space ambient occlusion for contact darkening, and screen-space reflections for visible glossy detail. The missing piece for this approach was an in-engine source of changing irradiance.

Lumen combines screen traces with a world-space representation and a cache of surface material. Godot SDFGI traces a distance field. VoxelGI and Brixelizer also invest in scene representation. DDGI stores visibility as well as irradiance at probes. This implementation traces boxes and ellipsoids directly, keeps a temporal average, and reuses the existing six-direction ambient-cube atlas. It omits distance moments, probe relocation, SDF construction and screen-space GI. [Lumen](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine) · [Godot SDFGI](https://docs.godotengine.org/en/stable/tutorials/3d/global_illumination/using_sdfgi.html) · [DDGI](https://jcgt.org/published/0008/02/01/) · [Brixelizer](https://gpuopen.com/fidelityfx-brixelizer/).

## Reproduce

From the repository root in PowerShell, with Python, NumPy and Pillow installed:

```powershell
$env:CARGO_BUILD_JOBS='6'
$env:RUSTC_WRAPPER='sccache'
cargo build --example ocak_gi --no-default-features --features ocak,png
$exe='target/debug/examples/ocak_gi.exe'
git fetch origin swarm/ocak-solari
python ocak/gi_compare.py $exe target/gi-vulkan
$env:WGPU_BACKEND='dx12'
& $exe --scene panels --frames 96 --bench --shoot target/gi-dx12
$env:WGPU_BACKEND='vulkan'
& $exe --reference --frames 128 --bench --shoot target/gi-path
```

Each raster run disables the ray-query device feature and checks the resulting device. The switch `--solari` selects the stock realtime ray tracer. The switch `--reference` runs the hardware path tracer. The comparison script uses the reference harness's converged 320 × 192 PNGs from commit `f3a1d6c7d`. All captures use the same procedural room, camera, projection, exposure and display transform. The sun uses raster shadow maps in the two raster runs. No downloaded scene assets are needed.

```powershell
cargo build --example ocak_realism --no-default-features --features ocak,png
target/debug/examples/ocak_realism.exe --probes --bench --shoot target/daylight-probes
```

## Limits

The default 12 × 6 × 12 grid updates over 12 frames. Each probe integrates 256 directions per refresh and keeps up to 12 sweeps of effective history. Fast lighting changes lag. Trilinear interpolation can leak across walls, and probes inside solid meshes can darken nearby surfaces. Each ray tests all tagged proxies. Large scenes need a spatial index, tighter update budgets, and visibility-aware interpolation. Metal receives no diffuse bounce from this method. Its reflections need a separate specular solution.

## Reference-room results

RTX 4080, Vulkan, NVIDIA 610.88. Lower RMSE means closer to the converged path-traced image. Values use displayed RGB in [0,1] at 320 by 192. Each entry gives RMSE followed by median GPU frame time in milliseconds. The last column is a separate short path-traced run for a timing comparison. The reference image itself comes from the converged run.

| Room and capture | No GI | Software probes | Stock Solari | Short path trace |
| --- | ---: | ---: | ---: | ---: |
| [Window](shots/ocak-gi/window.png) | .3394 / 1.29 | .0839 / 1.79 | .2271 / 2.84 | .0950 / 1.72 |
| [Emissive panels](shots/ocak-gi/panels.png) | .3512 / .62 | .0626 / 1.24 | .1360 / 2.54 | .0424 / 1.72 |
| [Polished metal](shots/ocak-gi/metal.png) | .3070 / .66 | .1745 / 1.23 | .1289 / 2.53 | .0616 / 1.81 |

Each strip shows no GI, software probes, stock Solari and the converged reference. Probes reduce error by 75%, 82% and 43% respectively. Stock Solari preserves reflections in the metal room. It also shows substantial noise with these settings. The Solari team's separately tuned renderer has additional filtering options.

All captures had 64 warmup frames. The window had 192 further updates. Panels used 192 for raster and probes, and 96 for Solari. Metal used 128 for raster and probes, and 96 for Solari. The short path traces used 128 further updates each. For the DX12 cross-check the emissive room ran with ray queries disabled, scored .0615 RMSE and took 1.18 ms GPU, including .49 ms for the probe update. A separate GPU readback test moved an emitter from left to right. Mean upward red irradiance on the two halves changed from 812 / 111 to 233 / 689 on both APIs.

At 1920 by 1080 the window room took 1.70, 3.49, 3.52 and 1.98 ms in the no-GI, probes, probes, no-GI sequence. Adding GI cost 1.67 ms on average, including .72 ms for the probe update. The complete lit frame averaged 3.51 ms.

The next step is a local reflection capture for polished materials. The metal-room strip shows exactly where diffuse-only lighting loses the floor and sphere reflections. Performance on integrated GPUs and Apple Silicon remains unmeasured.


The daylight preset rendered both 640 by 360 views with Solari inactive. The arcade becomes darker under the roof. The probe tracer currently treats rays escaping to the sky as black, so the outdoor preset can underlight shade. [Daylight comparison](shots/ocak-gi/daylight.png).

At 1080p the metal room added 0.74 ms per frame and averaged 2.34 ms with probes. The emissive room added 0.74 ms and averaged 2.25 ms with probes in a second complete A B B A run. Its first sequence included an anomalously short 0.32 ms whole frame. Both sequences are retained in the [raw GPU timings](shots/ocak-gi/vulkan-1080p.csv). Across these three rooms the added cost stayed below 3 ms. The window room exceeded 3 ms for the complete frame.
