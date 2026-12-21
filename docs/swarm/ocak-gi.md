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
$env:CARGO_BUILD_JOBS='8'
$env:RUSTC_WRAPPER='sccache'
cargo build --example ocak_gi --no-default-features --features ocak,png
$exe='target/debug/examples/ocak_gi.exe'
python ocak/gi_compare.py $exe target/gi-vulkan
python ocak/gi_compare.py $exe target/gi-dx12 --backend dx12
```

Each raster run disables the ray-query device feature and checks the resulting device. The switch `--solari` selects the stock realtime ray tracer. The switch `--reference` runs the hardware path tracer. The comparison script uses the reference harness's converged 320 × 192 PNGs from commit `f3a1d6c7d`. All captures use the same procedural room, camera, projection, exposure and display transform. The sun uses raster shadow maps in the two raster runs. No downloaded scene assets are needed.

```powershell
cargo build --example ocak_realism --no-default-features --features ocak,png
target/debug/examples/ocak_realism.exe --probes --bench --shoot target/daylight-probes
```

## Limits

The default 12 × 6 × 12 grid updates over 12 frames. Each probe integrates 256 directions per refresh and keeps up to 12 sweeps of effective history. Fast lighting changes lag. Trilinear interpolation can leak across walls, and probes inside solid meshes can darken nearby surfaces. Each ray tests all tagged proxies. Large scenes need a spatial index, tighter update budgets, and visibility-aware interpolation. Metal receives no diffuse bounce from this method. Its reflections need a separate specular solution.

