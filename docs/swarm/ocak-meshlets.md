# Coastal meshlets

The RTX 4080 rendered a 103,291,680-source-triangle rock field at 1080p in 6.29 and 8.06 ms per frame on Vulkan. Both measured averages met the 16.67 ms budget for 60 fps.

![Coastal rock field](shots/ocak-meshlets/field.png)

## What you can run

Bake a CC0 scan into a native meshlet asset, place 80 instances in a scene, and compare two cameras against whole-patch LODs. Both renderers use the same transforms, 1K texture, 22,000-lux sun and ambient light. The grid exposes the scan boundaries and gaps. It is a geometry test scene.

The source scan has 1,291,146 triangles. Both conventional LODs were generated from it, with 129,113 and 21,569 triangles. Conventional rendering uses the full mesh within 8 m of each patch origin, the middle LOD within 24 m and the far LOD beyond that. The native meshlet bake is 33,985,158 bytes. All instances share the asset. The source count includes distant and hidden triangles.

Decided: use one shared scan and identical cameras so each renderer faces the same geometry. The scan comes from Rob Tuytel and Rico Cilliers. [Poly Haven scan](https://polyhaven.com/a/coast_land_rocks_02) | [CC0 license](https://polyhaven.com/license)

## Reproduce on Windows

From the repository root, with Rust, MSVC, sccache, Python, Pillow and Node.js available, run the following in PowerShell. These measurements used release builds with the PBR crate at optimization level 1 to fit shared system memory. GPU shader sources were identical in both modes.

```powershell
$env:CARGO_BUILD_JOBS = '6'
$env:RUSTC_WRAPPER = 'sccache'
python ocak/meshlets/prepare.py --fetch-only
$scan = 'assets/ocak_meshlets/coast_land_rocks_02'
npx --yes gltfpack@1.3.0 -i "$scan.gltf" -o assets/ocak_meshlets/mid.glb -noq -si 0.1
npx --yes gltfpack@1.3.0 -i "$scan.gltf" -o assets/ocak_meshlets/far.glb -noq -si 0.01
cargo build --config profile.release.package.bevy_pbr.opt-level=1 --release --no-default-features --features ocak,meshlet,meshlet_processor,png --example bake_meshlet --example coastal_meshlets
target/release/examples/bake_meshlet.exe "$scan.gltf" "$scan.meshlet_mesh"
python ocak/meshlets/compare.py vulkan
```

The comparison writes two 1920 by 1080 PNGs and a timestamp log per run under target/coastal-comparison/vulkan. For a standard build, prepare.py without arguments also downloads, simplifies and bakes the source in one command.

## RTX 4080 results

Windows 11, NVIDIA driver 610.88, Vulkan. Each camera warmed up for 32 frames and sampled 60 frames. Runs were sequential. GPU numbers are medians, in milliseconds. Wall time includes a blocking device poll each frame. Averages do not establish a minimum frame rate.

| Run order | Field GPU | Detail GPU | Mean wall time across both views |
|---|---:|---:|---:|
| Regular A | 1.028 | 1.033 | 8.499 |
| Meshlet A | 0.771 | 1.337 | 6.289 |
| Meshlet B | 0.769 | 0.870 | 8.062 |
| Regular B | 0.586 | 1.274 | 8.072 |

Meshlet B pass medians, in GPU milliseconds:

| View | First cull | Second cull | First raster | Second raster | Resolve |
|---|---:|---:|---:|---:|---:|
| Field | 0.112 | 0.057 | 0.211 | 0.026 | 0.030 |
| Detail | 0.120 | 0.058 | 0.265 | 0.026 | 0.037 |

wgpu reported 183.4 MiB allocated for meshlets and 142.3 MiB for conventional LODs. Each reserved 512 MiB. In separate Vulkan runs, Windows GPU Process Memory counters sampled about every 100 ms showed peak dedicated memory of 505.9 MiB for each renderer on the active adapter. Run-to-run variation prevents a clear overall speed ranking.

## What changes in the picture

![Meshlet close view](shots/ocak-meshlets/detail.png)

The pairs below are native-resolution crops. Conventional LODs are on the left and meshlets on the right. The foreground rock in the field crop has a smoother top and fewer recesses on the left. Small ridges remain distinct on the right. Both renderers keep substantial detail near the camera.

![Field crop, regular at left and meshlets at right](shots/ocak-meshlets/field-crop.png)
![Close crop, regular at left and meshlets at right](shots/ocak-meshlets/detail-crop.png)

Each crop is 224 by 160 pixels per side. The crops start at (240,592) in the field and (48,304) in the detail view. They were selected for high pixel difference. They show local differences rather than a whole-image quality score.

## Backend checks

The stock meshlet example rendered both rows of bunnies, cluster colors and directional shadows on Vulkan at 1280 by 720.

![Stock example on Vulkan](shots/ocak-meshlets/stock-vulkan.png)

DX12 selected the same RTX 4080 using the Windows SDK DXC compiler. Initialization failed at binding 7 of the meshlet raster layout. wgpu reported "Atomic access to storage textures with format R64Uint is not supported." A supported DX12 visibility-buffer path is still needed. The conventional LOD scene did render on DX12 at 1080p. A single run gave 0.319 ms field and 0.725 ms close-view GPU medians, with a 5.583 ms mean wall time.

The full-daylight sun and shadow maps also rendered both views on Vulkan.

![Daylight with directional shadows](shots/ocak-meshlets/daylight.png)

The Solari test uses one shared far-LOD mesh for secondary rays. Correcting the meshlet material binding removed a GPU validation error. Conventional meshes showed shaded rocks with Solari. Native meshlets produced a nearly uniform blue view, so that run supplies no performance result.

To repeat the lighting checks after building, run these separately.

```powershell
$env:WGPU_BACKEND = 'vulkan'
$env:BEVY_ASSET_ROOT = $PWD.Path
target/release/examples/coastal_meshlets.exe --daylight --shoot target/daylight
target/release/examples/coastal_meshlets.exe --solari --shoot target/meshlet-solari
target/release/examples/coastal_meshlets.exe --regular --solari --shoot target/regular-solari
```

A second Vulkan comparison sampled only newly delivered GPU timestamps. Mean frame times in A B B A order were 4.817, 6.214, 4.863 and 5.920 ms. Both meshlet runs again met the 60 fps average budget. [Four raw benchmark logs](measurements/ocak-meshlets)

An experimental change to run meshlet depth before the early prepass and meshlet materials after the late deferred prepass stalled before the first capture. The branch omits that change. The next step is to trace the deferred depth and material data that Solari reads at a visible rock pixel.
