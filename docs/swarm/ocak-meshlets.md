# Coastal meshlets

The scene places 103,291,680 source triangles across 80 copies of a coastal rock scan. The source count describes the scene before visibility and detail selection.

Decided: use one shared scan and the same camera transforms, texture and sun for both renderers. The conventional renderer picks one of three meshes per patch according to camera distance. The meshlet renderer chooses detail within each patch.

## Reproduce on Windows

Run these PowerShell commands from the repository root with Python, Node.js, Rust, sccache and the Windows build tools available.

```powershell
$env:CARGO_BUILD_JOBS = '6'
$env:RUSTC_WRAPPER = 'sccache'
python ocak/meshlets/prepare.py
cargo build --release --example coastal_meshlets --no-default-features --features ocak,meshlet,png
$env:BEVY_ASSET_ROOT = (Get-Location).Path
$env:WGPU_BACKEND = 'vulkan'
target/release/examples/coastal_meshlets.exe --bench --shoot target/shots/meshlet
target/release/examples/coastal_meshlets.exe --regular --bench --shoot target/shots/regular
```

The source has 1,291,146 triangles. The two generated whole-patch LODs have 129,113 and 21,569 triangles. All instances share the meshes. No scan downloads or build products are committed. The scan comes from Rob Tuytel and Rico Cilliers. [Poly Haven scan](https://polyhaven.com/a/coast_land_rocks_02) | [CC0 license](https://polyhaven.com/license)

## Verification

The source download and both conventional LOD conversions ran on Windows. GPU performance, pictures and backend compatibility are pending verification.

To collect two timed runs of each renderer in A B B A order, install Pillow and run `python ocak/meshlets/compare.py vulkan` or `python ocak/meshlets/compare.py dx12`. It keeps each run's log and two full-resolution images under `target/coastal-comparison`. It rejects flat captures and missing GPU frame timestamps. Add `--solari` to a direct showcase invocation to test the far LOD as secondary-ray geometry.

## Stock example on the RTX 4080

The release build of the stock meshlet example opened its window on Vulkan with NVIDIA driver 610.88. The DX12 build selected the same card with the Windows SDK DXC compiler. Initialization failed at binding 7 of the meshlet raster layout. wgpu reported "Atomic access to storage textures with format R64Uint is not supported." This was an actual device run on each backend. The Vulkan window launch alone does not establish image quality or speed.

## Unfinished

The stock release executable linked. The custom baker and showcase did not complete their release build on this PC. Both the Microsoft linker and a subsequent LLVM retry stopped with exit code 0xffffffff. The cause was not established. The repeated release build produced the native baker. It converted the full scan to a 33,985,158-byte meshlet asset on this PC. No showcase image, per-pass GPU time, VRAM figure, close-up quality difference or 60 fps result was obtained. Solari and the showcase daylight settings remain untested.

The next step is to finish the baker and showcase release build when the PC is available, then run the Vulkan comparison above. Inspect both views before interpreting the timings. DX12 meshlets also need a supported atomic visibility-buffer path.

The repeated Vulkan run rendered both rows of bunnies, including cluster colors and directional shadows, at 1280 by 720. The picture below is reduced to 960 by 540. It shows the stock example only.

![Stock meshlet example on Vulkan](shots/ocak-meshlets/stock-vulkan.png)
