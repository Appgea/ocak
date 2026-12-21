# Coastal meshlets

The scene places 103,291,680 source triangles across 80 copies of a coastal rock scan. The source count describes the scene before visibility and detail selection.

Decided: use one shared scan and the same camera transforms, texture and sun for both renderers. The conventional renderer picks one of three meshes per patch according to camera distance. The meshlet renderer chooses detail within each patch.

## Reproduce on Windows

Run these PowerShell commands from the repository root with Python, Node.js, Rust, sccache and the Windows build tools available.

```powershell
$env:CARGO_BUILD_JOBS = '8'
$env:RUSTC_WRAPPER = 'sccache'
python ocak/meshlets/prepare.py
cargo build --release --example coastal_meshlets --no-default-features --features ocak,meshlet,png
$env:BEVY_ASSET_ROOT = (Get-Location).Path
$env:WGPU_BACKEND = 'vulkan'
target/release/examples/coastal_meshlets.exe --bench --shoot target/shots/meshlet
target/release/examples/coastal_meshlets.exe --regular --bench --shoot target/shots/regular
```

The source has 1,291,146 triangles. The two generated whole-patch LODs have 129,113 and 21,569 triangles. All instances share the meshes. No scan downloads or build products are committed. The scan comes from Rob Tuytel and Rico Cilliers. [Poly Haven scan](https://polyhaven.com/a/coast_land_rocks_02) · [CC0 license](https://polyhaven.com/license)

## Verification

The source download and both conventional LOD conversions ran on Windows. GPU performance, pictures and backend compatibility are pending verification.
