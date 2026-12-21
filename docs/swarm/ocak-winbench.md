# Windows GPU benchmark

Ocak measures Solari passes on Vulkan and raster passes on DX12 on the RTX 4080.

From the checkout root in PowerShell:

```powershell
$env:CARGO_BUILD_JOBS = '6'
$env:RUSTC_WRAPPER = 'sccache'
python -m pip install Pillow numpy
python ocak/ab.py ocak/bench --a stock --b stock --env WGPU_BACKEND=vulkan
$env:WGPU_DX12_COMPILER = 'dxc'
$env:PATH = "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64;$env:PATH"
python ocak/ab.py ocak/bench --a stock --b stock --env WGPU_BACKEND=dx12 -- --raster
```

Decided: use a small fixed offscreen scene and a same-executable control to measure run-to-run drift. Both sides use this checkout. Replace either stock argument with a pushed Ocak commit to compare engines.

## Measurements

On Windows 11 with NVIDIA driver 610.88, the Vulkan control ran A B B A. Median GPU times were 1.98118 and 1.96813 ms. Wall times were 70.21 and 90.21 ms. Both executables were 80,442,880 bytes. Both image pairs passed. The first pair differed on 42 of 92,160 pixels above threshold. The second differed on 20.

Vulkan side A spent 0.50355 ms on the Solari world cache, 0.18381 ms on lighting and 0.14489 ms on light tile presampling. In a separate DX12 raster run, 96 GPU frames gave a median of 1.43258 ms. Clustering took 0.24371 ms, the main opaque pass 0.08397 ms, and the shadow pass 0.07066 ms.

Sample fields from [the complete Vulkan control JSON](ocak-winbench-vulkan.json):

```json
{"order":["A","B","B","A"],"frame_change":0.2849,"gpu_change":-0.0066,"images":{"blocks.png":{"rmse":0.00186,"changed_px":0.000217,"changed_pixels":20,"pixels":92160,"same":true}}}
```

![Solari on Vulkan](shots/ocak-winbench-vulkan.png)
![Raster lighting on DX12](shots/ocak-winbench-dx12.png)

To keep your own image, run `cargo run --release --manifest-path ocak/bench/Cargo.toml -- --bench --shoot target/bench-shots` with `$env:WGPU_BACKEND = 'vulkan'`. The geometry is generated in code.

DX12 on this adapter lacks the buffer binding array feature Solari requires. Metal hardware was unavailable. The next check is to run the same control on Apple hardware.
The [DX12 raster control](ocak-winbench-dx12.json) produced pixel-identical images in both pairs. GPU medians were 1.43155 and 1.08902 ms. Shared GPU load can affect hardware times too.

A [separate two-build Vulkan run](ocak-winbench-revision.json) compared the checkout with the pushed commit below. The GPU frame medians were 0.36531 and 0.34202 ms. Both image pairs passed, with 28 and 33 changed pixels. This verifies revision selection and both executables under a different machine load. It establishes no speed gain.

```powershell
python ocak/ab.py ocak/bench --a stock --b 3552df3a69c14a339ac6c45c4e136ffbf745ac2e --env WGPU_BACKEND=vulkan
```
