Solari ray queries now test leaf coverage and transmit light through thin tinted windows. The RTX 4080 courtyard shows dappled leaf shadows and a tinted sun patch in both real-time lighting and the reference path tracer.

## Try the courtyard

Run from the repository root in PowerShell.

```powershell
$env:CARGO_BUILD_JOBS = "6"
$env:RUSTC_WRAPPER = "sccache"
$env:WGPU_BACKEND = "vulkan"
cargo build --example solari_alpha --no-default-features --features ocak,png
$demo = ".\target\debug\examples\solari_alpha.exe"
$shots = "docs/swarm/shots/ocak-solari-alpha"
& $demo --shoot $shots
& $demo --pathtracer --shoot $shots
& $demo --opaque --shoot $shots
& $demo --mask-only --shoot $shots
foreach ($mode in @("--opaque", "--mask-only", "--mask-only", "--opaque")) { & $demo --bench $mode }
```

With no arguments the example opens a window. Both renderers use the same fixed camera. The leaf texture, cards, window and courtyard are generated in Rust. No downloads are required.

## Materials

For foliage, set the ray-traceable mesh's base color texture and use `AlphaMode::Mask(cutoff)`. For a window, use a single sheet with zero thickness, positive specular transmission and a base color tint. Opaque instances still use opaque triangles, even when a leaf or glass instance shares their mesh. Solari builds the extra acceleration structure on demand.

Decided: model the pane as one thin interface. The transmitted beam continues straight and loses energy with tint, transmission and grazing angle. This approximation omits bent rays, caustics and reflected glass paths in the reference tracer. Previous-frame visibility falls back to the current scene when a ray encounters a material candidate. This avoids reading expired mesh or material slots when instances change.

## Measurements

The courtyard has 42 cards and one pane. The benchmark warms up for 160 updates and times the next 64. A keeps the cards and pane opaque. B changes only the cards to a mask. The full scene adds glass. GPU frame time spans the first and last instrumented GPU timestamps. It includes passes outside Solari. Finite runs compile shaders synchronously.

RTX 4080, Vulkan driver 610.88, 640 × 400, repository dev profile. Each run also wrote a capture after the timing window.

| Run | GPU median (ms) | Wall-clock average (ms) |
| --- | ---: | ---: |
| A · opaque | 0.520 | 26.394 |
| B · mask | 0.863 | 20.533 |
| B · mask | 0.688 | 22.996 |
| A · opaque | 1.050 | 27.774 |

Both masked measurements fall inside the opaque control range. This shared-machine run cannot resolve the cost of the mask. Opaque-only scenes select the original single-step traversal. In mixed scenes, only candidate triangles run the material test.

## Pictures

| Opaque cards and pane | Masked cards and opaque pane |
| --- | --- |
| ![Solid card silhouettes and dark window shadow](shots/ocak-solari-alpha/realtime-opaque.png) | ![Cutout leaves and dappled ground](shots/ocak-solari-alpha/realtime-mask.png) |

| Real-time lighting with glass | Reference path tracer with glass |
| --- | --- |
| ![Sun passes through the thin window](shots/ocak-solari-alpha/realtime-filtered.png) | ![The path tracer reproduces the sun patch](shots/ocak-solari-alpha/path-filtered.png) |

The stepped red wall is visible through the window. A 28 × 13 pixel region of the floor starting at (385, 253) averaged RGB (15, 17, 9) with an opaque pane. With glass it reached (127, 188, 179) in real time and (126, 189, 179) in the path tracer. These are stored 8-bit screenshot values.

## What remains

The real-time result still shows sampling noise in shadow. The flagship scene itself was not changed or measured. The next step is to assign masked materials to the showcase trees and single-sheet transmission to its windows, then compare the same showcase camera positions.
