# Daylight preset

Add one plugin to give new 3D cameras a daylight sky, reflections and shadows. See the [startup example](../../README.md#use).

Decided: make the preset a game-level choice. Existing games keep their authored lighting. One world unit represents one metre.

## Lighting choices

- The preset adds an Earth scattering medium and a directional sun if the corresponding entities are missing after startup. The generated sky lights rough surfaces and appears in polished surfaces. This follows the sun, sky and skylight setup in [Unreal Engine](https://dev.epicgames.com/documentation/en-us/unreal-engine/sky-atmosphere-component-in-unreal-engine).
- The sun starts at 130,000 lux before atmospheric attenuation. The camera uses a fixed EV100 of 13 so turning toward the sky keeps the same material exposure. Fixed exposure also makes the bench repeatable. This pairs the physical light units used by [HDRP](https://docs.unity3d.com/Packages/com.unity.render-pipelines.high-definition@17.0/manual/Physical-Light-Units.html) with the camera model described in [Moving Frostbite to Physically Based Rendering, section 5.1](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/course-notes-moving-frostbite-to-pbr-v32.pdf#page=83).
- ACES fitted tonemapping rolls off bright highlights. Bevy's natural bloom adds glare around bright areas. These settings follow the engine's [atmosphere example](../../examples/3d/atmosphere.rs).
- The automatic path checks enabled device features. Solari supplies direct and bounced light. ReSTIR reuses samples across pixels and frames. Temporal anti-aliasing runs at native resolution unless a DLSS build reports Ray Reconstruction support. Follow the [Solari example](../../examples/3d/solari.rs) for custom geometry.
- Solari requires indexed triangles with 32-bit indices and exactly position, normal, UV0 and tangent attributes. The preset registers standard-material meshes. Use the raster setting for art with extra UV channels, vertex colours or other incompatible layouts.
- The raster path uses sky lighting and screen-space ambient occlusion. Contact shadows add fine detail near surfaces. Four sun shadow cascades cover 120 m with the first split at 8 m. Temporal anti-aliasing stabilizes screen-space detail. These ranges target a courtyard or street. See the engine's [contact shadow example](../../examples/3d/contact_shadows.rs).

## Reproduce

From the repository root in PowerShell:

```powershell
$env:CARGO_BUILD_JOBS = '6'
$env:RUSTC_WRAPPER = 'sccache'
$env:WGPU_BACKEND = 'vulkan'
cargo build --example ocak_realism --no-default-features --features ocak,png
$bench = '.\target\debug\examples\ocak_realism.exe'
& $bench --stock --bench --shoot target/daylight/stock
& $bench --bench --shoot target/daylight/auto
& $bench --bench --shoot target/daylight/auto-repeat
& $bench --stock --bench --shoot target/daylight/stock-repeat
& $bench --raster --bench --shoot target/daylight/raster
```

The example generates every mesh and material. Both modes use identical geometry, camera positions and sun direction. Stock uses the default camera and directional light. The bench renders 640 × 360 offscreen, warms each view for 48 frames, then measures 48 more. Screenshot readback falls outside the timed interval. Each frame waits for the GPU. The wall time includes this synchronization and the dev build's CPU cost.

## DLSS

The Windows wrapper requires Vulkan and a separately licensed NVIDIA SDK. This PC had no configured DLSS SDK path. The SDK and DLLs were skipped. DLSS image quality and timing remain unmeasured. To run a licensed build, use the SDK revision listed for the installed wrapper, configure the Vulkan SDK and clang, enable the additional Cargo feature `dlss`, and place both runtime DLLs next to the executable. Games supply their own `DlssProjectId` before adding default plugins. [Wrapper setup and redistribution instructions](https://github.com/bevyengine/dlss_wgpu#downloading-the-dlss-sdk).

## Pictures and cost

| View | Stock | Automatic (Solari) | Raster preset |
| --- | --- | --- | --- |
| Courtyard | ![Stock courtyard](shots/ocak-realism/stock/courtyard.png) | ![Solari courtyard](shots/ocak-realism/auto/courtyard.png) | ![Raster courtyard](shots/ocak-realism/raster/courtyard.png) |
| Arcade | ![Stock arcade](shots/ocak-realism/stock/arcade.png) | ![Solari arcade](shots/ocak-realism/auto/arcade.png) | ![Raster arcade](shots/ocak-realism/raster/arcade.png) |

On the polished middle sphere, Solari reflects the arcade and the ground. Raster reflects the sky. Both presets cast the pillars' shadows across the ground. Solari retains visible grain on the shaded wall and spheres.

Windows 11, RTX 4080, NVIDIA 610.88, Vulkan. Each row is a separate process, in execution order. GPU medians use timestamp queries across the two views. Concurrent jobs shared this PC.

| Mode | GPU median (ms) | Wall average (ms) |
| --- | ---: | ---: |
| Stock A | 0.750 | 79.007 |
| Solari B | 13.897 | 126.216 |
| Solari B | 14.093 | 173.997 |
| Stock A | 0.752 | 94.377 |
| Forced raster | 11.722 | 149.311 |

Solari cost about 13.2 ms more GPU time than stock. Stock used the default sun with shadow maps off. Raster was 2.2 ms cheaper than the first Solari run. The whole preset changes together, so these numbers cannot isolate the cost of GI.

All ten A/B and raster captures contained visible geometry. Stock repeats were pixel-identical. Solari repeat RGB root-mean-square differences were 0.30% of full scale in the courtyard and 0.59% in the arcade. This measures still-frame repeatability. Motion stability and native 1080p cost remain open.

Best next step: benchmark a moving camera at 1080p in a textured game scene, including the transition from sunlight into an interior. Test exposure and temporal noise there before making this the global default for existing games.

## Limited-device check

With baseline WebGPU limits on the same Vulkan adapter, automatic selection disabled Solari. The preset used shadow maps and ambient fill. The sky lookup tables require filterable 32-bit textures. The preset skips them when that feature is missing. It also checks storage texture limits before enabling sky reflections and SSAO.

Both views rendered and the process exited successfully. Wall time averaged 104.977 ms. This device profile provided no GPU timestamp. [Courtyard](shots/ocak-realism/limited/courtyard.png) · [Arcade](shots/ocak-realism/limited/arcade.png).

To repeat in the PowerShell session above:

```powershell
$env:WGPU_SETTINGS_PRIO = 'webgpu'
& $bench --bench --shoot target/daylight/limited
Remove-Item Env:WGPU_SETTINGS_PRIO
```

The final build also passed the full-feature A/B run again after the fallback fix. GPU medians in A B B A order were 0.755, 14.689, 14.083 and 0.353 ms. Forced raster measured 11.788 ms. All ten captures showed the scene. The two Solari runs differed by 0.27% in the courtyard and 0.58% in the arcade.
