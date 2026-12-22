# ocak-skin: screen-space subsurface scattering for skin

Outcome: Ocak now has separable subsurface scattering, a skin material with dual-lobe specular and light through ears, and an example that shows it on a scanned head. The blur costs under 0.5 ms at 1080p on the RTX 4080.

## What a stranger can now do

- Add `SubsurfaceScatteringPlugin` to the app, `SubsurfaceScattering` to a camera, and use `SkinMaterial` on a mesh. The diffuse light gets a depth-aware blur with a Burley diffusion profile. The specular is left sharp.
- Get two specular lobes (tight and wide) on skin, and red light through thin parts (ears, nostrils, eyelids), shadowed correctly.
- Run `examples/3d/ocak_skin.rs`: two heads side by side, left blur off, right blur on. Four views: key light, back light (ears glow), overcast, close-up.

## How to see it

```text
python3 ocak/fetch_skin_head.py
cargo build --release --example ocak_skin --features ocak,png
BEVY_ASSET_ROOT=$PWD target/release/examples/ocak_skin.exe --shoot out/
BEVY_ASSET_ROOT=$PWD target/release/examples/ocak_skin.exe --bench
BEVY_ASSET_ROOT=$PWD target/release/examples/ocak_skin.exe --window      # Space = next view
```

Extra flags for checking the comparison: `--both on`, `--both off`, `--swap`, `--no-transmission`.

## Shots (`docs/swarm/shots/ocak-skin/`)

- `key.jpg`: front key light. Left head blur off, right head blur on.
- `rim.jpg`: strong back light. Ears and nose bridge glow orange-red.
- `overcast.jpg`: soft top light and ambient.
- `closeup.jpg`: right head only, close.
- `overcast_both_off.jpg` and `overcast_both_on.jpg`: the same scene with both heads off or both on. **Compare the right head across these two.** The right-hand position gets more light than the left one (perspective and a strong side light), so the left-versus-right pair in `key.jpg` is not a clean A/B.
- `closeup_both_on.jpg`: the best look at the final result.

## Numbers (RTX 4080, 1920x1080, Vulkan, GPU timestamps, median of 192 frames)

- Both blur passes together: 0.06 ms, 0.19 ms and 0.06 ms in three runs of the final settings. Earlier settings with a wider kernel measured 0.42 to 0.67 ms.
- The spread is the shared GPU: other agents were rendering, and the clock changes between runs. Every run was under 0.7 ms. The target was under 1 ms.
- Whole GPU frame for this scene: 0.55 to 1.6 ms. Bench frame time average (CPU, loop): 3.8 to 5.8 ms.
- No `Speed before:` line: this adds a feature. The only cost for apps that do not use it is one extra material plugin with no entities, and a pass that runs only on cameras with `SubsurfaceScattering`. I did not run `ab.py` against stock.

## How it works

1. `SkinMaterial` (an `ExtendedMaterial<StandardMaterial, SkinExtension>`) lights the pixel as usual. A `SKIN_SSS` shader switch in `pbr_lighting.wesl` and `pbr_functions.wesl` keeps the specular part apart from the diffuse part.
2. It writes lit color to the main target and marks the pixel with a negative alpha: `alpha = -(specular + 1/1024)`. The specular is one grey number.
3. After the opaque pass (and before the transmissive pass) two fullscreen passes run: horizontal into a scratch texture (with linear depth in alpha), then vertical into the new main texture. They blur only the diffuse part (`color - specular`) and add the specular back.
4. Tap spacing is in metres and is scaled by depth and projection, so the blur has a fixed world size. A tap whose depth differs from the center is replaced by the center color, so light does not leak across depth gaps or to non-skin pixels.
5. The kernel is built on the CPU (`crates/bevy_pbr/src/subsurface/kernel.rs`). It is the line spread function of the Burley/Christensen normalized diffusion profile, which has a closed form with the Bessel function K0, with one scatter distance per color channel. All channels share the same 16 tap offsets. Tap offsets wobble per pixel (interleaved gradient noise) to trade banding for fine noise.
6. Dual lobe specular: two GGX lobes, 65% narrow (roughness x0.55) and 35% wide (x2.2), in `specular()` under `SKIN_SSS`.
7. Thin parts: the example bakes a thickness per vertex (5 rays into the surface, averaged) into the second UV set. The shader sets the standard diffuse transmission thickness from it, so Bevy's existing transmitted-shadow lookup decides if light reaches the back of the part. The tint is `exp(-thickness * sigma)` with red absorbed least.

Files: `crates/bevy_pbr/src/subsurface/` (`mod.rs`, `kernel.rs`, `skin_material.rs`, `subsurface.wesl`, `skin.wesl`), the small edits in `render/pbr_lighting.wesl` and `render/pbr_functions.wesl`, `examples/3d/ocak_skin.rs`, `ocak/fetch_skin_head.py`.

## Decided

- Decided: forward renderer only. Solari lighting does not feed this path (see below).
- Decided: one scattering profile per camera, not per material. The alpha channel has room for the skin mark and one specular number only.
- Decided: the specular is stored as grey. A colored light leaves a tiny colored remainder in the blurred diffuse. Not visible in the shots.
- Decided: the head is the Lee Perry-Smith scan from the three.js examples, downloaded by script, not committed. License: CC BY 3.0, Lee Perry-Smith, Infinite Realities (triplegangers.com). Credit it wherever the shots are used.
- Decided: scatter distances are tuned by eye on this head (red 1.0 mm, green 0.36 mm, blue 0.18 mm, strength 0.55). The physical values are about 2x wider, but the blur then erases albedo detail (see below).
- Decided: shots are JPEG (about 70 KB each). The raw 1080p PNGs are about 2 MB each and are ignored by git.

## What is unfinished or weak

- **Albedo detail is blurred along with the light.** True separable SSS blurs irradiance and multiplies the albedo after (pre/post scatter). That needs a second render target, and Ocak's main pass has one. With the physical widths this erased eyebrows and freckles, so I used narrower widths and 55% strength. Fix: a second color attachment in the forward pass, or a skin gbuffer.
- Only forward rendering. Solari (the ray-traced path) and the deferred path do not run this. Solari would need the same split in its shading pass.
- Needs `Hdr` and `Msaa::Off` on the camera (added for you by `#[require]`, with a warning if MSAA is on). TAA and DLSS were not tested.
- Transmission is a hard threshold: light passes only where the baked thickness is below the shadow lookup depth, softened by the shadow filter and the `exp` tint. It also lights thin spots like eyelids orange in the back-light view. Strength is 0.5 by default.
- A faint bright halo shows under the chin in the overcast view.
- Thickness is baked at load time by brute force (about 0.3 s on 24 threads). Fine for a demo; a real game should bake offline.
- The unit tests in `kernel.rs` (Bessel values, weights sum to one) were written but not run, because a debug test build was too heavy while the PC was out of memory. Kernel correctness was checked by the pictures only.
- The scan is a bust with no hair, so hairline, lashes and mouth interior are not covered.

## Best next step

Add a second color attachment to the forward opaque pass for skin pixels (irradiance and albedo apart), then blur irradiance only and multiply the albedo after. That removes the detail loss, lets the scatter distances go to their physical values, and also makes a per-material profile id possible.
