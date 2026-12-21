# Ocak VFX: lit fire, shadowed smoke, heat haze, explosions

Games can now spawn a campfire, a smoke plume, an explosion or rain with one line, and the fire lights the room, flickers, shimmers the air and casts shadowed smoke.

Branch `swarm/ocak-vfx`, built on `swarm/ocak-particles`. All code is in `crates/ocak_particles`.

## What a stranger can do now

```rust
use ocak_particles::{Preset, ParticlePlugin, ParticleCamera};
// camera: ParticleCamera + Msaa::Off (+ Hdr, Bloom looks best)
Preset::Fire.effect().seed(3).scale(1.5).shadows(true).spawn(&mut commands, Transform::from_xyz(2., 0., 0.));
Preset::Explosion.effect().intensity(1.4).spawn(&mut commands, Transform::default());
Preset::Fire.effect().haze(false).layer("smoke", |e| e.rate *= 2.).spawn(&mut commands, at);
```

Presets: `Fire`, `Smoke`, `Sparks`, `Dust`, `Explosion`, `Rain`. Builder calls: `seed`, `scale`, `intensity`, `rate`, `tint`, `layer(name, |emitter| ..)`, `haze`, `smoke`, `self_shadow`, `light`, `shadows`, `edit_light`. `spawn` and `spawn_in(world, ..)` return a root entity: move or despawn it to move or end the effect.

## What was added

1. **Emitter lights.** `EmitterLight` drives a real `PointLight`. Intensity, colour (cool red to hot orange) and a small position wobble follow seeded noise over the scene clock, so the same seed repeats. `flash: Some(seconds)` makes a one-shot flash with a glowing tail (used by the explosion). The walls and floor now glow and the hearth casts a flickering shadow. The light also lights the smoke particles themselves.
2. **Volumetric-looking smoke.** Soft depth fade was already there. New: a 32³ grid per smoke emitter. Each frame particles add extinction to it (compute), then every cell marches toward the sun, the nearest light and the sky. Each billboard reads it per pixel. Result: dark dense cores, bright lit edges, three-octave multiple scattering so thick smoke is not black, a forward-scatter lobe, a scatter tint, and ambient occlusion from the sky march. Switch on with `Emitter::shadow` (alpha gain, 1 is a good start). Bounds come from the emitter, or set `Emitter::volume`.
3. **Heat haze.** An emitter with `distort > 0` writes screen offsets (fraction of image height) into a small `Rg16Float` texture instead of colour. One full-screen pass then reads the finished picture through the offsets, using Bevy's `post_process_write`. Haze quads are depth-tested against the scene.
4. **Flipbooks with motion-vector blending.** `Flipbook::flame()` and `Flipbook::blast()` are generated on the CPU on first use (deterministic, no asset files, no licence issue). Each particle plays 16 frames over its life. Neighbouring frames are warped toward each other along per-texel optical flow stored in the atlas, not just cross-faded. Heat maps to a flame colour ramp, so the HDR core goes white and the edge goes red. Blast sprites roll at random.
5. **Authoring API.** See above. The Explosion preset is a flipbook fireball, 360 debris sparks that bounce off the scene, a lit self-shadowed smoke column, a shock-haze ring and a light flash.
6. **New showcase views.** `smoke`, `explosion` (0.63 s), `aftermath` (2.5 s, daylight), `rain`. Flags to compare: `--classic` (the old fire), `--no-haze`, `--no-shadow`, `--no-light`, `--no-flipbook`, `--no-bloom`, `--steps N` (capture time), `--atlas DIR` (write the flipbooks as pictures).

Also: `Emitter::radial` (burst speed in a random direction), `FlameEmissive` (mirrors the light into a `StandardMaterial` emissive for a Solari proxy mesh).

## How to see it

```powershell
$env:CARGO_BUILD_JOBS = '6'; $env:RUSTC_WRAPPER = 'sccache'
cargo test --release -p ocak_particles --lib
cargo build --release -p ocak_particles --example showcase
.\target\release\examples\showcase.exe --shoot target/vfx-shots          # all 8 views
.\target\release\examples\showcase.exe --view fire --classic --shoot target/before
.\target\release\examples\showcase.exe --view explosion --steps 25 --shoot target/ex
.\target\release\examples\showcase.exe --view fire --bench
```

## Pictures (`docs/swarm/shots/ocak-vfx/`)

| | |
| --- | --- |
| Fire, old (left) and new (right) | ![](shots/ocak-vfx/fire_before_after.png) |
| Smoke, no shadow (left) and self-shadowed (right) | ![](shots/ocak-vfx/smoke_before_after.png) |
| Heat haze off (left) and on (right), brick joints bend above the flame | ![](shots/ocak-vfx/haze_without_with.png) |
| Explosion at 0.2, 0.42, 0.63 and 1.17 s | ![](shots/ocak-vfx/explosion_timeline.png) |
| Aftermath smoke column, backlit | ![](shots/ocak-vfx/aftermath.png) |
| Rain | ![](shots/ocak-vfx/rain.png) |
| Generated flame and blast flipbooks (red heat, green density) | ![](shots/ocak-vfx/flame_flipbook.png) ![](shots/ocak-vfx/blast_flipbook.png) |

Fire, old versus new: 23% of pixels move past the 6% fuzz, mean brightness 0.104 to 0.079 (the new scene uses a dimmer moon so the fire is the main light). Haze on versus off: 0.74% of pixels move, all around and above the flame.

## Numbers

RTX 4080, Vulkan, 768 × 448, release. GPU timestamps, medians over 120 frames. The machine was shared, so many runs were noisy (up to 5× on busy runs). The table is the quiet A B B A rounds of `--classic` against the new fire:

| Fire view | GPU particles | GPU whole frame |
| --- | ---: | ---: |
| Old (`--classic`) | 0.26 ms | 1.20 ms |
| New (lights, flipbook, shadowed smoke, haze) | 0.34-0.35 ms | 1.19-1.30 ms |

So the whole new fire costs about 0.09 ms more on the GPU. Of that, haze (draw plus resolve) is about 0.04-0.07 ms. Other views, one run each: smoke 0.08 ms without shadow and 0.18 ms with it (the 32³ grid costs about 0.1 ms), explosion 0.25 ms, aftermath 0.25 ms, rain (16k streaks) 0.02 ms, dust 0.32 ms, sparks 0.02 ms, million 0.75 ms. Everything fits a 16.7 ms frame with a large margin. The CPU wall times printed by `--bench` jumped between 3 and 46 ms because other agents were rendering, so they are not worth quoting.

Tests: 18 pass (flipbook is repeatable and changes per frame, flow in range, light flicker is seed-deterministic and bounded, flash fades, presets seed independently and scale, volume bounds cover the plume, pool key reacts to what changes pipelines).

## Decided

- Emitter light is a CPU system driving a real `PointLight`, not a GPU light. That is what the raster path, shadow maps and the particle shader (which reads the nearest 3 point lights) all share.
- Flipbooks are generated in code, not downloaded. No asset, no licence.
- Smoke shadowing is a per-emitter 32³ grid, not an opacity shadow map. It is cheap and also gives per-pixel sun, key-light and sky terms.
- Haze offsets are in image-height fractions, so strength does not depend on resolution.
- The "before" is the same binary with `--classic`, not a separate old build.

## Not finished

- **Solari was not run.** `FlameEmissive` exists and is built, but I did not test it in a raytraced scene. The raster path is what is shown.
- Smoke does not cast shadows onto the scene, and the scene does not shadow the smoke. Only the smoke's own grid shadows.
- The smoke grid is 32³ fixed. A 6 m plume gets about 19 cm cells, which is soft. A cascade or a bigger grid would help tall plumes.
- Haze can bend a nearer object's pixels into the picture at the edge of the haze (no depth check on the sampled colour). It is small at the current strength.
- Translucent emitters still sort per emitter, not across emitters (as before).
- Rain has no splashes, and the flame sprite's flat base shows if you put the camera low and close.
- Flame shape is plausible but a bit conical. A hand-authored or simulated flipbook would look better.

## Best next step

Run the same `Preset::Fire` in the Solari example with `FlameEmissive` on a small emissive sphere, then compare the glow on the walls against the raster point light.
