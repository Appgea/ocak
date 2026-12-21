# ocak-ocean: an FFT ocean for Ocak

**Outcome:** a real-time ocean (Tessendorf FFT, three cascades, JONSWAP waves) with sun glitter, foam, a shore, an overcast storm, and a CPU `height_at` that matches the GPU to 6 cm RMS. The whole GPU frame at 1080p is 1.9 ms on a quiet RTX 4080. An underwater view exists but is not finished (see Unfinished).

## What a stranger can do now

- Run one example and fly over six sea states.
- Drop `OceanPlugin` into a game, set `OceanSettings` (wind, fetch, choppiness, colours), and get an ocean to the horizon.
- Call `Ocean::height_at(x, z, t)` on the CPU for boats, swimmers and splashes.
- Float a boat on it (`boat.rs`, eight buoyancy points on a small rigid body).

## How to see it

```
export CARGO_BUILD_JOBS=6 RUSTC_WRAPPER=sccache
cargo build --release --example ocak_ocean --no-default-features --features ocak,png,free_camera
export BEVY_ASSET_ROOT="$(pwd -W)"
./target/release/examples/ocak_ocean.exe                      # fly around, keys 1-6 pick a scene, Space pauses
./target/release/examples/ocak_ocean.exe --shoot OUT_DIR      # one PNG per scene, then exits
./target/release/examples/ocak_ocean.exe --bench --size 1920x1080   # prints frame times and GPU pass times, then exits
./target/release/examples/ocak_ocean.exe --verify --scenes boat     # CPU sea vs GPU sea
```

Other flags: `--scenes calm_noon,stormy`, `--size 1280x720`, `--msaa 0|4`, `--no-ocean`.
`BEVY_ASSET_ROOT` points the example at the repo's `assets/` folder when run from `target/`.

Scenes: `calm_noon`, `stormy`, `golden_hour`, `boat`, `shore`, `swell_low_sun`. The unfinished `underwater` scene only runs when named: `--scenes underwater`.

## Pictures

All in `docs/swarm/shots/ocak-ocean/`, 1280x720.

- `01_calm_noon.png`: 4.5 m/s wind, sun high.
- `02_stormy.png`: 23 m/s wind, heavy cloud, whitecaps.
- `03_golden_hour.png`: sun 5 degrees above the horizon, glitter path.
- `04_boat.png`: boat riding the swell, its shadow on the water.
- `05_shore.png`: island, depth colour, glitter.
- `06_swell_low_sun.png`: 13 m/s wind, low sun.

(960x540 palette PNGs of the 1280x720 renders, to keep the repo small.)

## Numbers

Measured on this PC while other agents were rendering. GPU times come from timestamp queries (`--bench --size 1920x1080`, MSAA 4x). When the GPU is shared the numbers climb, so both are shown.

- Whole GPU frame (`render/gpu_frame`), GPU quiet (calm_noon, swell_low_sun): 1.9 ms. An earlier quiet run read 1.75 to 1.8 ms. Target was under 2.5 ms.
- Same scenes while other agents hammered the GPU (stormy, golden_hour, boat, shore): 5.2 to 6.1 ms. The ocean cost did not change, the GPU was shared.
- Ocean simulation (spectrum, 12 FFTs of 256x256, foam, textures), quiet: 0.064 ms. Shared: 0.34 to 1.3 ms.
- Ocean mip chain: 0.025 ms.
- Main opaque pass, which holds the ocean surface and the boat: 0.23 to 0.38 ms.
- Atmosphere LUTs 0.2 to 0.4 ms, sky 0.06 ms, light probes 0.4 ms (not ocean cost).
- Wall-clock frame time (noisy, other agents): 2.9 to 7.4 ms per scene, 4.6 ms average.

CPU against GPU (`--verify`, 4000 random points in a 1 km square, wind 10 m/s):

- Significant wave height read from the GPU texture: 2.387 m. The JONSWAP formula says 2.367 m. So the spectrum and FFT scale are right.
- Height error of the CPU copy against the GPU: 0.064 m RMS, 0.30 m worst. The CPU runs only the two long cascades at 128x128 and skips the 40 m one, so it misses the short chop. That is under 3% of the wave height.

## How it works

Files:

- `examples/3d/ocak_ocean/ocean/spectrum.rs`: JONSWAP spectrum, directional spread, seeded random numbers. One seed makes one sea, always.
- `examples/3d/ocak_ocean/ocean/gpu.rs`: render-world compute passes, run before the camera draws.
- `assets/shaders/ocak_ocean/ocean_fft.wesl`: spectrum step, radix-2 FFT in workgroup memory (rows then columns), then displacement, slope, Jacobian and foam.
- `assets/shaders/ocak_ocean/ocean_mip.wesl`: mip chain, so far water does not shimmer and keeps the right roughness.
- `assets/shaders/ocak_ocean/ocean_surface.wesl`: projected grid vertex shader and the water fragment shader.
- `examples/3d/ocak_ocean/ocean/cpu.rs`: the same waves on the CPU.
- `examples/3d/ocak_ocean/ocean/material.rs`: material, grid mesh, foam texture, sea floor map.
- `examples/3d/ocak_ocean.rs`: scenes, bench, shoot, verify. `boat.rs`: the boat.

Ideas used:

- Three cascades of 640, 160 and 40 m, each owning a band of wave numbers so no energy is counted twice. Tiling is hidden because the three repeat at different sizes.
- Choppy horizontal motion from Tessendorf. The Jacobian of that motion marks folded water. Foam is put in where it folds and fades with time. It lives in rest-position space, so it travels with the waves.
- Frequencies are rounded to multiples of 2 pi / 256 s. The sea loops exactly every 256 s and stays exact in float for hours.
- Eight real fields go through four complex FFTs per cascade (two real fields in each), 12 FFTs a frame.
- Projected grid: every vertex is a point on the screen. The vertex shader casts a ray and hits a slightly curved sea (a paraboloid), so the sea ends at the same horizon as Bevy's round-planet atmosphere. No seams, no tiles, no LOD rings. Rows are squeezed toward the horizon, and the grid reaches below and beside the screen so leaning waves leave no gaps.
- Shading uses Bevy's own PBR path (sun, shadows, atmosphere reflections and haze) through an `ExtendedMaterial`. The shader sets the normal from three slope cascades. Roughness comes from the slope energy the mip chain threw away (Toksvig, as in Bruneton 2010). Foam is white with a lacy detail texture. Sunlight through thin crests adds a green glow. Water colour fades with depth when a sea floor map is set.
- Under the surface the shader bends the view ray (Snell). Inside the window you see sky and the refracted sun. Outside it the surface is a mirror of the water volume.

## Unfinished

- The CPU copy skips the 40 m cascade. Making the second cascade 128x128 only moved the error from 7.0 to 6.4 cm, so the rest is the 40 m cascade. Adding it would cost about 1 ms of CPU.
- The underwater scene (camera 4 m under the surface, looking up) does not render right. The surface shader has a Snell window and total internal reflection, but Bevy's atmosphere breaks when the camera is below sea level: the sky pass multiplies everything toward black or beige. I moved the planet 60 m down for that scene and it did not help. Probably needs the atmosphere skipped for that camera and a simple underwater fog instead. The shader branch is untested for looks.
- No wake, bow spray, rain, or objects pushing foam. Foam only comes from the waves and the shore.
- The shore is a depth map, not a real contact test. Water does not refract the sea floor. A strong shore break would need a depth-buffer pass in the transparent phase.
- Overcast is faked with a grey scattering term in the atmosphere, not real clouds. Another agent (ocak-clouds) is on clouds.
- No temporal anti-aliasing: the ocean skips the prepass, so TAA has no depth for it. MSAA 4x is used.
- The boat is a rough lofted hull with a slab sail.
- The `ocean` folder is example code. Next step is to lift it into its own `bevy_ocean` crate behind a feature.

## Best next step

Add a foam and wake layer: a small top-down render target the boat and other objects write into, which the surface shader reads for white water and bow spray. It is what makes Sea of Thieves water feel alive, and the ocean already has the foam texture and fade for it.
