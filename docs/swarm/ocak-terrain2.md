# ocak-terrain2: from stylized to photo-like landscape

**Outcome:** the `ocak_landscape` example now has GPU erosion, real PBR rock, grass, dirt, snow and scree,
mountain reflections in the lake, haze, and mountains out to the horizon. It reads far closer to a photo.
It is not finished: foreground meadow near steep slopes is still crunchy, trees are still stylized, and
vegetation far away is a ground texture, not impostors.

## What a stranger can now do

- Get a gullied, ridged valley from a seed: `--seed N` runs erosion on the GPU (about 0.4 to 2 s) and is repeatable.
- See erosion maps drive the ground: stream beds are dirt, cut rock shows in gullies, scree sits where soil settled,
  snow starts at a line with a slope check, shores are wet.
- See the lake reflect the mountains and shore (shadowed), with the rest of the sky as before.
- Look past the world edge: mountains run to a hazy horizon, no grey plane.
- Tune erosion without a rebuild: `OCAK_ERO_LIVE=1` reads `erosion.wgsl` from disk;
  `OCAK_ERO="kc=0.25,rain=0.004,iters=300,thermal=0.2,talus_soft=0.85,talus_hard=1.3"`, `OCAK_ERO_STRENGTH=3`.
- Run the erosion lab (no window, 3 s): `ocak_landscape --erosion-lab DIR` writes before and after hillshades, crops,
  and the flow, deposit, cut and concave maps. `OCAK_CROP=x,y` picks the crop.

## How to see it

```
export CARGO_BUILD_JOBS=6 RUSTC_WRAPPER=sccache
cargo build --release --example ocak_landscape --no-default-features --features ocak,free_camera
target/release/examples/ocak_landscape --shoot out --size 1280x720
target/release/examples/ocak_landscape --bench --size 1280x720
```

Debug: `OCAK_DEBUG=noerosion|noring|flat|noshadow`, `OCAK_HAZE=14` (Mie haze multiplier).
Textures: `python ocak/fetch_landscape_textures.py assets/ocak_landscape grass_ground=grass aerial_rocks_02=rock brown_mud_dry=dirt snow_02=snow rock_ground_02=scree`
(already committed, 14 MB, CC0, see `assets/ocak_landscape/LICENSE.txt`).

## Screenshots (before and after, 1280x720 JPEG q82)

`docs/swarm/shots/ocak-terrain2/<view>_before.jpg` and `<view>_after.jpg` for `lake_vista`, `shore_grass`,
`forest_ridge`, `overview`, `golden_hour`, `mountains`.

## What changed, step by step

1. **Erosion (biggest win).** `assets/shaders/ocak_landscape/erosion.wgsl` is the Mei, Decaudin and Hu pipe model
   (rain, flux, water, velocity, dissolve and deposit, semi-Lagrangian sediment, evaporation) plus thermal slump with
   a talus angle that depends on a hardness map (strata). No atomics, so it is deterministic. It runs on its own
   wgpu device (`initialize_renderer`), so the render app is untouched, then reads back. It runs on a 4 m grid (513^2)
   and only the height change is added to the 2 m base, because a 2 m grid gave rills one cell wide and a crunchy
   surface. The change is x3 and masked to slopes and high ground, so meadows stay smooth. Outputs: eroded height,
   flow (summed discharge, log scaled), deposit, cut, concavity. They go into one RGBA8 texture with mips.
2. **Materials.** Five CC0 Poly Haven layers in three texture arrays (colour, normal, AO/roughness/height): grass,
   rock, dirt, snow, scree. Rock and scree are triplanar, with a second rock tile for close detail. Blending is
   height based, using each layer's own height map. Weights come from slope, flow, deposit, cut, concavity,
   altitude and a snow line (340 m, noise, hollows hold more snow, steep faces shed it). Far away the small tiles
   fade to their mean colour with macro variation. Shore wetness is a dark, smooth band with a wobbling edge.
3. **Sky and haze.** The old banding was the doc screenshots being palette-compressed. The camera already dithers
   (`DebandDither::Enabled` is a Camera3d default). Checked on raw PNGs: neighbours in a sky row differ in 225 of 600
   pixels, so dither is working, and the sky has no flat bands beyond the 1 LSB step. Shots are now JPEG.
   Aerial perspective: a custom valley air medium (Mie scattering x14, Rayleigh x1.3) and 96 aerial depth slices
   (x40 haze showed the slices as layers, so 14 is the pick).
4. **Water.** The fragment shader marches the reflected ray through the height texture (140 steps, binary refine),
   shades the hit with a baked ground colour map, a sun shadow march, and haze by distance, then adds it by Fresnel.
   Where the ray hits land, the sky reflection is turned off. Shore wetness is in the terrain shader.
   Depth colour and foam are as before.
5. **Far land and forest.** A square ring mesh (110 rings, geometric) from the world edge out to 13 km gives
   mountains to the horizon. Tree meshes now end at 1 km. Beyond about 500 m the terrain shader draws forest crowns
   (7 m jittered cells, sun side lighter) from a canopy density baked with the same noise as the tree scatter.

## Numbers (1280x720, RTX 4080, A B B A, GPU timestamps are steadier than wall time)

| | before | after |
|---|---|---|
| gpu frame (ms) | 2.55, 2.72 | 3.18, 3.07 |
| frame time average (ms, noisy, shared GPU) | 6.98, 8.32 | 10.14, 8.44 |

Cost: about +0.4 ms GPU per frame (+15%). Startup: erosion 0.4 to 2 s (second wgpu device), far colour map and
texture arrays about 1 s. Erosion on 513^2 x 300 iterations: 0.4 s when the GPU is idle.

## Unfinished

- Mountain gullies are visible at 1 to 2 km but the near faces want a finer second erosion pass or displaced detail.
- Meadow next to steep slopes in `lake_vista` (foreground left) is still spiky.
- Far forest is a ground texture; no billboard impostors, and near trees are the old low-poly meshes.
- The water reflection has no shadow from the far ring mountains, ignores trees, and cannot reflect land beyond the
  world edge (those rays show sky). It also leaves a hit/miss edge at the skyline that TAA smooths.
- Snow is a flat white layer; no wind-blown streaks. Sun glints are lost where the ray hits land.
- A thin crack can show between the far ring and the world edge (inner skirt only).
- C: was full at the end of this run (0 free), not from this work; the last commits were made from D:.

## Best next step

Run a second, finer erosion pass (1 m cells, only on tiles near the camera, or as displacement in the vertex shader)
using the same shader, then give far forests real impostors with a baked tree atlas.

Decided: erosion runs on a second wgpu device, not in the render graph, because the CPU needs the heights for
meshes and scatter anyway. Decided: strata terraces were dropped to a mild hardness variation, because the strong
version drew contour lines on every slope.
