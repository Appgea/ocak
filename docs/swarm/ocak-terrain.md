# ocak-terrain: realistic open landscape in Ocak

**Outcome:** `examples/3d/ocak_landscape.rs` renders a 2 km seeded valley with a lake, mountains, forest, rocks, grass and
physical sky. It follows the bench contract. It builds and runs on the RTX 4080.

## What a stranger can now do

- Fly through a generated landscape: `--seed N` gives a different, repeatable valley.
- Get frame times and GPU pass times from `--bench`, and one PNG per fixed view from `--shoot DIR`. Both exit alone.
- Reuse the pieces: seeded noise heightfield, chunked terrain with levels of detail, a 3-layer triplanar PBR terrain
  material, a depth-aware water shader, slope/height scatter.

## How to see it

Build (trimmed Ocak profile, 6 jobs):

```
export CARGO_BUILD_JOBS=6 RUSTC_WRAPPER=sccache
cargo build --release --example ocak_landscape --no-default-features --features ocak,free_camera
```

Run (from the repo root, assets are found through the manifest path):

```
# interactive: WASD, mouse, Shift. Q and E turn the sun.
target/release/examples/ocak_landscape
# bench contract
target/release/examples/ocak_landscape --bench --shoot out --size 1280x720
# options: --seed N  --views lake_vista,overview  --no-grass  --no-trees  --size WxH
```

Views: `lake_vista`, `shore_grass`, `forest_ridge`, `overview`, `golden_hour`, `mountains`.
Debug env: `OCAK_DEBUG=noshadow|nonormal|flat` (comma list), `OCAK_LOD=0..3` forces a terrain level of detail.

## Screenshots (1280x720, palette-compressed, so the sky shows banding that the real render does not have)

`docs/swarm/shots/ocak-terrain/`: `lake_vista.png`, `shore_grass.png`, `forest_ridge.png`, `overview.png`,
`golden_hour.png`, `mountains.png`.

## What is in it

- **Terrain:** eroded fBm hills, ridged mountains, wall at the border so there is no horizon gap, a lake basin. Height
  grid 1025x1025 (2 m), built in about 50 ms on 24 cores. 16x16 chunks, 4 levels of detail (64, 32, 16, 8 quads) with
  skirts. Coarse levels average the heights they cover, so they do not alias.
- **Terrain material:** grass, rock, dirt. Rock is triplanar; grass and dirt are top-down with a second large sample to
  hide repeats. Weights come from slope, height, shoreline and noise, with height-blend edges. Textures are CC0 Poly Haven
  1k JPG (`assets/ocak_landscape/LICENSE.txt`). Mips are built on the CPU with `MaterialMip`. Far away each layer fades to
  its mean colour plus large-scale variation, because a repeating tile shows as a grid even at its lowest mip.
- **Scatter (seeded):** about 4.6k trees (2 pines, 1 oak, each with a high and a low mesh through `VisibilityRange`), about
  5.3k rocks (triplanar rock material, size-based cull distance), grass tufts baked per 32 m cell and streamed around the
  camera in two densities.
- **Water:** one plane, `AlphaMode::Blend`. Procedural tileable fBm normal map, three rotated scrolling layers, gusts,
  distance flattening and roughening against sparkle. Depth uses the exact terrain height texture (R32Float), so colour
  goes shallow to deep, and foam forms on the shoreline. Fresnel lifts alpha at grazing angles.
- **Sky:** Bevy physical atmosphere, sun disk, 4 cascades at 4096, aerial perspective from the atmosphere.

## Numbers (RTX 4080, release, 1280x720, TAA, 4096 shadow maps, other agents were using the machine)

Wall time is noisy here, per view runs were 7 to 15 ms with outliers to 70 ms when others rendered. GPU timestamps are
steadier.

| Run | frame time average | gpu frame |
| --- | --- | --- |
| quiet run 1 | 15.9 ms | 2.55 ms |
| run 2 | 20.4 ms | 3.86 ms |
| run 3 | 13.6 ms | 2.91 ms |

Biggest GPU passes (run 1): light probe irradiance 0.39 ms, main opaque 0.43 ms, atmosphere LUTs 0.22 ms, radiance map
0.20 ms. The wall time is above the GPU time, so the example is CPU bound (about 10k entities, 4 shadow cascades).

Startup: heightfield 50 ms, textures 170 ms, scatter 8 ms, setup 250 ms.

Not measured: a clean A/B of the rock and far-tree culling. The machine was too noisy to see it.

## Decided

- Forward rendering with TAA, not deferred: transparent water needs forward.
- Water depth from the height texture, not the depth buffer: exact and cheap.
- Water gets no aerial perspective, because the atmosphere pass runs before the transparent pass. Distant water is clear.
- Textures are committed (6.6 MB of JPG), under the 20 MB limit.
- Run without `--no-default-features` pulls all of Bevy; the trimmed Ocak profile is the supported one.

## Unfinished

- Water reflects the sky only, not the mountains. Needs SSR or a planar reflection for the lake.
- Water gets no aerial haze at range.
- Trees are low-poly stacked cones and blobs with vertex colour. They read as stylised. No alpha-card foliage,
  no wind on trees or grass, no translucency.
- Grass is baked geometry, not GPU-instanced with wind. Grass colour at near range is dark because only a handful of
  vertex colours are used.
- Terrain far meadows look flat and yellow-green; no per-region variation such as flowers or dry patches.
- A flat shaded facet can be seen on one far slope in `forest_ridge` (a chunk border at a level of detail change).
- No erosion pass (thermal, hydraulic) on the height grid, no rivers.
- No snow, no clouds, no volumetric fog.
- `RenderDiagnosticsPlugin` only runs with `--bench`.

## Best next step

Add a planar or screen-space reflection to the water and aerial haze on it. It is the biggest realism gap on the lake
view. After that: wind on grass and trees (a vertex shader on the extension), then swap the tree meshes for scanned or
authored CC0 models.
