# ocak-showcase2

**Outcome:** The showcase now has a clean denoised interior, real Poly Haven trees with real leaf geometry, a varied ground with dirt patches, grass tufts and wildflowers, and hazy distant hills. Clouds are not good enough yet and are off by default. Glass did not happen (Solari alpha has not landed).

## What a stranger can do now

```text
python ocak/showcase_assets.py          # once. Adds Poly Haven trees (about 450 MB, gitignored) to the round-one assets
cargo run --release --example ocak_showcase --no-default-features --features ocak,png,free_camera
```

Add `-- --shoot DIR` (PNG per view), `-- --bench`, `--size 1280x720`, `--views hero,interior` as before.

Knobs (env vars, no rebuild): `SHOWCASE_DENOISE=0` and `SHOWCASE_RESTIR=1`, `SHOWCASE_DRESS=0` (no tiles, tufts, flowers, patches), `SHOWCASE_CLOUDS=1` (the cloud experiment), `SHOWCASE_FAR` (hill distance and size scale, default 5), `SHOWCASE_AERIAL` (aerial-view range in m, default 24000).

## Pictures (before = round one, after = now)

Side by side: `docs/swarm/shots/ocak-showcase2/pairs/` (`01_hero` ... `06_sunward`, left before, right after).
Full-size after shots (1920x1080 JPEG): `docs/swarm/shots/ocak-showcase2/final/`.

## What changed, biggest win first

1. **Denoiser on** (from `swarm/ocak-denoise`, merged). `SolariLighting { denoise: true }`. The interior grain from round one is gone at 1080p (compare `03_interior`). One line in the example.
2. **Real trees.** Poly Haven `island_tree_01`, `island_tree_02`, `tree_small_02` (CC0, 1k textures, 1 to 2 million triangles each, leaves are real cut geometry, so no alpha test is needed). They replace the blob trees near the house. Placement keeps their shadow lines off the house, as in round one. Far cypress blobs remain as silhouettes. Shrubs and fir/pine (alpha leaf cards) were not used: Solari cannot alpha-test yet.
3. **Ground.**
   - Colour drift: 1.5 m tiles, one shared quad, one material each, world-aligned UVs, tinted by large-scale noise (lush green to sun-dried, a few worn spots). The 2.5 m texture runs on across tiles, so no visible repeat. Solari has no vertex colours, which is why tiles were used.
   - 17 dirt patches with noisy edges and a greener skirt.
   - 24 000 grass tufts (9 blades each, density follows a meadow noise) and 24 flower drifts.
   - The terrace is now a visible stone slab. In round one it sat level with the grass and was hidden.
4. **Distance.** The aerial-view LUT used 32 slices over 32 km, so nothing under 1 km got haze. Now 24 km, and the hills sit 5 times farther and 5 times bigger (same size on screen). The atmosphere now blues and softens them. The ground is 8 km wide so the horizon does not end early.
5. **Clouds (not shipped).** Geometry cumulus built from displaced spheres, raster only (no `RaytracingMesh3d`), so they get lit but do not shadow. First try as ray-traced geometry showed speckle from self-shadowing. The raster-only version is clean but reads as toy puffs. Left in the code behind `SHOWCASE_CLOUDS=1`.
6. **Warm-up waits for glTF loads.** A shot used to fire before the big trees loaded and came out empty. The counter now holds until every glTF root has children.

## Numbers (RTX 4080, release, 1920x1080, `--bench`)

Machine was shared, so wall time is noisy. Runs of the same binary:

| run | hero | doorway | interior | materials | low | sunward | average |
|---|---|---|---|---|---|---|---|
| dressing on, 1 | 43.1 | 50.7 | 66.9 | 56.9 | 34.6 | 35.6 | 48.0 ms |
| dressing off | n/a | n/a | n/a | n/a | n/a | n/a | 16.0 ms |

GPU timestamps (last view, more steady): whole frame 6.8 ms with dressing on (4.9 ms in a separate run with it off), Solari lighting pass 0.50 ms, world cache 0.20 ms. Not a clean A B B A: the machine never went quiet, so treat the wall-clock averages as an upper bound. A quieter run in the same session read 7 to 9 ms per view for views 2 to 5 (hero 30 ms includes the first-view cost). The dressing adds about 30 000 instances and about 8 000 materials, which costs some BLAS and TLAS build time at load and some per-frame work. Loading takes longer (the trees are about 6 million triangles).

## Honest gaps

1. **Clouds** are not usable yet. A real answer is volumetric clouds in the atmosphere pass, or a Solari-aware translucent material.
2. **Glass** is still open frames. `ocak-solari-alpha` had no commits when I looked.
3. The cypress blobs (far, silhouettes) and the rocks (squashed spheres) still look like primitives. Rocks are the most visible leftover in the hero.
4. Backlit grass blades go dark: Solari has no translucency, so light does not pass through a blade. Facing the sun they glow, in 06 they look good.
5. No shrubs or flowers from models, only generated geometry.
6. I did not merge `ocak-camera` (DOF) or `ocak-terrain`: neither had landed anything usable when I checked. I did not use `ocak-realism`'s plugin directly (it is merged into the branch, but the example keeps its own tuned sun and exposure per view).
7. `SolariSunTint` is still manual.

## Decided

- Decided: tiles for ground tint, because Solari ignores vertex colours and a second texture layer would need a material change.
- Decided: clouds off by default, since a plain sky beats toy clouds.
- Decided: trees only from Poly Haven with real leaf geometry, since alpha cards would show black corners.
- Decided: terrace top raised to 2 cm so it no longer fights the grass for the surface.
- Decided: no `Speed before:` line. The commits add scene content and a loader wait, not an engine speed change.

## Credits

- Denoiser: `swarm/ocak-denoise`. Daylight preset: `swarm/ocak-realism` (merged, not used by the example).
- Trees: Poly Haven (CC0). Textures: ambientCG (CC0). Props: Khronos glTF sample assets (CC0 1.0).

## Best next step

Land `ocak-solari-alpha`, then (a) put real glass in the windows, (b) add alpha-masked shrubs and fir and cypress models, (c) try a cloud layer again, in the atmosphere pass rather than as geometry.
