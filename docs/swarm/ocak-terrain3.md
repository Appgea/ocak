# ocak-terrain3: mountains a photographer would believe

**Outcome:** the needle spires are gone. The `ocak_landscape` example now has massive ridged ranges with broad
shoulders, 0.9 to 1.2 km walls around the valley, 2.5 km ranges out to 14 km, forest that follows slope, altitude and
moisture, and snow that follows altitude, hollows, lee slopes and wind. It reads far closer to an alpine photo.
It is not a photo yet (see "Where it falls short").

## What a stranger can now do

- Look at a valley with real scale: the lake sits at 0 m, walls climb to about 1000 m, ranges beyond reach 2.5 km
  (`regional height: max 2660 m` in the lab) and run to a hazy horizon 14 km away.
- Get the same land from `--seed N`. Two erosion runs happen on the GPU: a coarse regional one (28 km, 28 m cells,
  about 1 s) and the old fine one (2 km, 4 m cells, about 0.4 s).
- Tune the shape without a rebuild: `OCAK_TUNE="decay=0.36,wall0=0.6,wall1=1.7,amp_near=1800,amp_far=2000,crest=1.55,wobble=0.34,warp1=1100,warp2=260,f0=0.12,f1=0.46"`.
  Erosion: `OCAK_ERO_REG="iters=450,..."` (regional), `OCAK_ERO` (near), `OCAK_REG_STRENGTH=0..1`,
  `OCAK_ERO_LIVE=1` reads `erosion.wgsl` from disk.
- Put the camera anywhere with no rebuild: `OCAK_VIEW="ex,ey,ez,tx,ty,tz,sun_elev,sun_azim,ev100"` and `--views custom`
  (eye and target heights are metres above the ground).

## How to see it

```
export CARGO_BUILD_JOBS=6 RUSTC_WRAPPER=sccache
cargo build --release --example ocak_landscape --no-default-features --features ocak,free_camera
target/release/examples/ocak_landscape --shoot out --size 1280x720
target/release/examples/ocak_landscape --bench --size 1280x720
target/release/examples/ocak_landscape --erosion-lab lab    # no window: hillshades of near and regional land
python ocak/shots_to_jpg.py out docs/swarm/shots/ocak-terrain3 after
python ocak/contact_sheet.py sheet.jpg out lake_vista shore_grass forest_ridge overview golden_hour mountains
```

Views: `lake_vista shore_grass forest_ridge overview golden_hour mountains valley_east wall_close high_pano custom`.

## Screenshots

`docs/swarm/shots/ocak-terrain3/<view>_before.jpg` (terrain2) and `<view>_after.jpg` for `lake_vista`, `shore_grass`,
`forest_ridge`, `overview`, `golden_hour`, `mountains`. New views with no "before" (the old world had no such land):
`valley_east_after`, `wall_close_after`, `high_pano_after`. The camera of `shore_grass`, `overview` and the others is
the same as in terrain2 except `shore_grass`, which moved (the old spot is now inside a hill).

## What changed, step by step

1. **Shape.** `mountain_base` replaces the old base. A ridged multifractal (`ridged_mf`) where each octave is
   weighted by the one before. The old one halved the amplitude per octave while doubling the frequency, so every
   octave added the same slope, which is noise and spires. Now the amplitude falls by 0.36 per octave, the crest is
   rounded (`pow 1.55`), and two domain warps (1100 m and 260 m) bend ranges and make ridge lines meander. The wall
   edge wobbles at two scales, so there are spurs and bays, not an oval bowl. Height envelope: low walls near the
   valley, big ranges 4 to 9 km away, higher to the north.
2. **Erosion at two scales.** First the regional world (28 km, 1025^2) is eroded on the GPU with the same shader,
   given a `hscale` (cell size over 4 m) so the same rain digs deeper on a coarse grid, and soft strata benches. The
   change is added to the full-detail land, bicubic. Then the near world is eroded as before, faded to nothing at
   the world edge. The far ring uses the same function with fewer octaves (fractional, so rows do not step) plus
   the regional change. Thermal erosion (talus 0.85 to 1.3) gives scree and shoulders.
3. **Ecology maps.** New per-cell maps for the near and regional worlds: snow potential (altitude over a wobbling
   snow line, plus hollows and lee slopes from a wind direction, minus scoured ridges), forest density (altitude
   with a wobbling tree line, slope, moisture, patches) and moisture. They live in one 4 layer texture array with
   the erosion maps. Tree scatter, far canopy and the shader read the same forest map.
4. **Shader.** Snow from the map plus wind-streak noise, shed on steep faces except in hollows. Grass colour from
   moisture (straw to deep green) and altitude (olive). Rock: fine bands fade with distance, broad dipping bedding
   stays, big light and dark patches. Mid and far range gullies: biplanar ridged noise stretched in height, so ribs
   run down the faces (a first try aligned to the fall line swirled like wood grain, so it was dropped). Far forest
   is one averaged dark green, crowns only near. Texture tiles already faded to mean colour with macro variation.
5. **Distance.** The aerial perspective volume now reaches 24 km (128 depth slices). The ring goes to 14 km.
6. **Bugs found on the way.** A thin bright line followed the world edge: the ring and the coarse level of detail
   of the chunks disagreed by a few metres on steep slopes. The ring now starts 7 m under the edge, with a 150 m
   skirt. Ring rows with different octave counts left steps, so octaves are fractional.

## Numbers (1280x720, RTX 4080, shared GPU, A B B A, GPU timestamps)

| | terrain2 | terrain3 |
|---|---|---|
| gpu frame (ms) | 3.75, 3.46 | 5.81, 4.50 |
| frame time average (ms, noisy) | 3.97, 4.21 | 6.27, 6.04 |
| opaque pass (ms) | 0.69, 0.70 | 1.04, 0.93 |
| atmosphere LUTs (ms) | 0.56, 0.48 | 0.78, 0.55 |

Cost: about +1 to +2 ms GPU (4.5 to 5.8 ms is still 170 to 220 fps). The shader does three more map samples, the
rib normals and the larger forest, and there are 26 k trees (was 5 k). Startup: regional erosion 0.7 to 1 s,
regional world 0.9 s, near world and maps 1.1 s in all, ring 0.1 to 0.5 s.

## Where it still falls short (honest)

Reference photos (linked, not committed, Unsplash licence):
[Dolomites, snow range](https://unsplash.com/photos/a-mountain-range-covered-in-snow-under-a-blue-sky-UWP6ZzHrqfo),
[Swiss lake in a forest](https://unsplash.com/photos/a-lake-surrounded-by-mountains-in-the-middle-of-a-forest-0DUkSWVexMw),
[Patagonia range with forest](https://unsplash.com/photos/majestic-mountain-range-with-snow-capped-peaks-and-green-forest-KsofN-_EmTg).
I did not open them side by side in this run (no way to view web images here), so this comes from how those places
look in general against `lake_vista_after`, `valley_east_after`, `wall_close_after`:

- **Scale and silhouette now match the genre** (snow-capped massifs, broad shoulders, forested lower slopes, a
  hazed valley mouth in `valley_east`). The old needles are gone.
- **Faces are too uniform.** The 1 km walls are one long rib texture. Real walls (Dolomites) have towers, chimneys,
  ledges and clear strata. We have no overhangs, no cirques with lakes, no glaciers, no moraines.
- **Snow is a flat, soft cap** with no rock ridges poking through and little blue shadow. Photos show crisp
  snow edges, couloirs and cornices.
- **Trees are the old low-poly meshes.** Close up they read as a game, not a forest (see `forest_ridge`). Far forest
  is a colour, so there is no texture of individual crowns at 1 to 4 km.
- **The tall far ranges are mostly hidden** behind the near walls from valley level. `high_pano` shows them best.
- **Clouds, mist in the valley and snow plumes are missing**, which photos of these places nearly always have.
- The ribs are screen-space fakes: they do not change the silhouette.

## Unfinished and best next step

- A thin haze smear shows on the snow in `lake_vista` (a dark blotch at the top). Not traced.
- The sun shadow of the far ranges onto the valley is missing (shadow map reaches 1.2 km). A height-march in the
  terrain shader (the water shader already has one) would give the valley morning and evening shade.
- Best next step: real geometry for the faces. Run the near erosion at 1 m on tiles near the camera, and bake a
  tower and chimney layer from a second ridged noise with strata. Then impostor trees from a baked atlas.

Decided: regional erosion on the same shader with a vertical scale, not a new shader, so one set of tuning knobs
works. Decided: wall height 0.9 to 1.2 km inside the 2 km world and the 2 to 2.6 km ranges only in the ring, because
a 2.5 km peak needs 3 km of run and does not fit in 2 km. Decided: snow line 880 m and tree line 640 m above the lake,
which puts the snow on the walls and the far ranges and not on the valley. Decided: the `shore_grass` camera moved.
