# ocak-showcase

**Outcome:** Ocak now has a flagship scene, `ocak_showcase`: a golden-hour villa lit by Solari raytraced GI under a physical atmosphere sky, with sun beams, CC0 PBR materials and six fixed views. It runs on this RTX 4080 (Vulkan/DX12 ray query works, no DLSS needed). It is not UE5 level yet. See "Honest gaps".

## What a stranger can do now

```text
python ocak/showcase_assets.py          # once. ~110 MB of CC0 textures and models into assets/ocak_showcase/ (gitignored)
cargo run --release --example ocak_showcase --no-default-features --features ocak,png,free_camera
```

- Interactive: WASD + mouse, keys `1`-`6` jump to the six views.
- `-- --shoot DIR` writes one PNG per view (offscreen `Image` + `Screenshot::image`), exits on its own. `--views hero,interior`, `--size 1280x720`, `--warmup N` are optional.
- `-- --bench` prints `view NAME: X ms` per view and `frame time average: X ms`, plus GPU pass timings, exits on its own.
- Tuning without a rebuild: `SHOWCASE_FOG`, `SHOWCASE_DUST`, `SHOWCASE_SUN`, `SHOWCASE_TINT`, `SHOWCASE_EV` (env vars).

## Engine change (small, in `crates/bevy_solari`)

`SolariSunTint` (new component on a `DirectionalLight`). Why: the atmosphere reads the light's colour to paint the sky, and raster shading multiplies the sun by the atmosphere's transmittance. Solari does neither, so a low sun was white. A white sun gave a daylight look; colouring the light itself turned the sky brown (first picture in `iterations/it0.jpg`). The example computes the real sunlight left after the atmosphere at the sun's elevation (Rayleigh + Mie + ozone, same numbers as `ScatteringMedium::earth`): `(0.71, 0.45, 0.22)` at 8 degrees. Solari multiplies the light by it, the sky stays correct.

## Pictures

Final views (1920x1080, JPEG copies of what `--shoot` writes as PNG): `docs/swarm/shots/ocak-showcase/final/`
`01_hero`, `02_doorway`, `03_interior`, `04_materials`, `05_terrace_low`, `06_sunward`.

Before and after, one contact sheet per iteration, `docs/swarm/shots/ocak-showcase/iterations/`:

| step | what changed | biggest gap it fixed |
|---|---|---|
| it0 | first render | Solari + atmosphere run; sky is muddy brown, only the sun is wrong |
| tint_0_1_2 | sun tint off / physical / x2 | proves `SolariSunTint` works; white sun reads as midday |
| it1 | white sun + tint, glTF props | colour of the light |
| it2 | roughness floors, dust volume | ground looked like water (glossy grass), no beams |
| it3 | trees, hills | empty horizon; trees on the sun side shadowed the whole yard |
| it4 | removed sun-side trees, brighter foliage | scene too dark and dull |
| it5 | sun swung toward the camera | facade barely lit |
| it7 | sun at 8 degrees, per-view exposure | not golden enough; far trees sat on the sun line and blocked the sun for the whole yard (found by looking at the black table legs in view 04) |
| it8 | far trees moved 9 degrees off the sun line | final lighting |

## Numbers (1920x1080, RTX 4080, release, `--bench`)

Machine was shared with ~12 other agents building and rendering, so wall time is noisy. Two runs:

| run | hero | doorway | interior | materials | low | sunward | average |
|---|---|---|---|---|---|---|---|
| 1 | 29.8 | 10.3 | 7.3 | 13.1 | 7.4 | 8.6 | **12.7 ms** |
| 2 | 46.0 | 27.1 | 9.3 | 11.8 | 24.7 | 15.3 | 22.4 ms |

Quiet-moment numbers are the better guide: interior 7.3 ms, low terrace 7.4 ms (about 135 fps). GPU timestamps for the last view: whole frame 4.6 to 9.0 ms; Solari lighting pass 0.46 to 0.82 ms, world cache 0.13 to 0.19 ms (smoothed, last view only). I did not run a clean A B B A because the machine never went quiet. Treat the averages as an upper bound.

`--shoot` of all six views at 1080p takes about 5 minutes under that load (200 warm-up frames for view one, 100 for the rest, so Solari can converge).

## What is in the scene

Plaster villa with pitched tile roof, open French doors, side opening for the low sun, wooden floor, dining set, sideboard with a warm emissive lamp, pergola, outdoor table with a row of material spheres (chrome, gold, copper, red ceramic, matte, stone), cypresses, olive-like trees, hills, dry-stone wall.
Textures: ambientCG (CC0) Plaster007, Planks040, Grass004, PavingStones153, Rock064, RoofingTiles013A, Wood099, Metal064, Ground037, Fabric087. Models: Khronos glTF-Sample-Assets (CC0 1.0, checked in each README): FlightHelmet, Lantern, WaterBottle, AntiqueCamera. All downloaded by `ocak/showcase_assets.py`, not committed.

Lighting stack: `DirectionalLight` (RAW_SUNLIGHT, white) + `SolariSunTint`, `Atmosphere::earth` + `AtmosphereEnvironmentMapLight` for sky and ambient, `SolariLighting`, two `FogVolume`s (thin haze, plus dust inside the house so the beams show), `VolumetricFog`, AgX tonemapping, fixed exposure per view, subtle bloom (0.06), TAA.

## Honest gaps (biggest first)

1. **Noise.** No DLSS Ray Reconstruction here (no DLSS SDK on this PC). Shadowed interiors show grain at 1080p; the 100 warm-up frames hide it only partly. Best next step: build with `dlss` where the SDK exists, or add a spatial denoiser pass.
2. **Vegetation and props look like primitives.** Trees are squashed spheres, no alpha-masked leaves (Solari has no alpha test). That is what makes it read as "game", not UE5. Next: CC0 tree meshes with real geometry leaves (Poly Haven), or a grass/foliage mesh generator.
3. **No clouds, no glass.** Sky is clean gradient. Windows are open holes with frames, because Solari has no transmission. Light leaks: none seen.
4. **Flat grass.** One 2.5 m tile, visible repeat at distance. Needs macro variation and some scatter (flowers, dirt patches).
5. **Aerial perspective is weak** on the far ground and hills; they are flat colour at the horizon.
6. Film grain was not added (Ocak has no grain pass). Vignette and lens effects exist in `bevy_post_process` but are off.
7. `SolariSunTint` is manual. A proper fix is Solari sampling the atmosphere transmittance LUT itself.

## Decided

- Decided: example needs the `png` feature (`save_to_disk` writes PNG); it is listed in `required-features`, not added to the `ocak` feature.
- Decided: textures are loaded from the repo `assets/` folder by absolute path (`CARGO_MANIFEST_DIR`), so it runs from any directory.
- Decided: committed shots are JPEG copies (about 4 MB total); the PNG originals are 3 to 4 MB each. Run `--shoot` for exact PNGs.
- Decided: fixed per-view exposure rather than auto-exposure, so the bench views are repeatable.
- Decided: sun at 8 degrees, from the right and toward the camera. Everything tall on that side must stay off the sun line.
- Decided: no `Speed before:` line. This commit adds an example and one component, it does not change a speed.

## Best next step

Get a denoiser in (DLSS-RR on a machine with the SDK, or a SVGF-style pass), then replace the primitive trees with real foliage meshes. Those two are most of the distance to a UE5 demo look.
