# Ocak

Appgea's game engine. A fork of [Bevy](https://github.com/bevyengine/bevy) 0.20.1, kept close to upstream, trimmed and tuned for our games.

Why: owner, 2026-12-18. Engines built for people to click through are not what agents need. We take the best open engine,
cut what we do not use, and optimize what we do, measured on our own scenes.

## Use

```toml
ocak = { package = "bevy", git = "https://github.com/Appgea/ocak", rev = "<commit>", default-features = false, features = ["ocak"] }
```

Code then reads `use ocak::prelude::*;`. The `ocak` feature is native 3D with raytraced light (Solari), glTF, text and HUD.
A product adds any other Bevy feature it needs by name.

For outdoor games, add the daylight preset after the default plugins. Spawn a normal 3D camera.
The preset supplies the sky and sun and selects lighting for the render device.

```rust
use ocak::{prelude::*, realism::RealismPlugin};

App::new()
    .add_plugins((DefaultPlugins, RealismPlugin::default()))
    .add_systems(Startup, |mut commands: Commands| {
        commands.spawn((Camera3d::default(), Transform::from_xyz(0., 2., 6.)
            .looking_at(Vec3::ZERO, Vec3::Y)));
    })
    .run();
```

See the [daylight comparison](docs/swarm/ocak-realism.md) for the fixed views and mesh requirements.

Render: `cargo run --example ocak_landscape --no-default-features --features ocak_dev,x11 -- --views lake_vista --size 640x360 --shoot target/ocak-shots`

From the repository root, this writes the lake view to `target/ocak-shots/lake_vista.png`. On Linux it needs an X display.

## Driving a running game

Use `ocak_dev` for a native development build that uses `DefaultPlugins`. It serves JSON-RPC on loopback at port 15702. Use `ocak` for shipping builds.

Start the lighting example from the repository root and leave it running. On Linux, include the window backend in the features, for example `--features ocak_dev,x11`.

```sh
cargo run --example lighting --no-default-features --features ocak_dev
```

In a second terminal, capture the scene, change it and capture it again. The client needs only Python 3.

```sh
python ocak/remote.py pause
python ocak/remote.py query DirectionalLight
python ocak/remote.py shot before.png
python ocak/remote.py set "Sun/DirectionalLight.illuminance" 50000
python ocak/remote.py camera --position -3 2 4 --look-at 0 0.6 0
python ocak/remote.py shot after.png
python ocak/remote.py step 10
python ocak/remote.py stats
python ocak/remote.py scale 1
```

- `query [Component]` returns entity IDs, optional names and registered component names. Use an ID when names repeat. Field values use JSON. Nested fields use Bevy reflection paths.
- `camera` edits the active camera with the highest order. Use `--entity ID` to choose another. Positions, look-at coordinates and xyzw rotations are local to the parent.
- `shot FILE` captures the selected camera target, including an existing offscreen image. For a covered window, `shot FILE --offscreen` temporarily renders the camera to an image with the same size, scale and HUD. The first shot may take longer while shaders compile. The client retries an all-black window capture this way.
- `pause` freezes virtual time. `step N` schedules N rendered-loop updates with virtual time running, then pauses it. Systems that ignore virtual time still run. `scale FACTOR` resumes at the requested speed.
- `spawn models/torus/torus.gltf --position 0 1 0` starts loading scene zero from the asset directory and returns its root entity ID. Use `despawn ID` to remove it.
- `stats` reports real frame milliseconds, live entities, GPU pass milliseconds where timestamps are available, and draw submissions through Bevy's tracked render passes. A multidraw counts once. Direct wgpu commands bypass the counter.

For another client, POST a JSON-RPC 2.0 request with an `id`, a method such as `ocak.set` and an object of parameters. For example, use `{"entity":"Sun","component":"DirectionalLight","path":"illuminance","value":50000}`. Methods are `ocak.screenshot`, `ocak.camera.set`, `ocak.time.pause`, `ocak.time.step`, `ocak.time.scale`, `ocak.query`, `ocak.set`, `ocak.spawn_gltf`, `ocak.despawn` and `ocak.stats`. Screenshots return a ticket. Poll the same method with that ticket until it returns base64 PNG data in `png`. A new capture replaces the previous ticket.

## Rules

- Crates keep their `bevy_*` names, so Bevy releases merge. The product name is Ocak.
- Trim through features, never by deleting upstream crates.
- An optimization lands with a before and after from a product's bench, as `Speed before:` in the commit.
- Upgrade: `git fetch upstream --tags`, merge the release tag, keep `wgpu` equal to the Sèvres client's.
- GitHub Actions stay off. Bevy's workflows are removed.

## Judge by numbers

Owner, 2026-12-18: work in code and measure. Never tune by trying one look at a time, and never judge by eye.

- A product binary obeys the bench contract: `--bench` runs fixed views and prints `frame time average: X ms`,
  `--shoot DIR` writes one PNG per view, and both exit on their own.
- `python3 ocak/ab.py PRODUCT_DIR --a stock|REV --b REV [--runs 2] [--env K=V]` builds both engines, runs them
  A B B A, and prints JSON: build time, binary size, frame times, hardware GPU frame and per-pass medians, and each
  view's RMSE and changed pixels.
- A view is the same when RMSE is under 2% and under 0.5% of pixels move past a 6% fuzz. Solari is stochastic,
  so identical engines measure about 1% RMSE.
- A blank shot voids its run: macOS stops drawing a covered or off-screen window, and the frame time then reads
  falsely fast. Seen 2026-12-18: 17 ms black frames against 170 ms real ones.
  So a bench renders its camera to an offscreen `Image` and shoots with `Screenshot::image`, as Mese does.
- Metal per-pass GPU timestamps use pass-boundary `RenderPassTimestampWrites` and `ComputePassTimestampWrites` with
  a 4-frame `QuerySet` pool and TBDR overlap clamping (`render/gpu_frame/elapsed_gpu`). Loop time drifts up to 45%
  under shared GPU load; GPU timestamps stay steady within ~5%.

### Windows benchmark

From the checkout root in PowerShell, install the image comparison libraries and run a same-engine control:

```powershell
$env:CARGO_BUILD_JOBS = '6'
$env:RUSTC_WRAPPER = 'sccache'
$env:OCAK_AB_CACHE = "$PWD/target/ab-cache"
python -m pip install Pillow numpy
python ocak/ab.py ocak/bench --a stock --b stock --require-view blocks.png --env WGPU_BACKEND=vulkan
```

The included product renders a fixed 384 × 240 scene to an image. It warms up for 96 frames,
then measures 96 frames. Each update waits for the GPU. Screenshot readback runs after measurement.
The product prints the adapter, backend, and median hardware time for each pass. The GPU frame
spans the earliest and latest recorded timestamps. Nested or overlapping pass times can sum to more.

For DX12 raster timing, put the x64 Windows SDK folder containing dxcompiler.dll and dxil.dll on PATH, set `$env:WGPU_DX12_COMPILER = 'dxc'`, and use `--env WGPU_BACKEND=dx12 -- --raster`. On this RTX 4080 the DX12 backend does not expose the buffer binding arrays Solari requires. For an engine comparison,
replace the second `stock` with a pushed Ocak commit. Here `stock` means the product's unchanged
manifest, which points at this checkout for the included scene. Cargo build times include cache reuse.

Repeat `--require-view NAME.png` for each expected camera so a view missing from both builds fails the run.
The comparison still includes extra views. Mismatched names or dimensions and blank shots invalidate a run.

`changed_views` lists the pair numbers (starting at 1) where each view changed. An empty object means
all pairs matched. `image_pairs` holds the full comparisons and `images` keeps the last pair for existing
readers. RMSE uses normalized 8-bit RGB. `changed_pixels` counts pixels whose RGB root mean square
difference exceeds 6%. `changed_px` is that count divided by the number of pixels.

Each engine reports a median for GPU passes measured in every run. When a pass appears only sometimes,
`gpu_passes_missing` lists its missing run numbers (starting at 1) on that engine.

## Game kit

`crates/ocak_game` is the starter every new game copies: rebindable input actions (keyboard, mouse, gamepad), a kinematic
third-person character (slopes, steps, jump, coyote time), an orbit camera that stays out of walls, Boot/Menu/Playing/
Paused states, menus (pause, settings, key binds), HUD, volume mix, and versioned settings and save files. It adds no
physics dependency. Level geometry is oriented boxes marked `Solid`.

- Play: `cargo run -p ocak_game --release --example ocak_starter`
- Bench and pictures: `... --example ocak_starter -- --bench --shoot DIR`
- Tests: `cargo test -p ocak_game --lib`
- Products can use the `ocak_game` feature profile (the `ocak` set plus PNG, audio, gamepads and serde on engine types).
- Notes and numbers: `docs/swarm/ocak-gamekit.md`.

## Showcase scene

`examples/showcase/ocak_showcase.rs`: golden-hour villa with Solari GI, atmosphere sky, volumetric beams, CC0 PBR.
`python ocak/showcase_assets.py` once, then
`cargo run --release --example ocak_showcase --no-default-features --features ocak,png,free_camera`
(add `-- --bench` or `-- --shoot DIR`). Details: `docs/swarm/ocak-showcase.md`.

## Who uses it

- Constantinople's Mese slice: `sevres/tools/engine/city/bevy`, run with `--bench` and `--shoot DIR`.
- Sèvres native client (`ocak_strategy` feature): `sevres/apps/ocak`, run with `npm run play:ocak` or `--bench --shoot DIR`.

## License

MIT or Apache-2.0, at your option, as Bevy: `LICENSE-MIT` and `LICENSE-APACHE`.
Bevy is the work of its contributors. Their copyright notices stay in place.
