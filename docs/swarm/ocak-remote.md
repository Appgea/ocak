An agent changed the sun and camera in a running lighting example and saved two 1280×720 screenshots in 3.67 seconds.

## Try it

From the repository root in PowerShell, start the example.

```powershell
$env:CARGO_BUILD_JOBS = "8"
$env:RUSTC_WRAPPER = "sccache"
cargo run --example lighting --no-default-features --features ocak_dev
```

Once the scene appears, run this in another terminal from the same directory.

```powershell
python docs/swarm/ocak-remote-demo.py target/remote-proof/replay
```

The demo pauses simulation, saves the first image, changes the sunlight from 10,000 to 50,000 lux, moves the camera and saves the second image. It prints elapsed time and renderer statistics. The timer starts immediately before the first capture and stops when the second PNG is saved.

![Scene with the original camera at 10,000 lux](shots/ocak-remote/before.png)

![Closer view from the second camera at 50,000 lux](shots/ocak-remote/after.png)

## Measurements

Decided: use one Python process for the timed workflow. Two runs took 3.86 and 3.67 seconds on an RTX 4080 using Vulkan. Starting Python separately for each command took 8.69 and 10.19 seconds on the shared machine. Both images contained scene detail. Across the original frames, 65.45% of pixels changed by more than 15 levels in at least one RGB channel.

The second capture reported 398 entities, 27 tracked draw submissions and 3.17 ms of GPU frame time. The main opaque pass took 0.115 ms. The real frame interval sampled after capture was 550 ms during a concurrent build. It measures the capture workload on a busy machine.

## Other checks

The client found the named sun, captured a nonblank offscreen PNG and loaded the bundled torus glTF. The mesh count rose from 9 to 10 and returned to 9 after despawn. The two Rust tests passed. They cover named light edits, ambiguous names and exact simulation step counts.

```powershell
python ocak/remote.py query DirectionalLight
python ocak/remote.py set "Sun/DirectionalLight.illuminance" 50000
python ocak/remote.py step 10
python ocak/remote.py shot target/remote-proof/offscreen.png --offscreen
cargo test -p bevy_internal --features ocak_dev --lib ocak_remote::tests
```

## Remaining limits

Capture keeps only the newest ticket. Give each request its own result before using simultaneous capture clients. Draw counts cover tracked render passes, count each multidraw submission once and exclude direct wgpu calls.
