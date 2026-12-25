use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use bevy::{
    app::SubApp,
    camera::RenderTarget,
    diagnostic::DiagnosticsStore,
    ecs::schedule::{ScheduleLabel, SingleThreadedExecutor},
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
        RenderApp,
    },
};

#[derive(Resource)]
pub struct BenchmarkMode;

/// Holds back the warm-up while it exists. A scene that loads files inserts this and removes it
/// once everything is in place, so that the last frame shows the same picture on every run.
#[derive(Resource)]
#[allow(dead_code, reason = "only scenes that load files need it")]
pub struct WaitForScene;

/// Wall time of each stage, one entry per frame. Waits inside a stage count towards it.
#[derive(Default)]
struct StageTimes {
    main: Vec<Duration>,
    extract: Vec<Duration>,
    render: Vec<Duration>,
}

type SharedTimes = Arc<Mutex<StageTimes>>;

#[derive(ScheduleLabel, Debug, Hash, PartialEq, Eq, Clone)]
struct TimedUpdate;

/// Makes `app` run its update schedule inside a timed one.
fn time_update(app: &mut SubApp, mut record: impl FnMut(Duration) + Send + Sync + 'static) {
    let update = app.update_schedule.expect("the app has an update schedule");
    let mut timed = Schedule::new(TimedUpdate);
    timed.set_executor(SingleThreadedExecutor::new());
    timed.add_systems(move |world: &mut World| {
        let start = Instant::now();
        world.run_schedule(update);
        record(start.elapsed());
    });
    app.add_schedule(timed);
    app.update_schedule = Some(TimedUpdate.intern());
}

fn time_stages(app: &mut App) -> SharedTimes {
    let times = SharedTimes::default();
    let main = times.clone();
    time_update(app.main_mut(), move |time| {
        main.lock().unwrap().main.push(time);
    });
    let render_app = app.sub_app_mut(RenderApp);
    let render = times.clone();
    time_update(render_app, move |time| {
        render.lock().unwrap().render.push(time);
    });
    let mut extract = render_app
        .take_extract()
        .expect("the render app has an extract function");
    let extracted = times.clone();
    render_app.set_extract(move |main_world, render_world| {
        let start = Instant::now();
        extract(main_world, render_world);
        extracted.lock().unwrap().extract.push(start.elapsed());
    });
    times
}

/// Shares `BENCH_THREADS` threads between the task pools, so that a PC can show the shape of a frame
/// on a phone. Call it before the app is built: the first one to make the pools wins.
#[allow(dead_code, reason = "not every scene is measured with few threads")]
pub fn limit_threads() {
    if let Some(threads) = std::env::var("BENCH_THREADS")
        .ok()
        .and_then(|threads| threads.parse().ok())
    {
        TaskPoolOptions::with_num_threads(threads).create_default_pools();
    }
}

/// Times whichever single camera the scene spawned, 2D or 3D.
pub fn install(app: &mut App, shots: Option<PathBuf>) {
    app.insert_resource(BenchmarkMode);
    if !app.is_plugin_added::<RenderDiagnosticsPlugin>() {
        app.add_plugins(RenderDiagnosticsPlugin);
    }
    // The camera draws into a picture. A window would only show an empty frame on the screen.
    let world = app.main_mut().world_mut();
    for mut window in world.query::<&mut Window>().iter_mut(world) {
        window.visible = false;
    }
    let times = time_stages(app);
    app.add_systems(
        PostStartup,
        move |mut commands: Commands,
              mut images: ResMut<Assets<Image>>,
              cameras: Query<Entity, With<Camera>>| {
            let camera = cameras
                .single()
                .expect("the offscreen bench needs exactly one camera");
            let mut image =
                Image::new_target_texture(960, 540, TextureFormat::Rgba8UnormSrgb, None);
            image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
            let target = images.add(image);
            commands
                .entity(camera)
                .insert(RenderTarget::Image(target.clone().into()));
            commands.insert_resource(Bench {
                target,
                shots: shots.clone(),
                frame: 0,
                start: None,
                times: times.clone(),
            });
        },
    );
    app.add_systems(Last, measure);
}

#[derive(Resource)]
struct Bench {
    target: Handle<Image>,
    shots: Option<PathBuf>,
    frame: usize,
    start: Option<Instant>,
    times: SharedTimes,
}

fn measure(
    mut commands: Commands,
    mut bench: ResMut<Bench>,
    diagnostics: Res<DiagnosticsStore>,
    wait: Option<Res<WaitForScene>>,
    mut exit: MessageWriter<AppExit>,
) {
    if wait.is_some() {
        return;
    }
    bench.frame += 1;
    match bench.frame {
        90 => {
            *bench.times.lock().unwrap() = StageTimes::default();
            bench.start = Some(Instant::now());
        }
        210 => {
            println!(
                "frame time average: {:.4} ms",
                bench.start.unwrap().elapsed().as_secs_f64() * 1000.0 / 120.0
            );
            let times = std::mem::take(&mut *bench.times.lock().unwrap());
            for (stage, times) in [
                ("main schedule", times.main),
                ("extract", times.extract),
                ("render schedule", times.render),
            ] {
                let average = times.iter().sum::<Duration>().as_secs_f64() * 1000.0
                    / times.len().max(1) as f64;
                println!("{stage} average: {average:.4} ms");
            }
            for d in diagnostics.iter() {
                let path = d.path().to_string();
                if let Some(pass) = path.strip_suffix("/elapsed_gpu") {
                    let mut values: Vec<_> = d.values().copied().collect();
                    if values.is_empty() {
                        continue;
                    }
                    values.sort_by(f64::total_cmp);
                    let median = values[values.len() / 2];
                    if pass == "render/gpu_frame" {
                        println!("gpu frame: {median:.4} ms");
                    } else {
                        println!("gpu pass {pass}: {median:.4} ms");
                    }
                }
            }
            if let Some(dir) = &bench.shots {
                std::fs::create_dir_all(dir).unwrap();
                commands
                    .spawn(Screenshot::image(bench.target.clone()))
                    .observe(save_to_disk(dir.join("view.png")))
                    .observe(
                        |_: On<ScreenshotCaptured>, mut exit: MessageWriter<AppExit>| {
                            exit.write(AppExit::Success);
                        },
                    );
            } else {
                exit.write(AppExit::Success);
            }
        }
        _ => {}
    }
}
