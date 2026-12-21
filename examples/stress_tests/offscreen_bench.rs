use std::{path::PathBuf, time::Instant};

use bevy::{
    camera::RenderTarget,
    diagnostic::DiagnosticsStore,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot, ScreenshotCaptured},
    },
};

#[derive(Resource)]
pub struct BenchmarkMode;

pub fn install(app: &mut App, shots: Option<PathBuf>) {
    app.insert_resource(BenchmarkMode);
    if !app.is_plugin_added::<RenderDiagnosticsPlugin>() {
        app.add_plugins(RenderDiagnosticsPlugin);
    }
    app.add_systems(
        PostStartup,
        move |mut commands: Commands,
              mut images: ResMut<Assets<Image>>,
              camera: Single<Entity, With<Camera3d>>| {
            let mut image =
                Image::new_target_texture(960, 540, TextureFormat::Rgba8UnormSrgb, None);
            image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
            let target = images.add(image);
            commands
                .entity(*camera)
                .insert(RenderTarget::Image(target.clone().into()));
            commands.insert_resource(Bench {
                target,
                shots: shots.clone(),
                frame: 0,
                start: None,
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
}

fn measure(
    mut commands: Commands,
    mut bench: ResMut<Bench>,
    diagnostics: Res<DiagnosticsStore>,
    mut exit: MessageWriter<AppExit>,
) {
    bench.frame += 1;
    match bench.frame {
        90 => bench.start = Some(Instant::now()),
        210 => {
            println!(
                "frame time average: {:.4} ms",
                bench.start.unwrap().elapsed().as_secs_f64() * 1000.0 / 120.0
            );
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
