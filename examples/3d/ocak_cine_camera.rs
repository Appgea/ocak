//! A physical, cinematic camera: `OcakCineCamera`.
//!
//! The camera is set up with the numbers a film crew uses: focal length, f-stop, shutter speed, ISO
//! and focus. Each one drives the matching effect. Aperture sets the bokeh size, shutter speed sets
//! motion blur, ISO sets film grain, and all three set the exposure.
//!
//! ```text
//! cargo run --release --example ocak_cine_camera --features "ocak,png,mesh_picking,smaa_luts"
//! ```
//!
//! ## Controls (window mode)
//!
//! | Key                | Action                                   |
//! |:-------------------|:-----------------------------------------|
//! | `Left` / `Right`   | Previous / next view                     |
//! | `Q` / `A`          | Aperture, one third stop wider / smaller |
//! | `W` / `S`          | Focal length +5 / -5 mm                  |
//! | `E` / `D`          | Shutter time, one third stop longer / shorter |
//! | `R` / `F`          | ISO, one third stop up / down            |
//! | `T` / `G`          | Exposure compensation +/- 1/3 stop       |
//! | `Z`                | Manual / auto exposure                   |
//! | `X`                | Cycle metering: average, center, spot    |
//! | `C`                | Cycle focus: manual, hero, far, center ray |
//!
//! ## Bench contract
//!
//! * `--bench` runs every view, prints `frame time average: X ms` and exits.
//! * `--shoot DIR` renders every view offscreen, writes one PNG per view into `DIR` and exits.
//! * `--view NAME` limits either one to a single view.

use std::time::{Duration, Instant};

use argh::FromArgs;
use bevy::{
    app::AppExit,
    camera::RenderTarget,
    core_pipeline::tonemapping::Tonemapping,
    anti_alias::smaa::Smaa,
    post_process::{
        bloom::Bloom,
        cine::{
            CineExposure, CineFocus, CineLens, CineMetering, OcakCineCamera, OcakCineCameraPlugin,
        },
        dof::DepthOfFieldMode,
    },
    prelude::*,
    render::{
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{save_to_disk, Screenshot},
    },
    time::TimeUpdateStrategy,
    window::ExitCondition,
};

/// A physical camera demo.
#[derive(FromArgs, Resource, Clone)]
struct Args {
    /// run every view and print the average frame time, then exit.
    #[argh(switch)]
    bench: bool,
    /// render every view offscreen and write one PNG per view into this folder, then exit.
    #[argh(option)]
    shoot: Option<String>,
    /// only run the view with this name.
    #[argh(option)]
    view: Option<String>,
    /// force the depth of field mode in every view: `gaussian`, `hex` or `polygon`.
    #[argh(option)]
    bokeh: Option<String>,
    /// width in pixels of the offscreen picture.
    #[argh(option, default = "1920")]
    width: u32,
    /// height in pixels of the offscreen picture.
    #[argh(option, default = "1080")]
    height: u32,
}

impl Args {
    fn headless(&self) -> bool {
        self.bench || self.shoot.is_some()
    }
}

/// The one simulated frame time, in seconds. Fixed so that motion blur is the same on every machine.
const FRAME_DT: f32 = 1.0 / 60.0;

/// Where the hero is, 6 m in front of the start of the camera.
const HERO_POS: Vec3 = Vec3::new(0.7, 1.0, 3.0);
/// The far sculpture, about 19 m from the camera.
const FAR_POS: Vec3 = Vec3::new(-1.6, 1.5, -10.0);
const CAMERA_START: Vec3 = Vec3::new(0.0, 1.45, 13.0);

#[derive(Component)]
struct Hero;
#[derive(Component)]
struct FarSculpture;
#[derive(Component)]
struct CineCam;
#[derive(Component)]
struct Hud;

/// One scripted view: a name, a timeline, and the frame the picture is taken at.
struct View {
    name: &'static str,
    /// The picture is taken after this many frames.
    shot_frame: u32,
    /// Sets the camera up at frame 0 and moves it as the frames go by.
    script: fn(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs),
}

#[derive(Resource, Clone, Copy)]
struct SceneRefs {
    hero: Entity,
    far: Entity,
}

const VIEWS: &[View] = &[
    View {
        name: "01_f1_4_portrait",
        shot_frame: 90,
        script: view_f14,
    },
    View {
        name: "02_f8_deep",
        shot_frame: 90,
        script: view_f8,
    },
    View {
        name: "03_pan_1_30s_motion_blur",
        shot_frame: 45,
        script: view_pan,
    },
    View {
        name: "04_autofocus_pull_midway",
        shot_frame: 38,
        script: view_pull_mid,
    },
    View {
        name: "05_autofocus_pull_far",
        shot_frame: 150,
        script: view_pull_far,
    },
    View {
        name: "06_bokeh_5_blades_cats_eye",
        shot_frame: 90,
        script: view_bokeh_blades,
    },
    View {
        name: "07_bokeh_anamorphic_2x",
        shot_frame: 90,
        script: view_anamorphic,
    },
    View {
        name: "08_manual_overexposed",
        shot_frame: 120,
        script: view_manual_over,
    },
    View {
        name: "09_auto_exposure_spot",
        shot_frame: 200,
        script: view_auto_exposed,
    },
    View {
        name: "10_iso_6400_grain",
        shot_frame: 90,
        script: view_iso_grain,
    },
];

/// The base setup that every view starts from. A full frame sensor, a 180 degree shutter.
fn base_camera() -> OcakCineCamera {
    OcakCineCamera {
        sensor_width_mm: 36.0,
        focal_length_mm: 85.0,
        aperture: 1.4,
        // Bright key light: about EV 11.9, so f/1.4 needs 1/2000 s.
        shutter_speed_s: 1.0 / 2000.0,
        iso: 100.0,
        focus: CineFocus::Target(Entity::PLACEHOLDER),
        focus_distance_m: 6.0,
        autofocus_speed: 6.0,
        motion_blur: true,
        ..default()
    }
}

fn reset_pose(tf: &mut Transform) {
    *tf = Transform::from_translation(CAMERA_START).looking_at(Vec3::new(0.7, 0.8, 3.0), Vec3::Y);
}

fn view_f14(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        reset_pose(tf);
    }
}

fn view_f8(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        // Same exposure as f/1.4 at 1/2000 s: the shutter gets 5.7 stops longer, 1/60 s.
        cam.aperture = 8.0;
        cam.shutter_speed_s = 1.0 / 60.0;
        reset_pose(tf);
    }
}

fn view_pan(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focal_length_mm = 35.0;
        cam.aperture = 8.0;
        // 1/30 s at ISO 50 has the same exposure as 1/60 s at ISO 100.
        cam.shutter_speed_s = 1.0 / 30.0;
        cam.iso = 50.0;
        cam.focus = CineFocus::Target(scene.hero);
        // Start 20 degrees to the left of straight ahead.
        *tf = Transform::from_translation(CAMERA_START)
            .with_rotation(Quat::from_rotation_y(20.0f32.to_radians()));
    } else {
        // Then pan right at 40 degrees a second.
        tf.rotate_y(-(40.0f32.to_radians()) * FRAME_DT);
    }
}

fn view_pull_mid(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        cam.focus_distance_m = 6.0;
        reset_pose(tf);
    }
    // Hold on the hero, then pull to the far sculpture at frame 30.
    if frame == 30 {
        cam.focus = CineFocus::Target(scene.far);
    }
}

fn view_pull_far(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    view_pull_mid(frame, cam, tf, scene);
}

fn view_bokeh_blades(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        cam.lens = CineLens {
            blade_count: 5,
            blade_rotation: 0.3,
            cats_eye: 0.9,
            ..CineLens::default()
        };
        // Look at the lights behind the hero.
        *tf = Transform::from_translation(CAMERA_START).looking_at(Vec3::new(0.7, 1.1, 2.0), Vec3::Y);
    }
}

fn view_anamorphic(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        cam.lens = CineLens {
            blade_count: 0,
            cats_eye: 0.0,
            anamorphic_squeeze: 2.0,
            ..CineLens::default()
        };
        // A 2x anamorphic sees twice the width at the same focal length.
        cam.focal_length_mm = 85.0;
        reset_pose(tf);
    }
}

fn view_manual_over(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        // f/2.8, 1/48 s, ISO 100 is EV 8.6: 3.3 stops too much light for this scene.
        cam.aperture = 2.8;
        cam.shutter_speed_s = 1.0 / 48.0;
        reset_pose(tf);
    }
}

fn view_iso_grain(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        // ISO 6400 is six stops over ISO 100, so the shutter is six stops shorter than at 1/60 s:
        // the same EV 11.9 as the other views, and a lot of grain.
        cam.aperture = 8.0;
        cam.shutter_speed_s = 1.0 / 3840.0;
        cam.iso = 6400.0;
        reset_pose(tf);
    }
}

fn view_auto_exposed(frame: u32, cam: &mut OcakCineCamera, tf: &mut Transform, scene: &SceneRefs) {
    if frame == 0 {
        // The same wrong physical setting as the last view, but the meter fixes the brightness.
        *cam = base_camera();
        cam.focus = CineFocus::Target(scene.hero);
        cam.aperture = 2.8;
        cam.shutter_speed_s = 1.0 / 48.0;
        cam.exposure = CineExposure::Auto;
        // Spot: meter only the hero in the middle, not the dark backdrop.
        cam.metering = CineMetering::Spot;
        cam.adapt_speed_up = 6.0;
        cam.adapt_speed_down = 6.0;
        reset_pose(tf);
    }
}

/// Which view is running and how far along it is.
#[derive(Resource)]
struct Runner {
    views: Vec<usize>,
    /// Position in `views`.
    current: usize,
    frame: u32,
    /// Frames left to wait after asking for a screenshot.
    cooldown: Option<u32>,
    /// Frames since the run started.
    total_frames: u32,
    frame_times: Vec<f32>,
    last_instant: Option<Instant>,
    target: Handle<Image>,
}

fn main() {
    let args: Args = argh::from_env();
    let headless = args.headless();

    let mut views: Vec<usize> = (0..VIEWS.len()).collect();
    if let Some(name) = &args.view {
        views.retain(|&i| VIEWS[i].name.contains(name.as_str()));
        if views.is_empty() {
            eprintln!("no view matches `{name}`");
            for view in VIEWS {
                eprintln!("  {}", view.name);
            }
            std::process::exit(2);
        }
    }

    if let Some(dir) = &args.shoot {
        std::fs::create_dir_all(dir).expect("could not create the shoot folder");
    }

    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                // Shots are drawn into an image, so no window is needed. Windows that are covered
                // or off screen stop drawing and would time falsely fast.
                primary_window: if headless {
                    None
                } else {
                    Some(Window {
                        title: "Ocak cine camera".into(),
                        resolution: (1600, 900).into(),
                        ..default()
                    })
                },
                exit_condition: if headless {
                    ExitCondition::DontExit
                } else {
                    ExitCondition::OnAllClosed
                },
                ..default()
            }),
    )
    .add_plugins(OcakCineCameraPlugin)
    .insert_resource(ClearColor(Color::srgb(0.004, 0.006, 0.012)))
    .insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.55, 0.65, 1.0),
        // Sky fill in nits. The key light is much stronger.
        brightness: 1200.0,
        ..default()
    })
    .insert_resource(args.clone())
    .add_systems(Startup, setup)
    .add_systems(
        Update,
        (drive_view, update_hud, keyboard).chain().run_if(resource_exists::<Runner>),
    );

    if headless {
        // Without a window the default reactive loop would stall. Run flat out.
        app.insert_resource(bevy::winit::WinitSettings::continuous());
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f32(FRAME_DT)));
    }
    app.insert_resource(ViewList(views));

    app.run();
}

#[derive(Resource)]
struct ViewList(Vec<usize>);

fn setup(
    mut commands: Commands,
    args: Res<Args>,
    list: Res<ViewList>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    // ---- Ground and backdrop ----
    let ground = materials.add(StandardMaterial {
        base_color: Color::srgb(0.32, 0.30, 0.27),
        perceptual_roughness: 0.85,
        ..default()
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(300.0, 300.0))),
        MeshMaterial3d(ground),
    ));

    // ---- The hero: a plinth, a ring and a gold sphere ----
    let stone = materials.add(StandardMaterial {
        base_color: Color::srgb(0.72, 0.70, 0.66),
        perceptual_roughness: 0.6,
        ..default()
    });
    let gold = materials.add(StandardMaterial {
        base_color: Color::srgb(0.95, 0.62, 0.18),
        metallic: 0.0,
        perceptual_roughness: 0.22,
        ..default()
    });
    let red = materials.add(StandardMaterial {
        base_color: Color::srgb(0.75, 0.08, 0.06),
        perceptual_roughness: 0.4,
        ..default()
    });
    let hero = commands
        .spawn((
            Hero,
            Transform::from_translation(HERO_POS),
            Visibility::default(),
            children![
                (
                    Mesh3d(meshes.add(Cylinder::new(0.45, 0.7))),
                    MeshMaterial3d(stone.clone()),
                    Transform::from_xyz(0.0, -0.65, 0.0),
                ),
                (
                    Mesh3d(meshes.add(Sphere::new(0.38))),
                    MeshMaterial3d(gold.clone()),
                    Transform::from_xyz(0.0, 0.08, 0.0),
                ),
                (
                    Mesh3d(meshes.add(Torus::new(0.46, 0.5))),
                    MeshMaterial3d(red.clone()),
                    Transform::from_xyz(0.0, -0.28, 0.0),
                ),
            ],
        ))
        .id();

    // ---- A far sculpture, so a pull has somewhere to go ----
    let teal = materials.add(StandardMaterial {
        base_color: Color::srgb(0.08, 0.55, 0.52),
        perceptual_roughness: 0.35,
        ..default()
    });
    let far = commands
        .spawn((
            FarSculpture,
            Transform::from_translation(FAR_POS),
            Visibility::default(),
            children![
                (
                    Mesh3d(meshes.add(Cuboid::new(1.3, 2.4, 1.3))),
                    MeshMaterial3d(teal.clone()),
                    Transform::from_xyz(0.0, -0.3, 0.0).with_rotation(Quat::from_rotation_y(0.5)),
                ),
                (
                    Mesh3d(meshes.add(Sphere::new(0.6))),
                    MeshMaterial3d(gold.clone()),
                    Transform::from_xyz(0.0, 1.4, 0.0),
                ),
            ],
        ))
        .id();

    // ---- Pillars in a receding row on both sides ----
    let pillar_mesh = meshes.add(Cylinder::new(0.28, 3.2));
    for i in 0..7 {
        let z = 6.0 - i as f32 * 3.4;
        for side in [-1.0f32, 1.0] {
            commands.spawn((
                Mesh3d(pillar_mesh.clone()),
                MeshMaterial3d(stone.clone()),
                Transform::from_xyz(side * 3.4, 1.6, z),
            ));
        }
    }

    // ---- Small bright lights far behind: they turn into bokeh ----
    // A small deterministic random number generator, so every run draws the same lights.
    let mut seed = 0x2545F491u32;
    let mut rand = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed as f32) / (u32::MAX as f32)
    };
    let bulb = meshes.add(Sphere::new(0.07));
    for i in 0..70 {
        let z = -14.0 - rand() * 26.0;
        let x = (rand() - 0.5) * 20.0;
        let y = 0.6 + rand() * 5.5;
        // Warm and cool bulbs. The emissive value is in nits, scaled by the exposure.
        let warm = rand() < 0.65;
        let color = if warm {
            LinearRgba::rgb(1.0, 0.55 + rand() * 0.2, 0.2)
        } else {
            LinearRgba::rgb(0.4, 0.65, 1.0)
        };
        let nits = 6.0e6 * (0.5 + rand());
        let mat = materials.add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: color * nits,
            ..default()
        });
        commands.spawn((
            Mesh3d(bulb.clone()),
            MeshMaterial3d(mat),
            Transform::from_xyz(x, y, z),
            Name::new(format!("bulb {i}")),
        ));
    }
    // A few bulbs placed right behind the hero, so the bokeh shape reads in the frame.
    for (x, y, z) in [
        (1.2, 1.9, -8.0),
        (0.1, 1.5, -9.5),
        (1.8, 0.9, -12.0),
        (-0.4, 2.3, -11.0),
        (2.4, 1.6, -10.0),
        (0.9, 0.5, -13.0),
    ] {
        let mat = materials.add(StandardMaterial {
            base_color: Color::BLACK,
            emissive: LinearRgba::rgb(1.0, 0.7, 0.35) * 9.0e6,
            ..default()
        });
        commands.spawn((
            Mesh3d(bulb.clone()),
            MeshMaterial3d(mat),
            Transform::from_xyz(x, y, z),
        ));
    }

    // ---- The key light, 10 000 lux, like a bright overcast day ----
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            shadow_maps_enabled: true,
            color: Color::srgb(1.0, 0.93, 0.82),
            ..default()
        },
        Transform::from_xyz(-4.0, 6.0, 7.0).looking_at(Vec3::new(0.7, 0.5, 3.0), Vec3::Y),
    ));

    // ---- The camera ----
    let first = &VIEWS[list.0[0]];
    let mut cam = base_camera();
    let mut tf = Transform::default();
    let scene = SceneRefs { hero, far };
    (first.script)(0, &mut cam, &mut tf, &scene);
    commands.insert_resource(scene);

    let target = if args.headless() {
        let mut image = Image::new_target_texture(
            args.width,
            args.height,
            TextureFormat::Rgba8Unorm,
            Some(TextureFormat::Rgba8UnormSrgb),
        );
        image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        images.add(image)
    } else {
        Handle::default()
    };

    let mut camera = commands.spawn((
        CineCam,
        cam,
        tf,
        Tonemapping::TonyMcMapface,
        Bloom {
            intensity: 0.12,
            ..Bloom::NATURAL
        },
        Msaa::Off,
        Smaa::default(),
    ));
    if args.headless() {
        camera.insert(RenderTarget::Image(target.clone().into()));
    }
    let camera_entity = camera.id();

    // ---- A small heads up display ----
    let mut hud = commands.spawn((
        Hud,
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(22.0),
            ..default()
        },
        TextColor(Color::srgb(0.95, 0.95, 0.9)),
        Node {
            position_type: PositionType::Absolute,
            bottom: px(14),
            left: px(18),
            ..default()
        },
    ));
    hud.insert(UiTargetCamera(camera_entity));

    commands.insert_resource(Runner {
        views: list.0.clone(),
        current: 0,
        frame: 0,
        cooldown: None,
        total_frames: 0,
        frame_times: Vec::new(),
        last_instant: None,
        target,
    });
}

/// Steps the scripted view, takes the picture, moves on, and exits when it is all done.
fn drive_view(
    mut commands: Commands,
    args: Res<Args>,
    scene: Res<SceneRefs>,
    mut runner: ResMut<Runner>,
    mut camera: Query<(&mut OcakCineCamera, &mut Transform), With<CineCam>>,
    mut exit: MessageWriter<AppExit>,
) {
    let Ok((mut cam, mut tf)) = camera.single_mut() else {
        return;
    };

    // Frame timing for `--bench`.
    let now = Instant::now();
    if let Some(last) = runner.last_instant.replace(now) {
        if runner.total_frames > 60 {
            runner.frame_times.push((now - last).as_secs_f32() * 1000.0);
        }
    }
    runner.total_frames += 1;

    if runner.current >= runner.views.len() {
        // Everything is shot; the exit message is on its way.
        return;
    }
    let view = &VIEWS[runner.views[runner.current]];
    let interactive = !args.headless();

    // After a shot is requested, wait a few frames so the file is written.
    if let Some(left) = runner.cooldown {
        if left == 0 {
            runner.cooldown = None;
            runner.current += 1;
            runner.frame = 0;
            if runner.current >= runner.views.len() {
                if args.bench {
                    let times = &runner.frame_times;
                    let average = times.iter().sum::<f32>() / times.len().max(1) as f32;
                    println!("frame time average: {average:.3} ms");
                }
                exit.write(AppExit::Success);
                return;
            }
            let next = &VIEWS[runner.views[runner.current]];
            (next.script)(0, &mut cam, &mut tf, &scene);
        } else {
            runner.cooldown = Some(left - 1);
        }
        return;
    }

    runner.frame += 1;
    (view.script)(runner.frame, &mut cam, &mut tf, &scene);
    match args.bokeh.as_deref() {
        Some("gaussian") => cam.lens.bokeh = DepthOfFieldMode::Gaussian,
        Some("hex") => cam.lens.bokeh = DepthOfFieldMode::Bokeh,
        Some("polygon") => cam.lens.bokeh = DepthOfFieldMode::Polygon,
        _ => {}
    }

    if interactive {
        // In a window the last view loops back to the first with the arrow keys, not by itself.
        return;
    }

    if runner.frame >= view.shot_frame {
        if let Some(dir) = &args.shoot {
            let path = format!("{dir}/{}.png", view.name);
            commands
                .spawn(Screenshot::image(runner.target.clone()))
                .observe(save_to_disk(path));
            println!("shot {}", view.name);
            runner.cooldown = Some(12);
        } else {
            // Bench: no picture, go on at once.
            runner.cooldown = Some(0);
        }
    }
}

/// Writes the camera settings on screen.
fn update_hud(
    camera: Query<&OcakCineCamera, With<CineCam>>,
    mut hud: Query<&mut Text, With<Hud>>,
    runner: Res<Runner>,
) {
    let (Ok(cam), Ok(mut text)) = (camera.single(), hud.single_mut()) else {
        return;
    };
    let shutter = if cam.shutter_speed_s < 0.5 {
        format!("1/{:.0}s", 1.0 / cam.shutter_speed_s)
    } else {
        format!("{:.1}s", cam.shutter_speed_s)
    };
    let exposure = match cam.exposure {
        CineExposure::Manual => format!("manual EV100 {:.1}", cam.exposure_ev100()),
        CineExposure::Auto => format!("auto exposure, {:?} meter", cam.metering),
    };
    let (near, far) = cam.depth_of_field_limits_m();
    let view = VIEWS[runner.views[runner.current.min(runner.views.len() - 1)]].name;
    text.0 = format!(
        "{view}\n{:.0}mm  f/{:.1}  {shutter}  ISO {:.0}  {exposure}\nfocus {:.1} m  sharp from {:.1} m to {}",
        cam.focal_length_mm,
        cam.aperture,
        cam.iso,
        cam.focus_distance_m,
        near,
        if far.is_finite() {
            format!("{far:.1} m")
        } else {
            "infinity".into()
        },
    );
}

/// Window mode: change the view and the camera settings by hand.
fn keyboard(
    args: Res<Args>,
    keys: Res<ButtonInput<KeyCode>>,
    scene: Res<SceneRefs>,
    mut runner: ResMut<Runner>,
    mut camera: Query<(&mut OcakCineCamera, &mut Transform), With<CineCam>>,
) {
    if args.headless() {
        return;
    }
    let Ok((mut cam, mut tf)) = camera.single_mut() else {
        return;
    };
    let third = 2.0f32.powf(1.0 / 3.0);
    if keys.just_pressed(KeyCode::ArrowRight) || keys.just_pressed(KeyCode::ArrowLeft) {
        let n = runner.views.len();
        runner.current = if keys.just_pressed(KeyCode::ArrowRight) {
            (runner.current + 1) % n
        } else {
            (runner.current + n - 1) % n
        };
        runner.frame = 0;
        (VIEWS[runner.views[runner.current]].script)(0, &mut cam, &mut tf, &scene);
    }
    // One third of a stop of aperture is a factor of 2^(1/6) in the f-number.
    let sixth = 2.0f32.powf(1.0 / 6.0);
    if keys.just_pressed(KeyCode::KeyQ) {
        cam.aperture = (cam.aperture / sixth).max(1.0);
    }
    if keys.just_pressed(KeyCode::KeyA) {
        cam.aperture = (cam.aperture * sixth).min(32.0);
    }
    if keys.just_pressed(KeyCode::KeyW) {
        cam.focal_length_mm = (cam.focal_length_mm + 5.0).min(300.0);
    }
    if keys.just_pressed(KeyCode::KeyS) {
        cam.focal_length_mm = (cam.focal_length_mm - 5.0).max(14.0);
    }
    if keys.just_pressed(KeyCode::KeyE) {
        cam.shutter_speed_s *= third;
    }
    if keys.just_pressed(KeyCode::KeyD) {
        cam.shutter_speed_s /= third;
    }
    if keys.just_pressed(KeyCode::KeyR) {
        cam.iso = (cam.iso * third).min(25_600.0);
    }
    if keys.just_pressed(KeyCode::KeyF) {
        cam.iso = (cam.iso / third).max(50.0);
    }
    if keys.just_pressed(KeyCode::KeyT) {
        cam.ev_compensation += 1.0 / 3.0;
    }
    if keys.just_pressed(KeyCode::KeyG) {
        cam.ev_compensation -= 1.0 / 3.0;
    }
    if keys.just_pressed(KeyCode::KeyZ) {
        cam.exposure = match cam.exposure {
            CineExposure::Manual => CineExposure::Auto,
            CineExposure::Auto => CineExposure::Manual,
        };
    }
    if keys.just_pressed(KeyCode::KeyX) {
        cam.metering = match cam.metering {
            CineMetering::Average => CineMetering::CenterWeighted,
            CineMetering::CenterWeighted => CineMetering::Spot,
            _ => CineMetering::Average,
        };
    }
    if keys.just_pressed(KeyCode::KeyC) {
        cam.focus = match cam.focus {
            CineFocus::Manual => CineFocus::Target(scene.hero),
            CineFocus::Target(e) if e == scene.hero => CineFocus::Target(scene.far),
            CineFocus::Target(_) => CineFocus::CenterRay {
                max_distance_m: 200.0,
            },
            CineFocus::CenterRay { .. } => CineFocus::Manual,
        };
    }
}
