//! Ocak Starter: a small playable level that uses the whole game kit.
//!
//! Play:        `cargo run -p ocak_game --release --example ocak_starter`
//! Bench:       `... --example ocak_starter -- --bench`      (prints `frame time average: X ms`, exits)
//! Screenshots: `... --example ocak_starter -- --shoot DIR`  (one PNG per view, exits)
//!
//! Controls: WASD move, Space jump, Shift sprint, mouse look, F5 quick save, F9 quick load,
//! Esc pause. Gamepad: left stick, right stick, A, Start. Everything can be rebound in
//! Pause > Settings > Controls.
//!
//! The bench and shoot modes run a fixed script at a fixed 60 fps clock, render to an offscreen
//! image, and ignore the real keyboard, so every run walks the same path.
//!
//! This file is the template for a new game. Copy it, then replace the level and the player mesh.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use bevy::{
    app::AppExit,
    camera::RenderTarget,
    light::{CascadeShadowConfigBuilder, GlobalAmbientLight},
    pbr::{DistanceFog, FogFalloff},
    prelude::*,
    render::{
        render_resource::TextureFormat,
        view::screenshot::{Screenshot, save_to_disk},
    },
    time::TimeUpdateStrategy,
    ui::IsDefaultUiCamera,
    window::WindowResolution,
};
use ocak_game::{
    actions::Action,
    audio::{self, AudioBus},
    prelude::*,
    save::SaveSlot,
    LoadRequest, SaveRequest,
};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const SPAWN: Vec3 = Vec3::new(0.0, 0.0, 5.0);

/// How the program was started.
#[derive(Resource, Clone)]
struct Run {
    /// Run the script and print the frame time.
    bench: bool,
    /// Write one PNG per view into this folder.
    shoot: Option<PathBuf>,
}

impl Run {
    fn scripted(&self) -> bool {
        self.bench || self.shoot.is_some()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let run = Run {
        bench: args.iter().any(|a| a == "--bench"),
        shoot: args.iter().position(|a| a == "--shoot").and_then(|i| args.get(i + 1)).map(PathBuf::from),
    };
    let scripted = run.scripted();

    let mut app = App::new();
    app.add_plugins(DefaultPlugins.set(WindowPlugin {
        primary_window: Some(Window {
            title: "Ocak Starter".into(),
            resolution: WindowResolution::new(WIDTH, HEIGHT),
            // A scripted run draws to an image, so the window can stay out of the way.
            visible: !scripted,
            ..default()
        }),
        ..default()
    }))
    .insert_resource(run.clone())
    .insert_resource(ClearColor(Color::srgb(0.55, 0.68, 0.82)))
    .insert_resource(GlobalAmbientLight { color: Color::srgb(0.7, 0.78, 0.95), brightness: 380.0, ..default() })
    .insert_resource(SpawnPoint { feet: SPAWN, yaw: 0.0 })
    .add_plugins(OcakGamePlugin::new(OcakGameConfig {
        title: "Ocak Starter".into(),
        folder: "ocak_starter".into(),
        grab_cursor: !scripted,
        // A scripted run keeps its files in a fresh folder, so it never reads or changes the player's own.
        data_dir: scripted.then(|| std::env::temp_dir().join(format!("ocak_starter_run_{}", std::process::id()))),
        ..default()
    }))
    .add_systems(Startup, (setup_level, setup_player, setup_camera, setup_audio))
    .add_systems(Update, play_character_sounds.run_if(in_state(GameState::Playing)));

    if scripted {
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(1.0 / 60.0)))
            .insert_resource(ScriptedInput::new(script()))
            .insert_resource(Report::default())
            .add_systems(Last, scripted_run);
    }
    app.run();
}

// ---- Level -------------------------------------------------------------------------------

/// Put a solid box in the level. Its scale is its size, so the unit cube mesh and the collision box match.
fn block(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    material: Handle<StandardMaterial>,
    center: Vec3,
    rotation: Quat,
    size: Vec3,
) {
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(1.0, 1.0, 1.0))),
        MeshMaterial3d(material),
        Transform { translation: center, rotation, scale: size },
        Solid,
    ));
}

/// A tileable grid texture for the ground.
fn grid_texture(images: &mut Assets<Image>) -> Handle<Image> {
    use bevy::image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor};
    let size = 64usize;
    let mut data = Vec::with_capacity(size * size * 4);
    for y in 0..size {
        for x in 0..size {
            let line = x < 2 || y < 2;
            let checker = (x / 32 + y / 32) % 2 == 0;
            let v: u8 = if line { 150 } else if checker { 205 } else { 188 };
            data.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let mut image = Image::new(
        bevy::render::render_resource::Extent3d { width: size as u32, height: size as u32, depth_or_array_layers: 1 },
        bevy::render::render_resource::TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        bevy::asset::RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    images.add(image)
}

fn setup_level(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let mut mat = |r: f32, g: f32, b: f32, rough: f32| {
        materials.add(StandardMaterial { base_color: Color::srgb(r, g, b), perceptual_roughness: rough, ..default() })
    };
    let stone = mat(0.72, 0.66, 0.58, 0.85);
    let dark = mat(0.34, 0.33, 0.35, 0.9);
    let orange = mat(0.88, 0.45, 0.16, 0.6);
    let teal = mat(0.16, 0.5, 0.52, 0.55);
    let brick = mat(0.55, 0.3, 0.24, 0.9);
    let ground = materials.add(StandardMaterial {
        base_color: Color::srgb(0.42, 0.55, 0.36),
        base_color_texture: Some(grid_texture(&mut images)),
        uv_transform: Affine2::from_scale(Vec2::splat(30.0)),
        perceptual_roughness: 0.95,
        ..default()
    });

    // Ground: a big flat box whose top face is y = 0.
    block(&mut commands, &mut meshes, ground, Vec3::new(0.0, -0.5, 0.0), Quat::IDENTITY, Vec3::new(80.0, 1.0, 80.0));

    // Stairs: six steps of 0.2 m, then a platform. The controller walks up without jumping.
    for i in 0..6 {
        let height = 0.2 * (i + 1) as f32;
        block(
            &mut commands,
            &mut meshes,
            stone.clone(),
            Vec3::new(-6.0, height * 0.5, 2.0 - 0.6 * i as f32 - 0.3),
            Quat::IDENTITY,
            Vec3::new(3.0, height, 0.6),
        );
    }
    block(&mut commands, &mut meshes, stone.clone(), Vec3::new(-6.0, 0.6, -4.1), Quat::IDENTITY, Vec3::new(3.0, 1.2, 5.0));

    // A gentle 25 degree ramp up to a landing.
    let angle = 25.0_f32.to_radians();
    let length = 5.5;
    let rotation = Quat::from_rotation_x(angle);
    let ramp_start = Vec3::new(6.0, 0.0, 2.0);
    let ramp_mid = ramp_start + Vec3::new(0.0, angle.sin(), -angle.cos()) * (length * 0.5);
    block(&mut commands, &mut meshes, orange.clone(), ramp_mid - rotation * Vec3::Y * 0.25, rotation, Vec3::new(3.0, 0.5, length));
    let landing_height = length * angle.sin();
    block(
        &mut commands,
        &mut meshes,
        orange.clone(),
        Vec3::new(6.0, landing_height * 0.5 - 0.02, 2.0 - length * angle.cos() - 1.5),
        Quat::IDENTITY,
        Vec3::new(3.0, landing_height - 0.04, 3.0),
    );

    // A slope too steep to climb: 58 degrees. The character slides back.
    let steep = 58.0_f32.to_radians();
    let steep_rot = Quat::from_rotation_x(steep);
    let steep_len = 4.0;
    let steep_start = Vec3::new(11.0, 0.0, 2.0);
    let steep_mid = steep_start + Vec3::new(0.0, steep.sin(), -steep.cos()) * (steep_len * 0.5);
    block(&mut commands, &mut meshes, dark.clone(), steep_mid - steep_rot * Vec3::Y * 0.25, steep_rot, Vec3::new(3.0, 0.5, steep_len));

    // Stepping stones for jumping: each is a little higher, with a gap between.
    for k in 0..4 {
        let top = 0.7 + 0.3 * k as f32;
        block(
            &mut commands,
            &mut meshes,
            teal.clone(),
            Vec3::new(0.0, top * 0.5, -6.0 - 3.4 * k as f32),
            Quat::IDENTITY,
            Vec3::new(2.0, top, 2.0),
        );
    }

    // A back wall. Walk into it backwards and the camera has to pull in.
    block(&mut commands, &mut meshes, brick.clone(), Vec3::new(0.0, 2.5, 11.0), Quat::IDENTITY, Vec3::new(30.0, 5.0, 0.6));

    // Pillars and a few distant blocks to give the eye something to measure against.
    for (x, z) in [(-3.0, -2.0), (3.0, -3.0), (-10.0, 8.0), (10.0, 8.0), (-12.0, -8.0), (12.0, -10.0)] {
        block(&mut commands, &mut meshes, dark.clone(), Vec3::new(x, 2.0, z), Quat::IDENTITY, Vec3::new(1.0, 4.0, 1.0));
    }
    for (x, z, w, h) in [(-22.0, -16.0, 8.0, 9.0), (18.0, -22.0, 10.0, 12.0), (0.0, -30.0, 14.0, 7.0), (-28.0, 6.0, 6.0, 6.0)] {
        block(&mut commands, &mut meshes, brick.clone(), Vec3::new(x, h * 0.5, z), Quat::IDENTITY, Vec3::new(w, h, w * 0.8));
    }

    // The sun.
    commands.spawn((
        DirectionalLight { illuminance: 14_000.0, shadows_enabled: true, color: Color::srgb(1.0, 0.95, 0.85), ..default() },
        Transform::from_xyz(-20.0, 30.0, 12.0).looking_at(Vec3::ZERO, Vec3::Y),
        CascadeShadowConfigBuilder { num_cascades: 3, maximum_distance: 60.0, first_cascade_far_bound: 12.0, ..default() }.build(),
    ));
}

// ---- Player and camera ---------------------------------------------------------------------

fn setup_player(mut commands: Commands, mut meshes: ResMut<Assets<Mesh>>, mut materials: ResMut<Assets<StandardMaterial>>) {
    let body = materials.add(StandardMaterial { base_color: Color::srgb(0.92, 0.9, 0.86), perceptual_roughness: 0.5, ..default() });
    let visor = materials.add(StandardMaterial {
        base_color: Color::srgb(0.93, 0.5, 0.15),
        emissive: LinearRgba::rgb(0.6, 0.25, 0.04),
        ..default()
    });
    commands
        .spawn(PlayerBundle { transform: Transform::from_translation(SPAWN), state: CharacterState::at(SPAWN), ..default() })
        .with_children(|p| {
            // Capsule: radius 0.35, 1.1 straight part, 1.8 in all.
            p.spawn((Mesh3d(meshes.add(Capsule3d::new(0.35, 1.1))), MeshMaterial3d(body), Transform::from_xyz(0.0, 0.9, 0.0)));
            // A visor on the front (-Z) so the facing is easy to read.
            p.spawn((Mesh3d(meshes.add(Cuboid::new(0.4, 0.14, 0.2))), MeshMaterial3d(visor), Transform::from_xyz(0.0, 1.35, -0.3)));
        });
}

/// The offscreen image a scripted run renders into.
#[derive(Resource)]
struct OffscreenTarget(Handle<Image>);

fn setup_camera(mut commands: Commands, mut images: ResMut<Assets<Image>>, run: Res<Run>) {
    let mut camera = commands.spawn((
        Camera3d::default(),
        Camera { clear_color: ClearColorConfig::Default, ..default() },
        IsDefaultUiCamera,
        OrbitCamera::default(),
        Transform::from_translation(SPAWN + Vec3::new(0.0, 3.0, 5.0)).looking_at(SPAWN, Vec3::Y),
        DistanceFog {
            color: Color::srgb(0.6, 0.72, 0.85),
            falloff: FogFalloff::Linear { start: 35.0, end: 110.0 },
            ..default()
        },
        Projection::from(PerspectiveProjection { fov: 62.0_f32.to_radians(), ..default() }),
    ));
    if run.scripted() {
        let image = Image::new_target_texture(WIDTH, HEIGHT, TextureFormat::Rgba8Unorm, Some(TextureFormat::Rgba8UnormSrgb));
        let handle = images.add(image);
        camera.insert(RenderTarget::Image(handle.clone().into()));
        commands.insert_resource(OffscreenTarget(handle));
    }
}

// ---- Sound ---------------------------------------------------------------------------------

#[derive(Resource)]
struct Sounds {
    jump: Handle<AudioSource>,
    land: Handle<AudioSource>,
}

fn setup_audio(mut commands: Commands, mut sources: ResMut<Assets<AudioSource>>, settings: Res<Settings>) {
    let sounds = Sounds {
        jump: sources.add(audio::blip(380.0, 760.0, 0.14, 0.35)),
        land: sources.add(audio::blip(180.0, 70.0, 0.12, 0.5)),
    };
    commands.insert_resource(sounds);
    let music = sources.add(audio::drone(4, 0.5));
    commands.spawn((AudioPlayer::new(music), audio::playback(&settings, AudioBus::Music, true), AudioBus::Music));
}

fn play_character_sounds(
    mut commands: Commands,
    sounds: Res<Sounds>,
    settings: Res<Settings>,
    player: Query<&CharacterState, With<PlayerControlled>>,
) {
    for state in &player {
        if state.just_jumped {
            commands.spawn((AudioPlayer::new(sounds.jump.clone()), audio::playback(&settings, AudioBus::Sfx, false), AudioBus::Sfx));
        }
        if state.just_landed && state.landing_speed > 3.0 {
            commands.spawn((AudioPlayer::new(sounds.land.clone()), audio::playback(&settings, AudioBus::Sfx, false), AudioBus::Sfx));
        }
    }
}

// ---- The script ----------------------------------------------------------------------------

/// Frames at which a picture is taken, with its file name.
const SHOTS: &[(u32, &str)] = &[
    (50, "01_menu"),
    (115, "02_spawn"),
    (265, "03_stairs"),
    (350, "04_jump"),
    (470, "05_ramp"),
    (545, "06_camera_wall"),
    (585, "07_pause"),
    (606, "08_settings"),
    (618, "09_controls"),
];

/// Frame on which the quick save is pressed, the frame the player is moved away, and the frame of the quick load.
const SAVE_AT: u32 = 440;
const LOAD_AT: u32 = 520;
/// Last frame of the script.
const END: u32 = 700;

fn script() -> Vec<ScriptStep> {
    use Action::*;
    vec![
        // Menu: wait for the splash, then choose New game.
        ScriptStep::hold(60, 61, &[MenuConfirm]),
        // Walk left to the stairs, then forward up them.
        ScriptStep::hold(130, 215, &[MoveLeft]),
        ScriptStep::hold(205, 295, &[MoveForward]),
        // Run to the edge and jump.
        ScriptStep::hold(295, 330, &[MoveForward, Sprint]),
        ScriptStep::hold(325, 360, &[Jump, MoveForward, Sprint]),
        // Turn the camera a little for variety during the jump.
        ScriptStep::look(330, 350, Vec2::new(-0.012, 0.0)),
        // Back to ground, over to the ramp and up it.
        ScriptStep::hold(365, 400, &[MoveRight, Sprint]),
        ScriptStep::look(360, 400, Vec2::new(0.0, 0.0)),
        ScriptStep::hold(400, 440, &[MoveRight, MoveForward]),
        ScriptStep::hold(SAVE_AT, SAVE_AT + 1, &[QuickSave]),
        // Walk on, then quick load puts us back.
        ScriptStep::hold(445, 490, &[MoveForward]),
        ScriptStep::hold(LOAD_AT, LOAD_AT + 1, &[QuickLoad]),
        // Walk backwards into the wall so the camera has to come in. Hold the look high so the wall is in view.
        ScriptStep::hold(525, 560, &[MoveBack, Sprint]),
        ScriptStep::look(525, 545, Vec2::new(0.0, 0.0)),
        // Pause, open settings and controls.
        ScriptStep::hold(580, 581, &[Pause]),
        ScriptStep::hold(590, 591, &[MenuDown]),
        ScriptStep::hold(594, 595, &[MenuDown]),
        ScriptStep::hold(598, 599, &[MenuDown]),
        ScriptStep::hold(602, 603, &[MenuConfirm]),
        ScriptStep::hold(608, 609, &[MenuDown]),
        ScriptStep::hold(609, 610, &[MenuRight]),
        ScriptStep::hold(612, 613, &[MenuRight]),
        ScriptStep::hold(614, 615, &[MenuUp]),
        ScriptStep::hold(615, 616, &[MenuUp]),
    ]
}

/// What the scripted run has seen. Printed at the end.
#[derive(Resource, Default)]
struct Report {
    frame: u32,
    started: Option<Instant>,
    last: Option<Instant>,
    frame_times_ms: Vec<f64>,
    saved_at: Option<Vec3>,
    load_result: Option<f32>,
    shots_taken: Vec<PathBuf>,
}

fn scripted_run(
    mut report: ResMut<Report>,
    run: Res<Run>,
    target: Option<Res<OffscreenTarget>>,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
    player: Query<&CharacterState, With<PlayerControlled>>,
    state: Res<State<GameState>>,
    mut save: MessageWriter<SaveRequest>,
    mut load: MessageWriter<LoadRequest>,
) {
    let _ = (&mut save, &mut load);
    let now = Instant::now();
    if let Some(last) = report.last {
        // Only count the stretch where the world is simulating.
        if *state.get() == GameState::Playing && report.frame > 100 {
            report.frame_times_ms.push((now - last).as_secs_f64() * 1000.0);
        }
    }
    report.last = Some(now);
    report.started.get_or_insert(now);
    let frame = report.frame;
    report.frame += 1;

    // Remember where the player was when saved, and how far from there a load put them back.
    if let Some(p) = player.iter().next() {
        if frame == SAVE_AT + 3 {
            report.saved_at = Some(p.feet);
        }
        if frame == LOAD_AT + 4 {
            if let Some(saved) = report.saved_at {
                report.load_result = Some(p.feet.distance(saved));
            }
        }
    }

    if let (Some(dir), Some(target)) = (&run.shoot, &target) {
        if let Some((_, name)) = SHOTS.iter().find(|(f, _)| *f == frame) {
            let _ = std::fs::create_dir_all(dir);
            let path = dir.join(format!("{name}.png"));
            commands.spawn(Screenshot::image(target.0.clone())).observe(save_to_disk(path.clone()));
            report.shots_taken.push(path);
        }
    }

    if frame >= END {
        let times = &report.frame_times_ms;
        let average = if times.is_empty() { 0.0 } else { times.iter().sum::<f64>() / times.len() as f64 };
        let mut sorted = times.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0);
        let worst = sorted.last().copied().unwrap_or(0.0);
        if run.bench {
            println!("frame time average: {average:.3} ms");
            println!("frame time median: {median:.3} ms");
            println!("frame time worst: {worst:.3} ms");
        }
        match report.load_result {
            Some(distance) if distance < 0.05 => println!("save/load check: ok (restored within {distance:.4} m)"),
            Some(distance) => {
                println!("save/load check: FAILED (off by {distance:.3} m)");
                exit.write(AppExit::error());
                return;
            }
            None => println!("save/load check: not reached"),
        }
        // Wait for every PNG to reach the disk before leaving.
        if report.shots_taken.iter().all(|p| p.is_file()) || frame > END + 240 {
            let missing = report.shots_taken.iter().filter(|p| !p.is_file()).count();
            if missing > 0 {
                println!("pictures missing: {missing}");
                exit.write(AppExit::error());
            } else {
                exit.write(AppExit::Success);
            }
        } else {
            // Not all written yet. Check again next frame without printing twice.
            report.frame = END;
        }
    }
}
