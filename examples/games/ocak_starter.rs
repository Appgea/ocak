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

#[path = "../animation/motion/player.rs"]
mod motion_player;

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
};

/// Default size of the window and of the offscreen picture. Change it with `--size 800x450`.
const DEFAULT_SIZE: (u32, u32) = (1280, 720);
const SPAWN: Vec3 = Vec3::new(0.0, 0.0, 5.0);

/// How the program was started.
#[derive(Resource, Clone)]
struct Run {
    motion: bool,
    /// Run the script and print the frame time.
    bench: bool,
    /// Write one PNG per view into this folder.
    shoot: Option<PathBuf>,
    /// Window and picture size.
    size: (u32, u32),
}

impl Run {
    fn scripted(&self) -> bool {
        self.bench || self.shoot.is_some()
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let run = Run {
        motion: args.iter().any(|a| a == "--motion"),
        bench: args.iter().any(|a| a == "--bench"),
        shoot: args.iter().position(|a| a == "--shoot").and_then(|i| args.get(i + 1)).map(PathBuf::from),
        size: args
            .iter()
            .position(|a| a == "--size")
            .and_then(|i| args.get(i + 1))
            .and_then(|s| s.split_once('x'))
            .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
            .unwrap_or(DEFAULT_SIZE),
    };
    let scripted = run.scripted();
    let motion = run.motion;

    let mut app = App::new();
    let mut assets = AssetPlugin::default();
    if motion {
        assets.file_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../assets").to_string_lossy().into_owned();
    }
    app.add_plugins(DefaultPlugins.set(assets).set(WindowPlugin {
        primary_window: Some(Window {
            title: "Ocak Starter".into(),
            resolution: WindowResolution::new(run.size.0, run.size.1),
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
    .add_systems(Startup, (setup_level, setup_camera, setup_audio))
    .add_systems(Update, play_character_sounds.run_if(in_state(GameState::Playing)));

    if motion {
        motion_player::install(&mut app);
    } else {
        app.add_systems(Startup, setup_player);
    }
    if scripted {
        app.insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(1.0 / 60.0)))
            // An empty script still switches the real keyboard and mouse off.
            .insert_resource(ScriptedInput::new(Vec::new()))
            .insert_resource(Bot::new(motion))
            .insert_resource(PendingShot::default())
            .insert_resource(Report::default())
            .add_systems(Update, bot_system.in_set(OcakGameSet::Input).after(ocak_game::input::run_script))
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
    run: Res<Run>,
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
        uv_transform: bevy::math::Affine2::from_scale(Vec2::splat(30.0)),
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

    // Stepping stones past the end of the platform: each is a little higher, with a gap between.
    for k in 0..4 {
        let top = 0.7 + 0.3 * k as f32;
        block(
            &mut commands,
            &mut meshes,
            teal.clone(),
            Vec3::new(-6.0, top * 0.5, -9.0 - 3.4 * k as f32),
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

    // The daylight preset supplies its own sun.
    if run.motion { return; }
    // The sun.
    commands.spawn((
        DirectionalLight { illuminance: 14_000.0, shadow_maps_enabled: true, color: Color::srgb(1.0, 0.95, 0.85), ..default() },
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
    let distance = if run.motion { 3.6 } else { 5.4 };
    let mut camera = commands.spawn((
        Camera3d::default(),
        Camera { clear_color: ClearColorConfig::Default, ..default() },
        IsDefaultUiCamera,
        OrbitCamera { pitch: -0.36, distance, current_distance: distance, ..default() },
        Transform::from_translation(SPAWN + Vec3::new(0.0, 3.0, 5.0)).looking_at(SPAWN, Vec3::Y),
        DistanceFog {
            color: Color::srgb(0.6, 0.72, 0.85),
            falloff: FogFalloff::Linear { start: 35.0, end: 110.0 },
            ..default()
        },
        Projection::from(PerspectiveProjection { fov: 62.0_f32.to_radians(), ..default() }),
    ));
    if run.motion {
        camera.insert((Msaa::Off, bevy::anti_alias::taa::TemporalAntiAliasing::default()));
    }
    if run.scripted() {
        let image = Image::new_target_texture(run.size.0, run.size.1, TextureFormat::Rgba8Unorm, Some(TextureFormat::Rgba8UnormSrgb));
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

// ---- The scripted run ------------------------------------------------------------------------
//
// A small bot plays the level: it walks to waypoints, jumps, saves, loads and opens the menus. It writes
// into `ActionState` like a player would, so the whole kit is exercised. Steps end when a goal is
// reached, not at fixed frames, so changing the level does not break the run.

use ocak_game::{actions::ActionState, controller::camera_relative, save::{SaveData, SaveSlot}, OcakGameSet};

/// One thing the bot does.
#[derive(Clone, Debug)]
enum Step {
    /// Wait this many seconds of real time. Lets shaders finish compiling before the first picture.
    WaitReal(f32),
    /// Wait this many frames.
    Wait(u32),
    /// Press an action for one frame.
    Press(Action),
    Drive(Action, bool, u32, Option<(u32, &'static str)>),
    /// Take a picture of this frame.
    Shoot(&'static str),
    /// Walk to a point on the ground plane.
    Go(Walk),
    /// Remember what the quick save file holds.
    Snapshot,
    /// Check the player is where the quick save put them.
    CheckLoad,
}

#[derive(Clone, Debug)]
struct Walk {
    to: Vec2,
    sprint: bool,
    /// Jump once when this close to this point.
    jump_at: Option<Vec2>,
    /// Take a picture this many frames after the jump started.
    shot_after_jump: Option<(&'static str, u32)>,
}

fn go(x: f32, z: f32) -> Step {
    Step::Go(Walk { to: Vec2::new(x, z), sprint: false, jump_at: None, shot_after_jump: None })
}

fn run_to(x: f32, z: f32) -> Step {
    Step::Go(Walk { to: Vec2::new(x, z), sprint: true, jump_at: None, shot_after_jump: None })
}

fn motion_steps() -> Vec<Step> {
    use Action::*;
    use Step::*;
    vec![
        WaitReal(5.0), Press(MenuConfirm), Wait(60), Shoot("01-idle"),
        go(-6.0, 5.0), go(-6.0, 0.6), Wait(150), Shoot("02-stairs"),
        go(-6.0, -4.5),
        Go(Walk { to: Vec2::new(-6.0, -9.0), sprint: true,
            jump_at: Some(Vec2::new(-6.0, -6.1)), shot_after_jump: Some(("03-jump", 14)) }),
        run_to(-1.0, -9.0), run_to(1.0, 0.0), run_to(6.0, 4.5),
        go(6.0, 0.8), Shoot("04-slope"), go(6.0, -4.5), run_to(6.0, -12.0),
        Wait(40), Shoot("05-stop"),
        Drive(MoveForward, true, 55, Some((38, "06-sprint"))),
        Drive(MoveBack, true, 160, Some((32, "07-pivot"))),
        Wait(40), Press(QuickSave), Wait(6), Snapshot, Drive(MoveRight, false, 12, None), Press(QuickLoad), Wait(4), CheckLoad,
    ]
}

fn steps() -> Vec<Step> {
    use Action::*;
    use Step::*;
    vec![
        // Main menu: wait for the shaders, take a picture, choose New game.
        WaitReal(4.0),
        Shoot("01_menu"),
        Wait(4),
        Press(MenuConfirm),
        Wait(70),
        Shoot("02_spawn"),
        // Left to the stairs, up them (picture on the third step), onto the platform.
        go(-6.0, 5.0),
        go(-6.0, 0.6),
        Shoot("03_stairs"),
        go(-6.0, -4.5),
        // Run off the platform and jump to the first stepping stone.
        Go(Walk { to: Vec2::new(-6.0, -9.0), sprint: true, jump_at: Some(Vec2::new(-6.0, -6.1)), shot_after_jump: Some(("04_jump", 14)) }),
        Wait(20),
        // Across to the ramp and up it.
        run_to(-1.0, -9.0),
        run_to(1.0, 0.0),
        run_to(6.0, 4.5),
        go(6.0, 0.8),
        Shoot("05_ramp"),
        go(6.0, -4.6),
        // Quick save. Stand still so the saved position is the spot we check.
        Wait(30),
        Press(QuickSave),
        Wait(6),
        Snapshot,
        go(6.0, -5.4),
        Wait(10),
        Press(QuickLoad),
        Wait(4),
        CheckLoad,
        // Down the ramp and backwards into the back wall: the camera must come in.
        run_to(5.0, 4.0),
        run_to(0.0, 7.6),
        Wait(50),
        Shoot("06_camera_wall"),
        // Pause menu, then settings, then controls.
        Press(Pause),
        Wait(12),
        Shoot("07_pause"),
        Press(MenuDown),
        Wait(3),
        Press(MenuDown),
        Wait(3),
        Press(MenuDown),
        Wait(3),
        Press(MenuConfirm),
        Wait(4),
        Press(MenuDown),
        Wait(3),
        Press(MenuRight),
        Wait(3),
        Press(MenuRight),
        Wait(3),
        Press(MenuDown),
        Wait(3),
        Press(MenuDown),
        Wait(3),
        Press(MenuLeft),
        Wait(6),
        Shoot("08_settings"),
        Press(MenuDown),
        Wait(3),
        Press(MenuDown),
        Wait(3),
        Press(MenuDown),
        Wait(3),
        Press(MenuConfirm),
        Wait(8),
        Shoot("09_controls"),
        Wait(8),
    ]
}

/// What the bot is doing now.
#[derive(Resource)]
struct Bot {
    steps: Vec<Step>,
    index: usize,
    frames_in_step: u32,
    started_real: Option<f32>,
    jumped: bool,
    jump_hold: u32,
    jump_frame: Option<u32>,
    shoot_done: bool,
    trace: bool,
}

impl Bot {
    fn new(motion: bool) -> Self {
        Self {
            steps: if motion { motion_steps() } else { steps() },
            index: 0,
            frames_in_step: 0,
            started_real: None,
            jumped: false,
            jump_hold: 0,
            jump_frame: None,
            shoot_done: false,
            trace: std::env::var_os("OCAK_TRACE").is_some(),
        }
    }

    fn done(&self) -> bool {
        self.index >= self.steps.len()
    }

    fn next(&mut self) {
        self.index += 1;
        self.frames_in_step = 0;
        self.started_real = None;
        self.jumped = false;
        self.jump_hold = 0;
        self.jump_frame = None;
        self.shoot_done = false;
    }
}

/// A picture to take at the end of this frame.
#[derive(Resource, Default)]
struct PendingShot(Option<&'static str>);

/// What the scripted run has seen. Printed at the end.
#[derive(Resource, Default)]
struct Report {
    playing_frames: u32,
    last: Option<Instant>,
    frame_times_ms: Vec<f64>,
    saved_at: Option<Vec3>,
    load_distance: Option<(f32, f32)>,
    shots_taken: Vec<PathBuf>,
    printed: bool,
    failed: bool,
    frames: u32,
    frames_after_end: u32,
}

#[allow(clippy::too_many_arguments)]
fn bot_system(
    mut bot: ResMut<Bot>,
    state: Res<State<GameState>>,
    mut actions: ResMut<ActionState>,
    player: Query<&CharacterState, With<PlayerControlled>>,
    cameras: Query<&OrbitCamera>,
    real: Res<Time<Real>>,
    dir: Res<DataDir>,
    mut pending: ResMut<PendingShot>,
    mut report: ResMut<Report>,
) {
    if bot.done() {
        return;
    }
    bot.frames_in_step += 1;
    if bot.frames_in_step > 2400 {
        println!("bot stuck on step {} {:?}", bot.index, bot.steps[bot.index]);
        report.failed = true;
        bot.index = bot.steps.len();
        return;
    }
    let Some(player) = player.iter().next() else { return };
    let yaw = cameras.iter().next().map(|c| c.yaw).unwrap_or(0.0);
    let step = bot.steps[bot.index].clone();
    match step {
        Step::WaitReal(seconds) => {
            let start = *bot.started_real.get_or_insert(real.elapsed_secs());
            if real.elapsed_secs() - start >= seconds {
                bot.next();
            }
        }
        Step::Wait(frames) => {
            if bot.frames_in_step > frames {
                bot.next();
            }
        }
        Step::Drive(action, sprint, ticks, shot) => {
            actions.set(action, 1.0);
            if sprint { actions.set(Action::Sprint, 1.0); }
            if let Some((tick, name)) = shot {
                if bot.frames_in_step == tick { pending.0 = Some(name); }
            }
            if bot.frames_in_step >= ticks { bot.next(); }
        }
        Step::Press(Action::MenuConfirm) if *state.get() == GameState::Boot => {}
        Step::Press(action) => {
            actions.set(action, 1.0);
            bot.next();
        }
        Step::Shoot(name) => {
            pending.0 = Some(name);
            bot.next();
        }
        Step::Snapshot => {
            report.saved_at = SaveData::load(&dir.0, SaveSlot::Quick).ok().map(|s| Vec3::from_array(s.player.position));
            bot.next();
        }
        Step::CheckLoad => {
            if let Some(saved) = report.saved_at {
                let flat = Vec2::new(player.feet.x - saved.x, player.feet.z - saved.z).length();
                report.load_distance = Some((flat, (player.feet.y - saved.y).abs()));
            }
            bot.next();
        }
        Step::Go(goal) => {
            let flat = Vec2::new(player.feet.x, player.feet.z);
            let to_goal = goal.to - flat;
            if to_goal.length() < 0.45 && bot.shoot_done_or_none(&goal) {
                if bot.trace {
                    println!("trace: reached {:?} feet {:?} after {} frames", goal.to, player.feet, bot.frames_in_step);
                }
                bot.next();
                return;
            }
            // Convert the wanted world direction into the camera-relative stick the player would use.
            let want = to_goal.normalize_or_zero();
            let forward = camera_relative(Vec2::new(0.0, 1.0), yaw);
            let right = camera_relative(Vec2::new(1.0, 0.0), yaw);
            let world = Vec3::new(want.x, 0.0, want.y);
            let (r, f) = (world.dot(right), world.dot(forward));
            actions.set(Action::MoveRight, r.max(0.0));
            actions.set(Action::MoveLeft, (-r).max(0.0));
            actions.set(Action::MoveForward, f.max(0.0));
            actions.set(Action::MoveBack, (-f).max(0.0));
            if goal.sprint {
                actions.set(Action::Sprint, 1.0);
            }
            if let Some(at) = goal.jump_at {
                if !bot.jumped && flat.distance(at) < 0.5 {
                    bot.jumped = true;
                    bot.jump_hold = 22;
                    bot.jump_frame = Some(bot.frames_in_step);
                }
            }
            if bot.jump_hold > 0 {
                actions.set(Action::Jump, 1.0);
                bot.jump_hold -= 1;
            }
            if let (Some((name, after)), Some(at)) = (goal.shot_after_jump, bot.jump_frame) {
                if !bot.shoot_done && bot.frames_in_step == at + after {
                    pending.0 = Some(name);
                    bot.shoot_done = true;
                }
            }
        }
    }
}

impl Bot {
    /// A walk that owes a picture is not finished until the picture was asked for.
    fn shoot_done_or_none(&self, goal: &Walk) -> bool {
        goal.shot_after_jump.is_none() || self.shoot_done
    }
}

#[allow(clippy::too_many_arguments)]
fn scripted_run(
    motion: Option<Res<motion_player::Motion>>,
    mut report: ResMut<Report>,
    bot: Res<Bot>,
    run: Res<Run>,
    target: Option<Res<OffscreenTarget>>,
    mut pending: ResMut<PendingShot>,
    mut commands: Commands,
    mut exit: MessageWriter<AppExit>,
    state: Res<State<GameState>>,
) {
    let now = Instant::now();
    report.frames += 1;
    if let Some(last) = report.last {
        // Only count frames where the world is simulating.
        if *state.get() == GameState::Playing {
            report.playing_frames += 1;
            if report.playing_frames > 30 {
                report.frame_times_ms.push((now - last).as_secs_f64() * 1000.0);
            }
        }
    }
    report.last = Some(now);

    if let (Some(name), Some(target), Some(dir)) = (pending.0.take(), &target, &run.shoot) {
        let _ = std::fs::create_dir_all(dir);
        let path = dir.join(format!("{name}.png"));
        commands.spawn(Screenshot::image(target.0.clone())).observe(save_to_disk(path.clone()));
        report.shots_taken.push(path);
    }

    if bot.done() {
        if !report.printed {
            report.printed = true;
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
                println!("frames measured: {}", times.len());
            }
            if let Some(m) = motion {
                println!("planted toe peak {:.3} cm, {} full-contact foot samples; ticks per clip {:?}", m.peak_cm, m.samples, m.clips);
                println!("changing speed peak {:.3} cm, {} full-contact foot samples", m.changing_speed_cm, m.changing_speed_samples);
                println!("stairs peak {:.3} cm, {} full-contact foot samples; replay signature {:016x}", m.stair_peak_cm, m.stair_samples, m.trace);
                println!("longest grounded pivot {:.1} degrees; {:.2} cm of horizontal travel after braking", m.pivot_angle.to_degrees(), m.pivot_cm);
                report.failed |= m.samples == 0 || m.stair_samples == 0;
            }
            match report.load_distance {
                Some((flat, vertical)) if flat < 0.02 && vertical < 0.1 => {
                    println!("save/load check: ok (restored within {flat:.4} m flat, {vertical:.4} m high)")
                }
                Some((flat, vertical)) => {
                    println!("save/load check: FAILED (off by {flat:.3} m flat, {vertical:.3} m high)");
                    report.failed = true;
                }
                None => {
                    println!("save/load check: not reached");
                    report.failed = true;
                }
            }
        }
        // Wait for every PNG to reach the disk before leaving.
        let missing = report.shots_taken.iter().filter(|p| !p.is_file()).count();
        report.frames_after_end += 1;
        if missing == 0 {
            exit.write(if report.failed { AppExit::error() } else { AppExit::Success });
        } else if report.frames_after_end > 600 {
            println!("pictures missing: {missing}");
            exit.write(AppExit::error());
        }
    }
}
