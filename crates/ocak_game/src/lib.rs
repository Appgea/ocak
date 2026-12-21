//! Ocak game kit: the starter every new Ocak game copies.
//!
//! What you get on day one:
//! - [`actions`]: input actions on keyboard, mouse and gamepad, rebindable and saved.
//! - [`collision`] and [`controller`]: a kinematic third-person character with slopes, steps,
//!   jump, coyote time and a jump buffer. No physics engine needed.
//! - [`camera`]: a smooth orbit camera that does not clip into walls.
//! - [`state`]: Boot, Menu, Playing and Paused, with a loading gate for assets.
//! - [`menu`] and [`ui`]: main, pause, settings and key binding menus, and a HUD.
//! - [`settings`] and [`save`]: versioned JSON files, written atomically.
//! - [`audio`]: master, music and effects volume.
//!
//! Add [`OcakGamePlugin`], spawn a character with [`PlayerBundle`] and an [`camera::OrbitCamera`],
//! mark level geometry with [`collision::Solid`]. See `examples/games/ocak_starter.rs`.

pub mod actions;
pub mod audio;
pub mod camera;
pub mod collision;
pub mod controller;
pub mod input;
pub mod menu;
pub mod save;
pub mod settings;
pub mod state;
pub mod ui;

use std::path::PathBuf;

use bevy::app::AppExit;
use bevy::prelude::*;

use crate::actions::{Action, ActionState};
use crate::audio::apply_mix;
use crate::camera::{CameraTarget, OrbitCamera, drive_camera};
use crate::collision::{CollisionWorld, build_world};
use crate::controller::{CharacterInput, CharacterState, ControllerConfig, Facing, PlayerControlled, drive_characters};
use crate::menu::MenuCommand;
use crate::save::{CameraSave, PlayerSave, SaveData, SaveSlot, StatsSave};
use crate::settings::{DataDir, Settings};
use crate::state::{BootGate, GameEvent, GameState};
use crate::ui::{MenuView, Toast};

/// Frequently used names.
pub mod prelude {
    pub use crate::actions::{Action, ActionState, Binding, InputMap};
    pub use crate::camera::{CameraTarget, OrbitCamera};
    pub use crate::collision::{CollisionWorld, Solid, SolidBox};
    pub use crate::controller::{CharacterInput, CharacterState, ControllerConfig, Facing, PlayerControlled};
    pub use crate::input::{ScriptStep, ScriptedInput};
    pub use crate::settings::{DataDir, Quality, Settings};
    pub use crate::state::{BootGate, GameEvent, GameState};
    pub use crate::{OcakGameConfig, OcakGamePlugin, OcakGameSet, PlayStats, PlayerBundle, SpawnPoint};
}

/// Plugin settings that do not change while the game runs.
#[derive(Resource, Clone, Debug)]
pub struct OcakGameConfig {
    /// Name of the game. Shown on the main menu and used for the data folder.
    pub title: String,
    /// Folder name for settings and saves, under the user's data directory.
    pub folder: String,
    /// One line of controls shown at the bottom of the HUD.
    pub hint: String,
    /// Hide and lock the mouse while playing.
    pub grab_cursor: bool,
    /// Frames to show the splash at least.
    pub splash_frames: u32,
    /// Use this folder instead of the user's data directory. Tests and benches use it.
    pub data_dir: Option<PathBuf>,
}

impl Default for OcakGameConfig {
    fn default() -> Self {
        Self {
            title: "Ocak Game".to_string(),
            folder: "ocak_game".to_string(),
            hint: "WASD move   Space jump   Shift sprint   F5 save   F9 load   Esc pause".to_string(),
            grab_cursor: true,
            splash_frames: 30,
            data_dir: None,
        }
    }
}

/// Where a new game starts.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct SpawnPoint {
    /// Feet position.
    pub feet: Vec3,
    /// Facing in radians.
    pub yaw: f32,
}

/// Counters saved with the game.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct PlayStats(pub StatsSave);

/// Ask to write a save.
#[derive(Message, Clone, Copy, Debug)]
pub struct SaveRequest(pub SaveSlot);

/// Ask to read a save.
#[derive(Message, Clone, Copy, Debug)]
pub struct LoadRequest(pub SaveSlot);

/// Order of the kit's systems each frame.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub enum OcakGameSet {
    /// Read devices or the script into `ActionState`.
    Input,
    /// Move characters and the camera.
    Gameplay,
    /// Menus, HUD and files.
    Interface,
}

/// Everything a controllable player needs on one entity: add a mesh as a child.
#[derive(Bundle, Default)]
pub struct PlayerBundle {
    /// Marks the entity the input drives.
    pub player: PlayerControlled,
    /// The camera follows this.
    pub target: CameraTarget,
    /// Tuning.
    pub config: ControllerConfig,
    /// Where it is and what it does.
    pub state: CharacterState,
    /// This frame's wishes.
    pub input: CharacterInput,
    /// Body direction.
    pub facing: Facing,
    /// Placement.
    pub transform: Transform,
}

/// The kit.
pub struct OcakGamePlugin {
    /// Settings that do not change while running.
    pub config: OcakGameConfig,
}

impl OcakGamePlugin {
    /// The kit with these settings.
    pub fn new(config: OcakGameConfig) -> Self {
        Self { config }
    }
}

impl Plugin for OcakGamePlugin {
    fn build(&self, app: &mut App) {
        #[cfg(feature = "ocak_physics")]
        if !app.is_plugin_added::<bevy::ocak_physics::OcakPhysicsPlugin>() {
            app.add_plugins(bevy::ocak_physics::OcakPhysicsPlugin);
        }
        let data_dir = match &self.config.data_dir {
            Some(path) => DataDir(path.clone()),
            None => DataDir::for_game(&self.config.folder),
        };
        let (settings, problem) = Settings::load(&data_dir.0);
        if let Some(problem) = problem {
            warn!("settings not loaded, using defaults: {problem}");
        }
        app.insert_resource(self.config.clone())
            .insert_resource(data_dir)
            .insert_resource(settings)
            .init_resource::<ActionState>()
            .init_resource::<CollisionWorld>()
            .init_resource::<SpawnPoint>()
            .init_resource::<PlayStats>()
            .init_resource::<MenuView>()
            .init_resource::<Toast>()
            .insert_resource(BootGate::new(self.config.splash_frames))
            .init_state::<GameState>()
            .add_message::<GameEvent>()
            .add_message::<MenuCommand>()
            .add_message::<SaveRequest>()
            .add_message::<LoadRequest>()
            .configure_sets(Update, (OcakGameSet::Input, OcakGameSet::Gameplay, OcakGameSet::Interface).chain())
            .add_systems(Startup, ui::spawn_static_ui)
            .add_systems(Update, (input::read_devices, input::run_script).chain().in_set(OcakGameSet::Input))
            .add_systems(
                Update,
                (
                    build_world,
                    (drive_characters, drive_camera, count_play_time, count_jumps, quick_keys, pause_key)
                        .chain()
                        .run_if(in_state(GameState::Playing)),
                    menu_backdrop_camera.run_if(in_state(GameState::Menu)),
                )
                    .chain()
                    .in_set(OcakGameSet::Gameplay),
            )
            .add_systems(
                Update,
                (
                    state::run_boot_gate.run_if(in_state(GameState::Boot)),
                    state::apply_events,
                    ui::sync_menu_with_state.run_if(state_changed::<GameState>),
                    ui::menu_input.run_if(menu_visible),
                    handle_menu_commands,
                    handle_save_load,
                    ui::render_menu,
                    ui::update_hud,
                    ui::update_splash,
                    apply_mix,
                    apply_quality,
                    persist_settings,
                    input::update_cursor,
                )
                    .chain()
                    .in_set(OcakGameSet::Interface),
            );
    }
}

fn menu_visible(state: Res<State<GameState>>) -> bool {
    state.get().menu_visible()
}

/// The pause key while playing. In the pause menu the menu code handles it.
fn pause_key(actions: Res<ActionState>, mut events: MessageWriter<GameEvent>) {
    if actions.just_pressed(Action::Pause) {
        events.write(GameEvent::Pause);
    }
}

fn count_play_time(time: Res<Time>, mut stats: ResMut<PlayStats>) {
    stats.0.play_time += time.delta_secs_f64();
}

fn count_jumps(mut stats: ResMut<PlayStats>, players: Query<&CharacterState, With<PlayerControlled>>) {
    for p in &players {
        stats.0.jumps += p.just_jumped as u32;
    }
}

fn quick_keys(actions: Res<ActionState>, mut save: MessageWriter<SaveRequest>, mut load: MessageWriter<LoadRequest>) {
    if actions.just_pressed(Action::QuickSave) {
        save.write(SaveRequest(SaveSlot::Quick));
    }
    if actions.just_pressed(Action::QuickLoad) {
        load.write(LoadRequest(SaveSlot::Quick));
    }
}

/// On the main menu the camera drifts slowly round the player.
fn menu_backdrop_camera(
    time: Res<Time>,
    world: Res<CollisionWorld>,
    player: Query<&Transform, (With<CameraTarget>, Without<OrbitCamera>)>,
    mut cameras: Query<(&mut OrbitCamera, &mut Transform)>,
) {
    let Some(target) = player.iter().next() else { return };
    for (mut rig, mut transform) in &mut cameras {
        rig.yaw += 0.12 * time.delta_secs();
        *transform = rig.update(target.translation, &world, time.delta_secs());
    }
}

/// Capture what the save file holds from the live game.
pub fn capture_save(state: &CharacterState, facing: &Facing, rig: &OrbitCamera, stats: &StatsSave) -> SaveData {
    SaveData::new(
        PlayerSave { position: state.feet.to_array(), yaw: facing.yaw },
        CameraSave { yaw: rig.yaw, pitch: rig.pitch },
        *stats,
    )
}

/// Put a save back into the live game.
pub fn apply_save(data: &SaveData, state: &mut CharacterState, facing: &mut Facing, rig: &mut OrbitCamera, stats: &mut StatsSave) {
    *state = CharacterState::at(Vec3::from_array(data.player.position));
    facing.yaw = data.player.yaw;
    rig.yaw = data.camera.yaw;
    rig.pitch = data.camera.pitch;
    rig.started = false;
    rig.current_distance = rig.distance;
    *stats = data.stats;
}

fn handle_menu_commands(
    mut commands_in: MessageReader<MenuCommand>,
    mut events: MessageWriter<GameEvent>,
    mut load: MessageWriter<LoadRequest>,
    mut save: MessageWriter<SaveRequest>,
    mut exit: MessageWriter<AppExit>,
    spawn: Res<SpawnPoint>,
    mut stats: ResMut<PlayStats>,
    mut players: Query<(&mut CharacterState, &mut Facing), With<PlayerControlled>>,
    mut cameras: Query<&mut OrbitCamera>,
) {
    for command in commands_in.read() {
        match command {
            MenuCommand::NewGame => {
                for (mut state, mut facing) in &mut players {
                    *state = CharacterState::at(spawn.feet);
                    facing.yaw = spawn.yaw;
                }
                for mut rig in &mut cameras {
                    rig.yaw = spawn.yaw;
                    rig.started = false;
                    rig.current_distance = rig.distance;
                }
                stats.0 = StatsSave::default();
                events.write(GameEvent::StartGame);
            }
            MenuCommand::Continue => {
                events.write(GameEvent::StartGame);
                load.write(LoadRequest(SaveSlot::Quick));
            }
            MenuCommand::Resume => {
                events.write(GameEvent::Resume);
            }
            MenuCommand::SaveGame => {
                save.write(SaveRequest(SaveSlot::Quick));
            }
            MenuCommand::LoadGame => {
                load.write(LoadRequest(SaveSlot::Quick));
                events.write(GameEvent::Resume);
            }
            MenuCommand::QuitToMenu => {
                events.write(GameEvent::QuitToMenu);
            }
            MenuCommand::QuitApp => {
                exit.write(AppExit::Success);
            }
        }
    }
}

fn handle_save_load(
    mut saves: MessageReader<SaveRequest>,
    mut loads: MessageReader<LoadRequest>,
    dir: Res<DataDir>,
    mut toast: ResMut<Toast>,
    mut stats: ResMut<PlayStats>,
    mut players: Query<(&mut CharacterState, &mut Facing), With<PlayerControlled>>,
    mut cameras: Query<&mut OrbitCamera>,
) {
    for SaveRequest(slot) in saves.read() {
        let (Some((state, facing)), Some(rig)) = (players.iter().next(), cameras.iter().next()) else { continue };
        let data = capture_save(state, facing, rig, &stats.0);
        match data.save(&dir.0, *slot) {
            Ok(_) => toast.show("Game saved"),
            Err(e) => {
                warn!("save failed: {e}");
                toast.show("Save failed");
            }
        }
    }
    for LoadRequest(slot) in loads.read() {
        match SaveData::load(&dir.0, *slot) {
            Ok(data) => {
                for (mut state, mut facing) in &mut players {
                    for mut rig in &mut cameras {
                        apply_save(&data, &mut state, &mut facing, &mut rig, &mut stats.0);
                    }
                }
                toast.show("Game loaded");
            }
            Err(e) => {
                warn!("load failed: {e}");
                toast.show("No save to load");
            }
        }
    }
}

/// Push the quality preset to the shadow map and anti-aliasing.
fn apply_quality(
    settings: Res<Settings>,
    mut shadows: Option<ResMut<bevy::light::DirectionalLightShadowMap>>,
    mut cameras: Query<
        &mut bevy::render::view::Msaa,
        (With<Camera3d>, Without<bevy::anti_alias::taa::TemporalAntiAliasing>),
    >,
) {
    if !settings.is_changed() {
        return;
    }
    if let Some(shadows) = shadows.as_mut() {
        shadows.size = settings.quality.shadow_map_size();
    }
    for mut msaa in &mut cameras {
        *msaa = match settings.quality.msaa_samples() {
            1 => bevy::render::view::Msaa::Off,
            2 => bevy::render::view::Msaa::Sample2,
            _ => bevy::render::view::Msaa::Sample4,
        };
    }
}

/// Write the settings file shortly after the player stops changing things.
fn persist_settings(
    time: Res<Time<Real>>,
    settings: Res<Settings>,
    dir: Res<DataDir>,
    mut pending: Local<Option<f32>>,
    mut first: Local<bool>,
) {
    if settings.is_changed() {
        if !*first {
            // The first change is the plugin inserting the loaded file. Nothing to write.
            *first = true;
        } else {
            *pending = Some(0.4);
        }
    }
    if let Some(left) = pending.as_mut() {
        *left -= time.delta_secs();
        if *left <= 0.0 {
            if let Err(e) = settings.save(&dir.0) {
                warn!("settings not saved: {e}");
            }
            *pending = None;
        }
    }
}

