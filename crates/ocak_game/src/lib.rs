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
            MenuCommand::Continue | MenuCommand::LoadGame => {
                load.write(LoadRequest(SaveSlot::Quick));
            }
            MenuCommand::Resume => {
                events.write(GameEvent::Resume);
            }
            MenuCommand::SaveGame => {
                save.write(SaveRequest(SaveSlot::Quick));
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
    mut menu: MessageReader<MenuCommand>,
    mut events: MessageWriter<GameEvent>,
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
    // Only the menu asks to start or resume. An ordinary load request keeps the current state.
    let mut after_load = menu.read().filter_map(|command| match command {
        MenuCommand::Continue => Some(GameEvent::StartGame),
        MenuCommand::LoadGame => Some(GameEvent::Resume),
        _ => None,
    }).last();
    for LoadRequest(slot) in loads.read() {
        match SaveData::load(&dir.0, *slot) {
            Ok(data) => {
                if players.is_empty() || cameras.is_empty() {
                    toast.show("Game not ready to load");
                    continue;
                }
                for (mut state, mut facing) in &mut players {
                    for mut rig in &mut cameras {
                        apply_save(&data, &mut state, &mut facing, &mut rig, &mut stats.0);
                    }
                }
                if *slot == SaveSlot::Quick && let Some(event) = after_load.take() {
                    events.write(event);
                }
                toast.show("Game loaded");
            }
            Err(e) => {
                warn!("load failed: {e}");
                toast.show(match e {
                    settings::FileError::TooNew { .. } => "This save needs a newer game version",
                    settings::FileError::Parse(_) => "Could not read the save",
                    settings::FileError::Io(_) => "No save to load",
                });
            }
        }
    }
}

/// Push the quality preset to the shadow map and anti-aliasing.
fn apply_quality(
    settings: Res<Settings>,
    mut shadows: Option<ResMut<bevy::light::DirectionalLightShadowMap>>,
    mut cameras: Query<&mut bevy::render::view::Msaa, With<Camera3d>>,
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
    exit: MessageReader<AppExit>,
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
        if *left <= 0.0 || !exit.is_empty() {
            if let Err(e) = settings.save(&dir.0) {
                warn!("settings not saved: {e}");
            }
            *pending = None;
        }
    }
}

#[cfg(test)]
mod menu_file_tests {
    use super::*;
    use std::{fs, time::Duration};

    fn menu(name: &str, state: GameState) -> (App, PathBuf) {
        let dir = std::env::temp_dir().join(format!("ocak_menu_{name}_{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mut app = App::new();
        app.add_plugins(bevy::state::app::StatesPlugin)
            .insert_state(state)
            .insert_resource(DataDir(dir.clone()))
            .init_resource::<Time<Real>>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<ActionState>()
            .init_resource::<Settings>()
            .init_resource::<MenuView>()
            .init_resource::<Toast>()
            .init_resource::<SpawnPoint>()
            .init_resource::<PlayStats>()
            .add_message::<GameEvent>()
            .add_message::<MenuCommand>()
            .add_message::<SaveRequest>()
            .add_message::<LoadRequest>()
            .add_systems(Update, (
                state::apply_events,
                ui::sync_menu_with_state.run_if(state_changed::<GameState>),
                ui::menu_input.run_if(menu_visible),
                handle_menu_commands,
                handle_save_load,
                persist_settings,
            ).chain());
        app.world_mut().spawn(PlayerBundle::default());
        app.world_mut().spawn(OrbitCamera::default());
        app.update();
        (app, dir)
    }

    #[test]
    fn choosing_new_game_does_not_save_unedited_controls() {
        let (mut app, dir) = menu("new_game", GameState::Menu);
        app.world_mut().resource_mut::<ActionState>().set(Action::MenuConfirm, 1.0);
        app.update();
        app.world_mut().resource_mut::<ActionState>().begin_frame();
        app.world_mut().resource_mut::<Time<Real>>().advance_by(Duration::from_secs(1));
        app.update();
        app.update();
        assert_eq!(*app.world().resource::<State<GameState>>().get(), GameState::Playing);
        assert!(!dir.join(settings::SETTINGS_FILE).exists());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn a_real_slider_edit_is_saved_after_the_delay() {
        let (mut app, dir) = menu("slider", GameState::Menu);
        app.world_mut().resource_mut::<MenuView>().model = Some(menu::MenuModel::new(menu::MenuPage::Settings, false));
        app.world_mut().resource_mut::<ActionState>().set(Action::MenuLeft, 1.0);
        app.update();
        assert_eq!(app.world().resource::<Settings>().master, 0.7);
        assert!(!dir.join(settings::SETTINGS_FILE).exists());
        app.world_mut().resource_mut::<ActionState>().begin_frame();
        app.world_mut().resource_mut::<Time<Real>>().advance_by(Duration::from_millis(450));
        app.update();
        assert_eq!(Settings::load(&dir).0.master, 0.7);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn quitting_during_the_save_delay_keeps_the_last_edit() {
        let (mut app, dir) = menu("quit", GameState::Menu);
        app.world_mut().resource_mut::<Settings>().master = 0.3;
        app.update();
        assert!(!dir.join(settings::SETTINGS_FILE).exists());
        app.world_mut().resource_mut::<Settings>().master = 0.25;
        app.world_mut().write_message(MenuCommand::QuitApp);
        app.update();
        assert_eq!(Settings::load(&dir).0.master, 0.25);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn only_a_successful_menu_load_resumes_play() {
        for (start, command) in [(GameState::Menu, MenuCommand::Continue), (GameState::Paused, MenuCommand::LoadGame)] {
            let (mut app, dir) = menu(&format!("load_{start:?}"), start);
            fs::write(dir.join(SaveSlot::Quick.file_name()), b"broken").unwrap();
            let load = |app: &mut App| {
                app.world_mut().write_message(command);
                for _ in 0..3 {
                    app.update();
                }
                *app.world().resource::<State<GameState>>().get()
            };
            assert_eq!(load(&mut app), start);
            let mut save = SaveData::default();
            save.stats.jumps = 7;
            save.save(&dir, SaveSlot::Quick).unwrap();
            assert_eq!(load(&mut app), GameState::Playing);
            assert_eq!(app.world().resource::<PlayStats>().0.jumps, 7);
            let _ = fs::remove_dir_all(dir);
        }
    }
}

