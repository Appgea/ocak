//! The top level game state machine: Boot, Menu, Playing, Paused.
//!
//! Transitions go through [`GameEvent`] messages. The rules live in [`GameState::after`], a plain
//! function, so they are tested without an app. Bad requests (for example "resume" while on the
//! menu) are ignored, never half applied.

use bevy::prelude::*;

/// Where the game is.
#[derive(States, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum GameState {
    /// Loading settings and assets. Shows the splash.
    #[default]
    Boot,
    /// The main menu.
    Menu,
    /// The game runs.
    Playing,
    /// The game is frozen behind the pause menu.
    Paused,
}

/// A request to change state.
#[derive(Message, Clone, Copy, Debug, PartialEq, Eq)]
pub enum GameEvent {
    /// Boot work is done.
    BootDone,
    /// Start or continue from the main menu.
    StartGame,
    /// Pause if playing.
    Pause,
    /// Resume if paused.
    Resume,
    /// Pause when playing, resume when paused. What the pause key does.
    TogglePause,
    /// Leave the game for the main menu.
    QuitToMenu,
}

impl GameState {
    /// The state after `event`, or `None` if the event means nothing here.
    pub fn after(self, event: GameEvent) -> Option<GameState> {
        use GameEvent::*;
        use GameState::*;
        match (self, event) {
            (Boot, BootDone) => Some(Menu),
            (Menu, StartGame) => Some(Playing),
            (Playing, Pause | TogglePause) => Some(Paused),
            (Paused, Resume | TogglePause) => Some(Playing),
            (Playing | Paused, QuitToMenu) => Some(Menu),
            _ => None,
        }
    }

    /// True when the world should simulate.
    pub fn simulating(self) -> bool {
        self == GameState::Playing
    }

    /// True when a menu is on screen.
    pub fn menu_visible(self) -> bool {
        matches!(self, GameState::Menu | GameState::Paused)
    }
}

/// Handles the assets Boot must wait for. Add a handle with `watch`. Boot ends when all are loaded.
#[derive(Resource, Default)]
pub struct BootGate {
    /// Handles still to load.
    pub waiting: Vec<UntypedHandle>,
    /// Frames to wait at least, so the splash shows.
    pub min_frames: u32,
    frames: u32,
}

impl BootGate {
    /// A gate that stays closed for at least `min_frames` frames.
    pub fn new(min_frames: u32) -> Self {
        Self { waiting: Vec::new(), min_frames, frames: 0 }
    }

    /// Wait for this asset, and everything it depends on, before leaving Boot.
    pub fn watch(&mut self, handle: impl Into<UntypedHandle>) {
        self.waiting.push(handle.into());
    }

    /// Progress from 0 to 1. Counts the minimum splash time too.
    pub fn progress(&self, loaded: usize) -> f32 {
        let total = self.waiting.len();
        let assets = if total == 0 { 1.0 } else { loaded as f32 / total as f32 };
        let splash = if self.min_frames == 0 { 1.0 } else { (self.frames as f32 / self.min_frames as f32).min(1.0) };
        assets.min(splash)
    }
}

/// Plugin-side system: leave Boot once the gate is open. Sends `BootDone`.
pub fn run_boot_gate(
    assets: Res<AssetServer>,
    mut gate: ResMut<BootGate>,
    mut events: MessageWriter<GameEvent>,
) {
    gate.frames += 1;
    let loaded = gate
        .waiting
        .iter()
        .filter(|h| assets.is_loaded_with_dependencies(h.id()))
        .count();
    let failed = gate.waiting.iter().any(|h| assets.load_state(h.id()).is_failed());
    if failed {
        // A missing asset must not trap the player on the splash. Log it and go on.
        warn!("an asset failed to load; leaving Boot anyway");
    }
    if failed || gate.progress(loaded) >= 1.0 {
        events.write(GameEvent::BootDone);
    }
}

/// Plugin-side system: apply every event to the state.
pub fn apply_events(
    mut events: MessageReader<GameEvent>,
    state: Res<State<GameState>>,
    mut next: ResMut<NextState<GameState>>,
) {
    let mut current = *state.get();
    for event in events.read() {
        if let Some(to) = current.after(*event) {
            current = to;
            next.set(to);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use GameEvent::*;
    use GameState::*;

    #[test]
    fn the_happy_path() {
        let mut s = Boot;
        for (event, expect) in [
            (BootDone, Menu),
            (StartGame, Playing),
            (TogglePause, Paused),
            (TogglePause, Playing),
            (Pause, Paused),
            (Resume, Playing),
            (QuitToMenu, Menu),
        ] {
            s = s.after(event).unwrap_or_else(|| panic!("{s:?} + {event:?} should move"));
            assert_eq!(s, expect);
        }
    }

    #[test]
    fn nonsense_events_are_ignored() {
        assert_eq!(Boot.after(StartGame), None);
        assert_eq!(Boot.after(TogglePause), None);
        assert_eq!(Menu.after(Resume), None);
        assert_eq!(Menu.after(TogglePause), None);
        assert_eq!(Menu.after(QuitToMenu), None);
        assert_eq!(Playing.after(StartGame), None);
        assert_eq!(Playing.after(Resume), None);
        assert_eq!(Paused.after(Pause), None);
        assert_eq!(Paused.after(BootDone), None);
    }

    #[test]
    fn no_state_can_reach_boot_again() {
        for s in [Boot, Menu, Playing, Paused] {
            for e in [BootDone, StartGame, Pause, Resume, TogglePause, QuitToMenu] {
                assert_ne!(s.after(e), Some(Boot));
            }
        }
    }

    #[test]
    fn only_playing_simulates_and_menus_show() {
        assert!(Playing.simulating());
        assert!(!Paused.simulating() && !Menu.simulating() && !Boot.simulating());
        assert!(Menu.menu_visible() && Paused.menu_visible());
        assert!(!Playing.menu_visible() && !Boot.menu_visible());
    }

    #[test]
    fn app_follows_the_events() {
        let mut app = App::new();
        app.add_plugins(bevy::state::app::StatesPlugin)
            .init_state::<GameState>()
            .add_message::<GameEvent>()
            .add_systems(Update, apply_events);
        let send = |app: &mut App, e: GameEvent| {
            app.world_mut().write_message(e);
            app.update();
            app.update();
        };
        let now = |app: &App| *app.world().resource::<State<GameState>>().get();
        app.update();
        assert_eq!(now(&app), Boot);
        send(&mut app, StartGame);
        assert_eq!(now(&app), Boot, "cannot skip the boot");
        send(&mut app, BootDone);
        assert_eq!(now(&app), Menu);
        send(&mut app, StartGame);
        assert_eq!(now(&app), Playing);
        send(&mut app, TogglePause);
        assert_eq!(now(&app), Paused);
        send(&mut app, QuitToMenu);
        assert_eq!(now(&app), Menu);
    }

    #[test]
    fn two_events_in_one_frame_chain() {
        let mut app = App::new();
        app.add_plugins(bevy::state::app::StatesPlugin)
            .init_state::<GameState>()
            .add_message::<GameEvent>()
            .add_systems(Update, apply_events);
        app.update();
        app.world_mut().write_message(BootDone);
        app.world_mut().write_message(StartGame);
        app.update();
        app.update();
        assert_eq!(*app.world().resource::<State<GameState>>().get(), Playing);
    }

    #[test]
    fn gate_progress_counts_assets_and_splash() {
        let mut gate = BootGate { min_frames: 10, ..Default::default() };
        assert_eq!(gate.progress(0), 0.0, "splash time not served yet");
        gate.frames = 10;
        assert_eq!(gate.progress(0), 1.0, "no assets to wait for");
    }
}
