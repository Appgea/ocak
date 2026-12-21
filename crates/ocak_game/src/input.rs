//! Systems that turn real devices, or a script, into [`ActionState`].

use bevy::input::gamepad::{GamepadAxis, GamepadButton};
use bevy::input::mouse::AccumulatedMouseMotion;
use bevy::prelude::*;
use bevy::window::{CursorGrabMode, CursorOptions, PrimaryWindow};

use crate::actions::{Action, ActionState, LiveInput, apply_dead_zone};
use crate::settings::Settings;
use crate::state::GameState;

/// Radians of turn per pixel of mouse movement at sensitivity 1.
pub const MOUSE_RADIANS_PER_PIXEL: f32 = 0.0022;
/// Radians per second of turn at full right stick at sensitivity 1.
pub const STICK_RADIANS_PER_SECOND: f32 = 2.6;

/// Read keyboard, mouse and gamepads into the action state. Skipped while a script drives the game.
pub fn read_devices(
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    pads: Query<&Gamepad>,
    settings: Res<Settings>,
    state: Res<State<GameState>>,
    time: Res<Time<Real>>,
    script: Option<Res<ScriptedInput>>,
    mut actions: ResMut<ActionState>,
) {
    actions.begin_frame();
    if script.is_some() {
        return;
    }
    let pads: Vec<&Gamepad> = pads.iter().collect();
    let source = LiveInput { keys: &keys, mouse: &mouse, pads: &pads };
    actions.read(&settings.bindings, &source);

    if *state.get() == GameState::Playing {
        let mut look = motion.delta * MOUSE_RADIANS_PER_PIXEL;
        for pad in &pads {
            let stick = Vec2::new(
                apply_dead_zone(pad.get(GamepadAxis::RightStickX).unwrap_or(0.0)),
                apply_dead_zone(pad.get(GamepadAxis::RightStickY).unwrap_or(0.0)),
            );
            // Stick up looks up. Mouse down looks down. Both end as "positive y = down".
            look += Vec2::new(stick.x, -stick.y) * STICK_RADIANS_PER_SECOND * time.delta_secs();
        }
        actions.look = look * settings.mouse_sensitivity;
    }
}

/// One stretch of a scripted run: for frames `from..to`, hold these actions and look this way.
#[derive(Clone, Debug)]
pub struct ScriptStep {
    /// First frame, counted from the first update after the script starts.
    pub from: u32,
    /// One past the last frame.
    pub to: u32,
    /// Actions held, with strength.
    pub hold: Vec<(Action, f32)>,
    /// Look delta in radians, added every frame in the stretch.
    pub look: Vec2,
}

impl ScriptStep {
    /// Hold `actions` at full strength for `from..to`.
    pub fn hold(from: u32, to: u32, actions: &[Action]) -> Self {
        Self { from, to, hold: actions.iter().map(|a| (*a, 1.0)).collect(), look: Vec2::ZERO }
    }

    /// Turn the camera by `look` radians per frame for `from..to`.
    pub fn look(from: u32, to: u32, look: Vec2) -> Self {
        Self { from, to, hold: Vec::new(), look }
    }
}

/// A recorded run. While this resource exists, real devices are ignored, so a bench and the screenshots
/// come out the same every time.
#[derive(Resource, Clone, Debug, Default)]
pub struct ScriptedInput {
    /// The steps. They may overlap.
    pub steps: Vec<ScriptStep>,
    /// Frames played so far.
    pub frame: u32,
}

impl ScriptedInput {
    /// A script from steps.
    pub fn new(steps: Vec<ScriptStep>) -> Self {
        Self { steps, frame: 0 }
    }

    /// Write this frame of the script into the action state.
    pub fn apply(&self, actions: &mut ActionState) {
        for step in &self.steps {
            if (step.from..step.to).contains(&self.frame) {
                for (action, value) in &step.hold {
                    actions.set(*action, *value);
                }
                actions.look += step.look;
            }
        }
    }
}

/// Run the script one frame.
pub fn run_script(script: Option<ResMut<ScriptedInput>>, mut actions: ResMut<ActionState>) {
    let Some(mut script) = script else { return };
    script.apply(&mut actions);
    script.frame += 1;
}

/// Hide and lock the mouse while playing, release it in menus.
pub fn update_cursor(
    state: Res<State<GameState>>,
    config: Res<crate::OcakGameConfig>,
    mut cursor: Query<&mut CursorOptions, With<PrimaryWindow>>,
) {
    if !config.grab_cursor {
        return;
    }
    let playing = *state.get() == GameState::Playing;
    for mut options in &mut cursor {
        options.visible = !playing;
        options.grab_mode = if playing { CursorGrabMode::Locked } else { CursorGrabMode::None };
    }
}

/// Which raw input just went down. The key capture on the controls page uses it.
pub fn just_pressed_binding(
    keys: &ButtonInput<KeyCode>,
    mouse: &ButtonInput<MouseButton>,
    pads: &[&Gamepad],
) -> Option<crate::actions::Binding> {
    use crate::actions::Binding;
    if let Some(key) = keys.get_just_pressed().next() {
        return Some(Binding::Key(*key));
    }
    if let Some(button) = mouse.get_just_pressed().next() {
        return Some(Binding::Mouse(*button));
    }
    for pad in pads {
        if let Some(button) = pad.get_just_pressed().next() {
            return Some(Binding::Pad(*button));
        }
    }
    None
}

#[allow(dead_code, reason = "keeps the gamepad button type in scope for docs")]
fn _types(_: GamepadButton) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_script_holds_actions_only_inside_its_frames() {
        let mut script = ScriptedInput::new(vec![ScriptStep::hold(2, 4, &[Action::Jump])]);
        let mut actions = ActionState::default();
        let mut seen = Vec::new();
        for _ in 0..6 {
            actions.begin_frame();
            script.apply(&mut actions);
            seen.push((actions.pressed(Action::Jump), actions.just_pressed(Action::Jump)));
            script.frame += 1;
        }
        assert_eq!(
            seen,
            [(false, false), (false, false), (true, true), (true, false), (false, false), (false, false)]
        );
    }

    #[test]
    fn a_script_adds_look() {
        let script = ScriptedInput::new(vec![
            ScriptStep::look(0, 10, Vec2::new(0.1, 0.0)),
            ScriptStep::look(0, 10, Vec2::new(0.0, 0.2)),
        ]);
        let mut actions = ActionState::default();
        actions.begin_frame();
        script.apply(&mut actions);
        assert_eq!(actions.look, Vec2::new(0.1, 0.2));
    }
}
