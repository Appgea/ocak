//! Input actions: what the player means, not which key they pressed.
//!
//! Game code asks `ActionState::pressed(Action::Jump)`. The `InputMap` says which keys, mouse
//! buttons and gamepad buttons or sticks make `Jump` happen. The map can be changed by the player
//! and is saved with the settings.

use std::collections::BTreeMap;

use bevy::input::gamepad::{GamepadAxis, GamepadButton};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};

/// Everything the player can do. Gameplay actions can be rebound. Menu actions are fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Action {
    /// Walk forward (camera relative).
    MoveForward,
    /// Walk back.
    MoveBack,
    /// Strafe left.
    MoveLeft,
    /// Strafe right.
    MoveRight,
    /// Jump. Hold for a higher jump.
    Jump,
    /// Run faster while held.
    Sprint,
    /// Write the player to the quick save slot.
    QuickSave,
    /// Read the quick save slot back.
    QuickLoad,
    /// Open or close the pause menu.
    Pause,
    /// Menu: move up.
    MenuUp,
    /// Menu: move down.
    MenuDown,
    /// Menu: change a value down.
    MenuLeft,
    /// Menu: change a value up.
    MenuRight,
    /// Menu: choose the selected item.
    MenuConfirm,
    /// Menu: go back one page.
    MenuBack,
}

impl Action {
    /// All actions in a stable order.
    pub const ALL: [Action; 15] = [
        Action::MoveForward,
        Action::MoveBack,
        Action::MoveLeft,
        Action::MoveRight,
        Action::Jump,
        Action::Sprint,
        Action::QuickSave,
        Action::QuickLoad,
        Action::Pause,
        Action::MenuUp,
        Action::MenuDown,
        Action::MenuLeft,
        Action::MenuRight,
        Action::MenuConfirm,
        Action::MenuBack,
    ];

    /// The actions a player may rebind, in the order the controls page lists them.
    pub const REBINDABLE: [Action; 9] = [
        Action::MoveForward,
        Action::MoveBack,
        Action::MoveLeft,
        Action::MoveRight,
        Action::Jump,
        Action::Sprint,
        Action::QuickSave,
        Action::QuickLoad,
        Action::Pause,
    ];

    /// True if the player may change this action's binding.
    pub fn rebindable(self) -> bool {
        Self::REBINDABLE.contains(&self)
    }

    /// Name shown in menus.
    pub fn label(self) -> &'static str {
        match self {
            Action::MoveForward => "Move forward",
            Action::MoveBack => "Move back",
            Action::MoveLeft => "Move left",
            Action::MoveRight => "Move right",
            Action::Jump => "Jump",
            Action::Sprint => "Sprint",
            Action::QuickSave => "Quick save",
            Action::QuickLoad => "Quick load",
            Action::Pause => "Pause",
            Action::MenuUp => "Menu up",
            Action::MenuDown => "Menu down",
            Action::MenuLeft => "Menu left",
            Action::MenuRight => "Menu right",
            Action::MenuConfirm => "Menu confirm",
            Action::MenuBack => "Menu back",
        }
    }

    fn index(self) -> usize {
        Self::ALL.iter().position(|a| *a == self).unwrap_or(0)
    }
}

/// One physical input that can trigger an action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Binding {
    /// A keyboard key.
    Key(KeyCode),
    /// A mouse button.
    Mouse(MouseButton),
    /// A gamepad button.
    Pad(GamepadButton),
    /// One direction of a gamepad stick or trigger axis.
    PadAxis {
        /// The axis.
        axis: GamepadAxis,
        /// True for the positive direction (stick right or up), false for the negative one.
        positive: bool,
    },
}

/// The two kinds of device a binding lives on. An action holds one binding per kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Device {
    /// Keyboard and mouse.
    KeyboardMouse,
    /// Gamepad.
    Gamepad,
}

impl Binding {
    /// Which slot this binding belongs in.
    pub fn device(self) -> Device {
        match self {
            Binding::Key(_) | Binding::Mouse(_) => Device::KeyboardMouse,
            Binding::Pad(_) | Binding::PadAxis { .. } => Device::Gamepad,
        }
    }

    /// Short text for a menu, for example `Space`, `Mouse Left` or `Pad South`.
    pub fn label(self) -> String {
        match self {
            Binding::Key(key) => {
                let text = format!("{key:?}");
                text.strip_prefix("Key")
                    .or_else(|| text.strip_prefix("Digit"))
                    .unwrap_or(&text)
                    .to_string()
            }
            Binding::Mouse(button) => format!("Mouse {button:?}"),
            Binding::Pad(button) => format!("Pad {button:?}"),
            Binding::PadAxis { axis, positive } => {
                format!("Pad {axis:?}{}", if positive { "+" } else { "-" })
            }
        }
    }
}

/// The bindings of one action: at most one per device kind.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActionBinding {
    /// Keyboard or mouse binding.
    pub keyboard: Option<Binding>,
    /// Gamepad binding.
    pub gamepad: Option<Binding>,
}

impl ActionBinding {
    fn slot(&mut self, device: Device) -> &mut Option<Binding> {
        match device {
            Device::KeyboardMouse => &mut self.keyboard,
            Device::Gamepad => &mut self.gamepad,
        }
    }

    /// Both bindings that are set.
    pub fn iter(&self) -> impl Iterator<Item = Binding> {
        self.keyboard.into_iter().chain(self.gamepad)
    }
}

/// Which physical inputs drive which action. Saved with the settings.
#[derive(Resource, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InputMap {
    /// Binding table. A `BTreeMap` keeps the saved file in a stable order.
    pub bindings: BTreeMap<Action, ActionBinding>,
}

impl Default for InputMap {
    fn default() -> Self {
        let key = |code| Some(Binding::Key(code));
        let pad = |button| Some(Binding::Pad(button));
        let axis = |axis, positive| Some(Binding::PadAxis { axis, positive });
        let mut bindings = BTreeMap::new();
        let mut set = |action, keyboard, gamepad| {
            bindings.insert(action, ActionBinding { keyboard, gamepad });
        };
        set(Action::MoveForward, key(KeyCode::KeyW), axis(GamepadAxis::LeftStickY, true));
        set(Action::MoveBack, key(KeyCode::KeyS), axis(GamepadAxis::LeftStickY, false));
        set(Action::MoveLeft, key(KeyCode::KeyA), axis(GamepadAxis::LeftStickX, false));
        set(Action::MoveRight, key(KeyCode::KeyD), axis(GamepadAxis::LeftStickX, true));
        set(Action::Jump, key(KeyCode::Space), pad(GamepadButton::South));
        set(Action::Sprint, key(KeyCode::ShiftLeft), pad(GamepadButton::LeftThumb));
        set(Action::QuickSave, key(KeyCode::F5), pad(GamepadButton::DPadLeft));
        set(Action::QuickLoad, key(KeyCode::F9), pad(GamepadButton::DPadRight));
        set(Action::Pause, key(KeyCode::Escape), pad(GamepadButton::Start));
        set(Action::MenuUp, key(KeyCode::ArrowUp), pad(GamepadButton::DPadUp));
        set(Action::MenuDown, key(KeyCode::ArrowDown), pad(GamepadButton::DPadDown));
        set(Action::MenuLeft, key(KeyCode::ArrowLeft), pad(GamepadButton::DPadLeft));
        set(Action::MenuRight, key(KeyCode::ArrowRight), pad(GamepadButton::DPadRight));
        set(Action::MenuConfirm, key(KeyCode::Enter), pad(GamepadButton::South));
        set(Action::MenuBack, key(KeyCode::Backspace), pad(GamepadButton::East));
        Self { bindings }
    }
}

/// What `InputMap::rebind` did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RebindResult {
    /// The binding was set and nothing else changed.
    Set,
    /// Another action already used this input. The two actions traded bindings.
    Swapped(Action),
    /// This action is fixed and was left alone.
    NotRebindable,
}

impl InputMap {
    /// The binding for one action.
    pub fn get(&self, action: Action) -> ActionBinding {
        self.bindings.get(&action).copied().unwrap_or_default()
    }

    /// Text for the controls page: both device bindings joined, for example `Space / Pad South`.
    pub fn label(&self, action: Action) -> String {
        let b = self.get(action);
        let parts: Vec<String> = b.iter().map(Binding::label).collect();
        if parts.is_empty() {
            "Unbound".to_string()
        } else {
            parts.join(" / ")
        }
    }

    /// Give `action` a new binding in the slot of the binding's device.
    ///
    /// If another rebindable action already uses the same input in that slot, the two swap, so no
    /// input ever drives two gameplay actions and no action is left unbound.
    pub fn rebind(&mut self, action: Action, binding: Binding) -> RebindResult {
        if !action.rebindable() {
            return RebindResult::NotRebindable;
        }
        let device = binding.device();
        let old = *self.bindings.entry(action).or_default().slot(device);
        let mut result = RebindResult::Set;
        let conflict = Action::REBINDABLE.iter().copied().find(|other| {
            *other != action && *self.bindings.entry(*other).or_default().slot(device) == Some(binding)
        });
        if let Some(other) = conflict {
            *self.bindings.entry(other).or_default().slot(device) = old;
            result = RebindResult::Swapped(other);
        }
        *self.bindings.entry(action).or_default().slot(device) = Some(binding);
        result
    }

    /// Put every action back to its default binding.
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Fill in any action missing from a saved file with its default, so old settings files keep working.
    pub fn fill_missing(&mut self) {
        let defaults = Self::default();
        for (action, binding) in defaults.bindings {
            self.bindings.entry(action).or_insert(binding);
        }
    }

    /// Two different rebindable actions that share one input. Always empty after `rebind`.
    pub fn conflicts(&self) -> Vec<(Action, Action)> {
        let mut found = Vec::new();
        for (i, a) in Action::REBINDABLE.iter().enumerate() {
            for b in &Action::REBINDABLE[i + 1..] {
                let (ba, bb) = (self.get(*a), self.get(*b));
                let clash = (ba.keyboard.is_some() && ba.keyboard == bb.keyboard)
                    || (ba.gamepad.is_some() && ba.gamepad == bb.gamepad);
                if clash {
                    found.push((*a, *b));
                }
            }
        }
        found
    }
}

/// How hard an input is held right now, 0 to 1.
pub trait InputSource {
    /// Strength of one binding.
    fn value(&self, binding: Binding) -> f32;

    /// A complete press and release between samples, if the device tracks both edges.
    fn tapped(&self, _binding: Binding) -> bool {
        false
    }
}

/// The live state of every action this frame and last frame, plus the camera look delta.
#[derive(Resource, Clone, Debug, Default)]
pub struct ActionState {
    now: [f32; Action::ALL.len()],
    before: [f32; Action::ALL.len()],
    tapped: [bool; Action::ALL.len()],
    /// Camera look this frame, in radians-ish units already scaled by the device (mouse pixels or stick).
    pub look: Vec2,
}

/// An action counts as held at or above this strength.
pub const PRESS_THRESHOLD: f32 = 0.5;

impl ActionState {
    /// Start a new frame: this frame becomes last frame and every value resets to zero.
    pub fn begin_frame(&mut self) {
        self.before = self.now;
        self.now = [0.0; Action::ALL.len()];
        self.tapped.fill(false);
        self.look = Vec2::ZERO;
    }

    /// Set the strength of one action this frame. The strongest value set wins.
    pub fn set(&mut self, action: Action, value: f32) {
        let slot = &mut self.now[action.index()];
        *slot = slot.max(value.clamp(0.0, 1.0));
    }

    /// Read every action from an input source using a map. Call after `begin_frame`.
    pub fn read(&mut self, map: &InputMap, source: &impl InputSource) {
        for action in Action::ALL {
            let bindings = map.get(action);
            let value = bindings.iter().map(|binding| source.value(binding)).fold(0.0, f32::max);
            self.set(action, value);
            let i = action.index();
            if !self.pressed(action) {
                self.tapped[i] |= bindings.iter().any(|binding| source.tapped(binding));
            }
        }
    }

    /// Strength 0 to 1.
    pub fn value(&self, action: Action) -> f32 {
        self.now[action.index()]
    }

    /// Held this frame.
    pub fn pressed(&self, action: Action) -> bool {
        self.now[action.index()] >= PRESS_THRESHOLD
    }

    /// Went down this frame.
    pub fn just_pressed(&self, action: Action) -> bool {
        let i = action.index();
        if self.pressed(action) { self.before[i] < PRESS_THRESHOLD } else { self.tapped[i] }
    }

    /// Went up this frame.
    pub fn just_released(&self, action: Action) -> bool {
        let i = action.index();
        !self.pressed(action) && (self.before[i] >= PRESS_THRESHOLD || self.tapped[i])
    }

    /// Move input as a vector: x is right, y is forward. Length is at most 1.
    ///
    /// Keys give a unit step, sticks give partial strength. Diagonals are not faster.
    pub fn move_axis(&self) -> Vec2 {
        let v = Vec2::new(
            self.value(Action::MoveRight) - self.value(Action::MoveLeft),
            self.value(Action::MoveForward) - self.value(Action::MoveBack),
        );
        v.clamp_length_max(1.0)
    }
}

/// Dead zone for gamepad sticks. Smaller values read as zero, larger ones are rescaled to start at zero.
pub const STICK_DEAD_ZONE: f32 = 0.15;

/// Remove the dead zone from a stick axis value and rescale so full tilt is still 1.
pub fn apply_dead_zone(value: f32) -> f32 {
    let magnitude = value.abs();
    if magnitude <= STICK_DEAD_ZONE {
        0.0
    } else {
        value.signum() * ((magnitude - STICK_DEAD_ZONE) / (1.0 - STICK_DEAD_ZONE)).min(1.0)
    }
}

/// The real devices as an `InputSource`.
pub struct LiveInput<'a> {
    /// Keyboard state.
    pub keys: &'a ButtonInput<KeyCode>,
    /// Mouse button state.
    pub mouse: &'a ButtonInput<MouseButton>,
    /// Connected gamepads.
    pub pads: &'a [&'a Gamepad],
}

impl InputSource for LiveInput<'_> {
    fn tapped(&self, binding: Binding) -> bool {
        match binding {
            Binding::Key(key) => self.keys.just_pressed(key) && self.keys.just_released(key),
            Binding::Mouse(button) => self.mouse.just_pressed(button) && self.mouse.just_released(button),
            Binding::Pad(button) => self.pads.iter().any(|pad| pad.just_pressed(button) && pad.just_released(button)),
            Binding::PadAxis { .. } => false,
        }
    }

    fn value(&self, binding: Binding) -> f32 {
        match binding {
            Binding::Key(key) => self.keys.pressed(key) as u8 as f32,
            Binding::Mouse(button) => self.mouse.pressed(button) as u8 as f32,
            Binding::Pad(button) => self.pads.iter().any(|pad| pad.pressed(button)) as u8 as f32,
            Binding::PadAxis { axis, positive } => self
                .pads
                .iter()
                .map(|pad| {
                    let raw = pad.get(axis).unwrap_or(0.0);
                    let signed = if positive { raw } else { -raw };
                    apply_dead_zone(signed).max(0.0)
                })
                .fold(0.0, f32::max),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Held(Vec<Binding>);
    impl InputSource for Held {
        fn value(&self, binding: Binding) -> f32 {
            self.0.contains(&binding) as u8 as f32
        }
    }

    fn frame(state: &mut ActionState, map: &InputMap, held: &[Binding]) {
        state.begin_frame();
        state.read(map, &Held(held.to_vec()));
    }

    #[test]
    fn short_button_taps_have_both_edges_but_no_held_frame() {
        let mut map = InputMap::default();
        map.rebind(Action::QuickLoad, Binding::Mouse(MouseButton::Left));
        let mut keys = ButtonInput::default();
        let mut mouse = ButtonInput::default();
        let mut pad = Gamepad::default();
        keys.press(KeyCode::F5);
        keys.release(KeyCode::F5);
        mouse.press(MouseButton::Left);
        mouse.release(MouseButton::Left);
        pad.digital_mut().press(GamepadButton::South);
        pad.digital_mut().release(GamepadButton::South);
        let mut state = ActionState::default();
        let taps = [Action::QuickSave, Action::QuickLoad, Action::Jump];
        state.read(&map, &LiveInput { keys: &keys, mouse: &mouse, pads: &[&pad] });
        for action in taps {
            assert!(state.just_pressed(action), "{action:?}");
            assert!(state.just_released(action), "{action:?}");
            assert!(!state.pressed(action));
            assert_eq!(state.value(action), 0.0);
        }
        keys.clear();
        mouse.clear();
        pad.digital_mut().clear();
        state.begin_frame();
        state.read(&map, &LiveInput { keys: &keys, mouse: &mouse, pads: &[&pad] });
        for action in taps {
            assert!(!state.just_pressed(action));
            assert!(!state.just_released(action));
        }
    }

    #[test]
    fn a_second_quicksave_can_fit_inside_the_first_release_frame() {
        let map = InputMap::default();
        let mut state = ActionState::default();
        let mut keys = ButtonInput::default();
        let mouse = ButtonInput::default();
        keys.press(KeyCode::F5);
        state.read(&map, &LiveInput { keys: &keys, mouse: &mouse, pads: &[] });
        keys.clear();
        keys.release(KeyCode::F5);
        keys.press(KeyCode::F5);
        keys.release(KeyCode::F5);
        state.begin_frame();
        state.read(&map, &LiveInput { keys: &keys, mouse: &mouse, pads: &[] });
        assert!(state.just_pressed(Action::QuickSave));
        assert!(state.just_released(Action::QuickSave));
        assert!(!state.pressed(Action::QuickSave));
    }

    #[test]
    fn tapping_another_binding_does_not_interrupt_a_held_action() {
        let map = InputMap::default();
        let mut state = ActionState::default();
        let mut keys = ButtonInput::default();
        let mouse = ButtonInput::default();
        let mut pad = Gamepad::default();
        keys.press(KeyCode::Space);
        state.read(&map, &LiveInput { keys: &keys, mouse: &mouse, pads: &[&pad] });
        keys.clear();
        pad.digital_mut().press(GamepadButton::South);
        pad.digital_mut().release(GamepadButton::South);
        state.begin_frame();
        state.read(&map, &LiveInput { keys: &keys, mouse: &mouse, pads: &[&pad] });
        assert!(state.pressed(Action::Jump));
        assert!(!state.just_pressed(Action::Jump));
        assert!(!state.just_released(Action::Jump));
    }

    #[test]
    fn default_map_has_every_action_and_no_conflicts() {
        let map = InputMap::default();
        for action in Action::ALL {
            assert!(map.get(action).iter().next().is_some(), "{action:?} unbound");
        }
        assert!(map.conflicts().is_empty());
    }

    #[test]
    fn pressed_just_pressed_just_released() {
        let map = InputMap::default();
        let jump = Binding::Key(KeyCode::Space);
        let mut state = ActionState::default();
        frame(&mut state, &map, &[]);
        assert!(!state.pressed(Action::Jump));
        frame(&mut state, &map, &[jump]);
        assert!(state.pressed(Action::Jump) && state.just_pressed(Action::Jump));
        frame(&mut state, &map, &[jump]);
        assert!(state.pressed(Action::Jump) && !state.just_pressed(Action::Jump));
        frame(&mut state, &map, &[]);
        assert!(!state.pressed(Action::Jump) && state.just_released(Action::Jump));
    }

    #[test]
    fn gamepad_and_keyboard_both_work() {
        let map = InputMap::default();
        let mut state = ActionState::default();
        frame(&mut state, &map, &[Binding::Pad(GamepadButton::South)]);
        assert!(state.pressed(Action::Jump));
        frame(&mut state, &map, &[Binding::Key(KeyCode::Space)]);
        assert!(state.pressed(Action::Jump));
    }

    #[test]
    fn move_axis_diagonal_is_not_faster() {
        let map = InputMap::default();
        let mut state = ActionState::default();
        frame(&mut state, &map, &[Binding::Key(KeyCode::KeyW), Binding::Key(KeyCode::KeyD)]);
        let v = state.move_axis();
        assert!(v.x > 0.0 && v.y > 0.0);
        assert!((v.length() - 1.0).abs() < 1e-5);
        frame(&mut state, &map, &[Binding::Key(KeyCode::KeyW), Binding::Key(KeyCode::KeyS)]);
        assert_eq!(state.move_axis(), Vec2::ZERO);
    }

    #[test]
    fn rebind_sets_new_key_and_keeps_pad() {
        let mut map = InputMap::default();
        let result = map.rebind(Action::Jump, Binding::Key(KeyCode::KeyJ));
        assert_eq!(result, RebindResult::Set);
        assert_eq!(map.get(Action::Jump).keyboard, Some(Binding::Key(KeyCode::KeyJ)));
        assert_eq!(map.get(Action::Jump).gamepad, Some(Binding::Pad(GamepadButton::South)));
    }

    #[test]
    fn rebind_to_a_used_key_swaps() {
        let mut map = InputMap::default();
        // Jump is Space, Sprint is Left Shift. Put Space on Sprint.
        let result = map.rebind(Action::Sprint, Binding::Key(KeyCode::Space));
        assert_eq!(result, RebindResult::Swapped(Action::Jump));
        assert_eq!(map.get(Action::Sprint).keyboard, Some(Binding::Key(KeyCode::Space)));
        assert_eq!(map.get(Action::Jump).keyboard, Some(Binding::Key(KeyCode::ShiftLeft)));
        assert!(map.conflicts().is_empty());
    }

    #[test]
    fn menu_actions_are_fixed() {
        let mut map = InputMap::default();
        let before = map.clone();
        assert_eq!(
            map.rebind(Action::MenuConfirm, Binding::Key(KeyCode::KeyJ)),
            RebindResult::NotRebindable
        );
        assert_eq!(map, before);
    }

    #[test]
    fn map_round_trips_through_json() {
        let mut map = InputMap::default();
        map.rebind(Action::Jump, Binding::Mouse(MouseButton::Right));
        map.rebind(Action::Sprint, Binding::Pad(GamepadButton::RightThumb));
        let text = serde_json::to_string(&map).unwrap();
        let back: InputMap = serde_json::from_str(&text).unwrap();
        assert_eq!(map, back);
    }

    #[test]
    fn missing_actions_are_filled_from_defaults() {
        let mut map = InputMap { bindings: BTreeMap::new() };
        map.fill_missing();
        assert_eq!(map, InputMap::default());
    }

    #[test]
    fn dead_zone_rescales() {
        assert_eq!(apply_dead_zone(0.1), 0.0);
        assert_eq!(apply_dead_zone(-0.1), 0.0);
        assert!((apply_dead_zone(1.0) - 1.0).abs() < 1e-6);
        assert!((apply_dead_zone(-1.0) + 1.0).abs() < 1e-6);
        assert!(apply_dead_zone(0.5) > 0.0 && apply_dead_zone(0.5) < 0.5);
    }

    #[test]
    fn labels_are_readable() {
        assert_eq!(Binding::Key(KeyCode::KeyW).label(), "W");
        assert_eq!(Binding::Key(KeyCode::Space).label(), "Space");
        assert_eq!(Binding::Mouse(MouseButton::Left).label(), "Mouse Left");
        assert_eq!(InputMap::default().label(Action::Jump), "Space / Pad South");
    }
}
