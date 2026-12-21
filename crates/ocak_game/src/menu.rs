//! Menu logic with no drawing: pages, items, selection, sliders and key capture.
//!
//! The UI module draws a [`MenuModel`]. Because the logic is plain data, every page is tested
//! without a window.

use crate::actions::{Action, Binding, InputMap, RebindResult};
use crate::settings::Settings;

/// A page of the menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuPage {
    /// The title menu.
    Main,
    /// The pause menu.
    Pause,
    /// Volume, graphics and look settings.
    Settings,
    /// Key binding list.
    Controls,
}

/// Something the menu asks the game to do.
#[derive(bevy::prelude::Message, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MenuCommand {
    /// Start a new game from the main menu.
    NewGame,
    /// Start and load the quick save.
    Continue,
    /// Close the pause menu.
    Resume,
    /// Write the quick save.
    SaveGame,
    /// Read the quick save.
    LoadGame,
    /// Go to the main menu.
    QuitToMenu,
    /// Close the program.
    QuitApp,
}

/// Which slider an item moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slider {
    /// All sound.
    Master,
    /// Music bus.
    Music,
    /// Sound effects bus.
    Sfx,
    /// Look speed.
    MouseSensitivity,
}

/// What an item does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemKind {
    /// Runs a command when chosen.
    Button(MenuCommand),
    /// Opens another page.
    Page(MenuPage),
    /// Left and right change a number.
    Slider(Slider),
    /// Cycles the graphics preset.
    Quality,
    /// Flips the invert-Y switch.
    InvertY,
    /// Waits for a key press to rebind this action.
    Rebind(Action),
    /// Puts every binding back to its default.
    ResetBindings,
    /// Goes back one page.
    Back,
}

/// One row of a menu.
#[derive(Clone, Debug, PartialEq)]
pub struct MenuItem {
    /// Left text.
    pub label: String,
    /// Right text, such as a percentage or a key name.
    pub value: Option<String>,
    /// What it does.
    pub kind: ItemKind,
}

fn item(label: &str, kind: ItemKind) -> MenuItem {
    MenuItem { label: label.to_string(), value: None, kind }
}

fn percent(v: f32) -> String {
    format!("{}%", (v * 100.0).round() as i32)
}

/// Step size for a slider: ten steps from empty to full.
const SLIDER_STEP: f32 = 0.1;

/// State of the open menu.
#[derive(Clone, Debug, PartialEq)]
pub struct MenuModel {
    /// The page on screen.
    pub page: MenuPage,
    /// Selected row.
    pub selected: usize,
    /// Pages to go back through.
    pub trail: Vec<(MenuPage, usize)>,
    /// If set, the next key press rebinds this action.
    pub capturing: Option<Action>,
    /// Is there a quick save to continue from.
    pub has_save: bool,
}

/// What `back` did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackResult {
    /// Went to the page before.
    Popped,
    /// Was already at the root. The caller decides (resume on the pause menu, nothing on main).
    AtRoot,
    /// Cancelled a pending key capture.
    CancelledCapture,
}

impl MenuModel {
    /// A menu opened at its root page.
    pub fn new(root: MenuPage, has_save: bool) -> Self {
        Self { page: root, selected: 0, trail: Vec::new(), capturing: None, has_save }
    }

    /// The rows of the current page for these settings.
    pub fn items(&self, settings: &Settings) -> Vec<MenuItem> {
        match self.page {
            MenuPage::Main => {
                let mut v = vec![item("New game", ItemKind::Button(MenuCommand::NewGame))];
                if self.has_save {
                    v.insert(0, item("Continue", ItemKind::Button(MenuCommand::Continue)));
                }
                v.push(item("Settings", ItemKind::Page(MenuPage::Settings)));
                v.push(item("Quit", ItemKind::Button(MenuCommand::QuitApp)));
                v
            }
            MenuPage::Pause => vec![
                item("Resume", ItemKind::Button(MenuCommand::Resume)),
                item("Save game", ItemKind::Button(MenuCommand::SaveGame)),
                item("Load game", ItemKind::Button(MenuCommand::LoadGame)),
                item("Settings", ItemKind::Page(MenuPage::Settings)),
                item("Main menu", ItemKind::Button(MenuCommand::QuitToMenu)),
            ],
            MenuPage::Settings => vec![
                MenuItem { value: Some(percent(settings.master)), ..item("Master volume", ItemKind::Slider(Slider::Master)) },
                MenuItem { value: Some(percent(settings.music)), ..item("Music volume", ItemKind::Slider(Slider::Music)) },
                MenuItem { value: Some(percent(settings.sfx)), ..item("Effects volume", ItemKind::Slider(Slider::Sfx)) },
                MenuItem { value: Some(settings.quality.label().to_string()), ..item("Graphics quality", ItemKind::Quality) },
                MenuItem {
                    value: Some(format!("{:.1}x", settings.mouse_sensitivity)),
                    ..item("Mouse sensitivity", ItemKind::Slider(Slider::MouseSensitivity))
                },
                MenuItem {
                    value: Some(if settings.invert_y { "On" } else { "Off" }.to_string()),
                    ..item("Invert look Y", ItemKind::InvertY)
                },
                item("Controls", ItemKind::Page(MenuPage::Controls)),
                item("Back", ItemKind::Back),
            ],
            MenuPage::Controls => {
                let mut v: Vec<MenuItem> = Action::REBINDABLE
                    .iter()
                    .map(|a| MenuItem {
                        label: a.label().to_string(),
                        value: Some(if self.capturing == Some(*a) {
                            "Press a key...".to_string()
                        } else {
                            settings.bindings.label(*a)
                        }),
                        kind: ItemKind::Rebind(*a),
                    })
                    .collect();
                v.push(item("Reset to defaults", ItemKind::ResetBindings));
                v.push(item("Back", ItemKind::Back));
                v
            }
        }
    }

    /// Move the selection by `delta`, wrapping.
    pub fn navigate(&mut self, delta: i32, settings: &Settings) {
        if self.capturing.is_some() {
            return;
        }
        let count = self.items(settings).len() as i32;
        if count > 0 {
            self.selected = (self.selected as i32 + delta).rem_euclid(count) as usize;
        }
    }

    /// Left or right on the selected row. Returns true if a setting changed.
    pub fn adjust(&mut self, direction: i32, settings: &mut Settings) -> bool {
        if self.capturing.is_some() {
            return false;
        }
        let items = self.items(settings);
        let Some(row) = items.get(self.selected) else { return false };
        let step = direction.signum() as f32 * SLIDER_STEP;
        match row.kind {
            ItemKind::Slider(Slider::Master) => settings.master = (settings.master + step).clamp(0.0, 1.0),
            ItemKind::Slider(Slider::Music) => settings.music = (settings.music + step).clamp(0.0, 1.0),
            ItemKind::Slider(Slider::Sfx) => settings.sfx = (settings.sfx + step).clamp(0.0, 1.0),
            ItemKind::Slider(Slider::MouseSensitivity) => {
                settings.mouse_sensitivity = (settings.mouse_sensitivity + step * 2.0).clamp(0.1, 4.0)
            }
            ItemKind::Quality => settings.quality = settings.quality.cycle(direction.signum()),
            ItemKind::InvertY => settings.invert_y = !settings.invert_y,
            _ => return false,
        }
        // Round away float drift so sliders land on tidy values.
        settings.master = (settings.master * 100.0).round() / 100.0;
        settings.music = (settings.music * 100.0).round() / 100.0;
        settings.sfx = (settings.sfx * 100.0).round() / 100.0;
        settings.mouse_sensitivity = (settings.mouse_sensitivity * 100.0).round() / 100.0;
        true
    }

    /// Choose the selected row. Returns a command for the game to run, if the row is one.
    /// Returns `(command, settings_changed)`.
    pub fn confirm(&mut self, settings: &mut Settings) -> (Option<MenuCommand>, bool) {
        if self.capturing.is_some() {
            return (None, false);
        }
        let items = self.items(settings);
        let Some(row) = items.get(self.selected).cloned() else { return (None, false) };
        match row.kind {
            ItemKind::Button(command) => (Some(command), false),
            ItemKind::Page(page) => {
                self.trail.push((self.page, self.selected));
                self.page = page;
                self.selected = 0;
                (None, false)
            }
            ItemKind::Back => {
                self.back();
                (None, false)
            }
            ItemKind::Rebind(action) => {
                self.capturing = Some(action);
                (None, false)
            }
            ItemKind::ResetBindings => {
                settings.bindings.reset();
                (None, true)
            }
            ItemKind::Quality | ItemKind::InvertY | ItemKind::Slider(_) => (None, self.adjust(1, settings)),
        }
    }

    /// Go back one page, or cancel a key capture.
    pub fn back(&mut self) -> BackResult {
        if self.capturing.take().is_some() {
            return BackResult::CancelledCapture;
        }
        match self.trail.pop() {
            Some((page, selected)) => {
                self.page = page;
                self.selected = selected;
                BackResult::Popped
            }
            None => BackResult::AtRoot,
        }
    }

    /// A key, mouse or gamepad input arrived while capturing. Rebinds and ends the capture.
    /// Returns what the rebind did, or `None` if nothing was waiting.
    pub fn capture(&mut self, binding: Binding, map: &mut InputMap) -> Option<RebindResult> {
        let action = self.capturing.take()?;
        Some(map.rebind(action, binding))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::prelude::{KeyCode, MouseButton};

    fn labels(m: &MenuModel, s: &Settings) -> Vec<String> {
        m.items(s).into_iter().map(|i| i.label).collect()
    }

    #[test]
    fn main_menu_offers_continue_only_with_a_save() {
        let s = Settings::default();
        assert_eq!(labels(&MenuModel::new(MenuPage::Main, false), &s), ["New game", "Settings", "Quit"]);
        assert_eq!(labels(&MenuModel::new(MenuPage::Main, true), &s), ["Continue", "New game", "Settings", "Quit"]);
    }

    #[test]
    fn selection_wraps() {
        let s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Pause, false);
        m.navigate(-1, &s);
        assert_eq!(m.selected, 4);
        m.navigate(1, &s);
        assert_eq!(m.selected, 0);
    }

    #[test]
    fn buttons_return_commands() {
        let mut s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Pause, false);
        assert_eq!(m.confirm(&mut s).0, Some(MenuCommand::Resume));
        m.navigate(1, &s);
        assert_eq!(m.confirm(&mut s).0, Some(MenuCommand::SaveGame));
    }

    #[test]
    fn pages_push_and_pop_with_selection_restored() {
        let mut s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Pause, false);
        m.selected = 3;
        m.confirm(&mut s);
        assert_eq!(m.page, MenuPage::Settings);
        assert_eq!(m.selected, 0);
        assert_eq!(m.back(), BackResult::Popped);
        assert_eq!((m.page, m.selected), (MenuPage::Pause, 3));
        assert_eq!(m.back(), BackResult::AtRoot);
    }

    #[test]
    fn sliders_step_and_clamp() {
        let mut s = Settings { master: 0.95, ..Default::default() };
        let mut m = MenuModel::new(MenuPage::Settings, false);
        assert!(m.adjust(1, &mut s));
        assert_eq!(s.master, 1.0);
        for _ in 0..20 {
            m.adjust(-1, &mut s);
        }
        assert_eq!(s.master, 0.0);
        let shown = m.items(&s)[0].value.clone().unwrap();
        assert_eq!(shown, "0%");
    }

    #[test]
    fn slider_steps_land_on_tidy_values() {
        let mut s = Settings { master: 0.0, ..Default::default() };
        let mut m = MenuModel::new(MenuPage::Settings, false);
        for _ in 0..7 {
            m.adjust(1, &mut s);
        }
        assert_eq!(s.master, 0.7);
    }

    #[test]
    fn quality_and_invert_rows_change_settings() {
        let mut s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Settings, false);
        m.selected = 3;
        let before = s.quality;
        m.adjust(1, &mut s);
        assert_ne!(s.quality, before);
        m.adjust(-1, &mut s);
        assert_eq!(s.quality, before);
        m.selected = 5;
        let (_, changed) = m.confirm(&mut s);
        assert!(changed && s.invert_y);
    }

    #[test]
    fn adjust_on_a_button_does_nothing() {
        let mut s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Pause, false);
        assert!(!m.adjust(1, &mut s));
        assert_eq!(s, Settings::default());
    }

    #[test]
    fn rebinding_flow_captures_the_next_input() {
        let mut s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Controls, false);
        // Row 4 is Jump.
        m.selected = 4;
        assert_eq!(m.items(&s)[4].kind, ItemKind::Rebind(Action::Jump));
        m.confirm(&mut s);
        assert_eq!(m.capturing, Some(Action::Jump));
        assert_eq!(m.items(&s)[4].value.as_deref(), Some("Press a key..."));
        m.navigate(1, &s);
        assert_eq!(m.selected, 4, "navigation waits during capture");
        let result = m.capture(Binding::Key(KeyCode::KeyJ), &mut s.bindings);
        assert_eq!(result, Some(RebindResult::Set));
        assert_eq!(m.capturing, None);
        assert_eq!(s.bindings.get(Action::Jump).keyboard, Some(Binding::Key(KeyCode::KeyJ)));
        assert!(m.items(&s)[4].value.as_deref().unwrap().starts_with("J"));
    }

    #[test]
    fn capture_can_be_cancelled_and_does_not_change_anything() {
        let mut s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Controls, false);
        m.confirm(&mut s);
        assert!(m.capturing.is_some());
        assert_eq!(m.back(), BackResult::CancelledCapture);
        assert_eq!(m.capture(Binding::Mouse(MouseButton::Left), &mut s.bindings), None);
        assert_eq!(s, Settings::default());
    }

    #[test]
    fn capture_swaps_on_conflict() {
        let mut s = Settings::default();
        let mut m = MenuModel::new(MenuPage::Controls, false);
        m.selected = 5; // Sprint
        m.confirm(&mut s);
        let r = m.capture(Binding::Key(KeyCode::Space), &mut s.bindings);
        assert_eq!(r, Some(RebindResult::Swapped(Action::Jump)));
        assert!(s.bindings.conflicts().is_empty());
    }

    #[test]
    fn reset_bindings_restores_defaults() {
        let mut s = Settings::default();
        s.bindings.rebind(Action::Jump, Binding::Key(KeyCode::KeyJ));
        let mut m = MenuModel::new(MenuPage::Controls, false);
        m.selected = Action::REBINDABLE.len();
        let (_, changed) = m.confirm(&mut s);
        assert!(changed);
        assert_eq!(s.bindings, InputMap::default());
    }

    #[test]
    fn controls_page_lists_every_rebindable_action() {
        let s = Settings::default();
        let m = MenuModel::new(MenuPage::Controls, false);
        let items = m.items(&s);
        assert_eq!(items.len(), Action::REBINDABLE.len() + 2);
        assert_eq!(items[4].value.as_deref(), Some("Space / Pad South"));
    }
}
