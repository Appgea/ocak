//! Drawing and driving the menus, the HUD and the splash screen.
//!
//! The menu is rebuilt from [`MenuModel`] whenever it changes. Rows can be chosen with keys, a
//! gamepad or the mouse. There is no dependence on the picking crate: the mouse test uses the
//! laid out size of each row.

use bevy::prelude::*;
use bevy::ui::{ComputedNode, UiGlobalTransform};
use bevy::window::PrimaryWindow;

use crate::actions::{Action, ActionState, RebindResult};
use crate::controller::{CharacterState, PlayerControlled};
use crate::input::just_pressed_binding;
use crate::menu::{BackResult, ItemKind, MenuCommand, MenuModel, MenuPage};
use crate::settings::Settings;
use crate::state::{BootGate, GameEvent, GameState};

/// Colours used by the kit's UI. Change them in one place.
pub mod theme {
    use bevy::prelude::Color;
    /// Dark panel behind rows.
    pub const PANEL: Color = Color::srgba(0.06, 0.05, 0.045, 0.9);
    /// Selected row.
    pub const SELECTED: Color = Color::srgb(0.93, 0.58, 0.18);
    /// Normal text.
    pub const TEXT: Color = Color::srgb(0.94, 0.91, 0.86);
    /// Quiet text.
    pub const DIM: Color = Color::srgb(0.84, 0.8, 0.72);
    /// Dark text on the selected row.
    pub const ON_SELECTED: Color = Color::srgb(0.1, 0.07, 0.03);
}

/// The open menu, if any, and whether the UI must be redrawn.
#[derive(Resource, Default)]
pub struct MenuView {
    /// The model on screen. `None` while playing.
    pub model: Option<MenuModel>,
    /// Redraw next frame.
    pub dirty: bool,
}

/// A short message at the top of the screen, such as "Game saved".
#[derive(Resource, Default)]
pub struct Toast {
    /// The text.
    pub text: String,
    /// Seconds left to show it.
    pub remaining: f32,
}

impl Toast {
    /// Show `text` for two seconds.
    pub fn show(&mut self, text: impl Into<String>) {
        self.text = text.into();
        self.remaining = 2.0;
    }
}

/// Root node of the open menu.
#[derive(Component)]
pub struct MenuRoot;

/// One selectable row. The number is its index in the page.
#[derive(Component)]
pub struct MenuRow(pub usize);

/// Root node of the HUD.
#[derive(Component)]
pub struct HudRoot;

/// Which line of the HUD a text node shows.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum HudLine {
    /// Speed and grounded.
    Motion,
    /// Play time and jumps.
    Stats,
    /// The toast message.
    Toast,
}

/// Root node of the splash screen.
#[derive(Component)]
pub struct SplashRoot;

/// The progress bar fill on the splash.
#[derive(Component)]
pub struct SplashBar;

fn label(text: impl Into<String>, size: f32, color: Color) -> impl Bundle {
    (
        Text::new(text.into()),
        TextFont { font_size: FontSize::Px(size), ..default() },
        TextColor(color),
    )
}

/// Spawn the HUD and the splash. Runs once.
pub fn spawn_static_ui(mut commands: Commands, config: Res<crate::OcakGameConfig>) {
    commands
        .spawn((
            HudRoot,
            Visibility::Hidden,
            GlobalZIndex(10),
            Node {
                position_type: PositionType::Absolute,
                width: percent(100),
                height: percent(100),
                padding: UiRect::all(px(18)),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::SpaceBetween,
                ..default()
            },
        ))
        .with_children(|root| {
            root.spawn(Node { flex_direction: FlexDirection::Column, row_gap: px(4), ..default() })
                .with_children(|top| {
                    top.spawn((HudLine::Motion, label("", 20.0, theme::TEXT)));
                    top.spawn((HudLine::Stats, label("", 16.0, theme::DIM)));
                });
            root.spawn(Node { justify_content: JustifyContent::Center, ..default() })
                .with_children(|bottom| {
                    bottom.spawn(label(config.hint.clone(), 16.0, theme::DIM));
                });
        });
    commands.spawn((
        HudLine::Toast,
        label("", 24.0, theme::SELECTED),
        GlobalZIndex(11),
        Node { position_type: PositionType::Absolute, top: px(18), align_self: AlignSelf::Center, left: percent(42), ..default() },
    ));
    commands
        .spawn((
            SplashRoot,
            GlobalZIndex(200),
            BackgroundColor(Color::srgb(0.03, 0.025, 0.02)),
            Node {
                position_type: PositionType::Absolute,
                width: percent(100),
                height: percent(100),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                row_gap: px(18),
                ..default()
            },
        ))
        .with_children(|root| {
            root.spawn(label(config.title.clone(), 54.0, theme::SELECTED));
            root.spawn(label("Loading", 20.0, theme::DIM));
            root.spawn((
                Node { width: px(320), height: px(6), ..default() },
                BackgroundColor(Color::srgb(0.16, 0.14, 0.12)),
            ))
            .with_children(|bar| {
                bar.spawn((SplashBar, Node { width: percent(0), height: percent(100), ..default() }, BackgroundColor(theme::SELECTED)));
            });
        });
}

/// Fill the splash bar and hide the splash when Boot ends.
pub fn update_splash(
    state: Res<State<GameState>>,
    gate: Res<BootGate>,
    assets: Res<AssetServer>,
    mut bar: Query<&mut Node, With<SplashBar>>,
    mut root: Query<&mut Visibility, With<SplashRoot>>,
) {
    let booting = *state.get() == GameState::Boot;
    for mut v in &mut root {
        *v = if booting { Visibility::Inherited } else { Visibility::Hidden };
    }
    let loaded = gate.waiting.iter().filter(|h| assets.is_loaded_with_dependencies(h.id())).count();
    for mut node in &mut bar {
        node.width = percent(gate.progress(loaded) * 100.0);
    }
}

/// Open the right menu page when the game state changes.
pub fn sync_menu_with_state(
    state: Res<State<GameState>>,
    data: Res<crate::settings::DataDir>,
    mut view: ResMut<MenuView>,
) {
    let has_save = crate::save::SaveData::exists(&data.0, crate::save::SaveSlot::Quick);
    view.model = match state.get() {
        GameState::Menu => Some(MenuModel::new(MenuPage::Main, has_save)),
        GameState::Paused => Some(MenuModel::new(MenuPage::Pause, has_save)),
        _ => None,
    };
    view.dirty = true;
}

/// Keys, gamepad and mouse for the open menu.
pub fn menu_input(
    actions: Res<ActionState>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    pads: Query<&Gamepad>,
    window: Query<&Window, With<PrimaryWindow>>,
    rows: Query<(&MenuRow, &ComputedNode, &UiGlobalTransform)>,
    state: Res<State<GameState>>,
    mut settings: ResMut<Settings>,
    mut view: ResMut<MenuView>,
    mut commands_out: MessageWriter<MenuCommand>,
    mut events: MessageWriter<GameEvent>,
    mut toast: ResMut<Toast>,
    mut last_cursor: Local<Option<Vec2>>,
) {
    let view = &mut *view;
    let Some(model) = view.model.as_mut() else { return };
    let mut changed = false;
    let mut settings_changed = false;

    // Waiting for a key on the controls page.
    if model.capturing.is_some() {
        if keys.just_pressed(KeyCode::Escape) {
            model.back();
            view.dirty = true;
            return;
        }
        let pads: Vec<&Gamepad> = pads.iter().collect();
        if let Some(binding) = just_pressed_binding(&keys, &mouse, &pads) {
            let settings = &mut *settings;
            if let Some(result) = model.capture(binding, &mut settings.bindings) {
                if let RebindResult::Swapped(other) = result {
                    toast.show(format!("Swapped with {}", other.label()));
                }
            }
            view.dirty = true;
        }
        return;
    }

    if actions.just_pressed(Action::MenuUp) {
        model.navigate(-1, &settings);
        changed = true;
    }
    if actions.just_pressed(Action::MenuDown) {
        model.navigate(1, &settings);
        changed = true;
    }
    if actions.just_pressed(Action::MenuLeft) {
        settings_changed |= model.adjust(-1, settings.bypass_change_detection());
        changed = true;
    }
    if actions.just_pressed(Action::MenuRight) {
        settings_changed |= model.adjust(1, settings.bypass_change_detection());
        changed = true;
    }

    // Mouse: hover selects, left click chooses, right click turns a value down.
    let mut click = None;
    if let Ok(window) = window.single() {
        if let Some(cursor) = window.physical_cursor_position() {
            let moved = *last_cursor != Some(cursor);
            *last_cursor = Some(cursor);
            let hovered = rows
                .iter()
                .find(|(_, node, transform)| node.contains_point(**transform, cursor))
                .map(|(row, _, _)| row.0);
            if let Some(index) = hovered {
                if moved && model.selected != index {
                    model.selected = index;
                    changed = true;
                }
                if mouse.just_pressed(MouseButton::Left) && model.selected == index {
                    click = Some(1);
                } else if mouse.just_pressed(MouseButton::Right) && model.selected == index {
                    click = Some(-1);
                }
            }
        }
    }

    let confirm = actions.just_pressed(Action::MenuConfirm) || click == Some(1);
    if confirm {
        let (command, changed_settings) = model.confirm(settings.bypass_change_detection());
        settings_changed |= changed_settings;
        changed = true;
        if let Some(command) = command {
            commands_out.write(command);
        }
    } else if click == Some(-1) {
        settings_changed |= model.adjust(-1, settings.bypass_change_detection());
        changed = true;
    }

    let pause_pressed = actions.just_pressed(Action::Pause);
    if actions.just_pressed(Action::MenuBack) || pause_pressed {
        let at_root = model.trail.is_empty();
        match model.back() {
            BackResult::AtRoot if *state.get() == GameState::Paused => {
                events.write(GameEvent::Resume);
            }
            _ => {}
        }
        // The pause key on the root page of the pause menu resumes.
        if pause_pressed && at_root && *state.get() == GameState::Paused {
            events.write(GameEvent::Resume);
        }
        changed = true;
    }

    // Merely opening a page or starting a game must not schedule a settings write.
    if settings_changed {
        settings.set_changed();
    }
    if changed || settings_changed {
        view.dirty = true;
    }
}

/// Redraw the menu when it changed.
pub fn render_menu(
    mut commands: Commands,
    mut view: ResMut<MenuView>,
    settings: Res<Settings>,
    config: Res<crate::OcakGameConfig>,
    old: Query<Entity, With<MenuRoot>>,
) {
    if !view.dirty && !settings.is_changed() {
        return;
    }
    view.dirty = false;
    for entity in &old {
        commands.entity(entity).despawn();
    }
    let Some(model) = view.model.as_ref() else { return };
    let (title, backdrop) = match model.page {
        MenuPage::Main => (config.title.clone(), 0.25),
        MenuPage::Pause => ("Paused".to_string(), 0.55),
        MenuPage::Settings => ("Settings".to_string(), 0.65),
        MenuPage::Controls => ("Controls".to_string(), 0.65),
    };
    let items = model.items(&settings);
    commands
        .spawn((
            MenuRoot,
            GlobalZIndex(100),
            BackgroundColor(Color::srgba(0.0, 0.0, 0.0, backdrop)),
            Node {
                position_type: PositionType::Absolute,
                width: percent(100),
                height: percent(100),
                flex_direction: FlexDirection::Column,
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                row_gap: px(22),
                ..default()
            },
        ))
        .with_children(|root| {
            root.spawn(label(title, 46.0, theme::SELECTED));
            root.spawn((
                BackgroundColor(theme::PANEL),
                Node {
                    width: px(560),
                    flex_direction: FlexDirection::Column,
                    padding: UiRect::all(px(12)),
                    row_gap: px(4),
                    ..default()
                },
            ))
            .with_children(|panel| {
                for (index, item) in items.iter().enumerate() {
                    let selected = index == model.selected;
                    let (bg, fg) = if selected {
                        (theme::SELECTED, theme::ON_SELECTED)
                    } else {
                        (Color::NONE, theme::TEXT)
                    };
                    let arrows = matches!(item.kind, ItemKind::Slider(_) | ItemKind::Quality | ItemKind::InvertY) && selected;
                    panel
                        .spawn((
                            MenuRow(index),
                            BackgroundColor(bg),
                            Node {
                                width: percent(100),
                                height: px(42),
                                padding: UiRect::horizontal(px(16)),
                                justify_content: JustifyContent::SpaceBetween,
                                align_items: AlignItems::Center,
                                ..default()
                            },
                        ))
                        .with_children(|row| {
                            row.spawn(label(item.label.clone(), 22.0, fg));
                            if let Some(value) = &item.value {
                                let text = if arrows { format!("< {value} >") } else { value.clone() };
                                row.spawn(label(text, 22.0, if selected { fg } else { theme::DIM }));
                            }
                        });
                }
            });
            let hint = if model.capturing.is_some() {
                "Press the new key or button. Esc cancels."
            } else {
                "Up Down choose   Left Right change   Enter select   Esc back"
            };
            root.spawn(label(hint, 16.0, theme::DIM));
        });
}

/// Keep the HUD text current and show it only in game and pause.
pub fn update_hud(
    time: Res<Time>,
    state: Res<State<GameState>>,
    stats: Res<crate::PlayStats>,
    mut toast: ResMut<Toast>,
    player: Query<&CharacterState, With<PlayerControlled>>,
    rigs: Query<&crate::camera::OrbitCamera>,
    mut root: Query<&mut Visibility, With<HudRoot>>,
    mut lines: Query<(&HudLine, &mut Text)>,
) {
    let show = *state.get() == GameState::Playing;
    for mut v in &mut root {
        *v = if show { Visibility::Inherited } else { Visibility::Hidden };
    }
    if toast.remaining > 0.0 {
        toast.remaining -= time.delta_secs();
    }
    let Some(player) = player.iter().next() else { return };
    for (line, mut text) in &mut lines {
        let new = match line {
            HudLine::Motion => format!(
                "{:.1} m/s  {}",
                player.horizontal_speed(),
                if player.grounded { "on ground" } else { "in air" }
            ),
            HudLine::Stats => {
                let t = stats.0.play_time as u32;
                let camera = match rigs.iter().next() {
                    Some(rig) if rig.current_distance < rig.distance - 0.05 => {
                        format!("   camera {:.1} m (pulled in by a wall)", rig.current_distance)
                    }
                    Some(rig) => format!("   camera {:.1} m", rig.current_distance),
                    None => String::new(),
                };
                format!("time {:02}:{:02}   jumps {}{camera}", t / 60, t % 60, stats.0.jumps)
            }
            HudLine::Toast => if toast.remaining > 0.0 { toast.text.clone() } else { String::new() },
        };
        if text.0 != new {
            text.0 = new;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn toast_show_sets_the_text_and_the_two_second_clock() {
        let mut toast = Toast::default();
        toast.show("Game saved");
        assert_eq!(toast.text, "Game saved");
        assert!((toast.remaining - 2.0).abs() < 1e-6, "{}", toast.remaining);
    }

    #[test]
    fn toast_show_replaces_a_counting_down_message_and_resets_its_clock() {
        let mut toast = Toast::default();
        toast.show("Saved");
        // The old message is nearly gone when a new one arrives.
        toast.remaining = 0.3;
        toast.show("Screenshot taken");
        assert_eq!(toast.text, "Screenshot taken");
        assert!((toast.remaining - 2.0).abs() < 1e-6, "{}", toast.remaining);
    }
}
