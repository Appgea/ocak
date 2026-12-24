//! General UI benchmark that stress tests layouting, text, interaction and rendering

use argh::FromArgs;
#[cfg(all(feature = "bevy_picking", feature = "bevy_ui_widgets"))]
use bevy::{color::palettes::css::ORANGE_RED, picking::hover::Hovered, ui_widgets::Button};
use bevy::{
    asset::RenderAssetUsages,
    diagnostic::{FrameTimeDiagnosticsPlugin, LogDiagnosticsPlugin},
    prelude::*,
    render::{
        render_resource::{Extent3d, TextureDimension, TextureFormat},
        Render, RenderApp, RenderSystems,
    },
    text::TextColor,
    ui_render::{clear_batches, icon_atlas::UiIconAtlasPlugin, UiBatch},
    window::{PresentMode, WindowResolution},
    winit::WinitSettings,
};

#[path = "offscreen_bench.rs"]
mod offscreen_bench;

const FONT_SIZE: FontSize = FontSize::Px(7.0);

#[derive(FromArgs, Resource)]
/// `many_buttons` general UI benchmark that stress tests layouting, text, interaction and rendering
struct Args {
    /// whether to add labels to each button
    #[argh(switch)]
    text: bool,

    /// whether to add borders to each button
    #[argh(switch)]
    no_borders: bool,

    /// whether to perform a full relayout each frame
    #[argh(switch)]
    relayout: bool,

    /// whether to recompute all text each frame (if text enabled)
    #[argh(switch)]
    recompute_text: bool,

    /// how many buttons per row and column of the grid.
    #[argh(option, default = "110")]
    buttons: usize,

    /// change the button icon every nth button, if `0` no icons are added.
    #[argh(option, default = "4")]
    image_freq: usize,

    /// how many different icons the buttons show. `0` alternates between two large images.
    #[argh(option, default = "0")]
    icons: u32,

    /// draw the icons from one shared texture
    #[argh(switch)]
    icon_atlas: bool,

    /// use the grid layout model
    #[argh(switch)]
    grid: bool,

    /// at the start of each frame despawn any existing UI nodes and spawn a new UI tree
    #[argh(switch)]
    respawn: bool,

    /// set the root node to display none, removing all nodes from the layout.
    #[argh(switch)]
    display_none: bool,

    /// spawn the layout without a camera
    #[argh(switch)]
    no_camera: bool,

    /// a layout with a separate camera for each button
    #[argh(switch)]
    many_cameras: bool,

    /// set overflow clip for each button
    #[argh(switch)]
    overflow_clip: bool,

    /// measure a fixed offscreen view and exit
    #[argh(switch)]
    bench: bool,

    /// write the measured offscreen view to this directory
    #[argh(option)]
    shoot: Option<std::path::PathBuf>,
}

/// This example shows what happens when there is a lot of buttons on screen.
fn main() {
    // `from_env` panics on the web
    #[cfg(not(target_arch = "wasm32"))]
    let args: Args = argh::from_env();
    #[cfg(target_arch = "wasm32")]
    let args = Args::from_args(&[], &[]).unwrap();

    offscreen_bench::limit_threads();
    let mut app = App::new();

    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                present_mode: PresentMode::AutoNoVsync,
                resolution: WindowResolution::new(1920, 1080).with_scale_factor_override(1.0),
                ..default()
            }),
            ..default()
        }),
        FrameTimeDiagnosticsPlugin::default(),
        LogDiagnosticsPlugin::default(),
    ))
    .insert_resource(WinitSettings::continuous())
    .add_systems(Startup, || warn!(include_str!("warning_string.txt")))
    .add_systems(Update, set_text_colors_changed);

    // Hover needs picking. The `ocak` feature alone leaves it out, and the menu still draws.
    #[cfg(all(feature = "bevy_picking", feature = "bevy_ui_widgets"))]
    app.add_systems(Update, button_system);

    if !args.no_camera {
        app.add_systems(Startup, |mut commands: Commands| {
            commands.spawn(Camera2d);
        });
    }

    if args.many_cameras {
        app.add_systems(Startup, setup_many_cameras);
    } else if args.grid {
        app.add_systems(Startup, setup_grid);
    } else {
        app.add_systems(Startup, setup_flex);
    }

    if args.relayout {
        app.add_systems(Update, |mut nodes: Query<&mut Node>| {
            nodes.iter_mut().for_each(|mut node| node.set_changed());
        });
    }

    if args.recompute_text {
        app.add_systems(Update, |mut text_query: Query<&mut Text>| {
            text_query
                .iter_mut()
                .for_each(|mut text| text.set_changed());
        });
    }

    if args.icon_atlas {
        app.add_plugins(UiIconAtlasPlugin::default());
    }

    if args.bench || args.shoot.is_some() {
        offscreen_bench::install(&mut app, args.shoot.clone());
        app.add_systems(PostStartup, draw_ui_offscreen);
        app.sub_app_mut(RenderApp).add_systems(
            Render,
            print_ui_draw_calls
                .in_set(RenderSystems::Cleanup)
                .before(clear_batches),
        );
        if args.image_freq > 0 {
            app.insert_resource(offscreen_bench::WaitForScene)
                .add_systems(
                    Update,
                    start_bench_when_icons_are_loaded
                        .run_if(resource_exists::<offscreen_bench::WaitForScene>),
                );
        }
    }

    if args.respawn {
        if args.grid {
            app.add_systems(Update, (despawn_ui, setup_grid).chain());
        } else {
            app.add_systems(Update, (despawn_ui, setup_flex).chain());
        }
    }

    app.insert_resource(args).run();
}

fn start_bench_when_icons_are_loaded(
    mut commands: Commands,
    icons: Query<&ImageNode>,
    asset_server: Res<AssetServer>,
) {
    if icons
        .iter()
        .all(|icon| asset_server.is_loaded_with_dependencies(&icon.image))
    {
        commands.remove_resource::<offscreen_bench::WaitForScene>();
    }
}

/// Every batch is one draw call.
fn print_ui_draw_calls(batches: Query<&UiBatch>, mut last: Local<usize>) {
    let count = batches.iter().count();
    if count != *last {
        println!("ui draw calls: {count}");
        *last = count;
    }
}

fn set_text_colors_changed(mut colors: Query<&mut TextColor>) {
    for mut text_color in colors.iter_mut() {
        text_color.set_changed();
    }
}

#[derive(Component)]
#[cfg_attr(
    not(all(feature = "bevy_picking", feature = "bevy_ui_widgets")),
    expect(dead_code, reason = "Only the hover system reads the colour")
)]
struct IdleColor(Color);

#[cfg(all(feature = "bevy_picking", feature = "bevy_ui_widgets"))]
fn button_system(
    mut hovered_query: Query<(&Hovered, &mut BackgroundColor, &IdleColor), Changed<Hovered>>,
) {
    for (hovered, mut color, &IdleColor(idle_color)) in hovered_query.iter_mut() {
        *color = if hovered.get() {
            ORANGE_RED.into()
        } else {
            idle_color.into()
        };
    }
}

/// The images that the buttons take in turn, none if they show no image.
fn button_images(args: &Args, asset_server: &AssetServer) -> Option<Vec<Handle<Image>>> {
    if args.image_freq == 0 {
        None
    } else if args.icons > 0 {
        Some(
            (0..args.icons)
                .map(|index| asset_server.add(icon(index, args.icons)))
                .collect(),
        )
    } else {
        Some(vec![
            asset_server.load("branding/icon.png"),
            asset_server.load("textures/Game Icons/wrench.png"),
        ])
    }
}

/// A 64x64 disc with its own color and size.
fn icon(index: u32, count: u32) -> Image {
    const SIZE: u32 = 64;
    let color = Color::hsl(index as f32 / count as f32 * 360.0, 0.8, 0.4).to_srgba();
    let radius = 14.0 + (index % 17) as f32;
    let mut data = Vec::with_capacity((SIZE * SIZE * 4) as usize);
    for y in 0..SIZE {
        for x in 0..SIZE {
            let distance = (UVec2::new(x, y).as_vec2() + 0.5 - SIZE as f32 / 2.0).length();
            let alpha = (radius - distance).clamp(0.0, 1.0);
            data.extend(color.with_alpha(alpha).to_u8_array());
        }
    }
    Image::new(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

/// Which of `count` images a button shows.
fn image_index(args: &Args, column: usize, row: usize, count: usize) -> usize {
    let button = if args.icons > 0 {
        // Count along the rows, or a small grid would never reach the last icon.
        column * args.buttons + row
    } else {
        column + row
    };
    (button / args.image_freq) % count
}

fn setup_flex(mut commands: Commands, asset_server: Res<AssetServer>, args: Res<Args>) {
    let images = button_images(&args, &asset_server);

    let buttons_f = args.buttons as f32;
    let border = if args.no_borders {
        UiRect::ZERO
    } else {
        UiRect::all(vmin(0.05 * 90. / buttons_f))
    };

    let as_rainbow = |i: usize| Color::hsl((i as f32 / buttons_f) * 360.0, 0.9, 0.8);
    commands
        .spawn(Node {
            display: if args.display_none {
                Display::None
            } else {
                Display::Flex
            },
            flex_direction: FlexDirection::Column,
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            width: percent(100),
            height: percent(100),
            ..default()
        })
        .with_children(|commands| {
            for column in 0..args.buttons {
                commands.spawn(Node::default()).with_children(|commands| {
                    for row in 0..args.buttons {
                        let color = as_rainbow(row % column.max(1));
                        let border_color = Color::WHITE.with_alpha(0.5).into();
                        spawn_button(
                            commands,
                            color,
                            buttons_f,
                            column,
                            row,
                            args.text,
                            border,
                            border_color,
                            images.as_ref().map(|images| {
                                images[image_index(&args, column, row, images.len())].clone()
                            }),
                            args.overflow_clip,
                        );
                    }
                });
            }
        });
}

fn setup_grid(mut commands: Commands, asset_server: Res<AssetServer>, args: Res<Args>) {
    let images = button_images(&args, &asset_server);

    let buttons_f = args.buttons as f32;
    let border = if args.no_borders {
        UiRect::ZERO
    } else {
        UiRect::all(vmin(0.05 * 90. / buttons_f))
    };

    let as_rainbow = |i: usize| Color::hsl((i as f32 / buttons_f) * 360.0, 0.9, 0.8);
    commands
        .spawn(Node {
            display: if args.display_none {
                Display::None
            } else {
                Display::Grid
            },
            width: percent(100),
            height: percent(100),
            grid_template_columns: RepeatedGridTrack::flex(args.buttons as u16, 1.0),
            grid_template_rows: RepeatedGridTrack::flex(args.buttons as u16, 1.0),
            ..default()
        })
        .with_children(|commands| {
            for column in 0..args.buttons {
                for row in 0..args.buttons {
                    let color = as_rainbow(row % column.max(1));
                    let border_color = Color::WHITE.with_alpha(0.5).into();
                    spawn_button(
                        commands,
                        color,
                        buttons_f,
                        column,
                        row,
                        args.text,
                        border,
                        border_color,
                        images.as_ref().map(|images| {
                            images[image_index(&args, column, row, images.len())].clone()
                        }),
                        args.overflow_clip,
                    );
                }
            }
        });
}

fn spawn_button(
    commands: &mut ChildSpawnerCommands,
    background_color: Color,
    buttons: f32,
    column: usize,
    row: usize,
    spawn_text: bool,
    border: UiRect,
    border_color: BorderColor,
    image: Option<Handle<Image>>,
    clip: bool,
) {
    let width = vw(90.0 / buttons);
    let height = vh(90.0 / buttons);
    let margin = UiRect::axes(width * 0.05, height * 0.05);
    let mut builder = commands.spawn((
        Node {
            width,
            height,
            margin,
            align_items: AlignItems::Center,
            justify_content: JustifyContent::Center,
            border,
            overflow: if clip {
                Overflow::clip()
            } else {
                Overflow::visible()
            },
            ..default()
        },
        BackgroundColor(background_color),
        border_color,
        IdleColor(background_color),
    ));
    #[cfg(all(feature = "bevy_picking", feature = "bevy_ui_widgets"))]
    builder.insert((Button, Hovered(false)));

    if let Some(image) = image {
        builder.insert(ImageNode::new(image));
    }

    if spawn_text {
        builder.with_children(|parent| {
            // These labels are split to stress test multi-span text
            parent
                .spawn((
                    Text(format!("{column}, ")),
                    TextFont {
                        font_size: FONT_SIZE,
                        ..default()
                    },
                    TextColor(Color::srgb(0.5, 0.2, 0.2)),
                ))
                .with_child((
                    TextSpan(format!("{row}")),
                    TextFont {
                        font_size: FONT_SIZE,
                        ..default()
                    },
                    TextColor(Color::srgb(0.2, 0.2, 0.5)),
                ));
        });
    }
}

fn despawn_ui(mut commands: Commands, root_node: Single<Entity, (With<Node>, Without<ChildOf>)>) {
    commands.entity(*root_node).despawn();
}

fn setup_many_cameras(mut commands: Commands, asset_server: Res<AssetServer>, args: Res<Args>) {
    let images = button_images(&args, &asset_server);

    let buttons_f = args.buttons as f32;
    let border = if args.no_borders {
        UiRect::ZERO
    } else {
        UiRect::all(vmin(0.05 * 90. / buttons_f))
    };

    let as_rainbow = |i: usize| Color::hsl((i as f32 / buttons_f) * 360.0, 0.9, 0.8);
    for column in 0..args.buttons {
        for row in 0..args.buttons {
            let color = as_rainbow(row % column.max(1));
            let border_color = Color::WHITE.with_alpha(0.5).into();
            let camera = commands
                .spawn((
                    Camera2d,
                    Camera {
                        order: (column * args.buttons + row) as isize + 1,
                        clear_color: ClearColorConfig::None,
                        ..Default::default()
                    },
                ))
                .id();
            commands
                .spawn((
                    Node {
                        display: if args.display_none {
                            Display::None
                        } else {
                            Display::Flex
                        },
                        flex_direction: FlexDirection::Column,
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        width: percent(100),
                        height: percent(100),
                        ..default()
                    },
                    UiTargetCamera(camera),
                ))
                .with_children(|commands| {
                    commands
                        .spawn(Node {
                            position_type: PositionType::Absolute,
                            top: vh(column as f32 * 100. / buttons_f),
                            left: vw(row as f32 * 100. / buttons_f),
                            ..Default::default()
                        })
                        .with_children(|commands| {
                            spawn_button(
                                commands,
                                color,
                                buttons_f,
                                column,
                                row,
                                args.text,
                                border,
                                border_color,
                                images.as_ref().map(|images| {
                                    images[image_index(&args, column, row, images.len())].clone()
                                }),
                                args.overflow_clip,
                            );
                        });
                });
        }
    }
}

/// The bench camera draws to an image, and only a camera on the primary window gets the UI by itself.
fn draw_ui_offscreen(mut commands: Commands, camera: Single<Entity, With<Camera>>) {
    commands.entity(*camera).insert(IsDefaultUiCamera);
}
