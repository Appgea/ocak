//! Believable skin: screen-space subsurface scattering on a scanned head.
//!
//! Two copies of the same head stand side by side. The left one has the blur off, the right one
//! has it on. Everything else is the same: the light, the textures, the dual lobe specular, the
//! light through thin ears.
//!
//! First fetch the head (CC BY 3.0, Lee Perry-Smith, Infinite Realities):
//!
//! ```text
//! python3 ocak/fetch_skin_head.py
//! ```
//!
//! Then:
//!
//! ```text
//! cargo run --release --example ocak_skin --features ocak,png -- --shoot out/
//! cargo run --release --example ocak_skin --features ocak,png -- --bench
//! cargo run --release --example ocak_skin --features ocak,png -- --window
//! ```
//!
//! `--bench` prints `frame time average: X ms` and the GPU time of the blur passes.
//! `--shoot DIR` writes one PNG per view. Both render offscreen and exit on their own.
//! `--window` opens a window. Press Space for the next view.

use bevy::{
    camera::{Exposure, RenderTarget},
    diagnostic::{DiagnosticPath, DiagnosticsStore},
    light::{CascadeShadowConfigBuilder, DirectionalLightShadowMap, TransmittedShadowReceiver},
    mesh::VertexAttributeValues,
    pbr::{SkinExtension, SkinMaterial, SubsurfaceScattering, SubsurfaceScatteringPlugin},
    core_pipeline::tonemapping::Tonemapping,
    prelude::*,
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        render_resource::{PollType, TextureFormat},
        renderer::RenderDevice,
        view::screenshot::{Screenshot, ScreenshotCaptured},
        RenderPlugin,
    },
    window::ExitCondition,
    winit::WinitPlugin,
};
use bevy_image::ImageLoaderSettings;
use std::{path::PathBuf, time::Instant};

const HEAD_DIR: &str = "ocak_skin";
const HEAD_FILE: &str = "ocak_skin/LeePerrySmith.glb";

/// Metres per unit of the scan. The scan is a face with ears, about 15 cm across.
const SCAN_SCALE: f32 = 0.0178;
/// The thickest part, in metres, that the baked thickness can tell apart.
const THICKNESS_RANGE: f32 = 0.05;
/// Distance of each head from the middle, in metres.
const HEAD_OFFSET: f32 = 0.095;

const WIDTH: u32 = 1920;
const HEIGHT: u32 = 1080;

/// One camera and light setup.
struct View {
    name: &'static str,
    /// Where the camera stands: degrees around the heads (0 is in front), degrees up, metres away.
    camera: (f32, f32, f32),
    /// Where the camera looks, as an x offset in metres.
    look_x: f32,
    /// Key light: degrees around, degrees up, lux, color.
    key: (f32, f32, f32, Color),
    /// Back light: degrees around, degrees up, lux, color. 0 lux turns it off.
    rim: (f32, f32, f32, Color),
    /// Ambient light in cd/m2.
    ambient: f32,
    /// Show only the head with the blur on.
    single: bool,
}

fn views() -> Vec<View> {
    let warm = Color::srgb(1.0, 0.92, 0.82);
    let white = Color::srgb(1.0, 0.98, 0.96);
    let cool = Color::srgb(0.85, 0.92, 1.0);
    vec![
        View {
            name: "key",
            camera: (0.0, 4.0, 0.84),
            look_x: 0.0,
            key: (-24.0, 26.0, 6500.0, warm),
            rim: (150.0, 18.0, 0.0, cool),
            ambient: 90.0,
            single: false,
        },
        View {
            name: "rim",
            camera: (62.0, 6.0, 0.84),
            look_x: 0.0,
            key: (-30.0, 30.0, 1200.0, warm),
            rim: (128.0, 12.0, 11000.0, white),
            ambient: 40.0,
            single: false,
        },
        View {
            name: "overcast",
            camera: (14.0, 3.0, 0.84),
            look_x: 0.0,
            key: (-10.0, 70.0, 2400.0, white),
            rim: (180.0, 40.0, 0.0, white),
            ambient: 1400.0,
            single: false,
        },
        View {
            name: "closeup",
            camera: (-18.0, 2.0, 0.46),
            look_x: HEAD_OFFSET,
            key: (-48.0, 20.0, 6500.0, warm),
            rim: (140.0, 15.0, 9000.0, cool),
            ambient: 90.0,
            single: true,
        },
    ]
}

#[derive(Resource)]
struct Offscreen(Handle<Image>);

#[derive(Resource)]
struct SceneReady;

#[derive(Resource)]
struct HeadAssets {
    mesh: Handle<Mesh>,
    color: Handle<Image>,
    normal: Handle<Image>,
    specular: Handle<Image>,
}

#[derive(Component)]
struct MainCamera;
#[derive(Component)]
struct KeyLight;
#[derive(Component)]
struct RimLight;
/// The head with the blur on (true) or off (false).
#[derive(Component)]
struct Head(bool);

#[derive(Resource, Default)]
struct CurrentView(usize);

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let window = args.iter().any(|a| a == "--window");
    let shoot = args
        .iter()
        .position(|a| a == "--shoot")
        .map(|i| PathBuf::from(args.get(i + 1).expect("--shoot needs a directory")));
    if let Some(dir) = &shoot {
        std::fs::create_dir_all(dir).unwrap();
    }
    let asset_root = std::env::var("BEVY_ASSET_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into()))
        });
    if !asset_root.join("assets").join(HEAD_FILE).exists() {
        eprintln!(
            "The head is missing. Run `python3 ocak/fetch_skin_head.py` first.\n\
             Looked in {}",
            asset_root.join("assets").join(HEAD_DIR).display()
        );
        std::process::exit(2);
    }

    let mut app = App::new();
    if window {
        app.add_plugins(DefaultPlugins)
            .init_resource::<CurrentView>()
            .add_systems(Update, window_input);
    } else {
        app.add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: None,
                    exit_condition: ExitCondition::DontExit,
                    ..default()
                })
                .set(RenderPlugin {
                    synchronous_pipeline_compilation: true,
                    ..default()
                })
                .disable::<bevy::render::pipelined_rendering::PipelinedRenderingPlugin>()
                .disable::<WinitPlugin>(),
        );
    }
    app.add_plugins((RenderDiagnosticsPlugin, SubsurfaceScatteringPlugin))
        .add_systems(Startup, load_assets)
        .add_systems(
            Update,
            spawn_scene.run_if(not(resource_exists::<SceneReady>)),
        );

    if window {
        app.run();
        return;
    }

    app.finish();
    app.cleanup();
    let target = app
        .world_mut()
        .resource_mut::<Assets<Image>>()
        .add(Image::new_target_texture(
            WIDTH,
            HEIGHT,
            TextureFormat::Rgba8UnormSrgb,
            None,
        ));
    app.insert_resource(Offscreen(target.clone()));

    // Wait for the head to load and the scene to be built.
    let start = Instant::now();
    while app.world().get_resource::<SceneReady>().is_none() {
        frame(&mut app);
        assert!(
            start.elapsed().as_secs() < 120,
            "the head did not load in 120 s"
        );
    }

    let diagnostics = [
        (
            "GPU frame",
            DiagnosticPath::new("render/gpu_frame/elapsed_gpu"),
        ),
        (
            "SSS horizontal",
            DiagnosticPath::new("render/subsurface_scattering_horizontal/elapsed_gpu"),
        ),
        (
            "SSS vertical",
            DiagnosticPath::new("render/subsurface_scattering_vertical/elapsed_gpu"),
        ),
    ];
    let mut samples: Vec<Vec<f64>> = vec![Vec::new(); diagnostics.len()];
    let mut last_time = vec![None; diagnostics.len()];
    let mut elapsed = 0.0;
    let mut frames = 0;

    for (index, view) in views().iter().enumerate() {
        apply_view(app.world_mut(), index);
        for _ in 0..48 {
            frame(&mut app);
        }
        let begin = Instant::now();
        for _ in 0..48 {
            frame(&mut app);
            frames += 1;
            let store = app.world().resource::<DiagnosticsStore>();
            for (i, (_, path)) in diagnostics.iter().enumerate() {
                if let Some(reading) = store.get(path).and_then(|d| d.measurement())
                    && last_time[i] != Some(reading.time)
                {
                    samples[i].push(reading.value);
                    last_time[i] = Some(reading.time);
                }
            }
        }
        elapsed += begin.elapsed().as_secs_f64();

        if let Some(dir) = &shoot {
            let path = dir.join(format!("{}.png", view.name));
            let (done, captured) = std::sync::mpsc::sync_channel(1);
            app.world_mut()
                .spawn(Screenshot::image(target.clone()))
                .observe(move |event: On<ScreenshotCaptured>| {
                    event
                        .image
                        .clone()
                        .try_into_dynamic()
                        .unwrap()
                        .to_rgb8()
                        .save(&path)
                        .unwrap();
                    done.send(()).unwrap();
                });
            let deadline = Instant::now() + std::time::Duration::from_secs(60);
            while captured.try_recv().is_err() {
                assert!(Instant::now() < deadline, "screenshot timed out");
                frame(&mut app);
            }
        }
    }

    println!("frame time average: {:.3} ms", elapsed * 1000. / frames as f64);
    for ((name, _), mut values) in diagnostics.iter().zip(samples) {
        if values.is_empty() {
            println!("{name}: no GPU timestamps on this device");
            continue;
        }
        values.sort_by(f64::total_cmp);
        println!(
            "{name} median: {:.3} ms ({} samples)",
            values[values.len() / 2],
            values.len()
        );
    }
}

fn frame(app: &mut App) {
    app.update();
    assert!(app.should_exit().is_none(), "renderer requested early exit");
    app.world()
        .resource::<RenderDevice>()
        .wgpu_device()
        .poll(PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .unwrap();
}

fn load_assets(mut commands: Commands, asset_server: Res<AssetServer>) {
    let linear = |settings: &mut ImageLoaderSettings| settings.is_srgb = false;
    commands.insert_resource(HeadAssets {
        mesh: asset_server.load(
            GltfAssetLabel::Primitive {
                mesh: 0,
                primitive: 0,
            }
            .from_asset(HEAD_FILE),
        ),
        color: asset_server.load(format!("{HEAD_DIR}/Map-COL.jpg")),
        normal: asset_server
            .load_builder()
            .with_settings(linear)
            .load(format!("{HEAD_DIR}/Infinite-Level_02_Tangent_SmoothUV.jpg")),
        specular: asset_server
            .load_builder()
            .with_settings(linear)
            .load(format!("{HEAD_DIR}/Map-SPEC.jpg")),
    });
}

/// Builds the scene once the head and its textures are loaded.
fn spawn_scene(
    mut commands: Commands,
    assets: Option<Res<HeadAssets>>,
    offscreen: Option<Res<Offscreen>>,
    mut meshes: ResMut<Assets<Mesh>>,
    images: Res<Assets<Image>>,
    mut skin_materials: ResMut<Assets<SkinMaterial>>,
    mut standard_materials: ResMut<Assets<StandardMaterial>>,
) {
    let Some(assets) = assets else { return };
    if meshes.get(&assets.mesh).is_none()
        || images.get(&assets.color).is_none()
        || images.get(&assets.normal).is_none()
        || images.get(&assets.specular).is_none()
    {
        return;
    }

    // The scan has no tangents and no thickness. Make both.
    {
        let mut mesh = meshes.get_mut(&assets.mesh).unwrap();
        // The scan's UVs are in the OBJ convention (V up). glTF and Bevy want V down.
        if let Some(VertexAttributeValues::Float32x2(uvs)) =
            mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0)
        {
            for uv in uvs.iter_mut() {
                uv[1] = 1.0 - uv[1];
            }
        }
        let thickness = bake_thickness(&mesh);
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_1, VertexAttributeValues::Float32x2(thickness));
        mesh.generate_tangents().expect("the scan has UVs and normals");
    }

    let make_material = |blur: bool| SkinMaterial {
        base: StandardMaterial {
            base_color_texture: Some(assets.color.clone()),
            normal_map_texture: Some(assets.normal.clone()),
            ..bevy::pbr::skin_base_material()
        },
        extension: SkinExtension {
            specular_map: Some(assets.specular.clone()),
            thickness_scale: THICKNESS_RANGE,
            transmission_strength: if std::env::args().any(|a| a == "--no-transmission") {
                0.0
            } else {
                SkinExtension::default().transmission_strength
            },
            subsurface_scattering: blur,
            ..default()
        },
    };

    // Two heads, left without the blur and right with it.
    // `--both off` or `--both on` gives both heads the same setting, to check the comparison.
    let both = std::env::args().skip_while(|a| a != "--both").nth(1);
    let flip = if std::env::args().any(|a| a == "--swap") { -1.0 } else { 1.0 };
    for (blur, x) in [(false, -HEAD_OFFSET * flip), (true, HEAD_OFFSET * flip)] {
        let blur = match both.as_deref() {
            Some("on") => true,
            Some("off") => false,
            _ => blur,
        };
        commands.spawn((
            Name::new(if blur { "head with blur" } else { "head without blur" }),
            Head(blur),
            Mesh3d(assets.mesh.clone()),
            MeshMaterial3d(skin_materials.add(make_material(blur))),
            Transform::from_xyz(x, 0.0, 0.0).with_scale(Vec3::splat(SCAN_SCALE)),
            TransmittedShadowReceiver,
        ));
    }

    // A plain wall behind, so that the edges and the back light have something to land on.
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::new(Vec3::Z, Vec2::splat(2.0)))),
        MeshMaterial3d(standard_materials.add(StandardMaterial {
            base_color: Color::srgb(0.16, 0.16, 0.17),
            perceptual_roughness: 0.9,
            ..default()
        })),
        Transform::from_xyz(0.0, 0.0, -0.45),
    ));

    // One tight cascade around the heads. The default one is 5 m deep, which is coarse for a face.
    let cascade = || {
        CascadeShadowConfigBuilder {
            num_cascades: 1,
            minimum_distance: 0.1,
            maximum_distance: 1.4,
            first_cascade_far_bound: 1.4,
            ..default()
        }
        .build()
    };
    commands.insert_resource(DirectionalLightShadowMap { size: 4096 });
    commands.spawn((
        KeyLight,
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        cascade(),
        Transform::default(),
    ));
    commands.spawn((
        RimLight,
        DirectionalLight {
            shadow_maps_enabled: true,
            ..default()
        },
        cascade(),
        Transform::default(),
    ));

    let mut camera = commands.spawn((
        MainCamera,
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection {
            fov: 18.0_f32.to_radians(),
            ..default()
        }),
        Msaa::Off,
        Tonemapping::AcesFitted,
        Exposure { ev100: 10.2 },
        SubsurfaceScattering::default(),
        Transform::default(),
    ));
    if let Some(offscreen) = offscreen {
        camera.insert(RenderTarget::from(offscreen.0.clone()));
    }

    commands.insert_resource(SceneReady);
    commands.queue(|world: &mut World| apply_view(world, 0));
}

/// Moves the camera and the lights to a view.
fn apply_view(world: &mut World, index: usize) {
    let views = views();
    let view = &views[index % views.len()];

    let around = |degrees: f32, up: f32, distance: f32| {
        let (a, u) = (degrees.to_radians(), up.to_radians());
        Vec3::new(a.sin() * u.cos(), u.sin(), a.cos() * u.cos()) * distance
    };

    let look = Vec3::new(view.look_x, 0.004, 0.0);
    let eye = look + around(view.camera.0, view.camera.1, view.camera.2);
    for mut transform in world
        .query_filtered::<&mut Transform, With<MainCamera>>()
        .iter_mut(world)
    {
        *transform = Transform::from_translation(eye).looking_at(look, Vec3::Y);
    }

    let mut set_light = |world: &mut World, key: bool, spec: (f32, f32, f32, Color)| {
        let (az, el, lux, color) = spec;
        let place = Transform::from_translation(around(az, el, 2.0)).looking_at(Vec3::ZERO, Vec3::Y);
        let mut apply = |mut t: Mut<Transform>, mut light: Mut<DirectionalLight>| {
            *t = place;
            light.illuminance = lux;
            light.color = color;
        };
        if key {
            for (t, l) in world
                .query_filtered::<(&mut Transform, &mut DirectionalLight), With<KeyLight>>()
                .iter_mut(world)
            {
                apply(t, l);
            }
        } else {
            for (t, l) in world
                .query_filtered::<(&mut Transform, &mut DirectionalLight), With<RimLight>>()
                .iter_mut(world)
            {
                apply(t, l);
            }
        }
    };
    set_light(world, true, view.key);
    set_light(world, false, view.rim);

    world.insert_resource(GlobalAmbientLight {
        color: Color::srgb(0.88, 0.92, 1.0),
        brightness: view.ambient,
        ..default()
    });

    // The left head only shows in the side by side views.
    for (head, mut visibility) in world
        .query::<(&Head, &mut Visibility)>()
        .iter_mut(world)
    {
        *visibility = if view.single && !head.0 {
            Visibility::Hidden
        } else {
            Visibility::Inherited
        };
    }
}

fn window_input(world: &mut World) {
    let pressed = world
        .resource::<ButtonInput<KeyCode>>()
        .just_pressed(KeyCode::Space);
    if pressed && world.contains_resource::<SceneReady>() {
        let next = world.resource::<CurrentView>().0 + 1;
        world.resource_mut::<CurrentView>().0 = next;
        apply_view(world, next);
    }
}

/// How thick the skin is behind each vertex, for light that passes through ears.
///
/// Fires a few rays into the surface from every vertex and averages how far they go before they
/// hit the other side. The result is in `x` of a second UV set, in units of [`THICKNESS_RANGE`]:
/// 0 is paper thin and 1 is thick (or open). The scan is open at the back, so a ray that finds
/// nothing counts as thick.
fn bake_thickness(mesh: &Mesh) -> Vec<[f32; 2]> {
    let positions: Vec<Vec3> = mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .and_then(VertexAttributeValues::as_float3)
        .expect("positions")
        .iter()
        .map(|p| Vec3::from(*p))
        .collect();
    let normals: Vec<Vec3> = mesh
        .attribute(Mesh::ATTRIBUTE_NORMAL)
        .and_then(VertexAttributeValues::as_float3)
        .expect("normals")
        .iter()
        .map(|p| Vec3::from(*p))
        .collect();
    let indices: Vec<usize> = mesh.indices().expect("indices").iter().collect();
    let triangles: Vec<[Vec3; 3]> = indices
        .chunks_exact(3)
        .map(|t| [positions[t[0]], positions[t[1]], positions[t[2]]])
        .collect();

    // Rays reach at most this far, in scan units.
    let reach = THICKNESS_RANGE / SCAN_SCALE;
    let cone = 0.32_f32;

    let bake_vertex = |i: usize| -> f32 {
        let n = normals[i].normalize_or_zero();
        let origin = positions[i] - n * 0.02;
        let t = n.any_orthonormal_vector();
        let b = n.cross(t);
        let mut total = 0.0;
        for k in 0..5 {
            let dir = if k == 0 {
                -n
            } else {
                let phi = (k - 1) as f32 * core::f32::consts::FRAC_PI_2;
                (-n + cone * (phi.cos() * t + phi.sin() * b)).normalize()
            };
            let mut nearest = reach;
            for tri in &triangles {
                if let Some(hit) = ray_triangle(origin, dir, tri)
                    && hit < nearest
                {
                    nearest = hit;
                }
            }
            total += nearest;
        }
        (total / 5.0 / reach).clamp(0.0, 1.0)
    };

    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let chunk = positions.len().div_ceil(threads);
    let mut thickness = vec![0.0f32; positions.len()];
    std::thread::scope(|scope| {
        for (c, out) in thickness.chunks_mut(chunk).enumerate() {
            let bake_vertex = &bake_vertex;
            scope.spawn(move || {
                for (j, slot) in out.iter_mut().enumerate() {
                    *slot = bake_vertex(c * chunk + j);
                }
            });
        }
    });
    thickness.into_iter().map(|t| [t, 0.0]).collect()
}

/// Moller-Trumbore, both sides. Returns the distance along the ray.
fn ray_triangle(origin: Vec3, dir: Vec3, tri: &[Vec3; 3]) -> Option<f32> {
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let p = dir.cross(e2);
    let det = e1.dot(p);
    if det.abs() < 1.0e-9 {
        return None;
    }
    let inv = 1.0 / det;
    let s = origin - tri[0];
    let u = s.dot(p) * inv;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = dir.dot(q) * inv;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = e2.dot(q) * inv;
    (t > 0.03).then_some(t)
}
