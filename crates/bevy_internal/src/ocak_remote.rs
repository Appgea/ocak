extern crate std;

use self::std::{
    collections::BTreeMap,
    io::Cursor,
    path::{Component, Path},
    string::{String, ToString},
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::{Duration, Instant},
    vec::Vec,
};
use crate::{
    camera::RenderTarget,
    diagnostic::DiagnosticsStore,
    prelude::*,
    remote::{
        builtin_methods::process_remote_mutate_components_request, http::RemoteHttpPlugin,
        BrpError, BrpResult, RemotePlugin,
    },
    render::{
        diagnostic::RenderDiagnosticsPlugin,
        view::screenshot::{Screenshot, ScreenshotCaptured, ScreenshotFailed},
    },
    time::TimeSystems,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

#[derive(Default)]
pub(crate) struct OcakRemotePlugin;

impl Plugin for OcakRemotePlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<RenderDiagnosticsPlugin>() {
            app.add_plugins(RenderDiagnosticsPlugin);
        }
        app.init_resource::<Steps>()
            .init_resource::<Capture>()
            .add_systems(First, tick.before(TimeSystems))
            .add_systems(Update, advance_capture)
            .add_plugins((
                RemotePlugin::default()
                    .with_method_main("ocak.screenshot", screenshot)
                    .with_method_main("ocak.camera.set", camera)
                    .with_method_main("ocak.time.pause", pause)
                    .with_method_main("ocak.time.step", step)
                    .with_method_main("ocak.time.scale", scale)
                    .with_method_main("ocak.query", query)
                    .with_method_main("ocak.set", set)
                    .with_method_main("ocak.spawn_gltf", spawn_gltf)
                    .with_method_main("ocak.despawn", despawn)
                    .with_method_main("ocak.stats", stats),
                RemoteHttpPlugin::default(),
            ));
        let counts = FrameStats::default();
        if let Some(render) = app.get_sub_app_mut(crate::render::RenderApp) {
            render.insert_resource(counts.clone()).add_systems(
                RenderGraph,
                finish_draws.in_set(crate::render::renderer::RenderGraphSystems::Finish),
            );
        }
        app.insert_resource(counts);
    }
}

#[derive(Resource, Clone, Default)]
struct FrameStats {
    draws: Arc<AtomicU32>,
    compiling_frames: Arc<AtomicU32>,
}

fn finish_draws(stats: Res<FrameStats>, cache: Res<crate::render::render_resource::PipelineCache>) {
    stats.draws.store(
        crate::render::render_phase::take_tracked_draw_calls(),
        Ordering::Relaxed,
    );
    // A cold target can draw the HUD alone while its mesh pipelines are compiling.
    use crate::render::render_resource::CachedPipelineState;
    if cache.waiting_pipelines().any(|id| {
        cache
            .pipelines()
            .nth(id)
            .is_some_and(|p| matches!(p.state, CachedPipelineState::Creating(_)))
    }) {
        stats.compiling_frames.fetch_add(1, Ordering::Relaxed);
    }
}

fn error(message: &str) -> BrpError {
    BrpError {
        code: -32602,
        message: message.to_string(),
        data: None,
    }
}

fn select(world: &mut World, selector: &Value) -> Result<Entity, BrpError> {
    if let Some(name) = selector.as_str() {
        let mut query = world.query::<(Entity, &Name)>();
        let mut hits = query.iter(world).filter(|(_, n)| n.as_str() == name);
        let id = hits
            .next()
            .ok_or_else(|| error("No entity has this name"))?
            .0;
        if hits.next().is_some() {
            return Err(error("Duplicate name. Use the entity ID"));
        }
        return Ok(id);
    }
    let id = serde_json::from_value(selector.clone())
        .map_err(|_| error("Expected an entity ID or name"))?;
    world
        .get_entity(id)
        .map_err(|_| BrpError::entity_not_found(id))?;
    Ok(id)
}

fn query(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let params = params.unwrap_or_default();
    let filter = params["component"].as_str();
    let registry = world.resource::<AppTypeRegistry>().clone();
    let registry = registry.read();
    // A component list belongs to an archetype. Resolve its reflected names and
    // filter once, without caching across edits or changing the query's order.
    let components: Vec<_> = world
        .archetypes()
        .iter()
        .map(|archetype| {
            if archetype.is_empty() {
                return None;
            }
            let names: Vec<_> = archetype
                .iter_components()
                .filter_map(|id| {
                    let info = world.components().get_info(id)?;
                    registry
                        .get(info.type_id()?)
                        .map(|r| r.type_info().type_path_table().short_path())
                })
                .collect();
            filter.is_none_or(|f| names.contains(&f)).then_some(names)
        })
        .collect();
    let mut rows = Vec::new();
    for (entity, name) in world.query::<(Entity, Option<&Name>)>().iter(world) {
        let location = world
            .entities()
            .get_spawned(entity)
            .map_err(BrpError::internal)?;
        if let Some(components) = &components[location.archetype_id.index()] {
            rows.push(
                json!({"entity":entity,"name":name.map(Name::as_str),"components":components}),
            );
        }
    }
    Ok(Value::Array(rows))
}

fn set(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let mut p = params.unwrap_or_default();
    let id = select(world, &p["entity"])?;
    let name = p["component"]
        .as_str()
        .ok_or_else(|| error("Expected component"))?;
    let full = {
        let registry = world.resource::<AppTypeRegistry>().read();
        registry
            .get_with_type_path(name)
            .or_else(|| registry.get_with_short_type_path(name))
            .ok_or_else(|| error("Unknown or ambiguous component"))?
            .type_info()
            .type_path()
            .to_string()
    };
    p["entity"] = json!(id);
    p["component"] = json!(full);
    process_remote_mutate_components_request(In(Some(p)), world)
}

fn vector(value: &Value) -> Result<Vec3, BrpError> {
    let v: [f32; 3] =
        serde_json::from_value(value.clone()).map_err(|_| error("Expected three coordinates"))?;
    let v = Vec3::from_array(v);
    if !v.is_finite() {
        return Err(error("Coordinates must be finite"));
    }
    Ok(v)
}

fn pose(mut transform: Transform, p: &Value) -> Result<Transform, BrpError> {
    if let Some(v) = p.get("position") {
        transform.translation = vector(v)?;
    }
    if let Some(v) = p.get("scale") {
        transform.scale = vector(v)?;
    }
    if let Some(v) = p.get("rotation") {
        let q: [f32; 4] =
            serde_json::from_value(v.clone()).map_err(|_| error("Expected an xyzw quaternion"))?;
        let q = Quat::from_array(q);
        if !q.is_normalized() {
            return Err(error("Expected a unit quaternion"));
        }
        transform.rotation = q;
    }
    if let Some(v) = p.get("look_at") {
        let target = vector(v)?;
        if target == transform.translation {
            return Err(error("Look-at target equals camera position"));
        }
        transform.look_at(target, Vec3::Y);
    }
    Ok(transform)
}

fn view(world: &mut World, p: &Value) -> Result<Entity, BrpError> {
    if let Some(v) = p.get("entity") {
        let id = select(world, v)?;
        return world
            .get::<Camera>(id)
            .map(|_| id)
            .ok_or_else(|| error("Expected a camera"));
    }
    world
        .query::<(Entity, &Camera, &RenderTarget)>()
        .iter(world)
        .filter(|(_, c, t)| c.is_active && !matches!(t, RenderTarget::None { .. }))
        .max_by_key(|(id, c, _)| (c.order, *id))
        .map(|(id, _, _)| id)
        .ok_or_else(|| error("No active camera"))
}

fn camera(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let p = params.unwrap_or_default();
    let id = view(world, &p)?;
    let mut t = world
        .get_mut::<Transform>(id)
        .ok_or_else(|| error("Camera has no transform"))?;
    *t = pose(*t, &p)?;
    Ok(json!(id))
}

#[derive(Resource, Default)]
struct Steps {
    remaining: u32,
    stepping: bool,
}

fn tick(mut steps: ResMut<Steps>, mut clock: ResMut<Time<Virtual>>) {
    if steps.remaining > 0 {
        clock.unpause();
        steps.remaining -= 1;
    } else if steps.stepping {
        clock.pause();
        steps.stepping = false;
    }
}

fn pause(
    _: In<Option<Value>>,
    mut clock: ResMut<Time<Virtual>>,
    mut steps: ResMut<Steps>,
) -> BrpResult {
    *steps = Steps::default();
    clock.pause();
    Ok(Value::Null)
}

fn step(In(params): In<Option<Value>>, mut steps: ResMut<Steps>) -> BrpResult {
    let n = params.unwrap_or_default()["frames"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .filter(|n| *n > 0)
        .ok_or_else(|| error("Expected a positive frame count"))?;
    *steps = Steps {
        remaining: n,
        stepping: true,
    };
    Ok(json!({"frames":n}))
}

fn scale(
    In(params): In<Option<Value>>,
    mut clock: ResMut<Time<Virtual>>,
    mut steps: ResMut<Steps>,
) -> BrpResult {
    let speed = params.unwrap_or_default()["factor"]
        .as_f64()
        .filter(|v| (0.0..=1024.0).contains(v))
        .ok_or_else(|| error("Expected a scale from 0 to 1024"))?;
    *steps = Steps::default();
    clock.set_relative_speed_f64(speed);
    clock.unpause();
    Ok(json!(speed))
}

fn spawn_gltf(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let p = params.unwrap_or_default();
    let path = p["path"]
        .as_str()
        .ok_or_else(|| error("Expected an asset path"))?;
    if !Path::new(path)
        .components()
        .all(|c| matches!(c, Component::Normal(_)))
        || path.contains([':', '#'])
        || !(path.ends_with(".glb") || path.ends_with(".gltf"))
    {
        return Err(error("Expected a relative glTF asset path"));
    }
    let transform = pose(Transform::default(), &p)?;
    let handle = world
        .resource::<AssetServer>()
        .load(GltfAssetLabel::Scene(0).from_asset(path.to_string()));
    Ok(json!(world
        .spawn((
            WorldAssetRoot(handle),
            transform,
            Name::new(path.to_string())
        ))
        .id()))
}

fn despawn(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let id = select(world, &params.unwrap_or_default()["entity"])?;
    Ok(json!(world.despawn(id)))
}

fn stats(_: In<Option<Value>>, world: &World) -> BrpResult {
    let mut gpu = BTreeMap::new();
    for d in world.resource::<DiagnosticsStore>().iter() {
        let path = d.path().as_str();
        if let Some(name) = path.strip_suffix("/elapsed_gpu") {
            if let Some(ms) = d.value() {
                gpu.insert(name, ms);
            }
        }
    }
    Ok(
        json!({"entities":world.entity_count(),"frame_ms":world.resource::<Time<Real>>().delta_secs_f64()*1000.0,"gpu_ms":gpu,"draw_calls":world.resource::<FrameStats>().draws.load(Ordering::Relaxed)}),
    )
}

// Keep the same deadline as the development client in ocak/remote.py.
const CAPTURE_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Resource, Default)]
struct Capture {
    ticket: u64,
    result: Option<Result<(String, bool), String>>,
    pending: Option<PendingCapture>,
}

fn screenshot(In(params): In<Option<Value>>, world: &mut World) -> BrpResult {
    let p = params.unwrap_or_default();
    if let Some(ticket) = p.get("ticket") {
        let capture = world.resource::<Capture>();
        if ticket.as_u64() != Some(capture.ticket) || capture.ticket == 0 {
            return Err(error("Capture expired"));
        }
        return match &capture.result {
            Some(Ok((png, blank))) => Ok(json!({"png":png, "blank":blank})),
            Some(Err(message)) => Err(BrpError::internal(message)),
            None => Ok(json!({"ticket":ticket})),
        };
    }
    let id = view(world, &p)?;
    let target = world
        .get::<RenderTarget>(id)
        .ok_or_else(|| error("Camera has no render target"))?
        .clone();
    if matches!(target, RenderTarget::None { .. }) {
        return Err(error("Camera has no color target"));
    }
    let offscreen = p["offscreen"].as_bool() == Some(true);
    if let RenderTarget::Window(window) = &target {
        use crate::window::{PrimaryWindow, WindowRef};
        let available = match window {
            WindowRef::Primary => world
                .query_filtered::<&Window, With<PrimaryWindow>>()
                .iter(world)
                .next()
                .is_some(),
            WindowRef::Entity(entity) => world.get::<Window>(*entity).is_some(),
        };
        if !available && !offscreen {
            return Err(error("Camera window is unavailable"));
        }
    }
    let mut capture = world.resource_mut::<Capture>();
    if capture
        .pending
        .as_ref()
        .is_some_and(|job| job.redirect.is_some())
    {
        return Err(error("An offscreen capture is in progress"));
    }
    capture.ticket += 1;
    capture.result = None;
    let ticket = capture.ticket;
    if let Some(entity) = capture.pending.take().and_then(|job| job.submitted) {
        let _ = world.try_despawn(entity);
    }
    let mut pending = PendingCapture {
        target: target.clone(),
        started: Instant::now(),
        redirect: None,
        submitted: None,
        frames: 0,
    };
    if offscreen && matches!(target, RenderTarget::Window(_)) {
        let (temporary, redirect) = redirect_window(world, id, target);
        pending.target = temporary;
        pending.frames = 3;
        pending.redirect = Some(redirect);
    } else {
        pending.submitted = Some(request_capture(world, target, ticket));
    }
    world.resource_mut::<Capture>().pending = Some(pending);
    Ok(json!({"ticket":ticket}))
}

struct PendingCapture {
    target: RenderTarget,
    started: Instant,
    redirect: Option<Redirect>,
    submitted: Option<Entity>,
    frames: u8,
}

struct Redirect {
    id: Entity,
    original: RenderTarget,
    added_origin: bool,
    #[cfg(feature = "bevy_ui")]
    added_ui: bool,
}

fn redirect_window(
    world: &mut World,
    id: Entity,
    original: RenderTarget,
) -> (RenderTarget, Redirect) {
    use crate::render::render_resource::TextureFormat;
    let size = world
        .get::<Camera>(id)
        .and_then(Camera::physical_target_size)
        .filter(|s| s.x > 0 && s.y > 0)
        .unwrap_or(UVec2::new(1280, 720));
    let image = Image::new_target_texture_uninit(size.x, size.y, TextureFormat::Bgra8UnormSrgb, None);
    let temporary = RenderTarget::Image(crate::camera::ImageRenderTarget {
        handle: world.resource_mut::<Assets<Image>>().add(image),
        scale_factor: world
            .get::<Camera>(id)
            .and_then(Camera::target_scaling_factor)
            .unwrap_or(1.0),
    });
    // The implicit UI camera is chosen from window targets. Keep it during the redirect.
    #[cfg(feature = "bevy_ui")]
    let added_ui = {
        use crate::ui::{DefaultUiCamera, IsDefaultUiCamera};
        let mut cameras = bevy_ecs::system::SystemState::<DefaultUiCamera>::new(world);
        let add = cameras.get(world).ok().and_then(|camera| camera.get()) == Some(id)
            && world.get::<IsDefaultUiCamera>(id).is_none();
        if add {
            world.entity_mut(id).insert(IsDefaultUiCamera);
        }
        add
    };
    // Preserve the implicit window origin for point and spot light shadow LOD.
    use crate::camera::ShadowLodOrigin;
    let added_origin = world
        .query_filtered::<Entity, With<ShadowLodOrigin>>()
        .iter(world)
        .next()
        .is_none()
        && world
            .query_filtered::<(Entity, &RenderTarget), With<Camera>>()
            .iter(world)
            .filter_map(|(entity, target)| {
                matches!(target, RenderTarget::Window(_)).then_some(entity)
            })
            .min()
            == Some(id);
    if added_origin {
        world.entity_mut(id).insert(ShadowLodOrigin);
    }
    world.entity_mut(id).insert(temporary.clone());
    (
        temporary,
        Redirect {
            id,
            original,
            added_origin,
            #[cfg(feature = "bevy_ui")]
            added_ui,
        },
    )
}

fn advance_capture(world: &mut World) {
    let Some(mut pending) = world.resource_mut::<Capture>().pending.take() else {
        return;
    };
    let changed = pending.redirect.as_ref().is_some_and(|redirect| {
        world
            .get::<RenderTarget>(redirect.id)
            .and_then(RenderTarget::as_image)
            != pending.target.as_image()
    });
    let mut capture = world.resource_mut::<Capture>();
    let ticket = capture.ticket;
    if capture.result.is_none() {
        if changed {
            capture.result = Some(Err("Camera target changed during capture".into()));
        } else if pending.started.elapsed() >= CAPTURE_TIMEOUT {
            capture.result = Some(Err("Screenshot timed out".into()));
        } else {
            pending.frames = pending.frames.saturating_sub(1);
            if pending.frames == 0 && pending.submitted.is_none() {
                pending.submitted = Some(request_capture(world, pending.target.clone(), ticket));
            }
            world.resource_mut::<Capture>().pending = Some(pending);
            return;
        }
    }
    if let Some(entity) = pending.submitted {
        let _ = world.try_despawn(entity);
    }
    if let Some(redirect) = pending.redirect {
        if let Ok(mut camera) = world.get_entity_mut(redirect.id) {
            if !changed {
                camera.insert(redirect.original);
            }
            if redirect.added_origin {
                camera.remove::<crate::camera::ShadowLodOrigin>();
            }
            #[cfg(feature = "bevy_ui")]
            if redirect.added_ui {
                camera.remove::<IsDefaultUiCamera>();
            }
        }
    }
}

fn request_capture(world: &mut World, target: RenderTarget, ticket: u64) -> Entity {
    let start = world
        .resource::<FrameStats>()
        .compiling_frames
        .load(Ordering::Relaxed);
    world
        .spawn(Screenshot(target))
        .observe(
            move |event: On<ScreenshotFailed>, mut capture: ResMut<Capture>| {
                if capture.ticket == ticket
                    && let Some(job) = capture.pending.as_mut()
                    && job.submitted == Some(event.entity)
                {
                    job.submitted = None;
                    capture.result = Some(Err(event.reason.clone()));
                }
            },
        )
        .observe(
            move |event: On<ScreenshotCaptured>,
                  mut capture: ResMut<Capture>,
                  stats: Res<FrameStats>| {
                if capture.ticket != ticket {
                    return;
                }
                let Some(job) = capture.pending.as_mut() else {
                    return;
                };
                if job.submitted != Some(event.entity) {
                    return;
                }
                job.submitted = None;
                // Do not let unrelated shader work consume the client's ten-second timeout.
                if start != stats.compiling_frames.load(Ordering::Relaxed)
                    && job.started.elapsed() < CAPTURE_TIMEOUT / 2
                {
                    return;
                }
                capture.result = Some((|| {
                    let rgb = event.image.try_to_rgb8().map_err(|e| e.to_string())?;
                    let mut bytes = Cursor::new(Vec::new());
                    rgb.write_to(&mut bytes, png_image::ImageFormat::Png)
                        .map_err(|e| e.to_string())?;
                    Ok((
                        STANDARD.encode(bytes.into_inner()),
                        rgb.as_raw().iter().all(|v| *v == 0),
                    ))
                })());
            },
        )
        .id()
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::system::RunSystemOnce;

    fn capture_world() -> World {
        let mut world = World::new();
        world.init_resource::<Capture>();
        world.init_resource::<FrameStats>();
        world.init_resource::<Assets<Image>>();
        world
    }

    #[test]
    fn failed_readback_returns_an_error_and_restores_the_window() {
        let mut world = capture_world();
        let id = world.spawn(Camera::default()).id();
        let reply = screenshot(In(Some(json!({"offscreen":true}))), &mut world).unwrap();
        for _ in 0..3 {
            advance_capture(&mut world);
        }
        let entity = world
            .resource::<Capture>()
            .pending
            .as_ref()
            .unwrap()
            .submitted
            .unwrap();
        world.trigger(ScreenshotFailed {
            entity,
            reason: "mapping failed".into(),
        });
        advance_capture(&mut world);
        assert!(screenshot(In(Some(reply)), &mut world).is_err());
        assert!(world.resource::<Capture>().pending.is_none());
        assert!(matches!(
            world.get::<RenderTarget>(id),
            Some(RenderTarget::Window(_))
        ));
    }

    #[test]
    fn unavailable_targets_do_not_start_captures() {
        let mut world = capture_world();
        let id = world.spawn(Camera::default()).id();
        let before = world.entity_count();
        assert!(screenshot(In(None), &mut world).is_err());
        world
            .entity_mut(id)
            .insert(RenderTarget::None { size: UVec2::ONE });
        assert!(screenshot(In(Some(json!({"entity": id}))), &mut world).is_err());
        assert_eq!(world.entity_count(), before);
        assert!(world.resource::<Capture>().pending.is_none());
    }

    #[test]
    fn capture_retries_incomplete_frames_and_restores_window_and_ui() {
        let mut world = capture_world();
        let id = world.spawn(Camera::default()).id();
        let reply = screenshot(In(Some(json!({"offscreen":true}))), &mut world).unwrap();
        assert!(world.get::<RenderTarget>(id).unwrap().as_image().is_some());
        #[cfg(feature = "bevy_ui")]
        assert!(world.get::<IsDefaultUiCamera>(id).is_some());
        assert!(world.get::<crate::camera::ShadowLodOrigin>(id).is_some());
        for _ in 0..3 {
            advance_capture(&mut world);
        }
        let submitted = |world: &World| {
            world
                .resource::<Capture>()
                .pending
                .as_ref()
                .unwrap()
                .submitted
                .unwrap()
        };
        let first = submitted(&world);
        world
            .resource::<FrameStats>()
            .compiling_frames
            .fetch_add(1, Ordering::Relaxed);
        world.trigger(ScreenshotCaptured {
            entity: first,
            image: Image::default(),
        });
        assert!(world.resource::<Capture>().result.is_none());
        advance_capture(&mut world);
        let retry = submitted(&world);
        assert_ne!(first, retry);
        world.trigger(ScreenshotCaptured {
            entity: retry,
            image: Image::default(),
        });
        advance_capture(&mut world);
        assert!(screenshot(In(Some(reply)), &mut world).unwrap()["png"].is_string());
        assert!(matches!(
            world.get::<RenderTarget>(id),
            Some(RenderTarget::Window(_))
        ));
        #[cfg(feature = "bevy_ui")]
        assert!(world.get::<IsDefaultUiCamera>(id).is_none());
        assert!(world.get::<crate::camera::ShadowLodOrigin>(id).is_none());
    }

    #[test]
    fn interrupted_redirect_preserves_app_changes_and_explicit_markers() {
        let mut world = capture_world();
        let id = world
            .spawn((Camera::default(), crate::camera::ShadowLodOrigin))
            .id();
        #[cfg(feature = "bevy_ui")]
        world.entity_mut(id).insert(IsDefaultUiCamera);
        let reply = screenshot(In(Some(json!({"offscreen":true}))), &mut world).unwrap();
        world
            .entity_mut(id)
            .insert(RenderTarget::None { size: UVec2::ONE });
        advance_capture(&mut world);
        assert!(screenshot(In(Some(reply)), &mut world).is_err());
        assert!(matches!(
            world.get::<RenderTarget>(id),
            Some(RenderTarget::None { .. })
        ));
        #[cfg(feature = "bevy_ui")]
        assert!(world.get::<IsDefaultUiCamera>(id).is_some());
        assert!(world.get::<crate::camera::ShadowLodOrigin>(id).is_some());
    }

    #[test]
    fn late_readback_after_replacement_cannot_complete_the_new_ticket() {
        use self::std::sync::{mpsc, Mutex};
        use crate::render::view::screenshot::{
            trigger_screenshots, CapturedScreenshots, Capturing,
        };
        let mut world = capture_world();
        let (sender, receiver) = mpsc::channel();
        world.insert_resource(CapturedScreenshots(Arc::new(Mutex::new(receiver))));
        let image = world.resource_mut::<Assets<Image>>().add(Image::default());
        world.spawn((Camera::default(), RenderTarget::from(image)));
        let old = screenshot(In(None), &mut world).unwrap();
        let first = world
            .resource::<Capture>()
            .pending
            .as_ref()
            .unwrap()
            .submitted
            .unwrap();
        world.entity_mut(first).insert(Capturing);
        let current = screenshot(In(None), &mut world).unwrap();
        sender.send((first, Image::default())).unwrap();
        world.run_system_once(trigger_screenshots).unwrap();
        assert!(screenshot(In(Some(old)), &mut world).is_err());
        assert_eq!(
            screenshot(In(Some(current.clone())), &mut world).unwrap(),
            current
        );
    }

    #[test]
    fn timed_out_capture_restores_the_original_target() {
        let mut world = capture_world();
        let id = world.spawn(Camera::default()).id();
        let reply = screenshot(In(Some(json!({"offscreen":true}))), &mut world).unwrap();
        world
            .resource_mut::<Capture>()
            .pending
            .as_mut()
            .unwrap()
            .started -= CAPTURE_TIMEOUT;
        advance_capture(&mut world);
        assert!(screenshot(In(Some(reply)), &mut world).is_err());
        assert!(matches!(
            world.get::<RenderTarget>(id),
            Some(RenderTarget::Window(_))
        ));
        assert!(world.resource::<Capture>().pending.is_none());
    }

    #[test]
    fn component_filter_follows_edits_and_keeps_each_name() {
        let mut app = App::new();
        app.register_type::<DirectionalLight>();
        let world = app.world_mut();
        let left = world
            .spawn((Name::new("Left"), DirectionalLight::default()))
            .id();
        let right = world
            .spawn((Name::new("Right"), DirectionalLight::default()))
            .id();
        world.spawn(Name::new("Other"));
        let filter = json!({"component": "DirectionalLight"});
        let rows = query(In(Some(filter.clone())), world).unwrap();
        let rows = rows.as_array().unwrap();
        assert_eq!(rows.len(), 2);
        for (entity, name) in [(left, "Left"), (right, "Right")] {
            let row = rows
                .iter()
                .find(|row| row["entity"] == json!(entity))
                .unwrap();
            assert_eq!(row["name"], name);
            assert!(row["components"]
                .as_array()
                .unwrap()
                .contains(&json!("DirectionalLight")));
        }
        world.entity_mut(left).remove::<DirectionalLight>();
        let changed = query(In(Some(filter)), world).unwrap();
        assert_eq!(changed.as_array().unwrap().len(), 1);
        assert_eq!(changed[0]["entity"], json!(right));
    }

    #[test]
    fn edit_a_named_light_and_reject_duplicate_names() {
        let mut app = App::new();
        app.register_type::<DirectionalLight>();
        let world = app.world_mut();
        let sun = world
            .spawn((Name::new("Sun"), DirectionalLight::default()))
            .id();
        let params = json!({"entity":"Sun","component":"DirectionalLight","path":"illuminance","value":50000});
        set(In(Some(params.clone())), world).unwrap();
        assert_eq!(
            world.get::<DirectionalLight>(sun).unwrap().illuminance,
            50_000.0
        );
        world.spawn(Name::new("Sun"));
        assert!(set(In(Some(params)), world).is_err());
    }

    #[test]
    fn step_advances_exactly_the_requested_number_of_updates() {
        use crate::time::{TimePlugin, TimeUpdateStrategy};
        let mut app = App::new();
        app.add_plugins(TimePlugin)
            .init_resource::<Steps>()
            .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::from_millis(
                20,
            )))
            .add_systems(First, tick.before(TimeSystems));
        app.update();
        app.world_mut()
            .run_system_once_with(pause, None)
            .unwrap()
            .unwrap();
        app.update();
        let start = app.world().resource::<Time<Virtual>>().elapsed();
        app.world_mut()
            .run_system_once_with(step, Some(json!({"frames":3})))
            .unwrap()
            .unwrap();
        for _ in 0..5 {
            app.update();
        }
        assert_eq!(
            app.world().resource::<Time<Virtual>>().elapsed() - start,
            Duration::from_millis(60)
        );
    }
}
