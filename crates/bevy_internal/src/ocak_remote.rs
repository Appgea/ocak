extern crate std;

use self::std::{
    collections::BTreeMap,
    io::Cursor,
    path::{Component, Path},
    string::{String, ToString},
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
        view::screenshot::{Screenshot, ScreenshotCaptured},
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
            .init_resource::<Offscreen>()
            .add_systems(First, tick.before(TimeSystems))
            .add_systems(Update, advance_offscreen)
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
        let counts = DrawCounts::default();
        if let Some(render) = app.get_sub_app_mut(crate::render::RenderApp) {
            render.insert_resource(counts.clone()).add_systems(
                crate::render::renderer::RenderGraph,
                finish_draws.in_set(crate::render::renderer::RenderGraphSystems::Finish),
            );
        }
        app.insert_resource(counts);
    }
}

#[derive(Resource, Clone, Default)]
struct DrawCounts(self::std::sync::Arc<core::sync::atomic::AtomicU32>);

fn finish_draws(counts: Res<DrawCounts>) {
    counts.0.store(
        crate::render::render_phase::take_tracked_draw_calls(),
        core::sync::atomic::Ordering::Relaxed,
    );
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
    let mut rows = Vec::new();
    for (entity, name) in world.query::<(Entity, Option<&Name>)>().iter(world) {
        let components: Vec<_> = world
            .inspect_entity(entity)
            .map_err(BrpError::internal)?
            .filter_map(|(_, info)| {
                registry
                    .get(info.type_id()?)
                    .map(|r| r.type_info().type_path_table().short_path())
            })
            .collect();
        if filter.is_none_or(|f| components.contains(&f)) {
            rows.push(
                json!({"entity":entity,"name":name.map(Name::as_str),"components":components}),
            );
        }
    }
    Ok(json!(rows))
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
        json!({"entities":world.entity_count(),"frame_ms":world.resource::<Time<Real>>().delta_secs_f64()*1000.0,"gpu_ms":gpu,"draw_calls":world.resource::<DrawCounts>().0.load(core::sync::atomic::Ordering::Relaxed)}),
    )
}

#[derive(Resource, Default)]
struct Capture {
    ticket: u64,
    result: Option<Result<(String, bool), String>>,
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
    if world.resource::<Offscreen>().0.is_some() {
        return Err(error("An offscreen capture is in progress"));
    }
    let mut capture = world.resource_mut::<Capture>();
    capture.ticket += 1;
    capture.result = None;
    let ticket = capture.ticket;
    if p["offscreen"].as_bool() == Some(true) && matches!(target, RenderTarget::Window(_)) {
        use crate::render::render_resource::TextureFormat;
        let size = world
            .get::<Camera>(id)
            .and_then(Camera::physical_target_size)
            .filter(|s| s.x > 0 && s.y > 0)
            .unwrap_or(UVec2::new(1280, 720));
        let image = Image::new_target_texture(size.x, size.y, TextureFormat::Bgra8UnormSrgb, None);
        let temporary: RenderTarget = world.resource_mut::<Assets<Image>>().add(image).into();
        world.entity_mut(id).insert(temporary.clone());
        world.resource_mut::<Offscreen>().0 = Some(Redirect {
            id,
            original: target,
            temporary,
            frames: 3,
            ticket,
        });
    } else {
        request_capture(world, target, ticket);
    }
    Ok(json!({"ticket":ticket}))
}

#[derive(Resource, Default)]
struct Offscreen(Option<Redirect>);

struct Redirect {
    id: Entity,
    original: RenderTarget,
    temporary: RenderTarget,
    frames: u8,
    ticket: u64,
}

fn advance_offscreen(world: &mut World) {
    let Some(mut pending) = world.resource_mut::<Offscreen>().0.take() else {
        return;
    };
    if pending.frames == 0 {
        if let Some(mut target) = world.get_mut::<RenderTarget>(pending.id) {
            if target.as_image() == pending.temporary.as_image() {
                *target = pending.original;
            }
        }
        return;
    }
    pending.frames -= 1;
    if pending.frames == 0 {
        request_capture(world, pending.temporary.clone(), pending.ticket);
    }
    world.resource_mut::<Offscreen>().0 = Some(pending);
}

fn request_capture(world: &mut World, target: RenderTarget, ticket: u64) {
    world.spawn(Screenshot(target)).observe(
        move |event: On<ScreenshotCaptured>, mut capture: ResMut<Capture>| {
            if capture.ticket != ticket {
                return;
            }
            capture.result = Some((|| {
                let rgb = event
                    .image
                    .clone()
                    .try_into_dynamic()
                    .map_err(|e| e.to_string())?
                    .to_rgb8();
                let mut bytes = Cursor::new(Vec::new());
                rgb.write_to(&mut bytes, png_image::ImageFormat::Png)
                    .map_err(|e| e.to_string())?;
                Ok((
                    STANDARD.encode(bytes.into_inner()),
                    rgb.as_raw().iter().all(|v| *v == 0),
                ))
            })());
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::system::RunSystemOnce;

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
            .insert_resource(TimeUpdateStrategy::ManualDuration(
                core::time::Duration::from_millis(20),
            ))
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
            core::time::Duration::from_millis(60)
        );
    }
}
