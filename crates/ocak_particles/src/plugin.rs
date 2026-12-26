use crate::{
    haze::{Offsets, Resolve},
    light::drive_lights,
    Atlas, Emitter, Lights, ParticlePipelines, ParticlePool, PipelineKey, PoolKey, Targets, View,
};
use bevy::{
    camera::Camera3d,
    core_pipeline::{joined_passes::idle_unless, Core3d, Core3dSystems},
    light::{GlobalAmbientLight, PointLight},
    prelude::*,
    render::{
        camera::ExtractedCamera,
        diagnostic::RecordDiagnostics,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, ViewDepthStencilTexture, ViewTarget},
        Extract, ExtractSchedule, GpuResourceAppExt, RenderApp,
    },
};
use std::{
    collections::{HashMap, HashSet},
    f32::consts::PI,
    sync::Arc,
};

/// Attach to a 3D camera with MSAA off. The plugin enables depth sampling.
#[derive(Component)]
pub struct ParticleCamera;

/// World-space effects can move with an entity. Increase burst_total to emit once.
#[derive(Component)]
#[require(Transform, Visibility)]
pub struct ParticleEffect {
    pub emitter: Emitter,
    pub burst_total: u32,
}

pub struct ParticlePlugin;
impl Plugin for ParticlePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostUpdate, enable_depth)
            .add_systems(Update, drive_lights);
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            idle_unless(render, draw, |world, view| {
                let scene = world.resource::<Scene>();
                !scene.effects.is_empty()
                    && world.get::<ExtractedView>(view).is_some_and(|v| {
                        scene
                            .cameras
                            .contains(&v.retained_view_entity.main_entity.id())
                    })
            });
            render
                .init_resource::<Scene>()
                .init_gpu_resource::<Pools>()
                .add_systems(ExtractSchedule, extract)
                .add_systems(
                    Core3d,
                    draw.after(Core3dSystems::MainPass)
                        .before(Core3dSystems::EarlyPostProcess),
                );
        }
    }
}

fn enable_depth(
    mut cameras: Query<
        &mut Camera3d,
        (
            With<ParticleCamera>,
            Or<(Added<ParticleCamera>, Changed<Camera3d>)>,
        ),
    >,
) {
    for mut camera in &mut cameras {
        let usage = wgpu::TextureUsages::from(camera.depth_texture_usages);
        if !usage.contains(wgpu::TextureUsages::TEXTURE_BINDING) {
            camera.depth_texture_usages = (usage | wgpu::TextureUsages::TEXTURE_BINDING).into();
        }
    }
}

struct SceneLight {
    position: Vec3,
    range: f32,
    /// Colour times candela over pi, before exposure.
    radiance: Vec3,
}

#[derive(Resource, Default)]
struct Scene {
    cameras: HashSet<Entity>,
    effects: Vec<(Entity, Emitter, u32)>,
    lights: Vec<SceneLight>,
    dt: f32,
    sun_dir: Vec3,
    sun: Vec3,
    ambient: Vec3,
}

struct PoolEntry {
    pool: ParticlePool,
    burst_seen: u32,
    drawn: bool,
    format: wgpu::TextureFormat,
}

#[derive(Resource, Default)]
struct Pools {
    pipelines: HashMap<PipelineKey, Arc<ParticlePipelines>>,
    pools: HashMap<(Entity, Entity), PoolEntry>,
    atlases: HashMap<Option<(crate::FlipbookKind, u32, u32)>, Arc<Atlas>>,
    haze: HashMap<Entity, Offsets>,
    resolve: HashMap<wgpu::TextureFormat, Resolve>,
}

fn extract(
    cameras: Extract<Query<Entity, With<ParticleCamera>>>,
    effects: Extract<
        Query<(
            Entity,
            &ParticleEffect,
            &GlobalTransform,
            &InheritedVisibility,
        )>,
    >,
    suns: Extract<Query<(&DirectionalLight, &GlobalTransform, &InheritedVisibility)>>,
    points: Extract<Query<(&PointLight, &GlobalTransform, &InheritedVisibility)>>,
    ambient: Extract<Option<Res<GlobalAmbientLight>>>,
    time: Extract<Res<Time>>,
    mut scene: ResMut<Scene>,
    mut pools: ResMut<Pools>,
) {
    scene.cameras.clear();
    scene.cameras.extend(cameras.iter());
    scene.dt = time.delta_secs();
    scene.effects.clear();
    for (entity, effect, transform, visible) in &effects {
        if !visible.get() {
            continue;
        }
        let mut e = effect.emitter.clone();
        e.origin = transform
            .transform_point(Vec3::from_array(e.origin))
            .to_array();
        e.velocity = (transform.rotation() * Vec3::from_array(e.velocity)).to_array();
        scene.effects.push((entity, e, effect.burst_total));
    }
    // Colour first, then additive, then haze, which bends everything drawn before it.
    scene
        .effects
        .sort_by_key(|(id, e, _)| (e.distort > 0., e.emissive, *id));
    pools.pools.retain(|(camera, effect), slot| {
        // Hidden effects and inactive cameras may stop drawing indefinitely.
        // Release their old depth textures without restarting the simulation.
        if !std::mem::take(&mut slot.drawn) {
            slot.pool.bindings = None;
        }
        scene.cameras.contains(camera) && effects.contains(*effect)
    });
    let cameras = std::mem::take(&mut scene.cameras);
    pools.haze.retain(|camera, _| cameras.contains(camera));
    scene.cameras = cameras;
    scene.sun = Vec3::ZERO;
    scene.sun_dir = Vec3::Y;
    if let Some((sun, transform, _)) = suns
        .iter()
        .filter(|(_, _, visible)| visible.get())
        .max_by(|a, b| a.0.illuminance.total_cmp(&b.0.illuminance))
    {
        scene.sun_dir = *transform.back();
        scene.sun = sun.color.to_linear().to_vec3() * sun.illuminance / PI;
    }
    scene.ambient = ambient.as_ref().map_or(Vec3::ZERO, |light| {
        light.color.to_linear().to_vec3() * light.brightness
    });
    scene.lights.clear();
    scene.lights.extend(
        points
            .iter()
            .filter(|(l, _, visible)| visible.get() && l.intensity > 0.)
            .map(|(l, t, _)| SceneLight {
                position: t.translation(),
                range: l.range,
                radiance: l.color.to_linear().to_vec3() * l.intensity / (4. * PI) / PI,
            }),
    );
}

/// The three lights that matter most at `at`, scaled to the camera's exposure.
fn nearest_lights(scene: &Scene, at: Vec3, exposure: f32) -> Lights {
    let mut ranked: [Option<(f32, &SceneLight)>; 3] = [None; 3];
    for l in &scene.lights {
        let d2 = l.position.distance_squared(at) + 0.25;
        let score = l.radiance.max_element() / d2;
        if let Some(slot) = ranked
            .iter()
            .position(|prev| prev.is_none_or(|(s, _)| score.total_cmp(&s).is_gt()))
        {
            ranked[slot..].rotate_right(1);
            ranked[slot] = Some((score, l));
        }
    }
    let mut lights = Lights::default();
    for (slot, (_, l)) in ranked.into_iter().flatten().enumerate() {
        lights.position[slot] = l.position.extend(l.range).to_array();
        lights.color[slot] = (l.radiance * exposure).extend(0.).to_array();
        lights.count += 1;
    }
    lights
}

fn draw(
    query: ViewQuery<(
        &ExtractedView,
        &ExtractedCamera,
        &ViewTarget,
        &ViewDepthStencilTexture,
    )>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    scene: Res<Scene>,
    mut pools: ResMut<Pools>,
    mut ctx: RenderContext,
) {
    let (view, camera, target, depth) = query.into_inner();
    let entity = view.retained_view_entity.main_entity.id();
    if !scene.cameras.contains(&entity)
        || depth.texture().sample_count() != 1
        || scene.effects.is_empty()
    {
        return;
    }
    let transform = view.world_from_view;
    let clip = view
        .clip_from_world
        .unwrap_or_else(|| view.clip_from_view * transform.to_matrix().inverse());
    let params = View {
        clip_from_world: clip.to_cols_array_2d(),
        world_from_clip: clip.inverse().to_cols_array_2d(),
        right: transform.right().extend(0.).to_array(),
        up: transform.up().extend(0.).to_array(),
        sun_direction: scene.sun_dir.extend(0.).to_array(),
        sunlight: (scene.sun * camera.exposure).extend(0.).to_array(),
        ambient: (scene.ambient * camera.exposure).extend(0.).to_array(),
    };
    // A pure depth texture already owns a cached default view. Combined
    // attachments must expose the depth aspect alone to particle shaders.
    let depth_view = if depth.texture().format().has_stencil_aspect() {
        let Some(view) = depth.attachment.depth_stencil_views().depth_only_view() else {
            return;
        };
        view
    } else {
        &depth.attachment.texture.default_view
    };
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(ctx.command_encoder(), "particles");
    let format = target.main_texture_format();
    let size = (
        target.main_texture().width(),
        target.main_texture().height(),
    );
    let pools = &mut *pools;
    let mut haze_span = None;
    let mut haze_used = false;
    for (id, e, burst) in &scene.effects {
        let key = PoolKey::of(e);
        if key.haze && !haze_used {
            haze_used = true;
            haze_span = Some(diagnostics.time_span(ctx.command_encoder(), "particle_haze"));
            let offsets = pools
                .haze
                .entry(entity)
                .or_insert_with(|| Offsets::new(device.wgpu_device(), size.0, size.1));
            if offsets.size() != size {
                *offsets = Offsets::new(device.wgpu_device(), size.0, size.1);
            }
            offsets.clear(ctx.command_encoder());
        }
        let book = e.flipbook;
        let create = |pools: &mut Pools| {
            let atlas = pools
                .atlases
                .entry(book.map(|b| b.key()))
                .or_insert_with(|| {
                    Arc::new(Atlas::new(device.wgpu_device(), &queue, book.as_ref()))
                })
                .clone();
            let program = PipelineKey::new(format, key);
            let pipelines = pools
                .pipelines
                .entry(program)
                .or_insert_with(|| Arc::new(ParticlePipelines::new(device.wgpu_device(), program)))
                .clone();
            PoolEntry {
                pool: ParticlePool::with_pipelines(device.wgpu_device(), key, atlas, pipelines),
                burst_seen: 0,
                drawn: false,
                format,
            }
        };
        if !pools.pools.contains_key(&(entity, *id)) {
            let entry = create(pools);
            pools.pools.insert((entity, *id), entry);
        }
        if pools
            .pools
            .get(&(entity, *id))
            .is_some_and(|s| s.format != format || s.pool.key != key)
        {
            let entry = create(pools);
            pools.pools.insert((entity, *id), entry);
        }
        let lights = if key.sorted() && !scene.lights.is_empty() {
            nearest_lights(
                &scene,
                Vec3::from_array(e.volume_bounds().0),
                camera.exposure,
            )
        } else {
            Lights::default()
        };
        let slot = pools.pools.get_mut(&(entity, *id)).unwrap();
        let targets = Targets {
            color: target.main_texture_view(),
            depth: depth_view,
            haze: pools.haze.get(&entity).map(|o| &o.view),
        };
        slot.pool.frame(
            device.wgpu_device(),
            &queue,
            ctx.command_encoder(),
            &targets,
            params,
            &lights,
            e,
            scene.dt,
            burst.wrapping_sub(slot.burst_seen),
            None,
        );
        slot.burst_seen = *burst;
        slot.drawn = true;
    }
    if haze_used {
        let resolve = pools
            .resolve
            .entry(format)
            .or_insert_with(|| Resolve::new(device.wgpu_device(), format));
        let offsets = &pools.haze[&entity];
        let write = target.post_process_write();
        resolve.encode(
            device.wgpu_device(),
            ctx.command_encoder(),
            write.source,
            offsets,
            write.destination,
        );
    }
    if let Some(span) = haze_span {
        span.end(ctx.command_encoder());
    }
    span.end(ctx.command_encoder());
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::{
        camera::visibility::VisibilityPlugin,
        ecs::schedule::ScheduleLabel,
        mesh::skinning::SkinnedMeshInverseBindposes,
        render::{extract_plugin::ExtractPlugin, Render, RenderSystems},
    };

    fn scene_app() -> App {
        let mut app = App::new();
        app.init_resource::<Time>()
            .init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<SkinnedMeshInverseBindposes>>()
            .add_plugins((
                VisibilityPlugin,
                ExtractPlugin::<RenderApp>::new(
                    |_, _| {},
                    Render::base_schedule,
                    Render.intern(),
                    RenderSystems::ExtractCommands.intern(),
                    RenderSystems::PostCleanup.intern(),
                ),
                ParticlePlugin,
            ));
        app.sub_app_mut(RenderApp)
            .world_mut()
            .run_schedule(bevy::render::RenderStartup);
        app
    }

    fn frame(app: &mut App) -> &Scene {
        app.update();
        app.sub_app(RenderApp).world().resource::<Scene>()
    }

    #[test]
    fn fire_follows_its_parent_without_hiding_other_emitters() {
        let mut app = scene_app();
        let fire = crate::Preset::Fire.effect();
        let layers = fire.layers.len();
        let root = fire.spawn_in(app.world_mut(), Transform::default());
        let rain = crate::Preset::Rain.effect();
        rain.spawn_in(app.world_mut(), Transform::default());
        assert_eq!(frame(&mut app).effects.len(), layers + 1);
        app.world_mut().entity_mut(root).insert(Visibility::Hidden);
        let hidden = frame(&mut app);
        assert_eq!(hidden.effects.len(), 1);
        assert!(hidden.lights.is_empty());
        app.world_mut()
            .entity_mut(root)
            .insert(Visibility::Inherited);
        let visible = frame(&mut app);
        assert_eq!(visible.effects.len(), layers + 1);
        assert_eq!(visible.lights.len(), 1);
    }

    #[test]
    fn hidden_lights_do_not_shade_visible_smoke() {
        let mut app = scene_app();
        crate::Preset::Smoke
            .effect()
            .spawn_in(app.world_mut(), Transform::default());
        let room = app.world_mut().spawn(Visibility::Hidden).id();
        app.world_mut()
            .spawn((PointLight::default(), ChildOf(room)));
        app.world_mut()
            .spawn((DirectionalLight::default(), ChildOf(room)));
        let hidden = frame(&mut app);
        assert_eq!(hidden.sun, Vec3::ZERO);
        assert!(hidden.lights.is_empty());
        app.world_mut().entity_mut(room).insert(Visibility::Visible);
        let visible = frame(&mut app);
        assert_ne!(visible.sun, Vec3::ZERO);
        assert_eq!(visible.lights.len(), 1);
    }

    #[test]
    fn stronger_light_keeps_tied_neighbors_in_their_original_order() {
        let mut scene = Scene::default();
        for (i, strength) in [1., 1., 1., 1., 2.].into_iter().enumerate() {
            scene.lights.push(SceneLight {
                position: Vec3::ZERO,
                range: i as f32 + 1.,
                radiance: Vec3::splat(strength),
            });
        }
        let lights = nearest_lights(&scene, Vec3::ZERO, 0.25);
        assert_eq!(lights.position.map(|p| p[3]), [5., 1., 2.]);
        assert_eq!(lights.color.map(|c| c[0]), [0.5, 0.25, 0.25]);
    }
}
