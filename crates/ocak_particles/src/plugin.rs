use crate::{Emitter, ParticlePool, View};
use bevy::{
    camera::Camera3d,
    core_pipeline::{Core3d, Core3dSystems},
    light::GlobalAmbientLight,
    prelude::*,
    render::{
        camera::ExtractedCamera,
        diagnostic::RecordDiagnostics,
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ExtractedView, ViewDepthStencilTexture, ViewTarget},
        Extract, ExtractSchedule, RenderApp,
    },
};
use std::collections::{HashMap, HashSet};

/// Attach to a 3D camera with MSAA off. The plugin enables depth sampling.
#[derive(Component)]
pub struct ParticleCamera;

/// World-space effects can move with an entity. Increase burst_total to emit once.
#[derive(Component)]
#[require(Transform)]
pub struct ParticleEffect {
    pub emitter: Emitter,
    pub burst_total: u32,
}

pub struct ParticlePlugin;
impl Plugin for ParticlePlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostUpdate, enable_depth);
        if let Some(render) = app.get_sub_app_mut(RenderApp) {
            render
                .init_resource::<Scene>()
                .init_resource::<Pools>()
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

#[derive(Resource, Default)]
struct Scene {
    cameras: HashSet<Entity>,
    effects: Vec<(Entity, Emitter, u32)>,
    dt: f32,
    sun_dir: Vec3,
    sun: Vec3,
    ambient: Vec3,
}

struct PoolEntry {
    pool: ParticlePool,
    burst_seen: u32,
    format: wgpu::TextureFormat,
}

#[derive(Resource, Default)]
struct Pools(HashMap<(Entity, Entity), PoolEntry>);

fn extract(
    cameras: Extract<Query<Entity, With<ParticleCamera>>>,
    effects: Extract<Query<(Entity, &ParticleEffect, &GlobalTransform)>>,
    suns: Extract<Query<(&DirectionalLight, &GlobalTransform)>>,
    ambient: Extract<Option<Res<GlobalAmbientLight>>>,
    time: Extract<Res<Time>>,
    mut scene: ResMut<Scene>,
    mut pools: ResMut<Pools>,
) {
    scene.cameras.clear();
    scene.cameras.extend(cameras.iter());
    scene.dt = time.delta_secs();
    scene.effects.clear();
    for (entity, effect, transform) in &effects {
        let mut e = effect.emitter.clone();
        e.origin = transform
            .transform_point(Vec3::from_array(e.origin))
            .to_array();
        e.velocity = (transform.rotation() * Vec3::from_array(e.velocity)).to_array();
        scene.effects.push((entity, e, effect.burst_total));
    }
    scene.effects.sort_by_key(|(id, e, _)| (e.emissive, *id));
    pools
        .0
        .retain(|(camera, effect), _| scene.cameras.contains(camera) && effects.contains(*effect));
    scene.sun = Vec3::ZERO;
    scene.sun_dir = Vec3::Y;
    if let Some((sun, transform)) = suns
        .iter()
        .max_by(|a, b| a.0.illuminance.total_cmp(&b.0.illuminance))
    {
        scene.sun_dir = *transform.back();
        scene.sun = sun.color.to_linear().to_vec3() * sun.illuminance / std::f32::consts::PI;
    }
    scene.ambient = ambient.as_ref().map_or(Vec3::ZERO, |light| {
        light.color.to_linear().to_vec3() * light.brightness
    });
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
    let depth_view = depth.texture().create_view(&Default::default());
    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();
    let span = diagnostics.time_span(ctx.command_encoder(), "particles");
    for (id, e, burst) in &scene.effects {
        let format = target.main_texture_format();
        let create = || PoolEntry {
            pool: ParticlePool::new(device.wgpu_device(), format, e),
            burst_seen: 0,
            format,
        };
        let slot = pools.0.entry((entity, *id)).or_insert_with(create);
        if slot.format != format
            || slot.pool.capacity != e.capacity
            || slot.pool.points != e.points
            || slot.pool.sort.is_some() != (!e.emissive && !e.points)
        {
            *slot = create();
        }
        slot.pool.frame(
            device.wgpu_device(),
            &queue,
            ctx.command_encoder(),
            target.main_texture_view(),
            &depth_view,
            params,
            e,
            scene.dt,
            burst.wrapping_sub(slot.burst_seen),
            None,
        );
        slot.burst_seen = *burst;
    }
    span.end(ctx.command_encoder());
}

