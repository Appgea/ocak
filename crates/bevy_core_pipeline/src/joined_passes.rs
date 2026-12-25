//! Fewer, longer render passes for graphics chips that draw in tiles.

use crate::{
    core_2d::{main_opaque_pass_2d, main_transparent_pass_2d},
    core_3d::{main_opaque_pass_3d, main_transparent_pass_3d},
    mip_generation::experimental::depth::late_downsample_depth,
    oit::{resolve::node::oit_resolve, OrderIndependentTransparencySettings},
    prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
};
use bevy_app::{App, Plugin, SubApp};
use bevy_camera::{Camera3d, Camera3dDepthLoadOp};
use bevy_ecs::{
    component::ComponentId,
    entity::EntityHashSet,
    prelude::*,
    schedule::{InternedScheduleLabel, Schedules},
    system::SystemAccess,
};
use bevy_log::debug;
use bevy_platform::collections::HashMap;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    camera::ExtractedCamera,
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    occlusion_culling::OcclusionCulling,
    render_resource::TextureUsages,
    view::ViewDepthStencilTexture,
    Render, RenderApp, RenderSystems,
};
use core::any::TypeId;

/// Put this on a [`Camera3d`] or [`Camera2d`](bevy_camera::Camera2d) to draw what follows directly
/// on each other in one render pass. The picture stays the same, bit for bit. Off by default.
///
/// The graphics chip of a phone draws in tiles. Every pass that keeps a target and hands it to the
/// next one copies the whole target to memory and back. With this component:
///
/// * the transparent phase is drawn in the opaque pass, and the depth is not kept after it. Where
///   the chip can do it, the depth has no memory outside the chip at all;
/// * the UI is drawn in the tonemapping pass.
///
/// A camera goes back to separate passes by itself in every frame in which something needs the
/// state in between. For the main pass these are:
///
/// * any prepass (depth, normal, motion vector or deferred), as each of them writes the depth. With
///   it screen space ambient occlusion, screen space reflections, subsurface scattering, temporal
///   anti-aliasing and occlusion culling;
/// * a depth texture with any use besides drawing ([`Camera3d::depth_texture_usages`]), such as for
///   particles, or a depth that is loaded instead of cleared;
/// * an atmosphere, visible transmissive meshes, order independent transparency, volumetric fog,
///   depth of field, motion blur or wireframes;
/// * any other system that runs between the two passes, or that reads
///   [`ViewDepthStencilTexture`] after them.
///
/// For the UI: FXAA, SMAA, contrast adaptive sharpening, or any other system that runs between
/// tonemapping and the UI. A system of your own always splits the passes, unless
/// [`idle_unless`] says when it does nothing.
#[derive(Component, ExtractComponent, Reflect, Clone, Copy, Debug, Default)]
#[reflect(Component, Default, Clone)]
#[extract_app(RenderApp)]
pub struct JoinedPasses;

/// Which views draw joined passes in this frame.
#[derive(Resource, Default)]
pub struct JoinedViews {
    /// The transparent phase is drawn in the opaque pass, and nobody sees the depth after it.
    pub main: EntityHashSet,
    /// [`tonemapping`](crate::tonemapping::tonemapping) leaves its work to the UI pass.
    pub tonemapping: EntityHashSet,
}

/// Every prepass writes the depth, also the ones without [`DepthPrepass`].
type AnyPrepass = AnyOf<(
    &'static DepthPrepass,
    &'static NormalPrepass,
    &'static MotionVectorPrepass,
    &'static DeferredPrepass,
)>;

type IsActive = fn(&World, Entity) -> bool;

/// What is known about the systems of the camera schedules, see [`idle_unless`].
#[derive(Resource, Default)]
struct KnownSystems(HashMap<TypeId, IsActive>);

/// Tells [`JoinedPasses`] that `system` does nothing for a view unless `is_active` says so. It is
/// asked after [`RenderSystems::PhaseSort`], with the render world and the view.
///
/// Ask for a component that is in the render world while the system works. Many settings are
/// extracted as another type, and the settings themselves are never there.
pub fn idle_unless<M>(
    render_app: &mut SubApp,
    system: impl IntoSystem<(), (), M>,
    is_active: IsActive,
) {
    render_app
        .world_mut()
        .get_resource_or_init::<KnownSystems>()
        .0
        .insert(system.system_type_id(), is_active);
}

/// Whether nothing happens to `view` between the systems `from` and `to` of a camera schedule.
pub fn nothing_between(
    world: &World,
    schedule: InternedScheduleLabel,
    view: Entity,
    from: TypeId,
    to: TypeId,
) -> bool {
    // A schedule that never ran has no order yet.
    let Some(Ok(systems)) = world
        .get_resource::<Schedules>()
        .and_then(|schedules| schedules.get(schedule))
        .map(Schedule::systems)
    else {
        return false;
    };
    let mut inside = false;
    for (_, system) in systems {
        let id = (**system).system_type();
        if id == to {
            return inside;
        }
        if inside && is_active(world, id, view) {
            debug!("{} keeps the passes of {view} apart", system.name());
            return false;
        }
        inside |= id == from;
    }
    false
}

/// Whether nobody besides `except` looks at the depth of `view` after the system `from`.
fn depth_is_unread(
    world: &World,
    schedule: InternedScheduleLabel,
    view: Entity,
    from: TypeId,
    except: TypeId,
) -> bool {
    let (Some(depth), Some(Ok(systems))) = (
        world.component_id::<ViewDepthStencilTexture>(),
        world
            .get_resource::<Schedules>()
            .and_then(|schedules| schedules.get(schedule))
            .map(Schedule::systems_with_access),
    ) else {
        return false;
    };
    systems
        .skip_while(|(_, system)| (**system.system()).system_type() != from)
        .skip(1)
        .all(|(_, system)| {
            let id = (**system.system()).system_type();
            let unread =
                id == except || !reads(system.access(), depth) || !is_active(world, id, view);
            if !unread {
                debug!("{} reads the depth of {view}", system.system().name());
            }
            unread
        })
}

fn reads(access: &SystemAccess, component: ComponentId) -> bool {
    match access {
        SystemAccess::None => false,
        SystemAccess::Shared(access) => access.combined_access().has_read(component),
        SystemAccess::Exclusive => true,
    }
}

fn is_active(world: &World, system: TypeId, view: Entity) -> bool {
    world
        .get_resource::<KnownSystems>()
        .and_then(|known| known.0.get(&system))
        .is_none_or(|is_active| is_active(world, view))
}

/// Chooses the views whose main passes are joined.
pub fn join_main_passes(
    world: &mut World,
    cameras: &mut QueryState<(
        Entity,
        &ExtractedCamera,
        Option<&Camera3d>,
        Option<AnyPrepass>,
        Has<JoinedPasses>,
    )>,
) {
    let systems = [
        (
            main_opaque_pass_3d.system_type_id(),
            main_transparent_pass_3d.system_type_id(),
        ),
        (
            main_opaque_pass_2d.system_type_id(),
            main_transparent_pass_2d.system_type_id(),
        ),
    ];
    let mut main = EntityHashSet::default();
    cameras.update_archetypes(world);
    let world_ref = &*world;
    // A camera that loads the depth of another one needs it kept.
    let depth_is_loaded = cameras.iter_manual(world_ref).any(|(_, _, camera_3d, ..)| {
        camera_3d.is_some_and(|c| matches!(c.depth_load_op, Camera3dDepthLoadOp::Load))
    });
    for (view, camera, camera_3d, prepass, wanted) in cameras.iter_manual(world_ref) {
        let depth_is_sampled = camera_3d.is_some_and(|c| {
            TextureUsages::from(c.depth_texture_usages) != TextureUsages::RENDER_ATTACHMENT
        });
        if !wanted || prepass.is_some() || depth_is_sampled || depth_is_loaded {
            continue;
        }
        let (opaque, transparent) = systems[usize::from(camera_3d.is_none())];
        if nothing_between(world_ref, camera.schedule, view, opaque, transparent)
            && depth_is_unread(world_ref, camera.schedule, view, opaque, transparent)
        {
            main.insert(view);
        }
    }
    let mut joined = world.resource_mut::<JoinedViews>();
    joined.main = main;
    joined.tonemapping.clear();
}

/// Lets [`JoinedPasses`] join passes.
pub struct JoinedPassesPlugin;

impl Plugin for JoinedPassesPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(ExtractComponentPlugin::<JoinedPasses>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app.init_resource::<JoinedViews>().add_systems(
            Render,
            join_main_passes
                .after(RenderSystems::PhaseSort)
                .before(RenderSystems::Prepare)
                .run_if(any_joined_passes),
        );
        idle_unless(render_app, oit_resolve, |world, view| {
            world
                .entity(view)
                .contains::<OrderIndependentTransparencySettings>()
        });
        idle_unless(render_app, late_downsample_depth, |world, view| {
            world.entity(view).contains::<OcclusionCulling>()
        });
    }
}

/// Whether a view asks for joined passes, or did in the last frame.
pub fn any_joined_passes(views: Query<(), With<JoinedPasses>>, joined: Res<JoinedViews>) -> bool {
    !views.is_empty() || !joined.main.is_empty() || !joined.tonemapping.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::Core3d;
    use bevy_ecs::{schedule::ScheduleLabel, system::RunSystemOnce};

    #[derive(ScheduleLabel, Clone, Copy, PartialEq, Eq, Debug, Hash)]
    struct Passes;

    #[derive(Component)]
    struct Fog;

    fn opaque() {}
    fn fog() {}
    fn transparent() {}

    fn is_joined(app: &SubApp, view: Entity) -> bool {
        nothing_between(
            app.world(),
            Passes.intern(),
            view,
            opaque.system_type_id(),
            transparent.system_type_id(),
        )
    }

    #[test]
    fn a_system_between_two_passes_keeps_them_apart_unless_it_is_known_to_be_idle() {
        let mut app = SubApp::new();
        let clear = app.world_mut().spawn_empty().id();
        let foggy = app.world_mut().spawn(Fog).id();

        app.add_systems(Passes, (opaque, transparent).chain());
        assert!(!is_joined(&app, clear), "the schedule has no order yet");
        app.world_mut().run_schedule(Passes);
        assert!(is_joined(&app, clear));

        app.add_systems(Passes, fog.after(opaque).before(transparent));
        app.world_mut().run_schedule(Passes);
        assert!(!is_joined(&app, clear), "nothing is known about the system");

        idle_unless(&mut app, fog, |world, view| {
            world.entity(view).contains::<Fog>()
        });
        assert!(is_joined(&app, clear));
        assert!(!is_joined(&app, foggy));
    }

    fn camera() -> impl Bundle {
        let camera = ExtractedCamera {
            target: None,
            physical_viewport_size: None,
            physical_target_size: None,
            viewport: None,
            schedule: Core3d.intern(),
            order: 0,
            output_mode: Default::default(),
            msaa_writeback: Default::default(),
            clear_color: Default::default(),
            sorted_camera_index_for_target: 0,
            exposure: 1.0,
            hdr: true,
        };
        (camera, Camera3d::default(), JoinedPasses)
    }

    #[test]
    fn every_prepass_keeps_the_main_passes_apart() {
        let mut app = SubApp::new();
        app.init_resource::<JoinedViews>()
            .add_schedule(Core3d::base_schedule())
            .add_systems(
                Core3d,
                (main_opaque_pass_3d, main_transparent_pass_3d).chain(),
            );
        let world = app.world_mut();
        world.schedule_scope(Core3d, |world, schedule| {
            schedule.initialize(world).unwrap();
        });

        let plain = world.spawn(camera()).id();
        world.spawn((camera(), DepthPrepass));
        world.spawn((camera(), NormalPrepass));
        world.spawn((camera(), MotionVectorPrepass));
        world.spawn((camera(), DeferredPrepass));
        world.run_system_once(join_main_passes).unwrap();

        let joined = &world.resource::<JoinedViews>().main;
        assert_eq!(joined.iter().copied().collect::<Vec<_>>(), [plain]);
    }
}
