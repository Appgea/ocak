//! Fewer, longer render passes for graphics chips that draw in tiles.

use crate::{
    core_2d::{
        main_opaque_pass_2d, main_transparent_pass_2d, AlphaMask2d, Opaque2d, Transparent2d,
    },
    core_3d::{main_opaque_pass_3d, main_transparent_pass_3d},
    mip_generation::experimental::depth::late_downsample_depth,
    oit::{resolve::node::oit_resolve, OrderIndependentTransparencySettings},
    prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    schedule::Core2d,
    tonemapping::{tonemapping, Tonemapping},
    upscaling::upscaling,
};
use bevy_app::{App, Plugin, SubApp};
use bevy_camera::{
    Camera3d, Camera3dDepthLoadOp, CameraOutputMode, ClearColorConfig, CompositingSpace,
};
use bevy_ecs::{
    component::ComponentId,
    entity::EntityHashSet,
    prelude::*,
    schedule::{InternedScheduleLabel, ScheduleLabel, Schedules},
    system::SystemAccess,
};
use bevy_log::debug;
use bevy_platform::collections::HashMap;
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    camera::ExtractedCamera,
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    occlusion_culling::OcclusionCulling,
    render_phase::{ViewBinnedRenderPhases, ViewSortedRenderPhases},
    render_resource::{TextureFormat, TextureUsages},
    view::{ExtractedView, ResolvedCompositingSpace, ViewDepthStencilTexture, ViewTarget},
    Render, RenderApp, RenderSystems,
};
use bevy_utils::prelude::ShortName;
use core::any::TypeId;

/// Put this on a [`Camera3d`] or [`Camera2d`](bevy_camera::Camera2d) to draw what follows directly
/// on each other in one render pass. The picture stays the same, only the last bit of a color can be
/// rounded in another way. Off by default.
///
/// The graphics chip of a phone draws in tiles. Every pass that keeps a target and hands it to the
/// next one copies the whole target to memory and back. With this component:
///
/// * the transparent phase is drawn in the opaque pass, and the depth is not kept after it. Where
///   the chip can do it, the depth has no memory outside the chip at all;
/// * the last step of the bloom, which adds it to the picture, is done in the tonemapping pass;
/// * the UI is drawn in the tonemapping pass;
/// * this pass draws into the output of the camera, and not into a texture that is copied to the
///   output after it;
/// * a 2D camera that shows nothing but UI has only the UI pass.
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
/// For the bloom: a viewport, a bloom with another scale than 1, or any system that works on the
/// picture between the bloom and tonemapping.
///
/// For the UI: FXAA, SMAA, contrast adaptive sharpening, or any other system that runs between
/// tonemapping and the UI.
///
/// For the output: a viewport, a second camera with the same target, a [`CameraOutputMode`] that
/// blends, [`ClearColorConfig::None`], an output that cannot blend linear colors, or any system that
/// works on the picture after tonemapping, like FXAA. A system of your own always splits the passes, unless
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
    /// [`tonemapping`] adds the bloom to the picture, see
    /// [`AddedBloom`](crate::tonemapping::AddedBloom).
    pub bloom: EntityHashSet,
    /// [`tonemapping`] leaves its work to the UI pass.
    pub tonemapping: EntityHashSet,
    /// Tonemapping and the UI draw into the output of the view, not into its main texture. If one
    /// of them did so, nothing is left for [`upscaling`]. This is known from
    /// [`RenderSystems::Queue`] on, because the pipelines need the format of the output.
    pub output: EntityHashSet,
    /// The main passes are left out, as they are empty. The main texture is not even cleared: its
    /// clear color goes into the output.
    pub empty: EntityHashSet,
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

/// Whether nobody besides `except` looks at the component `T` of `view` after the system `from`.
fn is_unread<T: Component>(
    world: &World,
    schedule: InternedScheduleLabel,
    view: Entity,
    from: TypeId,
    except: TypeId,
) -> bool {
    let (Some(component), Some(Ok(systems))) = (
        world.component_id::<T>(),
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
                id == except || !reads(system.access(), component) || !is_active(world, id, view);
            if !unread {
                let system = system.system().name();
                debug!("{system} reads {} of {view}", ShortName::of::<T>());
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
            && is_unread::<ViewDepthStencilTexture>(
                world_ref,
                camera.schedule,
                view,
                opaque,
                transparent,
            )
        {
            main.insert(view);
        }
    }
    let mut joined = world.resource_mut::<JoinedViews>();
    joined.main = main;
    joined.tonemapping.clear();
}

/// Chooses the views that draw into their output from tonemapping on.
pub fn join_output(
    world: &mut World,
    views: &mut QueryState<
        (
            Entity,
            &ExtractedCamera,
            &ViewTarget,
            Option<&ResolvedCompositingSpace>,
        ),
        (With<JoinedPasses>, With<Tonemapping>),
    >,
    cameras: &mut QueryState<&ExtractedCamera>,
) {
    let [from, to] = [tonemapping.system_type_id(), upscaling.system_type_id()];
    views.update_archetypes(world);
    cameras.update_archetypes(world);
    let world_ref = &*world;
    let output = views
        .iter_manual(world_ref)
        .filter(|(view, camera, target, space)| {
            target.out_texture_view_format().is_some_and(blends_linear)
                && matches!(
                    ResolvedCompositingSpace::space(*space),
                    None | Some(CompositingSpace::Linear)
                )
                && fills_output_alone(camera, cameras.iter_manual(world_ref))
                && nothing_between(world_ref, camera.schedule, *view, from, to)
                && is_unread::<ViewTarget>(world_ref, camera.schedule, *view, to, to)
        })
        .map(|(view, ..)| view)
        .collect();
    world.resource_mut::<JoinedViews>().output = output;
}

/// Whether colors that are drawn over each other mix in this format as they do in the main texture.
fn blends_linear(format: TextureFormat) -> bool {
    format.is_srgb() || format == TextureFormat::Rgba16Float
}

/// Whether `camera` writes every pixel of its output, and nobody else among `cameras` does anything
/// with this output or with the picture in the main texture.
fn fills_output_alone<'a>(
    camera: &ExtractedCamera,
    cameras: impl Iterator<Item = &'a ExtractedCamera>,
) -> bool {
    let replaces_output = matches!(
        camera.output_mode,
        CameraOutputMode::Write {
            blend_state: None,
            ..
        }
    );
    // This one starts with the picture of the last frame.
    let is_cleared = !matches!(camera.clear_color, ClearColorConfig::None);
    replaces_output
        && is_cleared
        && camera.viewport.is_none()
        && cameras
            .filter(|other| other.target == camera.target)
            .count()
            == 1
}

/// Chooses the views whose main passes are left out.
fn leave_out_empty_main_passes(
    world: &mut World,
    views: &mut QueryState<(Entity, &ExtractedCamera, &ExtractedView), With<JoinedPasses>>,
) {
    let [from, to] = [
        main_transparent_pass_2d.system_type_id(),
        upscaling.system_type_id(),
    ];
    views.update_archetypes(world);
    let world_ref = &*world;
    let joined = world_ref.resource::<JoinedViews>();
    let (Some(opaque), Some(alpha_mask), Some(transparent)) = (
        world_ref.get_resource::<ViewBinnedRenderPhases<Opaque2d>>(),
        world_ref.get_resource::<ViewBinnedRenderPhases<AlphaMask2d>>(),
        world_ref.get_resource::<ViewSortedRenderPhases<Transparent2d>>(),
    ) else {
        return;
    };
    let empty = views
        .iter_manual(world_ref)
        .filter(|(view, camera, extracted_view)| {
            let phase = &extracted_view.retained_view_entity;
            camera.schedule == Core2d.intern()
                && joined.main.contains(view)
                && joined.output.contains(view)
                && opaque.get(phase).is_some_and(|phase| phase.is_empty())
                && alpha_mask.get(phase).is_some_and(|phase| phase.is_empty())
                && transparent
                    .get(phase)
                    .is_some_and(|phase| phase.items.is_empty())
                && nothing_between(world_ref, camera.schedule, *view, from, to)
        })
        .map(|(view, ..)| view)
        .collect();
    world.resource_mut::<JoinedViews>().empty = empty;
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
            (
                join_output
                    .after(RenderSystems::PrepareViews)
                    .before(RenderSystems::Queue)
                    .run_if(any_joined_passes),
                (join_main_passes, leave_out_empty_main_passes)
                    .chain()
                    .after(RenderSystems::PhaseSort)
                    .before(RenderSystems::Prepare)
                    .run_if(any_joined_passes),
            ),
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
    !views.is_empty()
        || !joined.main.is_empty()
        || !joined.bloom.is_empty()
        || !joined.tonemapping.is_empty()
        || !joined.output.is_empty()
        || !joined.empty.is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::Core3d;
    use bevy_camera::{NormalizedRenderTarget, Viewport};
    use bevy_ecs::system::RunSystemOnce;
    use bevy_math::{FloatOrd, Mat4, UVec4};
    use bevy_render::{
        batching::gpu_preprocessing::GpuPreprocessingMode,
        render_phase::{DrawFunctionId, PhaseItemExtraIndex},
        render_resource::{BlendState, CachedRenderPipelineId},
        sync_world::MainEntity,
        view::RetainedViewEntity,
    };
    use bevy_transform::components::GlobalTransform;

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

    fn read_fog(_: Query<&Fog>) {}

    #[test]
    fn later_readers_of_a_component_are_found() {
        let mut app = SubApp::new();
        let view = app.world_mut().spawn(Fog).id();
        let is_unread_after =
            |app: &SubApp, from| is_unread::<Fog>(app.world(), Passes.intern(), view, from, from);

        app.add_systems(Passes, (opaque, read_fog, transparent).chain());
        app.world_mut().run_schedule(Passes);
        assert!(!is_unread_after(&app, opaque.system_type_id()));
        assert!(is_unread_after(&app, read_fog.system_type_id()));
        assert!(is_unread_after(&app, transparent.system_type_id()));

        idle_unless(&mut app, read_fog, |_, _| false);
        assert!(is_unread_after(&app, opaque.system_type_id()));
    }

    #[test]
    fn only_a_camera_alone_on_its_output_fills_it() {
        let camera = |change: fn(&mut ExtractedCamera)| {
            let mut camera = extracted_camera();
            change(&mut camera);
            camera
        };
        let plain = camera(|_| {});
        let elsewhere = camera(|camera| {
            camera.target = Some(NormalizedRenderTarget::None {
                width: 1,
                height: 1,
            });
        });
        assert!(fills_output_alone(&plain, [&plain, &elsewhere].into_iter()));
        assert!(!fills_output_alone(&plain, [&plain, &plain].into_iter()));

        for camera in [
            camera(|camera| camera.clear_color = ClearColorConfig::None),
            camera(|camera| camera.output_mode = CameraOutputMode::Skip),
            camera(|camera| {
                camera.output_mode = CameraOutputMode::Write {
                    blend_state: Some(BlendState::ALPHA_BLENDING),
                    clear_color: ClearColorConfig::Default,
                };
            }),
            camera(|camera| camera.viewport = Some(Viewport::default())),
        ] {
            assert!(!fills_output_alone(&camera, [&camera].into_iter()));
        }
    }

    #[test]
    fn a_2d_camera_that_shows_only_ui_has_no_main_passes() {
        let mut app = SubApp::new();
        app.init_resource::<JoinedViews>()
            .init_resource::<ViewBinnedRenderPhases<Opaque2d>>()
            .init_resource::<ViewBinnedRenderPhases<AlphaMask2d>>()
            .init_resource::<ViewSortedRenderPhases<Transparent2d>>()
            .add_schedule(Core2d::base_schedule())
            .add_systems(
                Core2d,
                (main_opaque_pass_2d, main_transparent_pass_2d, upscaling).chain(),
            );
        let world = app.world_mut();
        world.schedule_scope(Core2d, |world, schedule| {
            schedule.initialize(world).unwrap();
        });

        let mut spawn = |subview, has_sprite: bool| {
            let phase =
                RetainedViewEntity::new(MainEntity::from(Entity::PLACEHOLDER), None, subview);
            let mode = GpuPreprocessingMode::None;
            world
                .resource_mut::<ViewBinnedRenderPhases<Opaque2d>>()
                .prepare_for_new_frame(phase, mode);
            world
                .resource_mut::<ViewBinnedRenderPhases<AlphaMask2d>>()
                .prepare_for_new_frame(phase, mode);
            let mut phases = world.resource_mut::<ViewSortedRenderPhases<Transparent2d>>();
            phases.prepare_for_new_frame(phase);
            if has_sprite {
                phases.get_mut(&phase).unwrap().add_transient(sprite());
            }
            let camera = ExtractedCamera {
                schedule: Core2d.intern(),
                ..extracted_camera()
            };
            let view = ExtractedView {
                retained_view_entity: phase,
                clip_from_view: Mat4::IDENTITY,
                world_from_view: GlobalTransform::IDENTITY,
                clip_from_world: None,
                target_format: TextureFormat::Rgba8UnormSrgb,
                viewport: UVec4::ONE,
                color_grading: Default::default(),
                invert_culling: false,
            };
            world.spawn((camera, view, JoinedPasses)).id()
        };
        let empty = spawn(0, false);
        let full = spawn(1, true);
        let drawn_apart = spawn(2, false);

        let mut joined = world.resource_mut::<JoinedViews>();
        joined.main.extend([empty, full, drawn_apart]);
        joined.output.extend([empty, full]);
        world.run_system_once(leave_out_empty_main_passes).unwrap();

        let left_out = &world.resource::<JoinedViews>().empty;
        assert_eq!(left_out.iter().copied().collect::<Vec<_>>(), [empty]);
    }

    fn sprite() -> Transparent2d {
        Transparent2d {
            sort_key: FloatOrd(0.0),
            entity: (Entity::PLACEHOLDER, Entity::PLACEHOLDER.into()),
            pipeline: CachedRenderPipelineId::INVALID,
            draw_function: DrawFunctionId(0),
            batch_range: 0..1,
            extracted_index: 0,
            extra_index: PhaseItemExtraIndex::None,
            indexed: false,
        }
    }

    fn extracted_camera() -> ExtractedCamera {
        ExtractedCamera {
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
        }
    }

    fn camera() -> impl Bundle {
        (extracted_camera(), Camera3d::default(), JoinedPasses)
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
