mod kept;
mod queue;
#[cfg(feature = "raw_vulkan_init")]
pub mod raw_vulkan_init;
mod render_context;
mod render_device;
mod wgpu_wrapper;

pub(crate) use queue::BufferWrite;
pub use queue::RenderQueue;
pub use render_context::{
    CurrentView, FlushCommands, PendingCommandBuffers, RenderContext, RenderContextState, ViewQuery,
};
pub use render_device::*;

pub(crate) use wgpu_wrapper::wgpu_wrapper;

use crate::{
    settings::{RenderResources, WgpuSettings, WgpuSettingsPriority},
    sync_world::MainEntity,
    view::{screenshot::SubmitScreenshotCommandsState, ExtractedWindow, ViewTarget},
};
use bevy_camera::NormalizedRenderTarget;
use bevy_ecs::schedule::ScheduleLabel;
use bevy_ecs::{prelude::*, system::SystemState};
#[cfg(feature = "trace")]
use bevy_log::info_span;
use bevy_log::{debug, info, warn};
use bevy_render::camera::ExtractedCamera;
use bevy_window::RawHandleWrapperHolder;
use wgpu::{
    Adapter, AdapterInfo, Backends, DeviceType, ForceShaderModelToken, Instance, InstanceFlags,
    PowerPreference, RequestAdapterOptions, Trace,
};

/// Schedule label for the root render graph schedule. This schedule runs once per frame
/// in the [`render_system`] system and is responsible for driving the entire rendering process.
///
/// The default bevy render graph is executed as follows:
/// ```ignore
/// RenderApp (App)
///   Render (Schedule)
///     RenderSystems::Render (SystemSet)
///       render_system (System)
///         RenderGraph (Schedule)
///           camera_driver (System)
///             Core2d (Schedule)
///             Core3d (Schedule)
///             CUSTOM_PIPELINE (Schedule)
/// ```
#[derive(ScheduleLabel, Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct RenderGraph;

impl RenderGraph {
    pub fn base_schedule() -> Schedule {
        let mut schedule = Schedule::new(Self);
        schedule.configure_sets(
            (
                RenderGraphSystems::Begin,
                RenderGraphSystems::Render,
                RenderGraphSystems::Submit,
                RenderGraphSystems::Finish,
            )
                .chain_weak(),
        );
        schedule
    }
}

/// System sets for the root [`RenderGraph`] schedule.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum RenderGraphSystems {
    /// Runs before rendering. Used for per-frame setup.
    Begin,
    /// The main rendering phase.
    Render,
    /// Submits pending command buffers generated during [`RenderGraphSystems::Render`]
    Submit,
    /// Runs after rendering and submit. Used for per-frame finalization.
    Finish,
}

/// The main render system that drives the rendering process. This system runs the [`RenderGraph`]
/// schedule, runs any finalization commands like screenshot captures and GPU readbacks, and
/// calls present on swap chains that need to be presented.
pub fn render_system(
    world: &mut World,
    present_state: &mut SystemState<(
        Query<(&ViewTarget, &ExtractedCamera)>,
        Query<(MainEntity, &mut ExtractedWindow)>,
        Res<RenderQueue>,
    )>,
    screenshot_state: &mut SystemState<SubmitScreenshotCommandsState>,
) {
    #[cfg(feature = "trace")]
    let _span = info_span!("main_render_schedule").entered();

    // The first submission after the GPU has finished an earlier one cleans up after that one: command
    // pools, bind groups, staging buffers. This takes about as long as the submission itself, which
    // everything else waits for, so another thread does it while the next frame is recorded.
    #[cfg(not(target_arch = "wasm32"))]
    {
        let render_device = world.resource::<RenderDevice>().clone();
        bevy_tasks::ComputeTaskPool::get()
            .spawn(async move {
                // A lost device shows in the submission too.
                let _ = render_device.poll(wgpu::PollType::Poll);
            })
            .detach();
    }

    world.run_schedule(RenderGraph);

    // Every submission costs the driver time, so there is no second one without work for it. If the
    // render graph submitted nothing, an empty one still has to hand on what was written to the queue
    // and to look for finished readbacks.
    let submitted = world
        .get_resource_mut::<PendingCommandBuffers>()
        .is_some_and(|mut pending| pending.take_submitted());
    if !submitted
        || crate::view::screenshot::has_screenshot_commands(world)
        || crate::gpu_readback::has_readback_commands(world)
    {
        let render_device = world.resource::<RenderDevice>();
        let render_queue = world.resource::<RenderQueue>();

        let mut encoder =
            render_device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

        crate::view::screenshot::submit_screenshot_commands(world, screenshot_state, &mut encoder);
        crate::gpu_readback::submit_readback_commands(world, &mut encoder);

        render_queue.submit([encoder.finish()]);
    }

    {
        #[cfg(feature = "trace")]
        let _span = info_span!("present_frames").entered();

        if let Ok((views, mut windows, render_queue)) = present_state.get_mut(world) {
            for (window_entity, mut window) in &mut windows {
                let view_needs_present = views.iter().any(|(view_target, camera)| {
                    matches!(
                        camera.target,
                        Some(NormalizedRenderTarget::Window(w)) if w.entity() == window_entity
                    ) && view_target.needs_present()
                });

                if view_needs_present || window.needs_initial_present {
                    window.present(&render_queue);
                    window.needs_initial_present = false;
                }
            }
        }

        #[cfg(feature = "tracing-tracy")]
        bevy_log::event!(
            bevy_log::Level::INFO,
            message = "finished frame",
            tracy.frame_mark = true
        );
    }

    crate::view::screenshot::collect_screenshots(world);

    world.resource::<RenderDevice>().end_frame();
}

wgpu_wrapper! {
    /// The handle to the physical device being used for rendering.
    /// See [`Adapter`] for more info.
    #[derive(Resource, Clone, Debug)]
    pub struct RenderAdapter(Adapter);

    /// The GPU instance is used to initialize the [`RenderQueue`] and [`RenderDevice`].
    #[derive(Resource, Clone)]
    pub struct RenderInstance(Instance);

    /// The [`AdapterInfo`] of the adapter in use by the renderer.
    #[derive(Resource, Clone)]
    pub struct RenderAdapterInfo(AdapterInfo);
}

const GPU_NOT_FOUND_ERROR_MESSAGE: &str = if cfg!(target_os = "linux") {
    "Unable to find a GPU! Make sure you have installed required drivers! For extra information, see: https://github.com/bevyengine/bevy/blob/latest/docs/linux_dependencies.md"
} else {
    "Unable to find a GPU! Make sure you have installed required drivers!"
};

#[cfg(not(target_family = "wasm"))]
async fn find_adapter_by_name(
    instance: &Instance,
    options: &WgpuSettings,
    compatible_surface: Option<&wgpu::Surface<'_>>,
    adapter_name: &str,
) -> Option<Adapter> {
    for adapter in instance
        .enumerate_adapters(options.backends.expect(
            "The `backends` field of `WgpuSettings` must be set to use a specific adapter.",
        ))
        .await
    {
        bevy_log::trace!("Checking adapter: {:?}", adapter.get_info());
        let info = adapter.get_info();
        if let Some(surface) = compatible_surface
            && !adapter.is_surface_supported(surface)
        {
            continue;
        }

        if info
            .name
            .to_lowercase()
            .contains(&adapter_name.to_lowercase())
        {
            return Some(adapter);
        }
    }
    None
}

/// Splits `backends` into groups that are asked for an adapter one after the other.
///
/// On Windows both Vulkan and DX12 reach the same GPU, and asking DX12 is slow: it creates a device
/// for every adapter just to describe it. Vulkan comes first in the order of wgpu, so when it offers
/// the best kind of GPU, the other backends cannot change the choice and need not be asked.
fn backend_groups(backends: Backends) -> impl Iterator<Item = Backends> {
    let first = if cfg!(all(windows, not(feature = "raw_vulkan_init"))) {
        backends & Backends::VULKAN
    } else {
        backends
    };
    [first, backends - first]
        .into_iter()
        .filter(|group| !group.is_empty())
}

/// The place of a kind of GPU in the order in which [`Instance::request_adapter`] prefers them.
/// Nothing comes before place 0, and with equal places the backend that is asked first wins.
fn preference(device_type: DeviceType, power_preference: PowerPreference) -> u8 {
    match (device_type, power_preference) {
        (_, PowerPreference::None)
        | (DeviceType::DiscreteGpu, PowerPreference::HighPerformance)
        | (DeviceType::IntegratedGpu, PowerPreference::LowPower) => 0,
        (DeviceType::DiscreteGpu | DeviceType::IntegratedGpu, _) => 1,
        (DeviceType::Other, _) => 2,
        (DeviceType::VirtualGpu, _) => 3,
        (DeviceType::Cpu, _) => 4,
    }
}

/// The instance flags for a group of `backends`.
///
/// [`WgpuSettings`] keeps the check of indirect draws in release builds for the sake of DX12.
/// The other backends only lose time with it, unless someone asked for validation.
fn instance_flags(flags: InstanceFlags, backends: Backends) -> InstanceFlags {
    let asked_for = flags.contains(InstanceFlags::VALIDATION)
        || std::env::var_os("WGPU_VALIDATION_INDIRECT_CALL").is_some();
    if backends.contains(Backends::DX12) || asked_for {
        flags
    } else {
        flags - InstanceFlags::VALIDATION_INDIRECT_CALL
    }
}

/// The directory in `OCAK_GPU_TRACE`, unless something is in it: wgpu would write over it.
#[cfg(feature = "gpu_trace")]
fn trace_from_env() -> Trace {
    let Some(directory) = std::env::var_os("OCAK_GPU_TRACE").map(std::path::PathBuf::from) else {
        return Trace::Off;
    };
    let is_empty = std::fs::create_dir_all(&directory)
        .and_then(|()| std::fs::read_dir(&directory))
        .map(|mut entries| entries.next().is_none());
    match is_empty {
        Ok(true) => return Trace::Directory(directory),
        Ok(false) => warn!("No GPU trace: {} is not empty", directory.display()),
        Err(error) => warn!("No GPU trace: {}: {error}", directory.display()),
    }
    Trace::Off
}

/// Initializes the renderer by retrieving and preparing the GPU instance, device and queue
/// for the specified backend.
pub async fn initialize_renderer(
    backends: Backends,
    primary_window: Option<RawHandleWrapperHolder>,
    options: &WgpuSettings,
    #[cfg(feature = "raw_vulkan_init")]
    raw_vulkan_init_settings: raw_vulkan_init::RawVulkanInitSettings,
) -> RenderResources {
    #[cfg(feature = "raw_vulkan_init")]
    let mut additional_vulkan_features = raw_vulkan_init::AdditionalVulkanFeatures::default();

    let force_fallback_adapter = std::env::var("WGPU_FORCE_FALLBACK_ADAPTER")
        .map_or(options.force_fallback_adapter, |v| {
            !(v.is_empty() || v == "0" || v == "false")
        });

    let desired_adapter_name = std::env::var("WGPU_ADAPTER_NAME")
        .as_deref()
        .map_or(options.adapter_name.clone(), |x| Some(x.to_lowercase()));

    #[cfg(target_family = "wasm")]
    if desired_adapter_name.is_some() {
        warn!("Choosing an adapter is not supported on wasm.");
    }

    // A name can belong to an adapter of any backend, so then all of them are asked at once.
    let groups: Vec<Backends> = if desired_adapter_name.is_some() {
        vec![backends]
    } else {
        backend_groups(backends).collect()
    };

    // The best adapter so far: its place, its instance and the surface of the primary window.
    let mut best: Option<(u8, Instance, Option<wgpu::Surface<'static>>, Adapter)> = None;
    let mut surface_error = None;
    for backends in groups {
        let instance_descriptor = wgpu::InstanceDescriptor {
            backends,
            flags: instance_flags(options.instance_flags, backends),
            memory_budget_thresholds: options.instance_memory_budget_thresholds,
            display: None,
            backend_options: wgpu::BackendOptions {
                gl: wgpu::GlBackendOptions {
                    gles_minor_version: options.gles3_minor_version,
                    fence_behavior: wgpu::GlFenceBehavior::Normal,
                    debug_fns: wgpu::GlDebugFns::Auto,
                },
                dx12: wgpu::Dx12BackendOptions {
                    shader_compiler: options.dx12_shader_compiler.clone(),
                    presentation_system: wgpu::wgt::Dx12SwapchainKind::from_env()
                        .unwrap_or_default(),
                    latency_waitable_object:
                        wgpu::wgt::Dx12UseFrameLatencyWaitableObject::from_env().unwrap_or_default(),
                    force_shader_model: ForceShaderModelToken::default(),
                    agility_sdk: None,
                },
                noop: wgpu::NoopBackendOptions {
                    enable: false,
                    ..Default::default()
                },
            },
        };

        #[cfg(not(feature = "raw_vulkan_init"))]
        let instance = Instance::new(instance_descriptor);
        #[cfg(feature = "raw_vulkan_init")]
        let instance = raw_vulkan_init::create_raw_vulkan_instance(
            instance_descriptor,
            &raw_vulkan_init_settings,
            &mut additional_vulkan_features,
        );

        let surface = primary_window.as_ref().and_then(|wrapper| {
            let maybe_handle = wrapper
                .0
                .lock()
                .expect("Couldn't get the window handle in time for renderer initialization");
            maybe_handle.as_ref().map(|wrapper| {
                // SAFETY: Plugins should be set up on the main thread.
                let handle = unsafe { wrapper.get_handle() };
                instance.create_surface(handle)
            })
        });
        let surface = match surface.transpose() {
            Ok(surface) => surface,
            // There is no driver for this group. The next one may have one.
            Err(error) => {
                surface_error = Some(error);
                continue;
            }
        };

        let request_adapter_options = RequestAdapterOptions {
            power_preference: options.power_preference,
            compatible_surface: surface.as_ref(),
            force_fallback_adapter,
            apply_limit_buckets: false,
        };

        #[cfg(not(target_family = "wasm"))]
        let mut selected_adapter = if let Some(adapter_name) = &desired_adapter_name {
            find_adapter_by_name(
                &instance,
                options,
                request_adapter_options.compatible_surface,
                adapter_name,
            )
            .await
        } else {
            None
        };
        #[cfg(target_family = "wasm")]
        let mut selected_adapter = None;

        if selected_adapter.is_none() {
            debug!(
                "Searching for adapter with options: {:?}",
                request_adapter_options
            );
            selected_adapter = instance
                .request_adapter(&request_adapter_options)
                .await
                .ok();
        }

        let Some(adapter) = selected_adapter else {
            continue;
        };
        let place = preference(adapter.get_info().device_type, options.power_preference);
        if best.as_ref().is_none_or(|(least, ..)| place < *least) {
            best = Some((place, instance, surface, adapter));
        }
        if place == 0 {
            break;
        }
    }

    let (_, instance, _surface, adapter) = best.unwrap_or_else(|| match surface_error {
        Some(error) => panic!("Failed to create wgpu surface: {error:?}"),
        None => panic!("{GPU_NOT_FOUND_ERROR_MESSAGE}"),
    });
    let adapter_info = adapter.get_info();
    info!("{:?}", adapter_info);

    if adapter_info.device_type == DeviceType::Cpu {
        warn!(
            "The selected adapter is using a driver that only supports software rendering. \
             This is likely to be very slow. See https://bevy.org/learn/errors/b0006/"
        );
    }

    // Maybe get features and limits based on what is supported by the adapter/backend
    let mut features = wgpu::Features::empty();
    let mut limits = options.limits.clone();
    if matches!(options.priority, WgpuSettingsPriority::Functionality) {
        features = adapter.features();
        // A driver can name an experimental feature and refuse to open a device with it, as the one of
        // AMD's integrated graphics does with mesh shaders. The engine only uses ray queries. A game
        // that uses another one asks for it in `WgpuSettings::features`.
        features.remove(
            wgpu::Features::all_experimental_mask()
                .difference(wgpu::Features::EXPERIMENTAL_RAY_QUERY),
        );
        if adapter_info.device_type == DeviceType::DiscreteGpu {
            // `MAPPABLE_PRIMARY_BUFFERS` can have a significant, negative performance impact for
            // discrete GPUs due to having to transfer data across the PCI-E bus and so it
            // should not be automatically enabled in this case. It is however beneficial for
            // integrated GPUs.
            features.remove(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS);
        }

        limits = adapter.limits();
    }

    // Enforce the disabled features
    if let Some(disabled_features) = options.disabled_features {
        features.remove(disabled_features);
    }
    // NOTE: |= is used here to ensure that any explicitly-enabled features are respected.
    features |= options.features;

    // Enforce the limit constraints
    if let Some(constrained_limits) = options.constrained_limits.as_ref() {
        // NOTE: Respect the configured limits as an 'upper bound'. This means for 'max' limits, we
        // take the minimum of the calculated limits according to the adapter/backend and the
        // specified max_limits. For 'min' limits, take the maximum instead. This is intended to
        // err on the side of being conservative. We can't claim 'higher' limits that are supported
        // but we can constrain to 'lower' limits.
        limits = limits.or_worse_values_from(constrained_limits);
    }

    let device_descriptor = wgpu::DeviceDescriptor {
        label: options.device_label.as_ref().map(AsRef::as_ref),
        required_features: features,
        required_limits: limits,
        // SAFETY: TODO, see https://github.com/bevyengine/bevy/issues/22082
        experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
        memory_hints: options.memory_hints.clone(),
        // See https://github.com/gfx-rs/wgpu/issues/5974
        #[cfg(not(feature = "gpu_trace"))]
        trace: Trace::Off,
        #[cfg(feature = "gpu_trace")]
        trace: trace_from_env(),
    };

    #[cfg(not(feature = "raw_vulkan_init"))]
    let (device, queue) = adapter.request_device(&device_descriptor).await.unwrap();

    #[cfg(feature = "raw_vulkan_init")]
    let (device, queue) = raw_vulkan_init::create_raw_device(
        &adapter,
        &device_descriptor,
        &raw_vulkan_init_settings,
        &mut additional_vulkan_features,
    )
    .await
    .unwrap();

    debug!("Configured wgpu adapter Limits: {:#?}", device.limits());
    debug!("Configured wgpu adapter Features: {:#?}", device.features());

    let device = RenderDevice::from(device);
    let queue = RenderQueue::new(queue).gather_writes(&device);

    RenderResources(
        device,
        queue,
        RenderAdapterInfo::new(adapter_info),
        RenderAdapter::new(adapter),
        RenderInstance::new(instance),
        #[cfg(feature = "raw_vulkan_init")]
        additional_vulkan_features,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_platform::future::block_on;

    #[test]
    fn backends_are_asked_in_the_order_of_wgpu() {
        let groups = |backends| backend_groups(backends).collect::<Vec<_>>();
        assert_eq!(groups(Backends::VULKAN), [Backends::VULKAN]);
        assert_eq!(groups(Backends::DX12), [Backends::DX12]);
        assert!(groups(Backends::empty()).is_empty());
        let all = groups(Backends::all());
        assert_eq!(all.iter().copied().collect::<Backends>(), Backends::all());
        if cfg!(all(windows, not(feature = "raw_vulkan_init"))) {
            assert_eq!(all, [Backends::VULKAN, Backends::all() - Backends::VULKAN]);
        } else {
            assert_eq!(all, [Backends::all()]);
        }
    }

    #[test]
    fn only_dx12_pays_for_the_check_of_indirect_draws() {
        let check = InstanceFlags::VALIDATION_INDIRECT_CALL;
        if std::env::var_os("WGPU_VALIDATION_INDIRECT_CALL").is_some() {
            return;
        }
        assert_eq!(
            instance_flags(check, Backends::VULKAN),
            InstanceFlags::empty()
        );
        assert_eq!(instance_flags(check, Backends::DX12), check);
        assert_eq!(instance_flags(check, Backends::all()), check);
        // Someone who wants validation gets all of it.
        let debugging = InstanceFlags::debugging();
        assert_eq!(instance_flags(debugging, Backends::VULKAN), debugging);
    }

    /// Asking group by group gives the adapter that a question to all backends at once gives,
    /// and a device opens on each adapter.
    #[test]
    #[cfg(not(feature = "raw_vulkan_init"))]
    fn groups_do_not_change_the_choice() {
        let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
        descriptor.backends = Backends::all();
        let instance = Instance::new(descriptor);
        for (power_preference, force_fallback_adapter) in [
            (PowerPreference::HighPerformance, false),
            (PowerPreference::LowPower, false),
            (PowerPreference::None, false),
            (PowerPreference::HighPerformance, true),
        ] {
            let all_at_once = block_on(instance.request_adapter(&RequestAdapterOptions {
                power_preference,
                force_fallback_adapter,
                ..Default::default()
            }));
            let Ok(all_at_once) = all_at_once else {
                continue;
            };
            let settings = WgpuSettings {
                power_preference,
                force_fallback_adapter,
                ..Default::default()
            };
            let resources = block_on(initialize_renderer(Backends::all(), None, &settings));
            let (found, wanted) = (&resources.2, all_at_once.get_info());
            assert_eq!(
                (&found.name, found.backend, found.device_type),
                (&wanted.name, wanted.backend, wanted.device_type),
                "{power_preference:?}, fallback: {force_fallback_adapter}"
            );
        }
    }
}
