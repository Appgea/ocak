use alloc::{borrow::Cow, sync::Arc};
use core::{
    ops::{DerefMut, Range},
    sync::atomic::{AtomicU8, Ordering},
};
use std::thread::{self, ThreadId};

use bevy_diagnostic::{Diagnostic, DiagnosticMeasurement, DiagnosticPath, DiagnosticsStore};
use bevy_ecs::resource::Resource;
use bevy_ecs::system::{Res, ResMut};
use bevy_platform::time::Instant;
use std::sync::Mutex;
use wgpu::{
    Buffer, BufferDescriptor, BufferSize, BufferSlice, BufferUsages, CommandEncoder, ComputePass,
    Device, Features, MapMode, PipelineStatisticsTypes, QuerySet, QuerySetDescriptor, QueryType,
    RenderPass,
};

use crate::renderer::{wgpu_wrapper, RenderAdapterInfo, RenderDevice, RenderQueue};

use super::RecordDiagnostics;

// buffer offset must be divisible by 256, so this constant must be divisible by 32 (=256/8)
const MAX_TIMESTAMP_QUERIES: u32 = 256;
const MAX_PIPELINE_STATISTICS: u32 = 128;
const MAX_QUERY_FRAMES: usize = 4;

const MAP_PENDING: u8 = 0;
const MAP_READY: u8 = 1;
const MAP_FAILED: u8 = 2;

const TIMESTAMP_SIZE: u64 = 8;
const PIPELINE_STATISTICS_SIZE: u64 = 40;

struct DiagnosticsRecorderInternal {
    timestamp_period_ns: f32,
    metal: bool,
    features: Features,
    allocated_query_frames: usize,
    current_frame: Mutex<FrameData>,
    submitted_frames: Vec<FrameData>,
    finished_frames: Vec<FrameData>,
    #[cfg(feature = "tracing-tracy")]
    tracy_gpu_context: Option<tracy_client::GpuContext>,
}

wgpu_wrapper!(struct WgpuDiagnosticsRecorderInternal(DiagnosticsRecorderInternal));

pub struct PassTimestamps {
    query_set: QuerySet,
    begin: u32,
    end: u32,
}

impl PassTimestamps {
    pub fn render_pass(&self) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(self.begin),
            end_of_pass_write_index: Some(self.end),
        }
    }

    pub fn compute_pass(&self) -> wgpu::ComputePassTimestampWrites<'_> {
        wgpu::ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(self.begin),
            end_of_pass_write_index: Some(self.end),
        }
    }
}

/// Records diagnostics into [`QuerySet`]'s keeping track of the mapping between
/// spans and indices to the corresponding entries in the [`QuerySet`].
#[derive(Resource)]
pub struct DiagnosticsRecorder(WgpuDiagnosticsRecorderInternal);

impl DiagnosticsRecorder {
    /// Creates the new `DiagnosticsRecorder`.
    pub fn new(
        adapter_info: &RenderAdapterInfo,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) -> DiagnosticsRecorder {
        let mut features = device.features();
        let metal = adapter_info.backend == wgpu::Backend::Metal;
        if metal {
            // Metal uses boundary writes. Encoder writes near presentation can flicker on Tahoe.
            features.remove(
                Features::TIMESTAMP_QUERY_INSIDE_PASSES | Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
            );
        }

        #[cfg(feature = "tracing-tracy")]
        let tracy_gpu_context =
            super::tracy_gpu::new_tracy_gpu_context(adapter_info, device, queue);

        let initial_frame = FrameData::new(
            device,
            features,
            #[cfg(feature = "tracing-tracy")]
            tracy_gpu_context.clone(),
        );
        let allocated_query_frames = usize::from(initial_frame.has_gpu_queries());

        DiagnosticsRecorder(WgpuDiagnosticsRecorderInternal::new(
            DiagnosticsRecorderInternal {
                timestamp_period_ns: queue.get_timestamp_period(),
                metal,
                features,
                allocated_query_frames,
                current_frame: Mutex::new(initial_frame),
                submitted_frames: Vec::new(),
                finished_frames: Vec::new(),
                #[cfg(feature = "tracing-tracy")]
                tracy_gpu_context,
            },
        ))
    }

    fn current_frame_mut(&mut self) -> &mut FrameData {
        self.0.current_frame.get_mut().expect("lock poisoned")
    }

    fn current_frame_lock(&self) -> impl DerefMut<Target = FrameData> + '_ {
        self.0.current_frame.lock().expect("lock poisoned")
    }

    pub fn supports_timestamps_inside_passes(&self) -> bool {
        self.0.features.contains(Features::TIMESTAMP_QUERY_INSIDE_PASSES)
    }

    pub fn pass_timestamps(&self, name: impl Into<Cow<'static, str>>) -> Option<PassTimestamps> {
        self.current_frame_lock()
            .pass_timestamps(name.into(), PassKind::Compute)
    }

    pub fn render_pass_timestamps(
        &self,
        name: impl Into<Cow<'static, str>>,
    ) -> Option<PassTimestamps> {
        self.current_frame_lock()
            .pass_timestamps(name.into(), PassKind::Render)
    }

    /// Begins recording diagnostics for a new frame.
    pub fn begin_frame(&mut self) {
        let internal = &mut self.0;
        let mut idx = 0;
        while idx < internal.submitted_frames.len() {
            let timestamp = internal.timestamp_period_ns;
            let metal = internal.metal;
            if internal.submitted_frames[idx].run_mapped_callback(timestamp, metal) {
                // Preserve submission order when several readbacks finish together.
                let removed = internal.submitted_frames.remove(idx);
                internal.finished_frames.push(removed);
            } else {
                idx += 1;
            }
        }

        self.current_frame_mut().begin();
    }

    /// Copies data from [`QuerySet`]'s to a [`Buffer`], after which it can be downloaded to CPU.
    ///
    /// Should be called before [`DiagnosticsRecorder::finish_frame`].
    pub fn resolve(&mut self, encoder: &mut CommandEncoder) {
        self.current_frame_mut().resolve(encoder);
    }

    /// Finishes recording diagnostics for the current frame.
    ///
    /// The specified `callback` will be invoked when diagnostics become available.
    ///
    /// Should be called after [`DiagnosticsRecorder::resolve`],
    /// and **after** all commands buffers have been queued.
    pub fn finish_frame(
        &mut self,
        device: &RenderDevice,
        callback: impl FnOnce(RenderDiagnostics) + Send + Sync + 'static,
    ) {
        #[cfg(feature = "tracing-tracy")]
        let tracy_gpu_context = self.0.tracy_gpu_context.clone();

        let internal = &mut self.0;
        let (submitted_gpu, has_queries) = {
            let current = internal.current_frame.get_mut().expect("lock poisoned");
            (current.finish(callback), current.has_gpu_queries())
        };
        if !submitted_gpu {
            if !has_queries
                && let Some(frame) = internal.finished_frames.pop()
            {
                *internal.current_frame.get_mut().expect("lock poisoned") = frame;
            }
            return;
        }

        let new_frame = match internal.finished_frames.pop() {
            Some(frame) => frame,
            None if internal.allocated_query_frames < MAX_QUERY_FRAMES => {
                let frame = FrameData::new(
                    device,
                    internal.features,
                    #[cfg(feature = "tracing-tracy")]
                    tracy_gpu_context,
                );
                if frame.has_gpu_queries() {
                    internal.allocated_query_frames += 1;
                }
                frame
            }
            None => FrameData::new(
                device,
                Features::empty(),
                #[cfg(feature = "tracing-tracy")]
                tracy_gpu_context,
            ),
        };

        let old_frame = core::mem::replace(
            internal.current_frame.get_mut().expect("lock poisoned"),
            new_frame,
        );
        internal.submitted_frames.push(old_frame);
    }
}

impl RecordDiagnostics for DiagnosticsRecorder {
    fn record_f32<N>(&self, command_encoder: &mut CommandEncoder, buffer: &BufferSlice, name: N)
    where
        N: Into<Cow<'static, str>>,
    {
        assert_eq!(
            buffer.size(),
            BufferSize::new(4).unwrap().get(),
            "DiagnosticsRecorder::record_f32 buffer slice must be 4 bytes long"
        );
        assert!(
            buffer.buffer().usage().contains(BufferUsages::COPY_SRC),
            "DiagnosticsRecorder::record_f32 buffer must have BufferUsages::COPY_SRC"
        );

        self.current_frame_lock()
            .record_value(command_encoder, buffer, name.into(), true);
    }

    fn record_u32<N>(&self, command_encoder: &mut CommandEncoder, buffer: &BufferSlice, name: N)
    where
        N: Into<Cow<'static, str>>,
    {
        assert_eq!(
            buffer.size(),
            BufferSize::new(4).unwrap().get(),
            "DiagnosticsRecorder::record_u32 buffer slice must be 4 bytes long"
        );
        assert!(
            buffer.buffer().usage().contains(BufferUsages::COPY_SRC),
            "DiagnosticsRecorder::record_u32 buffer must have BufferUsages::COPY_SRC"
        );

        self.current_frame_lock()
            .record_value(command_encoder, buffer, name.into(), false);
    }

    fn begin_time_span<E: WriteTimestamp>(&self, encoder: &mut E, span_name: Cow<'static, str>) {
        self.current_frame_lock()
            .begin_time_span(encoder, span_name);
    }

    fn end_time_span<E: WriteTimestamp>(&self, encoder: &mut E) {
        self.current_frame_lock().end_time_span(encoder);
    }

    fn begin_pass_span<P: Pass>(&self, pass: &mut P, span_name: Cow<'static, str>) {
        self.current_frame_lock().begin_pass(pass, span_name);
    }

    fn end_pass_span<P: Pass>(&self, pass: &mut P) {
        self.current_frame_lock().end_pass(pass);
    }
}

struct SpanRecord {
    thread_id: ThreadId,
    path_range: Range<usize>,
    pass_kind: Option<PassKind>,
    begin_timestamp_index: Option<u32>,
    end_timestamp_index: Option<u32>,
    begin_instant: Option<Instant>,
    end_instant: Option<Instant>,
    pipeline_statistics_index: Option<u32>,
}

struct FrameData {
    device: Device,
    timestamps_query_set: Option<QuerySet>,
    num_timestamps: u32,
    supports_timestamps_inside_passes: bool,
    supports_timestamps_inside_encoders: bool,
    pipeline_statistics_query_set: Option<QuerySet>,
    num_pipeline_statistics: u32,
    buffer_size: u64,
    pipeline_statistics_buffer_offset: u64,
    resolve_buffer: Option<Buffer>,
    read_buffer: Option<Buffer>,
    path_components: Vec<Cow<'static, str>>,
    open_spans: Vec<SpanRecord>,
    closed_spans: Vec<SpanRecord>,
    value_buffers: Vec<(Buffer, Cow<'static, str>, bool)>,
    map_state: Arc<AtomicU8>,
    callback: Option<Box<dyn FnOnce(RenderDiagnostics) + Send + Sync + 'static>>,
    #[cfg(feature = "tracing-tracy")]
    tracy_gpu_context: Option<tracy_client::GpuContext>,
}

impl FrameData {
    fn new_read_buffer(device: &Device, size: u64) -> Buffer {
        device.create_buffer(&BufferDescriptor {
            label: Some("render_statistics_read_buffer"),
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    fn new(
        device: &RenderDevice,
        features: Features,
        #[cfg(feature = "tracing-tracy")] tracy_gpu_context: Option<tracy_client::GpuContext>,
    ) -> FrameData {
        let wgpu_device = device.wgpu_device();
        let mut buffer_size = 0;

        let timestamps_query_set = if features.contains(Features::TIMESTAMP_QUERY) {
            buffer_size += u64::from(MAX_TIMESTAMP_QUERIES) * TIMESTAMP_SIZE;
            Some(wgpu_device.create_query_set(&QuerySetDescriptor {
                label: Some("timestamps_query_set"),
                ty: QueryType::Timestamp,
                count: MAX_TIMESTAMP_QUERIES,
            }))
        } else {
            None
        };

        let pipeline_statistics_buffer_offset = buffer_size;

        let pipeline_statistics_query_set =
            if features.contains(Features::PIPELINE_STATISTICS_QUERY) {
                buffer_size += u64::from(MAX_PIPELINE_STATISTICS) * PIPELINE_STATISTICS_SIZE;
                Some(wgpu_device.create_query_set(&QuerySetDescriptor {
                    label: Some("pipeline_statistics_query_set"),
                    ty: QueryType::PipelineStatistics(PipelineStatisticsTypes::all()),
                    count: MAX_PIPELINE_STATISTICS,
                }))
            } else {
                None
            };

        let (resolve_buffer, read_buffer) = if buffer_size > 0 {
            let resolve_buffer = wgpu_device.create_buffer(&BufferDescriptor {
                label: Some("render_statistics_resolve_buffer"),
                size: buffer_size,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let read_buffer = Self::new_read_buffer(wgpu_device, buffer_size);
            (Some(resolve_buffer), Some(read_buffer))
        } else {
            (None, None)
        };

        FrameData {
            device: wgpu_device.clone(),
            timestamps_query_set,
            num_timestamps: 0,
            supports_timestamps_inside_passes: features.contains(Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            supports_timestamps_inside_encoders: features.contains(Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            pipeline_statistics_query_set,
            num_pipeline_statistics: 0,
            buffer_size,
            pipeline_statistics_buffer_offset,
            resolve_buffer,
            read_buffer,
            path_components: Vec::new(),
            open_spans: Vec::new(),
            closed_spans: Vec::new(),
            value_buffers: Vec::new(),
            map_state: Arc::new(AtomicU8::new(MAP_PENDING)),
            callback: None,
            #[cfg(feature = "tracing-tracy")]
            tracy_gpu_context,
        }
    }

    fn has_gpu_queries(&self) -> bool {
        self.timestamps_query_set.is_some() || self.pipeline_statistics_query_set.is_some()
    }

    fn begin(&mut self) {
        self.num_timestamps = 0;
        self.num_pipeline_statistics = 0;
        self.path_components.clear();
        self.open_spans.clear();
        self.closed_spans.clear();
    }

    fn pass_timestamps(
        &mut self,
        name: Cow<'static, str>,
        pass_kind: PassKind,
    ) -> Option<PassTimestamps> {
        let set = self.timestamps_query_set.as_ref()?;
        if self.num_timestamps + 2 > MAX_TIMESTAMP_QUERIES {
            return None;
        }
        let begin = self.num_timestamps;
        let end = begin + 1;
        self.num_timestamps += 2;
        let idx = self.path_components.len();
        self.path_components.push(name);
        self.closed_spans.push(SpanRecord {
            thread_id: thread::current().id(),
            path_range: idx..idx + 1,
            pass_kind: Some(pass_kind),
            begin_timestamp_index: Some(begin),
            end_timestamp_index: Some(end),
            begin_instant: None,
            end_instant: None,
            pipeline_statistics_index: None,
        });
        Some(PassTimestamps {
            query_set: set.clone(),
            begin,
            end,
        })
    }

    fn write_timestamp<E: WriteTimestamp>(&mut self, encoder: &mut E) -> Option<u32> {
        let supported = if encoder.inside_pass() {
            self.supports_timestamps_inside_passes
        } else {
            self.supports_timestamps_inside_encoders
        };
        if !supported {
            return None;
        }

        if self.num_timestamps >= MAX_TIMESTAMP_QUERIES {
            return None;
        }

        let set = self.timestamps_query_set.as_ref()?;
        let index = self.num_timestamps;
        encoder.write_timestamp(set, index);
        self.num_timestamps += 1;
        Some(index)
    }

    fn write_pipeline_statistics(
        &mut self,
        encoder: &mut impl WritePipelineStatistics,
    ) -> Option<u32> {
        if self.num_pipeline_statistics >= MAX_PIPELINE_STATISTICS {
            return None;
        }

        let set = self.pipeline_statistics_query_set.as_ref()?;
        let index = self.num_pipeline_statistics;
        encoder.begin_pipeline_statistics_query(set, index);
        self.num_pipeline_statistics += 1;
        Some(index)
    }

    fn open_span(
        &mut self,
        pass_kind: Option<PassKind>,
        name: Cow<'static, str>,
    ) -> &mut SpanRecord {
        let thread_id = thread::current().id();

        let parent = self.open_spans.iter().rfind(|v| v.thread_id == thread_id);

        let path_range = match &parent {
            Some(parent) if parent.path_range.end == self.path_components.len() => {
                parent.path_range.start..parent.path_range.end + 1
            }
            Some(parent) => {
                self.path_components
                    .extend_from_within(parent.path_range.clone());
                self.path_components.len() - parent.path_range.len()..self.path_components.len() + 1
            }
            None => self.path_components.len()..self.path_components.len() + 1,
        };

        self.path_components.push(name);

        self.open_spans.push(SpanRecord {
            thread_id,
            path_range,
            pass_kind,
            begin_timestamp_index: None,
            end_timestamp_index: None,
            begin_instant: None,
            end_instant: None,
            pipeline_statistics_index: None,
        });

        self.open_spans.last_mut().unwrap()
    }

    fn close_span(&mut self) -> &mut SpanRecord {
        let thread_id = thread::current().id();

        let iter = self.open_spans.iter();
        let (index, _) = iter
            .enumerate()
            .rfind(|(_, v)| v.thread_id == thread_id)
            .unwrap();

        let span = self.open_spans.swap_remove(index);
        self.closed_spans.push(span);
        self.closed_spans.last_mut().unwrap()
    }

    fn record_value(
        &mut self,
        command_encoder: &mut CommandEncoder,
        buffer: &BufferSlice,
        name: Cow<'static, str>,
        is_f32: bool,
    ) {
        let dest_buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some(&format!("render_diagnostic_{name}")),
            size: 4,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        command_encoder.copy_buffer_to_buffer(
            buffer.buffer(),
            buffer.offset(),
            &dest_buffer,
            0,
            Some(buffer.size()),
        );

        command_encoder.map_buffer_on_submit(&dest_buffer, MapMode::Read, .., |_| {});

        self.value_buffers.push((dest_buffer, name, is_f32));
    }

    fn begin_time_span(&mut self, encoder: &mut impl WriteTimestamp, name: Cow<'static, str>) {
        let begin_instant = Instant::now();
        let begin_timestamp_index = self.write_timestamp(encoder);

        let span = self.open_span(None, name);
        span.begin_instant = Some(begin_instant);
        span.begin_timestamp_index = begin_timestamp_index;
    }

    fn end_time_span(&mut self, encoder: &mut impl WriteTimestamp) {
        let end_timestamp_index = self.write_timestamp(encoder);

        let span = self.close_span();
        span.end_timestamp_index = end_timestamp_index;
        span.end_instant = Some(Instant::now());
    }

    fn begin_pass<P: Pass>(&mut self, pass: &mut P, name: Cow<'static, str>) {
        let begin_instant = Instant::now();

        let begin_timestamp_index = self.write_timestamp(pass);
        let pipeline_statistics_index = self.write_pipeline_statistics(pass);

        let span = self.open_span(Some(P::KIND), name);
        span.begin_instant = Some(begin_instant);
        span.begin_timestamp_index = begin_timestamp_index;
        span.pipeline_statistics_index = pipeline_statistics_index;
    }

    fn end_pass(&mut self, pass: &mut impl Pass) {
        let end_timestamp_index = self.write_timestamp(pass);

        let span = self.close_span();
        span.end_timestamp_index = end_timestamp_index;

        if span.pipeline_statistics_index.is_some() {
            pass.end_pipeline_statistics_query();
        }

        span.end_instant = Some(Instant::now());
    }

    fn resolve(&mut self, encoder: &mut CommandEncoder) {
        if self.num_timestamps == 0 && self.num_pipeline_statistics == 0 {
            return;
        }
        let Some(resolve_buffer) = &self.resolve_buffer else {
            return;
        };

        match &self.timestamps_query_set {
            Some(set) if self.num_timestamps > 0 => {
                encoder.resolve_query_set(set, 0..self.num_timestamps, resolve_buffer, 0);
            }
            _ => {}
        }

        match &self.pipeline_statistics_query_set {
            Some(set) if self.num_pipeline_statistics > 0 => {
                encoder.resolve_query_set(
                    set,
                    0..self.num_pipeline_statistics,
                    resolve_buffer,
                    self.pipeline_statistics_buffer_offset,
                );
            }
            _ => {}
        }

        let Some(read_buffer) = &self.read_buffer else {
            return;
        };

        encoder.copy_buffer_to_buffer(resolve_buffer, 0, read_buffer, 0, self.buffer_size);
    }

    fn diagnostic_path(&self, range: &Range<usize>, field: &str) -> DiagnosticPath {
        DiagnosticPath::from_components(
            core::iter::once("render")
                .chain(self.path_components[range.clone()].iter().map(|v| &**v))
                .chain(core::iter::once(field)),
        )
    }

    fn finish(&mut self, callback: impl FnOnce(RenderDiagnostics) + Send + Sync + 'static) -> bool {
        let has_gpu_work = self.num_timestamps > 0 || self.num_pipeline_statistics > 0;
        let Some(read_buffer) = self.read_buffer.as_ref().filter(|_| has_gpu_work) else {
            let mut diagnostics = Vec::new();

            for span in &self.closed_spans {
                if let (Some(begin), Some(end)) = (span.begin_instant, span.end_instant) {
                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "elapsed_cpu"),
                        suffix: "ms",
                        value: (end - begin).as_secs_f64() * 1000.0,
                    });
                }
            }

            if self.value_buffers.iter().all(|(b, _, _)| b.get_mapped_range(..).is_ok()) {
                for (buffer, diagnostic_path, is_f32) in self.value_buffers.drain(..) {
                    let buffer = buffer.get_mapped_range(..).unwrap();
                    diagnostics.push(RenderDiagnostic {
                        path: DiagnosticPath::from_components(
                            core::iter::once("render")
                                .chain(core::iter::once(diagnostic_path.as_ref())),
                        ),
                        suffix: "",
                        value: if is_f32 {
                            f32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                        } else {
                            u32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                        },
                    });
                }
            } else {
                self.value_buffers.clear();
            }

            callback(RenderDiagnostics(diagnostics));
            return false;
        };

        self.callback = Some(Box::new(callback));

        let map_state = self.map_state.clone();
        read_buffer.slice(..).map_async(MapMode::Read, move |res| {
            if let Err(e) = res {
                bevy_log::warn!("Failed to download render statistics buffer: {e}");
                map_state.store(MAP_FAILED, Ordering::Release);
            } else {
                map_state.store(MAP_READY, Ordering::Release);
            }
        });
        true
    }

    // returns true if the frame is considered finished, false otherwise
    fn run_mapped_callback(&mut self, timestamp_period_ns: f32, metal: bool) -> bool {
        let Some(read_buffer) = &self.read_buffer else {
            return true;
        };
        match self.map_state.load(Ordering::Acquire) {
            MAP_PENDING => return false,
            MAP_FAILED => {
                // A failed map is terminal. Return the slot to the pool with a
                // fresh buffer and no measurements from this submission.
                self.callback = None;
                self.value_buffers.clear();
                self.read_buffer = Some(Self::new_read_buffer(&self.device, self.buffer_size));
                self.map_state.store(MAP_PENDING, Ordering::Relaxed);
                return true;
            }
            _ => {}
        }
        let Some(callback) = self.callback.take() else {
            return true;
        };

        let data = read_buffer.slice(..).get_mapped_range().unwrap();

        let timestamps = data[..(self.num_timestamps * 8) as usize]
            .as_chunks()
            .0
            .iter()
            .map(|&v| u64::from_le_bytes(v))
            .collect::<Vec<u64>>();

        let start = self.pipeline_statistics_buffer_offset as usize;
        let len = (self.num_pipeline_statistics as usize) * 40;
        let pipeline_statistics = data[start..start + len]
            .as_chunks()
            .0
            .iter()
            .map(|&v| u64::from_le_bytes(v))
            .collect::<Vec<u64>>();

        let mut diagnostics = Vec::new();
        let mut gpu_spans: Vec<(usize, u64, u64)> = Vec::new();
        let mut frame_min_begin = u64::MAX;
        let mut frame_max_end = 0u64;

        for (span_idx, span) in self.closed_spans.iter().enumerate() {
            if let (Some(begin), Some(end)) = (span.begin_instant, span.end_instant) {
                diagnostics.push(RenderDiagnostic {
                    path: self.diagnostic_path(&span.path_range, "elapsed_cpu"),
                    suffix: "ms",
                    value: (end - begin).as_secs_f64() * 1000.0,
                });
            }

            if let (Some(begin), Some(end)) = (span.begin_timestamp_index, span.end_timestamp_index)
            {
                let begin_raw = timestamps[begin as usize];
                let end_raw = timestamps[end as usize];
                if begin_raw != u64::MAX && end_raw != u64::MAX && end_raw >= begin_raw {
                    frame_min_begin = frame_min_begin.min(begin_raw);
                    frame_max_end = frame_max_end.max(end_raw);
                    gpu_spans.push((span_idx, begin_raw, end_raw));
                }
            }

            if let Some(index) = span.pipeline_statistics_index {
                let index = (index as usize) * 5;

                if span.pass_kind == Some(PassKind::Render) {
                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "vertex_shader_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index] as f64,
                    });

                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "clipper_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index + 1] as f64,
                    });

                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "clipper_primitives_out"),
                        suffix: "",
                        value: pipeline_statistics[index + 2] as f64,
                    });

                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "fragment_shader_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index + 3] as f64,
                    });
                }

                if span.pass_kind == Some(PassKind::Compute) {
                    diagnostics.push(RenderDiagnostic {
                        path: self.diagnostic_path(&span.path_range, "compute_shader_invocations"),
                        suffix: "",
                        value: pipeline_statistics[index + 4] as f64,
                    });
                }
            }
        }

        gpu_spans.sort_by_key(|&(_, begin, end)| (end, begin));
        let mut prev_end = 0u64;
        for (span_idx, begin_raw, end_raw) in gpu_spans {
            let span = &self.closed_spans[span_idx];
            let eff_begin = if metal
                && span.pass_kind == Some(PassKind::Render)
                && span.begin_instant.is_none()
                && begin_raw < prev_end
            {
                prev_end
            } else {
                begin_raw
            };
            let value = end_raw.saturating_sub(eff_begin) as f64 * (timestamp_period_ns as f64) / 1e6;
            prev_end = prev_end.max(end_raw);

            #[cfg(feature = "tracing-tracy")]
            {
                if let Some(tracy_gpu_context) = &self.tracy_gpu_context {
                    let name = &self.path_components[span.path_range.clone()].join("/");
                    let mut tracy_gpu_span =
                        tracy_gpu_context.span_alloc(name, "", "", 0).unwrap();
                    tracy_gpu_span.end_zone();
                    tracy_gpu_span.upload_timestamp_start(begin_raw as i64);
                    tracy_gpu_span.upload_timestamp_end(end_raw as i64);
                }
            }

            diagnostics.push(RenderDiagnostic {
                path: self.diagnostic_path(&span.path_range, "elapsed_gpu"),
                suffix: "ms",
                value,
            });
        }
        if frame_min_begin < frame_max_end {
            diagnostics.push(RenderDiagnostic {
                path: DiagnosticPath::from_components(["render", "gpu_frame", "elapsed_gpu"]),
                suffix: "ms",
                value: (frame_max_end - frame_min_begin) as f64 * (timestamp_period_ns as f64) / 1e6,
            });
        }

        for (buffer, diagnostic_path, is_f32) in self.value_buffers.drain(..) {
            let Ok(buffer) = buffer.get_mapped_range(..) else {
                continue;
            };
            diagnostics.push(RenderDiagnostic {
                path: DiagnosticPath::from_components(
                    core::iter::once("render").chain(core::iter::once(diagnostic_path.as_ref())),
                ),
                suffix: "",
                value: if is_f32 {
                    f32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                } else {
                    u32::from_le_bytes((*buffer).try_into().unwrap()) as f64
                },
            });
        }

        callback(RenderDiagnostics(diagnostics));

        drop(data);
        read_buffer.unmap();
        self.map_state.store(MAP_PENDING, Ordering::Relaxed);

        true
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod readback_tests {
    use super::*;

    #[test]
    fn cancelled_maps_return_all_slots_and_fresh_timestamps_in_order() {
        let (device, queue) = crate::test_utils::create_dummy_device();
        let frame = || {
            FrameData::new(
                &device,
                Features::empty(),
                #[cfg(feature = "tracing-tracy")]
                None,
            )
        };
        let mut recorder = DiagnosticsRecorder(WgpuDiagnosticsRecorderInternal::new(
            DiagnosticsRecorderInternal {
                timestamp_period_ns: 1.0,
                metal: false,
                features: Features::empty(),
                allocated_query_frames: MAX_QUERY_FRAMES,
                current_frame: Mutex::new(frame()),
                submitted_frames: Vec::new(),
                finished_frames: Vec::new(),
                #[cfg(feature = "tracing-tracy")]
                tracy_gpu_context: None,
            },
        ));
        // A dummy device has no timestamp queries. Supply the two timestamp
        // words ourselves and exercise the real mapping and recycling path.
        for _ in 0..MAX_QUERY_FRAMES {
            let mut slot = frame();
            slot.buffer_size = 16;
            slot.num_timestamps = 2;
            slot.read_buffer = Some(FrameData::new_read_buffer(&slot.device, 16));
            assert!(slot.finish(|_| panic!("cancelled data delivered")));
            slot.read_buffer.as_ref().unwrap().unmap();
            recorder.0.submitted_frames.push(slot);
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        recorder.begin_frame();
        assert!(recorder.0.submitted_frames.is_empty());
        assert_eq!(recorder.0.finished_frames.len(), MAX_QUERY_FRAMES);
        let results = Arc::new(Mutex::new(Vec::new()));
        for index in 0..MAX_QUERY_FRAMES {
            let mut slot = recorder.0.finished_frames.pop().unwrap();
            assert!(slot.callback.is_none());
            slot.begin();
            slot.num_timestamps = 2;
            slot.closed_spans.push(SpanRecord {
                thread_id: thread::current().id(),
                path_range: 0..0,
                pass_kind: None,
                begin_timestamp_index: Some(0),
                end_timestamp_index: Some(1),
                begin_instant: None,
                end_instant: None,
                pipeline_statistics_index: None,
            });
            let end = (index as u64 + 1) * 1_000_000;
            queue.write_buffer(slot.read_buffer.as_ref().unwrap(), 8, &end.to_le_bytes());
            queue.submit([]);
            let results = results.clone();
            assert!(slot.finish(move |batch| {
                results.lock().unwrap().push(batch.0.last().unwrap().value);
            }));
            recorder.0.submitted_frames.push(slot);
        }
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        recorder.begin_frame();
        assert_eq!(*results.lock().unwrap(), [1.0, 2.0, 3.0, 4.0]);
    }
}

/// Resource which stores render diagnostics of the most recent frame.
#[derive(Debug, Default, Clone, Resource)]
pub struct RenderDiagnostics(Vec<RenderDiagnostic>);

/// A render diagnostic which has been recorded, but not yet stored in [`DiagnosticsStore`].
#[derive(Debug, Clone, Resource)]
pub struct RenderDiagnostic {
    pub path: DiagnosticPath,
    pub suffix: &'static str,
    pub value: f64,
}

/// Stores render diagnostics before they can be synced with the main app.
///
/// Several GPU frames can finish during one render update, followed by a
/// CPU-only frame if the query pool was full.
#[derive(Debug, Default, Clone, Resource)]
pub struct RenderDiagnosticsMutex(Arc<Mutex<alloc::collections::VecDeque<RenderDiagnostics>>>);

impl RenderDiagnosticsMutex {
    pub(super) fn push(&self, frame: RenderDiagnostics) {
        let mut ready = self.0.lock().unwrap();
        if ready.len() == MAX_QUERY_FRAMES + 1 {
            ready.pop_front();
        }
        ready.push_back(frame);
    }
}

/// Updates render diagnostics measurements.
pub fn sync_diagnostics(
    mutex: Res<RenderDiagnosticsMutex>,
    mut store: ResMut<DiagnosticsStore>,
    mut frames: bevy_ecs::system::Local<alloc::collections::VecDeque<RenderDiagnostics>>,
    mut last: bevy_ecs::system::Local<Option<Instant>>,
) {
    core::mem::swap(&mut *frames, &mut *mutex.0.lock().unwrap());
    for frame in frames.drain(..) {
        // Keep camera samples together and separate successive frames even on
        // clocks with coarse resolution. These are receipt times, not GPU times.
        let mut time = Instant::now();
        if let Some(previous) = *last
            && time <= previous
        {
            time = previous + core::time::Duration::from_nanos(1);
        }
        *last = Some(time);
        for diagnostic in frame.0 {
            if store.get(&diagnostic.path).is_none() {
                store.add(Diagnostic::new(diagnostic.path.clone()).with_suffix(diagnostic.suffix));
            }
            store
                .get_mut(&diagnostic.path)
                .unwrap()
                .add_measurement(DiagnosticMeasurement {
                    time,
                    value: diagnostic.value,
                });
        }
    }
}

#[test]
fn completed_gpu_frames_and_cpu_fallback_survive_one_sync() {
    let mut world = bevy_ecs::world::World::new();
    let mut schedule = bevy_ecs::schedule::Schedule::default();
    schedule.add_systems(sync_diagnostics);
    let ready = RenderDiagnosticsMutex::default();
    world.insert_resource(ready.clone());
    world.init_resource::<DiagnosticsStore>();
    let gpu = DiagnosticPath::new("render/eye/elapsed_gpu");
    let cpu = DiagnosticPath::new("render/eye/elapsed_cpu");
    let sample = |path: &DiagnosticPath, value| RenderDiagnostic {
        path: path.clone(),
        suffix: "ms",
        value,
    };
    ready.push(RenderDiagnostics(vec![
        sample(&gpu, 3.0),
        sample(&gpu, 7.0),
    ]));
    for i in 1..MAX_QUERY_FRAMES {
        ready.push(RenderDiagnostics(vec![sample(&gpu, i as f64)]));
    }
    ready.push(RenderDiagnostics(vec![sample(&cpu, 12.0)]));
    schedule.run(&mut world);
    schedule.run(&mut world);
    let store = world.resource::<DiagnosticsStore>();
    let samples: Vec<_> = store.get(&gpu).unwrap().measurements().collect();
    assert_eq!(samples.len(), MAX_QUERY_FRAMES + 1);
    assert_eq!(samples[0].time, samples[1].time);
    assert!(samples[1..].windows(2).all(|p| p[0].time < p[1].time));
    assert_eq!(store.get(&cpu).unwrap().value(), Some(12.0));
}

pub trait WriteTimestamp {
    fn inside_pass(&self) -> bool {
        false
    }

    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32);
}

impl WriteTimestamp for CommandEncoder {
    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32) {
        CommandEncoder::write_timestamp(self, query_set, index);
    }
}

impl WriteTimestamp for RenderPass<'_> {
    fn inside_pass(&self) -> bool {
        true
    }

    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32) {
        RenderPass::write_timestamp(self, query_set, index);
    }
}

impl WriteTimestamp for ComputePass<'_> {
    fn inside_pass(&self) -> bool {
        true
    }

    fn write_timestamp(&mut self, query_set: &QuerySet, index: u32) {
        ComputePass::write_timestamp(self, query_set, index);
    }
}

pub trait WritePipelineStatistics {
    fn begin_pipeline_statistics_query(&mut self, query_set: &QuerySet, index: u32);

    fn end_pipeline_statistics_query(&mut self);
}

impl WritePipelineStatistics for RenderPass<'_> {
    fn begin_pipeline_statistics_query(&mut self, query_set: &QuerySet, index: u32) {
        RenderPass::begin_pipeline_statistics_query(self, query_set, index);
    }

    fn end_pipeline_statistics_query(&mut self) {
        RenderPass::end_pipeline_statistics_query(self);
    }
}

impl WritePipelineStatistics for ComputePass<'_> {
    fn begin_pipeline_statistics_query(&mut self, query_set: &QuerySet, index: u32) {
        ComputePass::begin_pipeline_statistics_query(self, query_set, index);
    }

    fn end_pipeline_statistics_query(&mut self) {
        ComputePass::end_pipeline_statistics_query(self);
    }
}

pub trait Pass: WritePipelineStatistics + WriteTimestamp {
    const KIND: PassKind;
}

impl Pass for RenderPass<'_> {
    const KIND: PassKind = PassKind::Render;
}

impl Pass for ComputePass<'_> {
    const KIND: PassKind = PassKind::Compute;
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, Hash)]
pub enum PassKind {
    Render,
    Compute,
}
