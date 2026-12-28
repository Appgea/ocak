//! The queue of the GPU, which gathers the small buffer writes of a frame.
//!
//! For every single write `wgpu` creates a staging buffer, and destroys it when the GPU has read it.
//! A frame has dozens of writes with a few hundred bytes each, and their staging buffers take far
//! longer than their bytes. So small writes wait here for the next submission and share one staging
//! buffer, which later frames use again.

use crate::renderer::{wgpu_wrapper, RenderDevice};
use bevy_ecs::resource::Resource;
use core::ops::{Deref, DerefMut};
use wgpu::{
    BufferAddress, BufferSize, CommandBuffer, Extent3d, Queue, QueueWriteBufferView,
    SubmissionIndex, TexelCopyBufferLayout, TexelCopyTextureInfo,
};

wgpu_wrapper! {
    #[derive(Clone)]
    struct WgpuQueue(Queue);
}

/// This queue is used to enqueue tasks for the GPU to execute asynchronously.
///
/// It is a [`Queue`] that does small writes faster. What reaches the GPU, and in which order, is the
/// same: whoever takes the [`Queue`] itself out of this finds everything written before.
#[derive(Resource, Clone)]
pub struct RenderQueue {
    queue: WgpuQueue,
    /// There is none on the web, where a buffer can only be mapped between two frames, and none for
    /// a queue that somebody else made and may use on their own.
    #[cfg(not(target_arch = "wasm32"))]
    gathered: Option<alloc::sync::Arc<gathered::Gathered>>,
}

impl RenderQueue {
    /// Wraps a queue. Its writes are not gathered.
    pub fn new(queue: Queue) -> Self {
        Self {
            queue: WgpuQueue::new(queue),
            #[cfg(not(target_arch = "wasm32"))]
            gathered: None,
        }
    }

    /// Lets small writes share a staging buffer.
    ///
    /// Only the clones of the returned queue know about these writes, so nobody else may have the
    /// queue in it.
    pub(crate) fn gather_writes(self, device: &RenderDevice) -> Self {
        #[cfg(target_arch = "wasm32")]
        let _ = device;
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            gathered: Some(alloc::sync::Arc::new(gathered::Gathered::new(device))),
            ..self
        }
    }

    /// Unwraps the queue.
    pub fn into_inner(self) -> Queue {
        self.hand_over();
        self.queue.into_inner()
    }

    /// Hands every waiting write to the queue.
    fn hand_over(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gathered) = &self.gathered {
            gathered.hand_over(&self.queue);
        }
    }

    /// Makes sure that the next write to `buffer` in the queue comes after those that wait here.
    fn hand_over_before(&self, buffer: &wgpu::Buffer) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gathered) = &self.gathered {
            gathered.hand_over_before(&self.queue, buffer);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = buffer;
    }

    /// Like [`Queue::write_buffer`].
    #[track_caller]
    pub fn write_buffer(&self, buffer: &wgpu::Buffer, offset: BufferAddress, data: &[u8]) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gathered) = &self.gathered
            && gathered.write(buffer, offset, data)
        {
            return;
        }
        self.hand_over_before(buffer);
        self.queue.write_buffer(buffer, offset, data);
    }

    /// Like [`Queue::write_buffer_with`].
    #[track_caller]
    pub fn write_buffer_with(
        &self,
        buffer: &wgpu::Buffer,
        offset: BufferAddress,
        size: BufferSize,
    ) -> Option<QueueWriteBufferView> {
        self.hand_over_before(buffer);
        self.queue.write_buffer_with(buffer, offset, size)
    }

    /// Returns `size` bytes that go to the start of `buffer` when they are dropped.
    pub(crate) fn write_later(&self, buffer: &wgpu::Buffer, size: usize) -> BufferWrite {
        BufferWrite {
            queue: self.clone(),
            buffer: buffer.clone(),
            bytes: vec![0; size],
        }
    }

    /// Like [`Queue::write_texture`].
    #[track_caller]
    pub fn write_texture(
        &self,
        texture: TexelCopyTextureInfo<'_>,
        data: &[u8],
        data_layout: TexelCopyBufferLayout,
        size: Extent3d,
    ) {
        self.queue.write_texture(texture, data, data_layout, size);
    }

    /// Like [`Queue::submit`].
    #[track_caller]
    pub fn submit<I: IntoIterator<Item = CommandBuffer>>(
        &self,
        command_buffers: I,
    ) -> SubmissionIndex {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(gathered) = &self.gathered {
            return gathered.submit(&self.queue, command_buffers.into_iter().collect());
        }
        self.queue.submit(command_buffers)
    }
}

impl Deref for RenderQueue {
    type Target = Queue;

    fn deref(&self) -> &Self::Target {
        self.hand_over();
        &self.queue
    }
}

impl DerefMut for RenderQueue {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.hand_over();
        &mut self.queue
    }
}

/// Bytes that are written when this is dropped. See [`RenderQueue::write_later`].
pub(crate) struct BufferWrite {
    queue: RenderQueue,
    buffer: wgpu::Buffer,
    pub(crate) bytes: Vec<u8>,
}

impl Drop for BufferWrite {
    fn drop(&mut self) {
        self.queue.write_buffer(&self.buffer, 0, &self.bytes);
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod gathered {
    use super::*;
    use alloc::sync::Arc;
    use smallvec::SmallVec;
    use std::{
        sync::{Condvar, Mutex, MutexGuard, PoisonError},
        thread::{self, ThreadId},
    };
    use wgpu::{
        BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, COPY_BUFFER_ALIGNMENT,
    };

    /// Longer writes go to the queue at once: their bytes take longer than a staging buffer.
    const LONGEST_WRITE: usize = 32 * 1024;

    /// The size of a staging buffer. When the waiting writes fill it, the next ones go to the queue.
    const STAGING_SIZE: usize = 256 * 1024;

    pub(super) struct Gathered {
        device: RenderDevice,
        waiting: Mutex<Waiting>,
        submitted: Condvar,
        /// Staging buffers that the GPU has read, mapped again.
        staging: Arc<Mutex<Vec<wgpu::Buffer>>>,
    }

    #[derive(Default)]
    struct Waiting {
        bytes: Vec<u8>,
        writes: Vec<Write>,
        /// The thread that submits right now, and the buffers that its gathered writes go to.
        submitting: Option<ThreadId>,
        on_the_way: Vec<wgpu::Buffer>,
    }

    struct Write {
        buffer: wgpu::Buffer,
        offset: BufferAddress,
        /// Where its bytes are in [`Waiting::bytes`].
        start: usize,
        end: usize,
    }

    impl Waiting {
        /// Whether another thread submits. A thread can submit in a callback of its own submission,
        /// but then the first one has already reached the GPU.
        fn is_busy(&self) -> bool {
            self.submitting
                .is_some_and(|submitting| submitting != thread::current().id())
        }

        fn hand_over(&mut self, queue: &Queue) {
            for write in self.writes.drain(..) {
                let bytes = &self.bytes[write.start..write.end];
                queue.write_buffer(&write.buffer, write.offset, bytes);
            }
            self.bytes.clear();
        }
    }

    impl Gathered {
        pub(super) fn new(device: &RenderDevice) -> Self {
            Self {
                device: device.clone(),
                waiting: Mutex::default(),
                submitted: Condvar::new(),
                staging: Arc::default(),
            }
        }

        fn lock(&self) -> MutexGuard<'_, Waiting> {
            lock(&self.waiting)
        }

        /// Locks the waiting writes when `go_on` allows it, at the latest after the submission of
        /// another thread.
        fn lock_when(&self, go_on: impl Fn(&Waiting) -> bool) -> MutexGuard<'_, Waiting> {
            let mut waiting = self.lock();
            while waiting.is_busy() && !go_on(&waiting) {
                waiting = self
                    .submitted
                    .wait(waiting)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            waiting
        }

        /// Lets a write wait for the next submission. Returns false if it has to go to the queue
        /// itself, because it is too long, or not valid, which the queue reports best.
        pub(super) fn write(
            &self,
            buffer: &wgpu::Buffer,
            offset: BufferAddress,
            data: &[u8],
        ) -> bool {
            let size = data.len() as BufferAddress;
            if data.is_empty()
                || data.len() > LONGEST_WRITE
                || !(offset | size).is_multiple_of(COPY_BUFFER_ALIGNMENT)
                || offset.saturating_add(size) > buffer.size()
                || !buffer.usage().contains(BufferUsages::COPY_DST)
            {
                return false;
            }
            let mut waiting = self.lock();
            let start = waiting.bytes.len();
            let end = start + data.len();
            if end > STAGING_SIZE {
                return false;
            }
            waiting.bytes.extend_from_slice(data);
            waiting.writes.push(Write {
                buffer: buffer.clone(),
                offset,
                start,
                end,
            });
            true
        }

        pub(super) fn hand_over(&self, queue: &Queue) {
            self.lock_when(|waiting| waiting.on_the_way.is_empty())
                .hand_over(queue);
        }

        pub(super) fn hand_over_before(&self, queue: &Queue, buffer: &wgpu::Buffer) {
            let mut waiting = self.lock_when(|waiting| !waiting.on_the_way.contains(buffer));
            if waiting.writes.iter().any(|write| write.buffer == *buffer) {
                waiting.hand_over(queue);
            }
        }

        pub(super) fn submit(
            &self,
            queue: &Queue,
            command_buffers: SmallVec<[CommandBuffer; 16]>,
        ) -> SubmissionIndex {
            /// Lets the next thread submit, also after a panic.
            struct Submitting<'a>(&'a Gathered);

            impl Drop for Submitting<'_> {
                fn drop(&mut self) {
                    let mut waiting = self.0.lock();
                    waiting.submitting = None;
                    waiting.on_the_way.clear();
                    drop(waiting);
                    self.0.submitted.notify_all();
                }
            }

            let _submitting;
            let writes = {
                // One submission after the other, so that the writes reach the GPU in their order.
                let mut waiting = self.lock_when(|_| false);
                let first = waiting.submitting.is_none();
                waiting.submitting = Some(thread::current().id());
                _submitting = first.then(|| Submitting(self));
                self.encode(&mut waiting)
            };
            queue.submit(writes.into_iter().chain(command_buffers))
        }

        /// Copies the waiting writes into a staging buffer, and from there to where they belong.
        fn encode(&self, waiting: &mut Waiting) -> Option<CommandBuffer> {
            if waiting.writes.is_empty() {
                return None;
            }
            let Waiting {
                bytes,
                writes,
                on_the_way,
                ..
            } = waiting;

            let staging = lock(&self.staging).pop().unwrap_or_else(|| {
                self.device.wgpu_device().create_buffer(&BufferDescriptor {
                    label: Some("gathered_writes"),
                    size: STAGING_SIZE as BufferAddress,
                    usage: BufferUsages::MAP_WRITE | BufferUsages::COPY_SRC,
                    mapped_at_creation: true,
                })
            });
            match staging.get_mapped_range_mut(..bytes.len() as BufferAddress) {
                Ok(mut mapped) => mapped.copy_from_slice(bytes),
                // The device is lost.
                Err(_) => {
                    writes.clear();
                    bytes.clear();
                    return None;
                }
            }
            staging.unmap();

            let mut encoder = self
                .device
                .create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("gathered_writes"),
                });
            for write in writes.drain(..) {
                encoder.copy_buffer_to_buffer(
                    &staging,
                    write.start as BufferAddress,
                    &write.buffer,
                    write.offset,
                    (write.end - write.start) as BufferAddress,
                );
                on_the_way.push(write.buffer);
            }
            bytes.clear();

            let free = self.staging.clone();
            let mapped = staging.clone();
            encoder.map_buffer_on_submit(&staging, MapMode::Write, .., move |result| {
                if result.is_ok() {
                    lock(&free).push(mapped);
                }
            });
            Some(encoder.finish())
        }
    }

    fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        mutex.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::create_dummy_device;
    use wgpu::{BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode, PollType};

    const SIZE: usize = 48 * 1024;

    fn buffer(device: &RenderDevice, usage: BufferUsages) -> wgpu::Buffer {
        device.wgpu_device().create_buffer(&BufferDescriptor {
            label: None,
            size: SIZE as BufferAddress,
            usage: usage | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn read(device: &RenderDevice, queue: &RenderQueue, source: &wgpu::Buffer) -> Vec<u8> {
        let target = buffer(device, BufferUsages::MAP_READ);
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(source, 0, &target, 0, SIZE as BufferAddress);
        queue.submit([encoder.finish()]);
        target.map_async(MapMode::Read, .., |result| result.unwrap());
        device.poll(PollType::wait_indefinitely()).unwrap();
        target.get_mapped_range(..).unwrap().to_vec()
    }

    /// Does writes of all kinds to buffers of its own and compares them with the same writes to
    /// vectors.
    fn write_at_random(device: &RenderDevice, queue: &RenderQueue, mut random: u32) {
        let mut below = |end: usize| {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            random as usize % end
        };
        let buffers = [(); 2].map(|_| buffer(device, BufferUsages::COPY_SRC));
        let mut expected = [(); 2].map(|_| vec![0; SIZE]);
        for step in 0..4000 {
            // Some writes are too long to wait, and some come when there is no place left.
            let words = if below(20) == 0 { SIZE / 4 } else { 64 };
            let size = 4 * (1 + below(words));
            let offset = 4 * below((SIZE - size) / 4 + 1);
            let data: Vec<u8> = (0..size).map(|i| (step * 31 + i) as u8).collect();
            let which = below(2);
            let (buffer, start) = (&buffers[which], offset as BufferAddress);
            expected[which][offset..offset + size].copy_from_slice(&data);
            match below(12) {
                0 => Queue::write_buffer(queue, buffer, start, &data),
                1 => queue
                    .write_buffer_with(buffer, start, BufferSize::new(size as u64).unwrap())
                    .unwrap()
                    .copy_from_slice(&data),
                _ => queue.write_buffer(buffer, start, &data),
            }
            if below(200) == 0 {
                queue.submit([]);
            }
            if below(500) == 0 || step == 3999 {
                assert!(read(device, queue, &buffers[which]) == expected[which]);
            }
        }
    }

    #[test]
    fn writes_reach_the_gpu_in_their_order() {
        let (device, queue) = create_dummy_device();
        let queue = queue.gather_writes(&device);
        for seed in 1..5 {
            write_at_random(&device, &queue, seed * 77);
        }
        std::thread::scope(|scope| {
            for seed in 1..5 {
                let (device, queue) = (&device, &queue);
                scope.spawn(move || write_at_random(device, queue, seed * 99));
            }
        });
    }

    #[test]
    fn callbacks_can_write_and_submit() {
        let (device, queue) = create_dummy_device();
        let queue = queue.gather_writes(&device);
        let target = buffer(&device, BufferUsages::COPY_SRC);
        queue.write_buffer(&target, 0, &[1; 8]);
        queue.submit([]);
        let (inner_queue, inner_target) = (queue.clone(), target.clone());
        queue.on_submitted_work_done(move || {
            inner_queue.write_buffer(&inner_target, 4, &[2; 8]);
            inner_queue.submit([]);
        });
        queue.write_buffer(&target, 0, &[3; 4]);
        queue.submit([]);
        device.poll(PollType::wait_indefinitely()).unwrap();
        let bytes = read(&device, &queue, &target);
        assert_eq!(
            bytes[..16],
            [3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0]
        );
    }
}
