//! Types for controlling batching behavior during parallel processing.

#[cfg(all(not(target_arch = "wasm32"), feature = "multi_threaded"))]
use bevy_platform::sync::atomic::{AtomicU32, Ordering::Relaxed};
use core::ops::Range;

/// About what it takes to hand work to another thread, in nanoseconds. Work that is expected to be done sooner than
/// that stays on the thread that finds it.
#[cfg(any(
    feature = "std",
    all(not(target_arch = "wasm32"), feature = "multi_threaded")
))]
pub(crate) const HAND_OUT: u32 = 25_000;

/// What a parallel loop is expected to take if one thread does all of it, in nanoseconds.
#[cfg(all(not(target_arch = "wasm32"), feature = "multi_threaded"))]
pub(crate) struct LoopTime(AtomicU32);

#[cfg(all(not(target_arch = "wasm32"), feature = "multi_threaded"))]
impl LoopTime {
    /// Before the first run a loop counts as long.
    pub(crate) fn unknown() -> Self {
        Self(AtomicU32::new(HAND_OUT))
    }

    pub(crate) fn is_short(&self) -> bool {
        self.0.load(Relaxed) < HAND_OUT
    }

    /// A long run counts at once and a short one little by little, as one query can serve a long and a short loop.
    pub(crate) fn record(&self, time: u32) {
        let expected = self.0.load(Relaxed);
        self.0.store(time.max(expected - expected / 8), Relaxed);
    }
}

/// Dictates how a parallel operation chunks up large quantities
/// during iteration.
///
/// A parallel query will chunk up large tables and archetypes into
/// chunks of at most a certain batch size. Similarly, a parallel event
/// reader will chunk up the remaining events.
///
/// By default, this batch size is automatically determined by dividing
/// the size of the largest matched archetype by the number
/// of threads (rounded up). This attempts to minimize the overhead of scheduling
/// tasks onto multiple threads, but assumes each entity has roughly the
/// same amount of work to be done, which may not hold true in every
/// workload.
///
/// See [`Query::par_iter`], [`MessageReader::par_read`] for more information.
///
/// [`Query::par_iter`]: crate::system::Query::par_iter
/// [`MessageReader::par_read`]: crate::message::MessageReader::par_read
#[derive(Clone, Debug)]
pub struct BatchingStrategy {
    /// The upper and lower limits for a batch of items.
    ///
    /// Setting the bounds to the same value will result in a fixed
    /// batch size.
    ///
    /// Defaults to `[1, usize::MAX]`.
    pub batch_size_limits: Range<usize>,
    /// The number of batches per thread in the [`ComputeTaskPool`].
    /// Increasing this value will decrease the batch size, which may
    /// increase the scheduling overhead for the iteration.
    ///
    /// Defaults to 1.
    ///
    /// [`ComputeTaskPool`]: bevy_tasks::ComputeTaskPool
    pub batches_per_thread: usize,
}

impl Default for BatchingStrategy {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchingStrategy {
    /// Creates a new unconstrained default batching strategy.
    pub const fn new() -> Self {
        Self {
            batch_size_limits: 1..usize::MAX,
            batches_per_thread: 1,
        }
    }

    /// Declares a batching strategy with a fixed batch size.
    pub const fn fixed(batch_size: usize) -> Self {
        Self {
            batch_size_limits: batch_size..batch_size,
            batches_per_thread: 1,
        }
    }

    /// Configures the minimum allowed batch size of this instance.
    pub const fn min_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size_limits.start = batch_size;
        self
    }

    /// Configures the maximum allowed batch size of this instance.
    pub const fn max_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size_limits.end = batch_size;
        self
    }

    /// Configures the number of batches to assign to each thread for this instance.
    pub fn batches_per_thread(mut self, batches_per_thread: usize) -> Self {
        assert!(
            batches_per_thread > 0,
            "The number of batches per thread must be non-zero."
        );
        self.batches_per_thread = batches_per_thread;
        self
    }

    /// Calculate the batch size according to the given thread count and max item count.
    /// The count is provided as a closure so that it can be calculated only if needed.
    ///
    /// # Panics
    ///
    /// Panics if `thread_count` is 0.
    #[inline]
    pub fn calc_batch_size(&self, max_items: impl FnOnce() -> usize, thread_count: usize) -> usize {
        if self.batch_size_limits.is_empty() {
            return self.batch_size_limits.start;
        }
        assert!(
            thread_count > 0,
            "Attempted to run parallel iteration with an empty TaskPool"
        );
        let batches = thread_count * self.batches_per_thread;
        // Round up to the nearest batch size.
        let batch_size = max_items().div_ceil(batches);
        batch_size.clamp(self.batch_size_limits.start, self.batch_size_limits.end)
    }
}
