//! Disk-backed wgpu pipeline cache (issue #8952).
//!
//! `wgpu::Features::PIPELINE_CACHE` is only offered on Vulkan in wgpu 30.0.2,
//! so this can help Android and this PC; Metal (iPhone) and DirectX keep the
//! old path of compiling everything from scratch, and the browser likewise.

use crate::{renderer::RenderDevice, RenderAdapterInfo};
use alloc::{sync::Arc, vec::Vec};
use bevy_log::debug;
use core::time::Duration;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// The folder for the pipeline cache file is given by the game through this
/// environment variable. Without it nothing is read or written.
pub const PIPELINE_CACHE_DIR_ENV: &str = "OCAK_PIPELINE_CACHE_DIR";

/// How long creating must stay quiet before the cache file is written once.
pub const SAVE_QUIET_TIME: Duration = Duration::from_secs(5);

/// FNV-1a 64: a fixed hash, so a file stays valid across runs and builds.
pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// What goes into the file: our checksum, then the cache bytes.
#[cfg(test)]
fn file_bytes(data: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(data.len() + 8);
    bytes.extend_from_slice(&fnv1a64(data).to_le_bytes());
    bytes.extend_from_slice(data);
    bytes
}

/// The cache bytes of a file. Without a checksum, or with a wrong one, the
/// file is garbage and counts as no file.
fn read_data(mut file: Vec<u8>) -> Option<Vec<u8>> {
    let (sum, data) = file.split_at_checked(8)?;
    if sum != fnv1a64(data).to_le_bytes() {
        return None;
    }
    file.drain(..8);
    Some(file)
}

/// A wgpu pipeline cache backed by one file on disk.
///
/// The file is our 8-byte checksum of the cache bytes, then the cache bytes
/// themselves. wgpu 30's own header holds a length but no checksum, so a
/// flipped byte in the middle would go straight to the driver otherwise, and
/// phone drivers can crash on that.
#[derive(Clone)]
pub struct DiskPipelineCache {
    pub cache: Arc<wgpu::PipelineCache>,
    /// The file to write the cache back to.
    pub path: PathBuf,
    /// The bytes last loaded or saved, so an unchanged cache is not written.
    last: Arc<Mutex<Option<Vec<u8>>>>,
}

impl DiskPipelineCache {
    /// True when bytes from the file went to the driver.
    #[cfg(test)]
    pub(crate) fn loaded(&self) -> bool {
        self.last.lock().unwrap().is_some()
    }

    /// Test-only constructor so a test can force a save attempt without
    /// depending on what the driver happens to serialize.
    #[cfg(test)]
    pub(crate) fn test_new(
        cache: Arc<wgpu::PipelineCache>,
        path: PathBuf,
        last: Option<Vec<u8>>,
    ) -> Self {
        Self {
            cache,
            path,
            last: Arc::new(Mutex::new(last)),
        }
    }

    /// Serializes the cache and writes it to `path` through a temporary file,
    /// so a crash mid-write never leaves a half-written cache behind.
    ///
    /// Runs on the calling thread; spawn a thread for it if `get_data` could
    /// block on the GPU.
    pub fn save(&self) -> Option<Vec<u8>> {
        self.save_at(&self.temp_path(), <[u8]>::to_vec)
    }

    /// The automatic save has no caller waiting for a copy of the driver's bytes.
    pub(super) fn save_in_background(&self) {
        self.save_at(&self.temp_path(), |_| ());
    }

    fn temp_path(&self) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let mut path = self.path.clone().into_os_string();
        path.push(format!(".{}.{id}.tmp", std::process::id()));
        path.into()
    }

    pub(super) fn save_at<T>(&self, temp: &Path, saved: impl FnOnce(&[u8]) -> T) -> Option<T> {
        // Keep clones in order, including capturing the driver's snapshot.
        let mut last = self.last.lock().unwrap();
        let data = self.cache.get_data()?;
        if last.as_deref() == Some(data.as_slice()) {
            return None;
        }
        if let Err(err) = write_cache(&self.path, temp, &data) {
            debug!("pipeline cache: could not save cache file: {err:?}");
            return None;
        }
        let result = saved(&data);
        *last = Some(data);
        Some(result)
    }
}

fn write_cache(path: &Path, temp: &Path, data: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    // A different player may still have its temporary file open. Never truncate
    // or remove a name we did not create, even after a crash and a reused PID.
    let mut file = std::fs::File::create_new(temp)?;
    let written = file
        .write_all(&fnv1a64(data).to_le_bytes())
        .and_then(|()| file.write_all(data));
    drop(file);
    let result = written.and_then(|()| std::fs::rename(temp, path));
    if result.is_err() {
        let _ = std::fs::remove_file(temp);
    }
    result
}

/// Reads the cache file named by [`wgpu::util::pipeline_cache_key`] and hands
/// its bytes to the driver, creating the cache without them when the bytes
/// fail. Returns `None` when the game gave no folder, or the adapter does not
/// offer the cache feature.
pub fn load_disk_pipeline_cache(
    device: &RenderDevice,
    adapter_info: &RenderAdapterInfo,
) -> Option<DiskPipelineCache> {
    load_from(
        device,
        adapter_info,
        PathBuf::from(std::env::var_os(PIPELINE_CACHE_DIR_ENV)?),
    )
}

/// [`load_disk_pipeline_cache`] with the folder given, so tests that run at the
/// same time do not share an environment variable.
pub(crate) fn load_from(
    device: &RenderDevice,
    adapter_info: &RenderAdapterInfo,
    dir: PathBuf,
) -> Option<DiskPipelineCache> {
    // Vulkan only: see the module docs.
    if !device.features().contains(wgpu::Features::PIPELINE_CACHE) {
        debug!(
            "pipeline cache: Features::PIPELINE_CACHE missing on {:?}, no disk cache",
            adapter_info.backend
        );
        return None;
    }
    let Some(key) = wgpu::util::pipeline_cache_key(&*adapter_info) else {
        return None;
    };
    let path = dir.join(key);
    // A missing, cut-off or random-bytes file behaves like no file at all.
    let data = std::fs::read(&path).ok().and_then(read_data);
    debug!(
        "pipeline cache: {} bytes from {:?}",
        data.as_ref().map_or(0, Vec::len),
        path
    );
    // SAFETY: `data` is either `None` or a byte block we wrote ourselves: a
    // file whose 64-bit checksum matches, and which wgpu's own header check
    // and the driver's adapter/driver validation must also accept. If any of
    // that fails, `fallback: true` makes the driver build the cache without
    // the data instead of misbehaving. The folder is written only by the game,
    // so nobody else chooses the bytes.
    let cache = unsafe {
        device
            .wgpu_device()
            .create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                data: data.as_deref(),
                label: None,
                fallback: true,
            })
    };
    Some(DiskPipelineCache {
        cache: Arc::new(cache),
        path,
        last: Arc::new(Mutex::new(data)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file of the right length but wrong bytes, like a flipped middle byte,
    /// must count as no file: `data` is not handed to the driver.
    #[test]
    fn bad_checksum_is_no_file() {
        let data = vec![1u8; 1024];
        let good = file_bytes(&data);
        let mut flipped = good.clone();
        flipped[100] ^= 0xff;
        assert!(read_data(flipped).is_none());
        assert!(read_data(good[..7].to_vec()).is_none());
        assert!(read_data(good[..9].to_vec()).is_none());

        // The validated payload reuses the allocation that held the file.
        let buffer = good.as_ptr();
        let loaded = read_data(good).unwrap();
        assert_eq!(loaded, data);
        assert_eq!(loaded.as_ptr(), buffer);
    }
}
