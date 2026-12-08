//! `t4-memory` — T4's memory engine.
//!
//! Phase 1 scope (implemented and tested):
//! * [`HostPool`] — size-classed free-list reuse of host blocks with pool
//!   statistics (reuse counters, cached bytes, fragmentation metric).
//! * [`AllocStats`] — process-wide allocation counters with **peak
//!   tracking** (the host-side analog of peak-VRAM tracking).
//!
//! CUDA scope (compiled when the `cuda` feature is on, exercised on GPU
//! machines): [`DevicePool`] — a VRAM pool over `CudaBuffer` blocks with
//! reuse, stats and peak-VRAM tracking. Pinned host memory lives in
//! `t4-cuda::PinnedBuffer`.
//!
//! CPU tensors themselves use Rust's allocator directly (Arc-shared
//! storage); pools serve staging buffers and future GPU tensor storage.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Snapshot of process-wide allocation counters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AllocStats {
    pub allocations: u64,
    pub frees: u64,
    pub live_bytes: u64,
    pub peak_bytes: u64,
}

#[derive(Default)]
struct Raw {
    allocations: u64,
    frees: u64,
    live_bytes: u64,
    peak_bytes: u64,
}

fn raw() -> &'static Mutex<Raw> {
    static RAW: OnceLock<Mutex<Raw>> = OnceLock::new();
    RAW.get_or_init(|| Mutex::new(Raw::default()))
}

/// Record a host allocation of `bytes`.
pub fn record_alloc(bytes: u64) {
    let mut g = raw().lock().expect("alloc stats lock");
    g.allocations += 1;
    g.live_bytes += bytes;
    if g.live_bytes > g.peak_bytes {
        g.peak_bytes = g.live_bytes;
    }
}

/// Record a host free of `bytes`.
pub fn record_free(bytes: u64) {
    let mut g = raw().lock().expect("alloc stats lock");
    g.frees += 1;
    g.live_bytes = g.live_bytes.saturating_sub(bytes);
}

/// Current process-wide host allocation counters.
pub fn global_stats() -> AllocStats {
    let g = raw().lock().expect("alloc stats lock");
    AllocStats {
        allocations: g.allocations,
        frees: g.frees,
        live_bytes: g.live_bytes,
        peak_bytes: g.peak_bytes,
    }
}

/// A pool's own statistics.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PoolStats {
    pub allocations: u64,
    pub reuses: u64,
    pub frees: u64,
    pub live_blocks: usize,
    pub cached_blocks: usize,
    pub cached_bytes: usize,
}

/// Size-classed free-list pool for host memory blocks.
///
/// `get(size)` reuses a cached block of the exact size when available
/// (bump of `reuses`) or allocates a fresh `Vec` (bump of `allocations`);
/// `put(buf)` recycles it. Blocks per size class are capped so the pool
/// cannot grow without bound.
pub struct HostPool {
    buckets: HashMap<usize, Vec<Vec<u8>>>,
    stats: PoolStats,
    max_blocks_per_bucket: usize,
}

const DEFAULT_MAX_PER_BUCKET: usize = 64;

impl Default for HostPool {
    fn default() -> Self {
        HostPool::new()
    }
}

impl HostPool {
    /// A pool with the default per-bucket cap (64 blocks).
    pub fn new() -> HostPool {
        HostPool {
            buckets: HashMap::new(),
            stats: PoolStats::default(),
            max_blocks_per_bucket: DEFAULT_MAX_PER_BUCKET,
        }
    }

    /// Obtain a block of exactly `size` bytes.
    pub fn get(&mut self, size: usize) -> Vec<u8> {
        if let Some(blocks) = self.buckets.get_mut(&size) {
            if let Some(block) = blocks.pop() {
                self.stats.reuses += 1;
                self.stats.live_blocks += 1;
                self.stats.cached_blocks = self.stats.cached_blocks.saturating_sub(1);
                self.stats.cached_bytes = self.stats.cached_bytes.saturating_sub(size);
                return block;
            }
        }
        self.stats.allocations += 1;
        self.stats.live_blocks += 1;
        let v = vec![0u8; size];
        record_alloc(size as u64);
        v
    }

    /// Return a block to the pool.
    pub fn put(&mut self, buf: Vec<u8>) {
        let size = buf.len();
        if size == 0 {
            return; // zero-sized blocks are not pooled
        }
        self.stats.frees += 1;
        self.stats.live_blocks = self.stats.live_blocks.saturating_sub(1);
        let blocks = self.buckets.entry(size).or_default();
        if blocks.len() < self.max_blocks_per_bucket {
            self.stats.cached_blocks += 1;
            self.stats.cached_bytes += size;
            blocks.push(buf);
        }
        // else: block dropped; Rust allocator reclaims it.
    }

    /// Pool statistics.
    pub fn stats(&self) -> PoolStats {
        self.stats
    }

    /// Simple fragmentation metric: 1 - largest_cached_block / cached_bytes.
    /// 0 when all cached bytes sit in one size class (no fragmentation),
    /// approaching 1 when the cache is smeared across many small classes.
    pub fn fragmentation(&self) -> f64 {
        if self.stats.cached_bytes == 0 {
            return 0.0;
        }
        let largest = self
            .buckets
            .values()
            .map(|b| b.iter().map(|v| v.len()).sum::<usize>())
            .max()
            .unwrap_or(0);
        1.0 - (largest as f64 / self.stats.cached_bytes as f64)
    }
}

#[cfg(feature = "cuda")]
mod device_pool {
    use super::{record_alloc, record_free};
    use std::collections::HashMap;
    use t4_cuda::{CudaBuffer, CudaContext};

    /// VRAM free-list pool over [`CudaBuffer`] blocks (needs the `cuda`
    /// feature and, at runtime, an actual GPU + driver).
    ///
    /// Reuse by exact size class; peak-VRAM tracked via pool stats; the
    /// context's `mem_info` gives live device totals.
    pub struct DevicePool {
        ctx: CudaContext,
        buckets: HashMap<usize, Vec<CudaBuffer>>,
        allocations: u64,
        reuses: u64,
        live_blocks: usize,
        peak_live_bytes: u64,
        live_bytes: u64,
    }

    impl DevicePool {
        /// Bind the pool to a device context.
        pub fn new(ctx: CudaContext) -> DevicePool {
            DevicePool {
                ctx,
                buckets: HashMap::new(),
                allocations: 0,
                reuses: 0,
                live_blocks: 0,
                peak_live_bytes: 0,
                live_bytes: 0,
            }
        }

        /// Obtain `bytes` of VRAM (reused when possible).
        pub fn get(&mut self, bytes: usize) -> t4_core::Result<CudaBuffer> {
            if let Some(blocks) = self.buckets.get_mut(&bytes) {
                if let Some(b) = blocks.pop() {
                    self.reuses += 1;
                    self.live_blocks += 1;
                    return Ok(b);
                }
            }
            let b = CudaBuffer::alloc(&self.ctx, bytes)?;
            self.allocations += 1;
            self.live_blocks += 1;
            self.live_bytes += bytes as u64;
            if self.live_bytes > self.peak_live_bytes {
                self.peak_live_bytes = self.live_bytes;
            }
            record_alloc(bytes as u64);
            Ok(b)
        }

        /// Return VRAM to the pool.
        pub fn put(&mut self, buf: CudaBuffer) {
            let bytes = buf.len_bytes();
            self.live_blocks = self.live_blocks.saturating_sub(1);
            self.live_bytes = self.live_bytes.saturating_sub(bytes as u64);
            record_free(bytes as u64);
            let blocks = self.buckets.entry(bytes).or_default();
            if blocks.len() < 64 {
                blocks.push(buf);
            }
        }

        /// Pool statistics.
        pub fn stats(&self) -> (u64, u64, usize, u64, u64) {
            (
                self.allocations,
                self.reuses,
                self.live_blocks,
                self.live_bytes,
                self.peak_live_bytes,
            )
        }

        /// The context's (free, total) VRAM.
        pub fn mem_info(&self) -> t4_core::Result<(u64, u64)> {
            self.ctx.mem_info()
        }
    }
}

#[cfg(feature = "cuda")]
pub use device_pool::DevicePool;

#[cfg(test)]
mod tests {
    use super::*;

    /// The process-wide counters are shared by every test in this module,
    /// and `HostPool` mutates them, so the tests must not run concurrently.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[test]
    fn pool_reuses_blocks() {
        let _guard = serial();
        let mut pool = HostPool::new();
        let a = pool.get(1024);
        pool.put(a);
        let b = pool.get(1024);
        let s = pool.stats();
        assert_eq!(s.allocations, 1);
        assert_eq!(s.reuses, 1);
        assert_eq!(s.frees, 1);
        assert_eq!(s.live_blocks, 1);
        let _ = b; // block now live
        let s2 = pool.stats();
        assert_eq!(s2.live_blocks, 1);
    }

    #[test]
    fn distinct_sizes_do_not_mix() {
        let _guard = serial();
        let mut pool = HostPool::new();
        let a = pool.get(64);
        let b = pool.get(128);
        pool.put(a);
        pool.put(b);
        let c = pool.get(64); // reuses the 64 block
        assert_eq!(c.len(), 64);
        assert_eq!(pool.stats().reuses, 1);
        assert_eq!(pool.stats().allocations, 2);
    }

    #[test]
    fn bucket_cap_bounds_memory() {
        let _guard = serial();
        let mut pool = HostPool::new();
        // Hold 10 blocks simultaneously, then return them all.
        let held: Vec<Vec<u8>> = (0..10).map(|_| pool.get(256)).collect();
        assert_eq!(pool.stats().live_blocks, 10);
        for b in held {
            pool.put(b);
        }
        assert_eq!(pool.stats().cached_blocks, 10);
        assert_eq!(pool.stats().cached_bytes, 2560);
        // fragmentation: single size class -> 0
        assert!((pool.fragmentation() - 0.0).abs() < 1e-12);
    }

    #[test]
    fn fragmentation_detects_size_spray() {
        let _guard = serial();
        let mut pool = HostPool::new();
        // Balanced spray: three size classes with equal cached bytes ->
        // the largest class holds 1/3 of cached bytes.
        let sizes = [64usize, 32, 32, 16, 16, 16, 16];
        let held: Vec<Vec<u8>> = sizes.iter().map(|&s| pool.get(s)).collect();
        for b in held {
            pool.put(b);
        }
        // cached: 64x1, 32x2, 16x4 -> each class caches 64 bytes.
        let frag = pool.fragmentation();
        assert!(frag > 0.5, "expected smeared cache, got {frag}");
        assert!(frag <= 1.0);
    }

    #[test]
    fn global_stats_track_peak() {
        let _guard = serial();
        let before = global_stats();
        record_alloc(4096);
        let mid = global_stats();
        assert_eq!(mid.allocations, before.allocations + 1);
        assert!(mid.peak_bytes >= mid.live_bytes);
        record_free(4096);
        let after = global_stats();
        assert!(after.live_bytes < mid.live_bytes);
        assert_eq!(after.peak_bytes, mid.peak_bytes); // peak does not shrink
    }
}
