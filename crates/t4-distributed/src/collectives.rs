//! The collectives, written once against [`Group`](crate::transport::Group)
//! so the same code runs over TCP between real processes and over the
//! in-memory mailboxes in tests.
//!
//! * [`ring_allreduce_sum`] — the classic **ring all-reduce**: every rank
//!   owns a contiguous slice of the flat buffer; a reduce-scatter phase
//!   walks `world − 1` chunks around the ring, accumulating partial sums,
//!   until each chunk is fully summed at exactly one rank; an all-gather
//!   phase then walks the reduced chunks around the same ring. Each rank
//!   moves `2·(world − 1)/world` of the buffer — the ring property — and
//!   all ranks end holding the identical, fully-reduced buffer.
//! * [`ring_allreduce_sum_inmem`] — the same schedule as a pure function
//!   over all ranks' buffers (the algorithm oracle; validated against the
//!   naive full-mesh sum).
//! * [`barrier`], [`broadcast`], [`all_gather_f64`] — the control-plane
//!   collectives (star-shaped at the root — the messages are manifests and
//!   tokens, not the gradient payloads, so the ring optimization is spent
//!   where it pays).
//!
//! Wire representation: `f64` little-endian — the collective reduces in
//! f64, mirroring the f64-widened CPU compute engine; leaves keep their
//! storage dtype and the synced result is converted back on write-back.

use std::thread;

use t4_core::{Error, Result};

use crate::transport::Group;

// ---------------------------------------------------------------------
// Chunk layout
// ---------------------------------------------------------------------

/// The `[start, end)` element range of chunk `idx` of a flat buffer of
/// `numel` elements split into `world` chunks — contiguous, nearly equal,
/// remainders to the earlier chunks (a chunk may be empty when
/// `numel < world`).
pub fn chunk_range(numel: usize, world: usize, idx: usize) -> (usize, usize) {
    debug_assert!(idx < world.max(1));
    let base = numel / world;
    let rem = numel % world;
    let start = idx * base + idx.min(rem);
    let size = base + usize::from(idx < rem);
    (start, start + size)
}

fn f64s_to_le(v: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 8);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn le_bytes_to_f64s(b: &[u8]) -> Result<Vec<f64>> {
    if !b.len().is_multiple_of(8) {
        return Err(Error::Io(format!(
            "collective: malformed f64 payload ({} bytes, not a multiple of 8)",
            b.len()
        )));
    }
    Ok(b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect())
}

/// Full-duplex exchange: send `payload` to `dest` while concurrently
/// receiving from `src`, and return what arrived. Doing the send on a
/// scoped thread removes every ordering assumption — a blocking send can
/// never wait on the very peer that is waiting on us.
fn exchange(g: &dyn Group, dest: usize, src: usize, payload: Vec<u8>) -> Result<Vec<u8>> {
    thread::scope(|s| {
        let sender = s.spawn(move || g.send(dest, &payload));
        let received = g.recv(src);
        sender
            .join()
            .map_err(|_| Error::Io("collective: the send thread panicked".into()))??;
        received
    })
}

// ---------------------------------------------------------------------
// Ring all-reduce (the wire version, one process per rank)
// ---------------------------------------------------------------------

/// Ring all-reduce (sum) of one flat f64 buffer across the group. Every
/// participating process calls this with the same buffer length; on
/// return, every rank's `buf` holds the identical elementwise sum.
///
/// With `world == 1` this is the identity (nothing moves).
pub fn ring_allreduce_sum(g: &dyn Group, buf: &mut [f64]) -> Result<()> {
    let world = g.world_size();
    let rank = g.rank();
    if world == 1 {
        return Ok(());
    }
    let next = (rank + 1) % world;
    let prev = (rank + world - 1) % world;
    let numel = buf.len();

    // Phase 1 — reduce-scatter: step t sends chunk (rank − t) mod world and
    // accumulates the received chunk (rank − t − 1) mod world; after
    // world−1 steps rank r fully owns chunk (r + 1) mod world.
    for t in 0..world - 1 {
        let send_idx = (rank + world - t) % world;
        let recv_idx = (rank + world - t - 1) % world;
        let (s0, s1) = chunk_range(numel, world, send_idx);
        let payload = f64s_to_le(&buf[s0..s1]);
        let received = exchange(g, next, prev, payload)?;
        let got = le_bytes_to_f64s(&received)?;
        let (r0, r1) = chunk_range(numel, world, recv_idx);
        if got.len() != r1 - r0 {
            return Err(Error::InvalidArgument(format!(
                "collective: chunk length mismatch at step {t} (got {} elements, expected {}) \
                 — ranks are running different protocols",
                got.len(),
                r1 - r0
            )));
        }
        for (dst, src) in buf[r0..r1].iter_mut().zip(got.iter()) {
            *dst += src;
        }
    }

    // Phase 2 — all-gather: step t sends the reduced chunk (rank + 1 − t)
    // mod world and overwrites the local copy of the chunk received from
    // the previous rank. After world−1 steps every rank holds every
    // reduced chunk.
    for t in 0..world - 1 {
        let send_idx = (rank + 1 + world - t) % world;
        let recv_idx = (rank + world - t) % world;
        let (s0, s1) = chunk_range(numel, world, send_idx);
        let payload = f64s_to_le(&buf[s0..s1]);
        let received = exchange(g, next, prev, payload)?;
        let got = le_bytes_to_f64s(&received)?;
        let (r0, r1) = chunk_range(numel, world, recv_idx);
        if got.len() != r1 - r0 {
            return Err(Error::InvalidArgument(format!(
                "collective: chunk length mismatch in gather step {t} (got {} elements, \
                 expected {}) — ranks are running different protocols",
                got.len(),
                r1 - r0
            )));
        }
        buf[r0..r1].copy_from_slice(&got);
    }
    Ok(())
}

// ---------------------------------------------------------------------
// Ring all-reduce (the pure in-memory oracle over all ranks' buffers)
// ---------------------------------------------------------------------

/// The same ring schedule as a pure function over every rank's buffer at
/// once: `buffers[r]` is rank r's flat buffer, and on return every entry
/// holds the identical elementwise sum. This is the algorithm oracle —
/// validated against the naive full-mesh sum — and the reference the
/// wire version is tested against.
pub fn ring_allreduce_sum_inmem(buffers: &mut [Vec<f64>]) {
    let world = buffers.len();
    if world <= 1 {
        return;
    }
    let numel = buffers[0].len();
    // Reduce-scatter: step t moves rank r's partial chunk (r − t) mod world
    // to rank r+1, which accumulates it onto its copy.
    for t in 0..world - 1 {
        // Snapshot the outgoing messages first (each rank sends a disjoint
        // chunk), then apply the receives — the deterministic in-memory
        // image of the concurrent wire steps.
        let mut messages: Vec<(usize, usize, Vec<f64>)> = Vec::with_capacity(world);
        for (r, buf) in buffers.iter().enumerate() {
            let idx = (r + world - t) % world;
            let (s0, s1) = chunk_range(numel, world, idx);
            messages.push((r, idx, buf[s0..s1].to_vec()));
        }
        for (r, idx, msg) in messages {
            let (s0, s1) = chunk_range(numel, world, idx);
            let acc = &mut buffers[(r + 1) % world][s0..s1];
            for (dst, src) in acc.iter_mut().zip(msg.iter()) {
                *dst += src;
            }
        }
    }
    // All-gather: step t forwards the reduced chunk (r + 1 − t) mod world
    // from rank r to rank r+1, overwriting what is there.
    for t in 0..world - 1 {
        let mut messages: Vec<(usize, usize, Vec<f64>)> = Vec::with_capacity(world);
        for (r, buf) in buffers.iter().enumerate() {
            let idx = (r + 1 + world - t) % world;
            let (s0, s1) = chunk_range(numel, world, idx);
            messages.push((r, idx, buf[s0..s1].to_vec()));
        }
        for (r, idx, msg) in messages {
            let (s0, s1) = chunk_range(numel, world, idx);
            buffers[(r + 1) % world][s0..s1].copy_from_slice(&msg);
        }
    }
}

/// The naive reference: `sum = Σ over ranks`, every rank ends with it.
/// The oracle [`ring_allreduce_sum_inmem`] is validated against.
pub fn naive_allreduce_sum_inmem(buffers: &mut [Vec<f64>]) {
    let world = buffers.len();
    if world == 0 {
        return;
    }
    let numel = buffers[0].len();
    let mut total = vec![0.0f64; numel];
    for b in buffers.iter() {
        assert_eq!(b.len(), numel);
        for (dst, src) in total.iter_mut().zip(b.iter()) {
            *dst += src;
        }
    }
    for b in buffers.iter_mut() {
        b.copy_from_slice(&total);
    }
}

// ---------------------------------------------------------------------
// Control-plane collectives
// ---------------------------------------------------------------------

/// Barrier: every rank checks in with rank 0 and waits for the release.
/// Ranks that die surface as transport errors on their peers' next
/// collective — the timeout budget in the transport layer bounds the wait.
pub fn barrier(g: &dyn Group) -> Result<()> {
    let world = g.world_size();
    let rank = g.rank();
    if world == 1 {
        return Ok(());
    }
    if rank == 0 {
        for src in 1..world {
            let token = g.recv(src)?;
            if token != b"B" {
                return Err(Error::InvalidArgument(format!(
                    "barrier: rank {src} sent a malformed token"
                )));
            }
        }
        for dest in 1..world {
            g.send(dest, b"B")?;
        }
    } else {
        g.send(0, b"B")?;
        let release = g.recv(0)?;
        if release != b"B" {
            return Err(Error::InvalidArgument(
                "barrier: malformed release token from rank 0".into(),
            ));
        }
    }
    Ok(())
}

/// Broadcast `payload` from `root` to every rank. Returns the root's
/// payload on all ranks (star-shaped at the root — a control-plane
/// collective; the data plane is the ring).
pub fn broadcast(g: &dyn Group, root: usize, payload: Vec<u8>) -> Result<Vec<u8>> {
    if root >= g.world_size() {
        return Err(Error::InvalidArgument(format!(
            "broadcast: root {root} out of range (world {})",
            g.world_size()
        )));
    }
    if g.rank() == root {
        for dest in 0..g.world_size() {
            if dest != root {
                g.send(dest, &payload)?;
            }
        }
        Ok(payload)
    } else {
        g.recv(root)
    }
}

/// All-gather of one flat f64 buffer per rank: every rank returns the same
/// `world`-long vector (index = rank id). Star-shaped mesh exchange — used
/// for manifests and metrics, not the gradient payload.
pub fn all_gather_f64(g: &dyn Group, buf: &[f64]) -> Result<Vec<Vec<f64>>> {
    let world = g.world_size();
    let rank = g.rank();
    let mut out: Vec<Vec<f64>> = vec![Vec::new(); world];
    out[rank] = buf.to_vec();
    for dest in 0..world {
        if dest == rank {
            continue;
        }
        g.send(dest, &f64s_to_le(buf))?;
    }
    for (src, slot) in out.iter_mut().enumerate() {
        if src == rank {
            continue;
        }
        let bytes = g.recv(src)?;
        *slot = le_bytes_to_f64s(&bytes)?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport::InMemoryGroup;

    fn xorshift(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / 1024.0) - 0.5
            })
            .collect()
    }

    #[test]
    fn chunk_ranges_tile_the_buffer() {
        for (numel, world) in [(0, 4), (1, 4), (8, 4), (10, 3), (9, 5), (7, 7), (12, 1)] {
            let mut end = 0;
            for idx in 0..world {
                let (s, e) = chunk_range(numel, world, idx);
                assert_eq!(s, end, "gap before chunk {idx} ({numel}/{world})");
                assert!(e >= s);
                end = e;
            }
            assert_eq!(end, numel);
        }
    }

    #[test]
    fn inmem_ring_matches_naive_across_worlds() {
        // The ring and the naive sum add the same numbers in different
        // orders — the agreement is to f64 rounding (rel 1e-12), while the
        // cross-rank identity is exact by construction.
        let close = |a: &[f64], b: &[f64]| -> bool {
            a.iter()
                .zip(b.iter())
                .all(|(x, y)| (x - y).abs() <= 1e-12 * y.abs().max(1e-12))
        };
        for world in [1usize, 2, 3, 4, 5, 6] {
            for numel in [0usize, 1, 7, 16, 33] {
                let mut ring: Vec<Vec<f64>> = (0..world)
                    .map(|r| xorshift(numel, 100 + r as u64))
                    .collect();
                let mut naive = ring.clone();
                ring_allreduce_sum_inmem(&mut ring);
                naive_allreduce_sum_inmem(&mut naive);
                for (r, n) in ring.iter().zip(naive.iter()) {
                    assert!(close(r, n), "world {world} numel {numel}: {r:?} vs {n:?}");
                }
                // Every rank ends bit-identical to every other rank.
                for r in ring.iter().skip(1) {
                    assert_eq!(r, &ring[0]);
                }
            }
        }
    }

    #[test]
    fn inmem_ring_over_wire_groups_matches_naive() {
        // The wire protocol driven over the in-memory transport (one handle
        // per rank, collectives called by every rank in lockstep).
        for world in [1usize, 2, 3, 5] {
            let numel = 37;
            let g = InMemoryGroup::spawn(world);
            let mut bufs: Vec<Vec<f64>> = (0..world)
                .map(|r| xorshift(numel, 200 + r as u64))
                .collect();
            let mut naive = bufs.clone();
            naive_allreduce_sum_inmem(&mut naive);

            // Lockstep drive: each collective internally alternates
            // send/recv between ranks; drive every rank's phase-t step in
            // round-robin order. Since the wire version blocks inside
            // exchange (send first, then recv), a single-threaded driver
            // would deadlock — so drive it through threads, exactly like
            // real processes would run it.
            let handles: Vec<_> = g
                .into_iter()
                .enumerate()
                .map(|(r, grp)| {
                    let mut buf = std::mem::take(&mut bufs[r]);
                    thread::spawn(move || {
                        ring_allreduce_sum(&grp, &mut buf).unwrap();
                        (grp, buf)
                    })
                })
                .collect();
            let mut results = Vec::new();
            for h in handles {
                results.push(h.join().unwrap());
            }
            for ((grp, buf), expect) in results.iter().zip(naive.iter()) {
                assert!(
                    buf.iter()
                        .zip(expect.iter())
                        .all(|(x, y)| { (x - y).abs() <= 1e-12 * y.abs().max(1e-12) }),
                    "rank {} diverged: {buf:?} vs {expect:?}",
                    grp.rank()
                );
            }
        }
    }

    #[test]
    fn inmem_barrier_and_broadcast_and_gather() {
        for world in [1usize, 2, 4] {
            let groups = InMemoryGroup::spawn(world);
            // Drive every rank's collectives in order on threads.
            let handles: Vec<_> = groups
                .into_iter()
                .map(|g| {
                    thread::spawn(move || {
                        barrier(&g).unwrap();
                        let msg = broadcast(&g, 0, b"seed-config".to_vec()).unwrap();
                        assert_eq!(msg, b"seed-config");
                        let gathered = all_gather_f64(&g, &[g.rank() as f64, 9.0]).unwrap();
                        barrier(&g).unwrap();
                        (g.rank(), gathered)
                    })
                })
                .collect();
            let mut out = Vec::new();
            for h in handles {
                out.push(h.join().unwrap());
            }
            for (rank, gathered) in &out {
                assert_eq!(gathered.len(), world);
                for (r, bucket) in gathered.iter().enumerate() {
                    assert_eq!(bucket, &vec![r as f64, 9.0], "rank {rank} bucket {r}");
                }
            }
        }
    }

    #[test]
    fn broadcast_rejects_bad_root() {
        let groups = InMemoryGroup::spawn(2);
        assert!(broadcast(&groups[0], 2, vec![]).is_err());
    }

    #[test]
    fn le_f64_roundtrip_and_errors() {
        let v = vec![1.5f64, -2.25, 0.0, f64::MIN];
        let bytes = f64s_to_le(&v);
        assert_eq!(bytes.len(), 32);
        assert_eq!(le_bytes_to_f64s(&bytes).unwrap(), v);
        assert!(le_bytes_to_f64s(&[1, 2, 3]).is_err());
    }
}
