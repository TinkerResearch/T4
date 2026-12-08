//! The data-parallel layer: sharding, rank-local seeding and the
//! **gradient synchronization protocol** — the Phase 9 deliverable the
//! trainer drives at every optimizer-step boundary.
//!
//! The protocol, per sync point:
//!
//! 1. **Manifest agreement** — rank 0 broadcasts the parameter manifest
//!    (a name digest + the per-parameter element counts). Every rank
//!    checks it against its own parameter set; a model wired differently
//!    across ranks is a loud error, never a silent mis-sync;
//! 2. **Bucket fusion** — every rank flattens its accumulated gradients
//!    into one f64 bucket (the classic DDP gradient bucket — one
//!    collective for the whole window instead of one per parameter);
//! 3. **Ring all-reduce (sum)** — the [`crate::collectives::ring_allreduce`]
//!    schedule, each rank moving `2·(world−1)/world` of the bucket;
//! 4. **Mean + write-back** — the summed bucket is divided by the world
//!    size and written back onto every leaf via [`Var::set_grad`] (f64
//!    reduction, storage-dtype write-back — mirroring the f64-widened CPU
//!    compute engine). Every rank now holds the **bit-identical** mean
//!    gradient, so after the optimizer step every replica stays
//!    bit-identical — the DDP invariant the integration suite asserts.

use t4_autograd::Var;
use t4_core::{Error, Result, Shape};
use t4_tensor::Tensor;

use crate::collectives::{broadcast, ring_allreduce_sum};
use crate::transport::Group;

// ---------------------------------------------------------------------
// Sharding & seeding
// ---------------------------------------------------------------------

/// Rank `rank`'s contiguous slice of the global batch stream: batches
/// `[k·world + rank]` for every whole `k` — round-robin, so a resumed rank
/// re-derives its shard from the stream alone. Requires
/// `batches.len() % world == 0` (the mean-gradient semantics need equal
/// shards; the data engine's drop-last produces divisible counts).
pub fn shard_batches(batches: &[Tensor], world: usize, rank: usize) -> Result<Vec<Tensor>> {
    if world == 0 {
        return Err(Error::InvalidArgument(
            "shard_batches: world must be >= 1".into(),
        ));
    }
    if rank >= world {
        return Err(Error::InvalidArgument(format!(
            "shard_batches: rank {rank} out of range for world {world}"
        )));
    }
    if world == 1 {
        return Ok(batches.to_vec());
    }
    if batches.is_empty() {
        // An empty stream shards to empty shards; the trainer's own
        // "no batches" guard fires earlier.
        return Ok(Vec::new());
    }
    if !batches.len().is_multiple_of(world) {
        return Err(Error::InvalidArgument(format!(
            "shard_batches: {} batches do not divide evenly over world {world} — the \
             gradient average assumes equal per-rank shards (use the data engine's \
             drop-last, or trim to a multiple of the world)",
            batches.len()
        )));
    }
    let per = batches.len() / world;
    Ok(batches
        .chunks(per)
        .nth(rank)
        .expect("divisible split always yields rank's chunk")
        .to_vec())
}

/// The rank-local RNG seed derived from a run's base seed: splitmix64 of
/// `base ^ (rank+1)` — documented, deterministic, and rank-distinct so
/// per-rank initialization (dropout-free today, but shuffling and any
/// future stochastic augmentation) decorrelates replicas while the whole
/// run stays reproducible from `(base, world)`.
pub fn seed_for_rank(base: u64, rank: usize) -> u64 {
    let mut z = base ^ (rank as u64 + 1);
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// ---------------------------------------------------------------------
// The gradient-sync contract + the protocol
// ---------------------------------------------------------------------

/// The trainer-facing contract for one data-parallel process group: the
/// loop calls [`GradientSyncer::sync_gradients`] at every optimizer-step
/// boundary (before clipping — the clip must see the **global** gradient)
/// and [`GradientSyncer::barrier`] after every step to keep ranks in
/// lockstep.
///
/// Implemented for **every** [`Group`](crate::transport::Group) — the
/// contract is the collective surface itself.
pub trait GradientSyncer {
    /// The world size this syncer spans.
    fn world_size(&self) -> usize;
    /// This process's rank.
    fn rank(&self) -> usize;
    /// All-reduce (mean) the given parameters' accumulated gradients
    /// across the group and write the result back onto every leaf.
    fn sync_gradients(&self, params: &[&Var]) -> Result<()>;
    /// A lockstep barrier between optimizer steps.
    fn barrier(&self) -> Result<()>;
}

impl<G: Group> GradientSyncer for G {
    fn world_size(&self) -> usize {
        Group::world_size(self)
    }

    fn rank(&self) -> usize {
        Group::rank(self)
    }

    fn sync_gradients(&self, params: &[&Var]) -> Result<()> {
        sync_gradients(self, params)
    }

    fn barrier(&self) -> Result<()> {
        crate::collectives::barrier(self)
    }
}

/// The layout digest of the parameter surface (shape walk — order-
/// sensitive; the trainer walks parameters in one deterministic order on
/// every rank, so two identically-wired replicas agree and a differently
/// wired one is caught).
fn names_digest(params: &[&Var]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for p in params {
        // Identity proxy: the node id is process-local, so the digest uses
        // shape + numel — two models with identical shapes and counts line
        // up, which is what the manifest check is for (catching differently
        // *wired* replicas, e.g. different targets injected per rank).
        for d in p.dims() {
            h ^= d as u64;
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
        h ^= p.numel() as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    h
}

/// The manifest exchanged before every sync: digest of the parameter
/// layout + the per-parameter element counts.
fn encode_manifest(params: &[&Var]) -> Vec<u8> {
    let digest = names_digest(params);
    let mut out = Vec::with_capacity(8 + 4 + params.len() * 8);
    out.extend_from_slice(&digest.to_be_bytes());
    out.extend_from_slice(&(params.len() as u32).to_be_bytes());
    for p in params {
        out.extend_from_slice(&(p.numel() as u64).to_be_bytes());
    }
    out
}

fn manifest_matches(manifest: &[u8], params: &[&Var]) -> Result<()> {
    let local = encode_manifest(params);
    if manifest != local.as_slice() {
        return Err(Error::InvalidArgument(
            "ddp sync: the parameter manifests disagree across ranks — the replicas are \
             wired differently (same optimizer surface required on every rank)"
                .into(),
        ));
    }
    Ok(())
}

/// All-reduce (mean) the accumulated gradients of `params` across the
/// group, in one fused bucket, and write the mean back onto every leaf.
/// Every rank must call this with the same parameter surface.
///
/// The reduction is a **sum then divide** (not summing pre-scaled halves):
/// the mean is the classic DDP gradient contract — with equal per-rank
/// shards the mean of per-rank mean-gradients is the global mean
/// gradient, exactly what a single process computes over the union.
pub fn sync_gradients(g: &dyn Group, params: &[&Var]) -> Result<()> {
    if params.is_empty() {
        return Err(Error::InvalidArgument(
            "sync_gradients: no parameters — nothing to synchronize".into(),
        ));
    }
    let world = g.world_size();
    if world == 1 {
        return Ok(()); // single-rank sync is the identity
    }

    // 1. Manifest agreement (root broadcasts, everyone checks).
    let root_manifest = if g.rank() == 0 {
        encode_manifest(params)
    } else {
        Vec::new()
    };
    let manifest = broadcast(g, 0, root_manifest)?;
    manifest_matches(&manifest, params)?;

    // 2. Fuse the local gradients (f64-widened) into one bucket.
    let mut bucket: Vec<f64> = Vec::with_capacity(params.iter().map(|p| p.numel()).sum());
    for p in params {
        let grad = p.grad().ok_or_else(|| {
            Error::InvalidArgument(
                "ddp sync: a parameter has no accumulated gradient at the sync point — \
                 every rank must run the same micro-batches-per-step window"
                    .into(),
            )
        })?;
        if !grad.dtype().is_float() {
            return Err(Error::InvalidArgument(format!(
                "ddp sync: gradient dtype {} is not a float — the collective supports float \
                 leaves (F32/F64 storage)",
                grad.dtype()
            )));
        }
        bucket.extend_from_slice(&grad.to_f64s());
    }

    // 3. Ring all-reduce (sum) + 4. mean.
    ring_allreduce_sum(g, &mut bucket)?;
    let denom = world as f64;
    for v in bucket.iter_mut() {
        *v /= denom;
    }

    // 5. Write the mean back onto every leaf (storage dtype preserved).
    let mut off = 0usize;
    for p in params {
        let n = p.numel();
        let dims: Vec<usize> = p.dims();
        let shape = Shape::new(dims).map_err(|e| {
            Error::InvalidArgument(format!("ddp sync: parameter shape is invalid: {e}"))
        })?;
        let t = Tensor::from_f64s(bucket[off..off + n].to_vec(), shape, p.dtype())?;
        p.set_grad(t)?;
        off += n;
    }
    debug_assert_eq!(off, bucket.len());
    Ok(())
}

/// Convenience: the total gradient bytes moved per sync per rank (the
/// ring's `2·(world−1)/world` of the bucket) — what the example prints
/// and BENCHMARKS.md records.
pub fn sync_bytes_moved(params: &[&Var], world: usize) -> usize {
    let elems: usize = params.iter().map(|p| p.numel()).sum();
    if world <= 1 {
        return 0;
    }

    2 * (world - 1) * elems * 8 / world
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::DType;

    fn var(v: Vec<f32>, dims: Vec<usize>) -> Var {
        Var::from_f32s(v, Shape::new(dims).unwrap(), true).unwrap()
    }

    #[test]
    fn seed_for_rank_is_deterministic_and_distinct() {
        assert_eq!(seed_for_rank(42, 0), seed_for_rank(42, 0));
        assert_eq!(seed_for_rank(42, 3), seed_for_rank(42, 3));
        assert_ne!(seed_for_rank(42, 0), seed_for_rank(42, 1));
        assert_ne!(seed_for_rank(7, 2), seed_for_rank(8, 2));
        // 0 is a special seed for Tensor::rand's xorshift; the derivation
        // must still produce a non-degenerate value.
        assert_ne!(seed_for_rank(0, 0), 0);
    }

    #[test]
    fn shard_batches_validates_and_slices() {
        let mk = |n: i32| {
            Tensor::from_f64s(
                vec![n as f64; 4],
                Shape::new(vec![2, 2]).unwrap(),
                DType::F32,
            )
            .unwrap()
        };
        let batches: Vec<Tensor> = (0..6).map(mk).collect();
        let s0 = shard_batches(&batches, 2, 0).unwrap();
        let s1 = shard_batches(&batches, 2, 1).unwrap();
        assert_eq!(s0.len(), 3);
        assert_eq!(s1.len(), 3);
        let whole = shard_batches(&batches, 1, 0).unwrap();
        assert_eq!(whole.len(), 6);
        assert!(shard_batches(&batches, 4, 0).is_err()); // 6 % 4 != 0
        assert!(shard_batches(&batches, 2, 2).is_err()); // rank out of range
    }

    #[test]
    fn empty_shard_is_permitted_zero_batches() {
        // Explicit: a zero-length stream shards to zero batches per rank
        // (the trainer's "no batches" guard fires earlier).
        assert_eq!(shard_batches(&[], 2, 0).unwrap().len(), 0);
    }

    #[test]
    fn manifest_digest_depends_on_shapes() {
        let a = var(vec![1.0; 4], vec![2, 2]);
        let b = var(vec![1.0; 4], vec![4, 1]);
        let c = var(vec![1.0; 4], vec![2, 2]);
        assert_eq!(names_digest(&[&a]), names_digest(&[&c]));
        assert_ne!(names_digest(&[&a]), names_digest(&[&b]));
        assert_ne!(names_digest(&[&a]), names_digest(&[&a, &c]));
    }

    #[test]
    fn manifest_check_catches_disagreement() {
        let a = var(vec![1.0; 4], vec![2, 2]);
        let b = var(vec![1.0; 6], vec![6, 1]);
        let local = encode_manifest(&[&a]);
        assert!(manifest_matches(&local, &[&a]).is_ok());
        let other = encode_manifest(&[&b]);
        assert!(manifest_matches(&other, &[&a]).is_err());
    }

    #[test]
    fn sync_bytes_formula() {
        let a = var(vec![1.0; 100], vec![100]);
        // world 4: 2 * 3/4 of 100 elems * 8 bytes = 1200
        assert_eq!(sync_bytes_moved(&[&a], 4), 1200);
        assert_eq!(sync_bytes_moved(&[&a], 1), 0);
    }
}
