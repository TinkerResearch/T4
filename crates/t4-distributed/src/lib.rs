//! `t4-distributed` — multi-GPU / multi-node training. **Phase 9.**
//!
//! What is real and validated here (all on this machine, no GPU needed):
//!
//! * a **process group** over framed TCP ([`TcpGroup`]) — a full mesh
//!   over loopback with retry-based rendezvous, so N real OS processes
//!   train N replicas; `InMemoryGroup` mirrors the socket semantics with
//!   in-process mailboxes for protocol-level unit tests;
//! * the **collectives** ([`ring_allreduce_sum`], [`barrier`],
//!   [`broadcast`], [`all_gather_f64`]) — the ring all-reduce is the
//!   classic two-phase schedule (reduce-scatter + all-gather), each rank
//!   moving `2·(world−1)/world` of the buffer, every rank ending
//!   bit-identical;
//! * **data-parallel training** ([`sync_gradients`], the
//!   [`GradientSyncer`] contract the `t4-trainer` loop drives): the
//!   manifest-checked, fused-bucket, ring-reduced **mean gradient**
//!   written back onto every leaf — after every optimizer step the
//!   replicas are bit-identical (the DDP invariant the integration suite
//!   asserts);
//! * **distributed checkpoints** (the sharded format in
//!   [`crate::checkpoint`]): model + trainer state from rank 0, the
//!   optimizer state sharded across `optimizer-shard-r{r}.safetensors`
//!   files with a strict manifest-checked restore.
//!
//! What is honestly *not* here: the NCCL/driver-level GPU transport —
//! [`init_nccl`] returns an explicit pending-GPU error like every `.cu`
//! runtime since Phase 3; and the in-memory optimizer state remains
//! replicated (classic DDP) — the *checkpoint* is what is sharded.

mod checkpoint;
mod collectives;
mod datapar;
mod transport;

pub use checkpoint::{
    read_distributed_checkpoint, save_distributed_checkpoint, shard_index_for,
    DistributedCheckpoint, DistributedManifest,
};
pub use collectives::{
    all_gather_f64, barrier, broadcast, chunk_range, naive_allreduce_sum_inmem, ring_allreduce_sum,
    ring_allreduce_sum_inmem,
};
pub use datapar::{seed_for_rank, shard_batches, sync_bytes_moved, sync_gradients, GradientSyncer};
pub use transport::{Group, InMemoryGroup, TcpGroup};

/// Number of participating processes in this process's group (1 until a
/// group is built; the group object is the multi-rank surface).
pub fn world_size() -> usize {
    1
}

/// Rank of this process (0 until a group is built).
pub fn rank() -> usize {
    0
}

/// True only when more than one process participates.
pub fn is_distributed() -> bool {
    world_size() > 1
}

/// The NCCL / driver-level p2p transport for GPU-resident tensors. This is
/// the Phase 9 surface that needs a GPU machine: like every CUDA kernel
/// since Phase 3, it is a loud explicit error until then — never a silent
/// fallback to something slower.
pub fn init_nccl() -> t4_core::Result<()> {
    Err(t4_core::Error::NotImplemented(
        "NCCL process group (Phase 9 GPU transport): pending a GPU-equipped machine — the \
         CPU transport (TcpGroup) is the validated path today; the collective layer above \
         it (ring all-reduce, gradient sync) is transport-independent"
            .into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_process_world_is_honest() {
        assert_eq!(world_size(), 1);
        assert_eq!(rank(), 0);
        assert!(!is_distributed());
    }

    #[test]
    fn nccl_is_an_explicit_pending_gpu_error() {
        let err = init_nccl().err().unwrap().to_string();
        assert!(err.contains("not implemented"), "{err}");
        assert!(err.contains("Phase 9"), "{err}");
        assert!(err.contains("GPU"), "{err}");
    }
}
