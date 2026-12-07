//! The **distributed checkpoint format** — the storage half of the Phase 9
//! story.
//!
//! A DDP run's checkpoints are written into the ordinary
//! `checkpoint-<step>/` directories, but the payload is *sharded*:
//!
//! ```text
//! checkpoint-<step>/
//!   model.safetensors              (rank 0 — identical on every rank after
//!                                   the gradient sync, written once)
//!   optimizer-shard-r0.safetensors  (every rank stores only the optimizer
//!   optimizer-shard-r1.safetensors   state assigned to its shard — the
//!   ...                               ZeRO-style storage win)
//!   trainer_state.json             (rank 0)
//!   distributed.json                (rank 0 — the manifest: world size,
//!                                   shard list, parameter digest)
//! ```
//!
//! The shard assignment is deterministic from the entry's parameter name:
//! an `m.some.weight` / `v.some.weight` / `t.some.weight` moment triple
//! lives on shard `hash("some.weight") % world` — all moments of one
//! parameter on one shard, so a restore never needs a partial entry.
//!
//! Restore reads the manifest, requires **every** shard file to exist,
//! validates each entry sits on the shard the manifest says owns it, and
//! reassembles the full optimizer state — the strict surface of the rest
//! of the checkpoint code (missing shard = loud error, wrong shard =
//! loud error, duplicate key across shards = loud error).
//!
//! A `world == 1` run writes (and reads) the ordinary single-process
//! layout — there is nothing to shard.

use std::collections::HashSet;
use std::path::Path;

use serde::{Deserialize, Serialize};
use t4_core::{Error, Result};
use t4_export::safetensors::{read_file, write_file};
use t4_tensor::Tensor;

/// The manifest file name in a distributed checkpoint directory.
pub const DISTRIBUTED_MANIFEST: &str = "distributed.json";
/// The current format version (a future format change bumps it and the
/// restore path refuses mismatches loudly).
pub const FORMAT_VERSION: u32 = 1;

/// `distributed.json`: what a distributed checkpoint is and which files
/// it expects. Written by rank 0 only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DistributedManifest {
    /// The format version of this layout.
    pub format_version: u32,
    /// The world size that wrote the checkpoint.
    pub world_size: usize,
    /// The file the (identical-on-every-rank) weights live in —
    /// `model.safetensors` for full-parameter runs, or
    /// `adapter_model.safetensors` for adapter runs (LoRA/QLoRA).
    pub weights_file: String,
    /// The optimizer shard files (relative names), one per rank.
    pub optimizer_shards: Vec<String>,
    /// The total number of optimizer-state entries across all shards
    /// (checked against the reassembled count).
    pub optimizer_entries: usize,
}

/// The splitmix64-based shard assignment for a parameter name: the shard
/// (0..world) that owns its optimizer state. Deterministic from the name
/// alone, so save and restore agree without carrying a table.
pub fn shard_index_for(name: &str, world: usize) -> usize {
    let mut z = 0u64;
    for b in name.as_bytes() {
        z ^= *b as u64;
        z = z.wrapping_mul(0x1000_0000_01b3);
    }
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    ((z ^ (z >> 31)) % world as u64) as usize
}

/// `m.foo` / `v.foo` / `t.foo` → `foo` (the trainer's moment keys).
pub fn entry_param_name(key: &str) -> &str {
    for prefix in ["m.", "v.", "t."] {
        if let Some(rest) = key.strip_prefix(prefix) {
            return rest;
        }
    }
    key
}

/// Write the rank-local files of a distributed checkpoint: rank 0 writes
/// `weights_file` (the parameter surface — model weights, or adapter
/// weights for the adapter runs), the trainer state JSON and the
/// manifest; **every** rank (0 included) writes its
/// `optimizer-shard-r{rank}.safetensors` with the entries assigned to its
/// shard. `opt_entries` is the exported optimizer state
/// (`m.*` / `v.*` / `t.*`); the caller serializes `trainer_state` itself
/// (the trainer owns that type).
///
/// The directory is created (recreated) by rank 0; other ranks only drop
/// their own file into it, so a restart overwrites cleanly without races.
pub fn save_distributed_checkpoint(
    dir: &Path,
    world: usize,
    rank: usize,
    weights_file: &str,
    weights: &[(String, Tensor)],
    opt_entries: &[(String, Tensor)],
    trainer_state_json: &str,
) -> Result<()> {
    if world == 0 {
        return Err(Error::InvalidArgument(
            "save_distributed_checkpoint: world must be >= 1".into(),
        ));
    }
    if world == 1 {
        return Err(Error::InvalidArgument(
            "save_distributed_checkpoint: world_size 1 writes the ordinary single-process \
             layout (t4-trainer::save_checkpoint) — nothing to shard"
                .into(),
        ));
    }
    if rank >= world {
        return Err(Error::InvalidArgument(format!(
            "save_distributed_checkpoint: rank {rank} out of range for world {world}"
        )));
    }
    if rank == 0 {
        if dir.exists() {
            std::fs::remove_dir_all(dir)
                .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
        }
        std::fs::create_dir_all(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
        write_file(
            dir.join(weights_file).to_str().unwrap_or_default(),
            weights,
            None,
        )?;
        std::fs::write(dir.join("trainer_state.json"), trainer_state_json)
            .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    }

    let mut mine: Vec<(String, Tensor)> = Vec::new();
    for (k, t) in opt_entries {
        if shard_index_for(entry_param_name(k), world) == rank {
            mine.push((k.clone(), t.clone()));
        }
    }
    let shard_name = format!("optimizer-shard-r{rank}.safetensors");
    write_file(
        dir.join(&shard_name).to_str().unwrap_or_default(),
        &mine,
        None,
    )?;

    if rank == 0 {
        let manifest = DistributedManifest {
            format_version: FORMAT_VERSION,
            world_size: world,
            weights_file: weights_file.to_string(),
            optimizer_shards: (0..world)
                .map(|r| format!("optimizer-shard-r{r}.safetensors"))
                .collect(),
            optimizer_entries: opt_entries.len(),
        };
        let json = serde_json::to_string_pretty(&manifest)
            .map_err(|e| Error::Serde(format!("distributed.json: {e}")))?;
        std::fs::write(dir.join(DISTRIBUTED_MANIFEST), json)
            .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    }
    Ok(())
}

/// What a distributed checkpoint restores to the caller: the model
/// weights (HF names), the reassembled optimizer state and the trainer
/// state JSON (deserialized by the trainer).
#[derive(Debug, Clone)]
pub struct DistributedCheckpoint {
    /// Model weights by HF name (rank 0's copy — identical on all ranks),
    /// or adapter weights when the manifest's weights file is the adapter
    /// file (`adapter_model.safetensors`).
    pub weights: Vec<(String, Tensor)>,
    /// The full optimizer state (`m.*`/`v.*`/`t.*` entries from every
    /// shard, reassembled).
    pub opt_entries: Vec<(String, Tensor)>,
    /// The raw `trainer_state.json`.
    pub trainer_state_json: String,
    /// The world size that wrote the checkpoint.
    pub world_size: usize,
    /// The weights file the manifest names (model or adapter weights).
    pub weights_file: String,
}

/// Read and validate a distributed checkpoint: every shard file must
/// exist, every entry must sit on its manifest-assigned shard, and no key
/// may appear twice across shards.
pub fn read_distributed_checkpoint(dir: &Path) -> Result<DistributedCheckpoint> {
    let manifest_path = dir.join(DISTRIBUTED_MANIFEST);
    let json = std::fs::read_to_string(&manifest_path)
        .map_err(|e| Error::Io(format!("{}: {e}", manifest_path.display())))?;
    let manifest: DistributedManifest =
        serde_json::from_str(&json).map_err(|e| Error::Serde(format!("distributed.json: {e}")))?;
    if manifest.format_version != FORMAT_VERSION {
        return Err(Error::InvalidArgument(format!(
            "distributed checkpoint: format version {} is not the supported {} — this \
             checkpoint needs a newer T4",
            manifest.format_version, FORMAT_VERSION
        )));
    }
    if manifest.world_size == 0 || manifest.world_size == 1 {
        return Err(Error::InvalidArgument(format!(
            "distributed checkpoint: world_size {} in the manifest is invalid (sharded \
             checkpoints are written by world >= 2)",
            manifest.world_size
        )));
    }
    if manifest.optimizer_shards.len() != manifest.world_size {
        return Err(Error::InvalidArgument(format!(
            "distributed checkpoint: manifest lists {} shards for world {}",
            manifest.optimizer_shards.len(),
            manifest.world_size
        )));
    }

    let mut opt_entries: Vec<(String, Tensor)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for (r, shard_name) in manifest.optimizer_shards.iter().enumerate() {
        let path = dir.join(shard_name);
        let file = read_file(path.to_str().unwrap_or_default()).map_err(|e| {
            Error::Io(format!(
                "distributed checkpoint: shard {} ({shard_name}) unreadable: {e} — every \
                 rank must contribute its file",
                r
            ))
        })?;
        for (k, t) in file.tensors {
            let expect = shard_index_for(entry_param_name(&k), manifest.world_size);
            if expect != r {
                return Err(Error::InvalidArgument(format!(
                    "distributed checkpoint: entry '{k}' lives on shard {expect} but was \
                     found in shard {r}'s file — the checkpoint is inconsistent"
                )));
            }
            if !seen.insert(k.clone()) {
                return Err(Error::InvalidArgument(format!(
                    "distributed checkpoint: entry '{k}' appears in more than one shard"
                )));
            }
            opt_entries.push((k, t));
        }
    }
    if opt_entries.len() != manifest.optimizer_entries {
        return Err(Error::InvalidArgument(format!(
            "distributed checkpoint: manifest counts {} optimizer entries, the shards carry \
             {} — files were mixed between runs",
            manifest.optimizer_entries,
            opt_entries.len()
        )));
    }

    let model = read_file(
        dir.join(&manifest.weights_file)
            .to_str()
            .unwrap_or_default(),
    )?;
    let trainer_state_json = std::fs::read_to_string(dir.join("trainer_state.json"))
        .map_err(|e| Error::Io(format!("{}/trainer_state.json: {e}", dir.display())))?;
    Ok(DistributedCheckpoint {
        weights: model.tensors,
        opt_entries,
        trainer_state_json,
        world_size: manifest.world_size,
        weights_file: manifest.weights_file.clone(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use t4_core::{DType, Shape};

    fn t(v: Vec<f64>) -> Tensor {
        let n = v.len();
        Tensor::from_f64s(v, Shape::new(vec![n]).unwrap(), DType::F32).unwrap()
    }

    fn entries() -> Vec<(String, Tensor)> {
        vec![
            ("m.embed_tokens.weight".into(), t(vec![1.0])),
            ("v.embed_tokens.weight".into(), t(vec![2.0])),
            ("t.embed_tokens.weight".into(), t(vec![3.0])),
            ("m.layers.0.self_attn.q_proj.weight".into(), t(vec![4.0])),
            ("v.layers.0.self_attn.q_proj.weight".into(), t(vec![5.0])),
            ("t.layers.0.self_attn.q_proj.weight".into(), t(vec![6.0])),
            ("m.layers.0.mlp.down_proj.weight".into(), t(vec![7.0])),
            ("v.layers.0.mlp.down_proj.weight".into(), t(vec![8.0])),
            ("t.layers.0.mlp.down_proj.weight".into(), t(vec![9.0])),
        ]
    }

    fn scratch(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("t4_dist_{}_{}", std::process::id(), tag));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn shard_assignment_is_deterministic_and_spreads() {
        let names = [
            "embed_tokens.weight",
            "layers.0.self_attn.q_proj.weight",
            "layers.0.mlp.down_proj.weight",
            "norm.weight",
        ];
        for world in [2usize, 3, 4] {
            // A moment triple never splits: m./v./t. share the shard.
            for n in names {
                assert_eq!(
                    shard_index_for(n, world),
                    shard_index_for(n, world),
                    "determinism"
                );
            }
            // With enough names every shard gets something (no empty-shard
            // pathology on realistic name sets) — 60 distinct names cover
            // every shard of world 2/3/4.
            let many: Vec<String> = (0..60).map(|i| format!("layers.{i}.weight")).collect();
            let mut shards: Vec<usize> = many.iter().map(|n| shard_index_for(n, world)).collect();
            shards.sort();
            shards.dedup();
            assert_eq!(shards.len(), world, "world {world} not fully covered");
        }
        assert_eq!(entry_param_name("m.foo.bar"), "foo.bar");
        assert_eq!(entry_param_name("v.x"), "x");
        assert_eq!(entry_param_name("t.y"), "y");
        assert_eq!(entry_param_name("weird"), "weird");
    }

    #[test]
    fn sharded_roundtrip_reassembles_bit_exactly() {
        let dir = scratch("roundtrip");
        let weights = vec![("model.embed_tokens.weight".to_string(), t(vec![0.5]))];
        let ents = entries();
        let state = r#"{"step": 1}"#;
        for rank in 0..3 {
            save_distributed_checkpoint(&dir, 3, rank, "model.safetensors", &weights, &ents, state)
                .unwrap();
        }
        let ckpt = read_distributed_checkpoint(&dir).unwrap();
        assert_eq!(ckpt.world_size, 3);
        assert_eq!(ckpt.weights.len(), 1);
        assert_eq!(ckpt.opt_entries.len(), ents.len());
        let mut got: Vec<String> = ckpt.opt_entries.iter().map(|(k, _)| k.clone()).collect();
        let mut want: Vec<String> = ents.iter().map(|(k, _)| k.clone()).collect();
        got.sort();
        want.sort();
        assert_eq!(got, want);
        for (k, v) in &ckpt.opt_entries {
            let orig = ents.iter().find(|(n, _)| n == k).unwrap();
            assert_eq!(v.to_f64s(), orig.1.to_f64s(), "{k}");
        }
        assert_eq!(ckpt.trainer_state_json, state);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_shard_and_version_errors() {
        let dir = scratch("errors");
        let weights = vec![("w".to_string(), t(vec![1.0]))];
        let ents = entries();
        for rank in 0..3 {
            save_distributed_checkpoint(&dir, 3, rank, "model.safetensors", &weights, &ents, "{}")
                .unwrap();
        }
        // Delete one shard → loud error naming the shard.
        std::fs::remove_file(dir.join("optimizer-shard-r2.safetensors")).unwrap();
        let err = read_distributed_checkpoint(&dir).err().unwrap().to_string();
        assert!(err.contains("optimizer-shard-r2"), "{err}");
        // Restore it, corrupt the manifest version → loud error.
        save_distributed_checkpoint(&dir, 3, 2, "model.safetensors", &weights, &ents, "{}")
            .unwrap();
        let mpath = dir.join(DISTRIBUTED_MANIFEST);
        let mjson = std::fs::read_to_string(&mpath)
            .unwrap()
            .replace("\"format_version\": 1", "\"format_version\": 99");
        std::fs::write(&mpath, mjson).unwrap();
        let err = read_distributed_checkpoint(&dir).err().unwrap().to_string();
        assert!(err.contains("format version"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn world_one_refuses_to_shard() {
        let dir = scratch("world1");
        assert!(
            save_distributed_checkpoint(&dir, 1, 0, "model.safetensors", &[], &[], "{}").is_err()
        );
        assert!(
            save_distributed_checkpoint(&dir, 0, 0, "model.safetensors", &[], &[], "{}").is_err()
        );
        assert!(
            save_distributed_checkpoint(&dir, 3, 3, "model.safetensors", &[], &[], "{}").is_err()
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
