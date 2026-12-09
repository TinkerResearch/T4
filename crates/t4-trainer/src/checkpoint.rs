//! Checkpoint integrity, atomic writes and discovery (v1.0.2).
//!
//! A Colab runtime can disappear at any moment. A checkpoint that is
//! half-written is worse than none: auto-recovery would restore garbage.
//! Every T4 checkpoint is therefore written into a sibling temporary
//! directory, fsynced, and **renamed** into place only when complete; a
//! `manifest.json` records every file's byte length and a 64-bit FNV-1a
//! checksum, plus the trainer-config fingerprint and the model/quant
//! configs. [`validate_checkpoint`] re-checks all of it before a resume,
//! and [`latest_valid_checkpoint`] skips corrupt directories instead of
//! silently loading them.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use t4_core::{Error, Result};
use t4_models::CausalLM;

use crate::{TrainerConfig, TrainerState};

/// Checkpoint format version written by this release.
pub const CHECKPOINT_FORMAT_VERSION: u32 = 2;

/// One file recorded in the manifest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ManifestFile {
    pub name: String,
    pub bytes: u64,
    pub checksum: String,
}

/// The manifest written into every checkpoint directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointManifest {
    pub format_version: u32,
    pub t4_version: String,
    pub step: usize,
    pub mode: String,
    pub config_fingerprint: String,
    pub model_config: String,
    pub quant_config: Option<String>,
    pub files: Vec<ManifestFile>,
}

/// What [`validate_checkpoint`] returns.
#[derive(Debug, Clone)]
pub struct CheckpointInfo {
    pub path: PathBuf,
    pub step: usize,
    pub mode: String,
    pub config_fingerprint: String,
    pub files: usize,
    pub bytes: u64,
}

/// 64-bit FNV-1a (a checksum, not a cryptographic digest — enough to catch
/// truncated/torn writes, which is the failure mode atomic rename guards).
pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn checksum_file(path: &Path) -> Result<(u64, u64)> {
    let bytes = std::fs::read(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    Ok((bytes.len() as u64, fnv64(&bytes)))
}

/// Open an existing file for `sync_all`.
///
/// Windows' `FlushFileBuffers` requires a handle with write access, so a
/// read-only `File::open` handle fails with `ERROR_ACCESS_DENIED` there.
/// Checkpoints are always writable when we sync them, so ask for both.
fn open_for_sync(path: &Path) -> Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))
}

fn fsync_tree(dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(dir).map_err(|e| Error::Io(format!("{}: {e}", dir.display())))? {
        let entry = entry.map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
        let path = entry.path();
        if path.is_dir() {
            fsync_tree(&path)?;
        } else {
            open_for_sync(&path)?
                .sync_all()
                .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        }
    }
    Ok(())
}

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Run `write` against a temporary sibling directory, fsync it, then
/// rename it to `final_dir`. The final directory only ever appears
/// complete.
pub fn atomic_write_dir<F>(final_dir: &Path, write: F) -> Result<()>
where
    F: FnOnce(&Path) -> Result<()>,
{
    let parent = final_dir.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| Error::Io(format!("{}: {e}", parent.display())))?;
    let name = final_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("checkpoint");
    let tmp = parent.join(format!(
        ".{}.tmp-{}-{}",
        name,
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    if tmp.exists() {
        std::fs::remove_dir_all(&tmp).map_err(|e| Error::Io(format!("{}: {e}", tmp.display())))?;
    }
    std::fs::create_dir_all(&tmp).map_err(|e| Error::Io(format!("{}: {e}", tmp.display())))?;
    let result = write(&tmp);
    if let Err(e) = result {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    fsync_tree(&tmp)?;
    if final_dir.exists() {
        std::fs::remove_dir_all(final_dir)
            .map_err(|e| Error::Io(format!("{}: {e}", final_dir.display())))?;
    }
    std::fs::rename(&tmp, final_dir).map_err(|e| {
        let _ = std::fs::remove_dir_all(&tmp);
        Error::Io(format!(
            "atomic checkpoint rename {} -> {}: {e}",
            tmp.display(),
            final_dir.display()
        ))
    })?;
    Ok(())
}

/// Write `manifest.json` describing every file currently in `dir`.
pub fn write_manifest(
    dir: &Path,
    model: &CausalLM,
    state: &TrainerState,
    config: &TrainerConfig,
    mode: &str,
) -> Result<()> {
    let mut files = Vec::new();
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.file_name().and_then(|n| n.to_str()) != Some("manifest.json"))
        .collect();
    entries.sort();
    let mut total = 0u64;
    for p in entries {
        let (bytes, sum) = checksum_file(&p)?;
        total += bytes;
        files.push(ManifestFile {
            name: p
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_string(),
            bytes,
            checksum: format!("{sum:016x}"),
        });
    }
    let manifest = CheckpointManifest {
        format_version: CHECKPOINT_FORMAT_VERSION,
        t4_version: env!("CARGO_PKG_VERSION").to_string(),
        step: state.step,
        mode: mode.to_string(),
        config_fingerprint: config.fingerprint(),
        model_config: model.config().to_hf_json()?,
        quant_config: model
            .quant_config()
            .map(|q| serde_json::to_string(&q).unwrap_or_else(|_| "{}".to_string())),
        files,
    };
    let json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| Error::Serde(format!("manifest: {e}")))?;
    let path = dir.join("manifest.json");
    std::fs::write(&path, json).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    // Include the manifest itself in the fsync.
    open_for_sync(&path)?
        .sync_all()
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let _ = total;
    Ok(())
}

/// The scheduler state persisted alongside the optimizer (v1.0.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchedulerState {
    pub schedule: String,
    pub base_lr: f64,
    pub warmup_steps: usize,
    pub step: usize,
}

/// The dataset walk position persisted alongside the trainer state.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DatasetState {
    pub epoch: usize,
    pub batch_index: usize,
    pub micro_total: usize,
}

/// Write `scheduler_state.json`, `rng_state` and `dataset_state.json`.
///
/// The LR schedule is stateless (it is recomputed from the step counter),
/// so these files are a cross-check and a record, not a hidden dependency;
/// `validate_runtime_state` refuses a resume whose schedule differs.
pub fn write_runtime_state(dir: &Path, state: &TrainerState, config: &TrainerConfig) -> Result<()> {
    let sched = SchedulerState {
        schedule: format!("{:?}", config.schedule).to_lowercase(),
        base_lr: config.learning_rate,
        warmup_steps: config.warmup_steps,
        step: state.step,
    };
    let json = serde_json::to_string_pretty(&sched)
        .map_err(|e| Error::Serde(format!("scheduler_state: {e}")))?;
    std::fs::write(dir.join("scheduler_state.json"), json)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    std::fs::write(dir.join("rng_state"), config.seed.to_le_bytes())
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    let ds = DatasetState {
        epoch: state.dataset_epoch,
        batch_index: state.dataset_batch_index,
        micro_total: state.micro_total,
    };
    let json = serde_json::to_string_pretty(&ds)
        .map_err(|e| Error::Serde(format!("dataset_state: {e}")))?;
    std::fs::write(dir.join("dataset_state.json"), json)
        .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?;
    Ok(())
}

/// Validate the runtime-state files against the live config/state.
pub fn validate_runtime_state(
    dir: &Path,
    state: &TrainerState,
    config: &TrainerConfig,
) -> Result<()> {
    let sched_path = dir.join("scheduler_state.json");
    if sched_path.is_file() {
        let raw = std::fs::read_to_string(&sched_path)
            .map_err(|e| Error::Io(format!("{}: {e}", sched_path.display())))?;
        let saved: SchedulerState = serde_json::from_str(&raw)
            .map_err(|e| Error::Serde(format!("{}: {e}", sched_path.display())))?;
        if saved.schedule != format!("{:?}", config.schedule).to_lowercase()
            || saved.base_lr != config.learning_rate
            || saved.warmup_steps != config.warmup_steps
        {
            return Err(Error::InvalidArgument(format!(
                "checkpoint {} scheduler state ({:?}, lr {}, warmup {}) does not match the \
                 current config ({:?}, lr {}, warmup {})",
                dir.display(),
                saved.schedule,
                saved.base_lr,
                saved.warmup_steps,
                config.schedule,
                config.learning_rate,
                config.warmup_steps
            )));
        }
    }
    let rng_path = dir.join("rng_state");
    if rng_path.is_file() {
        let bytes = std::fs::read(&rng_path)
            .map_err(|e| Error::Io(format!("{}: {e}", rng_path.display())))?;
        if bytes.len() == 8 {
            let seed = u64::from_le_bytes(bytes[..8].try_into().expect("8 bytes"));
            if seed != config.seed {
                return Err(Error::InvalidArgument(format!(
                    "checkpoint {} rng seed {seed} differs from the configured seed {}",
                    dir.display(),
                    config.seed
                )));
            }
        }
    }
    let ds_path = dir.join("dataset_state.json");
    if ds_path.is_file() {
        let raw = std::fs::read_to_string(&ds_path)
            .map_err(|e| Error::Io(format!("{}: {e}", ds_path.display())))?;
        let ds: DatasetState = serde_json::from_str(&raw)
            .map_err(|e| Error::Serde(format!("{}: {e}", ds_path.display())))?;
        if ds.micro_total != state.micro_total {
            return Err(Error::InvalidArgument(format!(
                "checkpoint {} dataset position {} disagrees with trainer state {}",
                dir.display(),
                ds.micro_total,
                state.micro_total
            )));
        }
    }
    Ok(())
}

/// Read only the trainer config from a checkpoint (used to validate a
/// resume before mutating the live model).
pub fn read_checkpoint_config(dir: &Path) -> Result<TrainerConfig> {
    let path = dir.join("trainer_state.json");
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let state: TrainerState =
        serde_json::from_str(&raw).map_err(|e| Error::Serde(format!("{}: {e}", path.display())))?;
    Ok(state.config)
}

/// Verify a checkpoint directory: manifest present, format version known,
/// every recorded file present with the exact byte length and checksum,
/// and `trainer_state.json` parseable at the recorded step.
pub fn validate_checkpoint(dir: &Path) -> Result<CheckpointInfo> {
    let manifest_path = dir.join("manifest.json");
    if !manifest_path.is_file() {
        // Legacy v1.0.1 checkpoint (no manifest): validate the trainer
        // state and the mode's required files instead of refusing it.
        return validate_legacy_checkpoint(dir);
    }
    let raw = std::fs::read_to_string(&manifest_path)
        .map_err(|e| Error::Io(format!("{}: {e}", manifest_path.display())))?;
    let manifest: CheckpointManifest = serde_json::from_str(&raw)
        .map_err(|e| Error::Serde(format!("{}: {e}", manifest_path.display())))?;
    if manifest.format_version != CHECKPOINT_FORMAT_VERSION {
        return Err(Error::InvalidArgument(format!(
            "checkpoint {} has format version {} (this build writes {})",
            dir.display(),
            manifest.format_version,
            CHECKPOINT_FORMAT_VERSION
        )));
    }
    let mut total = 0u64;
    for f in &manifest.files {
        let p = dir.join(&f.name);
        if !p.is_file() {
            return Err(Error::InvalidArgument(format!(
                "checkpoint {} is missing '{}' recorded in its manifest",
                dir.display(),
                f.name
            )));
        }
        let (bytes, sum) = checksum_file(&p)?;
        if bytes != f.bytes || format!("{sum:016x}") != f.checksum {
            return Err(Error::InvalidArgument(format!(
                "checkpoint file '{}' is corrupt (manifest {} bytes/{}, found {} bytes/{:016x})",
                f.name, f.bytes, f.checksum, bytes, sum
            )));
        }
        total += bytes;
    }
    let state_path = dir.join("trainer_state.json");
    let state_raw = std::fs::read_to_string(&state_path)
        .map_err(|e| Error::Io(format!("{}: {e}", state_path.display())))?;
    let state: TrainerState = serde_json::from_str(&state_raw)
        .map_err(|e| Error::Serde(format!("{}: {e}", state_path.display())))?;
    if state.step != manifest.step {
        return Err(Error::InvalidArgument(format!(
            "checkpoint {} manifest step {} disagrees with trainer_state step {}",
            dir.display(),
            manifest.step,
            state.step
        )));
    }
    Ok(CheckpointInfo {
        path: dir.to_path_buf(),
        step: manifest.step,
        mode: manifest.mode,
        config_fingerprint: manifest.config_fingerprint,
        files: manifest.files.len(),
        bytes: total,
    })
}

/// Validate a pre-manifest (v1.0.1) checkpoint: parse the trainer state
/// and require the files its mode needs. Checksums are unavailable, so
/// this is a structural check only — documented, not silent.
fn validate_legacy_checkpoint(dir: &Path) -> Result<CheckpointInfo> {
    let state_path = dir.join("trainer_state.json");
    let raw = std::fs::read_to_string(&state_path)
        .map_err(|e| Error::Io(format!("{}: {e}", state_path.display())))?;
    let state: TrainerState = serde_json::from_str(&raw)
        .map_err(|e| Error::Serde(format!("{}: {e}", state_path.display())))?;
    let adapter_mode = matches!(
        state.config.mode,
        crate::TrainingMode::Lora | crate::TrainingMode::Qlora
    );
    let required: &[&str] = if adapter_mode {
        &["adapter_model.safetensors", "optimizer.safetensors"]
    } else {
        &["model.safetensors", "optimizer.safetensors"]
    };
    let mut files = 0usize;
    let mut bytes = 0u64;
    for name in required {
        let p = dir.join(name);
        let meta = std::fs::metadata(&p).map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
        files += 1;
        bytes += meta.len();
    }
    Ok(CheckpointInfo {
        path: dir.to_path_buf(),
        step: state.step,
        mode: format!("{:?}", state.config.mode).to_lowercase(),
        config_fingerprint: state.config.fingerprint(),
        files,
        bytes,
    })
}

/// The newest `checkpoint-*` directory under `root` that passes
/// [`validate_checkpoint`]. Corrupt siblings are skipped and their errors
/// returned for logging.
pub fn latest_valid_checkpoint(root: &Path) -> (Option<PathBuf>, Vec<String>) {
    let mut errors = Vec::new();
    let Ok(entries) = std::fs::read_dir(root) else {
        return (None, errors);
    };
    let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(step) = name
            .strip_prefix("checkpoint-")
            .and_then(|s| s.parse::<usize>().ok())
        {
            candidates.push((step, path));
        }
    }
    candidates.sort_by_key(|(step, _)| std::cmp::Reverse(*step));
    for (_, path) in candidates {
        match validate_checkpoint(&path) {
            Ok(_) => return (Some(path), errors),
            Err(e) => errors.push(format!("{}: {e}", path.display())),
        }
    }
    (None, errors)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv64_is_stable() {
        assert_eq!(fnv64(b""), 0xcbf29ce484222325);
        assert_eq!(fnv64(b"a"), 0xaf63dc4c8601ec8c);
    }

    #[test]
    fn atomic_write_replaces_complete_directory() {
        let root = std::env::temp_dir().join(format!("t4-ckpt-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let final_dir = root.join("checkpoint-3");
        atomic_write_dir(&final_dir, |tmp| {
            std::fs::write(tmp.join("a.txt"), b"hello").map_err(|e| Error::Io(e.to_string()))
        })
        .unwrap();
        assert!(final_dir.join("a.txt").is_file());
        assert!(!root.join(".checkpoint-3.tmp-1-0").exists());
        let _ = std::fs::remove_dir_all(&root);
    }
}
