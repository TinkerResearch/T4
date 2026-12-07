//! Hugging Face **hub cache resolution** (Phase 11) — the offline half of
//! "download a repo": `from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")`
//! resolves against the local hub cache that `huggingface-cli download`
//! (or any `HF_HOME`-convention tool) populates.
//!
//! T4 deliberately does **not** implement HTTPS: the zero-dependency
//! doctrine of this crate extends to refusing a hand-rolled TLS client.
//! Instead, a repo id resolves through the documented on-disk layout:
//!
//! ```text
//! {cache_root}/models--{org}--{name}/
//!     refs/main              -> "<commit sha>"
//!     snapshots/<sha>/       -> config.json, *.safetensors, tokenizer.json
//! ```
//!
//! where `cache_root` is `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else
//! `~/.cache/huggingface/hub` (the hub's own precedence). If the repo is
//! not cached, the error prints the exact expected path and the exact
//! command that populates it — an actionable refusal, not a network
//! stub that pretends.

use std::path::{Path, PathBuf};

use t4_core::{Error, Result};

/// The hub cache root in precedence order: `$HF_HUB_CACHE` →
/// `$HF_HOME/hub` → `$HF_HOME` (if it already looks like a hub root) →
/// `~/.cache/huggingface/hub`.
pub fn default_cache_root() -> PathBuf {
    if let Ok(p) = std::env::var("HF_HUB_CACHE") {
        if !p.is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(p) = std::env::var("HF_HOME") {
        if !p.is_empty() {
            return PathBuf::from(p).join("hub");
        }
    }
    let home = std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    home.join(".cache").join("huggingface").join("hub")
}

/// The on-disk directory name of a repo (`org/name` →
/// `models--org--name`; a bare name maps to `models--name`).
pub fn repo_dir_name(repo_id: &str) -> String {
    format!("models--{}", repo_id.replace('/', "--"))
}

/// Looks like a repo id (`org/name`) rather than a local path.
pub fn looks_like_repo_id(id: &str) -> bool {
    !id.starts_with('.') && !id.starts_with('/') && !id.starts_with('~') && id.contains('/')
}

/// Resolve `repo_id` against `cache_root`: read `refs/main`, return the
/// snapshot directory (verified to hold a `config.json`).
///
/// Errors name the expected directory and the command that fills it.
pub fn resolve_repo_in_cache(repo_id: &str, cache_root: &Path) -> Result<PathBuf> {
    let repo_dir = cache_root.join(repo_dir_name(repo_id));
    if !repo_dir.is_dir() {
        // Is the cache itself there at all? Sharper message either way.
        let cached: Vec<String> = std::fs::read_dir(cache_root)
            .ok()
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| {
                        let n = e.file_name();
                        let n = n.to_str()?;
                        n.strip_prefix("models--").map(|s| s.replace("--", "/"))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let extra = if cached.is_empty() {
            format!("no cached models under {}", cache_root.display())
        } else {
            format!("cached models: {}", cached.join(", "))
        };
        return Err(Error::NotImplemented(format!(
            "repo '{repo_id}' is not in the local HF cache — T4 does not download over the \
             network (zero-dependency doctrine); populate the cache once and retry:
  huggingface-cli download {repo_id}
  (or: HF_HOME=... if your cache lives elsewhere; {extra})"
        )));
    }
    // refs: prefer main, fall back to any single ref present.
    let refs_dir = repo_dir.join("refs");
    let commit = std::fs::read_to_string(refs_dir.join("main"))
        .or_else(|_| {
            let mut found: Option<String> = None;
            if let Ok(rd) = std::fs::read_dir(&refs_dir) {
                for e in rd.flatten() {
                    if let Ok(s) = std::fs::read_to_string(e.path()) {
                        found = Some(s.trim().to_string());
                    }
                }
            }
            found.ok_or_else(|| std::io::Error::new(std::io::ErrorKind::NotFound, "no refs"))
        })
        .map_err(|_| {
            Error::InvalidArgument(format!(
                "repo '{repo_id}': no refs under {} — the cache layout is incomplete; \
                 re-run huggingface-cli download {repo_id}",
                refs_dir.display()
            ))
        })?
        .trim()
        .to_string();
    let snapshot = repo_dir.join("snapshots").join(&commit);
    if !snapshot.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "repo '{repo_id}': snapshot dir {} is missing (ref points at '{commit}')",
            snapshot.display()
        )));
    }
    if !snapshot.join("config.json").is_file() {
        return Err(Error::InvalidArgument(format!(
            "repo '{repo_id}': snapshot {} has no config.json — the download is \
             incomplete; re-run huggingface-cli download {repo_id}",
            snapshot.display()
        )));
    }
    Ok(snapshot)
}

/// Resolve a repo id through the default cache root (see
/// [`default_cache_root`]).
pub fn resolve_repo(repo_id: &str) -> Result<PathBuf> {
    let root = default_cache_root();
    let p = resolve_repo_in_cache(repo_id, &root)?;
    Ok(p)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_cache(tag: &str) -> PathBuf {
        let d =
            std::env::temp_dir().join(format!("t4-hub-{}-{tag}-{}", std::process::id(), line!()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn repo_dir_name_layout() {
        assert_eq!(
            repo_dir_name("Qwen/Qwen2.5-0.5B"),
            "models--Qwen--Qwen2.5-0.5B"
        );
        assert_eq!(repo_dir_name("gpt2"), "models--gpt2");
        assert!(looks_like_repo_id("Qwen/Qwen2.5"));
        assert!(!looks_like_repo_id("./local/dir"));
        assert!(!looks_like_repo_id("/abs/dir"));
        assert!(!looks_like_repo_id("plainname"));
    }

    #[test]
    fn resolves_a_fully_laid_out_repo() {
        let root = tmp_cache("ok");
        let repo = root.join("models--org--m");
        let snap = repo.join("snapshots").join("deadbeef");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "deadbeef\n").unwrap();
        std::fs::write(snap.join("config.json"), "{}").unwrap();
        let p = resolve_repo_in_cache("org/m", &root).unwrap();
        assert_eq!(p, snap);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn missing_repo_error_is_actionable() {
        let root = tmp_cache("miss");
        let e = resolve_repo_in_cache("org/m", &root)
            .unwrap_err()
            .to_string();
        assert!(e.contains("huggingface-cli download org/m"), "{e}");
        assert!(e.contains("local HF cache"), "{e}");
        // A populated cache lists what it does have.
        std::fs::create_dir_all(root.join("models--a--b")).unwrap();
        let e = resolve_repo_in_cache("org/m", &root)
            .unwrap_err()
            .to_string();
        assert!(e.contains("a/b"), "{e}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn incomplete_snapshots_error_loudly() {
        // refs present, snapshot missing.
        let root = tmp_cache("nosnap");
        let repo = root.join("models--org--m");
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("main"), "ffff\n").unwrap();
        let e = resolve_repo_in_cache("org/m", &root)
            .unwrap_err()
            .to_string();
        assert!(e.contains("snapshot"), "{e}");
        // snapshot present, config.json missing.
        let root2 = tmp_cache("noconf");
        let repo2 = root2.join("models--org--m");
        let snap2 = repo2.join("snapshots").join("abcd");
        std::fs::create_dir_all(&snap2).unwrap();
        std::fs::create_dir_all(repo2.join("refs")).unwrap();
        std::fs::write(repo2.join("refs").join("main"), "abcd\n").unwrap();
        let e = resolve_repo_in_cache("org/m", &root2)
            .unwrap_err()
            .to_string();
        assert!(e.contains("config.json"), "{e}");
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&root2);
    }

    #[test]
    fn fallback_ref_when_main_missing() {
        let root = tmp_cache("fallback");
        let repo = root.join("models--org--m");
        let snap = repo.join("snapshots").join("1234");
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs").join("somebranch"), "1234\n").unwrap();
        std::fs::write(snap.join("config.json"), "{}").unwrap();
        let p = resolve_repo_in_cache("org/m", &root).unwrap();
        assert_eq!(p, snap);
        let _ = std::fs::remove_dir_all(&root);
    }
}
