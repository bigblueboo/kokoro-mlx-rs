//! Default locations of the model and the frontend data.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};

pub use kokoro_mlx::model::find_model_dir;

/// Frontend assets (`misaki-0.9.4/`, `spacy-en_core_web_sm-3.8.0/`): `--frontend-dir`, else
/// `$KOKORO_FRONTEND_DIR`, else `fixtures/frontend` in the current directory, next to the
/// executable's repository (`<repo>/target/release/kokoro`), or in this source tree.
pub fn find_frontend_dir(explicit: Option<&Path>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        return Ok(p.to_path_buf());
    }
    if let Some(p) = std::env::var_os("KOKORO_FRONTEND_DIR") {
        return Ok(PathBuf::from(p));
    }
    let mut candidates = vec![PathBuf::from("fixtures/frontend")];
    if let Ok(exe) = std::env::current_exe() {
        for anc in exe.ancestors().skip(1).take(4) {
            candidates.push(anc.join("fixtures/frontend"));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(PathBuf::from(home).join(".local/share/kokoro-mlx/frontend"));
    }
    candidates.push(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures/frontend"));
    for c in &candidates {
        if c.join(kokoro_frontend::LEXICON_SUBDIR).is_dir() {
            return Ok(c.clone());
        }
    }
    bail!(
        "frontend data not found (looked in {}); run scripts/frontend/prepare_assets.sh, or pass --frontend-dir / set KOKORO_FRONTEND_DIR",
        candidates.iter().map(|c| c.display().to_string()).collect::<Vec<_>>().join(", ")
    )
}

/// Resolve a specific Hugging Face `(repo, revision)` snapshot from the local HF hub cache.
pub fn find_model_dir_for(repo: &str, revision: &str) -> Result<PathBuf> {
    let cache = kokoro_mlx::model::hf_hub_cache().context("cannot locate the Hugging Face cache (HOME unset)")?;
    let repo_dir = format!("models--{}", repo.replace('/', "--"));
    let snap = cache.join(&repo_dir).join("snapshots").join(revision);
    if snap.join("config.json").is_file() && snap.join("kokoro-v1_0.pth").is_file() {
        return Ok(snap);
    }
    if let Some(p) = std::env::var_os("KOKORO_MODEL_DIR") {
        let dir = PathBuf::from(p);
        if dir.join("config.json").is_file() && dir.join("kokoro-v1_0.pth").is_file() {
            return Ok(dir);
        }
    }
    bail!(
        "Kokoro model snapshot {repo}@{revision} not found in {} (expected config.json and kokoro-v1_0.pth); pass localPath or download it into the Hugging Face cache",
        snap.display()
    )
}
