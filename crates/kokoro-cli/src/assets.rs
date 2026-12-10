//! Default locations of the model and the frontend data.

use anyhow::{bail, Result};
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
