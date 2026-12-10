//! Model weights: a flat map of tensors keyed `<top>.<state_dict key>` (any `module.` prefix
//! stripped), e.g. `predictor.lstm.weight_ih_l0`. Tensors keep their PyTorch shapes and layouts
//! (conv1d weight = [out, in, k]); layers convert to MLX layouts when they are built.

use anyhow::{anyhow, Context, Result};
use mlx_rs::Array;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

pub struct Weights {
    map: HashMap<String, Array>,
}

impl Weights {
    /// Load the safetensors file written by `oracle/export_weights.py`.
    pub fn load_safetensors(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let map = Array::load_safetensors(path)
            .with_context(|| format!("loading weights from {}", path.display()))?;
        Ok(Self { map })
    }

    pub fn from_map(map: HashMap<String, Array>) -> Self {
        Self { map }
    }

    /// The tensor stored under `key` (a cheap handle clone).
    pub fn get(&self, key: &str) -> Result<Array> {
        self.map.get(key).cloned().ok_or_else(|| anyhow!("missing weight: {key}"))
    }

    pub fn contains(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.map.keys()
    }
}

/// A voice pack: [510, 1, 256]; row `n` is the style for an utterance of `n` phoneme tokens
/// (upstream: `pack[len(phonemes) - 1]`). `[:, :128]` drives the decoder, `[:, 128:]` the predictor.
pub fn load_voice(path: impl AsRef<Path>) -> Result<Array> {
    let path = path.as_ref();
    let mut map = Array::load_safetensors(path)
        .with_context(|| format!("loading voice from {}", path.display()))?;
    map.remove("voice").ok_or_else(|| anyhow!("{}: no 'voice' tensor", path.display()))
}

/// Development/test data root: `$KOKORO_FIXTURES`, else `<repo>/fixtures`.
pub fn fixtures_dir() -> PathBuf {
    std::env::var_os("KOKORO_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| Path::new(env!("CARGO_MANIFEST_DIR")).join("../../fixtures"))
}
