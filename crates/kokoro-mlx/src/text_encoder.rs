//! StyleTTS2 `TextEncoder`: embedding -> 3 x [weight-normed Conv1d(k=5, pad=2) -> LayerNorm
//! (gamma/beta, eps 1e-5) -> LeakyReLU(0.2) -> Dropout(identity)] -> BiLSTM(512 -> 2x256).
//! Padded positions are zeroed (`masked_fill`) after the embedding, after each conv block and
//! after the LSTM.

use crate::nn::{leaky_relu, mask_time, Conv1d, Embedding, LayerNorm, Lstm};
use crate::weights::Weights;
use anyhow::Result;
use mlx_rs::Array;

pub struct TextEncoder {
    embedding: Embedding,
    cnn: Vec<(Conv1d, LayerNorm)>,
    lstm: Lstm,
}

impl TextEncoder {
    pub fn load(w: &Weights, prefix: &str, depth: usize, kernel_size: i32) -> Result<Self> {
        let pad = (kernel_size - 1) / 2;
        let cnn = (0..depth)
            .map(|i| {
                Ok((
                    Conv1d::load_weight_norm(w, &format!("{prefix}.cnn.{i}.0"), pad, 1)?,
                    LayerNorm::load_gamma_beta(w, &format!("{prefix}.cnn.{i}.1"), 1e-5)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            embedding: Embedding::load(w, &format!("{prefix}.embedding"))?,
            cnn,
            lstm: Lstm::load(w, &format!("{prefix}.lstm"), true)?,
        })
    }

    /// `ids`: `[B, T]` int32; `lengths`/`pad_mask` as produced by `nn::pad_mask` (None = all full).
    /// Returns `t_en` channels-last `[B, T, 512]` (upstream `[B, 512, T]` transposed).
    pub fn forward(&self, ids: &Array, lengths: Option<&[i32]>, pad_mask: Option<&Array>) -> Result<Array> {
        let mut x = mask_time(&self.embedding.forward(ids)?, pad_mask)?;
        for (conv, ln) in &self.cnn {
            x = leaky_relu(&ln.forward(&conv.forward(&x)?)?, 0.2)?;
            x = mask_time(&x, pad_mask)?;
        }
        let x = self.lstm.forward(&x, lengths)?;
        mask_time(&x, pad_mask)
    }
}
