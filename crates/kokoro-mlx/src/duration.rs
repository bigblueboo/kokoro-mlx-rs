//! Prosody predictor duration path + the whole text side of `KModel.forward_with_tokens`:
//! ALBERT -> bert_encoder -> DurationEncoder -> BiLSTM -> duration_proj -> pred_dur -> alignment,
//! plus the acoustic text encoder (`t_en`) expanded by the same alignment (`asr`).
//!
//! Internally everything is channels-last `[B, T, C]`; only `TextSideOutput` uses the upstream
//! PyTorch layouts `[B, C, F]`. The code is batch-shaped (`[B, ...]`, optional lengths / pad mask)
//! but `TextSide::forward` currently runs batch 1, like upstream.

use crate::albert::Albert;
use crate::nn::{mask_time, AdaLayerNorm, Linear, Lstm};
use crate::text_encoder::TextEncoder;
use crate::weights::Weights;
use anyhow::{bail, ensure, Result};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array};

/// Supported speaking rates (inclusive). Upstream accepts any positive float; outside this range
/// durations reach the frame budget below on ordinary input (or round to 1 frame per token), and
/// nothing outside it has been compared with upstream (the duration checks cover 0.5-2.0).
pub const MIN_SPEED: f32 = 0.1;
pub const MAX_SPEED: f32 = 10.0;

/// Frames (40 per second of audio) one model call may produce: 400 s of audio, 9.6 M samples.
/// The bound also keeps the vocoder's harmonic-phase sum (`istftnet.rs`, 2^-48 fixed point in a
/// signed 64-bit accumulator, one increment < 1 per low-rate sample, 2 low-rate samples per
/// frame) below 2^63: that needs fewer than 16384 frames.
pub const MAX_FRAMES: usize = 16_000;

/// Reject a speed outside `[MIN_SPEED, MAX_SPEED]` (NaN and infinities included).
pub fn check_speed(speed: f32) -> Result<()> {
    if !(MIN_SPEED..=MAX_SPEED).contains(&speed) {
        bail!("speed {speed} is outside the supported range {MIN_SPEED}..={MAX_SPEED}");
    }
    Ok(())
}

/// Upstream's `torch.round(duration).clamp(min=1).long()` on pre-rounding durations, with the
/// cases upstream would turn into garbage rejected before any integer conversion: a non-finite
/// duration (NaN would become 1 frame, +inf a saturated count), a total above `MAX_FRAMES`.
/// `round_ties_even` is torch's rounding; a finite value below the budget converts exactly.
pub fn round_durations(duration: &[f32]) -> Result<Vec<i32>> {
    let mut total = 0usize;
    let mut out = Vec::with_capacity(duration.len());
    for (i, &v) in duration.iter().enumerate() {
        if !v.is_finite() {
            bail!("token {i}: predicted duration is {v}");
        }
        let r = v.round_ties_even().max(1.0);
        // checked before the cast: r <= MAX_FRAMES fits every integer type involved
        if r > MAX_FRAMES as f32 {
            bail!("token {i}: predicted duration {v} frames exceeds the {MAX_FRAMES}-frame budget");
        }
        let n = r as usize;
        total += n;
        if total > MAX_FRAMES {
            bail!("utterance needs more than {MAX_FRAMES} frames ({} s of audio): raise the speed or split the text", MAX_FRAMES / 40);
        }
        out.push(n as i32);
    }
    Ok(out)
}

/// StyleTTS2 `DurationEncoder`: `nlayers` x [BiLSTM(640 -> 2x256) -> AdaLayerNorm(s)], with the
/// style vector concatenated to every frame before each LSTM and to the output (=> 640 channels).
pub struct DurationEncoder {
    layers: Vec<(Lstm, AdaLayerNorm)>,
}

impl DurationEncoder {
    pub fn load(w: &Weights, prefix: &str, nlayers: usize) -> Result<Self> {
        let layers = (0..nlayers)
            .map(|i| {
                Ok((
                    Lstm::load(w, &format!("{prefix}.lstms.{}", 2 * i), true)?,
                    AdaLayerNorm::load(w, &format!("{prefix}.lstms.{}", 2 * i + 1), 1e-5)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { layers })
    }

    /// `x`: `[B, T, 512]` (bert_encoder output), `s`: `[B, 128]` -> `d`: `[B, T, 640]`.
    pub fn forward(&self, x: &Array, s: &Array, lengths: Option<&[i32]>, pad_mask: Option<&Array>) -> Result<Array> {
        let shape = x.shape();
        let sb = ops::broadcast_to(s.expand_dims(1)?, &[shape[0], shape[1], s.shape()[1]])?;
        let mut x = mask_time(&ops::concatenate(&[x, &sb], -1)?, pad_mask)?;
        for (lstm, ada) in &self.layers {
            let y = lstm.forward(&x, lengths)?; // dropout: identity at inference
            let y = ada.forward(&y, s)?;
            x = mask_time(&ops::concatenate(&[&y, &sb], -1)?, pad_mask)?;
        }
        Ok(x)
    }
}

/// Everything upstream computes before `F0Ntrain` / the decoder.
pub struct TextSide {
    pub albert: Albert,
    pub bert_encoder: Linear,
    pub dur_encoder: DurationEncoder,
    pub dur_lstm: Lstm,
    pub duration_proj: Linear,
    pub text_encoder: TextEncoder,
}

pub struct TextSideOutput {
    /// Frames per token: `round_half_even(sum(sigmoid(logits)) / speed).max(1)`.
    pub pred_dur: Vec<i32>,
    /// `[1, 640, F]` = `d^T @ pred_aln_trg` (PyTorch layout).
    pub en: Array,
    /// `[1, 512, F]` = `t_en @ pred_aln_trg` (PyTorch layout).
    pub asr: Array,
}

/// Every intermediate, channels-last unless noted (for equivalence tests / profiling).
pub struct TextSideDebug {
    pub bert_dur: Array,        // [1, T, 768]
    pub d_en: Array,            // [1, T, 512]   (upstream d_en is [1, 512, T])
    pub d: Array,               // [1, T, 640]
    pub x: Array,               // [1, T, 512]   predictor.lstm output
    pub duration_logits: Array, // [1, T, 50]
    pub duration: Vec<f32>,     // [T] pre-round
    pub pred_dur: Vec<i32>,     // [T]
    pub t_en: Array,            // [1, T, 512]   (upstream t_en is [1, 512, T])
    pub en: Array,              // [1, 640, F]
    pub asr: Array,             // [1, 512, F]
}

impl TextSide {
    pub fn new(w: &Weights) -> Result<Self> {
        Ok(Self {
            albert: Albert::load(w, "bert")?,
            bert_encoder: Linear::load(w, "bert_encoder")?,
            dur_encoder: DurationEncoder::load(w, "predictor.text_encoder", 3)?,
            dur_lstm: Lstm::load(w, "predictor.lstm", true)?,
            duration_proj: Linear::load(w, "predictor.duration_proj.linear_layer")?,
            text_encoder: TextEncoder::load(w, "text_encoder", 3, 5)?,
        })
    }

    /// `input_ids`: token ids including the leading/trailing 0; `ref_s`: `[1, 256]` voice row.
    pub fn forward(&self, input_ids: &[i32], ref_s: &Array, speed: f32) -> Result<TextSideOutput> {
        let r = self.forward_debug(input_ids, ref_s, speed, None)?;
        Ok(TextSideOutput { pred_dur: r.pred_dur, en: r.en, asr: r.asr })
    }

    /// Several utterances in one padded MLX batch (GPU). Each output equals `forward` on that
    /// utterance alone (to float reassociation; durations exactly on the fixtures): ALBERT gets
    /// the key padding mask, convs see zeros past each row's length, every LSTM is packed
    /// (`lengths`: the reverse direction starts at each row's own last token), and durations /
    /// alignment are per row. `items`: (token ids incl. the leading/trailing 0, `ref_s [1, 256]`).
    /// Sort by length before batching to keep padding waste low.
    pub fn forward_batch(&self, items: &[(&[i32], &Array)], speed: f32) -> Result<Vec<TextSideOutput>> {
        check_speed(speed)?;
        if items.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(items.iter().all(|(ids, _)| !ids.is_empty() && ids.len() <= crate::model::MAX_PHONEMES + 2), "input length out of range");
        let lens: Vec<i32> = items.iter().map(|(ids, _)| ids.len() as i32).collect();
        let t = *lens.iter().max().unwrap();
        let b = items.len() as i32;
        let mut ids = vec![0i32; (b * t) as usize];
        for (r, (row, _)) in items.iter().enumerate() {
            ids[r * t as usize..r * t as usize + row.len()].copy_from_slice(row);
        }
        let ids = Array::from_slice(&ids, &[b, t]);
        for (_, r) in items {
            ensure!(r.shape() == [1, 256], "ref_s must be [1, 256], got {:?}", r.shape());
        }
        let refs: Vec<&Array> = items.iter().map(|(_, r)| *r).collect();
        let ref_s = ops::concatenate(&refs, 0)?; // [B, 256]
        let s = ref_s.index((.., 128..));
        let full = lens.iter().all(|&l| l == t);
        let mask = if full { None } else { Some(crate::nn::pad_mask(&lens, t)?) };
        let (lengths, pad_mask) = if full { (None, None) } else { (Some(&lens[..]), mask.as_ref()) };

        let bert_dur = self.albert.forward(&ids, pad_mask)?;
        let d_en = self.bert_encoder.forward(&bert_dur)?;
        let d = self.dur_encoder.forward(&d_en, &s, lengths, pad_mask)?;
        let x = self.dur_lstm.forward(&d, lengths)?;
        let logits = self.duration_proj.forward(&x)?;
        let dur = ops::sigmoid(&logits)?.sum_axis(-1, false)?.divide(Array::from_f32(speed))?; // [B, T]
        let t_en = self.text_encoder.forward(&ids, lengths, pad_mask)?;
        mlx_rs::transforms::async_eval([&t_en, &d])?;
        dur.eval()?;
        let dur_host = dur.as_slice::<f32>();
        let mut outs = Vec::with_capacity(items.len());
        for (r, &len) in lens.iter().enumerate() {
            let row = &dur_host[r * t as usize..r * t as usize + len as usize];
            let pred_dur = round_durations(row)?;
            let idx = alignment_indices(&pred_dur);
            let ri = r as i32;
            let en = expand(&d.index((ri..ri + 1, .., ..)), &idx)?;
            let asr = expand(&t_en.index((ri..ri + 1, .., ..)), &idx)?;
            outs.push(TextSideOutput { pred_dur, en, asr });
        }
        Ok(outs)
    }

    /// Full text side returning every intermediate. `dur_override` replaces the predicted
    /// durations for the alignment (lets tests check `en`/`asr` independently of rounding).
    pub fn forward_debug(
        &self,
        input_ids: &[i32],
        ref_s: &Array,
        speed: f32,
        dur_override: Option<&[i32]>,
    ) -> Result<TextSideDebug> {
        check_speed(speed)?;
        ensure!(!input_ids.is_empty() && input_ids.len() <= crate::model::MAX_PHONEMES + 2, "input of {} tokens (1..={} with pads)", input_ids.len(), crate::model::MAX_PHONEMES + 2);
        let t = input_ids.len() as i32;
        ensure!(ref_s.shape() == [1, 256], "ref_s must be [1, 256], got {:?}", ref_s.shape());
        let ids = Array::from_slice(input_ids, &[1, t]);
        // Batch 1, no padding: text_mask is all false, so masks/lengths are no-ops.
        let (lengths, pad_mask): (Option<&[i32]>, Option<&Array>) = (None, None);
        let s = ref_s.index((.., 128..)); // predictor style

        let bert_dur = self.albert.forward(&ids, pad_mask)?;
        let d_en = self.bert_encoder.forward(&bert_dur)?;
        let d = self.dur_encoder.forward(&d_en, &s, lengths, pad_mask)?;
        let x = self.dur_lstm.forward(&d, lengths)?;
        let duration_logits = self.duration_proj.forward(&x)?;
        let dur = ops::sigmoid(&duration_logits)?.sum_axis(-1, false)?.divide(Array::from_f32(speed))?;
        dur.eval()?;
        let duration: Vec<f32> = dur.as_slice::<f32>().to_vec();
        let pred_dur = round_durations(&duration)?;

        let t_en = self.text_encoder.forward(&ids, lengths, pad_mask)?;

        let dur_used = dur_override.unwrap_or(&pred_dur);
        ensure!(dur_used.len() == input_ids.len(), "duration override length mismatch");
        ensure!(dur_used.iter().all(|&d| (0..=MAX_FRAMES as i32).contains(&d)), "duration override out of range");
        ensure!(dur_used.iter().map(|&d| d as usize).sum::<usize>() <= MAX_FRAMES, "duration override exceeds {MAX_FRAMES} frames");
        let idx = alignment_indices(dur_used);
        let en = expand(&d, &idx)?;
        let asr = expand(&t_en, &idx)?;
        Ok(TextSideDebug { bert_dur, d_en, d, x, duration_logits, duration, pred_dur, t_en, en, asr })
    }
}

/// Frame -> token map: `repeat_interleave(arange(T), dur)` (the nonzero rows of pred_aln_trg).
/// Negative durations count as 0. Callers bound the total (`round_durations`, `MAX_FRAMES`).
pub fn alignment_indices(dur: &[i32]) -> Vec<i32> {
    dur.iter().enumerate().flat_map(|(i, &n)| std::iter::repeat(i as i32).take(n.max(0) as usize)).collect()
}

/// `[B, T, C]` gathered by frame indices -> `[B, C, F]` (equals `x^T @ one_hot_alignment`).
fn expand(x: &Array, idx: &[i32]) -> Result<Array> {
    let idx = Array::from_slice(idx, &[idx.len() as i32]);
    Ok(x.take_axis(&idx, 1)?.transpose_axes(&[0, 2, 1])?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speed_range_is_enforced() {
        for ok in [MIN_SPEED, 0.5, 1.0, 2.0, MAX_SPEED] {
            assert!(check_speed(ok).is_ok(), "{ok}");
        }
        for bad in [0.0, -1.0, 0.09, 10.5, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MIN_POSITIVE] {
            assert!(check_speed(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn rounding_matches_torch_and_rejects_garbage() {
        // torch.round is half-to-even; clamp(min=1)
        assert_eq!(round_durations(&[0.2, 0.5, 1.5, 2.5, 3.4999998, 3.5]).unwrap(), vec![1, 1, 2, 2, 3, 4]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(round_durations(&[1.0, bad]).is_err(), "{bad}");
        }
        // a value that would saturate an i32 cast, and one just above the budget
        assert!(round_durations(&[3e9]).is_err());
        assert!(round_durations(&[MAX_FRAMES as f32 + 1.0]).is_err());
        assert_eq!(round_durations(&[MAX_FRAMES as f32]).unwrap(), vec![MAX_FRAMES as i32]);
        // the running total is bounded too
        assert!(round_durations(&vec![100.0; MAX_FRAMES / 100 + 1]).is_err());
        assert!(round_durations(&vec![100.0; MAX_FRAMES / 100]).is_ok());
    }
}
