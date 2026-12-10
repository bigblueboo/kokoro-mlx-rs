//! Reusable layers for the text side, built from PyTorch-layout weights.
//!
//! Conventions: activations are channels-last (`[B, T, C]`, MLX's NLC) everywhere inside the
//! engine; weights are converted at load time (Linear stored transposed `[in, out]`, Conv1d stored
//! `[out, k, in]` with weight norm folded in). All parameters are evaluated once at load so a
//! forward pass never re-does layout work.

use crate::weights::Weights;
use anyhow::{ensure, Result};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array};

/// Materialise a (possibly lazy) parameter once, at load time.
pub fn materialize(a: Array) -> Result<Array> {
    a.eval()?;
    Ok(a)
}

/// `y = x @ W^T + b` (PyTorch `nn.Linear`), weight kept as `[in, out]`.
pub struct Linear {
    pub w_t: Array,
    pub b: Option<Array>,
}

impl Linear {
    /// Load `<prefix>.weight` `[out, in]` and optional `<prefix>.bias` `[out]`.
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let weight = w.get(&format!("{prefix}.weight"))?;
        let bkey = format!("{prefix}.bias");
        let b = if w.contains(&bkey) { Some(w.get(&bkey)?) } else { None };
        Self::from_torch(&weight, b)
    }

    pub fn from_torch(weight: &Array, bias: Option<Array>) -> Result<Self> {
        ensure!(weight.ndim() == 2, "linear weight must be 2-D, got {:?}", weight.shape());
        Ok(Self { w_t: materialize(weight.transpose_axes(&[1, 0])?)?, b: bias.map(materialize).transpose()? })
    }

    /// Concatenate several linears with the same input along the output axis (e.g. fused QKV).
    pub fn fuse(parts: &[Linear]) -> Result<Self> {
        let ws: Vec<&Array> = parts.iter().map(|p| &p.w_t).collect();
        let w_t = materialize(ops::concatenate(&ws, 1)?)?;
        let b = if parts.iter().all(|p| p.b.is_some()) {
            let bs: Vec<&Array> = parts.iter().map(|p| p.b.as_ref().unwrap()).collect();
            Some(materialize(ops::concatenate(&bs, 0)?)?)
        } else {
            None
        };
        Ok(Self { w_t, b })
    }

    pub fn out_dim(&self) -> i32 {
        self.w_t.shape()[1]
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let y = x.matmul(&self.w_t)?;
        Ok(match &self.b {
            Some(b) => y.add(b)?,
            None => y,
        })
    }
}

/// Lookup table (`nn.Embedding`).
pub struct Embedding {
    pub table: Array,
}

impl Embedding {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self { table: materialize(w.get(&format!("{prefix}.weight"))?)? })
    }

    /// `ids`: integer array of any shape -> `[..., dim]`.
    pub fn forward(&self, ids: &Array) -> Result<Array> {
        Ok(self.table.take_axis(ids, 0)?)
    }
}

/// LayerNorm over the last axis with optional affine parameters.
pub struct LayerNorm {
    pub weight: Option<Array>,
    pub bias: Option<Array>,
    pub eps: f32,
}

impl LayerNorm {
    /// `nn.LayerNorm` keys: `<prefix>.weight`, `<prefix>.bias`.
    pub fn load(w: &Weights, prefix: &str, eps: f32) -> Result<Self> {
        Self::load_named(w, prefix, "weight", "bias", eps)
    }

    /// StyleTTS2 `LayerNorm` keys: `<prefix>.gamma`, `<prefix>.beta`.
    pub fn load_gamma_beta(w: &Weights, prefix: &str, eps: f32) -> Result<Self> {
        Self::load_named(w, prefix, "gamma", "beta", eps)
    }

    fn load_named(w: &Weights, prefix: &str, wn: &str, bn: &str, eps: f32) -> Result<Self> {
        Ok(Self {
            weight: Some(materialize(w.get(&format!("{prefix}.{wn}"))?)?),
            bias: Some(materialize(w.get(&format!("{prefix}.{bn}"))?)?),
            eps,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(mlx_rs::fast::layer_norm(x, self.weight.as_ref(), self.bias.as_ref(), self.eps)?)
    }
}

/// 1-D convolution on NLC input; weight stored as MLX `[out, k, in]`.
pub struct Conv1d {
    pub weight: Array,
    pub bias: Option<Array>,
    pub padding: i32,
    pub dilation: i32,
}

impl Conv1d {
    /// Plain conv: `<prefix>.weight` `[out, in, k]`, optional `<prefix>.bias`.
    pub fn load(w: &Weights, prefix: &str, padding: i32, dilation: i32) -> Result<Self> {
        let v = w.get(&format!("{prefix}.weight"))?;
        Self::from_torch(&v, Self::bias(w, prefix)?, padding, dilation)
    }

    /// Weight-normed conv (`weight_g` `[out,1,1]`, `weight_v` `[out,in,k]`, norm over all dims
    /// but 0): folded once at load, `w = g * v / ||v||`.
    pub fn load_weight_norm(w: &Weights, prefix: &str, padding: i32, dilation: i32) -> Result<Self> {
        let g = w.get(&format!("{prefix}.weight_g"))?;
        let v = w.get(&format!("{prefix}.weight_v"))?;
        let norm = v.square()?.sum_axes(&[1, 2], true)?.sqrt()?;
        let weight = v.multiply(g.divide(&norm)?)?;
        Self::from_torch(&weight, Self::bias(w, prefix)?, padding, dilation)
    }

    fn bias(w: &Weights, prefix: &str) -> Result<Option<Array>> {
        let k = format!("{prefix}.bias");
        Ok(if w.contains(&k) { Some(w.get(&k)?) } else { None })
    }

    pub fn from_torch(weight: &Array, bias: Option<Array>, padding: i32, dilation: i32) -> Result<Self> {
        ensure!(weight.ndim() == 3, "conv1d weight must be 3-D, got {:?}", weight.shape());
        Ok(Self {
            weight: materialize(weight.transpose_axes(&[0, 2, 1])?)?,
            bias: bias.map(materialize).transpose()?,
            padding,
            dilation,
        })
    }

    /// `x`: `[B, T, in]` -> `[B, T', out]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let y = ops::conv1d(x, &self.weight, 1, self.padding, self.dilation, 1)?;
        Ok(match &self.bias {
            Some(b) => y.add(b)?,
            None => y,
        })
    }
}

/// StyleTTS2 `AdaLayerNorm`: `(1 + gamma(s)) * LN(x) + beta(s)`, LN without affine, eps 1e-5.
pub struct AdaLayerNorm {
    pub fc: Linear,
    pub channels: i32,
    pub eps: f32,
}

impl AdaLayerNorm {
    pub fn load(w: &Weights, prefix: &str, eps: f32) -> Result<Self> {
        let fc = Linear::load(w, &format!("{prefix}.fc"))?;
        let channels = fc.out_dim() / 2;
        Ok(Self { fc, channels, eps })
    }

    /// `x`: `[B, T, C]`, `s`: `[B, S]`.
    pub fn forward(&self, x: &Array, s: &Array) -> Result<Array> {
        let h = self.fc.forward(s)?.expand_dims(1)?; // [B, 1, 2C]
        let gamma = h.index((.., .., ..self.channels));
        let beta = h.index((.., .., self.channels..));
        let xn = mlx_rs::fast::layer_norm(x, None, None, self.eps)?;
        Ok(xn.multiply(gamma.add(Array::from_f32(1.0))?)?.add(beta)?)
    }
}

/// `where(mask, 0, x)` for a `[B, T]` boolean pad mask (true = padding) on `[B, T, C]` data.
pub fn mask_time(x: &Array, pad_mask: Option<&Array>) -> Result<Array> {
    match pad_mask {
        None => Ok(x.clone()),
        Some(m) => {
            let m = m.expand_dims(-1)?;
            Ok(ops::select(&m, Array::from_f32(0.0), x)?)
        }
    }
}

/// Use the custom Metal recurrence kernel (`LSTM_METAL_SRC`) for bidirectional H=256 LSTMs
/// instead of the per-step MLX graph. Process-wide switch (benchmarks flip it).
pub static LSTM_METAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Batched, length-aware bidirectional LSTM recurrence (H = 256), adapted from the
/// `predictor.shared` kernel in `f0n.rs`: one threadgroup per (direction, batch row), one thread
/// per gate row, `h` kept in threadgroup memory across steps. Inputs: `xp [2, B, T, 1024]` =
/// x W_ih^T + b_ih + b_hh in natural time order, `whh_t [2, 256, 1024]`, `lens [B]`.
/// Output `out [B, T, 512]` (zero-initialised; steps >= len are never written, i.e. stay zero;
/// the reverse direction starts at each row's own last token = `pack_padded_sequence`).
const LSTM_METAL_SRC: &str = r#"
    uint dir = threadgroup_position_in_grid.y;
    uint b = threadgroup_position_in_grid.z;
    uint r = thread_position_in_threadgroup.x;
    int B = xp_shape[1];
    int T = xp_shape[2];
    int len = lens[b];
    threadgroup float hs[256];
    threadgroup float gs[1024];
    float c = 0.0f;
    if (r < 256) { hs[r] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* w = whh_t + dir * 256 * 1024 + r;
    const device float* xrow = xp + ((dir * B + b) * T) * 1024 + r;
    for (int step = 0; step < len; ++step) {
        int t = dir == 0 ? step : len - 1 - step;
        float acc = 0.0f;
        for (int k = 0; k < 256; ++k) {
            acc = metal::fma(w[k * 1024], hs[k], acc);
        }
        gs[r] = xrow[t * 1024] + acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r < 256) {
            float ig = 1.0f / (1.0f + metal::precise::exp(-gs[r]));
            float fg = 1.0f / (1.0f + metal::precise::exp(-gs[256 + r]));
            float gg = metal::precise::tanh(gs[512 + r]);
            float og = 1.0f / (1.0f + metal::precise::exp(-gs[768 + r]));
            c = fg * c + ig * gg;
            float h = og * metal::precise::tanh(c);
            hs[r] = h;
            out[(b * T + t) * 512 + dir * 256 + r] = h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"#;

/// Single-layer LSTM (PyTorch semantics: gate order i, f, g, o; both `b_ih` and `b_hh`),
/// optionally bidirectional, batch-first. Both directions run in the same recurrence step as a
/// batch of 2 so each time step is one batched matmul.
pub struct Lstm {
    /// Input projection for all directions fused: `[in, D*4H]`, bias `b_ih + b_hh` `[D*4H]`.
    pub w_ih_t: Array,
    pub b: Array,
    /// Recurrent weights per direction: `[D, H, 4H]`.
    pub w_hh_t: Array,
    pub hidden: i32,
    pub bidirectional: bool,
    /// Metal recurrence kernel (bidirectional, H = 256 only).
    kernel: Option<mlx_rs::fast::MetalKernel>,
}

impl Lstm {
    pub fn load(w: &Weights, prefix: &str, bidirectional: bool) -> Result<Self> {
        let suffixes: &[&str] = if bidirectional { &["l0", "l0_reverse"] } else { &["l0"] };
        let mut wih = Vec::new();
        let mut bs = Vec::new();
        let mut whh = Vec::new();
        for s in suffixes {
            let w_ih = w.get(&format!("{prefix}.weight_ih_{s}"))?; // [4H, in]
            let w_hh = w.get(&format!("{prefix}.weight_hh_{s}"))?; // [4H, H]
            let b_ih = w.get(&format!("{prefix}.bias_ih_{s}"))?;
            let b_hh = w.get(&format!("{prefix}.bias_hh_{s}"))?;
            wih.push(w_ih.transpose_axes(&[1, 0])?);
            bs.push(b_ih.add(&b_hh)?);
            whh.push(w_hh.transpose_axes(&[1, 0])?);
        }
        let hidden = whh[0].shape()[0];
        let kernel = if bidirectional && hidden == 256 {
            Some(mlx_rs::fast::MetalKernel::new(
                "kokoro_text_bilstm256",
                &["xp", "whh_t", "lens"],
                &["out"],
                LSTM_METAL_SRC,
                mlx_rs::fast::MetalKernelOptions { header: String::new(), ensure_row_contiguous: true, atomic_outputs: false },
            )?)
        } else {
            None
        };
        Ok(Self {
            w_ih_t: materialize(ops::concatenate(&wih, 1)?)?,
            b: materialize(ops::concatenate(&bs, 0)?)?,
            w_hh_t: materialize(ops::stack(&whh, 0)?.contiguous()?)?,
            hidden,
            bidirectional,
            kernel,
        })
    }

    /// Shape and `lengths` checks shared by both recurrences (the kernel indexes `xp` and `out`
    /// by `lens[b]`, and the step graph gathers with indices derived from it, so a length
    /// outside `0..=T` would read or write outside the buffers): `x` is `[B, T, in]` f32 with
    /// `in` = the input size of `w_ih_t`, `B, T >= 1`, and `lengths` has `B` entries in `0..=T`.
    fn check_input(&self, x: &Array, lengths: Option<&[i32]>) -> Result<(i32, i32)> {
        ensure!(x.ndim() == 3, "lstm input must be [B, T, in], got {:?}", x.shape());
        let shape = x.shape();
        let (bsz, t, cin) = (shape[0], shape[1], shape[2]);
        ensure!(bsz >= 1 && t >= 1, "lstm input must be non-empty, got {:?}", shape);
        ensure!(cin == self.w_ih_t.shape()[0], "lstm input has {cin} channels, the layer takes {}", self.w_ih_t.shape()[0]);
        ensure!(x.dtype() == mlx_rs::Dtype::Float32, "lstm input must be f32, got {:?}", x.dtype());
        if let Some(l) = lengths {
            ensure!(l.len() == bsz as usize, "lstm: {} lengths for a batch of {bsz}", l.len());
            ensure!(l.iter().all(|&n| (0..=t).contains(&n)), "lstm: lengths {l:?} outside 0..={t}");
        }
        Ok((bsz, t))
    }

    /// The recurrence on the Metal kernel. `x`: `[B, T, in]` -> `[B, T, 512]`.
    fn forward_metal(&self, kernel: &mlx_rs::fast::MetalKernel, x: &Array, lengths: Option<&[i32]>) -> Result<Array> {
        use mlx_rs::fast::{MetalKernelApplyOptions, MetalKernelOutput};
        let (bsz, t) = self.check_input(x, lengths)?;
        // The kernel is only built for bidirectional H = 256 (`load`): w_hh_t is [2, 256, 1024].
        ensure!(self.w_hh_t.shape() == [2, 256, 1024], "lstm kernel needs w_hh_t [2, 256, 1024], got {:?}", self.w_hh_t.shape());
        let xp = x.matmul(&self.w_ih_t)?.add(&self.b)?; // [B, T, 2048]
        let xp = xp.reshape(&[bsz, t, 2, 1024])?.transpose_axes(&[2, 0, 1, 3])?; // [2, B, T, 1024]
        let lens: Vec<i32> = match lengths {
            Some(l) => l.to_vec(),
            None => vec![t; bsz as usize],
        };
        let lens = Array::from_slice(&lens, &[bsz]);
        // SAFETY: checked above: x is [B, T, in] f32 with in = rows of w_ih_t, so xp is
        // [2, B, T, 1024] f32 (row-contiguous: ensure_row_contiguous), w_hh_t is [2, 256, 1024],
        // lens has B entries, each in 0..=T. Grid (1024, 2, B) in threadgroups of 1024: thread r
        // of (dir, b) reads whh_t[dir, k, r] (k < 256) and xp[dir, b, t, r] for t < lens[b] <= T;
        // threads r < 256 write out[b, t, dir*256 + r] only for t < lens[b] <= T. Distinct
        // (b, t, dir, r) never collide; the output is zero-initialised.
        let out = unsafe {
            kernel.apply(
                &[&xp, &self.w_hh_t, &lens],
                &[MetalKernelOutput { shape: vec![bsz, t, 512], dtype: mlx_rs::Dtype::Float32 }],
                (1024, 2, bsz),
                (1024, 1, 1),
                MetalKernelApplyOptions { init_value: Some(0.0), ..Default::default() },
            )?
        }
        .pop()
        .ok_or_else(|| anyhow::anyhow!("lstm kernel produced no output"))?;
        Ok(out)
    }

    /// `x`: `[B, T, in]` -> `[B, T, D*H]`.
    ///
    /// `lengths` (per batch row) reproduces `pack_padded_sequence`: the reverse direction starts
    /// at each row's last valid step and outputs past a row's length are zero. `None` means every
    /// row is full length (the batch-1 case, where packing is a no-op).
    pub fn forward(&self, x: &Array, lengths: Option<&[i32]>) -> Result<Array> {
        if let Some(k) = &self.kernel {
            if LSTM_METAL.load(std::sync::atomic::Ordering::Relaxed) {
                return self.forward_metal(k, x, lengths);
            }
        }
        self.forward_steps(x, lengths)
    }

    /// The per-time-step MLX graph (one batched matmul per step, both directions together).
    pub fn forward_steps(&self, x: &Array, lengths: Option<&[i32]>) -> Result<Array> {
        let (bsz, t) = self.check_input(x, lengths)?;
        let h4 = 4 * self.hidden;
        let nd = if self.bidirectional { 2 } else { 1 };

        // Input projections for every step and direction at once: [B, T, D*4H].
        let xp = x.matmul(&self.w_ih_t)?.add(&self.b)?;
        // Per-direction step order. Reverse direction reads time reversed (within each length).
        let rev_idx = reverse_indices(bsz, t, lengths)?; // [B, T] i32
        let mut dirs = vec![xp.index((.., .., ..h4))];
        if self.bidirectional {
            let xb = xp.index((.., .., h4..));
            dirs.push(xb.take_along_axis(&rev_idx.expand_dims(-1)?, 1)?);
        }
        let xs = ops::stack(&dirs, 0)?; // [D, B, T, 4H]
        xs.eval()?;

        let mut h = ops::zeros::<f32>(&[nd, bsz, self.hidden])?;
        let mut c = ops::zeros::<f32>(&[nd, bsz, self.hidden])?;
        let mut outs = Vec::with_capacity(t as usize);
        let hs = self.hidden;
        for step in 0..t {
            let g = xs.index((.., .., step, ..)).add(h.matmul(&self.w_hh_t)?)?; // [D, B, 4H]
            let i = ops::sigmoid(g.index((.., .., ..hs)))?;
            let f = ops::sigmoid(g.index((.., .., hs..2 * hs)))?;
            let gg = ops::tanh(g.index((.., .., 2 * hs..3 * hs)))?;
            let o = ops::sigmoid(g.index((.., .., 3 * hs..)))?;
            c = f.multiply(&c)?.add(i.multiply(&gg)?)?;
            h = o.multiply(ops::tanh(&c)?)?;
            outs.push(h.clone());
            // Bound the lazy graph so long sequences don't build one giant graph.
            if step % 64 == 63 {
                mlx_rs::transforms::eval([&h, &c])?;
            }
        }
        let ys = ops::stack(&outs, 2)?; // [D, B, T, H]
        let mut parts = vec![ys.index((0, .., .., ..))];
        if self.bidirectional {
            // Undo the time reversal of the reverse direction.
            let yb = ys.index((1, .., .., ..));
            parts.push(yb.take_along_axis(&rev_idx.expand_dims(-1)?, 1)?);
        }
        let y = ops::concatenate(&parts, -1)?;
        match lengths {
            None => Ok(y),
            Some(l) => mask_time(&y, Some(&pad_mask(l, t)?)),
        }
    }
}

/// `[B, T]` index map reversing each row within its length (identity beyond it).
fn reverse_indices(bsz: i32, t: i32, lengths: Option<&[i32]>) -> Result<Array> {
    let mut idx = Vec::with_capacity((bsz * t) as usize);
    for b in 0..bsz {
        let len = lengths.map(|l| l[b as usize]).unwrap_or(t);
        for s in 0..t {
            idx.push(if s < len { len - 1 - s } else { s });
        }
    }
    Ok(Array::from_slice(&idx, &[bsz, t]))
}

/// `[B, T]` boolean mask, true where `t >= length` (upstream `text_mask`).
pub fn pad_mask(lengths: &[i32], t: i32) -> Result<Array> {
    let v: Vec<bool> = lengths.iter().flat_map(|&l| (0..t).map(move |s| s >= l)).collect();
    Ok(Array::from_slice(&v, &[lengths.len() as i32, t]))
}

/// `gelu_new` (HF): `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
pub fn gelu_new(x: &Array) -> Result<Array> {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    let x3 = x.multiply(x)?.multiply(x)?;
    let inner = x.add(x3.multiply(Array::from_f32(0.044715))?)?.multiply(Array::from_f32(k))?;
    Ok(x.multiply(Array::from_f32(0.5))?.multiply(ops::tanh(&inner)?.add(Array::from_f32(1.0))?)?)
}

/// LeakyReLU with explicit slope.
pub fn leaky_relu(x: &Array, slope: f32) -> Result<Array> {
    Ok(ops::maximum(x, x.multiply(Array::from_f32(slope))?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lstm() -> Lstm {
        Lstm {
            w_ih_t: Array::zeros::<f32>(&[8, 2048]).unwrap(),
            b: Array::zeros::<f32>(&[2048]).unwrap(),
            w_hh_t: Array::zeros::<f32>(&[2, 256, 1024]).unwrap(),
            hidden: 256,
            bidirectional: true,
            kernel: None,
        }
    }

    #[test]
    fn lstm_inputs_are_checked() {
        let l = lstm();
        let x = Array::zeros::<f32>(&[2, 5, 8]).unwrap();
        assert_eq!(l.check_input(&x, Some(&[5, 3])).unwrap(), (2, 5));
        assert_eq!(l.check_input(&x, None).unwrap(), (2, 5));
        // lengths beyond T would make the kernel read past the input
        assert!(l.check_input(&x, Some(&[6, 3])).is_err());
        assert!(l.check_input(&x, Some(&[-1, 3])).is_err());
        assert!(l.check_input(&x, Some(&[5])).is_err());
        assert!(l.check_input(&Array::zeros::<f32>(&[2, 5, 7]).unwrap(), None).is_err());
        assert!(l.check_input(&Array::zeros::<f32>(&[5, 8]).unwrap(), None).is_err());
        assert!(l.check_input(&Array::zeros::<f32>(&[0, 5, 8]).unwrap(), None).is_err());
        assert!(l.check_input(&Array::zeros::<f32>(&[1, 0, 8]).unwrap(), None).is_err());
        assert!(l.check_input(&Array::zeros::<i32>(&[1, 5, 8]).unwrap(), None).is_err());
    }
}
