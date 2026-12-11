//! iSTFTNet generator (upstream `kokoro/istftnet.py`) plus the acoustic-side building blocks
//! shared by the F0/N predictor and the decoder (`AdaIN1d`, `AdainResBlk1d`, weight-normed convs).
//!
//! Layout: activations are channels-last (`[1, T, C]`, MLX's NLC). Conv weights are stored in MLX
//! layout `[out, k, in]` with weight norm folded in at load time. Only the public `forward`s of
//! `F0NPredictor` / `Decoder` speak PyTorch layouts.
//!
//! Exactness: everything is f32 like upstream. The harmonic source (`SineGen` +
//! `SourceModuleHnNSF`) is the one place where f32 rounding gets amplified: its phase reaches
//! ~1e5 rad (one f32 ulp ~ 0.01 rad), and the generator later takes `atan2` of the source's STFT,
//! where a 1-ulp change of a near-zero imaginary part flips the phase between +pi and -pi (this
//! happens in practice in the first STFT frame, which reflect padding makes symmetric). So the
//! source runs as two custom Metal kernels that reproduce PyTorch's single-threaded CPU result
//! bit-for-bit:
//! * the `F.interpolate` index/weight formulas, including the fused multiply-adds clang emits;
//! * an exact cumulative sum (torch accumulates float in double; we use 64-bit fixed point);
//! * the phase scaling / noise / U-V arithmetic in upstream's operation order;
//! * `sin` = SLEEF `sinf_u35` (ported), with SLEEF's argument-reduction path chosen per group of 4
//!   lanes in `[1, 9, L]` memory order, as PyTorch's vectorised kernel does;
//! * `Linear(9 -> 1)` = first product, then sequential fmas, then bias (Accelerate's order; the
//!   last `L % 512` rows use another BLAS kernel whose order we do not reproduce: 1-ulp
//!   differences there, harmless);
//! * `tanh` = SLEEF `tanhf_u10` (ported).
//! The STFT that follows replays pocketfft bit-for-bit (see `stft.rs`).
//! "Single-threaded" matters only for `sin`: with N threads PyTorch splits the elementwise loop
//! into N chunks, which shifts the 4-lane groups; the oracle therefore runs with one thread.
//!
//! The `sinf_u35`, `tanhf_u10`, and `SLEEF_REMPITABSP` sections below are ported from SLEEF 3.9:
//! Copyright Naoki Shibata and contributors 2010 - 2024.
//! Distributed under the Boost Software License, Version 1.0 (see `THIRD_PARTY.md`).

use crate::adain::{AdainKernels, PoolTaps};
use crate::fftconv::{FftConv1d, FftKernels, GenConv, GenConvSet, ShortFftConv1d, WinoConv1d};
use crate::stft::Stft;
use crate::weights::Weights;
use anyhow::{bail, ensure, Context, Result};
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array, Dtype};
use std::time::Instant;

// ---------------------------------------------------------------------------------------------
// Tracing (per-stage intermediates for the equivalence tests, and per-stage timing)
// ---------------------------------------------------------------------------------------------

/// Optional per-stage instrumentation. `Trace::off()` costs nothing.
///
/// * `record`: keep each named intermediate, converted to the PyTorch layout of the matching
///   upstream tensor (see `oracle/dump_acoustic_side.py` for names and layouts).
/// * `sync`: force evaluation at each stage boundary and record the wall time since the previous
///   boundary (MLX is lazy, so this is how per-stage timings are obtained).
#[derive(Default)]
pub struct Trace {
    pub record: bool,
    pub sync: bool,
    pub entries: Vec<(String, Array)>,
    pub timings: Vec<(String, f64)>,
    last: Option<Instant>,
}

/// How to turn an internal tensor into the upstream layout when recording.
#[derive(Clone, Copy)]
pub enum Layout {
    /// internal `[1, T, C]` -> upstream `[1, C, T]`
    Ncl,
    /// already in upstream layout
    Same,
}

impl Trace {
    pub fn off() -> Self {
        Self::default()
    }
    pub fn recording() -> Self {
        Self { record: true, ..Self::default() }
    }
    pub fn timing() -> Self {
        Self { sync: true, ..Self::default() }
    }
    pub fn enabled(&self) -> bool {
        self.record || self.sync
    }
    /// Start the clock (stage times are measured from the previous boundary).
    pub fn start(&mut self) {
        self.last = Some(Instant::now());
    }
    pub fn stage(&mut self, name: &str, x: &Array, layout: Layout) -> Result<()> {
        if self.sync {
            x.eval()?;
            let now = Instant::now();
            let dt = self.last.map(|t| (now - t).as_secs_f64()).unwrap_or(0.0);
            self.timings.push((name.to_string(), dt));
            self.last = Some(now);
        }
        if self.record {
            let v = match layout {
                Layout::Ncl => x.transpose_axes(&[0, 2, 1])?,
                Layout::Same => x.clone(),
            };
            self.entries.push((name.to_string(), v));
        }
        Ok(())
    }
    pub fn get(&self, name: &str) -> Option<&Array> {
        self.entries.iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }
}

// ---------------------------------------------------------------------------------------------
// Primitives
// ---------------------------------------------------------------------------------------------

pub(crate) fn materialize(a: Array) -> Result<Array> {
    a.eval()?;
    Ok(a)
}

fn scalar(x: f32) -> Array {
    Array::from_f32(x)
}

/// `w = g * v / ||v||`, norm over every axis but 0 (PyTorch `weight_norm(dim=0)`), in the stored
/// PyTorch layout. For `ConvTranspose1d` axis 0 is the *input* channel axis, so the norm groups
/// differ from `Conv1d`'s even though the formula is the same.
fn fold_weight_norm(w: &Weights, prefix: &str) -> Result<Array> {
    let v = w.get(&format!("{prefix}.weight_v"))?;
    let g = w.get(&format!("{prefix}.weight_g"))?;
    let norm = v.square()?.sum_axes(&[1, 2], true)?.sqrt()?;
    Ok(v.multiply(g.divide(&norm)?)?)
}

fn opt_bias(w: &Weights, prefix: &str) -> Result<Option<Array>> {
    let key = format!("{prefix}.bias");
    if w.contains(&key) {
        Ok(Some(materialize(w.get(&key)?)?))
    } else {
        Ok(None)
    }
}

/// `nn.Conv1d` (optionally weight-normed) on NLC input.
pub struct Conv1d {
    /// `[out, k, in]`
    pub w: Array,
    pub b: Option<Array>,
    pub stride: i32,
    pub padding: i32,
    pub dilation: i32,
}

impl Conv1d {
    fn from_torch(wt: Array, b: Option<Array>, stride: i32, padding: i32, dilation: i32) -> Result<Self> {
        let w = materialize(wt.transpose_axes(&[0, 2, 1])?)?;
        Ok(Self { w, b, stride, padding, dilation })
    }
    /// weight-normed (`<prefix>.weight_g` / `weight_v`)
    pub fn load_wn(w: &Weights, prefix: &str, stride: i32, padding: i32, dilation: i32) -> Result<Self> {
        Self::from_torch(fold_weight_norm(w, prefix)?, opt_bias(w, prefix)?, stride, padding, dilation)
    }
    /// plain (`<prefix>.weight`)
    pub fn load(w: &Weights, prefix: &str, stride: i32, padding: i32) -> Result<Self> {
        Self::from_torch(w.get(&format!("{prefix}.weight"))?, opt_bias(w, prefix)?, stride, padding, 1)
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let y = ops::conv1d(x, &self.w, self.stride, self.padding, self.dilation, 1)?;
        Ok(match &self.b {
            Some(b) => y.add(b)?,
            None => y,
        })
    }

    /// Copy with the input channels zero-padded to `cin` (the input must be padded alike).
    pub fn padded_in(&self, cin: i32) -> Result<Self> {
        let c = self.w.shape()[2];
        let w = materialize(ops::pad(&self.w, &[(0, 0), (0, 0), (0, cin - c)], None, None)?)?;
        Ok(Self { w, b: self.b.clone(), stride: self.stride, padding: self.padding, dilation: self.dilation })
    }

    /// Copy with the output channels zero-padded to a multiple of `q` (MLX's implicit-GEMM conv
    /// needs `out % 16 == 0`; otherwise it unfolds the input explicitly, ~6x slower here).
    /// `forward` then returns the padded channel count: slice `..out` off the result.
    pub fn padded_out(&self, q: i32) -> Result<Self> {
        let o = self.w.shape()[0];
        let op = (o + q - 1) / q * q;
        let pad = |a: &Array, axis_pad: &[(i32, i32)]| -> Result<Array> { materialize(ops::pad(a, axis_pad, None, None)?) };
        let w = pad(&self.w, &[(0, op - o), (0, 0), (0, 0)])?;
        let b = match &self.b {
            Some(b) => Some(pad(b, &[(0, op - o)])?),
            None => None,
        };
        Ok(Self { w, b, stride: self.stride, padding: self.padding, dilation: self.dilation })
    }

    pub fn as_dtype(&self, dt: Dtype) -> Result<Self> {
        let w = materialize(self.w.as_dtype(dt)?)?;
        let b = match &self.b {
            Some(b) => Some(materialize(b.as_dtype(dt)?)?),
            None => None,
        };
        Ok(Self { w, b, stride: self.stride, padding: self.padding, dilation: self.dilation })
    }
}

/// Weight-normed `nn.ConvTranspose1d` (groups = 1) on NLC input.
pub struct ConvTranspose1d {
    /// `[in, k * out]`: column `j * out + o` holds tap `j` of output channel `o`
    pub w: Array,
    pub b: Array,
    pub k: i32,
    pub out_ch: i32,
    pub stride: i32,
    pub padding: i32,
}

impl ConvTranspose1d {
    pub fn load_wn(w: &Weights, prefix: &str, stride: i32, padding: i32) -> Result<Self> {
        let wt = fold_weight_norm(w, prefix)?; // torch layout [in, out, k]
        let sh = wt.shape().to_vec();
        let (cin, cout, k) = (sh[0], sh[1], sh[2]);
        ensure!(k % stride == 0, "{prefix}: kernel {k} not a multiple of stride {stride}");
        let wm = wt.transpose_axes(&[0, 2, 1])?.reshape(&[cin, k * cout])?;
        let b = w.get(&format!("{prefix}.bias"))?;
        Ok(Self { w: materialize(wm)?, b: materialize(b)?, k, out_ch: cout, stride, padding })
    }

    /// Transposed conv as PyTorch's CPU path computes it: one GEMM producing every tap's
    /// contribution (`[T, k, out]`), then col2im (overlap-add with hop = stride), then crop. Much
    /// cheaper than a stride-dilated convolution (MLX's `conv_transpose1d`), since k = m * stride.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let t = x.shape()[1];
        let (s, m) = (self.stride, self.k / self.stride);
        let y = ops::matmul(x, &self.w)?.reshape(&[t, m, s, self.out_ch])?;
        let mut acc: Option<Array> = None;
        for q in 0..m {
            let part = ops::pad(&y.index((.., q, .., ..)), &[(q, m - 1 - q), (0, 0), (0, 0)], None, None)?;
            acc = Some(match acc {
                None => part,
                Some(a) => a.add(&part)?,
            });
        }
        let full = acc.unwrap().reshape(&[1, (t + m - 1) * s, self.out_ch])?;
        let out_len = (t - 1) * s + self.k - 2 * self.padding;
        let y = full.index((.., self.padding..self.padding + out_len, ..));
        Ok(y.add(&self.b)?)
    }
}

/// The depthwise `ConvTranspose1d(C, C, k=3, stride=2, groups=C, padding=1, output_padding=1)`
/// (`pool` of an upsampling `AdainResBlk1d`), written out: `y[2t] = w1 x[t] + b`,
/// `y[2t+1] = w2 x[t] + w0 x[t+1] + b` (with `x[T] = 0`). Output length `2T`.
pub struct DepthwiseUp2 {
    w0: Array,
    w1: Array,
    w2: Array,
    b: Array,
}

impl DepthwiseUp2 {
    pub fn load_wn(w: &Weights, prefix: &str) -> Result<Self> {
        let wt = fold_weight_norm(w, prefix)?; // [C, 1, 3]
        let c = wt.shape()[0];
        let tap = |j: i32| -> Result<Array> { materialize(wt.index((.., 0, j)).reshape(&[1, 1, c])?) };
        Ok(Self { w0: tap(0)?, w1: tap(1)?, w2: tap(2)?, b: materialize(w.get(&format!("{prefix}.bias"))?)? })
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let sh = x.shape();
        let (t, c) = (sh[1], sh[2]);
        let even = x.multiply(&self.w1)?.add(&self.b)?;
        let next = ops::pad(&x.index((.., 1.., ..)), &[(0, 0), (0, 1), (0, 0)], None, None)?;
        let odd = x.multiply(&self.w2)?.add(next.multiply(&self.w0)?)?.add(&self.b)?;
        Ok(ops::stack(&[even, odd], 2)?.reshape(&[1, 2 * t, c])?)
    }
}

/// `nn.Linear`, weight stored `[in, out]`.
pub struct Linear {
    pub w_t: Array,
    pub b: Array,
}

impl Linear {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let wt = w.get(&format!("{prefix}.weight"))?.transpose_axes(&[1, 0])?;
        Ok(Self { w_t: materialize(wt)?, b: materialize(w.get(&format!("{prefix}.bias"))?)? })
    }
    pub fn forward(&self, x: &Array) -> Result<Array> {
        Ok(ops::matmul(x, &self.w_t)?.add(&self.b)?)
    }
}

pub fn leaky_relu(x: &Array, slope: f32) -> Result<Array> {
    Ok(ops::maximum(x, x.multiply(scalar(slope))?)?)
}

/// `AdaIN1d`: `(1 + gamma(s)) * InstanceNorm1d(x) + beta(s)`; instance statistics over time,
/// biased variance, eps = 1e-5 (the affine params are the identity: absent from the checkpoint).
pub struct AdaIN1d {
    fc: Linear,
    c: i32,
    /// column offset of this layer's `fc` in its `StyleBank` (set by `StyleBank::build`)
    bank_off: Option<i32>,
}

impl AdaIN1d {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let fc = Linear::load(w, &format!("{prefix}.fc"))?;
        let c = fc.b.shape()[0] / 2;
        ensure!(fc.w_t.shape()[1] == 2 * c, "{prefix}: fc weight {:?} vs bias {:?}", fc.w_t.shape(), fc.b.shape());
        Ok(Self { fc, c, bank_off: None })
    }
    /// `fc(s)` as `[2C]` (gamma then beta), for the fused kernels.
    pub fn style(&self, s: &Array) -> Result<Array> {
        Ok(self.fc.forward(s)?.reshape(&[2 * self.c])?)
    }
    /// `style(s)`, taken from the bank's projection `proj` (`StyleBank::project(s)`) when given.
    pub fn style_in(&self, s: &Array, proj: Option<&Array>) -> Result<Array> {
        match (proj, self.bank_off) {
            (Some(p), Some(o)) => Ok(p.index(o..o + 2 * self.c)),
            _ => self.style(s),
        }
    }
    pub fn forward(&self, x: &Array, s: &Array) -> Result<Array> {
        let h = self.fc.forward(s)?; // [1, 2C]
        let gamma = h.index((.., 0..self.c)).reshape(&[1, 1, self.c])?;
        let beta = h.index((.., self.c..)).reshape(&[1, 1, self.c])?;
        let mean = x.mean_axis(1, true)?;
        let xc = x.subtract(&mean)?;
        let var = xc.square()?.mean_axis(1, true)?;
        let normed = xc.multiply(var.add(scalar(1e-5))?.rsqrt()?)?;
        Ok(scalar(1.0).add(&gamma)?.multiply(&normed)?.add(&beta)?)
    }
}

/// Every `AdaIN1d` style projection (`fc(s)`, `[128] -> [2C]`) of one model part, concatenated
/// (review 3.1): one `addmm` per utterance instead of a matmul + add per AdaIN layer (70 layers,
/// 140 small dispatches). Each layer then reads its `[2C]` slice (`AdaIN1d::style_in`). The
/// projection is computed per call from the style vector (no cache, no shared mutable state).
pub struct StyleBank {
    /// `[128, N]`
    w: Array,
    /// `[N]`
    b: Array,
}

impl StyleBank {
    /// Concatenate the `fc`s of `layers` (in order) and record each layer's offset in it.
    pub fn build(layers: Vec<&mut AdaIN1d>) -> Result<Self> {
        ensure!(!layers.is_empty(), "StyleBank: no layers");
        let din = layers[0].fc.w_t.shape()[0];
        let mut off = 0;
        let (mut ws, mut bs) = (vec![], vec![]);
        for l in layers {
            ensure!(l.fc.w_t.shape()[0] == din, "StyleBank: style widths differ");
            l.bank_off = Some(off);
            off += 2 * l.c;
            ws.push(l.fc.w_t.clone());
            bs.push(l.fc.b.clone());
        }
        let w = materialize(ops::concatenate(&ws, 1)?.contiguous()?)?;
        let b = materialize(ops::concatenate(&bs, 0)?)?;
        Ok(Self { w, b })
    }

    /// `fc_l(s)` of every layer, concatenated: `s` `[1, 128]` -> `[N]`.
    pub fn project(&self, s: &Array) -> Result<Array> {
        ensure!(s.ndim() == 2 && s.shape()[0] == 1 && s.shape()[1] == self.w.shape()[0], "style must be [1, {}], got {:?}", self.w.shape()[0], s.shape());
        Ok(ops::matmul(s, &self.w)?.add(&self.b)?.reshape(&[-1])?)
    }

    /// Batched style projection: `ss` (`B` x `[1, 128]`) -> `Vec<[N]>` via ONE matmul.
    pub fn project_batch(&self, ss: &[Array]) -> Result<Vec<Array>> {
        if ss.len() == 1 {
            return Ok(vec![self.project(&ss[0])?]);
        }
        let refs: Vec<&Array> = ss.iter().collect();
        let s_all = ops::concatenate(&refs, 0)?; // [B, 128]
        let p_all = ops::matmul(&s_all, &self.w)?.add(&self.b)?; // [B, N]
        Ok((0..ss.len() as i32).map(|i| p_all.index(i)).collect())
    }
}

/// `AdainResBlk1d` (StyleTTS2): LeakyReLU(0.2), optional 2x upsample (nearest on the shortcut,
/// depthwise transposed conv in the residual), learned 1x1 shortcut when dims differ, output
/// scaled by `rsqrt(2)`.
pub struct AdainResBlk1d {
    norm1: AdaIN1d,
    norm2: AdaIN1d,
    conv1: Conv1d,
    conv2: Conv1d,
    conv1x1: Option<Conv1d>,
    pool: Option<DepthwiseUp2>,
    /// `conv1x1` weight as `[in, out]` (fast path: a plain matmul)
    sc_wt: Option<Array>,
    sc_wt_f16: Option<Array>,
    /// fast path: `conv1` weight with its input channels zero-padded to a multiple of 16 (MLX's
    /// implicit-GEMM conv needs it; 514 / 1090 otherwise take the explicit-unfold path)
    conv1_wp: Array,
    /// fast path: Winograd F(4, 3) weights of `conv1` (input channels padded as `conv1_wp`) and
    /// `conv2`, `[6, in, out]` (`adain::winograd_weights`)
    wino1: Array,
    wino2: Array,
    wino1_f16: Array,
    wino2_f16: Array,
}

impl AdainResBlk1d {
    pub fn load(w: &Weights, prefix: &str, upsample: bool) -> Result<Self> {
        let p = |n: &str| format!("{prefix}.{n}");
        let conv1x1 = if w.contains(&p("conv1x1.weight_v")) { Some(Conv1d::load_wn(w, &p("conv1x1"), 1, 0, 1)?) } else { None };
        let pool = if upsample { Some(DepthwiseUp2::load_wn(w, &p("pool"))?) } else { None };
        let sc_wt = match &conv1x1 {
            Some(c) => {
                let sh = c.w.shape().to_vec(); // [out, 1, in]
                Some(materialize(c.w.reshape(&[sh[0], sh[2]])?.transpose_axes(&[1, 0])?.contiguous()?)?)
            }
            None => None,
        };
        let sc_wt_f16 = match &sc_wt {
            Some(a) => Some(materialize(a.as_dtype(Dtype::Float16)?)?),
            None => None,
        };
        let conv1 = Conv1d::load_wn(w, &p("conv1"), 1, 1, 1)?;
        let cin = conv1.w.shape()[2];
        let conv1_wp = materialize(ops::pad(&conv1.w, &[(0, 0), (0, 0), (0, (16 - cin % 16) % 16)], None, None)?)?;
        let conv2 = Conv1d::load_wn(w, &p("conv2"), 1, 1, 1)?;
        let wino1 = crate::adain::winograd_weights(&conv1_wp)?;
        let wino2 = crate::adain::winograd_weights(&conv2.w)?;
        let wino1_f16 = materialize(wino1.as_dtype(Dtype::Float16)?)?;
        let wino2_f16 = materialize(wino2.as_dtype(Dtype::Float16)?)?;
        Ok(Self {
            sc_wt,
            sc_wt_f16,
            wino1,
            wino2,
            wino1_f16,
            wino2_f16,
            conv1_wp,
            norm1: AdaIN1d::load(w, &p("norm1"))?,
            norm2: AdaIN1d::load(w, &p("norm2"))?,
            conv1,
            conv2,
            conv1x1,
            pool,
        })
    }
    pub fn forward(&self, x: &Array, s: &Array) -> Result<Array> {
        // residual
        let mut r = leaky_relu(&self.norm1.forward(x, s)?, 0.2)?;
        if let Some(pool) = &self.pool {
            r = pool.forward(&r)?;
        }
        let r = self.conv1.forward(&r)?;
        let r = leaky_relu(&self.norm2.forward(&r, s)?, 0.2)?;
        let r = self.conv2.forward(&r)?;
        // shortcut
        let mut sc = if self.pool.is_some() { Array::repeat_axis::<f32>(x, 2, 1)? } else { x.clone() };
        if let Some(c) = &self.conv1x1 {
            sc = c.forward(&sc)?;
        }
        // torch.rsqrt(torch.tensor(2)) in f32
        Ok(r.add(&sc)?.multiply(scalar(std::f32::consts::FRAC_1_SQRT_2))?)
    }

    /// `forward` on the fused path when `k` is given, else the reference path.
    pub fn forward_with(&self, k: Option<&AdainKernels>, x: &Array, s: &Array) -> Result<Array> {
        self.forward_with_bank(k, x, s, None)
    }

    /// `forward_with`, the AdaIN styles taken from a `StyleBank` projection when `proj` is given.
    pub fn forward_with_bank(&self, k: Option<&AdainKernels>, x: &Array, s: &Array, proj: Option<&Array>) -> Result<Array> {
        self.forward_with_bank_f16(k, x, s, proj, false)
    }

    /// `forward_with_bank`, optionally running the Winograd & shortcut GEMMs in `Float16` (using
    /// the precomputed `wino1_f16`, `wino2_f16`, `sc_wt_f16` weights while keeping AdaIN & output
    /// accumulation in `Float32`).
    pub fn forward_with_bank_f16(&self, k: Option<&AdainKernels>, x: &Array, s: &Array, proj: Option<&Array>, use_f16: bool) -> Result<Array> {
        match k {
            Some(k) => self.forward_fast_bank_f16(k, x, s, proj, use_f16),
            None => self.forward(x, s),
        }
    }

    /// The block's two AdaIN layers (for `StyleBank::build`).
    pub fn adains_mut(&mut self) -> Vec<&mut AdaIN1d> {
        vec![&mut self.norm1, &mut self.norm2]
    }

    /// Fused path: AdaIN + LeakyReLU (+ pool) and the residual combine are single kernels; conv1's
    /// bias is dropped (the InstanceNorm that follows removes any per-channel constant); the 1x1
    /// shortcut runs before the nearest 2x repeat (it commutes; bit-identical per element).
    pub fn forward_fast(&self, k: &AdainKernels, x: &Array, s: &Array) -> Result<Array> {
        self.forward_fast_bank(k, x, s, None)
    }

    fn forward_fast_bank(&self, k: &AdainKernels, x: &Array, s: &Array, proj: Option<&Array>) -> Result<Array> {
        self.forward_fast_bank_f16(k, x, s, proj, false)
    }

    fn forward_fast_bank_f16(&self, k: &AdainKernels, x: &Array, s: &Array, proj: Option<&Array>, use_f16: bool) -> Result<Array> {
        let pool = self.pool.as_ref().map(|p| PoolTaps { w0: &p.w0, w1: &p.w1, w2: &p.w2, b: &p.b });
        // both k = 3 convs as Winograd F(4, 3): input transform fused into the AdaIN kernel,
        // output transform into the next consumer (`wino_out` / `combine`)
        let rows = x.shape()[1] * if self.pool.is_some() { 2 } else { 1 };
        let a = k.adain_act_wino(x, &self.norm1.style_in(s, proj)?, 200, pool, self.conv1_wp.shape()[2], true)?;
        let m1 = if use_f16 {
            ops::matmul(&a.as_dtype(Dtype::Float16)?, &self.wino1_f16)?.as_dtype(Dtype::Float32)?
        } else {
            ops::matmul(&a, &self.wino1)?
        };
        let r = k.wino_out(&m1, rows)?;
        let a = k.adain_act_wino(&r, &self.norm2.style_in(s, proj)?, 200, None, r.shape()[2], true)?;
        let m = if use_f16 {
            ops::matmul(&a.as_dtype(Dtype::Float16)?, &self.wino2_f16)?.as_dtype(Dtype::Float32)?
        } else {
            ops::matmul(&a, &self.wino2)?
        };
        let b2 = self.conv2.b.as_ref().context("conv2 bias")?;
        match (&self.sc_wt, &self.sc_wt_f16, &self.conv1x1) {
            (Some(wt), Some(wt16), Some(c)) => {
                let sc = if use_f16 {
                    ops::matmul(&x.as_dtype(Dtype::Float16)?, wt16)?.as_dtype(Dtype::Float32)?
                } else {
                    ops::matmul(x, wt)?
                };
                k.combine_wino(&m, b2, &sc, c.b.as_ref(), self.pool.is_some(), Some(rows))
            }
            _ => k.combine_wino(&m, b2, x, None, self.pool.is_some(), Some(rows)),
        }
    }

    /// Variable-length batched Winograd forward pass with ZERO padding and ZERO cross-utterance
    /// leakage: each utterance runs its own exact InstanceNorm/AdaIN/LeakyReLU/Winograd input
    /// transform (`[6, S_i, C_in]`), then ALL `B` utterances concatenate along the tile axis for
    /// ONE shared weight GEMM (`B`x fewer DRAM weight reads, `2B`x with `use_f16 = true`!).
    pub fn forward_fast_bank_batch(
        &self,
        k: &AdainKernels,
        xs: &[Array],
        ss: &[Array],
        projs: &[Option<&Array>],
        use_f16: bool,
    ) -> Result<Vec<Array>> {
        let b_n = xs.len();
        if b_n == 0 {
            return Ok(vec![]);
        }
        if b_n == 1 && !use_f16 {
            return Ok(vec![self.forward_fast_bank(k, &xs[0], &ss[0], projs[0])?]);
        }
        let up = if self.pool.is_some() { 2 } else { 1 };
        let c1_pad = self.conv1_wp.shape()[2];

        // 1. Per-utterance AdaIN1 + LeakyReLU + pool + Winograd input transform -> [6, S_i, C_in]
        let mut rows = Vec::with_capacity(b_n);
        let mut s_lens = Vec::with_capacity(b_n);
        let mut a1s = Vec::with_capacity(b_n);
        for i in 0..b_n {
            let r = xs[i].shape()[1] * up;
            let pool = self.pool.as_ref().map(|p| PoolTaps { w0: &p.w0, w1: &p.w1, w2: &p.w2, b: &p.b });
            let a = k.adain_act_wino(&xs[i], &self.norm1.style_in(&ss[i], projs[i])?, 200, pool, c1_pad, true)?;
            rows.push(r);
            s_lens.push(a.shape()[1]);
            a1s.push(a);
        }
        let a1_all = if b_n == 1 {
            a1s.pop().unwrap()
        } else {
            let refs: Vec<&Array> = a1s.iter().collect();
            ops::concatenate(&refs, 1)?
        };
        let m1_all = if use_f16 {
            ops::matmul(&a1_all.as_dtype(Dtype::Float16)?, &self.wino1_f16)?.as_dtype(Dtype::Float32)?
        } else {
            ops::matmul(&a1_all, &self.wino1)?
        };

        // 2. Per-utterance wino_out1 + AdaIN2 + LeakyReLU + Winograd input transform2
        let mut a2s = Vec::with_capacity(b_n);
        let mut off = 0i32;
        for i in 0..b_n {
            let s_i = s_lens[i];
            let m1_i = if b_n == 1 { m1_all.clone() } else { m1_all.index((.., off..off + s_i, ..)) };
            off += s_i;
            let r = k.wino_out(&m1_i, rows[i])?;
            let a2 = k.adain_act_wino(&r, &self.norm2.style_in(&ss[i], projs[i])?, 200, None, r.shape()[2], true)?;
            a2s.push(a2);
        }
        let a2_all = if b_n == 1 {
            a2s.pop().unwrap()
        } else {
            let refs: Vec<&Array> = a2s.iter().collect();
            ops::concatenate(&refs, 1)?
        };
        let m2_all = if use_f16 {
            ops::matmul(&a2_all.as_dtype(Dtype::Float16)?, &self.wino2_f16)?.as_dtype(Dtype::Float32)?
        } else {
            ops::matmul(&a2_all, &self.wino2)?
        };

        // 3. Batched 1x1 shortcut GEMM (if present) + per-utterance combine_wino
        let sc_all = match (&self.sc_wt, &self.sc_wt_f16) {
            (Some(wt), Some(wt16)) => {
                let x_all = if b_n == 1 {
                    xs[0].clone()
                } else {
                    let refs: Vec<&Array> = xs.iter().collect();
                    ops::concatenate(&refs, 1)?
                };
                let sc = if use_f16 {
                    ops::matmul(&x_all.as_dtype(Dtype::Float16)?, wt16)?.as_dtype(Dtype::Float32)?
                } else {
                    ops::matmul(&x_all, wt)?
                };
                Some(sc)
            }
            _ => None,
        };
        let b2 = self.conv2.b.as_ref().context("conv2 bias")?;
        let sc_b = self.conv1x1.as_ref().and_then(|c| c.b.as_ref());
        let mut outs = Vec::with_capacity(b_n);
        let mut s_off = 0i32;
        let mut t_off = 0i32;
        for i in 0..b_n {
            let s_i = s_lens[i];
            let t_i = xs[i].shape()[1];
            let m2_i = if b_n == 1 { m2_all.clone() } else { m2_all.index((.., s_off..s_off + s_i, ..)) };
            s_off += s_i;
            let out = match &sc_all {
                Some(sc) => {
                    let sc_i = if b_n == 1 { sc.clone() } else { sc.index((.., t_off..t_off + t_i, ..)) };
                    k.combine_wino(&m2_i, b2, &sc_i, sc_b, self.pool.is_some(), Some(rows[i]))?
                }
                None => k.combine_wino(&m2_i, b2, &xs[i], None, self.pool.is_some(), Some(rows[i]))?,
            };
            t_off += t_i;
            outs.push(out);
        }
        Ok(outs)
    }
}

/// `AdaINResBlock1` (generator resblock): three (AdaIN, Snake, dilated conv, AdaIN, Snake, conv)
/// branches applied sequentially with residual adds.
pub struct AdaINResBlock1 {
    pub convs1: Vec<Conv1d>,
    pub convs2: Vec<Conv1d>,
    adain1: Vec<AdaIN1d>,
    adain2: Vec<AdaIN1d>,
    /// (alpha, 1/alpha), each `[1, 1, C]`
    alpha1: Vec<(Array, Array)>,
    alpha2: Vec<(Array, Array)>,
    /// fast-path versions of (convs1[j], convs2[j]) (FFT or Winograd, plus shorter-tile variants
    /// for short signals) when enabled
    pub fft: Option<Vec<(GenConvSet, GenConvSet)>>,
}

fn load_alpha(w: &Weights, key: &str) -> Result<(Array, Array)> {
    let a = w.get(key)?; // [1, C, 1]
    let c = a.shape()[1];
    let a = a.reshape(&[1, 1, c])?;
    let inv = scalar(1.0).divide(&a)?;
    Ok((materialize(a)?, materialize(inv)?))
}

/// Snake: `x + (1/a) * sin(a x)^2`.
fn snake(x: &Array, a: &(Array, Array)) -> Result<Array> {
    Ok(x.add(a.1.multiply(x.multiply(&a.0)?.sin()?.square()?)?)?)
}

/// State of an `AdaINResBlock1` right before its final inverse transform (`forward_fft_pre_last`).
/// Used by the hybrid decoder so the GPU can execute almost the entire resblock asynchronously
/// while the CPU computes a sibling MRF resblock, then fuse the MRF average into the final kernel.
pub struct PendingInv {
    pub yf: Vec<Array>,
    pub x_res: Array,
    pub t: i32,
}

impl AdaINResBlock1 {
    pub fn load(w: &Weights, prefix: &str, k: i32, dilations: [i32; 3]) -> Result<Self> {
        let mut s = Self { convs1: vec![], convs2: vec![], adain1: vec![], adain2: vec![], alpha1: vec![], alpha2: vec![], fft: None };
        for (j, d) in dilations.iter().enumerate() {
            s.convs1.push(Conv1d::load_wn(w, &format!("{prefix}.convs1.{j}"), 1, (k * d - d) / 2, *d)?);
            s.convs2.push(Conv1d::load_wn(w, &format!("{prefix}.convs2.{j}"), 1, (k - 1) / 2, 1)?);
            s.adain1.push(AdaIN1d::load(w, &format!("{prefix}.adain1.{j}"))?);
            s.adain2.push(AdaIN1d::load(w, &format!("{prefix}.adain2.{j}"))?);
            s.alpha1.push(load_alpha(w, &format!("{prefix}.alpha1.{j}"))?);
            s.alpha2.push(load_alpha(w, &format!("{prefix}.alpha2.{j}"))?);
        }
        Ok(s)
    }
    pub fn forward(&self, x: &Array, s: &Array) -> Result<Array> {
        let mut x = x.clone();
        for j in 0..3 {
            let xt = snake(&self.adain1[j].forward(&x, s)?, &self.alpha1[j])?;
            let xt = self.convs1[j].forward(&xt)?;
            let xt = snake(&self.adain2[j].forward(&xt, s)?, &self.alpha2[j])?;
            let xt = self.convs2[j].forward(&xt)?;
            x = xt.add(&x)?;
        }
        Ok(x)
    }

    /// Prepare the FFT path (tile length `n`, frequency-domain dtype `dtype`).
    pub fn enable_fft(&mut self, n: i32, dtype: Dtype) -> Result<()> {
        self.enable_fast(n, dtype, false)
    }

    /// Prepare the fast path: FFT convolutions (tile length `n`), or for a k = 3 block with
    /// `wino`, Winograd F(4, 3) convolutions; transform-domain operands in `dtype`.
    pub fn enable_fast(&mut self, n: i32, dtype: Dtype, wino: bool) -> Result<()> {
        let mut v = vec![];
        let mk = |c: &Conv1d| -> Result<GenConv> {
            if wino && c.w.shape()[1] == 3 {
                Ok(GenConv::Wino(WinoConv1d::from_conv(c, dtype)?))
            } else {
                Ok(GenConv::Fft(FftConv1d::from_conv_dtype(c, n, dtype)?))
            }
        };
        for j in 0..3 {
            let pair = (mk(&self.convs1[j])?, mk(&self.convs2[j])?);
            // evaluate conv by conv: evaluating all 48 at once keeps every intermediate alive
            // (several GB of fresh allocations, ~2.5 s instead of ~0.2 s)
            pair.0.weights().eval()?;
            pair.1.weights().eval()?;
            v.push((GenConvSet::new(pair.0), GenConvSet::new(pair.1)));
        }
        self.fft = Some(v);
        Ok(())
    }

    /// Same as `forward`, on the fused FFT path. `part`: per-tile statistics of `x` if already
    /// known. Returns the output and its per-tile statistics.
    pub fn forward_fft(&self, kern: &FftKernels, x: &Array, s: &Array, part: Option<Array>) -> Result<(Array, Array)> {
        self.forward_fft_avg(kern, x, s, part, None)
    }

    /// `forward_fft`, optionally finishing an MRF in the last kernel (see
    /// `FftConv1d::transform_out_avg`).
    pub fn forward_fft_avg(&self, kern: &FftKernels, x: &Array, s: &Array, part: Option<Array>, avg: Option<(&Array, &Array, i32)>) -> Result<(Array, Array)> {
        self.forward_fft_bank(kern, x, s, None, part, avg)
    }

    /// Compact complex weights for signals of at most `max_tiles` tiles (FFT convs with n = 64;
    /// see `FftConv1d::set_compact`).
    pub fn set_compact(&mut self, max_tiles: i32) -> Result<()> {
        for (a, b) in self.fft.iter_mut().flatten() {
            for c in [a, b] {
                if let GenConv::Fft(f) = &mut c.main {
                    if f.n() == 64 {
                        f.set_compact(max_tiles)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Round 4b: for signals of at most `max_t` samples, run this block's FFT convs with kernel
    /// length `k` on `n_small`-point tiles: 16 / 32 (`ShortFftConv1d`, from an n = 64 conv) or
    /// 64 (`FftConv1d::derive`, from an n = 128 conv). The weights are views of the main conv's.
    pub fn add_short_tiles(&mut self, k: i32, n_small: i32, max_t: i32) -> Result<()> {
        for (a, b) in self.fft.iter_mut().flatten() {
            for c in [a, b] {
                let alt = match &c.main {
                    GenConv::Fft(f) if f.k() == k && n_small < f.n() => {
                        if n_small == 64 {
                            GenConv::Fft(f.derive(64)?)
                        } else {
                            GenConv::Short(ShortFftConv1d::from_fft(f, n_small)?)
                        }
                    }
                    _ => continue,
                };
                c.add(max_t, alt);
            }
        }
        Ok(())
    }

    /// Round 4b: this block's Winograd convs (k = 3) on F(6, 3) tiles (1.33 instead of 1.5 MACs
    /// per output, 8 instead of 6 transform points), keeping F(4, 3) for signals of at most
    /// `f43_max_t` samples (0 = never). `false`: back to F(4, 3) only.
    pub fn set_wino6(&mut self, on: bool, f43_max_t: i32) -> Result<()> {
        let dtype = match self.fft.as_ref().and_then(|v| v.first()) {
            Some((GenConvSet { main: GenConv::Wino(w), .. }, _)) => w.dtype(),
            _ => return Ok(()),
        };
        for (j, (a, b)) in self.fft.iter_mut().flatten().enumerate() {
            for (c, conv) in [(a, &self.convs1[j]), (b, &self.convs2[j])] {
                if !matches!(c.main, GenConv::Wino(_)) {
                    continue;
                }
                let main = WinoConv1d::from_conv_tile(conv, dtype, if on { 6 } else { 4 })?;
                main.weights().eval()?;
                *c = GenConvSet::new(GenConv::Wino(main));
                if on && f43_max_t > 0 {
                    c.add(f43_max_t, GenConv::Wino(WinoConv1d::from_conv_tile(conv, dtype, 4)?));
                }
            }
        }
        Ok(())
    }

    /// Drop the shorter-tile variants (`add_short_tiles`).
    pub fn clear_short_tiles(&mut self) {
        for (a, b) in self.fft.iter_mut().flatten() {
            a.clear_alts();
            b.clear_alts();
        }
    }

    /// The block's six AdaIN layers (for `StyleBank::build`).
    pub fn adains_mut(&mut self) -> Vec<&mut AdaIN1d> {
        self.adain1.iter_mut().chain(self.adain2.iter_mut()).collect()
    }

    /// `forward_fft_avg` with the AdaIN styles from a `StyleBank` projection when `proj` is given.
    pub fn forward_fft_bank(&self, kern: &FftKernels, x: &Array, s: &Array, proj: Option<&Array>, part: Option<Array>, avg: Option<(&Array, &Array, i32)>) -> Result<(Array, Array)> {
        let (y, p) = self.forward_fast_impl(kern, x, s, proj, part, avg, true)?;
        Ok((y, p.context("resblock statistics")?))
    }

    /// `forward_fft_bank` without the output's statistics: the last inverse transform skips the
    /// reduction and its stores (bit-identical output). Every generator caller discards them.
    pub fn forward_fft_out(&self, kern: &FftKernels, x: &Array, s: &Array, proj: Option<&Array>, part: Option<Array>, avg: Option<(&Array, &Array, i32)>) -> Result<Array> {
        Ok(self.forward_fast_impl(kern, x, s, proj, part, avg, false)?.0)
    }

    /// Run all 3 branches of the resblock up through the final conv's channel mixing (`mix`),
    /// stopping right before the final inverse transform so the caller can `async_eval` `yf` and
    /// `x_res` while a sibling MRF branch runs on the CPU, then complete with `finish_fft_avg`.
    pub fn forward_fft_pre_last(&self, kern: &FftKernels, x: &Array, s: &Array, proj: Option<&Array>, part: Option<Array>) -> Result<PendingInv> {
        let fft = self.fft.as_ref().context("fft path not enabled")?;
        let mut part = match part {
            Some(p) => p,
            None => kern.partials(x)?,
        };
        let mut x = x.clone();
        let t = x.shape()[1];
        for j in 0..3 {
            let a1 = kern.affine(&part, &self.adain1[j].style_in(s, proj)?, &self.alpha1[j].0, &self.alpha1[j].1)?;
            let (xt, pt) = fft[j].0.pick(t).forward(kern, &x, Some(&a1), None)?;
            let a2 = kern.affine(&pt, &self.adain2[j].style_in(s, proj)?, &self.alpha2[j].0, &self.alpha2[j].1)?;
            let c2 = fft[j].1.pick(t);
            let yf = c2.mix(&c2.transform_in(kern, &xt, Some(&a2))?)?;
            if j == 2 {
                return Ok(PendingInv { yf, x_res: x, t });
            }
            let (xn, pn) = c2.transform_out_avg(kern, &yf, t, Some(&x), None)?;
            x = xn;
            part = pn;
        }
        unreachable!("three branches")
    }

    /// Finish a resblock paused by `forward_fft_pre_last` (last inverse transform, residual add,
    /// and optional fused MRF average + LeakyReLU, without output statistics).
    pub fn finish_fft_avg(&self, kern: &FftKernels, p: PendingInv, avg: Option<(&Array, &Array, i32)>) -> Result<Array> {
        let fft = self.fft.as_ref().context("fft path not enabled")?;
        let c2 = fft[2].1.pick(p.t);
        c2.transform_out_nostats(kern, &p.yf, p.t, Some(&p.x_res), avg)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_fast_impl(&self, kern: &FftKernels, x: &Array, s: &Array, proj: Option<&Array>, part: Option<Array>, avg: Option<(&Array, &Array, i32)>, need_stats: bool) -> Result<(Array, Option<Array>)> {
        let fft = self.fft.as_ref().context("fft path not enabled")?;
        let mut part = match part {
            Some(p) => p,
            None => kern.partials_act(x)?,
        };
        let mut x = x.clone();
        let t = x.shape()[1];
        for j in 0..3 {
            let a1 = kern.affine(&part, &self.adain1[j].style_in(s, proj)?, &self.alpha1[j].0, &self.alpha1[j].1)?;
            let (xt, pt) = fft[j].0.pick(t).forward(kern, &x, Some(&a1), None)?;
            let a2 = kern.affine(&pt, &self.adain2[j].style_in(s, proj)?, &self.alpha2[j].0, &self.alpha2[j].1)?;
            let c2 = fft[j].1.pick(t);
            let yf = c2.mix(&c2.transform_in(kern, &xt, Some(&a2))?)?;
            if j == 2 {
                return if need_stats {
                    let (xn, pn) = c2.transform_out_avg(kern, &yf, t, Some(&x), avg)?;
                    Ok((xn, Some(pn)))
                } else {
                    Ok((c2.transform_out_nostats(kern, &yf, t, Some(&x), avg)?, None))
                };
            }
            let (xn, pn) = c2.transform_out_avg(kern, &yf, t, Some(&x), None)?;
            x = xn;
            part = pn;
        }
        unreachable!("three branches")
    }
}

// ---------------------------------------------------------------------------------------------
// Noise
// ---------------------------------------------------------------------------------------------

/// Source of the random draws upstream makes in `SineGen` / `SourceModuleHnNSF`.
pub enum Noise {
    /// all random draws replaced by zeros (deterministic)
    Zero,
    /// engine-generated noise (MLX PRNG)
    Seeded(u64),
    /// the exact tensors upstream drew: `rand_ini` `[1, 9]` (column 0 is zeroed, as upstream does),
    /// `sine_noise` `[1, L, 9]`, `uv_noise` `[1, L, 1]` (L = samples)
    Provided { rand_ini: Array, sine_noise: Array, uv_noise: Array },
}

// ---------------------------------------------------------------------------------------------
// Harmonic source (SineGen + SourceModuleHnNSF), as two Metal kernels
// ---------------------------------------------------------------------------------------------

pub const SAMPLE_RATE: f64 = 24000.0;
/// prod(upsample_rates) * hop = 10 * 6 * 5
pub const UPSAMPLE_SCALE: usize = 300;
pub const HARMONICS: usize = 9; // harmonic_num = 8, plus the fundamental

const SINE_HEADER: &str = r#"

// ---- Port of SLEEF 3.9 `sinf_u35` and `tanhf_u10` (purecfma variants), which PyTorch's CPU
// kernels use for float `sin` / `tanh`.
//   Copyright Naoki Shibata and contributors 2010 - 2024.
// Distributed under the Boost Software License, Version 1.0 (full text in THIRD_PARTY.md, or
// http://www.boost.org/LICENSE_1_0.txt). This notice also covers `SLEEF_REMPITABSP`.
// Every operation below is one IEEE op or an explicit fma,
// mirroring the C source, so results are bit-identical to SLEEF's.
struct sl_df { float x; float y; };
inline sl_df sl_mk(float x, float y) { sl_df r; r.x = x; r.y = y; return r; }
inline float sl_mulsign(float x, float y) { return as_type<float>(as_type<uint>(x) ^ (as_type<uint>(y) & 0x80000000u)); }
inline float sl_rec(float x) { return metal::precise::divide(1.0f, x); }
inline sl_df sl_mul_ff(float x, float y) { float s = x * y; return sl_mk(s, metal::fma(x, y, -s)); }
inline sl_df sl_mul_df_f(sl_df x, float y) { float s = x.x * y; return sl_mk(s, metal::fma(x.y, y, metal::fma(x.x, y, -s))); }
inline sl_df sl_mul_df_df(sl_df x, sl_df y) {
    float s = x.x * y.x;
    return sl_mk(s, metal::fma(x.x, y.y, metal::fma(x.y, y.x, metal::fma(x.x, y.x, -s))));
}
inline sl_df sl_squ(sl_df x) { float s = x.x * x.x; float xx = x.x + x.x; return sl_mk(s, metal::fma(xx, x.y, metal::fma(x.x, x.x, -s))); }
inline sl_df sl_normalize(sl_df t) { float s = t.x + t.y; float a = t.x - s; return sl_mk(s, a + t.y); }
inline sl_df sl_add2_df_df(sl_df x, sl_df y) {
    float s = x.x + y.x; float v = s - x.x;
    float a = s - v; float b = x.x - a; float c = y.x - v; float t = b + c;
    float d = x.y + y.y; return sl_mk(s, t + d);
}
inline sl_df sl_add2_df_f(sl_df x, float y) {
    float s = x.x + y; float v = s - x.x;
    float a = s - v; float b = x.x - a; float c = y - v; float t = b + c;
    return sl_mk(s, t + x.y);
}
inline sl_df sl_add_f_df(float x, sl_df y) { float s = x + y.x; float a = x - s; a = a + y.x; return sl_mk(s, a + y.y); }
inline sl_df sl_add_df_df(sl_df x, sl_df y) { float s = x.x + y.x; float a = x.x - s; a = a + y.x; a = a + x.y; return sl_mk(s, a + y.y); }
inline sl_df sl_rec_df(sl_df d) { float s = sl_rec(d.x); float e = metal::fma(-d.y, s, metal::fma(-d.x, s, 1.0f)); return sl_mk(s, s * e); }
inline sl_df sl_div(sl_df n, sl_df d) {
    float t = sl_rec(d.x); float s = n.x * t; float u = metal::fma(t, n.x, -s);
    float v = metal::fma(-d.y, t, metal::fma(-d.x, t, 1.0f));
    return sl_mk(s, metal::fma(s, v, metal::fma(n.y, t, u)));
}
inline float sl_pow2i(int q) { return as_type<float>((q + 0x7f) << 23); }
inline float sl_ldexp2(float d, int e) { float a = d * sl_pow2i(e >> 1); return a * sl_pow2i(e - (e >> 1)); }

// rempisubf + rempif (Payne-Hanek reduction for |x| >= 39000)
inline float sl_rempisub(float x, thread int& vi) {
    float y = metal::rint(x * 4.0f);
    float rx = metal::rint(x) * 4.0f;
    vi = int(metal::trunc(y - rx));
    float y4 = y * 0.25f;
    return x - y4;
}
template <typename PT>
inline sl_df sl_rempif(float a, thread int& qout, PT tab) {
    int ex = int((as_type<uint>(a) >> 23) & 0xffu) - 0x7f;
    ex = ex - 25;
    int q = (ex > 90 - 25) ? -64 : 0;
    a = as_type<float>(as_type<int>(a) + (q << 23));
    ex = ex & ~(ex >> 31);
    ex = ex << 2;
    sl_df x = sl_mul_ff(a, tab[ex]);
    int di; float fx = sl_rempisub(x.x, di);
    q = di; x.x = fx; x = sl_normalize(x);
    sl_df y = sl_mul_ff(a, tab[ex + 1]);
    x = sl_add2_df_df(x, y);
    fx = sl_rempisub(x.x, di);
    q = q + di; x.x = fx; x = sl_normalize(x);
    y = sl_mul_df_f(sl_mk(tab[ex + 2], tab[ex + 3]), a);
    x = sl_add2_df_df(x, y);
    x = sl_normalize(x);
    x = sl_mul_df_df(x, sl_mk(3.1415927410125732422f * 2.0f, -8.7422776573475857731e-08f * 2.0f));
    if (metal::fabs(a) < 0.7f) { x = sl_mk(a, 0.0f); }
    qout = q;
    return x;
}

// sinf_u35 with the reduction path chosen by the caller (SLEEF picks it per vector of lanes:
// 0 if all |x| < 125, else 1 if all |x| < 39000, else 2).
template <typename PT>
inline float sl_sinf_u35(float d, int path, PT tab) {
    float r = d; int q; float u;
    if (path == 0) {
        q = int(metal::rint(d * 0.318309886183790671537767526745028724f)); u = float(q);
        d = metal::fma(u, -3.1414794921875f, d);
        d = metal::fma(u, -0.00011315941810607910156f, d);
        d = metal::fma(u, -1.9841872589410058936e-09f, d);
    } else if (path == 1) {
        q = int(metal::rint(d * 0.318309886183790671537767526745028724f)); u = float(q);
        d = metal::fma(u, -3.140625f, d);
        d = metal::fma(u, -0.0009670257568359375f, d);
        d = metal::fma(u, -6.2771141529083251953e-07f, d);
        d = metal::fma(u, -1.2154201256553420762e-10f, d);
    } else {
        int qi; sl_df df = sl_rempif(d, qi, tab);
        q = qi & 3;
        q = q + q + (df.x > 0.0f ? 2 : 1);
        q = q >> 2;
        bool o = (qi & 1) == 1;
        sl_df x = sl_mk(sl_mulsign(3.1415927410125732422f * -0.5f, df.x), sl_mulsign(-8.7422776573475857731e-08f * -0.5f, df.x));
        x = sl_add2_df_df(df, x);
        if (o) { df = x; }
        d = df.x + df.y;
        if (metal::isinf(r) || metal::isnan(r)) { d = as_type<float>(0xffffffffu); }
    }
    float s = d * d;
    if ((q & 1) == 1) { d = -d; }
    u = 2.6083159809786593541503e-06f;
    u = metal::fma(u, s, -0.0001981069071916863322258f);
    u = metal::fma(u, s, 0.00833307858556509017944336f);
    u = metal::fma(u, s, -0.166666597127914428710938f);
    float ud = u * d;
    float sud = s * ud;
    u = sud + d;
    if (r == 0.0f && metal::signbit(r)) { u = r; }
    return u;
}

inline sl_df sl_expk2f(sl_df d) {
    float u = d.x + d.y;
    u = u * 1.442695040888963407359924681001892137426645954152985934135449406931f;
    int q = int(metal::rint(u));
    float fq = float(q);
    float p1 = fq * -0.693145751953125f;
    sl_df s = sl_add2_df_f(d, p1);
    float p2 = fq * -1.428606765330187045e-06f;
    s = sl_add2_df_f(s, p2);
    u = 0.1980960224e-3f;
    u = metal::fma(u, s.x, 0.1394256484e-2f);
    u = metal::fma(u, s.x, 0.8333456703e-2f);
    u = metal::fma(u, s.x, 0.4166637361e-1f);
    sl_df t = sl_add2_df_f(sl_mul_df_f(s, u), 0.166666659414234244790680580464e+0f);
    t = sl_add2_df_f(sl_mul_df_df(s, t), 0.5f);
    t = sl_add2_df_df(s, sl_mul_df_df(sl_squ(s), t));
    t = sl_add_f_df(1.0f, t);
    t.x = sl_ldexp2(t.x, q);
    t.y = sl_ldexp2(t.y, q);
    if (d.x < -104.0f) { t = sl_mk(0.0f, 0.0f); }
    return t;
}

inline float sl_tanhf_u10(float x) {
    float y = metal::fabs(x);
    sl_df d = sl_expk2f(sl_mk(y, 0.0f));
    sl_df e = sl_rec_df(d);
    d = sl_div(sl_add_df_df(d, sl_mk(-e.x, -e.y)), sl_add_df_df(d, e));
    y = d.x + d.y;
    if (metal::fabs(x) > 8.664339742f || metal::isnan(y)) { y = 1.0f; }
    y = sl_mulsign(y, x);
    if (metal::isnan(x)) { y = as_type<float>(0xffffffffu); }
    return y;
}
// Index of the nn.Upsample(scale_factor=300, mode='nearest') source sample.
inline int nearest_src(int i, float sc, int n_in) {
    return min(int(floor(float(i) * sc)), n_in - 1);
}
// rad_values = (f0 * (h+1) / 24000) % 1  (Python-style modulo), at full sample rate.
// (pointer types are templated: MLX passes inputs with < 8 elements in the constant space)
template <typename PF, typename PR>
inline float rad_at(PF f0, int i, uint h, float sc_near, int d0, PR rand_ini) {
    float fv = f0[nearest_src(i, sc_near, d0)];
    float fn = fv * float(h + 1);
    float r = metal::precise::divide(fn, 24000.0f);
    r = metal::precise::fmod(r, 1.0f);
    if (r != 0.0f && r < 0.0f) { r += 1.0f; }
    if (i == 0 && h != 0) { r = r + rand_ini[h]; }
    return r;
}
// F.interpolate(mode='linear', align_corners=False) source index / weights, as torch's CPU
// kernel computes them (the source index uses a fused multiply-add on arm64).
inline void lin_src(int dst, float scale, int n_in, thread int& i0, thread int& i1,
                    thread float& l0, thread float& l1) {
    float src = metal::fma(scale, float(dst) + 0.5f, -0.5f);
    src = src < 0.0f ? 0.0f : src;
    i0 = min(int(floor(src)), n_in - 1);
    l1 = metal::min(metal::max(src - float(i0), 0.0f), 1.0f);
    i1 = i0 + ((i0 < n_in - 1) ? 1 : 0);
    l0 = 1.0f - l1;
}
"#;

/// One thread per harmonic: downsample rad (linear, 1/300), exact cumsum, scale to the phase at
/// the low rate: `phase_lo[d, h] = ((cumsum * 2) * pi) * 300`.
const PHASE_LO_SRC: &str = r#"
    uint h = thread_position_in_grid.x;
    if (h >= 9) { return; }
    int L = iparams[0]; int D = iparams[1]; int D0 = iparams[2];
    float sc_near = fparams[0]; float sc_down = fparams[1];
    long acc = 0;
    for (int d = 0; d < D; ++d) {
        int i0, i1; float l0, l1;
        lin_src(d, sc_down, L, i0, i1, l0, l1);
        float r0 = rad_at(f0, i0, h, sc_near, D0, rand_ini);
        float r1 = rad_at(f0, i1, h, sc_near, D0, rand_ini);
        float v = metal::fma(l0, r0, l1 * r1);
        // torch's CPU cumsum accumulates float in double; a 2^-48 fixed-point sum is exact for
        // all practical purposes and rounds to the same float.
        acc += long(v * 281474976710656.0f);
        float cs = float(acc) * 3.5527136788005009e-15f;
        phase_lo[d * 9 + h] = ((cs * 2.0f) * 3.14159274101257324f) * 300.0f;
    }
"#;

/// One thread per (reflect-padded) output sample: upsample phase (linear, x300), sines, U/V,
/// noise, Linear(9 -> 1), tanh. Output is the harmonic source already reflect-padded by 10 on
/// each side for the STFT.
const SOURCE_SRC: &str = r#"
    // One thread per group of 4 consecutive samples (PyTorch evaluates `sin` on [1, 9, L] memory,
    // 4 lanes at a time; L % 4 == 0, so a group never straddles two harmonics).
    int g = int(thread_position_in_grid.x);
    int L = iparams[0]; int D = iparams[1]; int D0 = iparams[2];
    if (4 * g >= L) { return; }
    float sc_near = fparams[0]; float sc_up = fparams[2];
    float uv[4], amp[4], acc[4];
    int i0[4], i1[4]; float l0[4], l1[4];
    for (int k = 0; k < 4; ++k) {
        int i = 4 * g + k;
        float fv = f0[nearest_src(i, sc_near, D0)];
        uv[k] = fv > 10.0f ? 1.0f : 0.0f;
        // uv * 0.003 + ((1 - uv) * 0.1) / 3, with uv in {0, 1}
        amp[k] = uv[k] > 0.0f ? 0.003f : (0.1f / 3.0f);
        lin_src(i, sc_up, D, i0[k], i1[k], l0[k], l1[k]);
    }
    for (uint h = 0; h < 9; ++h) {
        float ph[4]; float mx = 0.0f;
        for (int k = 0; k < 4; ++k) {
            ph[k] = metal::fma(l0[k], phase_lo[i0[k] * 9 + h], l1[k] * phase_lo[i1[k] * 9 + h]);
            mx = metal::max(mx, metal::fabs(ph[k]));
        }
        int path = mx < 125.0f ? 0 : (mx < 39000.0f ? 1 : 2);
        for (int k = 0; k < 4; ++k) {
            int i = 4 * g + k;
            float sw = sl_sinf_u35(ph[k], path, rtab) * 0.1f;
            float nz = amp[k] * noise[i * 9 + h];
            sw = sw * uv[k];
            sw = sw + nz;
            // Linear(9 -> 1) as torch's BLAS computes it: first product rounded, then fmas
            float p = lin_w[h] * sw;
            acc[k] = (h == 0) ? p : metal::fma(lin_w[h], sw, acc[k]);
        }
    }
    for (int k = 0; k < 4; ++k) {
        int i = 4 * g + k;
        float v = sl_tanhf_u10(acc[k] + lin_b[0]);
        out[i + 10] = v;
        // reflect padding for the STFT (center=True): padded[10 - i] = x[i], padded[2L + 8 - i] = x[i]
        if (i >= 1 && i <= 10) { out[10 - i] = v; }
        if (i >= L - 11 && i <= L - 2) { out[2 * L + 8 - i] = v; }
    }
"#;

/// `Sleef_rempitabsp` (SLEEF 3.9): Payne-Hanek table for `sinf_u35`. Copyright Naoki Shibata and
/// contributors 2010 - 2024; Boost Software License 1.0 (text in THIRD_PARTY.md).
const SLEEF_REMPITABSP: [f32; 416] = [
    0.159154892, 5.112411827e-08, 3.626141271e-15, -2.036222915e-22,
    0.03415493667, 6.420638243e-09, 7.342738037e-17, 8.135951656e-24,
    0.03415493667, 6.420638243e-09, 7.342738037e-17, 8.135951656e-24,
    0.002904943191, -9.861969574e-11, -9.839336547e-18, -1.790215892e-24,
    0.002904943191, -9.861969574e-11, -9.839336547e-18, -1.790215892e-24,
    0.002904943191, -9.861969574e-11, -9.839336547e-18, -1.790215892e-24,
    0.002904943191, -9.861969574e-11, -9.839336547e-18, -1.790215892e-24,
    0.0009518179577, 1.342109202e-10, 1.791623576e-17, 1.518506657e-24,
    0.0009518179577, 1.342109202e-10, 1.791623576e-17, 1.518506657e-24,
    0.0004635368241, 1.779561221e-11, 4.038449606e-18, -1.358546052e-25,
    0.0002193961991, 1.779561221e-11, 4.038449606e-18, -1.358546052e-25,
    9.73258866e-05, 1.779561221e-11, 4.038449606e-18, -1.358546052e-25,
    3.62907449e-05, 3.243700447e-12, 5.690024473e-19, 7.09405479e-26,
    5.773168596e-06, 1.424711477e-12, 1.3532163e-19, 1.92417627e-26,
    5.773168596e-06, 1.424711477e-12, 1.3532163e-19, 1.92417627e-26,
    5.773168596e-06, 1.424711477e-12, 1.3532163e-19, 1.92417627e-26,
    1.958472239e-06, 5.152167755e-13, 1.3532163e-19, 1.92417627e-26,
    5.112411827e-08, 3.626141271e-15, -2.036222915e-22, 6.177847236e-30,
    5.112411827e-08, 3.626141271e-15, -2.036222915e-22, 6.177847236e-30,
    5.112411827e-08, 3.626141271e-15, -2.036222915e-22, 6.177847236e-30,
    5.112411827e-08, 3.626141271e-15, -2.036222915e-22, 6.177847236e-30,
    5.112411827e-08, 3.626141271e-15, -2.036222915e-22, 6.177847236e-30,
    5.112411827e-08, 3.626141271e-15, -2.036222915e-22, 6.177847236e-30,
    2.132179588e-08, 3.626141271e-15, -2.036222915e-22, 6.177847236e-30,
    6.420638243e-09, 7.342738037e-17, 8.135951656e-24, -1.330400526e-31,
    6.420638243e-09, 7.342738037e-17, 8.135951656e-24, -1.330400526e-31,
    2.695347945e-09, 7.342738037e-17, 8.135951656e-24, -1.330400526e-31,
    8.327027956e-10, 7.342738037e-17, 8.135951656e-24, -1.330400526e-31,
    8.327027956e-10, 7.342738037e-17, 8.135951656e-24, -1.330400526e-31,
    3.670415083e-10, 7.342738037e-17, 8.135951656e-24, -1.330400526e-31,
    1.342109202e-10, 1.791623576e-17, 1.518506361e-24, 2.613904e-31,
    1.779561221e-11, 4.038449606e-18, -1.358545683e-25, -3.443243946e-32,
    1.779561221e-11, 4.038449606e-18, -1.358545683e-25, -3.443243946e-32,
    1.779561221e-11, 4.038449606e-18, -1.358545683e-25, -3.443243946e-32,
    3.243700447e-12, 5.690024473e-19, 7.094053557e-26, 1.487136711e-32,
    3.243700447e-12, 5.690024473e-19, 7.094053557e-26, 1.487136711e-32,
    3.243700447e-12, 5.690024473e-19, 7.094053557e-26, 1.487136711e-32,
    1.424711477e-12, 1.3532163e-19, 1.924175961e-26, 2.545416018e-33,
    5.152167755e-13, 1.3532163e-19, 1.924175961e-26, 2.545416018e-33,
    6.046956013e-14, -2.036222915e-22, 6.177846108e-30, 1.082084378e-36,
    6.046956013e-14, -2.036222915e-22, 6.177846108e-30, 1.082084378e-36,
    6.046956013e-14, -2.036222915e-22, 6.177846108e-30, 1.082084378e-36,
    3.626141271e-15, -2.036222915e-22, 6.177846108e-30, 1.082084378e-36,
    3.626141271e-15, -2.036222915e-22, 6.177846108e-30, 1.082084378e-36,
    3.626141271e-15, -2.036222915e-22, 6.177846108e-30, 1.082084378e-36,
    3.626141271e-15, -2.036222915e-22, 6.177846108e-30, 1.082084378e-36,
    7.342738037e-17, 8.135951656e-24, -1.330400526e-31, 6.296048013e-40,
    7.342738037e-17, 8.135951656e-24, -1.330400526e-31, 6.296048013e-40,
    7.342738037e-17, 8.135951656e-24, -1.330400526e-31, 6.296048013e-40,
    7.342738037e-17, 8.135951656e-24, -1.330400526e-31, 6.296048013e-40,
    7.342738037e-17, 8.135951656e-24, -1.330400526e-31, 6.296048013e-40,
    7.342738037e-17, 8.135951656e-24, -1.330400526e-31, 6.296048013e-40,
    1.791623576e-17, 1.518506361e-24, 2.61390353e-31, 4.764937743e-38,
    1.791623576e-17, 1.518506361e-24, 2.61390353e-31, 4.764937743e-38,
    4.038449606e-18, -1.358545683e-25, -3.443243946e-32, 6.296048013e-40,
    4.038449606e-18, -1.358545683e-25, -3.443243946e-32, 6.296048013e-40,
    5.690024473e-19, 7.094053557e-26, 1.487136711e-32, 6.296048013e-40,
    5.690024473e-19, 7.094053557e-26, 1.487136711e-32, 6.296048013e-40,
    5.690024473e-19, 7.094053557e-26, 1.487136711e-32, 6.296048013e-40,
    1.3532163e-19, 1.924175961e-26, 2.545415467e-33, 6.296048013e-40,
    1.3532163e-19, 1.924175961e-26, 2.545415467e-33, 6.296048013e-40,
    2.690143217e-20, -1.452834402e-28, -6.441077673e-36, -1.764234767e-42,
    2.690143217e-20, -1.452834402e-28, -6.441077673e-36, -1.764234767e-42,
    2.690143217e-20, -1.452834402e-28, -6.441077673e-36, -1.764234767e-42,
    1.334890502e-20, -1.452834402e-28, -6.441077673e-36, -1.764234767e-42,
    6.572641438e-21, -1.452834402e-28, -6.441077673e-36, -1.764234767e-42,
    0.05874381959, 1.222115387e-08, 7.693612965e-16, 1.792054435e-22,
    0.02749382704, 4.77057327e-09, 7.693612965e-16, 1.792054435e-22,
    0.01186883077, 1.045283415e-09, 3.252721926e-16, 7.332633139e-23,
    0.00405633077, 1.045283415e-09, 3.252721926e-16, 7.332633139e-23,
    0.000150081818, -2.454155802e-12, 1.161414894e-20, 1.291319272e-27,
    0.000150081818, -2.454155802e-12, 1.161414894e-20, 1.291319272e-27,
    0.000150081818, -2.454155802e-12, 1.161414894e-20, 1.291319272e-27,
    0.000150081818, -2.454155802e-12, 1.161414894e-20, 1.291319272e-27,
    0.000150081818, -2.454155802e-12, 1.161414894e-20, 1.291319272e-27,
    2.801149822e-05, 4.821800945e-12, 8.789757674e-19, 1.208447639e-25,
    2.801149822e-05, 4.821800945e-12, 8.789757674e-19, 1.208447639e-25,
    2.801149822e-05, 4.821800945e-12, 8.789757674e-19, 1.208447639e-25,
    1.275271279e-05, 1.183823005e-12, 1.161414894e-20, 1.291319272e-27,
    5.12331826e-06, 1.183823005e-12, 1.161414894e-20, 1.291319272e-27,
    1.308621904e-06, 2.743283031e-13, 1.161414894e-20, 1.291319272e-27,
    1.308621904e-06, 2.743283031e-13, 1.161414894e-20, 1.291319272e-27,
    3.549478151e-07, 4.695462769e-14, 1.161414894e-20, 1.291319272e-27,
    3.549478151e-07, 4.695462769e-14, 1.161414894e-20, 1.291319272e-27,
    1.165292645e-07, 1.853292503e-14, 4.837885366e-21, 1.291319272e-27,
    1.165292645e-07, 1.853292503e-14, 4.837885366e-21, 1.291319272e-27,
    5.69246339e-08, 4.322073705e-15, 1.449754789e-21, 7.962890365e-29,
    2.712231151e-08, 4.322073705e-15, 1.449754789e-21, 7.962890365e-29,
    1.222115387e-08, 7.693612965e-16, 1.792054182e-22, 2.91418027e-29,
    4.77057327e-09, 7.693612965e-16, 1.792054182e-22, 2.91418027e-29,
    1.045283415e-09, 3.252721926e-16, 7.332632508e-23, 3.898253736e-30,
    1.045283415e-09, 3.252721926e-16, 7.332632508e-23, 3.898253736e-30,
    1.139611461e-10, 1.996093359e-17, 5.344349223e-25, 1.511644828e-31,
    1.139611461e-10, 1.996093359e-17, 5.344349223e-25, 1.511644828e-31,
    1.139611461e-10, 1.996093359e-17, 5.344349223e-25, 1.511644828e-31,
    1.139611461e-10, 1.996093359e-17, 5.344349223e-25, 1.511644828e-31,
    5.575349904e-11, 6.083145782e-18, 5.344349223e-25, 1.511644828e-31,
    2.664967552e-11, -8.557475018e-19, -8.595036458e-26, -2.139883875e-32,
    1.209775682e-11, 2.61369883e-18, 5.344349223e-25, 1.511644828e-31,
    4.821800945e-12, 8.789757674e-19, 1.208447639e-25, 3.253064536e-33,
    1.183823005e-12, 1.161414894e-20, 1.29131908e-27, 1.715766248e-34,
    1.183823005e-12, 1.161414894e-20, 1.29131908e-27, 1.715766248e-34,
    2.743283031e-13, 1.161414894e-20, 1.29131908e-27, 1.715766248e-34,
    0.0, 0.0, 0.0, 0.0,
];

pub struct SourceModule {
    rtab: Array, // [416]
    lin_w: Array, // [9]
    lin_b: Array, // [1]
    phase_kernel: MetalKernel,
    source_kernel: MetalKernel,
}

impl SourceModule {
    pub fn load(w: &Weights) -> Result<Self> {
        let lin_w = materialize(w.get("decoder.generator.m_source.l_linear.weight")?.reshape(&[HARMONICS as i32])?)?;
        let lin_b = materialize(w.get("decoder.generator.m_source.l_linear.bias")?)?;
        let opts = || MetalKernelOptions { header: SINE_HEADER.to_string(), ensure_row_contiguous: true, atomic_outputs: false };
        let phase_kernel = MetalKernel::new("kokoro_sine_phase_lo", &["f0", "rand_ini", "iparams", "fparams"], &["phase_lo"], PHASE_LO_SRC, opts())?;
        let source_kernel =
            MetalKernel::new("kokoro_harmonic_source", &["f0", "phase_lo", "noise", "lin_w", "lin_b", "rtab", "iparams", "fparams"], &["out"], SOURCE_SRC, opts())?;
        let rtab = materialize(Array::from_slice(&SLEEF_REMPITABSP, &[416]))?;
        Ok(Self { rtab, lin_w, lin_b, phase_kernel, source_kernel })
    }

    /// `f0`: `[1, D0]` (the F0 curve at 2x frame rate). Returns the harmonic source
    /// (`m_source(...)[0]`), reflect-padded by 10 samples per side: `[1, 300*D0 + 20]`.
    pub fn forward_padded(&self, f0: &Array, noise: &Noise) -> Result<Array> {
        ensure!(f0.ndim() == 2 && f0.shape()[0] == 1 && f0.shape()[1] >= 1, "source: f0 must be [1, D0], got {:?}", f0.shape());
        let d0 = f0.shape()[1] as usize;
        // The phase kernel's 2^-48 fixed-point cumsum of increments in [0, 1) stays below 2^15
        // (no i64 overflow) for fewer than 32768 low-rate samples (D = D0 here; ~410 s of audio).
        ensure!(d0 < 32768, "source: {d0} F0 frames exceed the fixed-point phase accumulator's range");
        let l = d0 * UPSAMPLE_SCALE;
        // output sizes, as torch computes them (Python floats)
        let d = (l as f64 * (1.0 / UPSAMPLE_SCALE as f64)).floor() as usize;
        ensure!(d >= 1 && l > 10, "f0 too short");
        ensure!((d as f64 * UPSAMPLE_SCALE as f64).floor() as usize == l, "unexpected interpolate length");
        let iparams = Array::from_slice(&[l as i32, d as i32, d0 as i32, 0], &[4]);
        let sc = UPSAMPLE_SCALE as f64;
        let fparams = Array::from_slice(&[(1.0 / sc) as f32, (1.0 / (1.0 / sc)) as f32, (1.0 / sc) as f32], &[3]);
        let (rand_ini, sine_noise) = match noise {
            Noise::Zero => (Array::zeros::<f32>(&[HARMONICS as i32])?, Array::zeros::<f32>(&[l as i32, HARMONICS as i32])?),
            Noise::Seeded(seed) => {
                let key = mlx_rs::random::key(*seed)?;
                let (k1, k2) = mlx_rs::random::split(&key, 2)?;
                let r = mlx_rs::random::uniform::<_, f32>(0.0f32, 1.0f32, &[HARMONICS as i32][..], &k1)?;
                let n = mlx_rs::random::normal::<f32>(&[l as i32, HARMONICS as i32][..], None, None, &k2)?;
                (r, n)
            }
            Noise::Provided { rand_ini, sine_noise, uv_noise: _ } => {
                ensure!(rand_ini.size() == HARMONICS, "rand_ini must have 9 elements");
                ensure!(rand_ini.dtype() == Dtype::Float32 && sine_noise.dtype() == Dtype::Float32, "provided noise must be f32");
                ensure!(sine_noise.size() == l * HARMONICS, "sine_noise must be [1, {l}, 9], got {:?}", sine_noise.shape());
                (rand_ini.reshape(&[HARMONICS as i32])?, sine_noise.reshape(&[l as i32, HARMONICS as i32])?)
            }
        };
        let f0 = f0.reshape(&[d0 as i32])?.as_dtype(Dtype::Float32)?;
        // SAFETY: phase kernel: 9 threads, each reads f0[< D0] and rand_ini[< 9] and writes
        // phase_lo[d*9 + h] for d < D, h < 9, exactly the output size.
        let phase_lo = unsafe {
            self.phase_kernel.apply(
                &[&f0, &rand_ini, &iparams, &fparams],
                &[MetalKernelOutput { shape: vec![d as i32, HARMONICS as i32], dtype: Dtype::Float32 }],
                (32, 1, 1),
                (32, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        }
        .pop()
        .context("phase kernel output")?;
        let n_out = (l + 20) as i32;
        ensure!(l % 4 == 0, "sample count must be a multiple of 4");
        let groups = (l / 4) as i32;
        // SAFETY: one thread per group of 4 samples (g < L/4, guarded); reads in-bounds indices
        // (i < L, i0/i1 < D, f0 index < D0, rtab index < 416 for |phase| < 2^90) and writes
        // out[i + 10] plus the reflect-padding copies; together they cover out[0 .. L + 20).
        let out = unsafe {
            self.source_kernel.apply(
                &[&f0, &phase_lo, &sine_noise, &self.lin_w, &self.lin_b, &self.rtab, &iparams, &fparams],
                &[MetalKernelOutput { shape: vec![1, n_out], dtype: Dtype::Float32 }],
                (groups, 1, 1),
                (256, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        }
        .pop()
        .context("source kernel output")?;
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------
// Generator
// ---------------------------------------------------------------------------------------------

pub struct Generator {
    pub source: SourceModule,
    pub stft: Stft,
    pub noise_convs: Vec<Conv1d>,
    /// fast path: `noise_convs` with input channels zero-padded 22 -> 32 (see `Conv1d::padded_in`)
    noise_convs32: Vec<Conv1d>,
    pub noise_res: Vec<AdaINResBlock1>,
    pub ups: Vec<ConvTranspose1d>,
    pub resblocks: Vec<AdaINResBlock1>,
    pub conv_post: Conv1d,
    /// `conv_post` with 32 output channels (zero-padded) for the fast path
    conv_post32: Conv1d,
    /// fused FFT-convolution kernels; `Some` when the fast path is enabled
    pub fft: Option<FftKernels>,
    /// fast path activation & weight dtype (`Float32` default; `Float16` halves generator DRAM traffic)
    fast_dtype: Dtype,
    ups_f16: Vec<Array>,
    /// fast path: build the source branch (harmonic source, STFT, both stages' noise convs and
    /// `noise_res`) on a second GPU stream (R3.7 experiment; off by default)
    side_stream: bool,
}

thread_local! {
    /// The side stream of `Generator::set_side_stream` (one per host thread: `Stream` is neither
    /// `Send` nor `Sync`, and a shared `Generator` must stay both).
    static SIDE_STREAM: mlx_rs::Stream = mlx_rs::Stream::new_with_device(&mlx_rs::Device::gpu());
}

/// Run `f` with the side stream as the default stream when `on`.
fn on_side<T>(on: bool, f: impl FnOnce() -> T) -> T {
    if on {
        SIDE_STREAM.with(|st| mlx_rs::with_stream(st, f))
    } else {
        f()
    }
}

const RESBLOCK_KERNELS: [i32; 3] = [3, 7, 11];
/// Stage-0 FFT convs use the compact weight layout up to this many tiles (~8000 samples, i.e.
/// utterances up to ~10 s); measured break-even with the real-block layout (`examples/probe_r3.rs`).
pub const COMPACT_MAX_TILES: i32 = 128;
/// Round 4b: shorter tiles for short signals, `(stage, k, n_small, max samples at that stage)`.
/// Measured with `examples/probe_r4b.rs` (complete conv: prologue, mixing, epilogue): stage 0
/// k = 7 on 16-point tiles -6 to -31 % up to T = 1000 (F = 50 frames), a tie at 1260, +3 % at
/// 1500; stage 0 k = 11 on 32-point tiles -4 to -13 % up to 1000, a tie at 1260, +22 % at 1500;
/// stage 1 k = 11 on 64- instead of 128-point tiles -7 to -22 % up to T = 10801 (F = 90), a tie
/// at 12001. Stage 1 k = 7 (already n = 64) gained nothing from 16 / 32.
pub const SHORT_TILES: [(usize, i32, i32, i32); 3] = [(0, 7, 16, 1260), (0, 11, 32, 1260), (1, 11, 64, 10801)];
/// Round 4b: the k = 3 resblocks run Winograd F(6, 3); stage 0 keeps F(4, 3) up to this many
/// samples (`examples/probe_r4b.rs --wino`, complete conv: F(6, 3) -7 to -10 % from T = 3720 at
/// stage 0 and at every stage-1 length, a tie at stage-0 T = 1000-2000, +10 % at T = 500).
pub const WINO6_STAGE0_F43_MAX_T: i32 = 1000;
const UPSAMPLE_RATES: [i32; 2] = [10, 6];
const UPSAMPLE_KERNELS: [i32; 2] = [20, 12];

impl Generator {
    pub fn load(w: &Weights) -> Result<Self> {
        let p = "decoder.generator";
        let mut g = Self {
            source: SourceModule::load(w)?,
            stft: Stft::new()?,
            noise_convs: vec![],
            noise_convs32: vec![],
            noise_res: vec![],
            ups: vec![],
            resblocks: vec![],
            conv_post: Conv1d::load_wn(w, &format!("{p}.conv_post"), 1, 3, 1)?,
            conv_post32: Conv1d::load_wn(w, &format!("{p}.conv_post"), 1, 3, 1)?.padded_out(16)?,
            fft: None,
            fast_dtype: Dtype::Float32,
            ups_f16: vec![],
            side_stream: false,
        };
        for i in 0..2 {
            let (u, k) = (UPSAMPLE_RATES[i], UPSAMPLE_KERNELS[i]);
            g.ups.push(ConvTranspose1d::load_wn(w, &format!("{p}.ups.{i}"), u, (k - u) / 2)?);
            for (j, rk) in RESBLOCK_KERNELS.iter().enumerate() {
                g.resblocks.push(AdaINResBlock1::load(w, &format!("{p}.resblocks.{}", i * 3 + j), *rk, [1, 3, 5])?);
            }
            if i + 1 < UPSAMPLE_RATES.len() {
                let stride_f0: i32 = UPSAMPLE_RATES[i + 1..].iter().product();
                g.noise_convs.push(Conv1d::load(w, &format!("{p}.noise_convs.{i}"), stride_f0, (stride_f0 + 1) / 2)?);
                g.noise_res.push(AdaINResBlock1::load(w, &format!("{p}.noise_res.{i}"), 7, [1, 3, 5])?);
            } else {
                g.noise_convs.push(Conv1d::load(w, &format!("{p}.noise_convs.{i}"), 1, 0)?);
                g.noise_res.push(AdaINResBlock1::load(w, &format!("{p}.noise_res.{i}"), 11, [1, 3, 5])?);
            }
        }
        g.noise_convs32 = g.noise_convs.iter().map(|c| c.padded_in(32)).collect::<Result<_>>()?;
        Ok(g)
    }

    /// Switch the resblocks to the fused FFT-convolution path (tile length `n`; frequency-domain
    /// operands in `dtype`: f32 = the default, f16 / bf16 = opt-in reduced precision).
    ///
    /// With `n = 64`, the last stage's two k = 11 resblocks (C = 128, the longest signals:
    /// `resblocks[5]` and `noise_res[1]`) use 128-point tiles: 118 instead of 54 outputs per
    /// tile at dilation 1, about 8 % fewer GEMM flops and spectrum bytes per sample
    /// (`docs/perf/ACOUSTIC_LOG.md`, round 2).
    ///
    /// Both stages' k = 3 resblocks use Winograd F(4, 3) instead (R3.2: -10 % on a 1.25 s
    /// utterance, -1 to -3 % on long ones, audio within ~2e-6 of the FFT path).
    ///
    /// Stage 0's FFT convs (C = 256) switch to compact complex weights for signals of at most
    /// `COMPACT_MAX_TILES` tiles (R3.3: their GEMMs are bound by streaming the weights there).
    ///
    /// Round 4b (with n = 64): the k = 3 resblocks run Winograd F(6, 3) (F(4, 3) for short
    /// stage-0 signals, `WINO6_STAGE0_F43_MAX_T`), and short signals use shorter FFT tiles
    /// (`SHORT_TILES`). Both are pure functions of the signal length; audio within ~3e-6 of the
    /// round-4 path.
    pub fn enable_fft(&mut self, n: i32, dtype: Dtype) -> Result<()> {
        self.enable_fast(n, if n == 64 { 128 } else { n }, dtype, [true; 2])
    }

    /// `enable_fft` with an explicit tile length `n_long` for the last stage's k = 11 resblocks,
    /// FFT convolutions everywhere (no Winograd).
    pub fn enable_fft_with(&mut self, n: i32, n_long: i32, dtype: Dtype) -> Result<()> {
        self.enable_fast(n, n_long, dtype, [false; 2])
    }

    /// `enable_fft_with`, and `wino[i]`: stage `i`'s k = 3 resblock on Winograd F(4, 3) instead of
    /// FFT convolutions. With `n = 64`, stage 0's FFT convs use the compact weight layout up to
    /// `COMPACT_MAX_TILES` tiles (`set_compact_stage0` changes or disables it).
    pub fn enable_fast(&mut self, n: i32, n_long: i32, dtype: Dtype, wino: [bool; 2]) -> Result<()> {
        let last = 3 * (UPSAMPLE_RATES.len() - 1) + 2;
        for (i, rb) in self.resblocks.iter_mut().enumerate() {
            rb.enable_fast(if i == last { n_long } else { n }, dtype, wino[i / 3])?;
        }
        let nn = self.noise_res.len();
        for (i, rb) in self.noise_res.iter_mut().enumerate() {
            rb.enable_fft(if i == nn - 1 { n_long } else { n }, dtype)?;
        }
        if n == 64 {
            self.set_compact_stage0(COMPACT_MAX_TILES)?;
            if n_long == 128 {
                self.set_short_tiles(true)?;
                self.set_wino6(true)?;
            }
        }
        self.fft = Some(FftKernels::new()?);
        self.fast_dtype = if dtype == Dtype::Float16 { Dtype::Float16 } else { Dtype::Float32 };
        if dtype == Dtype::Float16 {
            self.ups_f16 = self.ups.iter().map(|u| materialize(u.w.as_dtype(Dtype::Float16)?)).collect::<Result<_>>()?;
        } else {
            self.ups_f16.clear();
        }
        Ok(())
    }

    /// Round 4b: the k = 3 resblocks on Winograd F(6, 3) (`WINO6_STAGE0_F43_MAX_T`; on by default
    /// with `enable_fft(64)`), or back to F(4, 3).
    pub fn set_wino6(&mut self, on: bool) -> Result<()> {
        let per_stage = self.resblocks.len() / self.ups.len();
        for (i, rb) in self.resblocks.iter_mut().enumerate() {
            rb.set_wino6(on, if i / per_stage == 0 { WINO6_STAGE0_F43_MAX_T } else { 0 })?;
        }
        Ok(())
    }

    /// Round 4b: shorter-tile variants for short signals (`SHORT_TILES`; on by default with
    /// `enable_fft(64)`). The weights are views of the existing ones (no extra memory). The choice
    /// is a pure function of the signal length.
    pub fn set_short_tiles(&mut self, on: bool) -> Result<()> {
        let per_stage = self.resblocks.len() / self.ups.len();
        for (i, rb) in self.resblocks.iter_mut().enumerate() {
            rb.clear_short_tiles();
            if on {
                for &(st, k, ns, max_t) in SHORT_TILES.iter() {
                    if st == i / per_stage {
                        rb.add_short_tiles(k, ns, max_t)?;
                    }
                }
            }
        }
        for (i, rb) in self.noise_res.iter_mut().enumerate() {
            rb.clear_short_tiles();
            if on {
                for &(st, k, ns, max_t) in SHORT_TILES.iter() {
                    if st == i {
                        rb.add_short_tiles(k, ns, max_t)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Stage 0 (C = 256) FFT convs: compact complex weights when the signal has at most
    /// `max_tiles` tiles (0 = never). R3.3.
    pub fn set_compact_stage0(&mut self, max_tiles: i32) -> Result<()> {
        for rb in self.resblocks[..3].iter_mut().chain(self.noise_res[..1].iter_mut()) {
            rb.set_compact(max_tiles)?;
        }
        Ok(())
    }

    /// Fast path: build the source branch on a second GPU stream so that it can overlap the
    /// decoder front end and stage 0 (R3.7 experiment, `docs/perf/ACOUSTIC_LOG.md`; off by
    /// default). Ignored while tracing.
    /// Whether the fast path is configured for `Float16` operands.
    pub fn is_fast_f16(&self) -> bool {
        self.fast_dtype == Dtype::Float16
    }

    pub fn set_side_stream(&mut self, on: bool) {
        self.side_stream = on;
    }

    /// Back to the reference path: drops the kernels and every resblock's frequency-domain weights.
    pub fn disable_fft(&mut self) {
        self.fft = None;
        self.fast_dtype = Dtype::Float32;
        self.ups_f16.clear();
        for rb in self.resblocks.iter_mut().chain(self.noise_res.iter_mut()) {
            rb.fft = None;
        }
    }

    /// Harmonic source and its STFT: returns `har` `[1, frames, 22]` (11 magnitudes, 11 phases).
    pub fn harmonic_spec(&self, f0: &Array, noise: &Noise, trace: &mut Trace) -> Result<Array> {
        self.harmonic_spec_cols(f0, noise, 22, trace)
    }

    fn harmonic_spec_cols(&self, f0: &Array, noise: &Noise, out_c: i32, trace: &mut Trace) -> Result<Array> {
        let padded = self.source.forward_padded(f0, noise)?;
        if trace.enabled() {
            let l = padded.shape()[1] - 20;
            trace.stage("har_source", &padded.index((.., 10..10 + l)), Layout::Same)?;
        }
        let har = self.stft.transform_padded_cols(&padded, out_c)?;
        if trace.sync {
            trace.stage("har_stft", &har, Layout::Same)?;
        }
        if trace.record {
            trace.entries.push(("har_spec".into(), har.index((.., .., 0..11)).transpose_axes(&[0, 2, 1])?));
            trace.entries.push(("har_phase".into(), har.index((.., .., 11..22)).transpose_axes(&[0, 2, 1])?));
        }
        Ok(har)
    }

    /// Stage `i`: `LeakyReLU(0.1)` then `ups[i]` (and `ReflectionPad1d((1, 0))` after the last).
    pub fn upsample(&self, i: usize, x: &Array) -> Result<Array> {
        let x = self.ups[i].forward(&leaky_relu(x, 0.1)?)?;
        if i == self.ups.len() - 1 {
            Ok(ops::concatenate(&[x.index((.., 1..2, ..)), x], 1)?)
        } else {
            Ok(x)
        }
    }

    /// Stage `i` noise branch: `noise_res[i](noise_convs[i](har), s)`.
    pub fn noise_branch(&self, i: usize, har: &Array, s: &Array, trace: &mut Trace) -> Result<Array> {
        let xs = self.noise_convs[i].forward(har)?;
        trace.stage(&format!("gen{i}_noise_conv"), &xs, Layout::Ncl)?;
        self.noise_res_forward(i, &xs, s)
    }

    /// `noise_res[i](x, s)` on whichever path is enabled.
    pub fn noise_res_forward(&self, i: usize, x: &Array, s: &Array) -> Result<Array> {
        match &self.fft {
            Some(k) => {
                let x = if x.dtype() == self.fast_dtype { x.clone() } else { x.as_dtype(self.fast_dtype)? };
                self.noise_res[i].forward_fft_out(k, &x, s, None, None, None)
            }
            None => self.noise_res[i].forward(x, s),
        }
    }

    /// Stage `i` multi-receptive-field fusion: mean of the three resblocks applied to `x`.
    pub fn mrf(&self, i: usize, x: &Array, s: &Array) -> Result<Array> {
        if let Some(k) = &self.fft {
            let x = if x.dtype() == self.fast_dtype { x.clone() } else { x.as_dtype(self.fast_dtype)? };
            return self.mrf_fast(k, i, &x, s, None, k.partials_act(&x)?, 0);
        }
        let mut acc: Option<Array> = None;
        for j in 0..3 {
            let r = self.resblocks[i * 3 + j].forward(x, s)?;
            acc = Some(match acc {
                None => r,
                Some(a) => a.add(&r)?,
            });
        }
        Ok(acc.unwrap().divide(scalar(3.0))?)
    }

    /// Fast-path MRF: `part` = per-tile statistics of `x`; the average (and, if `lks > 0`, the
    /// consumer's LeakyReLU with slope `lks / 1000`) happens in the last resblock's last kernel.
    fn mrf_fast(&self, k: &FftKernels, i: usize, x: &Array, s: &Array, proj: Option<&Array>, part: Array, lks: i32) -> Result<Array> {
        let r0 = self.resblocks[i * 3].forward_fft_out(k, x, s, proj, Some(part.clone()), None)?;
        let r1 = self.resblocks[i * 3 + 1].forward_fft_out(k, x, s, proj, Some(part.clone()), None)?;
        self.resblocks[i * 3 + 2].forward_fft_out(k, x, s, proj, Some(part), Some((&r0, &r1, lks)))
    }

    /// Fast path of one stage. `x` is the previous output, already LeakyReLU'd (slope 0.1) when
    /// `activated`. Returns the MRF output and whether it carries the next LeakyReLU.
    /// `har32`: the harmonic spectrum zero-padded to 32 channels.
    #[allow(clippy::too_many_arguments)]
    fn stage_fast(&self, k: &FftKernels, i: usize, x: &Array, activated: bool, xs: &Array, s: &Array, proj: Option<&Array>, trace: &mut Trace) -> Result<(Array, bool)> {
        let up = &self.ups[i];
        let xa = if activated { x.clone() } else { leaky_relu(x, 0.1)? };
        let ym = if self.fast_dtype == Dtype::Float16 {
            let xa16 = if xa.dtype() == Dtype::Float16 { xa } else { xa.as_dtype(Dtype::Float16)? };
            ops::matmul(&xa16, &self.ups_f16[i])?
        } else {
            ops::matmul(&xa, &up.w)?
        };
        let last = i == self.ups.len() - 1;
        let (xu, part) = k.ups_epilogue_dtype(&ym, &up.b, xs, up.k / up.stride, up.stride, up.padding, last, self.fast_dtype)?;
        if trace.record {
            // the upsampled signal before `+ xs` is not materialised on this path
            let xf32 = if x.dtype() == Dtype::Float32 { x.clone() } else { x.as_dtype(Dtype::Float32)? };
            trace.stage(&format!("gen{i}_ups"), &self.upsample(i, &xf32)?, Layout::Ncl)?;
        } else {
            trace.stage(&format!("gen{i}_ups"), &xu, Layout::Ncl)?;
        }
        // fuse the consumer's LeakyReLU (0.1 before ups[1], 0.01 before conv_post) unless the
        // pre-activation output has to be recorded
        let lks = if trace.record { 0 } else if last { 10 } else { 100 };
        let y = self.mrf_fast(k, i, &xu, s, proj, part, lks)?;
        trace.stage(&format!("gen{i}"), &y, Layout::Ncl)?;
        Ok((y, lks > 0))
    }

    // ---- pieces of the hybrid decoder (`Decoder::forward_hybrid`, round 4c): the fast path's
    // stage split at its join with the noise branch, so that the branch can come from elsewhere.

    /// Fast path, stage `i` up to the join: `LeakyReLU(0.1)` (unless `activated`) and the
    /// transposed conv's tap GEMM (`ups_epilogue`'s input).
    pub fn hybrid_taps(&self, i: usize, x: &Array, activated: bool) -> Result<Array> {
        let xa = if activated { x.clone() } else { leaky_relu(x, 0.1)? };
        if self.fast_dtype == Dtype::Float16 {
            let xa16 = if xa.dtype() == Dtype::Float16 { xa } else { xa.as_dtype(Dtype::Float16)? };
            Ok(ops::matmul(&xa16, &self.ups_f16[i])?)
        } else {
            Ok(ops::matmul(&xa, &self.ups[i].w)?)
        }
    }

    /// Fast path, stage `i` upsampling epilogue only: `(xu, part)` before the MRF.
    pub fn hybrid_ups_epilogue(&self, k: &FftKernels, i: usize, ym: &Array, xs: &Array) -> Result<(Array, Array)> {
        let up = &self.ups[i];
        let last = i == self.ups.len() - 1;
        k.ups_epilogue_dtype(ym, &up.b, xs, up.k / up.stride, up.stride, up.padding, last, self.fast_dtype)
    }

    /// Fast path, stage `i` MRF with sibling branch `cpu_branch` (0 = k=3, 1 = k=7) offloaded to
    /// the CPU: builds the other full GPU branch (`r_other`) and branch 2 (`k=11`) up to its
    /// final inverse transform (`PendingInv`), so both can run asynchronously on the GPU while
    /// the CPU computes `cpu_branch`.
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_mrf_start(&self, k: &FftKernels, i: usize, cpu_branch: usize, xu: &Array, part: Array, s: &Array, proj: Option<&Array>) -> Result<(Array, PendingInv)> {
        ensure!(cpu_branch < 2, "hybrid_mrf_start: cpu_branch must be 0 or 1, got {cpu_branch}");
        let gpu_other = 1 - cpu_branch;
        let r_other = self.resblocks[i * 3 + gpu_other].forward_fft_out(k, xu, s, proj, Some(part.clone()), None)?;
        let pending_r2 = self.resblocks[i * 3 + 2].forward_fft_pre_last(k, xu, s, proj, Some(part))?;
        Ok((r_other, pending_r2))
    }

    /// Finish a split stage-`i` MRF (`hybrid_mrf_start`), preserving the exact upstream addition
    /// order `((r0 + r1) + r2) / 3` + consumer LeakyReLU (`lks`).
    #[allow(clippy::too_many_arguments)]
    pub fn hybrid_mrf_finish(&self, k: &FftKernels, i: usize, cpu_branch: usize, r_cpu: &Array, r_other: &Array, pending_r2: PendingInv) -> Result<Array> {
        let last = i == self.ups.len() - 1;
        let lks = if last { 10 } else { 100 };
        let r_cpu_cast = if r_cpu.dtype() == self.fast_dtype { r_cpu.clone() } else { r_cpu.as_dtype(self.fast_dtype)? };
        let (r0, r1) = if cpu_branch == 0 { (&r_cpu_cast, r_other) } else { (r_other, &r_cpu_cast) };
        self.resblocks[i * 3 + 2].finish_fft_avg(k, pending_r2, Some((r0, r1, lks)))
    }

    /// Fast path, stage `i` from the join: the upsampling epilogue with the noise branch `xs`
    /// (`[1, t_i, C_i]`), then the MRF with the consumer's LeakyReLU fused (as `stage_fast`
    /// without tracing). Returns the activated stage output.
    pub fn hybrid_join(&self, k: &FftKernels, i: usize, ym: &Array, xs: &Array, s: &Array, proj: Option<&Array>) -> Result<Array> {
        let up = &self.ups[i];
        let last = i == self.ups.len() - 1;
        let (xu, part) = k.ups_epilogue_dtype(ym, &up.b, xs, up.k / up.stride, up.stride, up.padding, last, self.fast_dtype)?;
        self.mrf_fast(k, i, &xu, s, proj, part, if last { 10 } else { 100 })
    }

    /// Fast path: stage `i`'s noise branch on the GPU from the harmonic spectrum `har`.
    pub fn hybrid_noise_gpu(&self, k: &FftKernels, i: usize, har: &Array, s: &Array, proj: Option<&Array>) -> Result<Array> {
        let har32 = ops::pad(har, &[(0, 0), (0, 0), (0, 10)], None, None)?;
        let xs = self.noise_convs32[i].forward(&har32)?;
        let xs = if self.fast_dtype == Dtype::Float16 { xs.as_dtype(Dtype::Float16)? } else { xs };
        self.noise_res[i].forward_fft_out(k, &xs, s, proj, None, None)
    }

    /// Fast path: conv_post + iSTFT on the activated last-stage output.
    pub fn hybrid_post(&self, x: &Array) -> Result<Array> {
        self.post_act(x, &mut Trace::off())
    }

    /// One upsampling stage `i`: `mrf(upsample(x) + noise_branch(har))`.
    pub fn stage(&self, i: usize, x: &Array, har: &Array, s: &Array, trace: &mut Trace) -> Result<Array> {
        let xs = self.noise_branch(i, har, s, trace)?;
        trace.stage(&format!("gen{i}_x_source"), &xs, Layout::Ncl)?;
        let x = self.upsample(i, x)?;
        trace.stage(&format!("gen{i}_ups"), &x, Layout::Ncl)?;
        let x = self.mrf(i, &x.add(&xs)?, s)?;
        trace.stage(&format!("gen{i}"), &x, Layout::Ncl)?;
        Ok(x)
    }

    /// conv_post -> (exp magnitude, sin phase) -> iSTFT. `x`: `[1, T, 128]`. Returns `[1, samples]`.
    pub fn post(&self, x: &Array, trace: &mut Trace) -> Result<Array> {
        self.post_act(&leaky_relu(x, 0.01)?, trace)
    }

    /// `post` with its LeakyReLU already applied.
    fn post_act(&self, x: &Array, trace: &mut Trace) -> Result<Array> {
        if self.fft.is_some() && !trace.record {
            let x32 = if x.dtype() == Dtype::Float32 { x.clone() } else { x.as_dtype(Dtype::Float32)? };
            let x = self.conv_post32.forward(&x32)?;
            trace.stage("conv_post", &x, Layout::Ncl)?;
            let audio = self.stft.inverse_from_logits(&x)?;
            trace.stage("audio", &audio, Layout::Same)?;
            return Ok(audio);
        }
        let x = if self.fft.is_some() {
            let x32 = if x.dtype() == Dtype::Float32 { x.clone() } else { x.as_dtype(Dtype::Float32)? };
            self.conv_post32.forward(&x32)?.index((.., .., 0..22))
        } else {
            self.conv_post.forward(x)?
        };
        trace.stage("conv_post", &x, Layout::Ncl)?;
        let spec = x.index((.., .., 0..11)).exp()?;
        let phase = x.index((.., .., 11..)).sin()?;
        if trace.record {
            trace.stage("spec", &spec, Layout::Ncl)?;
            trace.stage("phase", &phase, Layout::Ncl)?;
        }
        let audio = self.stft.inverse(&spec, &phase)?;
        trace.stage("audio", &audio, Layout::Same)?;
        Ok(audio)
    }

    /// `x`: `[1, 2F, 512]` (NLC), `s`: `[1, 128]`, `f0`: `[1, 2F]`. Returns audio `[1, 600 F]`.
    pub fn forward(&self, x: &Array, s: &Array, f0: &Array, noise: &Noise, trace: &mut Trace) -> Result<Array> {
        self.forward_bank(x, s, None, f0, noise, trace)
    }

    /// The generator's AdaIN layers (resblocks, then noise resblocks), for `StyleBank::build`.
    pub fn adains_mut(&mut self) -> Vec<&mut AdaIN1d> {
        self.resblocks.iter_mut().chain(self.noise_res.iter_mut()).flat_map(|r| r.adains_mut()).collect()
    }

    /// `forward` with the AdaIN styles from a `StyleBank` projection of `s` when `proj` is given
    /// (fast path only; the reference path always computes `fc(s)` per layer).
    pub fn forward_bank(&self, x: &Array, s: &Array, proj: Option<&Array>, f0: &Array, noise: &Noise, trace: &mut Trace) -> Result<Array> {
        if x.shape()[1] != f0.shape()[1] {
            bail!("generator: x has {} frames but f0 has {}", x.shape()[1], f0.shape()[1]);
        }
        let mut x = x.clone();
        if let Some(k) = &self.fft {
            // The source branch of both stages depends only on f0, the noise and the style.
            let side = self.side_stream && !trace.enabled();
            let xs = on_side(side, || -> Result<Vec<Array>> {
                // Emit 32 channels directly from STFT (22..32 zero-padded) so MLX's implicit-GEMM
                // noise conv gets a multiple-of-16 channel count without an extra `ops::pad` copy.
                let har32 = self.harmonic_spec_cols(f0, noise, 32, trace)?;
                let mut out = Vec::with_capacity(self.ups.len());
                for i in 0..self.ups.len() {
                    let xs = self.noise_convs32[i].forward(&har32)?;
                    let xs = if self.fast_dtype == Dtype::Float16 { xs.as_dtype(Dtype::Float16)? } else { xs };
                    trace.stage(&format!("gen{i}_noise_conv"), &xs, Layout::Ncl)?;
                    let xs = self.noise_res[i].forward_fft_out(k, &xs, s, proj, None, None)?;
                    trace.stage(&format!("gen{i}_x_source"), &xs, Layout::Ncl)?;
                    out.push(xs);
                }
                Ok(out)
            })?;
            let mut act = false;
            for (i, xs) in xs.iter().enumerate() {
                (x, act) = self.stage_fast(k, i, &x, act, xs, s, proj, trace)?;
            }
            return if act { self.post_act(&x, trace) } else { self.post(&x, trace) };
        }
        let har = self.harmonic_spec(f0, noise, trace)?;
        for i in 0..self.ups.len() {
            x = self.stage(i, &x, &har, s, trace)?;
        }
        self.post(&x, trace)
    }
}

// ---------------------------------------------------------------------------------------------
// Array visitors (docs/THREADING.md)
// ---------------------------------------------------------------------------------------------

impl Conv1d {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        f(&self.w);
        if let Some(b) = &self.b {
            f(b);
        }
    }
}

impl ConvTranspose1d {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        f(&self.w);
        f(&self.b);
    }
}

impl AdaIN1d {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        f(&self.fc.w_t);
        f(&self.fc.b);
    }
}

impl StyleBank {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        f(&self.w);
        f(&self.b);
    }
}

impl AdainResBlk1d {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        self.norm1.for_each_array(f);
        self.norm2.for_each_array(f);
        self.conv1.for_each_array(f);
        self.conv2.for_each_array(f);
        if let Some(c) = &self.conv1x1 {
            c.for_each_array(f);
        }
        if let Some(p) = &self.pool {
            for a in [&p.w0, &p.w1, &p.w2, &p.b] {
                f(a);
            }
        }
        if let Some(a) = &self.sc_wt {
            f(a);
        }
        if let Some(a) = &self.sc_wt_f16 {
            f(a);
        }
        for a in [&self.conv1_wp, &self.wino1, &self.wino2, &self.wino1_f16, &self.wino2_f16] {
            f(a);
        }
    }
}

impl AdaINResBlock1 {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        for c in self.convs1.iter().chain(self.convs2.iter()) {
            c.for_each_array(f);
        }
        for a in self.adain1.iter().chain(self.adain2.iter()) {
            a.for_each_array(f);
        }
        for (a, b) in self.alpha1.iter().chain(self.alpha2.iter()) {
            f(a);
            f(b);
        }
        for (a, b) in self.fft.iter().flatten() {
            a.for_each_array(f);
            b.for_each_array(f);
        }
    }
}

impl SourceModule {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        for a in [&self.rtab, &self.lin_w, &self.lin_b] {
            f(a);
        }
    }
}

impl Generator {
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        self.source.for_each_array(f);
        self.stft.for_each_array(f);
        for c in self.noise_convs.iter().chain(self.noise_convs32.iter()) {
            c.for_each_array(f);
        }
        for r in self.noise_res.iter().chain(self.resblocks.iter()) {
            r.for_each_array(f);
        }
        for u in &self.ups {
            u.for_each_array(f);
        }
        for u in &self.ups_f16 {
            f(u);
        }
        self.conv_post.for_each_array(f);
        self.conv_post32.for_each_array(f);
        if let Some(k) = &self.fft {
            k.for_each_array(f);
        }
    }
}
