//! Prosody predictor, F0/N branch (upstream `ProsodyPredictor.F0Ntrain`): the shared
//! bidirectional LSTM, then two stacks of `AdainResBlk1d` (the middle block upsamples 2x) and a
//! 1x1 projection each.

use crate::adain::AdainKernels;
use crate::istftnet::{AdainResBlk1d, Conv1d, Layout, StyleBank, Trace};
use crate::weights::Weights;
use anyhow::{ensure, Context, Result};
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput};
use mlx_rs::{ops, Array, Dtype};

const HIDDEN: i32 = 256;
const GATES: i32 = 4 * HIDDEN;

/// The recurrence of a 1-layer bidirectional LSTM (PyTorch gate order i, f, g, o). One
/// threadgroup per direction, one thread per gate row; `h` lives in threadgroup memory.
/// Inputs: `xp` `[2, T, 1024]` = x W_ih^T + b_ih (natural time order for both directions),
/// `whh_t` `[2, 256, 1024]` (W_hh transposed, so loads are coalesced), `bhh` `[2, 1024]`.
/// Output: `out` `[T, 512]` (forward hidden in 0..256, reverse in 256..512).
const LSTM_SRC: &str = r#"
    uint dir = threadgroup_position_in_grid.y;
    uint r = thread_position_in_threadgroup.x;
    int T = xp_shape[1];
    threadgroup float hs[256];
    threadgroup float gs[1024];
    float c = 0.0f;
    if (r < 256) { hs[r] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float* w = whh_t + dir * 256 * 1024 + r;
    const float b = bhh[dir * 1024 + r];
    for (int step = 0; step < T; ++step) {
        int t = dir == 0 ? step : T - 1 - step;
        float acc = 0.0f;
        for (int k = 0; k < 256; ++k) {
            acc = metal::fma(w[k * 1024], hs[k], acc);
        }
        gs[r] = xp[(dir * T + t) * 1024 + r] + (acc + b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (r < 256) {
            float ig = 1.0f / (1.0f + metal::precise::exp(-gs[r]));
            float fg = 1.0f / (1.0f + metal::precise::exp(-gs[256 + r]));
            float gg = metal::precise::tanh(gs[512 + r]);
            float og = 1.0f / (1.0f + metal::precise::exp(-gs[768 + r]));
            c = fg * c + ig * gg;
            float h = og * metal::precise::tanh(c);
            hs[r] = h;
            out[t * 512 + dir * 256 + r] = h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"#;

/// Bidirectional single-layer LSTM with hidden size 256 (`predictor.shared`).
pub struct BiLstm {
    /// `[in, 2*1024]`: forward then reverse W_ih^T
    wih_t: Array,
    /// `[2*1024]`
    bih: Array,
    /// `[2, 256, 1024]`
    whh_t: Array,
    /// `[2, 1024]`
    bhh: Array,
    kernel: MetalKernel,
}

impl BiLstm {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let g = |n: &str| w.get(&format!("{prefix}.{n}"));
        let wih_t = ops::concatenate(&[g("weight_ih_l0")?, g("weight_ih_l0_reverse")?], 0)?.transpose_axes(&[1, 0])?;
        let bih = ops::concatenate(&[g("bias_ih_l0")?, g("bias_ih_l0_reverse")?], 0)?;
        let whh_t = ops::stack(&[g("weight_hh_l0")?.transpose_axes(&[1, 0])?, g("weight_hh_l0_reverse")?.transpose_axes(&[1, 0])?], 0)?;
        let bhh = ops::stack(&[g("bias_hh_l0")?, g("bias_hh_l0_reverse")?], 0)?;
        ensure!(whh_t.shape() == [2, HIDDEN, GATES], "unexpected LSTM shape {:?}", whh_t.shape());
        let kernel = MetalKernel::new(
            "kokoro_bilstm256",
            &["xp", "whh_t", "bhh"],
            &["out"],
            LSTM_SRC,
            MetalKernelOptions { header: String::new(), ensure_row_contiguous: true, atomic_outputs: false },
        )?;
        let m = |a: Array| -> Result<Array> {
            let a = a.contiguous()?;
            a.eval()?;
            Ok(a)
        };
        Ok(Self { wih_t: m(wih_t)?, bih: m(bih)?, whh_t: m(whh_t)?, bhh: m(bhh)?, kernel })
    }

    /// `x`: `[1, T, in]` -> `[1, T, 512]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        let din = self.wih_t.shape()[0];
        ensure!(x.ndim() == 3 && x.shape()[0] == 1 && x.shape()[1] >= 1 && x.shape()[2] == din && x.dtype() == Dtype::Float32, "BiLstm: input must be [1, T >= 1, {din}] f32, got {:?} {:?}", x.shape(), x.dtype());
        let t = x.shape()[1];
        let xp = ops::matmul(x, &self.wih_t)?.add(&self.bih)?; // [1, T, 2048]
        let xp = xp.reshape(&[t, 2, GATES])?.transpose_axes(&[1, 0, 2])?; // [2, T, 1024]
        // SAFETY: xp is built here as [2, T, 1024] from the checked [1, T, in] input; whh_t / bhh
        // shapes are checked at load. Two threadgroups of 1024 threads; thread r of direction d reads
        // whh_t[d, k, r], bhh[d, r], xp[d, t, r] (all in bounds for T = xp.shape[1]) and threads
        // r < 256 write out[t, d*256 + r]; every out element is written exactly once.
        let out = unsafe {
            self.kernel.apply(
                &[&xp, &self.whh_t, &self.bhh],
                &[MetalKernelOutput { shape: vec![t, 2 * HIDDEN], dtype: Dtype::Float32 }],
                (GATES, 2, 1),
                (GATES, 1, 1),
                MetalKernelApplyOptions::default(),
            )?
        }
        .pop()
        .context("lstm kernel output")?;
        Ok(out.reshape(&[1, t, 2 * HIDDEN])?)
    }
}

pub struct F0NPredictor {
    pub shared: BiLstm,
    pub f0: Vec<AdainResBlk1d>,
    pub n: Vec<AdainResBlk1d>,
    pub f0_proj: Conv1d,
    pub n_proj: Conv1d,
    /// fused AdainResBlk1d kernels (`Some` = fast path)
    pub adain: Option<AdainKernels>,
    /// opt-in: the 12 AdaIN style projections in one matmul (fast path only)
    bank: Option<StyleBank>,
}

impl F0NPredictor {
    /// The default (fast) configuration: fused `AdainResBlk1d` kernels.
    pub fn new(w: &Weights) -> Result<Self> {
        let mut p = Self::new_reference(w)?;
        p.set_fast(true)?;
        Ok(p)
    }

    /// Fast path on/off (off = the reference transcription on MLX ops).
    pub fn set_fast(&mut self, on: bool) -> Result<()> {
        self.adain = if on { Some(AdainKernels::new()?) } else { None };
        if !on {
            self.bank = None;
        }
        Ok(())
    }

    /// Opt-in: one matmul for the 12 AdaIN style projections (`true`), or one matmul + add per
    /// layer (`false`, the default; see `Decoder::set_style_bank`).
    pub fn set_style_bank(&mut self, on: bool) -> Result<()> {
        self.bank = None;
        if on {
            let layers = self.f0.iter_mut().chain(self.n.iter_mut()).flat_map(|b| b.adains_mut()).collect();
            self.bank = Some(StyleBank::build(layers)?);
        }
        Ok(())
    }

    pub fn new_reference(w: &Weights) -> Result<Self> {
        let mut f0 = vec![];
        let mut n = vec![];
        for i in 0..3 {
            f0.push(AdainResBlk1d::load(w, &format!("predictor.F0.{i}"), i == 1)?);
            n.push(AdainResBlk1d::load(w, &format!("predictor.N.{i}"), i == 1)?);
        }
        Ok(Self {
            shared: BiLstm::load(w, "predictor.shared")?,
            f0,
            n,
            f0_proj: Conv1d::load(w, "predictor.F0_proj", 1, 0)?,
            n_proj: Conv1d::load(w, "predictor.N_proj", 1, 0)?,
            adain: None,
            bank: None,
        })
    }

    /// Every stored array (`docs/THREADING.md`).
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        for a in [&self.shared.wih_t, &self.shared.bih, &self.shared.whh_t, &self.shared.bhh] {
            f(a);
        }
        for b in self.f0.iter().chain(self.n.iter()) {
            b.for_each_array(f);
        }
        self.f0_proj.for_each_array(f);
        self.n_proj.for_each_array(f);
        if let Some(b) = &self.bank {
            b.for_each_array(f);
        }
        if let Some(k) = &self.adain {
            k.for_each_array(f);
        }
    }

    /// en: [1, 640, F] (PyTorch layout), s: [1, 128] (= ref_s[:, 128:]). Returns (f0, n), each [1, 2F].
    pub fn forward(&self, en: &Array, s: &Array) -> Result<(Array, Array)> {
        self.forward_traced(en, s, &mut Trace::off())
    }

    pub fn forward_traced(&self, en: &Array, s: &Array, trace: &mut Trace) -> Result<(Array, Array)> {
        ensure!(en.ndim() == 3 && en.shape()[0] == 1, "en must be [1, 640, F], got {:?}", en.shape());
        let x = en.transpose_axes(&[0, 2, 1])?; // [1, F, 640]
        let x = self.shared.forward(&x)?;
        trace.stage("shared_out", &x, Layout::Same)?;
        self.forward_shared_traced(&x, s, trace)
    }

    /// Everything after the shared BiLSTM: `x` = its output `[1, F, 512]` (channels-last, e.g.
    /// from `CpuTextSide::f0n_lstm`), `s` `[1, 128]`. Returns (f0, n), each `[1, 2F]`.
    pub fn forward_shared(&self, x: &Array, s: &Array) -> Result<(Array, Array)> {
        self.forward_shared_traced(x, s, &mut Trace::off())
    }

    pub fn forward_shared_traced(&self, x: &Array, s: &Array, trace: &mut Trace) -> Result<(Array, Array)> {
        ensure!(x.ndim() == 3 && x.shape()[0] == 1 && x.shape()[2] == 2 * HIDDEN, "shared LSTM output must be [1, F, 512], got {:?}", x.shape());
        let proj = match (&self.bank, &self.adain) {
            (Some(b), Some(_)) => Some(b.project(s)?),
            _ => None,
        };
        let proj = proj.as_ref();
        let x = x.clone();
        let mut f = x.clone();
        for (i, b) in self.f0.iter().enumerate() {
            f = b.forward_with_bank(self.adain.as_ref(), &f, s, proj)?;
            trace.stage(&format!("F0_block{i}"), &f, Layout::Ncl)?;
        }
        let mut nn = x;
        for (i, b) in self.n.iter().enumerate() {
            nn = b.forward_with_bank(self.adain.as_ref(), &nn, s, proj)?;
            trace.stage(&format!("N_block{i}"), &nn, Layout::Ncl)?;
        }
        let t2 = f.shape()[1];
        let f0 = self.f0_proj.forward(&f)?.reshape(&[1, t2])?;
        let n = self.n_proj.forward(&nn)?.reshape(&[1, t2])?;
        trace.stage("F0_pred", &f0, Layout::Same)?;
        trace.stage("N_pred", &n, Layout::Same)?;
        Ok((f0, n))
    }

    /// Variable-length batched F0/N prediction sharing ONE weight read across `xs.len()` utterances
    /// (zero padding, exact per-utterance boundaries & InstanceNorm). Keeps FP32 arithmetic by default.
    pub fn forward_shared_batch(&self, xs: &[Array], ss: &[Array], use_f16: bool) -> Result<Vec<(Array, Array)>> {
        let b_n = xs.len();
        if b_n == 0 {
            return Ok(vec![]);
        }
        let Some(k) = self.adain.as_ref() else {
            return xs.iter().zip(ss.iter()).map(|(x, s)| self.forward_shared(x, s)).collect();
        };
        let proj_vec = match &self.bank {
            Some(b) => Some(b.project_batch(ss)?),
            None => None,
        };
        let projs: Vec<Option<&Array>> = match &proj_vec {
            Some(v) => v.iter().map(Some).collect(),
            None => vec![None; b_n],
        };
        let mut fs: Vec<Array> = xs.to_vec();
        for blk in &self.f0 {
            fs = blk.forward_fast_bank_batch(k, &fs, ss, &projs, use_f16)?;
        }
        let mut ns: Vec<Array> = xs.to_vec();
        for blk in &self.n {
            ns = blk.forward_fast_bank_batch(k, &ns, ss, &projs, use_f16)?;
        }
        let mut out = Vec::with_capacity(b_n);
        for (f, nn) in fs.into_iter().zip(ns.into_iter()) {
            let t2 = f.shape()[1];
            let f0 = self.f0_proj.forward(&f)?.reshape(&[1, t2])?;
            let n = self.n_proj.forward(&nn)?.reshape(&[1, t2])?;
            out.push((f0, n));
        }
        Ok(out)
    }

    /// Exact-FP32 `F0` ONLY batched prediction (`F0[0..2] + F0_proj`, 3 blocks — skips `N[0..2]`
    /// when fused into ANE `ane_front_n`).
    pub fn forward_f0_only_batch(&self, xs: &[Array], ss: &[Array]) -> Result<Vec<Array>> {
        let b_n = xs.len();
        if b_n == 0 {
            return Ok(vec![]);
        }
        let Some(k) = self.adain.as_ref() else {
            return xs.iter().zip(ss.iter()).map(|(x, s)| Ok(self.forward_shared(x, s)?.0)).collect();
        };
        let proj_vec = match &self.bank {
            Some(b) => Some(b.project_batch(ss)?),
            None => None,
        };
        let projs: Vec<Option<&Array>> = match &proj_vec {
            Some(v) => v.iter().map(Some).collect(),
            None => vec![None; b_n],
        };
        let mut fs: Vec<Array> = xs.to_vec();
        for blk in &self.f0 {
            fs = blk.forward_fast_bank_batch(k, &fs, ss, &projs, false)?;
        }
        let mut out = Vec::with_capacity(b_n);
        for f in fs {
            let t2 = f.shape()[1];
            out.push(self.f0_proj.forward(&f)?.reshape(&[1, t2])?);
        }
        Ok(out)
    }
}
