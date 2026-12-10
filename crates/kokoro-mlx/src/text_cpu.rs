//! The whole text side (ALBERT -> bert_encoder -> DurationEncoder -> duration LSTM/proj ->
//! durations, and the acoustic text encoder) on the CPU, plus the F0/N predictor's shared BiLSTM.
//!
//! Two back ends, chosen once at load time:
//! * **SME** (`crate::sme`, Apple M4 and later): GEMMs run on the SME2 unit with weights packed
//!   once at load. The predictor (ALBERT .. duration logits) runs as an SPMD *team*
//!   (`crate::cpu_team`, default 2 threads): every GEMM's output panels are shared out with
//!   cluster affinity so that two threads on the two P clusters each keep half of ALBERT's
//!   shared-layer weights in their own L2 across the 12 layers; attention runs per (utterance,
//!   head) on the SME unit with the softmax in between on NEON; each BiLSTM's two directions
//!   run on two members (input projection and recurrence), so there is one barrier per LSTM.
//! * **Accelerate** (`cblas_sgemm`, any Apple Silicon): the round-3 implementation, kept as the
//!   fallback when SME2 is missing (or `KOKORO_NO_SME` is set).
//!
//! Why the CPU: the text side is ~130 MFLOP per token of GEMMs plus five LSTM recurrences whose
//! time steps are tiny matrix-vector products. On the GPU each step is a kernel dispatch; on the
//! CPU a `[B, 256] x [256, 1024]` step is ~2 us. Running here also keeps the GPU free for the
//! vocoder and lets the text side of utterance n+1 overlap GPU vocoding of utterance n.
//!
//! Threading: nothing here touches MLX. `CpuTextSide` is `Send + Sync` (plain `Vec<f32>`
//! weights), so `forward`/`forward_batch` may be called from any thread, several at once. Only
//! `CpuTextSide::new` (reads the MLX weight arrays) and `CpuTextOut::to_output` (creates MLX
//! arrays) use MLX and belong on the thread that owns MLX.
//!
//! Batching is *packed*: utterances are concatenated along time (no padding anywhere), GEMMs run
//! over all rows at once, attention/convolutions respect utterance boundaries, and the LSTM
//! recurrences advance all utterances in lockstep with the set of active rows shrinking as
//! shorter utterances finish (exactly `pack_padded_sequence` semantics: the reverse direction
//! starts at each utterance's own last token). In both back ends every row's arithmetic is
//! independent of the batch composition, so batched results are bit-identical to single ones.

use crate::accel::{self, sgemm, Trans};
use crate::cpu_math;
use crate::cpu_math::neon::{exp_slice, tanh_slice};
use crate::cpu_team::{self, Member};
use crate::duration::{alignment_indices, TextSideOutput};
use crate::sme::{self, OutPtr, PackedB};
use crate::weights::Weights;
use anyhow::{ensure, Context, Result};
use mlx_rs::{Array, Dtype};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::atomic::Ordering::Relaxed;

const H: usize = 256; // LSTM hidden
const G: usize = 4 * H; // gates per direction
const ALBERT_HID: usize = 768;
const ALBERT_EMB: usize = 128;
const HEADS: usize = 12;
const HEAD_DIM: usize = 64;
const FFN: usize = 2048;
const STYLE: usize = 128;
const D_MODEL: usize = 512; // bert_encoder / text encoder width
const D_CAT: usize = D_MODEL + STYLE; // 640
const DUR_BINS: usize = 50;
const MAX_POS: usize = 512;
const MR: usize = sme::MR;

thread_local! {
    static PROF: std::cell::RefCell<Option<Vec<(&'static str, f64)>>> = const { std::cell::RefCell::new(None) };
    static PROF_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Packing scratch for single-threaded SME GEMMs (`Lin::forward`).
    static SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn prof_on() -> bool {
    PROF_ON.with(|p| p.get())
}

/// Record the time since `*t` under `label` if profiling is on for this thread; resets `*t`.
fn mark(label: &'static str, t: &mut std::time::Instant) {
    if !prof_on() {
        return;
    }
    PROF.with(|p| {
        if let Some(v) = p.borrow_mut().as_mut() {
            let ms = t.elapsed().as_secs_f64() * 1e3;
            match v.iter_mut().find(|e| e.0 == label) {
                Some(e) => e.1 += ms,
                None => v.push((label, ms)),
            }
        }
    });
    *t = std::time::Instant::now();
}

/// A PyTorch tensor copied to host memory (row-major, PyTorch shape).
fn tensor(w: &Weights, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let a = w.get(key)?.as_dtype(Dtype::Float32)?;
    a.eval()?;
    let shape = a.shape().iter().map(|&d| d as usize).collect();
    Ok((a.try_as_slice::<f32>().map_err(|e| anyhow::anyhow!("{key}: {e:?}"))?.to_vec(), shape))
}

/// `[r, c]` -> `[c, r]`.
fn transpose(x: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut y = vec![0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            y[j * r + i] = x[i * c + j];
        }
    }
    y
}

/// `nn.Linear`: weight `[in, out]` row-major (Accelerate back end) or packed for SME (`p`; then
/// `w` is empty).
struct Lin {
    w: Vec<f32>,
    b: Vec<f32>,
    i: usize,
    o: usize,
    p: Option<PackedB>,
}

impl Lin {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let (wt, s) = tensor(w, &format!("{prefix}.weight"))?;
        let (b, _) = tensor(w, &format!("{prefix}.bias"))?;
        Ok(Self { w: transpose(&wt, s[0], s[1]), b, i: s[1], o: s[0], p: None })
    }

    fn fuse(parts: Vec<Lin>) -> Self {
        let i = parts[0].i;
        let o: usize = parts.iter().map(|p| p.o).sum();
        let mut w = vec![0f32; i * o];
        let mut b = Vec::with_capacity(o);
        let mut col = 0;
        for p in &parts {
            for r in 0..i {
                w[r * o + col..r * o + col + p.o].copy_from_slice(&p.w[r * p.o..(r + 1) * p.o]);
            }
            b.extend_from_slice(&p.b);
            col += p.o;
        }
        Self { w, b, i, o, p: None }
    }

    /// Packs the weight for SME when available (and drops the row-major copy).
    fn finish(mut self) -> Self {
        if sme::available() {
            self.p = Some(PackedB::new(&self.w, self.i, self.o, Some(&self.b)));
            self.w = Vec::new();
        }
        self
    }

    fn packed(&self) -> &PackedB {
        self.p.as_ref().expect("SME weights")
    }

    /// `x [m, i]` -> new `[m, o]`.
    fn forward(&self, x: &[f32], m: usize) -> Vec<f32> {
        let mut y = vec![0f32; m * self.o];
        match &self.p {
            Some(p) => SCRATCH.with(|s| sme::gemm(x, m, self.i, p, &mut y, &mut s.borrow_mut())),
            None => accel::linear(x, m, self.i, &self.w, Some(&self.b), self.o, &mut y),
        }
        y
    }
}

/// Elements per parallel task for elementwise / row-wise work (below this: run inline).
const PAR_GRAIN: usize = 128 * 1024;
/// Minimum sum of len^2 over the batch before attention heads run in parallel.
const ATTN_PAR_MIN: usize = 64 * 64;

/// Mean / biased variance LayerNorm over rows of `dim`, in place, optional affine.
fn layer_norm(x: &mut [f32], dim: usize, w: Option<&[f32]>, b: Option<&[f32]>, eps: f32) {
    // Serial: rayon fork/join (~40 us wake-up) cost more than it saved here (log: LN 1.26 ->
    // 2.26 ms at T=202).
    layer_norm_rows(x, dim, w, b, eps);
}

fn layer_norm_rows(x: &mut [f32], dim: usize, w: Option<&[f32]>, b: Option<&[f32]>, eps: f32) {
    for row in x.chunks_exact_mut(dim) {
        let mean = sum_f32(row) / dim as f32;
        let mut acc = [0f32; 16];
        let mut it = row.chunks_exact(16);
        for c in &mut it {
            for k in 0..16 {
                let d = c[k] - mean;
                acc[k] += d * d;
            }
        }
        let mut var: f32 = it.remainder().iter().map(|v| (v - mean) * (v - mean)).sum();
        var += acc.iter().sum::<f32>();
        let var = var / dim as f32;
        let inv = 1.0 / (var + eps).sqrt();
        match (w, b) {
            (Some(w), Some(b)) => {
                for k in 0..dim {
                    row[k] = (row[k] - mean) * inv * w[k] + b[k];
                }
            }
            _ => {
                for v in row.iter_mut() {
                    *v = (*v - mean) * inv;
                }
            }
        }
    }
}

/// 16-lane f32 sum (vectorises; accurate to ~1e-7 relative for the sizes used here).
fn sum_f32(x: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let mut it = x.chunks_exact(16);
    for c in &mut it {
        for k in 0..16 {
            acc[k] += c[k];
        }
    }
    acc.iter().sum::<f32>() + it.remainder().iter().sum::<f32>()
}

/// HF `gelu_new`, in place, on the calling thread.
fn gelu_seq(x: &mut [f32]) {
    let k = (2.0f32 / std::f32::consts::PI).sqrt();
    let mut tmp = [0f32; 1024];
    for c in x.chunks_mut(1024) {
        let t = &mut tmp[..c.len()];
        for (t, &v) in t.iter_mut().zip(c.iter()) {
            *t = k * (v + 0.044715 * (v * v * v));
        }
        tanh_slice(t);
        for (v, &t) in c.iter_mut().zip(t.iter()) {
            *v = 0.5 * *v * (1.0 + t);
        }
    }
}

/// HF `gelu_new`, in place (parallel over chunks).
fn gelu_new(x: &mut [f32]) {
    if x.len() <= PAR_GRAIN {
        gelu_seq(x);
    } else {
        x.par_chunks_mut(PAR_GRAIN).for_each(gelu_seq);
    }
}

/// `(offset, length)` of each utterance inside the packed `[N, C]` buffers.
pub type Segs = [(usize, usize)];

/// Bidirectional single-layer LSTM (PyTorch gate order i, f, g, o).
struct BiLstm {
    /// `[in, 2*G]` (forward gates then reverse gates), bias `b_ih + b_hh` `[2*G]`. Row-major
    /// weight only in the Accelerate back end.
    wih: Lin,
    /// SME back end: per direction `[in, G]` packed, with bias.
    wih_p: Option<[PackedB; 2]>,
    /// Per direction `[H, G]`.
    whh: [Vec<f32>; 2],
    /// SME back end: per direction W_hh regrouped for the lockstep recurrence (`lstm_team`):
    /// 16 groups of 16 hidden units, group `g` = `[H][64]` holding the i, f, g, o columns of
    /// units `16 g .. 16 g + 16` (16 each, in that order).
    whh_g: Option<[Vec<f32>; 2]>,
    /// The same columns interleaved, `[H][NG * 64]` (row k holds every group's 64 columns), for
    /// the SME share of the product (`sme::gemv_tail` reads a row's groups at fixed offsets).
    /// A separate copy: with rows 4 KB apart a group would map onto 8 L1 sets of a NEON core.
    whh_i: Option<[Vec<f32>; 2]>,
}

/// Hidden units per group of the lockstep recurrence (`BiLstm::whh_g`).
const UG: usize = 16;
/// Groups per direction.
const NG: usize = H / UG;

/// `W_hh^T [H, G]` -> `[NG][H][4 * UG]` (see `BiLstm::whh_g`).
fn pack_groups(whh: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; NG * H * 4 * UG];
    for g in 0..NG {
        for k in 0..H {
            for c in 0..4 * UG {
                out[(g * H + k) * 4 * UG + c] = whh[k * G + (c / UG) * H + UG * g + c % UG];
            }
        }
    }
    out
}

/// `[NG][H][4 UG]` -> `[H][NG * 4 UG]`.
fn interleave_groups(wg: &[f32]) -> Vec<f32> {
    let gw = 4 * UG;
    let mut out = vec![0f32; NG * H * gw];
    for g in 0..NG {
        for k in 0..H {
            out[k * NG * gw + g * gw..][..gw].copy_from_slice(&wg[(g * H + k) * gw..][..gw]);
        }
    }
    out
}

impl BiLstm {
    fn load(w: &Weights, prefix: &str) -> Result<Self> {
        let mut wih = Vec::new();
        let mut whh = Vec::new();
        for s in ["l0", "l0_reverse"] {
            let (wi, si) = tensor(w, &format!("{prefix}.weight_ih_{s}"))?;
            let (wh, sh) = tensor(w, &format!("{prefix}.weight_hh_{s}"))?;
            let (bi, _) = tensor(w, &format!("{prefix}.bias_ih_{s}"))?;
            let (bh, _) = tensor(w, &format!("{prefix}.bias_hh_{s}"))?;
            ensure!(si[0] == G && sh == [G, H], "{prefix}: unexpected LSTM shapes {si:?} {sh:?}");
            let b: Vec<f32> = bi.iter().zip(&bh).map(|(a, b)| a + b).collect();
            wih.push(Lin { w: transpose(&wi, G, si[1]), b, i: si[1], o: G, p: None });
            whh.push(transpose(&wh, G, H));
        }
        let whh1 = whh.pop().unwrap();
        let whh0 = whh.pop().unwrap();
        let wih_p = sme::available().then(|| [0, 1].map(|d| PackedB::new(&wih[d].w, wih[d].i, G, Some(&wih[d].b))));
        let whh_g = sme::available().then(|| [pack_groups(&whh0), pack_groups(&whh1)]);
        let whh_i = whh_g.as_ref().map(|g| [interleave_groups(&g[0]), interleave_groups(&g[1])]);
        let mut fused = Lin::fuse(wih);
        if wih_p.is_some() {
            fused.w = Vec::new();
        }
        Ok(Self { wih: fused, wih_p, whh: [whh0, whh1], whh_g, whh_i })
    }

    fn input_dim(&self) -> usize {
        self.wih.i
    }

    /// Input projections (+ both biases) `x [N, in]` -> `[N, 2G]` (forward gates, then reverse).
    fn project(&self, x: &[f32], n: usize) -> Vec<f32> {
        match &self.wih_p {
            None => self.wih.forward(x, n),
            Some(p) => {
                let mut xp = vec![0f32; n * 2 * G];
                SCRATCH.with(|s| {
                    let s = &mut s.borrow_mut();
                    sme::pack_a(x, self.wih.i, n, self.wih.i, s);
                    for (d, pd) in p.iter().enumerate() {
                        // SAFETY: `xp` is exclusively borrowed here; columns [d G, d G + G) of
                        // rows < n with ldc 2G are inside it.
                        unsafe {
                            let out = OutPtr::from_raw(xp.as_mut_ptr().add(d * G), xp.len() - d * G);
                            sme::gemm_cols(s, n, pd, 0..pd.panels(), out, 2 * G, false);
                        }
                    }
                });
                xp
            }
        }
    }

    /// `x [N, in]` packed -> `[N, 2H]`.
    fn forward(&self, x: &[f32], segs: &Segs, par: bool, fast: bool) -> Vec<f32> {
        let n: usize = segs.iter().map(|s| s.1).sum();
        let mut tm = std::time::Instant::now();
        let xp = self.project(x, n); // [N, 2G]
        mark("lstm.input_proj", &mut tm);
        self.recurrences(&xp, segs, par, fast)
    }

    /// Both directions' recurrences from precomputed input projections `xp [N, 2G]` -> `[N, 2H]`.
    fn recurrences(&self, xp: &[f32], segs: &Segs, par: bool, fast: bool) -> Vec<f32> {
        let n: usize = segs.iter().map(|s| s.1).sum();
        let mut tm = std::time::Instant::now();
        let run = |d: usize| {
            let mut y = vec![0f32; n * H];
            recurrence(xp, 2 * G, d * G, &self.whh[d], d, segs, fast, &mut y);
            y
        };
        let (yf, yb) = if par {
            std::thread::scope(|sc| {
                let hb = sc.spawn(|| run(1));
                let yf = run(0);
                (yf, hb.join().expect("lstm thread"))
            })
        } else {
            (run(0), run(1))
        };
        mark("lstm.recurrence", &mut tm);
        let mut y = vec![0f32; n * 2 * H];
        for r in 0..n {
            y[r * 2 * H..r * 2 * H + H].copy_from_slice(&yf[r * H..(r + 1) * H]);
            y[r * 2 * H + H..(r + 1) * 2 * H].copy_from_slice(&yb[r * H..(r + 1) * H]);
        }
        y
    }
}

/// One direction of the recurrence over all utterances in lockstep. Row `r`'s input projection
/// (+ both biases) for this direction is `xp[r * ld + col ..][..G]`; writes `[N, H]` hidden
/// states in natural time order to `out`.
#[allow(clippy::too_many_arguments)]
fn recurrence(xp: &[f32], ld: usize, col: usize, whh: &[f32], dir: usize, segs: &Segs, fast: bool, out: &mut [f32]) {
    let mut order: Vec<usize> = (0..segs.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(segs[i].1));
    let b = segs.len();
    let maxlen = segs.iter().map(|s| s.1).max().unwrap_or(0);
    let mut h = vec![0f32; b * H];
    let mut c = vec![0f32; b * H];
    let mut g = vec![0f32; b * G];
    let mut tc = vec![0f32; H];
    let mut active = b;
    let prof = prof_on();
    for s in 0..maxlen {
        while active > 0 && segs[order[active - 1]].1 <= s {
            active -= 1;
        }
        if fast {
            // g = h @ W_hh^T only; the input projection is added inside the fused cell.
            let mut tq = prof.then(std::time::Instant::now);
            sgemm(Trans::No, Trans::No, active, G, H, 1.0, &h, H, whh, G, 0.0, &mut g, G);
            if let Some(tq) = tq.as_mut() {
                mark("lstm.rec.sgemm", tq);
            }
            for (r, &u) in order[..active].iter().enumerate() {
                let (off, len) = segs[u];
                let t = if dir == 0 { s } else { len - 1 - s };
                let src = (off + t) * ld + col;
                let x = &xp[src..src + G];
                let gr = &g[r * G..(r + 1) * G];
                let cr = &mut c[r * H..(r + 1) * H];
                let hr = &mut h[r * H..(r + 1) * H];
                cpu_math::neon::lstm_cell(x, gr, cr, hr);
                out[(off + t) * H..(off + t + 1) * H].copy_from_slice(hr);
            }
            if let Some(tq) = tq.as_mut() {
                mark("lstm.rec.cell", tq);
            }
            continue;
        }
        for (r, &u) in order[..active].iter().enumerate() {
            let (off, len) = segs[u];
            let t = if dir == 0 { s } else { len - 1 - s };
            let src = (off + t) * ld + col;
            g[r * G..(r + 1) * G].copy_from_slice(&xp[src..src + G]);
        }
        sgemm(Trans::No, Trans::No, active, G, H, 1.0, &h, H, whh, G, 1.0, &mut g, G);
        for (r, &u) in order[..active].iter().enumerate() {
            let (off, len) = segs[u];
            let t = if dir == 0 { s } else { len - 1 - s };
            let gr = &mut g[r * G..(r + 1) * G];
            let (if_g, rest) = gr.split_at_mut(2 * H);
            for v in if_g.iter_mut().chain(rest[H..].iter_mut()) {
                *v = -*v;
            }
            accel::exp_inplace(&mut gr[..2 * H]);
            accel::exp_inplace(&mut gr[3 * H..]);
            accel::tanh_inplace(&mut gr[2 * H..3 * H]);
            let cr = &mut c[r * H..(r + 1) * H];
            for k in 0..H {
                let i = 1.0 / (1.0 + gr[k]);
                let f = 1.0 / (1.0 + gr[H + k]);
                cr[k] = f * cr[k] + i * gr[2 * H + k];
                tc[k] = cr[k];
            }
            accel::tanh_inplace(&mut tc);
            let hr = &mut h[r * H..(r + 1) * H];
            for k in 0..H {
                hr[k] = tc[k] / (1.0 + gr[3 * H + k]);
            }
            out[(off + t) * H..(off + t + 1) * H].copy_from_slice(hr);
        }
    }
}

/// Row-wise softmax of a `[rows, cols]` block, in place (one vForce call for the block).
fn softmax_rows(x: &mut [f32], cols: usize) {
    for row in x.chunks_exact_mut(cols) {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for v in row.iter_mut() {
            *v -= m;
        }
    }
    exp_slice(x);
    for row in x.chunks_exact_mut(cols) {
        let inv = 1.0 / sum_f32(row);
        for v in row.iter_mut() {
            *v *= inv;
        }
    }
}

/// `a[i] += b[i]` (residual add, operand order `b + a` as upstream writes `x + f(x)`).
fn add_into(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = *y + *x;
    }
}

struct Ln {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Ln {
    fn load(w: &Weights, prefix: &str, wn: &str, bn: &str) -> Result<Self> {
        Ok(Self { w: tensor(w, &format!("{prefix}.{wn}"))?.0, b: tensor(w, &format!("{prefix}.{bn}"))?.0 })
    }
    fn apply(&self, x: &mut [f32], eps: f32) {
        layer_norm(x, self.w.len(), Some(&self.w), Some(&self.b), eps);
    }
}

// ---------------------------------------------------------------------------------------------
// Shared buffers for team programs.

/// A buffer the members of a team share. Discipline (each team phase ends with a barrier):
/// during a phase a buffer is either only read, by anyone, or written in disjoint parts, each
/// part by one member and read only by that member.
#[derive(Clone, Copy)]
struct Buf {
    ptr: *mut f32,
    len: usize,
}

// SAFETY: a `Buf` is a pointer + length into a Vec that outlives the team program; all access
// goes through the unsafe methods below whose contracts implement the phase discipline above.
unsafe impl Send for Buf {}
// SAFETY: as above.
unsafe impl Sync for Buf {}

impl Buf {
    fn new(v: &mut [f32]) -> Self {
        Self { ptr: v.as_mut_ptr(), len: v.len() }
    }

    /// # Safety
    /// No member writes any part of the buffer while the returned slice is alive.
    unsafe fn get<'a>(self) -> &'a [f32] {
        std::slice::from_raw_parts(self.ptr, self.len)
    }

    /// # Safety
    /// Nobody else reads or writes `r` while the returned slice is alive.
    unsafe fn part<'a>(self, r: Range<usize>) -> &'a mut [f32] {
        assert!(r.start <= r.end && r.end <= self.len, "Buf::part out of bounds");
        std::slice::from_raw_parts_mut(self.ptr.add(r.start), r.end - r.start)
    }

    fn out(self) -> OutPtr {
        // SAFETY: the pointer is valid for `len` floats for the whole team program (the Vec
        // outlives it); writers through it follow the phase discipline.
        unsafe { OutPtr::from_raw(self.ptr, self.len) }
    }
}

/// `rows` rows starting at `r0` and the matching `[k][16]` block of a packed copy.
fn block_rows(n: usize, b: usize) -> (usize, usize) {
    (b * MR, MR.min(n - b * MR))
}

/// Per-member scratch for one attention head on the SME unit.
#[derive(Default)]
struct AttnScratch {
    pq: Vec<f32>,
    pk: Vec<f32>,
    ps: Vec<f32>,
    pv: Vec<f32>,
    inv: Vec<f32>,
}

/// Unnormalised softmax over `j < len` for each of the 16 rows (lanes) of one score block
/// stored by column (`s[j * 16 + r]`): `s = exp(s - max)` in place; returns `1 / sum` per row.
fn softmax_cols(s: &mut [f32], len: usize) -> [f32; MR] {
    use std::arch::aarch64::*;
    assert!(s.len() >= len * MR && len > 0);
    // SAFETY: every access is s[j * 16 + 4 q .. + 4] with j < len, q < 4: inside the checked span.
    unsafe {
        let p = s.as_mut_ptr();
        let mut m = [vdupq_n_f32(f32::NEG_INFINITY); 4];
        for j in 0..len {
            for (q, mq) in m.iter_mut().enumerate() {
                *mq = vmaxq_f32(*mq, vld1q_f32(p.add(j * MR + 4 * q)));
            }
        }
        let mut sum = [vdupq_n_f32(0.0); 4];
        for j in 0..len {
            for q in 0..4 {
                let v = cpu_math::neon::exp4_nonpos(vsubq_f32(vld1q_f32(p.add(j * MR + 4 * q)), m[q]));
                vst1q_f32(p.add(j * MR + 4 * q), v);
                sum[q] = vaddq_f32(sum[q], v);
            }
        }
        let mut inv = [0f32; MR];
        for q in 0..4 {
            vst1q_f32(inv.as_mut_ptr().add(4 * q), vdivq_f32(vdupq_n_f32(1.0), sum[q]));
        }
        inv
    }
}

/// Query rows per attention task.
const ATTN_ROWS: usize = 128;

/// Floats of one (utterance, head)'s packed K^T panels and V rows (`attn_pack_kv`).
fn attn_kv_len(len: usize) -> (usize, usize) {
    (len.div_ceil(sme::NR) * HEAD_DIM * sme::NR, len * HEAD_DIM)
}

/// Packs head `hd` of utterance `(off, len)` for `attn_chunk_sme`: K^T as `[64 d][64 j]` panels
/// (zero past `len`) into `pk`, V as contiguous `[len][64]` rows into `pv` (the SME unit streams
/// a contiguous B operand much faster than rows 2304 floats apart). Shared by the utterance's
/// query chunks.
fn attn_pack_kv(qkv: &[f32], off: usize, len: usize, hd: usize, pk: &mut [f32], pv: &mut [f32]) {
    let (nk, nv) = attn_kv_len(len);
    attn_pack_kv_panels(qkv, off, len, hd, 0..len.div_ceil(sme::NR), &mut pk[..nk], &mut pv[..nv]);
}

/// `attn_pack_kv` for the 64-key panels `jps` only: `pk` is those panels (`[64][64]` each),
/// `pv` the V rows of those keys.
fn attn_pack_kv_panels(qkv: &[f32], off: usize, len: usize, hd: usize, jps: Range<usize>, pk: &mut [f32], pv: &mut [f32]) {
    const Q3: usize = 3 * ALBERT_HID;
    let keys = (jps.start * sme::NR).min(len)..(jps.end * sme::NR).min(len);
    assert!(pk.len() == jps.len() * HEAD_DIM * sme::NR && pv.len() == keys.len() * HEAD_DIM && (off + len) * Q3 <= qkv.len());
    let base = off * Q3 + hd * HEAD_DIM;
    for (pi, jp) in jps.enumerate() {
        for sb in 0..4 {
            let j0 = jp * sme::NR + sb * MR;
            let rows = if j0 < len { MR.min(len - j0) } else { 0 };
            let src: &[f32] = if rows > 0 { &qkv[base + ALBERT_HID + j0 * Q3..] } else { &[] };
            let dst = &mut pk[pi * HEAD_DIM * sme::NR + sb * MR..(pi + 1) * HEAD_DIM * sme::NR];
            sme::pack_block(src, Q3, rows, HEAD_DIM, dst, sme::NR);
        }
    }
    for (i, j) in keys.enumerate() {
        let src = base + 2 * ALBERT_HID + j * Q3;
        pv[i * HEAD_DIM..(i + 1) * HEAD_DIM].copy_from_slice(&qkv[src..src + HEAD_DIM]);
    }
}

/// `ctx[off + q0 .. off + q0 + qn, 64 hd .. 64 hd + 64] = softmax(Q K^T / 8) V` for one
/// (utterance, head, query-row chunk), on the SME unit, with K^T / V packed by `attn_pack_kv`.
/// Writes only that block of `ctx` (row-major `[N, 768]`). Each query row's result does not
/// depend on the chunking.
#[allow(clippy::too_many_arguments)]
fn attn_chunk_sme(qkv: &[f32], off: usize, len: usize, hd: usize, q0: usize, qn: usize, pk: &[f32], pv: &[f32], ctx: OutPtr, s: &mut AttnScratch) {
    const Q3: usize = 3 * ALBERT_HID;
    let nbq = qn.div_ceil(MR);
    let lp = len.div_ceil(sme::NR) * sme::NR;
    let njp = lp / sme::NR;
    let last = qn - (nbq - 1) * MR;
    let (nk, nv) = attn_kv_len(len);
    assert!(len > 0 && qn > 0 && q0 + qn <= len && (off + len) * Q3 <= qkv.len() && (off + len) * ALBERT_HID <= ctx.len());
    assert!(pk.len() >= nk && pv.len() >= nv);
    s.pq.resize(nbq * HEAD_DIM * MR, 0.0);
    s.ps.resize(nbq * lp * MR, 0.0);
    let base = off * Q3 + hd * HEAD_DIM;
    let mut tp = diag_on().then(std::time::Instant::now);
    let mut part = |i: usize| {
        if let Some(t) = tp.as_mut() {
            ATTN_DIAG[2 + i].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            *t = std::time::Instant::now();
        }
    };
    // Q blocks [64][16], pre-scaled by 1/sqrt(64) = 0.125 (a power of two: exact, the same as
    // scaling the scores).
    for b in 0..nbq {
        let rows = MR.min(qn - b * MR);
        sme::pack_block(&qkv[base + (q0 + b * MR) * Q3..], Q3, rows, HEAD_DIM, &mut s.pq[b * HEAD_DIM * MR..(b + 1) * HEAD_DIM * MR], MR);
    }
    for v in s.pq.iter_mut() {
        *v *= 0.125;
    }
    part(0);
    // Scores by column: block b, column j at ps[b * lp * 16 + j * 16].
    for jp in 0..njp {
        // SAFETY: SME2 is available (this path is only taken then). A: nbq blocks of 64 x 16 in
        // pq; B: panel jp, 64 x 64 in pk (njp panels, checked) with ldb 64; Cols stores write
        // ps[b * lp * 16 + (64 jp + j) * 16 + r] for b < nbq, j < 64, r < 16: < nbq * lp * 16 =
        // ps.len(). pq / ps are this member's own, pk is only read.
        unsafe {
            sme::kernel(
                s.pq.as_ptr(),
                HEAD_DIM * MR,
                pk[jp * HEAD_DIM * sme::NR..].as_ptr(),
                sme::NR,
                HEAD_DIM,
                s.ps.as_mut_ptr().add(jp * sme::NR * MR),
                MR,
                lp * MR,
                nbq,
                last,
                sme::NR,
                std::ptr::null(),
                sme::Store::Cols,
            )
        };
    }
    part(1);
    // Unnormalised exp(s - max) stay in ps; the 1 / sum row scales are applied to the (much
    // smaller) P V result instead of to every probability.
    s.inv.clear();
    for b in 0..nbq {
        let inv = softmax_cols(&mut s.ps[b * lp * MR..], len);
        s.inv.extend_from_slice(&inv);
    }
    part(2);
    // ctx = P V: A = the probabilities by column ([j][16] per block), B = V.
    // SAFETY: A reads ps[b * lp * 16 + j * 16 .. + 16] for j < len; B reads pv[j * 64 .. + 64]
    // for j < len (pv has >= len * 64 floats, checked); C writes
    // ctx[(off + q0 + 16 b + r) * 768 + 64 hd + c] for 16 b + r < qn (q0 + qn <= len) and c < 64,
    // inside ctx, and by the caller's contract only this task writes that block.
    unsafe {
        sme::kernel(
            s.ps.as_ptr(),
            lp * MR,
            pv.as_ptr(),
            HEAD_DIM,
            len,
            ctx.as_ptr().add((off + q0) * ALBERT_HID + hd * HEAD_DIM),
            ALBERT_HID,
            MR * ALBERT_HID,
            nbq,
            last,
            HEAD_DIM,
            std::ptr::null(),
            sme::Store::Rows,
        )
    };
    part(3);
    for r in 0..qn {
        // SAFETY: row off + q0 + r < off + len, columns 64 hd .. 64 hd + 64 of a 768-wide row:
        // the block this task owns (see above); the kernel's stores are complete (it returned).
        let row = unsafe { std::slice::from_raw_parts_mut(ctx.as_ptr().add((off + q0 + r) * ALBERT_HID + hd * HEAD_DIM), HEAD_DIM) };
        let k = s.inv[r];
        for v in row {
            *v *= k;
        }
    }
    part(4);
}

/// `attn_pack_kv` into the member's own scratch, then `attn_chunk_sme` (one task per
/// (utterance, head, chunk) when the utterance has a single chunk).
#[allow(clippy::too_many_arguments)]
fn attn_head_sme(qkv: &[f32], off: usize, len: usize, hd: usize, q0: usize, qn: usize, ctx: OutPtr, s: &mut AttnScratch) {
    let (nk, nv) = attn_kv_len(len);
    let (mut pk, mut pv) = (std::mem::take(&mut s.pk), std::mem::take(&mut s.pv));
    pk.resize(nk, 0.0);
    pv.resize(nv, 0.0);
    attn_pack_kv(qkv, off, len, hd, &mut pk, &mut pv);
    attn_chunk_sme(qkv, off, len, hd, q0, qn, &pk, &pv, ctx, s);
    (s.pk, s.pv) = (pk, pv);
}

/// Task `j` of `2 n` in one half of the FFN phase: `(is_gelu, panel)`. The order is S0 .. S3,
/// then G0 S4 G1 S5 .. G(n-5) S(n-1), then G(n-4) .. G(n-1) (S = SME panel, G = its GELU): a
/// panel's GELU comes four tasks (about one round of a cluster's members) after it.
fn ffn_task(j: usize, n: usize) -> (bool, usize) {
    let lag = 4.min(n);
    if j < lag {
        (false, j)
    } else if j < lag + 2 * (n - lag) {
        let i = j - lag;
        if i % 2 == 0 {
            (true, i / 2)
        } else {
            (false, i / 2 + lag)
        }
    } else {
        (true, n - lag + (j - lag - 2 * (n - lag)))
    }
}

/// Team GEMM: `C = (bias) + X @ W` over all panels, X packed; C row-major `[m, w.n]`.
fn team_gemm(mem: &Member, apack: Buf, m: usize, w: &PackedB, c: Buf) {
    mem.par_for(w.panels(), true, |q| {
        // SAFETY: in this phase `apack` is only read; panel q's columns of `c` are written only
        // by the member that claimed q, and nobody reads `c`.
        unsafe { sme::gemm_cols(apack.get(), m, w, q..q + 1, c.out(), w.n, false) }
    });
}

/// PL-BERT (HF `AlbertModel`, one shared layer applied 12 times, `gelu_new`, LN eps 1e-12).
struct Albert {
    word: Vec<f32>, // [178, 128]
    tt0: Vec<f32>,  // [128] token_type_embeddings[0]
    pos: Vec<f32>,  // [512, 128]
    emb_ln: Ln,
    mapping_in: Lin,
    qkv: Lin, // fused [768, 3*768]
    dense: Lin,
    attn_ln: Ln,
    ffn: Lin,
    ffn_out: Lin,
    full_ln: Ln,
}

impl Albert {
    fn load(w: &Weights) -> Result<Self> {
        let l = |k: &str| format!("bert.encoder.albert_layer_groups.0.albert_layers.0.{k}");
        let (pos, ps) = tensor(w, "bert.embeddings.position_embeddings.weight")?;
        ensure!(ps == [MAX_POS, ALBERT_EMB], "unexpected position embedding shape {ps:?}");
        let (tt, _) = tensor(w, "bert.embeddings.token_type_embeddings.weight")?;
        let a = Self {
            word: tensor(w, "bert.embeddings.word_embeddings.weight")?.0,
            tt0: tt[..ALBERT_EMB].to_vec(),
            pos,
            emb_ln: Ln::load(w, "bert.embeddings.LayerNorm", "weight", "bias")?,
            mapping_in: Lin::load(w, "bert.encoder.embedding_hidden_mapping_in")?.finish(),
            qkv: Lin::fuse(vec![
                Lin::load(w, &l("attention.query"))?,
                Lin::load(w, &l("attention.key"))?,
                Lin::load(w, &l("attention.value"))?,
            ])
            .finish(),
            dense: Lin::load(w, &l("attention.dense"))?.finish(),
            attn_ln: Ln::load(w, &l("attention.LayerNorm"), "weight", "bias")?,
            ffn: Lin::load(w, &l("ffn"))?.finish(),
            ffn_out: Lin::load(w, &l("ffn_output"))?.finish(),
            full_ln: Ln::load(w, &l("full_layer_layer_norm"), "weight", "bias")?,
        };
        ensure!(a.qkv.o == 3 * ALBERT_HID && a.ffn.o == FFN, "unexpected ALBERT shapes");
        Ok(a)
    }

    /// Embeddings (word + token type 0 + position, LayerNorm) `[N, 128]`.
    fn embed(&self, ids: &[i32], segs: &Segs) -> Vec<f32> {
        let n = ids.len();
        let mut e = vec![0f32; n * ALBERT_EMB];
        for &(off, len) in segs {
            for t in 0..len {
                let id = ids[off + t] as usize;
                let row = &mut e[(off + t) * ALBERT_EMB..(off + t + 1) * ALBERT_EMB];
                let wr = &self.word[id * ALBERT_EMB..(id + 1) * ALBERT_EMB];
                let pr = &self.pos[t * ALBERT_EMB..(t + 1) * ALBERT_EMB];
                for k in 0..ALBERT_EMB {
                    row[k] = (wr[k] + self.tt0[k]) + pr[k];
                }
            }
        }
        self.emb_ln.apply(&mut e, 1e-12);
        e
    }

    /// Packed ids `[N]` -> last hidden state `[N, 768]` (Accelerate back end).
    fn forward(&self, ids: &[i32], segs: &Segs) -> Vec<f32> {
        let n = ids.len();
        let mut tm = std::time::Instant::now();
        let e = self.embed(ids, segs);
        let mut h = self.mapping_in.forward(&e, n);
        mark("albert.embed", &mut tm);
        let tasks: Vec<(usize, usize, usize)> =
            segs.iter().flat_map(|&(off, len)| (0..HEADS).map(move |hd| (off, len, hd))).collect();
        let mut ctx = vec![0f32; n * ALBERT_HID];
        let q3 = 3 * ALBERT_HID;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let attn_work: usize = segs.iter().map(|s| s.1 * s.1).sum();
        for _ in 0..12 {
            let qkv = self.qkv.forward(&h, n); // [N, 2304]
            mark("albert.qkv", &mut tm);
            // One task per (utterance, head): scores -> softmax -> context block [len, 64].
            let head = |&(off, len, hd): &(usize, usize, usize)| {
                let base = off * q3 + hd * HEAD_DIM;
                let mut s = vec![0f32; len * len];
                sgemm(Trans::No, Trans::Yes, len, len, HEAD_DIM, scale, &qkv[base..], q3, &qkv[base + ALBERT_HID..], q3, 0.0, &mut s, len);
                softmax_rows(&mut s, len);
                let mut c = vec![0f32; len * HEAD_DIM];
                sgemm(Trans::No, Trans::No, len, HEAD_DIM, len, 1.0, &s, len, &qkv[base + 2 * ALBERT_HID..], q3, 0.0, &mut c, HEAD_DIM);
                c
            };
            // Small inputs: rayon fork/join (~tens of us) costs more than the heads themselves.
            let blocks: Vec<Vec<f32>> =
                if attn_work >= ATTN_PAR_MIN { tasks.par_iter().map(head).collect() } else { tasks.iter().map(head).collect() };
            for (&(off, len, hd), c) in tasks.iter().zip(&blocks) {
                for t in 0..len {
                    let d = (off + t) * ALBERT_HID + hd * HEAD_DIM;
                    ctx[d..d + HEAD_DIM].copy_from_slice(&c[t * HEAD_DIM..(t + 1) * HEAD_DIM]);
                }
            }
            mark("albert.attention", &mut tm);
            let mut a = self.dense.forward(&ctx, n);
            mark("albert.dense", &mut tm);
            add_into(&mut a, &h);
            self.attn_ln.apply(&mut a, 1e-12);
            mark("albert.ln", &mut tm);
            let mut f = self.ffn.forward(&a, n);
            mark("albert.ffn", &mut tm);
            gelu_new(&mut f);
            mark("albert.gelu", &mut tm);
            let mut o = self.ffn_out.forward(&f, n);
            mark("albert.ffn_out", &mut tm);
            for (x, y) in o.iter_mut().zip(&a) {
                *x += *y;
            }
            self.full_ln.apply(&mut o, 1e-12);
            mark("albert.ln", &mut tm);
            h = o;
        }
        h
    }
}

/// Buffers of the SME predictor program (allocated by the caller, shared by the team).
struct PredBufs {
    h: Vec<f32>,    // [N, 768] hidden state (row-major)
    ph: Vec<f32>,   // packed h [nb][768][16]
    qkv: Vec<f32>,  // [N, 2304]
    ctx: Vec<f32>,  // [N, 768]
    pctx: Vec<f32>, // packed ctx
    a: Vec<f32>,    // [N, 768] attention block output
    pa: Vec<f32>,   // packed a
    pf: Vec<f32>,   // packed gelu(ffn(a)) [nb][2048][16]
    o: Vec<f32>,    // [N, 768] ffn_out output
    d_en: Vec<f32>, // [N, 512]
    x: Vec<f32>,    // [N, 640] LSTM input (row-major)
    px: Vec<f32>,   // packed x
    y: [Vec<f32>; 2], // [N, 256] per LSTM direction
    xl: Vec<f32>,   // [N, 512] duration LSTM output
    pxl: Vec<f32>,  // packed xl
    logits: Vec<f32>, // [N, 50]
    xg: [Vec<f32>; 2], // [N, G] LSTM input projections per direction
    hs: [Vec<f32>; 2], // [2][B][H] LSTM hidden state per direction (double buffered)
    cs: [Vec<f32>; 2], // [B][H] LSTM cell state per direction
    sg: [Vec<f32>; 2], // [B][G] SME share of the recurrent product per direction
}

impl PredBufs {
    fn new(n: usize, b: usize) -> Self {
        let nb = n.div_ceil(MR);
        let z = |len: usize| vec![0f32; len];
        Self {
            h: z(n * ALBERT_HID),
            ph: z(nb * ALBERT_HID * MR),
            qkv: z(n * 3 * ALBERT_HID),
            ctx: z(n * ALBERT_HID),
            pctx: z(nb * ALBERT_HID * MR),
            a: z(n * ALBERT_HID),
            pa: z(nb * ALBERT_HID * MR),
            pf: z(nb * FFN * MR),
            o: z(n * ALBERT_HID),
            d_en: z(n * D_MODEL),
            x: z(n * D_CAT),
            px: z(nb * D_CAT * MR),
            y: [z(n * H), z(n * H)],
            xl: z(n * 2 * H),
            pxl: z(nb * 2 * H * MR),
            logits: z(n * DUR_BINS),
            xg: [z(n * G), z(n * G)],
            hs: [z(2 * b * H), z(2 * b * H)],
            cs: [z(b * H), z(b * H)],
            sg: [z(b * G), z(b * G)],
        }
    }
}

/// StyleTTS2 `TextEncoder` (embedding, 3 x [conv k5 -> LN -> LeakyReLU 0.2], BiLSTM).
struct TextEnc {
    emb: Vec<f32>, // [178, 512]
    /// (weight `[5*512 (tap-major), 512]` (empty in the SME back end), bias, packed weight +
    /// bias (SME), LN)
    convs: Vec<(Vec<f32>, Vec<f32>, Option<PackedB>, Ln)>,
    lstm: BiLstm,
}

const K: usize = 5;

impl TextEnc {
    fn load(w: &Weights) -> Result<Self> {
        let mut convs = Vec::new();
        for i in 0..3 {
            let p = format!("text_encoder.cnn.{i}.0");
            let (g, _) = tensor(w, &format!("{p}.weight_g"))?;
            let (v, vs) = tensor(w, &format!("{p}.weight_v"))?;
            ensure!(vs == [D_MODEL, D_MODEL, K], "unexpected conv shape {vs:?}");
            let (bias, _) = tensor(w, &format!("{p}.bias"))?;
            // Weight norm, w = v * (g / ||v||) with the norm over (in, k) per output channel.
            let mut wc = vec![0f32; K * D_MODEL * D_MODEL];
            for o in 0..D_MODEL {
                let vo = &v[o * D_MODEL * K..(o + 1) * D_MODEL * K];
                let norm = vo.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
                let scale = g[o] / norm;
                for c in 0..D_MODEL {
                    for j in 0..K {
                        wc[(j * D_MODEL + c) * D_MODEL + o] = vo[c * K + j] * scale;
                    }
                }
            }
            let packed = sme::available().then(|| PackedB::new(&wc, K * D_MODEL, D_MODEL, Some(&bias)));
            if packed.is_some() {
                wc = Vec::new();
            }
            convs.push((wc, bias, packed, Ln::load(w, &format!("text_encoder.cnn.{i}.1"), "gamma", "beta")?));
        }
        Ok(Self { emb: tensor(w, "text_encoder.embedding.weight")?.0, convs, lstm: BiLstm::load(w, "text_encoder.lstm")? })
    }

    /// Packed ids -> `t_en` channels-last `[N, 512]`.
    fn forward(&self, ids: &[i32], segs: &Segs, o: CpuOpts) -> Vec<f32> {
        let n = ids.len();
        let mut tm = std::time::Instant::now();
        let mut x = vec![0f32; n * D_MODEL];
        for (r, &id) in ids.iter().enumerate() {
            let id = id as usize;
            x[r * D_MODEL..(r + 1) * D_MODEL].copy_from_slice(&self.emb[id * D_MODEL..(id + 1) * D_MODEL]);
        }
        let kc = K * D_MODEL;
        let mut cols = vec![0f32; n * kc];
        for (wc, bias, packed, ln) in &self.convs {
            // im2col with zero padding at each utterance's own boundaries.
            for &(off, len) in segs {
                for t in 0..len {
                    let row = &mut cols[(off + t) * kc..(off + t + 1) * kc];
                    for j in 0..K {
                        let src = t as isize + j as isize - (K / 2) as isize;
                        let dst = &mut row[j * D_MODEL..(j + 1) * D_MODEL];
                        if src >= 0 && (src as usize) < len {
                            let s = off + src as usize;
                            dst.copy_from_slice(&x[s * D_MODEL..(s + 1) * D_MODEL]);
                        } else {
                            dst.fill(0.0);
                        }
                    }
                }
            }
            match packed {
                Some(p) => SCRATCH.with(|s| sme::gemm(&cols, n, kc, p, &mut x, &mut s.borrow_mut())),
                None => {
                    for r in 0..n {
                        x[r * D_MODEL..(r + 1) * D_MODEL].copy_from_slice(bias);
                    }
                    sgemm(Trans::No, Trans::No, n, D_MODEL, kc, 1.0, &cols, kc, wc, D_MODEL, 1.0, &mut x, D_MODEL);
                }
            }
            ln.apply(&mut x, 1e-5);
            for v in x.iter_mut() {
                if *v < 0.0 {
                    *v *= 0.2;
                }
            }
        }
        mark("text_enc.convs", &mut tm);
        self.lstm.forward(&x, segs, o.lstm_dir_threads, o.fast_cell)
    }
}

/// Execution knobs (for benchmarking; the defaults are the measured best).
#[derive(Clone, Copy, Debug)]
pub struct CpuOpts {
    /// Run the two LSTM directions on two threads.
    pub lstm_dir_threads: bool,
    /// Fused LSTM cell with the vectorised `cpu_math` exp/tanh (else vForce calls per gate).
    pub fast_cell: bool,
    /// Run the acoustic text encoder on its own thread, concurrently with ALBERT + durations.
    pub text_encoder_thread: bool,
    /// SME back end: threads in the predictor team (default 8; env `KOKORO_TEXT_TEAM`). The
    /// team runtime caps it by the P-core budget shared by concurrent callers.
    pub team: usize,
}

impl Default for CpuOpts {
    fn default() -> Self {
        let team = std::env::var("KOKORO_TEXT_TEAM").ok().and_then(|v| v.parse().ok()).unwrap_or(8usize).max(1);
        Self { lstm_dir_threads: true, text_encoder_thread: true, fast_cell: true, team }
    }
}

/// The CPU text side. Plain host memory only: `Send + Sync`.
pub struct CpuTextSide {
    albert: Albert,
    bert_encoder: Lin,
    /// DurationEncoder: (BiLSTM 640 -> 512, AdaLayerNorm fc 128 -> 2*512)
    dur_layers: Vec<(BiLstm, Lin)>,
    dur_lstm: BiLstm,
    dur_proj: Lin,
    text_enc: TextEnc,
    /// The F0/N predictor's shared BiLSTM (`predictor.shared`, 640 -> 2 x 256), see `f0n_lstm`.
    f0n_shared: BiLstm,
    pub opts: CpuOpts,
}

/// One utterance: token ids (with the leading/trailing 0), the full voice row `ref_s` (256
/// floats: `[..128]` decoder style, `[128..]` predictor style) and the speed.
#[derive(Clone, Copy)]
pub struct CpuItem<'a> {
    pub ids: &'a [i32],
    pub ref_s: &'a [f32],
    pub speed: f32,
}

/// An owned utterance for `spawn_pipeline` (host data only, so it can cross threads).
#[derive(Clone, Debug)]
pub struct CpuJob {
    pub ids: Vec<i32>,
    /// The full 256-float voice row (`voice_pack[n_phonemes - 1]`).
    pub ref_s: Vec<f32>,
    pub speed: f32,
}

impl CpuJob {
    pub fn item(&self) -> CpuItem<'_> {
        CpuItem { ids: &self.ids, ref_s: &self.ref_s, speed: self.speed }
    }
}

/// Intermediates for equivalence tests (channels-last, one utterance).
pub struct CpuDebug {
    pub bert_dur: Vec<f32>,        // [T, 768]
    pub d_en: Vec<f32>,            // [T, 512]
    pub x: Vec<f32>,               // [T, 512] predictor.lstm output
    pub duration_logits: Vec<f32>, // [T, 50]
}

/// CPU text-side result for one utterance (host memory; convert with `to_output`).
pub struct CpuTextOut {
    /// Frames per token: `round_half_even(sum(sigmoid(logits)) / speed).max(1)`.
    pub pred_dur: Vec<i32>,
    /// Pre-rounding durations.
    pub duration: Vec<f32>,
    /// DurationEncoder output `d`, channels-last `[T, 640]`.
    pub d: Vec<f32>,
    /// Text encoder output `t_en`, channels-last `[T, 512]`.
    pub t_en: Vec<f32>,
    pub debug: Option<CpuDebug>,
}

impl CpuTextOut {
    pub fn tokens(&self) -> usize {
        self.pred_dur.len()
    }

    /// `(en [640, F], asr [512, F])` in host memory, PyTorch layout, for the given durations.
    pub fn expand_host(&self, dur: &[i32]) -> (Vec<f32>, Vec<f32>, usize) {
        let idx = alignment_indices(dur);
        let f = idx.len();
        let gather = |x: &[f32], c: usize| {
            let mut y = vec![0f32; c * f];
            for (fi, &t) in idx.iter().enumerate() {
                let row = &x[t as usize * c..(t as usize + 1) * c];
                for (ch, &v) in row.iter().enumerate() {
                    y[ch * f + fi] = v;
                }
            }
            y
        };
        (gather(&self.d, D_CAT), gather(&self.t_en, D_MODEL), f)
    }

    /// `asr [512, F]` only (PyTorch layout), for the given durations.
    pub fn expand_asr_host(&self, dur: &[i32]) -> Vec<f32> {
        let idx = alignment_indices(dur);
        let f = idx.len();
        let mut y = vec![0f32; D_MODEL * f];
        for (fi, &t) in idx.iter().enumerate() {
            for (ch, &v) in self.t_en[t as usize * D_MODEL..(t as usize + 1) * D_MODEL].iter().enumerate() {
                y[ch * f + fi] = v;
            }
        }
        y
    }

    /// The MLX-side `TextSideOutput` (`en [1, 640, F]`, `asr [1, 512, F]`). Creates MLX arrays:
    /// call it on the thread that uses MLX.
    pub fn to_output(&self) -> TextSideOutput {
        self.to_output_with(&self.pred_dur)
    }

    pub fn to_output_with(&self, dur: &[i32]) -> TextSideOutput {
        let (en, asr, f) = self.expand_host(dur);
        let f = f as i32;
        TextSideOutput {
            pred_dur: self.pred_dur.clone(),
            en: Array::from_slice(&en, &[1, D_CAT as i32, f]),
            asr: Array::from_slice(&asr, &[1, D_MODEL as i32, f]),
        }
    }
}

/// Predictor outputs: (bert_dur, d_en, d, x, logits); the first two (and x) may be empty unless
/// intermediates are kept.
type PredOut = (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>);

impl CpuTextSide {
    /// Copies the weights out of MLX (call on the MLX thread, once).
    pub fn new(w: &Weights) -> Result<Self> {
        let mut dur_layers = Vec::new();
        for i in 0..3 {
            dur_layers.push((
                BiLstm::load(w, &format!("predictor.text_encoder.lstms.{}", 2 * i))?,
                Lin::load(w, &format!("predictor.text_encoder.lstms.{}.fc", 2 * i + 1))?.finish(),
            ));
        }
        let s = Self {
            albert: Albert::load(w)?,
            bert_encoder: Lin::load(w, "bert_encoder")?.finish(),
            dur_layers,
            dur_lstm: BiLstm::load(w, "predictor.lstm")?,
            dur_proj: Lin::load(w, "predictor.duration_proj.linear_layer")?.finish(),
            text_enc: TextEnc::load(w)?,
            f0n_shared: BiLstm::load(w, "predictor.shared")?,
            opts: CpuOpts::default(),
        };
        ensure!(s.dur_proj.o == DUR_BINS && s.bert_encoder.o == D_MODEL, "unexpected predictor shapes");
        ensure!(s.dur_lstm.input_dim() == D_CAT && s.f0n_shared.input_dim() == D_CAT, "unexpected LSTM input sizes");
        Ok(s)
    }

    /// The F0/N predictor's shared BiLSTM on the CPU for a batch of text-side results (the
    /// acoustic side then starts at `F0NPredictor::forward_shared`). Its input `en` is `d`
    /// expanded to frames by `pred_dur`, so the input projection runs per token and is gathered
    /// per frame (row for row the same arithmetic). The recurrences of the batch advance in
    /// lockstep, like the text side's own LSTMs. Returns `[F, 512]` (channels-last) per result.
    ///
    /// Why on the CPU: on the GPU this recurrence is one threadgroup per direction stepping
    /// through F frames (~18 us per step, 9 ms for a 12.5 s utterance) and measurably slowed
    /// the vocoder threads sharing the GPU; here it is a `[B, 256] x [256, 1024]` AMX product per
    /// step on a core that is otherwise idle (`docs/perf/ACOUSTIC_LOG.md`, round 2).
    pub fn f0n_lstm(&self, outs: &[&CpuTextOut]) -> Vec<Vec<f32>> {
        let mut segs = Vec::with_capacity(outs.len());
        let frames: usize = outs.iter().map(|o| o.pred_dur.iter().map(|&d| d.max(0) as usize).sum::<usize>()).sum();
        let mut xp = Vec::with_capacity(frames * 2 * G);
        for o in outs {
            let t = o.pred_dur.len();
            let xt = self.f0n_shared.project(&o.d, t); // [T, 2G]
            let idx = alignment_indices(&o.pred_dur);
            for &i in &idx {
                let i = i as usize;
                xp.extend_from_slice(&xt[i * 2 * G..(i + 1) * 2 * G]);
            }
            segs.push((xp.len() / (2 * G) - idx.len(), idx.len()));
        }
        let y = self.f0n_shared.recurrences(&xp, &segs, self.opts.lstm_dir_threads, self.opts.fast_cell);
        segs.iter().map(|&(o, l)| y[o * 2 * H..(o + l) * 2 * H].to_vec()).collect()
    }

    /// `f0n_lstm` from a frame-level input `en` `[F, 640]` (channels-last), one utterance.
    pub fn f0n_lstm_frames(&self, en: &[f32]) -> Vec<f32> {
        let f = en.len() / D_CAT;
        let xp = self.f0n_shared.project(en, f);
        self.f0n_shared.recurrences(&xp, &[(0, f)], self.opts.lstm_dir_threads, self.opts.fast_cell)
    }

    /// Per-stage wall time (ms) of one pass without the text-encoder / LSTM-direction threads
    /// (the SME predictor team keeps `opts.team` members; stages are timed on member 0).
    pub fn profile_stages(&self, item: CpuItem) -> Result<Vec<(&'static str, f64)>> {
        self.profile_stages_batch(&[item])
    }

    /// `profile_stages` for a packed batch.
    pub fn profile_stages_batch(&self, items: &[CpuItem]) -> Result<Vec<(&'static str, f64)>> {
        PROF.with(|p| *p.borrow_mut() = Some(Vec::new()));
        PROF_ON.with(|p| p.set(true));
        DIAG_ON.store(true, Relaxed);
        cpu_team::DIAG.store(true, Relaxed);
        let t = std::time::Instant::now();
        let r = self.run(items, false, CpuOpts { lstm_dir_threads: false, text_encoder_thread: false, ..self.opts });
        let total = t.elapsed().as_secs_f64() * 1e3;
        PROF_ON.with(|p| p.set(false));
        DIAG_ON.store(false, Relaxed);
        cpu_team::DIAG.store(false, Relaxed);
        r?;
        let mut v = PROF.with(|p| p.borrow_mut().take()).unwrap_or_default();
        v.push(("total", total));
        Ok(v)
    }

    /// Run the text side for `jobs` on a background thread, ahead of the consumer, so it
    /// overlaps GPU vocoding. Returns results **in job order**. Batches ramp 1, 2, 4, ...
    /// `max_batch` (the first result arrives after a single-utterance pass; later ones benefit
    /// from packed batching). At most `queue_depth` finished batches wait in the channel, which
    /// bounds memory and how far the worker runs ahead. Dropping the receiver stops the worker
    /// after its current batch. No MLX is used on the worker; call `CpuTextOut::to_output` on
    /// the MLX thread.
    pub fn spawn_pipeline(
        self: std::sync::Arc<Self>,
        jobs: Vec<CpuJob>,
        max_batch: usize,
        queue_depth: usize,
    ) -> std::sync::mpsc::Receiver<Result<CpuTextOut>> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<Result<CpuTextOut>>>(queue_depth.max(1));
        let (otx, orx) = std::sync::mpsc::sync_channel::<Result<CpuTextOut>>(max_batch.max(1));
        std::thread::Builder::new()
            .name("kokoro-text-cpu".into())
            .spawn(move || {
                let mut i = 0;
                let mut b = 1;
                while i < jobs.len() {
                    let end = (i + b).min(jobs.len());
                    let items: Vec<CpuItem> = jobs[i..end].iter().map(|j| j.item()).collect();
                    let res = match self.forward_batch(&items) {
                        Ok(v) => v.into_iter().map(Ok).collect(),
                        Err(e) => vec![Err(e)],
                    };
                    if tx.send(res).is_err() {
                        return;
                    }
                    i = end;
                    b = (b * 2).min(max_batch.max(1));
                }
            })
            .expect("spawn text-side worker");
        // Flatten batches into an in-order stream of single results.
        std::thread::Builder::new()
            .name("kokoro-text-cpu-flatten".into())
            .spawn(move || {
                for batch in rx {
                    for r in batch {
                        if otx.send(r).is_err() {
                            return;
                        }
                    }
                }
            })
            .expect("spawn text-side flattener");
        orx
    }

    /// One utterance.
    pub fn forward(&self, ids: &[i32], ref_s: &[f32], speed: f32) -> Result<CpuTextOut> {
        Ok(self.forward_batch(&[CpuItem { ids, ref_s, speed }])?.pop().context("empty batch")?)
    }

    /// Several utterances at once (any lengths, any order; packed, no padding). Results equal
    /// running each alone (bit for bit).
    pub fn forward_batch(&self, items: &[CpuItem]) -> Result<Vec<CpuTextOut>> {
        self.run(items, false, self.opts)
    }

    /// As `forward_batch`, also returning intermediates.
    pub fn forward_batch_debug(&self, items: &[CpuItem]) -> Result<Vec<CpuTextOut>> {
        self.run(items, true, self.opts)
    }

    fn run(&self, items: &[CpuItem], keep: bool, opts: CpuOpts) -> Result<Vec<CpuTextOut>> {
        let mut segs = Vec::with_capacity(items.len());
        let mut ids = Vec::new();
        for it in items {
            ensure!(!it.ids.is_empty(), "empty input");
            ensure!(it.ids.len() <= MAX_POS, "input of {} tokens exceeds {MAX_POS}", it.ids.len());
            ensure!(it.ref_s.len() == 2 * STYLE, "ref_s must have 256 values, got {}", it.ref_s.len());
            crate::duration::check_speed(it.speed)?;
            ensure!(it.ids.iter().all(|&i| i >= 0 && (i as usize) < self.text_enc.emb.len() / D_MODEL), "token id out of range");
            segs.push((ids.len(), it.ids.len()));
            ids.extend_from_slice(it.ids);
        }
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let predictor = || {
            if sme::available() {
                self.predictor_sme(&ids, &segs, items, keep, opts)
            } else {
                self.predictor(&ids, &segs, items, keep, opts)
            }
        };
        let (pred, t_en) = if opts.text_encoder_thread {
            std::thread::scope(|sc| {
                let te = std::thread::Builder::new()
                    .name("kokoro-text-enc".into())
                    .spawn_scoped(sc, || {
                        cpu_team::set_interactive_qos();
                        self.text_enc.forward(&ids, &segs, opts)
                    })
                    .expect("spawn text encoder thread");
                let pred = predictor();
                (pred, te.join().expect("text encoder thread"))
            })
        } else {
            (predictor(), self.text_enc.forward(&ids, &segs, opts))
        };
        let (bert, d_en, d, x, logits) = pred;
        let mut outs = Vec::with_capacity(items.len());
        for (&(off, len), it) in segs.iter().zip(items) {
            let mut duration = Vec::with_capacity(len);
            for r in off..off + len {
                let s: f64 = logits[r * DUR_BINS..(r + 1) * DUR_BINS].iter().map(|&l| (1.0 / (1.0 + (-l).exp())) as f64).sum();
                duration.push(s as f32 / it.speed);
            }
            let pred_dur = crate::duration::round_durations(&duration)?;
            let sl = |a: &[f32], c: usize| a[off * c..(off + len) * c].to_vec();
            outs.push(CpuTextOut {
                pred_dur,
                duration,
                d: sl(&d, D_CAT),
                t_en: sl(&t_en, D_MODEL),
                debug: keep.then(|| CpuDebug {
                    bert_dur: sl(&bert, ALBERT_HID),
                    d_en: sl(&d_en, D_MODEL),
                    x: sl(&x, 2 * H),
                    duration_logits: sl(&logits, DUR_BINS),
                }),
            });
        }
        Ok(outs)
    }

    /// ALBERT -> bert_encoder -> DurationEncoder -> LSTM -> duration_proj, packed (Accelerate
    /// back end). Returns (bert_dur, d_en, d, x, logits); the first two are empty unless `keep`.
    fn predictor(&self, ids: &[i32], segs: &Segs, items: &[CpuItem], keep: bool, o: CpuOpts) -> PredOut {
        let n = ids.len();
        let bert = self.albert.forward(ids, segs);
        let d_en = self.bert_encoder.forward(&bert, n);
        // x = cat(d_en, s) per row.
        let cat = |y: &[f32]| {
            let mut x = vec![0f32; n * D_CAT];
            for (&(off, len), it) in segs.iter().zip(items) {
                let s = &it.ref_s[STYLE..];
                for r in off..off + len {
                    x[r * D_CAT..r * D_CAT + D_MODEL].copy_from_slice(&y[r * D_MODEL..(r + 1) * D_MODEL]);
                    x[r * D_CAT + D_MODEL..(r + 1) * D_CAT].copy_from_slice(s);
                }
            }
            x
        };
        let mut x = cat(&d_en);
        for (lstm, fc) in &self.dur_layers {
            let mut y = lstm.forward(&x, segs, o.lstm_dir_threads, o.fast_cell); // [N, 512]
            for (&(off, len), it) in segs.iter().zip(items) {
                let gb = fc.forward(&it.ref_s[STYLE..], 1); // [1024] = gamma | beta
                let (gamma, beta) = gb.split_at(D_MODEL);
                let blk = &mut y[off * D_MODEL..(off + len) * D_MODEL];
                layer_norm(blk, D_MODEL, None, None, 1e-5);
                for row in blk.chunks_exact_mut(D_MODEL) {
                    for k in 0..D_MODEL {
                        row[k] = row[k] * (gamma[k] + 1.0) + beta[k];
                    }
                }
            }
            x = cat(&y);
        }
        let xl = self.dur_lstm.forward(&x, segs, o.lstm_dir_threads, o.fast_cell);
        let logits = self.dur_proj.forward(&xl, n);
        if keep {
            (bert, d_en, x, xl, logits)
        } else {
            (Vec::new(), Vec::new(), x, Vec::new(), logits)
        }
    }

    /// The same predictor on the SME back end, as a team program (see the module docs).
    fn predictor_sme(&self, ids: &[i32], segs: &Segs, items: &[CpuItem], keep: bool, o: CpuOpts) -> PredOut {
        let n = ids.len();
        let nb = n.div_ceil(MR);
        let al = &self.albert;
        let mut tm = std::time::Instant::now();
        let mut bufs = PredBufs::new(n, segs.len());
        // Embeddings + mapping_in (small: K = 128), on this thread.
        {
            let e = al.embed(ids, segs);
            SCRATCH.with(|s| sme::gemm(&e, n, ALBERT_EMB, al.mapping_in.packed(), &mut bufs.h, &mut s.borrow_mut()));
            sme::pack_a(&bufs.h, ALBERT_HID, n, ALBERT_HID, &mut bufs.ph);
        }
        // Row -> utterance, and the AdaLN (gamma | beta) per layer and utterance.
        let mut row_utt = vec![0usize; n];
        for (u, &(off, len)) in segs.iter().enumerate() {
            row_utt[off..off + len].fill(u);
        }
        let gb: Vec<Vec<Vec<f32>>> = self.dur_layers.iter().map(|(_, fc)| items.iter().map(|it| fc.forward(&it.ref_s[STYLE..], 1)).collect()).collect();
        mark("albert.embed", &mut tm);
        // Attention tasks: (offset, length, head, first query row, query rows, kv offset). When
        // an utterance has several query chunks, its heads' K^T / V are packed once per layer
        // into `kv` (phase of its own) and shared by the chunks.
        let shared_kv = segs.iter().any(|s| s.1 > ATTN_ROWS);
        let mut tasks: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
        let mut kv_tasks: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        let mut kv_len = 0;
        for &(off, len) in segs {
            for hd in 0..HEADS {
                if shared_kv {
                    // one packing task per 64-key panel
                    for jp in 0..len.div_ceil(sme::NR) {
                        kv_tasks.push((off, len, hd, kv_len, jp));
                    }
                }
                // Chunks of ATTN_ROWS query rows, except that a head's first chunk has 32, 64,
                // 96 or 128 rows by head: equal tasks kept a cluster's members in step, all
                // on the shared SME unit at once and then all on NEON (log, round 4b).
                let mut q0 = 0;
                let mut first = if len > ATTN_ROWS { MR * 2 * (1 + hd % 4) } else { ATTN_ROWS };
                while q0 < len {
                    let qn = first.min(len - q0);
                    tasks.push((off, len, hd, q0, qn, kv_len));
                    q0 += qn;
                    first = ATTN_ROWS;
                }
                if shared_kv {
                    let (nk, nv) = attn_kv_len(len);
                    kv_len += nk + nv;
                }
            }
        }
        let mut kv = vec![0f32; kv_len];
        let kvb = Buf::new(&mut kv);
        let b = PredBufsPtr::new(&mut bufs);
        // LSTM rows: utterances by decreasing length (stable), as in `recurrence`.
        let mut order: Vec<usize> = (0..segs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(segs[i].1));
        // FFN panel q finished for layer l: ffn_ready[q] == l + 1.
        let ffn_ready: Vec<std::sync::atomic::AtomicUsize> = (0..al.ffn.packed().panels()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect();
        assert!(ffn_ready.len() % 2 == 0, "FFN panels");
        let (row_utt, gb, tasks, order, kv_tasks, ffn_ready) = (&row_utt, &gb, &tasks, &order, &kv_tasks, &ffn_ready);
        cpu_team::run(o.team, |mem| {
            let mut tm = std::time::Instant::now();
            let mut sc = AttnScratch::default();
            // ---- ALBERT, 12 applications of the shared layer
            for layer in 0..12 {
                team_gemm(mem, b.ph, n, al.qkv.packed(), b.qkv);
                mark("albert.qkv", &mut tm);
                if shared_kv {
                    mem.par_for(kv_tasks.len(), false, |t| {
                        let (off, len, hd, ko, jp) = kv_tasks[t];
                        let (nk, _) = attn_kv_len(len);
                        let pk = ko + jp * HEAD_DIM * sme::NR..ko + (jp + 1) * HEAD_DIM * sme::NR;
                        let pv = ko + nk + jp * sme::NR * HEAD_DIM..ko + nk + (jp * sme::NR + sme::NR).min(len) * HEAD_DIM;
                        // SAFETY: qkv is only read in this phase; each task writes its own
                        // disjoint parts of kv (panel jp of the (utterance, head)'s K^T, and
                        // the V rows of its 64 keys).
                        unsafe { attn_pack_kv_panels(b.qkv.get(), off, len, hd, jp..jp + 1, kvb.part(pk), kvb.part(pv)) };
                    });
                }
                // Members on the E cluster take attention tasks too, while > 16 are left in
                // their half (log, round 4b).
                mem.par_for_e(tasks.len(), false, 16, |t| {
                    let (off, len, hd, q0, qn, ko) = tasks[t];
                    let t0 = diag_on().then(std::time::Instant::now);
                    // SAFETY: qkv and kv are only read in this phase; each task writes its own
                    // (rows, head) block of ctx.
                    unsafe {
                        if shared_kv {
                            let (nk, nv) = attn_kv_len(len);
                            let kv = &kvb.get()[ko..ko + nk + nv];
                            attn_chunk_sme(b.qkv.get(), off, len, hd, q0, qn, &kv[..nk], &kv[nk..], b.ctx.out(), &mut sc);
                        } else {
                            attn_head_sme(b.qkv.get(), off, len, hd, q0, qn, b.ctx.out(), &mut sc);
                        }
                    }
                    if let Some(t0) = t0 {
                        ATTN_DIAG[0].fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
                        ATTN_DIAG[1].fetch_add(1, Relaxed);
                    }
                });
                mark("albert.attention", &mut tm);
                mem.par_for(nb, false, |blk| {
                    let (r0, rows) = block_rows(n, blk);
                    let kb = ALBERT_HID * MR;
                    // SAFETY: ctx is only read in this phase; block blk of pctx is written only
                    // by the member that claimed it.
                    unsafe { sme::pack_block(&b.ctx.get()[r0 * ALBERT_HID..], ALBERT_HID, rows, ALBERT_HID, b.pctx.part(blk * kb..(blk + 1) * kb), MR) };
                });
                mark("albert.pack", &mut tm);
                team_gemm(mem, b.pctx, n, al.dense.packed(), b.a);
                mark("albert.dense", &mut tm);
                mem.par_for(nb, false, |blk| {
                    let (r0, rows) = block_rows(n, blk);
                    let kb = ALBERT_HID * MR;
                    // SAFETY: h is only read in this phase; rows [r0, r0 + rows) of a and block
                    // blk of pa belong to the member that claimed blk.
                    unsafe {
                        let a = b.a.part(r0 * ALBERT_HID..(r0 + rows) * ALBERT_HID);
                        add_into(a, &b.h.get()[r0 * ALBERT_HID..(r0 + rows) * ALBERT_HID]);
                        al.attn_ln.apply(a, 1e-12);
                        sme::pack_block(a, ALBERT_HID, rows, ALBERT_HID, b.pa.part(blk * kb..(blk + 1) * kb), MR);
                    }
                });
                mark("albert.ln", &mut tm);
                // FFN panels on the SME unit and GELU on NEON as separate tasks, interleaved per
                // affine half (`ffn_task`: a panel's GELU is queued a few panels after it, so it
                // runs while the unit works on later panels). A GELU task waits for its panel
                // (`ffn_ready`). Running GELU right after each panel, the members of a cluster fell
                // into step (all SME, then all GELU with the unit idle): GELU cost 1.3 ms of the
                // 6.9 ms FFN phase at T=510 (log, round 4b).
                let ffn = al.ffn.packed();
                let np = ffn.panels();
                let gen = layer + 1;
                mem.par_for(2 * np, true, |t| {
                    let half = np / 2;
                    let (gelu, j) = ffn_task(t % np, half);
                    let q = (t / np) * half + j;
                    if !gelu {
                        // SAFETY: pa is only read; panel q's columns of every block of pf are
                        // written only by this task (and later its GELU task, which waits for
                        // the release below).
                        unsafe { sme::gemm_panel_packed(b.pa.get(), n, ffn, q, b.pf.out()) };
                        ffn_ready[q].store(gen, std::sync::atomic::Ordering::Release);
                    } else {
                        while ffn_ready[q].load(std::sync::atomic::Ordering::Acquire) != gen {
                            std::hint::spin_loop();
                        }
                        for blk in 0..nb {
                            let s = blk * FFN * MR + q * sme::NR * MR;
                            // SAFETY: panel q's SME task has completed (acquire above) and
                            // nobody else touches panel q's columns in this phase.
                            cpu_math::neon::gelu_slice(unsafe { b.pf.part(s..s + sme::NR * MR) });
                        }
                    }
                });
                mark("albert.ffn", &mut tm);
                team_gemm(mem, b.pf, n, al.ffn_out.packed(), b.o);
                mark("albert.ffn_out", &mut tm);
                mem.par_for(nb, false, |blk| {
                    let (r0, rows) = block_rows(n, blk);
                    let kb = ALBERT_HID * MR;
                    let rr = r0 * ALBERT_HID..(r0 + rows) * ALBERT_HID;
                    // SAFETY: o and a are only read in this phase; rows of h and block blk of ph
                    // belong to the member that claimed blk.
                    unsafe {
                        let h = b.h.part(rr.clone());
                        h.copy_from_slice(&b.o.get()[rr.clone()]);
                        for (x, y) in h.iter_mut().zip(&b.a.get()[rr]) {
                            *x += *y;
                        }
                        al.full_ln.apply(h, 1e-12);
                        sme::pack_block(h, ALBERT_HID, rows, ALBERT_HID, b.ph.part(blk * kb..(blk + 1) * kb), MR);
                    }
                });
                mark("albert.ln", &mut tm);
            }
            // ---- bert_encoder, x = cat(d_en, s)
            team_gemm(mem, b.ph, n, self.bert_encoder.packed(), b.d_en);
            mem.par_for(nb, false, |blk| {
                let (r0, rows) = block_rows(n, blk);
                // SAFETY: d_en is only read; rows of x and block blk of px belong to the
                // claiming member.
                unsafe {
                    let x = b.x.part(r0 * D_CAT..(r0 + rows) * D_CAT);
                    let d_en = b.d_en.get();
                    for i in 0..rows {
                        let r = r0 + i;
                        x[i * D_CAT..i * D_CAT + D_MODEL].copy_from_slice(&d_en[r * D_MODEL..(r + 1) * D_MODEL]);
                        x[i * D_CAT + D_MODEL..(i + 1) * D_CAT].copy_from_slice(&items[row_utt[r]].ref_s[STYLE..]);
                    }
                    sme::pack_block(x, D_CAT, rows, D_CAT, b.px.part(blk * D_CAT * MR..(blk + 1) * D_CAT * MR), MR);
                }
            });
            mark("bert_encoder", &mut tm);
            // ---- DurationEncoder: 3 x (BiLSTM, AdaLN), then the duration LSTM
            let mut lsc = LstmScratch::default();
            for (li, (lstm, _)) in self.dur_layers.iter().enumerate() {
                lstm_team(mem, lstm, b.px, n, segs, order, &b, &mut lsc);
                mark("lstm", &mut tm);
                mem.par_for(nb, false, |blk| {
                    let (r0, rows) = block_rows(n, blk);
                    // SAFETY: y is only read; rows of x and block blk of px belong to the
                    // claiming member.
                    unsafe {
                        let x = b.x.part(r0 * D_CAT..(r0 + rows) * D_CAT);
                        let (yf, yb) = (b.y[0].get(), b.y[1].get());
                        for i in 0..rows {
                            let r = r0 + i;
                            let u = row_utt[r];
                            let row = &mut x[i * D_CAT..(i + 1) * D_CAT];
                            row[..H].copy_from_slice(&yf[r * H..(r + 1) * H]);
                            row[H..D_MODEL].copy_from_slice(&yb[r * H..(r + 1) * H]);
                            let (gamma, beta) = gb[li][u].split_at(D_MODEL);
                            layer_norm_rows(&mut row[..D_MODEL], D_MODEL, None, None, 1e-5);
                            for k in 0..D_MODEL {
                                row[k] = row[k] * (gamma[k] + 1.0) + beta[k];
                            }
                            row[D_MODEL..].copy_from_slice(&items[u].ref_s[STYLE..]);
                        }
                        sme::pack_block(x, D_CAT, rows, D_CAT, b.px.part(blk * D_CAT * MR..(blk + 1) * D_CAT * MR), MR);
                    }
                });
                mark("adaln", &mut tm);
            }
            lstm_team(mem, &self.dur_lstm, b.px, n, segs, order, &b, &mut lsc);
            mark("lstm", &mut tm);
            mem.par_for(nb, false, |blk| {
                let (r0, rows) = block_rows(n, blk);
                // SAFETY: y is only read; rows of xl and block blk of pxl belong to the claiming
                // member.
                unsafe {
                    let xl = b.xl.part(r0 * 2 * H..(r0 + rows) * 2 * H);
                    let (yf, yb) = (b.y[0].get(), b.y[1].get());
                    for i in 0..rows {
                        let r = r0 + i;
                        xl[i * 2 * H..i * 2 * H + H].copy_from_slice(&yf[r * H..(r + 1) * H]);
                        xl[i * 2 * H + H..(i + 1) * 2 * H].copy_from_slice(&yb[r * H..(r + 1) * H]);
                    }
                    sme::pack_block(xl, 2 * H, rows, 2 * H, b.pxl.part(blk * 2 * H * MR..(blk + 1) * 2 * H * MR), MR);
                }
            });
            if mem.id == 0 {
                let p = self.dur_proj.packed();
                // SAFETY: after the barrier that ended the previous phase only member 0 touches
                // pxl and logits, and the team ends right after this.
                unsafe { sme::gemm_cols(b.pxl.get(), n, p, 0..p.panels(), b.logits.out(), DUR_BINS, false) };
                mark("dur_proj", &mut tm);
            }
        });
        let PredBufs { h, d_en, x, xl, logits, .. } = bufs;
        if keep {
            (h, d_en, x, xl, logits)
        } else {
            (Vec::new(), Vec::new(), x, Vec::new(), logits)
        }
    }
}

/// `Buf` views of `PredBufs` (copyable into every member's closure).
#[derive(Clone, Copy)]
struct PredBufsPtr {
    h: Buf,
    ph: Buf,
    qkv: Buf,
    ctx: Buf,
    pctx: Buf,
    a: Buf,
    pa: Buf,
    pf: Buf,
    o: Buf,
    d_en: Buf,
    x: Buf,
    px: Buf,
    y: [Buf; 2],
    xl: Buf,
    pxl: Buf,
    logits: Buf,
    xg: [Buf; 2],
    hs: [Buf; 2],
    cs: [Buf; 2],
    sg: [Buf; 2],
}

impl PredBufsPtr {
    fn new(b: &mut PredBufs) -> Self {
        Self {
            h: Buf::new(&mut b.h),
            ph: Buf::new(&mut b.ph),
            qkv: Buf::new(&mut b.qkv),
            ctx: Buf::new(&mut b.ctx),
            pctx: Buf::new(&mut b.pctx),
            a: Buf::new(&mut b.a),
            pa: Buf::new(&mut b.pa),
            pf: Buf::new(&mut b.pf),
            o: Buf::new(&mut b.o),
            d_en: Buf::new(&mut b.d_en),
            x: Buf::new(&mut b.x),
            px: Buf::new(&mut b.px),
            y: [Buf::new(&mut b.y[0]), Buf::new(&mut b.y[1])],
            xl: Buf::new(&mut b.xl),
            pxl: Buf::new(&mut b.pxl),
            logits: Buf::new(&mut b.logits),
            xg: [Buf::new(&mut b.xg[0]), Buf::new(&mut b.xg[1])],
            hs: [Buf::new(&mut b.hs[0]), Buf::new(&mut b.hs[1])],
            cs: [Buf::new(&mut b.cs[0]), Buf::new(&mut b.cs[1])],
            sg: [Buf::new(&mut b.sg[0]), Buf::new(&mut b.sg[1])],
        }
    }
}

/// Lockstep steps between two `Member::epoch` checks of where the members run.
const LSTM_EPOCH: usize = 64;
/// One member's share of a lockstep LSTM step (see `lstm_plan`).
#[derive(Default, Clone, PartialEq, Debug)]
struct LstmWork {
    /// The members this one exchanges state with (`Member::sync_with`): its cluster's.
    set: u64,
    /// The member running the SME share of this member's cluster.
    issuer: usize,
    /// `(direction, ng)`: the last `ng` groups of the direction on the SME unit (`gemv_tail`).
    sme: Vec<(usize, usize)>,
    /// `(direction, group)`: cells of groups whose product the issuer computed.
    sme_cells: Vec<(usize, usize)>,
    /// `(direction, group)` on NEON (`gemm_rows_x64`).
    neon: Vec<(usize, usize)>,
}

/// Cost model of a lockstep step with `r` active rows, us (measured in the team, log round
/// 4b). `s` groups (64 KB of W_hh, 16 units each) on the SME unit: one row streams at ~400 GB/s
/// (`gemv_tail`); several rows take 1024 FMOPAs per group per 16 rows (`kernel_panels`), with
/// the 64 KB of weights per group streamed from L2 at ~140 GB/s next to the NEON helpers.
fn lstm_cost_sme(s: usize, r: usize) -> f32 {
    if r == 1 {
        0.16 * s as f32
    } else {
        0.45 * (s * r.div_ceil(MR)) as f32
    }
}
/// `k` groups on one NEON core: one row is bound by L1 (up to two groups = 128 KB) or L2
/// bandwidth, several rows by the FMA rate of the 4-row kernel.
fn lstm_cost_neon(k: usize, r: usize) -> f32 {
    if r > 1 {
        0.23 * (k * r) as f32
    } else if k <= 2 {
        0.55 * k as f32
    } else {
        0.85 * k as f32
    }
}
/// Cells of `k` groups (16 units each) for `r` rows.
fn lstm_cost_cells(k: usize, r: usize) -> f32 {
    0.05 * (k * r) as f32
}

/// `KOKORO_LSTM_S`: fixed SME groups per direction (experiments only).
fn lstm_s_override() -> Option<usize> {
    static V: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("KOKORO_LSTM_S").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v.min(NG)))
}

/// Splits the groups of both directions among the members for one lockstep step. `clusters[i]`
/// is member i's cluster at the start of the epoch (0/1: P clusters, 2: E). Members on E take
/// nothing (they would hold up every step). Direction d goes to the members on P cluster d
/// (both to one cluster if the other has none; to member 0 if all are on E). Within a cluster,
/// its lowest member computes the last groups of each of its directions on the cluster's SME
/// unit and the others split the remaining groups on NEON (for one row the SME unit and the
/// NEON cores draw on the cluster's L2 bandwidth side by side; for several rows FMOPA tiles do
/// 16 rows at once) and the SME groups' cells; the split comes from a small cost model. Every
/// member computes the same plan from the same inputs, and every group is assigned exactly once.
fn lstm_plan(clusters: &[u8], rows: usize, id: usize, out: &mut LstmWork) {
    out.sme.clear();
    out.sme_cells.clear();
    out.neon.clear();
    out.set = 0;
    out.issuer = 0;
    let mut sets: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for (i, &c) in clusters.iter().enumerate() {
        if c < 2 {
            sets[c as usize].push(i);
        }
    }
    if sets[0].is_empty() && sets[1].is_empty() {
        sets[0].push(0);
    }
    let assign: [(&[usize], &[usize]); 2] = if sets[0].is_empty() || sets[1].is_empty() {
        let s: &[usize] = if sets[0].is_empty() { &sets[1] } else { &sets[0] };
        [(s, &[0, 1]), (&[], &[])]
    } else {
        [(&sets[0], &[0]), (&sets[1], &[1])]
    };
    for (set, dirs) in assign {
        let Some(pos) = set.iter().position(|&m| m == id) else { continue };
        out.set = set.iter().fold(0u64, |a, &m| if m < 64 { a | 1 << m } else { a });
        out.issuer = set[0];
        let helpers = set.len() - 1;
        let nd = dirs.len();
        // SME groups per direction: the helpers' own groups (product and cell) run alongside
        // the SME share, whose cells they split once it is posted.
        let s = if helpers == 0 {
            NG
        } else if let Some(v) = lstm_s_override() {
            v
        } else {
            let cost = |s: usize| {
                let kh = (nd * (NG - s)).div_ceil(helpers);
                let own = lstm_cost_neon(kh, rows) + lstm_cost_cells(kh, rows);
                lstm_cost_sme(nd * s, rows).max(own) + lstm_cost_cells((nd * s).div_ceil(helpers), rows)
            };
            (0..=NG).min_by(|&a, &b| cost(a).partial_cmp(&cost(b)).unwrap()).unwrap()
        };
        if s > 0 && pos == 0 {
            out.sme.extend(dirs.iter().map(|&d| (d, s)));
        }
        // The cells of the SME groups go to the helpers (the issuer's product finishes last).
        let sme_groups: Vec<(usize, usize)> = dirs.iter().flat_map(|&d| (NG - s..NG).map(move |g| (d, g))).collect();
        let (cw, ck) = if helpers > 0 { (helpers, pos.wrapping_sub(1)) } else { (1, pos) };
        if ck < cw {
            out.sme_cells.extend_from_slice(&sme_groups[sme_groups.len() * ck / cw..sme_groups.len() * (ck + 1) / cw]);
        }
        let rest: Vec<(usize, usize)> = dirs.iter().flat_map(|&d| (0..NG - s).map(move |g| (d, g))).collect();
        let (workers, k) = if s > 0 { (helpers, pos.wrapping_sub(1)) } else { (set.len(), pos) };
        if workers > 0 && k < workers {
            out.neon.extend_from_slice(&rest[rest.len() * k / workers..rest.len() * (k + 1) / workers]);
        }
    }
}

/// One BiLSTM as a team program. Input projections of both directions as one team GEMM phase
/// (from the packed input `px` into `b.xg`), then both directions' recurrences in lockstep over
/// the whole team, one `Member::sync` per time step. Each direction's 256 hidden units are 16
/// groups of 16; per step every group's recurrent product (all four gates, `h @ W_hh` for the
/// active rows) and cell is computed by one member as planned by `lstm_plan`: direction d on
/// P cluster d, its SME unit streaming most of the weights while the cluster's other cores take
/// the rest on NEON. One core streaming a direction's whole 1 MB W_hh from L2 per step took
/// ~3.3 us with the cell (round 4); see the log (round 4b) for the split's numbers. Writes
/// `b.y[d]` (`[N, H]`, natural time order). Rows are the utterances in `order` (decreasing
/// length); a row leaves the step once its utterance has ended, so packed batches advance
/// exactly like `recurrence`. Results do not depend on the plan: SME and NEON kernels compute
/// every element as the same FMA chain.
#[allow(clippy::too_many_arguments)]
fn lstm_team(mem: &Member, lstm: &BiLstm, px: Buf, n: usize, segs: &Segs, order: &[usize], b: &PredBufsPtr, sc: &mut LstmScratch) {
    let p = lstm.wih_p.as_ref().expect("SME LSTM weights");
    let wg = lstm.whh_g.as_ref().expect("SME LSTM weights");
    let wi = lstm.whh_i.as_ref().expect("SME LSTM weights");
    let nb = segs.len();
    let maxlen = segs.iter().map(|s| s.1).max().unwrap_or(0);
    let t0 = std::time::Instant::now();
    if mem.id == 0 {
        // SAFETY: nobody reads or writes the states during this phase (the previous LSTM ended
        // with a `sync`, the recurrences below start after the `par_for` barrier).
        unsafe {
            for d in 0..2 {
                b.hs[d].part(0..b.hs[d].len).fill(0.0);
                b.cs[d].part(0..b.cs[d].len).fill(0.0);
            }
        }
    }
    let np = p[0].panels();
    mem.par_for(2 * np, true, |t| {
        let (d, q) = (t / np, t % np);
        // SAFETY: px is only read in this phase; panel q's columns of xg[d] are written only by
        // the member that claimed task t.
        unsafe { sme::gemm_cols(px.get(), n, &p[d], q..q + 1, b.xg[d].out(), G, false) };
    });
    let t1 = std::time::Instant::now();
    sc.acc.resize(nb * 4 * UG, 0.0);
    let mut clusters = [2u8; 64];
    let mut active = nb;
    let mut planned = usize::MAX;
    for s in 0..maxlen {
        if s % LSTM_EPOCH == 0 {
            clusters = mem.epoch();
            planned = usize::MAX;
        }
        while active > 0 && segs[order[active - 1]].1 <= s {
            active -= 1;
        }
        if planned != active {
            lstm_plan(&clusters[..mem.size().min(64)], active, mem.id, &mut sc.work);
            planned = active;
        }
        let tc = diag_on().then(std::time::Instant::now);
        // SAFETY (all accesses below): xg[d] is only read during the recurrence. The hidden
        // state is double buffered: step s reads half s % 2 (complete: written before the last
        // `sync`) and writes half (s + 1) % 2, which nobody reads until after the next `sync`,
        // and which was last read at step s - 1, before the last `sync`. Each member writes only
        // the columns [16 g, 16 g + 16) of its own groups (d, g) in the states and in y[d], for
        // the active rows; the plan assigns each group to exactly one member, and changes only
        // across a `sync`. All offsets are in bounds: rows < nb (hs: 2 nb H, cs: nb H floats),
        // time rows off + t < n (xg: n G, y: n H floats), groups < NG (weights: NG H 64 floats).
        unsafe {
            let cell = |d: usize, g: usize, acc: *const f32, stride: usize| {
                let hout = b.hs[d].ptr.add(((s + 1) % 2) * nb * H);
                for (r, &u) in order[..active].iter().enumerate() {
                    let (off, len) = segs[u];
                    let t = if d == 0 { s } else { len - 1 - s };
                    let x = b.xg[d].ptr.add((off + t) * G + UG * g);
                    let hr = hout.add(r * H + UG * g);
                    cpu_math::neon::lstm_cell16(x, H, acc.add(r * stride), b.cs[d].ptr.add(r * H + UG * g), hr);
                    std::ptr::copy_nonoverlapping(hr, b.y[d].ptr.add((off + t) * H + UG * g), UG);
                }
            };
            // The SME share (groups NG - ng .. NG) into the shared gates buffer sg[d] (`[nb][G]`),
            // read by the members with `sme_cells` after the `post` (nobody reads it during this
            // write: the readers of step s - 1 finished before the last `sync`). One row streams
            // the weights (`gemv_tail`); several rows use FMOPA tiles (`kernel`, A = the rows'
            // hidden states packed, B = the interleaved weights, 64 columns per group).
            for &(d, ng) in &sc.work.sme {
                let hin = b.hs[d].ptr.add((s % 2) * nb * H);
                if active == 1 {
                    // SAFETY (kernel call): h row 0 is H floats of hs[d]; wi[d] is H rows of
                    // NG * 64 = 1024 floats; sg[d] holds nb * G >= 1024 floats; 1 <= ng <= NG.
                    sme::gemv_tail(hin, wi[d].as_ptr(), NG * 4 * UG, H, ng, b.sg[d].ptr);
                } else {
                    sme::pack_a(std::slice::from_raw_parts(hin, active * H), H, active, H, &mut sc.pa);
                    let nblk = active.div_ceil(MR);
                    if nblk == 1 {
                        // SAFETY (kernel call): A: one block of H x 16 in pa; B: groups NG - ng .. NG of the grouped
                        // weights ([H][64] each, contiguous); C: rows r < active of sg[d] (G
                        // floats apart), columns 64 g .. 64 g + 64 < G. SME2 is available (SME
                        // back end).
                        let g0 = NG - ng;
                        sme::kernel_panels(sc.pa.as_ptr(), wg[d].as_ptr().add(g0 * H * 4 * UG), 4 * UG, H * 4 * UG, H, b.sg[d].ptr.add(g0 * 4 * UG), G, 4 * UG, ng, active);
                    } else {
                        for g in NG - ng..NG {
                            // SAFETY (kernel call): as above, nblk blocks of rows (pa holds
                            // nblk * H * 16 floats; sg[d] rows r < active <= nb).
                            sme::kernel(
                                sc.pa.as_ptr(),
                                H * MR,
                                wg[d].as_ptr().add(g * H * 4 * UG),
                                4 * UG,
                                H,
                                b.sg[d].ptr.add(g * 4 * UG),
                                G,
                                MR * G,
                                nblk,
                                active - (nblk - 1) * MR,
                                4 * UG,
                                std::ptr::null(),
                                sme::Store::Rows,
                            );
                        }
                    }
                }
            }
            if !sc.work.sme.is_empty() {
                mem.post();
            }
            for &(d, g) in &sc.work.neon {
                let hin = b.hs[d].ptr.add((s % 2) * nb * H);
                cpu_math::neon::gemm_rows_x64(hin, H, active, wg[d].as_ptr().add(g * H * 4 * UG), H, sc.acc.as_mut_ptr());
                cell(d, g, sc.acc.as_ptr(), 4 * UG);
            }
            if !sc.work.sme_cells.is_empty() {
                mem.wait_post(sc.work.issuer);
                for &(d, g) in &sc.work.sme_cells {
                    cell(d, g, b.sg[d].ptr.add(g * 4 * UG), G);
                }
            }
        }
        if let Some(tc) = tc {
            let k = if sc.work.sme.is_empty() { 6 } else { 4 };
            LSTM_DIAG[k].fetch_add(tc.elapsed().as_nanos() as u64, Relaxed);
            LSTM_DIAG[k + 1].fetch_add(1, Relaxed);
        }
        mem.sync_with(sc.work.set);
    }
    // The next phase reads y from any member: make the steps of both clusters complete.
    mem.sync();
    if diag_on() && mem.id == 0 {
        LSTM_DIAG[0].fetch_add((t1 - t0).as_nanos() as u64, Relaxed);
        LSTM_DIAG[1].fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
        LSTM_DIAG[2].fetch_add(maxlen as u64, Relaxed);
        let mut bits = 0u64;
        for (i, &c) in clusters.iter().enumerate().take(mem.size().min(16)) {
            bits |= (c as u64 & 3) << (4 * i);
        }
        LSTM_DIAG[3].store(bits, Relaxed);
    }
}

/// Per-member scratch of `lstm_team`.
#[derive(Default)]
struct LstmScratch {
    acc: Vec<f32>,
    /// Packed hidden states (SME share with several rows).
    pa: Vec<f32>,
    work: LstmWork,
}

/// Team diagnostics (`ATTN_DIAG`, `LSTM_DIAG`) are collected only while `profile_stages` runs.
static DIAG_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn diag_on() -> bool {
    DIAG_ON.load(Relaxed)
}

/// Diagnostics: summed ns and count of SME attention tasks, then summed ns of their parts
/// (Q pack, Q K^T, softmax, P V, row scaling).
#[doc(hidden)]
pub static ATTN_DIAG: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// Diagnostics: SME-path LSTMs' summed input projection ns, recurrence ns, time steps,
/// the members' clusters in the last epoch (4 bits per member: 0/1 P, 2 E), and the summed
/// ns / count of member steps with SME work ([4], [5]) and without ([6], [7]).
#[doc(hidden)]
pub static LSTM_DIAG: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnostics for `examples/text_r4b_probe.rs`: GFLOP/s of `phases` back-to-back team GEMM
/// phases `[m, k] x [k, n]` (team of `team`), median of `reps`.
#[doc(hidden)]
pub fn team_gemm_bench(m: usize, k: usize, n: usize, team: usize, phases: usize, reps: usize) -> f64 {
    let w: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 * 0.001).collect();
    let pw = PackedB::new(&w, k, n, None);
    let x: Vec<f32> = (0..m * k).map(|i| (i % 17) as f32 * 0.01).collect();
    let mut pa = Vec::new();
    sme::pack_a(&x, k, m, k, &mut pa);
    let mut c = vec![0f32; m * n];
    let (pab, cb) = (Buf::new(&mut pa), Buf::new(&mut c));
    let mut ts = Vec::new();
    for _ in 0..reps {
        let t = std::time::Instant::now();
        cpu_team::run(team, |mem| {
            for _ in 0..phases {
                team_gemm(mem, pab, m, &pw, cb);
            }
        });
        ts.push(t.elapsed().as_secs_f64());
    }
    ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    2.0 * (m * k * n * phases) as f64 / ts[ts.len() / 2] / 1e9
}

/// Diagnostics for `examples/text_r4_probe.rs`: median microseconds of one SME attention task
/// (`len` keys, `qn` query rows) and of its softmax part alone, single-threaded.
#[doc(hidden)]
pub fn attn_task_bench(len: usize, qn: usize, reps: usize) -> (f64, f64) {
    let qkv: Vec<f32> = (0..len * 3 * ALBERT_HID).map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 2e-3).collect();
    let mut ctx = vec![0f32; len * ALBERT_HID];
    let mut s = AttnScratch::default();
    let out = OutPtr::new(&mut ctx);
    let mut t_all = Vec::new();
    for _ in 0..reps {
        let t = std::time::Instant::now();
        attn_head_sme(&qkv, 0, len, 0, 0, qn, out, &mut s);
        t_all.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let lp = len.div_ceil(sme::NR) * sme::NR;
    let nbq = qn.div_ceil(MR);
    let mut t_sm = Vec::new();
    for _ in 0..reps {
        let t = std::time::Instant::now();
        for b in 0..nbq {
            softmax_cols(&mut s.ps[b * lp * MR..], len);
        }
        t_sm.push(t.elapsed().as_secs_f64() * 1e6);
    }
    let med = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        v[v.len() / 2]
    };
    (med(t_all), med(t_sm))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The FFN task order holds every panel and its GELU once, the GELU after the panel.
    #[test]
    fn ffn_task_order() {
        for n in [1usize, 3, 4, 5, 16] {
            let mut pos = vec![[usize::MAX; 2]; n];
            for j in 0..2 * n {
                let (g, q) = ffn_task(j, n);
                assert_eq!(pos[q][g as usize], usize::MAX, "n {n} j {j}");
                pos[q][g as usize] = j;
            }
            assert!(pos.iter().all(|p| p[0] < p[1] && p[1] < 2 * n), "n {n}: {pos:?}");
        }
    }

    /// Every group of both directions is computed by exactly one member, whatever the placement.
    #[test]
    fn lstm_plan_covers_every_group_once() {
        let placements: &[&[u8]] = &[&[0], &[2], &[0, 1], &[0, 0, 1, 1, 0, 1, 0, 1], &[2, 0, 0, 2, 1, 1, 1, 0], &[0, 0, 0, 0], &[2, 2, 2], &[1, 2, 1, 1, 1], &[0, 1, 2, 2, 2, 2]];
        for cl in placements {
            for rows in [1usize, 2, 5] {
                let mut seen = vec![0u32; 2 * NG];
                let mut cells = vec![0u32; 2 * NG];
                let mut w = LstmWork::default();
                for id in 0..cl.len() {
                    lstm_plan(cl, rows, id, &mut w);
                    for &(d, ng) in &w.sme {
                        for g in NG - ng..NG {
                            seen[d * NG + g] += 1;
                        }
                    }
                    for &(d, g) in &w.neon {
                        seen[d * NG + g] += 1;
                    }
                    for &(d, g) in &w.sme_cells {
                        cells[d * NG + g] += 1;
                    }
                }
                assert!(seen.iter().all(|&c| c == 1), "{cl:?} rows {rows}: {seen:?}");
                // every SME-computed group gets its cell exactly once
                let mut want = vec![0u32; 2 * NG];
                for id in 0..cl.len() {
                    lstm_plan(cl, rows, id, &mut w);
                    for &(d, ng) in &w.sme {
                        for g in NG - ng..NG {
                            want[d * NG + g] = 1;
                        }
                    }
                }
                assert_eq!(cells, want, "{cl:?} rows {rows}");
            }
        }
    }
}
