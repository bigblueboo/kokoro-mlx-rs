//! `AdainResBlk1d` (F0/N predictor and decoder front end) on the CPU, column-partitioned over the
//! team: each worker owns fixed blocks of output channels, so the InstanceNorm statistics of a
//! conv's output never cross workers.

use super::team::{Buf, Ctx};
use crate::accel::{sgemm, Trans};
use crate::sme::{self, OutPtr, PackedB};

/// Output channels per GEMM column block (fixed, independent of the team size).
fn col_block(cout: usize) -> usize {
    if cout >= 1024 {
        64
    } else {
        32
    }
}

/// `fc(s)` of an AdaIN layer: `h [2C] = W [2C][S] s + b`.
pub(crate) struct Fc {
    pub w: Vec<f32>,
    pub b: Vec<f32>,
}

impl Fc {
    pub(crate) fn project(&self, s: &[f32]) -> Vec<f32> {
        let n = self.b.len();
        let k = s.len();
        assert_eq!(self.w.len(), n * k, "Fc: weight / style size");
        let mut h = self.b.clone();
        for (o, hv) in h.iter_mut().enumerate() {
            let row = &self.w[o * k..(o + 1) * k];
            let mut acc = 0f32;
            for (a, b) in row.iter().zip(s) {
                acc = a.mul_add(*b, acc);
            }
            *hv += acc;
        }
        h
    }
}

/// One `AdainResBlk1d`: LeakyReLU(0.2) residual of two k = 3 convs with AdaIN, optional 2x
/// upsampling (depthwise transposed conv on the residual, nearest on the shortcut), learned 1x1
/// shortcut when the widths differ, output scaled by `1/sqrt(2)`.
pub(crate) struct ResBlk {
    pub cin: usize,
    pub cout: usize,
    pub norm1: Fc,
    pub norm2: Fc,
    /// `[3][cin][cout]`, bias `[cout]`
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    /// `[3][cout][cout]`, bias `[cout]`
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    /// 1x1 shortcut `[cin][cout]` (+ bias)
    pub sc: Option<(Vec<f32>, Option<Vec<f32>>)>,
    /// depthwise 2x upsampler taps `w0`, `w1`, `w2` and bias, each `[cin]`
    pub pool: Option<[Vec<f32>; 4]>,
    /// SME path (`pack_sme`): the conv weights packed for `sme::gemm_cols` (then `w1`, `w2` and
    /// the shortcut weights are dropped)
    pub pk: Option<Box<BlkPacked>>,
}

/// A block's conv weights as SME panels: conv1 `[3 cin][cout]` + b1, conv2 `[3 cout][cout]` +
/// b2, shortcut `[cin][cout]` (+ its bias).
pub(crate) struct BlkPacked {
    w1: PackedB,
    w2: PackedB,
    sc: Option<PackedB>,
}

/// Shared buffers of the SME path (`ResBlk::sme_lens` floats each, for the largest block).
#[derive(Clone, Copy)]
pub(crate) struct SmeBufs {
    /// packed A of the current conv (`[t'/16][3 C][16]`)
    pub pa: Buf,
    /// packed A of the shortcut (`[t/16][cin][16]`)
    pub px: Buf,
    /// conv output `[t'][cout]`
    pub o: Buf,
    /// shortcut output `[t][cout]`
    pub s: Buf,
}

/// Rows per GEMM work item of the SME path (16-row blocks).
const SME_ROW_BLOCKS: usize = 4;

/// Per-worker scratch of the blocks.
#[derive(Default)]
pub(crate) struct BlkScratch {
    v: Vec<f32>,
    o: Vec<f32>,
    s: Vec<f32>,
}

/// Mean and `1/sqrt(var + 1e-5)` of column `c` block `[c0, c0 + w)` of `x [t][ld]` (two passes).
fn col_stats(x: &[f32], t: usize, ld: usize, c0: usize, w: usize, mean: &mut [f32], rstd: &mut [f32]) {
    mean[..w].fill(0.0);
    rstd[..w].fill(0.0);
    for r in 0..t {
        mean[..w].iter_mut().zip(&x[r * ld + c0..r * ld + c0 + w]).for_each(|(m, v)| *m += *v);
    }
    let inv = 1.0 / t as f32;
    mean[..w].iter_mut().for_each(|m| *m *= inv);
    for r in 0..t {
        rstd[..w].iter_mut().zip(&x[r * ld + c0..r * ld + c0 + w]).zip(&mean[..w]).for_each(|((q, v), m)| {
            let d = *v - *m;
            *q = d.mul_add(d, *q);
        });
    }
    rstd[..w].iter_mut().for_each(|q| *q = 1.0 / (*q * inv + 1e-5).sqrt());
}

impl ResBlk {
    /// Packs the conv weights for the SME path and drops the row-major copies.
    pub(crate) fn pack_sme(&mut self) {
        let (cin, cout) = (self.cin, self.cout);
        let w1 = PackedB::new(&self.w1, 3 * cin, cout, Some(&self.b1));
        let w2 = PackedB::new(&self.w2, 3 * cout, cout, Some(&self.b2));
        let sc = self.sc.as_mut().map(|(w, b)| {
            let p = PackedB::new(w, cin, cout, b.as_deref());
            *w = vec![];
            p
        });
        self.w1 = vec![];
        self.w2 = vec![];
        self.pk = Some(Box::new(BlkPacked { w1, w2, sc }));
    }

    /// Float counts of the SME buffers (`pa`, `px`, `o`, `s`) for an input of `t` rows.
    pub(crate) fn sme_lens(&self, t: usize) -> [usize; 4] {
        let tp = self.t_out(t);
        let k = 3 * self.cin.max(self.cout);
        [tp.div_ceil(16) * 16 * k, t.div_ceil(16) * 16 * self.cin, tp * self.cout, t * self.cout]
    }

    /// The SME path: phase 1 as on Accelerate; each conv packs its (overlapping-row im2col) A
    /// once over the team, then GEMM work items (16 * `SME_ROW_BLOCKS` rows x one 64-column
    /// panel) run the SME kernel into the shared output, and the AdaIN / combine phases read it.
    /// Every element is one fixed FMA chain, so the result does not depend on the team.
    #[allow(clippy::too_many_arguments)]
    fn forward_sme(&self, pk: &BlkPacked, ctx: &Ctx, t: usize, x: Buf, y: Buf, h1: &[f32], h2: &[f32], r1: Buf, r2: Buf, sb: &SmeBufs, ls: &mut BlkScratch) {
        let (cin, cout) = (self.cin, self.cout);
        let tp = self.t_out(t);
        assert!(x.len() >= t * cin && y.len() >= tp * cout);
        let (l1, l2) = self.scratch_len(t);
        assert!(r1.len() >= l1 && r2.len() >= l2);
        let [lpa, lpx, lo, ls_] = self.sme_lens(t);
        assert!(sb.pa.len() >= lpa && sb.px.len() >= lpx && sb.o.len() >= lo && sb.s.len() >= ls_);
        let up = self.pool.is_some();
        let nbt = tp.div_ceil(16);
        let nbx = t.div_ceil(16);
        // packs block b (rows [16 b, 16 b + 16) of m) of the A whose row r is
        // src[r ld .. r ld + taps ld] (taps consecutive rows: the k = 3 im2col for taps = 3)
        let pack = |src: &[f32], ld: usize, m: usize, taps: usize, dst: Buf, b: usize| {
            let rows = 16.min(m - 16 * b);
            let k = taps * ld;
            // SAFETY: block b of dst ([k][16] floats at b k 16) belongs to the worker that
            // claimed item b in this phase.
            let d = unsafe { dst.part(b * k * 16, (b + 1) * k * 16) };
            for j in 0..taps {
                sme::pack_block(&src[(16 * b + j) * ld..], ld, rows, ld, &mut d[j * ld * 16..(j + 1) * ld * 16], 16);
            }
        };
        // GEMM items: (row chunk, panel) of `out [m][cout] = A W`
        let gemm = |pa: Buf, m: usize, w: &PackedB, out: Buf, item: usize| {
            let np = w.panels();
            let (rc, q) = (item / np, item % np);
            let b0 = rc * SME_ROW_BLOCKS;
            let mr = (m - 16 * b0).min(16 * SME_ROW_BLOCKS);
            // SAFETY: pa is read-only in a GEMM phase (packed before the last barrier); the
            // output rows [16 b0, 16 b0 + mr) x panel q columns belong to this item only, and
            // `out` holds m * cout floats (asserted above), so the OutPtr span from row 16 b0 is
            // valid for the call.
            unsafe {
                let a = &pa.read()[b0 * w.k * 16..];
                let o = OutPtr::from_raw(out.as_ptr().add(16 * b0 * cout), (m - 16 * b0) * cout);
                sme::gemm_cols(a, mr, w, q..q + 1, o, cout, false);
            }
        };
        let items = |m: usize, w: &PackedB| m.div_ceil(16 * SME_ROW_BLOCKS) * w.panels();
        // ---- phase 1: AdaIN1 + LeakyReLU (+ pool) into r1
        self.phase1(ctx, t, x, h1, r1, ls);
        ctx.barrier();
        // ---- pack conv1's A (rows r..r+3 of r1) and the shortcut's A (x)
        {
            // SAFETY: r1 and x are read-only in this phase.
            let (rs, xs) = unsafe { (r1.read(), x.read()) };
            let nsc = if pk.sc.is_some() { nbx } else { 0 };
            for it in ctx.items(nbt + nsc) {
                if it < nbt {
                    pack(rs, cin, tp, 3, sb.pa, it);
                } else {
                    pack(xs, cin, t, 1, sb.px, it - nbt);
                }
            }
        }
        ctx.barrier();
        // ---- conv1 (+ b1) into o, shortcut (+ bias) into s
        {
            let n1 = items(tp, &pk.w1);
            let nsc = pk.sc.as_ref().map_or(0, |w| items(t, w));
            for it in ctx.items(n1 + nsc) {
                if it < n1 {
                    gemm(sb.pa, tp, &pk.w1, sb.o, it);
                } else if let Some(w) = &pk.sc {
                    gemm(sb.px, t, w, sb.s, it - n1);
                }
            }
        }
        ctx.barrier();
        // ---- AdaIN2 + LeakyReLU per column block into r2 rows 1..=t'
        let cb = col_block(cout);
        let nbo = cout.div_ceil(cb);
        {
            // SAFETY: o is read-only in this phase.
            let o = unsafe { sb.o.read() };
            let (mut mean, mut rstd) = ([0f32; 64], [0f32; 64]);
            for bk in ctx.items(nbo) {
                let c0 = bk * cb;
                let w = (cout - c0).min(cb);
                col_stats(o, tp, cout, c0, w, &mut mean, &mut rstd);
                let zeros = [0f32; 64];
                // SAFETY: columns [c0, c0 + w) of r2 belong to this worker in this phase.
                unsafe { r2.part(c0, c0 + w) }.copy_from_slice(&zeros[..w]);
                // SAFETY: as above.
                unsafe { r2.part((tp + 1) * cout + c0, (tp + 1) * cout + c0 + w) }.copy_from_slice(&zeros[..w]);
                let mut row = [0f32; 64];
                for r in 0..tp {
                    for i in 0..w {
                        let c = c0 + i;
                        let sc = (1.0 + h2[c]) * rstd[i];
                        let v = (o[r * cout + c] - mean[i]) * sc + h2[cout + c];
                        row[i] = v.max(v * 0.2);
                    }
                    // SAFETY: as above.
                    unsafe { r2.part((r + 1) * cout + c0, (r + 1) * cout + c0 + w) }.copy_from_slice(&row[..w]);
                }
            }
        }
        ctx.barrier();
        // ---- pack conv2's A (rows r..r+3 of r2)
        {
            // SAFETY: r2 is read-only in this phase.
            let rs = unsafe { r2.read() };
            for it in ctx.items(nbt) {
                pack(rs, cout, tp, 3, sb.pa, it);
            }
        }
        ctx.barrier();
        // ---- conv2 (+ b2) into o
        for it in ctx.items(items(tp, &pk.w2)) {
            gemm(sb.pa, tp, &pk.w2, sb.o, it);
        }
        ctx.barrier();
        // ---- combine: y = (conv2 + shortcut) / sqrt(2), per 16-row block
        {
            // SAFETY: o, s and x are read-only in this phase; y rows of a block belong to the
            // worker that claimed it.
            let (o, ss, xs) = unsafe { (sb.o.read(), sb.s.read(), x.read()) };
            for b in ctx.items(nbt) {
                let (r0, r1_) = (16 * b, (16 * b + 16).min(tp));
                // SAFETY: rows [r0, r1_) of y belong to the worker that claimed block b.
                let yv = unsafe { y.part(r0 * cout, r1_ * cout) };
                for r in r0..r1_ {
                    let rs_ = if up { r / 2 } else { r };
                    let sv = if pk.sc.is_some() { &ss[rs_ * cout..(rs_ + 1) * cout] } else { &xs[rs_ * cin..rs_ * cin + cout] };
                    let yr = &mut yv[(r - r0) * cout..(r - r0 + 1) * cout];
                    for ((yy, ov), sv) in yr.iter_mut().zip(&o[r * cout..(r + 1) * cout]).zip(sv) {
                        *yy = (*ov + *sv) * std::f32::consts::FRAC_1_SQRT_2;
                    }
                }
            }
        }
        ctx.barrier();
    }

    /// Output length for an input of `t` rows.
    pub(crate) fn t_out(&self, t: usize) -> usize {
        if self.pool.is_some() {
            2 * t
        } else {
            t
        }
    }

    /// Scratch floats for the two residual buffers: `r1 [(t'+2)][cin]`, `r2 [(t'+2)][cout]`.
    pub(crate) fn scratch_len(&self, t: usize) -> (usize, usize) {
        let tp = self.t_out(t) + 2;
        (tp * self.cin, tp * self.cout)
    }

    /// `y [t'][cout] = block(x [t][cin])`. `h1` / `h2`: the two AdaINs' `fc(s)`. `r1` / `r2`:
    /// shared scratch (`scratch_len`). Ends with a barrier (y is complete for every worker).
    #[allow(clippy::too_many_arguments)]
    /// With `sb` (needed exactly when the block has SME-packed weights, `has_sme`), the convs
    /// run on the SME kernel over shared buffers (`forward_sme`); otherwise on Accelerate.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(&self, ctx: &Ctx, t: usize, x: Buf, y: Buf, h1: &[f32], h2: &[f32], r1: Buf, r2: Buf, sb: Option<&SmeBufs>, ls: &mut BlkScratch) {
        let mut dg = super::diag::start();
        match (&self.pk, sb) {
            (Some(pk), Some(sb)) => self.forward_sme(pk, ctx, t, x, y, h1, h2, r1, r2, sb, ls),
            (None, _) => self.forward_accel(ctx, t, x, y, h1, h2, r1, r2, ls),
            (Some(_), None) => panic!("ResBlk::forward: SME-packed block without SME buffers"),
        }
        super::diag::lap(super::diag::Cat::Blk, &mut dg);
    }

    /// Whether the convs run on the SME kernel (weights packed at load).
    pub(crate) fn has_sme(&self) -> bool {
        self.pk.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_accel(&self, ctx: &Ctx, t: usize, x: Buf, y: Buf, h1: &[f32], h2: &[f32], r1: Buf, r2: Buf, ls: &mut BlkScratch) {
        let (cin, cout) = (self.cin, self.cout);
        let tp = self.t_out(t);
        assert!(x.len() >= t * cin && y.len() >= tp * cout);
        let (l1, l2) = self.scratch_len(t);
        assert!(r1.len() >= l1 && r2.len() >= l2);
        self.phase1(ctx, t, x, h1, r1, ls);
        ctx.barrier();
        self.accel_rest(ctx, t, x, y, h2, r1, r2, ls);
    }

    /// Phase 1: AdaIN1 + LeakyReLU (+ pool) per 32-channel input block into r1 rows 1..=t'
    /// (rows 0 and t' + 1 zero). Column-partitioned; the caller adds the barrier.
    fn phase1(&self, ctx: &Ctx, t: usize, x: Buf, h1: &[f32], r1: Buf, ls: &mut BlkScratch) {
        let cin = self.cin;
        let tp = self.t_out(t);
        {
            // SAFETY: nobody writes x during this block.
            let xs = unsafe { x.read() };
            let nbk = cin.div_ceil(32);
            let (mut mean, mut rstd) = ([0f32; 32], [0f32; 32]);
            for bk in ctx.items(nbk) {
                let c0 = bk * 32;
                let w = (cin - c0).min(32);
                col_stats(xs, t, cin, c0, w, &mut mean, &mut rstd);
                // v = leaky((x - mean) * (1 + gamma) rstd + beta)
                ls.v.resize((t + 1) * 32, 0.0);
                for r in 0..t {
                    for i in 0..w {
                        let c = c0 + i;
                        let sc = (1.0 + h1[c]) * rstd[i];
                        let v = (xs[r * cin + c] - mean[i]) * sc + h1[cin + c];
                        ls.v[r * 32 + i] = v.max(v * 0.2);
                    }
                }
                ls.v[t * 32..(t + 1) * 32].fill(0.0);
                let put = |row: usize, vals: &[f32]| {
                    // SAFETY: columns [c0, c0 + w) of r1 belong to this worker's channel block in
                    // this phase; no other reference to them exists.
                    unsafe { r1.part(row * cin + c0, row * cin + c0 + w) }.copy_from_slice(vals);
                };
                let zeros = [0f32; 32];
                put(0, &zeros[..w]);
                put(tp + 1, &zeros[..w]);
                match &self.pool {
                    None => {
                        for r in 0..t {
                            put(r + 1, &ls.v[r * 32..r * 32 + w]);
                        }
                    }
                    Some([p0, p1, p2, pb]) => {
                        let mut ev = [0f32; 32];
                        let mut od = [0f32; 32];
                        for r in 0..t {
                            for i in 0..w {
                                let c = c0 + i;
                                let v = ls.v[r * 32 + i];
                                let nx = ls.v[(r + 1) * 32 + i];
                                ev[i] = v * p1[c] + pb[c];
                                od[i] = (v * p2[c] + nx * p0[c]) + pb[c];
                            }
                            put(2 * r + 1, &ev[..w]);
                            put(2 * r + 2, &od[..w]);
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn accel_rest(&self, ctx: &Ctx, t: usize, x: Buf, y: Buf, h2: &[f32], r1: Buf, r2: Buf, ls: &mut BlkScratch) {
        let (cin, cout) = (self.cin, self.cout);
        let tp = self.t_out(t);
        // ---- phase 2: conv1 per output column block, + bias, AdaIN2 + LeakyReLU into r2
        let cb = col_block(cout);
        let nbo = cout.div_ceil(cb);
        {
            // SAFETY: r1 is read-only in this phase.
            let rs = unsafe { r1.read() };
            for bk in ctx.items(nbo) {
                let c0 = bk * cb;
                let w = (cout - c0).min(cb);
                ls.o.resize(tp * w, 0.0);
                for j in 0..3 {
                    sgemm(Trans::No, Trans::No, tp, w, cin, 1.0, &rs[j * cin..], cin, &self.w1[j * cin * cout + c0..], cout, if j == 0 { 0.0 } else { 1.0 }, &mut ls.o, w);
                }
                for r in 0..tp {
                    ls.o[r * w..(r + 1) * w].iter_mut().zip(&self.b1[c0..c0 + w]).for_each(|(o, b)| *o += *b);
                }
                let (mut mean, mut rstd) = (vec![0f32; w], vec![0f32; w]);
                col_stats(&ls.o, tp, w, 0, w, &mut mean, &mut rstd);
                let zeros = vec![0f32; w];
                // SAFETY: columns [c0, c0 + w) of r2 belong to this worker in this phase.
                unsafe { r2.part(c0, c0 + w) }.copy_from_slice(&zeros);
                unsafe { r2.part((tp + 1) * cout + c0, (tp + 1) * cout + c0 + w) }.copy_from_slice(&zeros);
                for r in 0..tp {
                    let row = &mut ls.o[r * w..(r + 1) * w];
                    for i in 0..w {
                        let c = c0 + i;
                        let sc = (1.0 + h2[c]) * rstd[i];
                        let v = (row[i] - mean[i]) * sc + h2[cout + c];
                        row[i] = v.max(v * 0.2);
                    }
                    // SAFETY: as above.
                    unsafe { r2.part((r + 1) * cout + c0, (r + 1) * cout + c0 + w) }.copy_from_slice(row);
                }
            }
        }
        ctx.barrier();
        // ---- phase 3: conv2 + bias, shortcut, combine
        {
            // SAFETY: r2 and x are read-only in this phase; y columns are per worker.
            let rs = unsafe { r2.read() };
            let xs = unsafe { x.read() };
            for bk in ctx.items(nbo) {
                let c0 = bk * cb;
                let w = (cout - c0).min(cb);
                ls.o.resize(tp * w, 0.0);
                for j in 0..3 {
                    sgemm(Trans::No, Trans::No, tp, w, cout, 1.0, &rs[j * cout..], cout, &self.w2[j * cout * cout + c0..], cout, if j == 0 { 0.0 } else { 1.0 }, &mut ls.o, w);
                }
                let up = self.pool.is_some();
                if let Some((wsc, _)) = &self.sc {
                    ls.s.resize(t * w, 0.0);
                    sgemm(Trans::No, Trans::No, t, w, cin, 1.0, xs, cin, &wsc[c0..], cout, 0.0, &mut ls.s, w);
                }
                for r in 0..tp {
                    let rs_ = if up { r / 2 } else { r };
                    let mut row = [0f32; 64];
                    for i in 0..w {
                        let c = c0 + i;
                        let rv = ls.o[r * w + i] + self.b2[c];
                        let sv = match &self.sc {
                            Some((_, bsc)) => {
                                let s = ls.s[rs_ * w + i];
                                match bsc {
                                    Some(b) => s + b[c],
                                    None => s,
                                }
                            }
                            None => xs[rs_ * cin + c],
                        };
                        row[i] = (rv + sv) * std::f32::consts::FRAC_1_SQRT_2;
                    }
                    // SAFETY: columns [c0, c0 + w) of y belong to this worker in this phase.
                    unsafe { y.part(r * cout + c0, r * cout + c0 + w) }.copy_from_slice(&row[..w]);
                }
            }
        }
        ctx.barrier();
    }
}
