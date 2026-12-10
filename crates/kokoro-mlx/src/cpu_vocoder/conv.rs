//! The generator's resblock convolutions (`C -> C`, odd k, dilation d, "same" padding) on the
//! CPU, with the AdaIN + Snake prologue, bias / residual / MRF epilogue and per-block statistics
//! for the next AdaIN fused in.
//!
//! A conv runs on blocks of tiles. Per block:
//! 1. prologue: AdaIN affine + Snake of every input row the block needs (zero outside `[0, T)`,
//!    the conv's zero padding), into a scratch buffer;
//! 2. gather the tiles `X [n][B][C]` (tile `b` of phase `r`: rows `d (q m - p1 + i) + r`);
//! 3. forward transform as one GEMM `Z [nz][B C] = F [nz][n] X`;
//! 4. mix per transform point: Winograd F(4, 3) `Y_a = Z_a U_a`, or per frequency of an n-point
//!    real DFT the complex product `Y_f = Z_f G_f` as real GEMMs `[B, C] x [C, C]`;
//! 5. inverse transform as one GEMM `O [m][B C] = A [m][nz] Y`;
//! 6. epilogue per output row: bias, residual, store, MRF accumulation, and the block's
//!    per-channel (count, mean, M2) for the next AdaIN.
//! All GEMMs are Accelerate `sgemm` calls (the SME/AMX units); the rest is NEON.
//!
//! Blocks and their order depend only on `(T, conv)`, never on the number of workers, and
//! statistics are merged block by block in block order, so the output does not depend on the
//! team size or on thread timing.

use super::diag::{self, Cat};
use super::team::{Buf, Ctx};
use super::xform::{transpose4, Xf, MAX_N, MAX_PLANES};
use crate::accel::{sgemm, Trans};

/// Most tiles per block (the GEMMs' M dimension) at C = 128 (half that at C = 256): measured
/// best at 32 (round 4). Short signals get smaller blocks (`GenConv::qblk`).
pub(crate) const BLOCK_TILES: usize = 32;
/// Blocks a conv is split into when the signal is too short for full-size blocks: enough for
/// the dynamic claiming of a team of up to ~12 to balance.
const MIN_BLOCKS: usize = 24;
/// SME path: most tiles per block at C = 128 (half that at C = 256).
pub(crate) const SME_TILES: usize = 64;

/// `SME_TILES`, or env `KOKORO_CPU_SME_TILES` (for measurement).
fn sme_tiles() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("KOKORO_CPU_SME_TILES").ok().and_then(|v| v.parse().ok()).unwrap_or(SME_TILES))
}

/// Diagnostics (`KOKORO_CPU_ACOUSTIC_PROFILE=3`): summed nanoseconds of the SME path's parts
/// over all workers (prologue, forward, mix, inverse + epilogue), and the number of blocks.
pub(crate) static PARTS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
pub(crate) static PARTS_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn part_add(i: usize, t0: std::time::Instant) -> std::time::Instant {
    let now = std::time::Instant::now();
    PARTS[i].fetch_add((now - t0).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    now
}

/// SME path: the FFT inverse runs on the SME unit as a GEMM (default; `KOKORO_CPU_SME_INV=0`
/// keeps it on NEON, for measurement).
fn sme_inverse() -> bool {
    !std::env::var("KOKORO_CPU_SME_INV").is_ok_and(|v| v == "0")
}

/// Arithmetic of the SME path's mixing GEMMs (round 5). `F32` is the default and the only
/// arithmetic of the Accelerate algorithms. The integer modes quantise in the transform domain:
/// weights per (plane, output channel), symmetric int8 (`round(w / s)`, `s = max |w| / 127`);
/// activations per (plane, tile) of each block, symmetric, from that row's max over the input
/// channels (int8: 127 levels, `Int16x8`: 32767); the products accumulate exactly in i32 in ZA
/// (`sme::kernel_planes_int`) and are rescaled to f32 before the (f32) inverse transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Precision {
    #[default]
    F32,
    /// i8 activations x i8 weights (4-way `SMOPA`)
    Int8,
    /// i16 activations x i8 weights (as i16; 2-way `SMOPA`)
    Int16x8,
}

impl Precision {
    fn kind(self) -> Option<crate::sme::IntKind> {
        match self {
            Precision::F32 => None,
            Precision::Int8 => Some(crate::sme::IntKind::I8),
            Precision::Int16x8 => Some(crate::sme::IntKind::I16),
        }
    }
    fn act_max(self) -> f32 {
        match self {
            Precision::Int16x8 => 32767.0,
            _ => 127.0,
        }
    }
}

thread_local! {
    /// Integer mixing: quantised A blocks and their per-row scales (per worker thread).
    static QBUF: std::cell::RefCell<(Vec<u8>, Vec<f32>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new())) };
}

/// Round 5: per-cluster limits on how many lane workers issue SME at once; the others wait
/// (yielding) for a token. Block-by-block SME path (`KOKORO_CPU_PIPE=0`): at most
/// `KOKORO_CPU_SME_TOKENS_LOCAL` workers per cluster run the mixing at once; Accelerate path: at
/// most `KOKORO_CPU_GEMM_TOKENS` workers per cluster are inside the block's `sgemm` section.
/// 0 = no limit (the default for both). Scheduling only: the arithmetic does not change.
struct SmeToken(Option<usize>);

static LOCAL_TOKENS: [std::sync::atomic::AtomicUsize; 3] = [const { std::sync::atomic::AtomicUsize::new(0) }; 3];

fn env_tokens(var: &str, cell: &'static std::sync::OnceLock<usize>) -> usize {
    *cell.get_or_init(|| std::env::var(var).ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

impl SmeToken {
    fn take() -> SmeToken {
        static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        Self::take_max(env_tokens("KOKORO_CPU_SME_TOKENS_LOCAL", &MAX))
    }

    fn take_gemm() -> SmeToken {
        static MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        Self::take_max(env_tokens("KOKORO_CPU_GEMM_TOKENS", &MAX))
    }

    fn take_max(max: usize) -> SmeToken {
        if max == 0 {
            return SmeToken(None);
        }
        use std::sync::atomic::Ordering;
        let mut spins = 0u32;
        loop {
            let cl = crate::cpu_team::cluster_of(crate::cpu_team::cpu_now());
            let tk = &LOCAL_TOKENS[cl];
            let cur = tk.load(Ordering::Relaxed);
            if cur < max && tk.compare_exchange_weak(cur, cur + 1, Ordering::Acquire, Ordering::Relaxed).is_ok() {
                return SmeToken(Some(cl));
            }
            spins += 1;
            if spins % 16 == 0 {
                std::thread::yield_now();
            } else {
                std::hint::spin_loop();
            }
        }
    }
}

impl Drop for SmeToken {
    fn drop(&mut self) {
        if let Some(cl) = self.0 {
            LOCAL_TOKENS[cl].fetch_sub(1, std::sync::atomic::Ordering::Release);
        }
    }
}

/// Convolution algorithm of one generator conv.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alg {
    /// k accumulated GEMMs on shifted rows (no transform)
    Direct,
    /// Winograd F(4, 3) (k = 3 only)
    Wino,
    /// overlap-save with an n-point real DFT (n a power of two > k)
    Fft(usize),
    /// round 4c: NEON tile transforms (`xform.rs`) + one SME mixing call per block
    /// (`sme::kernel_planes`); needs `sme::available()`
    Sme(Xf),
}

/// Running per-channel (count, mean, M2), merged with Chan et al.'s pairwise formula.
#[derive(Clone, Debug)]
pub(crate) struct Stats {
    pub n: f64,
    pub mean: Vec<f64>,
    pub m2: Vec<f64>,
}

impl Stats {
    pub(crate) fn new(c: usize) -> Self {
        Stats { n: 0.0, mean: vec![0.0; c], m2: vec![0.0; c] }
    }
    fn merge_parts(&mut self, nb: f64, mb: &[f32], qb: &[f32]) {
        if nb == 0.0 {
            return;
        }
        let na = self.n;
        let nab = na + nb;
        for ((ma, qa), (&mb, &qb)) in self.mean.iter_mut().zip(self.m2.iter_mut()).zip(mb.iter().zip(qb)) {
            let dl = mb as f64 - *ma;
            *ma += dl * (nb / nab);
            *qa += qb as f64 + dl * dl * (na * nb / nab);
        }
        self.n = nab;
    }
    /// Merge `nb` block slots (layout per slot: count, mean `[C]`, M2 `[C]`) in block order.
    pub(crate) fn from_slots(slots: &[f32], nb: usize, c: usize) -> Self {
        let mut s = Stats::new(c);
        let w = slot_len(c);
        for b in 0..nb {
            let sl = &slots[b * w..(b + 1) * w];
            s.merge_parts(sl[0] as f64, &sl[1..1 + c], &sl[1 + c..1 + 2 * c]);
        }
        s
    }
    /// Biased variance per channel.
    pub(crate) fn var(&self, i: usize) -> f64 {
        if self.n > 0.0 {
            self.m2[i] / self.n
        } else {
            0.0
        }
    }
}

/// Floats per statistics slot for C channels.
pub(crate) fn slot_len(c: usize) -> usize {
    1 + 2 * c
}

/// Count, mean and M2 (f32, two passes) of rows `idx.0` of `o` (row length c) into `slot`.
pub(crate) fn block_stats(o: &[f32], rows: &[(usize, usize)], c: usize, slot: &mut [f32]) {
    slot.fill(0.0);
    if rows.is_empty() {
        return;
    }
    let (cnt, rest) = slot.split_at_mut(1);
    let (sm, q) = rest.split_at_mut(c);
    for &(oi, _) in rows {
        sm.iter_mut().zip(&o[oi * c..oi * c + c]).for_each(|(s, v)| *s += *v);
    }
    let inv = 1.0 / rows.len() as f32;
    sm.iter_mut().for_each(|s| *s *= inv);
    for &(oi, _) in rows {
        q.iter_mut().zip(&o[oi * c..oi * c + c]).zip(sm.iter()).for_each(|((q, v), m)| {
            let dv = *v - *m;
            *q = dv.mul_add(dv, *q);
        });
    }
    cnt[0] = rows.len() as f32;
}

/// Per-channel prologue of a generator conv: `v = (x - mu) * sc + be; v + ial * sin(al v)^2`
/// (AdaIN with the instance statistics folded in, then Snake).
#[derive(Clone, Debug)]
pub(crate) struct Aff {
    pub mu: Vec<f32>,
    pub sc: Vec<f32>,
    pub be: Vec<f32>,
    pub al: Vec<f32>,
    pub ial: Vec<f32>,
    /// `be - mu * sc` (the affine as one FMA: `v = x * sc + b0`)
    pub b0: Vec<f32>,
}

impl Aff {
    /// From the input's statistics, the AdaIN's `h = fc(s)` (`[2C]`: gamma, beta) and Snake alpha.
    pub(crate) fn new(st: &Stats, h: &[f32], alpha: &[f32], ialpha: &[f32]) -> Self {
        let c = alpha.len();
        let mut f = Aff { mu: vec![0.0; c], sc: vec![0.0; c], be: vec![0.0; c], al: alpha.to_vec(), ial: ialpha.to_vec(), b0: vec![0.0; c] };
        for i in 0..c {
            f.mu[i] = st.mean[i] as f32;
            let rstd = 1.0 / ((st.var(i) as f32) + 1e-5).sqrt();
            f.sc[i] = (1.0 + h[i]) * rstd;
            f.be[i] = h[c + i];
            f.b0[i] = (-f.mu[i]).mul_add(f.sc[i], f.be[i]);
        }
        f
    }
}

/// `out = snake(affine(x))` for one row (C % 4 == 0), NEON: `v = x sc + b0`,
/// `out = v + ial sin^2(al v)` with `sin2_4` (~2e-7 absolute error; the GPU path uses Metal's
/// precise sin).
#[inline]
pub(crate) fn prologue_row(x: &[f32], a: &Aff, out: &mut [f32]) {
    let c = x.len();
    assert!(c % 4 == 0 && out.len() == c && a.b0.len() == c && a.sc.len() == c && a.al.len() == c && a.ial.len() == c);
    use std::arch::aarch64::*;
    // SAFETY: every load / store is at k..k+4 <= c on slices of length c (checked above).
    unsafe {
        for k in (0..c).step_by(4) {
            let v = vfmaq_f32(vld1q_f32(a.b0.as_ptr().add(k)), vld1q_f32(x.as_ptr().add(k)), vld1q_f32(a.sc.as_ptr().add(k)));
            let s2 = sin2_4(vmulq_f32(vld1q_f32(a.al.as_ptr().add(k)), v));
            vst1q_f32(out.as_mut_ptr().add(k), vfmaq_f32(v, vld1q_f32(a.ial.as_ptr().add(k)), s2));
        }
    }
}

/// 4-lane `sin(y)^2`: `sin^2` has period pi, so `r = y - j pi` (3-part Cody-Waite, `j` the
/// nearest integer to `y / pi`) and `sin^2(r) = r^2 P(r^2)` on `|r| <= pi / 2`, `P` a
/// degree-5 least-squares fit of `sin(r)^2 / r^2` (max abs error 2.1e-7 in f32 over the range).
///
/// # Safety
/// None beyond the NEON target feature (always present on aarch64-apple-darwin).
#[inline(always)]
pub(crate) unsafe fn sin2_4(y: std::arch::aarch64::float32x4_t) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    let d = |v: f32| vdupq_n_f32(v);
    let j = vrndnq_f32(vmulq_f32(y, d(std::f32::consts::FRAC_1_PI)));
    let r = vfmaq_f32(y, j, d(-3.140_625));
    let r = vfmaq_f32(r, j, d(-9.675_026e-4));
    let r = vfmaq_f32(r, j, d(-1.509_958e-7));
    let z = vmulq_f32(r, r);
    let p = vfmaq_f32(d(1.393_526e-4), d(-3.631_618e-6), z);
    let p = vfmaq_f32(d(-3.172_405_3e-3), p, z);
    let p = vfmaq_f32(d(4.444_318_3e-2), p, z);
    let p = vfmaq_f32(d(-3.333_330_8e-1), p, z);
    let p = vfmaq_f32(d(1.0), p, z);
    vmulq_f32(z, p)
}

/// What the epilogue does with a conv output row `v = conv + bias (+ residual)`.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Epi {
    /// out = v
    Store,
    /// out = v; acc = v (first resblock of an MRF)
    AccSet,
    /// out = v; acc += v
    AccAdd,
    /// acc = (acc + v) / 3, then LeakyReLU with this slope if > 0 (last resblock of an MRF;
    /// `out` is not written)
    AccAvg(f32),
}

/// Buffers of one conv pass (`[T, C]` row-major each). `res` and `out` may be the same buffer
/// (a residual update in place); `xin` must differ from `out` and `acc`.
#[derive(Clone, Copy)]
pub(crate) struct Io {
    pub xin: Buf,
    pub res: Option<Buf>,
    pub out: Buf,
    pub acc: Option<Buf>,
    pub epi: Epi,
    /// per-block statistics slots (`slot_len(C)` floats each), or None when not needed
    pub stats: Option<Buf>,
}

/// Per-worker scratch (reused across convs and utterances of one forward pass).
#[derive(Default)]
pub(crate) struct Scratch {
    pub(crate) s: Vec<f32>,
    x: Vec<f32>,
    z: Vec<f32>,
    y: Vec<f32>,
    rows: Vec<(usize, usize)>,
    aa: Vec<f32>,
    ab: Vec<f32>,
    /// SME path: per-block statistics accumulators (mean, M2) in f64
    pub(crate) sm: Vec<f64>,
    pub(crate) sq: Vec<f64>,
}

impl Scratch {
    /// Auxiliary buffer A (for the engine's row-blocked phases).
    pub(crate) fn aux_a(&mut self) -> &mut Vec<f32> {
        &mut self.aa
    }
    /// Auxiliary buffer A read-only, and buffer B grown to at least `nb` floats.
    pub(crate) fn aux_pair(&mut self, nb: usize) -> (&[f32], &mut [f32]) {
        if self.ab.len() < nb {
            self.ab.resize(nb, 0.0);
        }
        (&self.aa, &mut self.ab[..nb])
    }
}

/// One generator conv prepared for the CPU.
pub(crate) struct GenConv {
    pub k: usize,
    pub d: usize,
    pub c: usize,
    pub alg: Alg,
    /// `[k][C_in][C_out]` (direct algorithm only)
    taps: Vec<f32>,
    pub bias: Vec<f32>,
    /// tile inputs / outputs per tile / transform points
    n: usize,
    m: usize,
    nz: usize,
    /// forward transform `[nz][n]`, inverse `[m][nz]`
    fwd: Vec<f32>,
    inv: Vec<f32>,
    /// Winograd: `U [6][C][C]`; FFT: DC `[C][C]`, Nyquist `[C][C]`, then per f = 1..n/2-1
    /// `Gr`, `Gi` (`G_f = sum_j W_j e^{+2 pi i f j / n}`)
    mixw: Vec<f32>,
    /// SME path: mixing weights `[planes][C / 64][C_in][64]` (panels for `sme::kernel_planes`)
    wpack: Vec<f32>,
    /// the same conv with another algorithm, used for signals shorter than `short_below` rows
    short: Option<Box<GenConv>>,
    short_below: usize,
    /// SME path: mixing arithmetic; integer modes: packed B panels (bytes, `sme::kernel_planes_int`
    /// layout per plane and panel) and per (plane, output channel) weight scales
    prec: Precision,
    qw: Vec<u8>,
    qws: Vec<f32>,
}

impl GenConv {
    /// Also keep a direct-algorithm copy for signals shorter than `below` rows (where streaming
    /// the transform-domain weights costs more than the direct conv's extra flops).
    pub(crate) fn with_direct_below(mut self, taps: Vec<f32>, below: usize) -> Self {
        let b = self.bias.clone();
        self.short = Some(Box::new(GenConv::new(taps, b, self.k, self.d, Alg::Direct)));
        self.short_below = below;
        self
    }

    /// Integer mixing for the SME path (`Precision`; no-op for `F32` or another algorithm).
    /// Quantises the packed f32 mixing weights per (plane, output channel).
    pub(crate) fn with_precision(mut self, prec: Precision) -> Self {
        let Some(kind) = prec.kind() else { return self };
        if !matches!(self.alg, Alg::Sme(_)) {
            return self;
        }
        let (c, np) = (self.c, self.nz);
        let (way, eb) = (kind.way(), 4 / kind.way());
        let (nq, ks) = (c / 64, c / way);
        let b_qs = ks * 256;
        let mut qw = vec![0u8; np * nq * b_qs];
        let mut qws = vec![0f32; np * c];
        for p in 0..np {
            for q in 0..nq {
                // wpack: [planes][C / 64][C_in][64]
                let w = &self.wpack[p * c * c + q * c * 64..p * c * c + (q + 1) * c * 64];
                for j in 0..64 {
                    let mx = (0..c).map(|ci| w[ci * 64 + j].abs()).fold(0f32, f32::max);
                    let sc = mx / 127.0;
                    qws[p * c + q * 64 + j] = sc;
                    let inv = if mx > 0.0 { 127.0 / mx } else { 0.0 };
                    for ci in 0..c {
                        let v = (w[ci * 64 + j] * inv).round().clamp(-127.0, 127.0) as i16;
                        let off = (p * nq + q) * b_qs + (ci / way) * 256 + (j * way + ci % way) * eb;
                        if eb == 1 {
                            qw[off] = v as i8 as u8;
                        } else {
                            qw[off..off + 2].copy_from_slice(&v.to_le_bytes());
                        }
                    }
                }
            }
        }
        self.prec = prec;
        self.qw = qw;
        self.qws = qws;
        self
    }

    /// The variant that runs a signal of `t` rows.
    fn pick(&self, t: usize) -> &GenConv {
        match &self.short {
            Some(s) if t < self.short_below => s,
            _ => self,
        }
    }

    /// `taps`: `[k][C_in][C_out]` (`taps[j][c][o] = w[o, c, j]`), bias `[C]`.
    pub(crate) fn new(taps: Vec<f32>, bias: Vec<f32>, k: usize, d: usize, alg: Alg) -> Self {
        let c = bias.len();
        assert!(k % 2 == 1 && d >= 1 && c % 4 == 0 && taps.len() == k * c * c, "GenConv: bad shape k {k} d {d} c {c} taps {}", taps.len());
        let mut cv = GenConv { k, d, c, alg, taps, bias, n: 0, m: 0, nz: 0, fwd: vec![], inv: vec![], mixw: vec![], wpack: vec![], short: None, short_below: 0, prec: Precision::F32, qw: vec![], qws: vec![] };
        let cc = c * c;
        match alg {
            Alg::Direct => {}
            Alg::Sme(xf) => {
                assert!(c % 64 == 0, "SME conv path needs C % 64 == 0, got {c}");
                assert!(xf.n() >= k, "{xf:?} cannot run k = {k}");
                cv.n = xf.n();
                cv.m = xf.m(k);
                cv.nz = xf.planes();
                let w = xf.mix_weights(&cv.taps, k, c);
                let mut pk = vec![0f32; w.len()];
                for p in 0..cv.nz {
                    for q in 0..c / 64 {
                        for ci in 0..c {
                            let dst = p * cc + q * c * 64 + ci * 64;
                            pk[dst..dst + 64].copy_from_slice(&w[p * cc + ci * c + q * 64..p * cc + ci * c + q * 64 + 64]);
                        }
                    }
                }
                cv.wpack = pk;
                cv.taps = vec![];
                if xf == Xf::Fft32 && sme_inverse() {
                    // the inverse DFT of the Gauss planes as an SME GEMM: `inv` = A operand
                    // `[ceil(m / 16)][planes][16]` of out_i = Q_0 + (-1)^i Q_16
                    // + 2 sum_f ((K1 - K3) cos - (K1 + K2) sin)(2 pi f i / 32)
                    let (m, np) = (cv.m, cv.nz);
                    let mb = m.div_ceil(16);
                    let mut a = vec![0f32; mb * np * 16];
                    for i in 0..m {
                        let mut put = |p: usize, v: f64| a[(i / 16) * np * 16 + p * 16 + i % 16] = v as f32;
                        put(0, 1.0);
                        put(1, if i % 2 == 0 { 1.0 } else { -1.0 });
                        for f in 1..16 {
                            let th = 2.0 * std::f64::consts::PI * ((f * i) % 32) as f64 / 32.0;
                            let (co, si) = (th.cos(), th.sin());
                            let p = 2 + 3 * (f - 1);
                            put(p, 2.0 * (co - si));
                            put(p + 1, -2.0 * si);
                            put(p + 2, -2.0 * co);
                        }
                    }
                    cv.inv = a;
                }
            }
            Alg::Wino => {
                assert_eq!(k, 3, "Winograd F(4, 3) needs k = 3");
                cv.n = 6;
                cv.m = 4;
                cv.nz = 6;
                // Lavin & Gray, points 0, +-1, +-2, inf (as `adain::winograd_weights` and the
                // GPU kernels)
                #[rustfmt::skip]
                let bt: [f32; 36] = [
                    4.0, 0.0, -5.0, 0.0, 1.0, 0.0,
                    0.0, -4.0, -4.0, 1.0, 1.0, 0.0,
                    0.0, 4.0, -4.0, -1.0, 1.0, 0.0,
                    0.0, -2.0, -1.0, 2.0, 1.0, 0.0,
                    0.0, 2.0, -1.0, -2.0, 1.0, 0.0,
                    0.0, 4.0, 0.0, -5.0, 0.0, 1.0,
                ];
                #[rustfmt::skip]
                let at: [f32; 24] = [
                    1.0, 1.0, 1.0, 1.0, 1.0, 0.0,
                    0.0, 1.0, -1.0, 2.0, -2.0, 0.0,
                    0.0, 1.0, 1.0, 4.0, 4.0, 0.0,
                    0.0, 1.0, -1.0, 8.0, -8.0, 1.0,
                ];
                #[rustfmt::skip]
                let gm: [f64; 18] = [
                    0.25, 0.0, 0.0,
                    -1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0,
                    -1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0,
                    1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0,
                    1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0,
                    0.0, 0.0, 1.0,
                ];
                cv.fwd = bt.to_vec();
                cv.inv = at.to_vec();
                let mut u = vec![0f32; 6 * cc];
                for a in 0..6 {
                    for i in 0..cc {
                        let s: f64 = (0..3).map(|j| gm[a * 3 + j] * cv.taps[j * cc + i] as f64).sum();
                        u[a * cc + i] = s as f32;
                    }
                }
                cv.mixw = u;
                cv.taps = vec![];
            }
            Alg::Fft(n) => {
                assert!(n > k && n.is_power_of_two() && n >= 4, "FFT conv: n = {n} must be a power of two > k = {k}");
                let m = n - k + 1;
                let h = n / 2;
                cv.n = n;
                cv.m = m;
                cv.nz = n;
                let ang = |f: usize, i: usize| 2.0 * std::f64::consts::PI * ((f * i) % n) as f64 / n as f64;
                // rows of Z: 0 = Re X_0, 1 = Re X_{n/2}, 2f = Re X_f, 2f + 1 = Im X_f
                let mut fwd = vec![0f32; n * n];
                for i in 0..n {
                    fwd[i] = 1.0;
                    fwd[n + i] = if i % 2 == 0 { 1.0 } else { -1.0 };
                    for f in 1..h {
                        fwd[(2 * f) * n + i] = ang(f, i).cos() as f32;
                        fwd[(2 * f + 1) * n + i] = (-ang(f, i).sin()) as f32;
                    }
                }
                let mut inv = vec![0f32; m * n];
                let s = 1.0 / n as f64;
                for i in 0..m {
                    inv[i * n] = s as f32;
                    inv[i * n + 1] = (if i % 2 == 0 { s } else { -s }) as f32;
                    for f in 1..h {
                        inv[i * n + 2 * f] = (2.0 * s * ang(f, i).cos()) as f32;
                        inv[i * n + 2 * f + 1] = (-2.0 * s * ang(f, i).sin()) as f32;
                    }
                }
                cv.fwd = fwd;
                cv.inv = inv;
                let mut mix = vec![0f32; 2 * h * cc];
                let (mut gr, mut gi) = (vec![0f64; cc], vec![0f64; cc]);
                for f in 0..=h {
                    gr.fill(0.0);
                    gi.fill(0.0);
                    for j in 0..k {
                        let (co, si) = (ang(f, j).cos(), ang(f, j).sin());
                        let t = &cv.taps[j * cc..(j + 1) * cc];
                        for i in 0..cc {
                            gr[i] += co * t[i] as f64;
                            gi[i] += si * t[i] as f64;
                        }
                    }
                    let mut put = |slot: usize, src: &[f64]| mix[slot * cc..(slot + 1) * cc].iter_mut().zip(src).for_each(|(d, s)| *d = *s as f32);
                    if f == 0 {
                        put(0, &gr);
                    } else if f == h {
                        put(1, &gr);
                    } else {
                        put(2 * f, &gr);
                        put(2 * f + 1, &gi);
                    }
                }
                cv.mixw = mix;
                cv.taps = vec![];
            }
        }
        cv
    }

    /// Direct algorithm: most rows per block.
    const DIRECT_ROWS: usize = 512;

    /// Direct algorithm: rows per block for a signal of `t` rows (enough blocks to balance).
    fn direct_rows(t: usize) -> usize {
        (t / MIN_BLOCKS).clamp(32, Self::DIRECT_ROWS)
    }

    /// Tiles per phase per block for a signal of `t` rows (a function of the conv and `t` only).
    fn qblk(&self, t: usize) -> usize {
        if let Alg::Sme(_) = self.alg {
            // SME path: blocks of up to 64 tiles at C = 128 (32 at C = 256) over all phases,
            // fewer for short signals so that the team still balances (multiples of 16 rows
            // for the mixing kernel where possible)
            let cap = sme_tiles() * 128 / self.c;
            let tiles = self.d * t.div_ceil(self.d).div_ceil(self.m);
            let want = (tiles / MIN_BLOCKS / 16 * 16).clamp(16.min(cap), cap);
            return (want / self.d).max(1);
        }
        let cap = (BLOCK_TILES * 128 / self.c).max(4);
        let tiles = (t.div_ceil(self.m) / MIN_BLOCKS).clamp(4, cap);
        (tiles / self.d).max(1)
    }

    /// Number of blocks (= statistics slots) for a signal of `t` rows.
    pub(crate) fn blocks(&self, t: usize) -> usize {
        let cv = self.pick(t);
        cv.blocks_own(t)
    }

    fn blocks_own(&self, t: usize) -> usize {
        match self.alg {
            Alg::Direct => t.div_ceil(Self::direct_rows(t)),
            _ => t.div_ceil(self.d).div_ceil(self.m).div_ceil(self.qblk(t)),
        }
    }

    /// This worker's part of the conv (blocks claimed dynamically, `Ctx::items`). `aff`: the
    /// prologue (None = identity).
    pub(crate) fn run(&self, ctx: &Ctx, t: usize, aff: Option<&Aff>, io: &Io, sc: &mut Scratch) {
        let cv = self.pick(t);
        for blk in ctx.items(cv.blocks_own(t)) {
            cv.block(blk, t, aff, io, sc);
        }
    }

    fn block(&self, blk: usize, t: usize, aff: Option<&Aff>, io: &Io, sc: &mut Scratch) {
        let (c, d) = (self.c, self.d);
        let p1 = (self.k - 1) / 2;
        assert!(io.xin.len() >= t * c && io.out.len() >= t * c);
        // SAFETY: during a conv pass nobody writes `xin` (team protocol: it is the previous
        // pass's output or an input that stays constant).
        let x = unsafe { io.xin.read() };
        let prol = |ts0: isize, ts1: isize, s: &mut Vec<f32>| {
            let rows = (ts1 - ts0) as usize;
            s.resize(rows * c, 0.0);
            for (ri, tt) in (ts0..ts1).enumerate() {
                let dst = &mut s[ri * c..ri * c + c];
                if tt < 0 || tt as usize >= t {
                    dst.fill(0.0);
                } else {
                    let tt = tt as usize;
                    match aff {
                        Some(a) => prologue_row(&x[tt * c..tt * c + c], a, dst),
                        None => dst.copy_from_slice(&x[tt * c..tt * c + c]),
                    }
                }
            }
        };
        let cc = c * c;
        let mut dg = diag::start();
        match self.alg {
            Alg::Sme(_) => {
                let g = self.sme_geom(blk, t);
                let diag = PARTS_ON.load(std::sync::atomic::Ordering::Relaxed);
                let t0 = std::time::Instant::now();
                let (nz, ny) = self.sme_buf_lens(&g);
                let mut zy = std::mem::take(&mut sc.ab);
                if zy.len() < nz + ny {
                    zy.resize(nz + ny, 0.0);
                }
                let (z, y) = zy.split_at_mut(nz);
                self.sme_fwd(&g, t, aff, io, &mut sc.s, z);
                diag::lap(Cat::SmeF, &mut dg);
                if diag {
                    part_add(1, t0);
                }
                let t1 = std::time::Instant::now();
                let _tok = SmeToken::take();
                self.sme_mix(&g, z, y);
                drop(_tok);
                diag::lap(Cat::SmeS, &mut dg);
                if diag {
                    part_add(2, t1);
                }
                let t2 = std::time::Instant::now();
                self.sme_epi(&g, t, io, blk, z, y, &mut sc.sm, &mut sc.sq);
                diag::lap(Cat::SmeE, &mut dg);
                if diag {
                    part_add(3, t2);
                    PARTS[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                sc.ab = zy;
            }
            Alg::Direct => {
                let rb = Self::direct_rows(t);
                let t0 = blk * rb;
                let t1 = (t0 + rb).min(t);
                let l = t1 - t0;
                prol(t0 as isize - (d * p1) as isize, (t1 + d * p1) as isize, &mut sc.s);
                sc.y.resize(l * c, 0.0);
                diag::lap(Cat::ConvPre, &mut dg);
                for j in 0..self.k {
                    sgemm(Trans::No, Trans::No, l, c, c, 1.0, &sc.s[j * d * c..], c, &self.taps[j * cc..(j + 1) * cc], c, if j == 0 { 0.0 } else { 1.0 }, &mut sc.y, c);
                }
                diag::lap(Cat::ConvGemm, &mut dg);
                sc.rows.clear();
                sc.rows.extend((t0..t1).map(|tt| (tt - t0, tt)));
                finish(&mut sc.y, &sc.rows, c, &self.bias, io, blk);
                diag::lap(Cat::ConvPost, &mut dg);
            }
            Alg::Wino | Alg::Fft(_) => {
                let (n, m, nz) = (self.n, self.m, self.nz);
                let qblk = self.qblk(t);
                let qs = blk * qblk;
                let q_all = t.div_ceil(d).div_ceil(m);
                let qe = (qs + qblk).min(q_all);
                let nq = qe - qs;
                let bt = d * nq;
                let ts0 = (d * qs * m) as isize - (d * p1) as isize;
                let ts1 = (d * ((qe - 1) * m + n)) as isize - (d * p1) as isize;
                prol(ts0, ts1, &mut sc.s);
                let cols = bt * c;
                sc.x.resize(n.max(m) * cols, 0.0);
                for i in 0..n {
                    for r in 0..d {
                        for q in qs..qe {
                            let b = r * nq + (q - qs);
                            // input u = q m - p1 + i of phase r: t = d u + r
                            let si = (d * (q * m + i) + r) - (d * qs * m);
                            sc.x[(i * bt + b) * c..(i * bt + b + 1) * c].copy_from_slice(&sc.s[si * c..si * c + c]);
                        }
                    }
                }
                sc.z.resize(nz * cols, 0.0);
                sc.y.resize(nz * cols, 0.0);
                diag::lap(Cat::ConvPre, &mut dg);
                let tok = SmeToken::take_gemm();
                sgemm(Trans::No, Trans::No, nz, cols, n, 1.0, &self.fwd, n, &sc.x, cols, 0.0, &mut sc.z, cols);
                if self.alg == Alg::Wino {
                    for a in 0..6 {
                        sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[a * cols..], c, &self.mixw[a * cc..(a + 1) * cc], c, 0.0, &mut sc.y[a * cols..], c);
                    }
                } else {
                    for s in 0..2 {
                        sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[s * cols..], c, &self.mixw[s * cc..(s + 1) * cc], c, 0.0, &mut sc.y[s * cols..], c);
                    }
                    for f in 1..n / 2 {
                        let (re, im) = (2 * f * cols, (2 * f + 1) * cols);
                        let gr = &self.mixw[2 * f * cc..(2 * f + 1) * cc];
                        let gi = &self.mixw[(2 * f + 1) * cc..(2 * f + 2) * cc];
                        let (ylo, yhi) = sc.y.split_at_mut(im);
                        // Re Y = Re Z Gr - Im Z Gi; Im Y = Re Z Gi + Im Z Gr
                        sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[re..], c, gr, c, 0.0, &mut ylo[re..], c);
                        sgemm(Trans::No, Trans::No, bt, c, c, -1.0, &sc.z[im..], c, gi, c, 1.0, &mut ylo[re..], c);
                        sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[re..], c, gi, c, 0.0, yhi, c);
                        sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[im..], c, gr, c, 1.0, yhi, c);
                    }
                }
                sgemm(Trans::No, Trans::No, m, cols, nz, 1.0, &self.inv, nz, &sc.y, cols, 0.0, &mut sc.x, cols);
                drop(tok);
                diag::lap(Cat::ConvGemm, &mut dg);
                sc.rows.clear();
                for i in 0..m {
                    for r in 0..d {
                        for q in qs..qe {
                            let tt = d * (q * m + i) + r;
                            if tt < t {
                                sc.rows.push((i * bt + r * nq + (q - qs), tt));
                            }
                        }
                    }
                }
                finish(&mut sc.x, &sc.rows, c, &self.bias, io, blk);
                diag::lap(Cat::ConvPost, &mut dg);
            }
        }
    }
}

/// Geometry of one block of the SME path (a function of the conv, `t` and the block index).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geom {
    /// first tile (per phase)
    pub qs: usize,
    /// tiles of the block (`d` times the tiles per phase), tile `b = d (q - qs) + r`
    pub bt: usize,
    /// 16-row blocks of the mixing GEMM, padded rows
    pub nblk: usize,
    pub rows: usize,
    /// prologue rows `[ts0, ts1)` (may reach outside `[0, t)`: zero padding)
    pub ts0: isize,
    pub ts1: isize,
}

impl GenConv {
    /// Uses the SME path.
    pub(crate) fn is_sme(&self, t: usize) -> bool {
        matches!(self.pick(t).alg, Alg::Sme(_))
    }

    /// The variant that runs a signal of `t` rows (public to the pipeline).
    pub(crate) fn variant(&self, t: usize) -> &GenConv {
        self.pick(t)
    }

    pub(crate) fn sme_geom(&self, blk: usize, t: usize) -> Geom {
        let (d, m, n) = (self.d, self.m, self.n);
        let p1 = (self.k - 1) / 2;
        let qblk = self.qblk(t);
        let qs = blk * qblk;
        let q_all = t.div_ceil(d).div_ceil(m);
        let qe = (qs + qblk).min(q_all);
        let nq = qe - qs;
        let bt = d * nq;
        let nblk = bt.div_ceil(16);
        Geom { qs, bt, nblk, rows: nblk * 16, ts0: (d * qs * m) as isize - (d * p1) as isize, ts1: (d * ((qe - 1) * m + n)) as isize - (d * p1) as isize }
    }

    /// Floats of the block's two transform-domain buffers: Z (also the SME inverse's output)
    /// and Y.
    pub(crate) fn sme_buf_lens(&self, g: &Geom) -> (usize, usize) {
        let np = self.nz;
        let ps = g.rows * self.c + 32;
        if !self.inv.is_empty() {
            assert!(16 * self.m.div_ceil(16) <= np);
        }
        (np * ps, np * ps)
    }

    /// Stage 1 (NEON): prologue of the block's input rows into `s`, then the forward transform
    /// of every tile into the packed planes `z` (`[planes][16-tile groups][C][16]`, plane
    /// stride `rows C + 32`; zero tiles past `bt`), 16 tiles x 4 channels at a time so that
    /// every 64-byte row of a plane is written whole. Tile order is q-major (`b = d (q - qs) + r`)
    /// so that a 16-tile group reads neighbouring rows also when dilated.
    pub(crate) fn sme_fwd(&self, g: &Geom, t: usize, aff: Option<&Aff>, io: &Io, s: &mut Vec<f32>, z: &mut [f32]) {
        use std::arch::aarch64::*;
        let Alg::Sme(xf) = self.alg else { panic!("sme_fwd on a non-SME conv") };
        let (c, d, n, m) = (self.c, self.d, self.n, self.m);
        let np = self.nz;
        assert!(io.xin.len() >= t * c);
        // SAFETY: during a conv pass nobody writes `xin` (team protocol).
        let x = unsafe { io.xin.read() };
        prologue_rows(x, t, c, aff, g.ts0, g.ts1, s);
        let zps = g.rows * c + 32;
        let bt = g.bt;
        let base = |b: usize| d * (b / d) * m + b % d;
        assert!(bt >= 1 && s.len() >= (base(bt - 1) + d * (n - 1) + 1) * c, "sme_fwd: prologue rows");
        assert!(z.len() >= np * zps);
        // SAFETY: NEON loads read s[(base(b) + d i) c + cg .. + 4] with b < bt, i < n,
        // cg + 4 <= c: inside the checked prologue span. Stores write
        // z[p zps + gi c 16 + (cg + j) 16 + 4 u .. + 4] with p < np, gi < nblk, j, u < 4,
        // cg + j < c: inside np * zps (checked).
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mut xv = [zero; MAX_N];
            let mut zt = [[zero; MAX_PLANES]; 16];
            for gi in 0..g.nblk {
                let zoff = gi * c * 16;
                for cg in (0..c).step_by(4) {
                    for (l, ztl) in zt.iter_mut().enumerate() {
                        let b = 16 * gi + l;
                        if b < bt {
                            let sp = s.as_ptr().add(base(b) * c + cg);
                            for (i, xi) in xv.iter_mut().enumerate().take(n) {
                                *xi = vld1q_f32(sp.add(i * d * c));
                            }
                            xf.fwd(&xv, ztl);
                        } else {
                            ztl[..np].fill(zero);
                        }
                    }
                    let zp = z.as_mut_ptr().add(zoff + cg * 16);
                    for p in 0..np {
                        let dst = zp.add(p * zps);
                        for u in 0..4 {
                            let tr = transpose4([zt[4 * u][p], zt[4 * u + 1][p], zt[4 * u + 2][p], zt[4 * u + 3][p]]);
                            vst1q_f32(dst.add(4 * u), tr[0]);
                            vst1q_f32(dst.add(16 + 4 * u), tr[1]);
                            vst1q_f32(dst.add(32 + 4 * u), tr[2]);
                            vst1q_f32(dst.add(48 + 4 * u), tr[3]);
                        }
                    }
                }
            }
        }
    }

    /// Stage 2 (SME unit): `y [planes][rows][C] = Z_p W_p` (plane stride `rows C + 32`), then
    /// for the FFT path the inverse DFT as a GEMM into `z`:
    /// `x [16 mb][rows C + 32] = Ainv [16 mb][planes] Y`.
    pub(crate) fn sme_mix(&self, g: &Geom, z: &mut [f32], y: &mut [f32]) {
        let (c, np, m) = (self.c, self.nz, self.m);
        let ps = g.rows * c + 32;
        assert!(self.wpack.len() == np * c * c && z.len() >= np * ps && y.len() >= np * ps);
        if self.prec == Precision::F32 {
            // SAFETY: SME2 is available (the SME path is only chosen when `sme::available()`; the
            // kernel also asserts it). A blocks: z + p ps + r c 16, k = c rows of 16 (inside
            // np ps); B panels: wpack + p c^2 + q c 64, c rows of 64 (inside np c^2); C tiles:
            // y + p ps + 16 r c + 64 q, 16 rows of 64 with ldc = c (inside np ps). `z` and `y` are
            // exclusively borrowed.
            unsafe { crate::sme::kernel_planes(z.as_ptr(), ps, c * 16, self.wpack.as_ptr(), c * c, c * 64, 64, c, y.as_mut_ptr(), ps, c, np, c / 64, g.nblk) };
        } else {
            self.int_mix(g, z, y);
        }
        if !self.inv.is_empty() {
            let mb = m.div_ceil(16);
            assert!(self.inv.len() == mb * np * 16 && 16 * mb <= np);
            // SAFETY: SME2 available (as above). A: inv + jb np 16, np rows of 16 (inside
            // mb np 16); B: y + 64 q + kk ps for kk < np, q < rows c / 64 (inside np ps);
            // C: z + (16 jb + i) ps + 64 q .. + 64, inside 16 mb ps <= np ps. Exclusive borrows.
            unsafe { crate::sme::kernel_planes(self.inv.as_ptr(), 0, np * 16, y.as_ptr(), 0, 64, ps, np, z.as_mut_ptr(), 0, ps, 1, g.rows * c / 64, mb) };
        }
    }

    /// Integer mixing (`Precision::Int8` / `Int16x8`): quantise the planes of `z` per (plane,
    /// row) into packed integer A blocks, `sme::kernel_planes_int` into `y` (as i32), then
    /// rescale `y` in place to f32 (`acc * (s_row * s_w)`).
    fn int_mix(&self, g: &Geom, z: &[f32], y: &mut [f32]) {
        use std::arch::aarch64::*;
        let kind = self.prec.kind().expect("int_mix with f32 precision");
        let (c, np) = (self.c, self.nz);
        let ps = g.rows * c + 32;
        let (way, eb) = (kind.way(), 4 / kind.way());
        let (nq, ks) = (c / 64, c / way);
        let a_bs = ks * 64;
        let a_ps = g.nblk * a_bs;
        let rows = g.rows;
        let qmax = self.prec.act_max();
        assert!(z.len() >= np * ps && y.len() >= np * ps && self.qw.len() == np * nq * ks * 256 && self.qws.len() == np * c && c % 4 == 0);
        QBUF.with(|qb| {
            let mut qb = qb.borrow_mut();
            let (qa, sa) = &mut *qb;
            if qa.len() < np * a_ps {
                qa.resize(np * a_ps, 0);
            }
            if sa.len() < np * rows {
                sa.resize(np * rows, 0.0);
            }
            // SAFETY: loads read z[p ps + gi c 16 + ch 16 + 4 u .. + 4] (p < np, gi < nblk,
            // ch < c, u < 4): inside np ps (rows = 16 nblk). Stores write qa[p a_ps + gi a_bs +
            // 64 step + 16 u .. + 16] with step < ks: inside np a_ps; sa[p rows + 16 gi + l].
            unsafe {
                for p in 0..np {
                    for gi in 0..g.nblk {
                        let zp = z.as_ptr().add(p * ps + gi * c * 16);
                        let mut mx = [vdupq_n_f32(0.0); 4];
                        for ch in 0..c {
                            for (u, m) in mx.iter_mut().enumerate() {
                                *m = vmaxq_f32(*m, vabsq_f32(vld1q_f32(zp.add(ch * 16 + 4 * u))));
                            }
                        }
                        let mut inv = [vdupq_n_f32(0.0); 4];
                        for u in 0..4 {
                            let mut m = [0f32; 4];
                            vst1q_f32(m.as_mut_ptr(), mx[u]);
                            let mut iv = [0f32; 4];
                            for j in 0..4 {
                                sa[p * rows + gi * 16 + 4 * u + j] = m[j] / qmax;
                                iv[j] = if m[j] > 0.0 { qmax / m[j] } else { 0.0 };
                            }
                            inv[u] = vld1q_f32(iv.as_ptr());
                        }
                        let qp = qa.as_mut_ptr().add(p * a_ps + gi * a_bs);
                        for cg in (0..c).step_by(4) {
                            for u in 0..4 {
                                let q = |j: usize| vreinterpretq_f32_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(zp.add((cg + j) * 16 + 4 * u)), inv[u])));
                                let t = transpose4([q(0), q(1), q(2), q(3)]);
                                let n16 = |v: float32x4_t| vqmovn_s32(vreinterpretq_s32_f32(v));
                                let (a01, a23) = (vcombine_s16(n16(t[0]), n16(t[1])), vcombine_s16(n16(t[2]), n16(t[3])));
                                if eb == 1 {
                                    // step cg / 4, lanes 4u .. 4u + 3, 4 channels each
                                    let b = vcombine_s8(vqmovn_s16(a01), vqmovn_s16(a23));
                                    vst1q_s8(qp.add((cg / 4) * 64 + 16 * u) as *mut i8, b);
                                } else {
                                    // steps cg / 2 (channels cg, cg + 1) and cg / 2 + 1
                                    let (v01, v23) = (vreinterpretq_u32_s16(a01), vreinterpretq_u32_s16(a23));
                                    vst1q_u32(qp.add((cg / 2) * 64 + 16 * u) as *mut u32, vuzp1q_u32(v01, v23));
                                    vst1q_u32(qp.add((cg / 2 + 1) * 64 + 16 * u) as *mut u32, vuzp2q_u32(v01, v23));
                                }
                            }
                        }
                    }
                }
            }
            let _ = way;
            // SAFETY: SME2 available (SME path). A: qa + p a_ps + r a_bs, ks steps of 64 bytes
            // (inside np a_ps); B: qw + (p nq + q) ks 256 + step 256, 256 bytes (inside qw,
            // asserted); C: y as i32 + p ps + 16 r c + 64 q, 16 rows of 64 (inside np ps).
            // `y` is exclusively borrowed, `qa` / `qw` are only read.
            unsafe {
                crate::sme::kernel_planes_int(kind, qa.as_ptr(), a_ps, a_bs, self.qw.as_ptr(), nq * ks * 256, ks * 256, 256, ks, y.as_mut_ptr() as *mut i32, ps, c, np, nq, g.nblk)
            };
            // SAFETY: y[p ps + r c + o .. + 4] (r < rows, o + 4 <= c) inside np ps; i32 and f32
            // have the same size and alignment, each element is read once and then overwritten.
            unsafe {
                for p in 0..np {
                    let ws = self.qws.as_ptr().add(p * c);
                    for r in 0..rows {
                        let s = sa[p * rows + r];
                        let yp = y.as_mut_ptr().add(p * ps + r * c);
                        for o in (0..c).step_by(4) {
                            let acc = vcvtq_f32_s32(vld1q_s32(yp.add(o) as *const i32));
                            vst1q_f32(yp.add(o), vmulq_f32(acc, vmulq_n_f32(vld1q_f32(ws.add(o)), s)));
                        }
                    }
                }
            }
        });
    }

    /// Stage 3 (NEON): per tile and 4 channels, the conv output (from `z` after the SME
    /// inverse, or the NEON inverse of `y`), then the epilogue (bias, residual, MRF modes) and
    /// the block's statistics into slot `blk` of `io.stats` (two-pass per tile, merged over
    /// tiles in f64 in tile order; `sm` / `sq` are scratch).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sme_epi(&self, g: &Geom, t: usize, io: &Io, blk: usize, z: &[f32], y: &[f32], sm: &mut Vec<f64>, sq: &mut Vec<f64>) {
        use std::arch::aarch64::*;
        let Alg::Sme(xf) = self.alg else { panic!("sme_epi on a non-SME conv") };
        let (c, d, m) = (self.c, self.d, self.m);
        let np = self.nz;
        let ps = g.rows * c + 32;
        let sme_inv = !self.inv.is_empty();
        assert!(y.len() >= np * ps && (!sme_inv || z.len() >= 16 * m.div_ceil(16) * ps));
        let out_len = io.out.len();
        assert!(out_len >= t * c && io.res.is_none_or(|r| r.len() >= t * c) && io.acc.is_none_or(|a| a.len() >= t * c));
        assert!(self.bias.len() == c);
        let want_stats = io.stats.is_some();
        sm.clear();
        sm.resize(c, 0.0);
        sq.clear();
        sq.resize(c, 0.0);
        let mut n_acc = 0f64;
        let epi = io.epi;
        let (outp, resp, accp) = (io.out, io.res, io.acc);
        // SAFETY: loads of y read y[p ps + b c + cg .. + 4] (p < np, b < bt <= rows,
        // cg + 4 <= c); with the SME inverse, loads of z read z[i ps + b c + cg .. + 4]
        // (i < m <= 16 mb). Output rows tt < t (checked per tile) of out / res / acc are inside
        // the asserted lengths; the rows of this block's tiles belong to this block only
        // (blocks partition the tiles, one worker per block), `res` row tt is read before `out`
        // row tt (possibly the same buffer) is written, and `acc` differs from `out`. `sm` /
        // `sq` have c elements.
        unsafe {
            let zero = vdupq_n_f32(0.0);
            let mut ylo = [zero; MAX_PLANES];
            let mut o = [zero; MAX_N];
            let op = outp.as_ptr();
            let rp = resp.map(|r| r.as_ptr() as *const f32);
            let ap = accp.map(|a| a.as_ptr());
            let three = vdupq_n_f32(3.0);
            let smp = sm.as_mut_ptr();
            let sqp = sq.as_mut_ptr();
            for b in 0..g.bt {
                let (r, q) = (b % d, g.qs + b / d);
                // valid outputs of this tile
                let t0 = d * q * m + r;
                let cnt = if t0 >= t { 0 } else { m.min((t - 1 - t0) / d + 1) };
                if cnt == 0 {
                    continue;
                }
                let (nb, na) = (cnt as f64, n_acc);
                let nab = na + nb;
                let fb = vdupq_n_f64(nb / nab);
                let fab = vdupq_n_f64(na * nb / nab);
                let inv_cnt = 1.0 / cnt as f32;
                for cg in (0..c).step_by(4) {
                    if sme_inv {
                        let xp = z.as_ptr().add(b * c + cg);
                        for (i, oi) in o.iter_mut().enumerate().take(cnt) {
                            *oi = vld1q_f32(xp.add(i * ps));
                        }
                    } else {
                        let yp = y.as_ptr().add(b * c + cg);
                        for (p, yl) in ylo.iter_mut().enumerate().take(np) {
                            *yl = vld1q_f32(yp.add(p * ps));
                        }
                        xf.inv(&ylo, &mut o);
                    }
                    let bv = vld1q_f32(self.bias.as_ptr().add(cg));
                    let mut s1 = zero;
                    for (i, oi) in o.iter_mut().enumerate().take(cnt) {
                        let row = (t0 + d * i) * c + cg;
                        let mut v = vaddq_f32(*oi, bv);
                        if let Some(rp) = rp {
                            v = vaddq_f32(v, vld1q_f32(rp.add(row)));
                        }
                        match epi {
                            Epi::AccAvg(slope) => {
                                let a = ap.expect("AccAvg needs acc").add(row);
                                // (a + v) / 3 as the scalar path computes it
                                let mut yv = vdivq_f32(vaddq_f32(vld1q_f32(a), v), three);
                                if slope > 0.0 {
                                    yv = vmaxq_f32(yv, vmulq_n_f32(yv, slope));
                                }
                                vst1q_f32(a, yv);
                                v = yv;
                            }
                            e => {
                                vst1q_f32(op.add(row), v);
                                if let Some(ap) = ap {
                                    let a = ap.add(row);
                                    match e {
                                        Epi::AccSet => vst1q_f32(a, v),
                                        Epi::AccAdd => vst1q_f32(a, vaddq_f32(vld1q_f32(a), v)),
                                        _ => {}
                                    }
                                }
                            }
                        }
                        *oi = v;
                        s1 = vaddq_f32(s1, v);
                    }
                    if want_stats {
                        // two-pass over the tile's values (still in registers), then Chan's
                        // merge into the block's running (mean, M2) in f64
                        let mean_t = vmulq_n_f32(s1, inv_cnt);
                        let mut q2 = zero;
                        for oi in o.iter().take(cnt) {
                            let dv = vsubq_f32(*oi, mean_t);
                            q2 = vfmaq_f32(q2, dv, dv);
                        }
                        for h in 0..2 {
                            let (mt, qt) = if h == 0 { (vcvt_f64_f32(vget_low_f32(mean_t)), vcvt_f64_f32(vget_low_f32(q2))) } else { (vcvt_high_f64_f32(mean_t), vcvt_high_f64_f32(q2)) };
                            let mp = smp.add(cg + 2 * h);
                            let qp = sqp.add(cg + 2 * h);
                            let ma = vld1q_f64(mp);
                            let dl = vsubq_f64(mt, ma);
                            vst1q_f64(mp, vfmaq_f64(ma, dl, fb));
                            vst1q_f64(qp, vfmaq_f64(vaddq_f64(vld1q_f64(qp), qt), vmulq_f64(dl, dl), fab));
                        }
                    }
                }
                n_acc = nab;
            }
        }
        if let Some(st) = io.stats {
            let w = slot_len(c);
            // SAFETY: slot `blk` is written only by the worker that owns block `blk`.
            let slot = unsafe { st.part(blk * w, (blk + 1) * w) };
            slot[0] = n_acc as f32;
            for j in 0..c {
                slot[1 + j] = sm[j] as f32;
                slot[1 + c + j] = sq[j] as f32;
            }
        }
    }
}

/// Prologue rows `[ts0, ts1)` of `x [t][c]` into `s` (zero outside `[0, t)`).
fn prologue_rows(x: &[f32], t: usize, c: usize, aff: Option<&Aff>, ts0: isize, ts1: isize, s: &mut Vec<f32>) {
    let rows = (ts1 - ts0) as usize;
    if s.len() < rows * c {
        s.resize(rows * c, 0.0);
    }
    for (ri, tt) in (ts0..ts1).enumerate() {
        let dst = &mut s[ri * c..ri * c + c];
        if tt < 0 || tt as usize >= t {
            dst.fill(0.0);
        } else {
            let tt = tt as usize;
            match aff {
                Some(a) => prologue_row(&x[tt * c..tt * c + c], a, dst),
                None => dst.copy_from_slice(&x[tt * c..tt * c + c]),
            }
        }
    }
}

/// Epilogue over `rows` = (row of `o`, output time t): v = o + bias (+ res[t]); stores per
/// `io.epi`; `o` rows are overwritten with the stored value; the block's statistics go to slot
/// `blk` of `io.stats`.
fn finish(o: &mut [f32], rows: &[(usize, usize)], c: usize, bias: &[f32], io: &Io, blk: usize) {
    for &(oi, tt) in rows {
        let v = &mut o[oi * c..oi * c + c];
        v.iter_mut().zip(bias).for_each(|(v, b)| *v += *b);
        if let Some(r) = io.res {
            // SAFETY: row tt belongs to this block (blocks partition the rows, one worker per
            // block); this shared borrow ends before `out` (possibly the same buffer) is borrowed.
            let r = unsafe { r.part_ref(tt * c, tt * c + c) };
            v.iter_mut().zip(r).for_each(|(v, r)| *v += *r);
        }
        match io.epi {
            Epi::AccAvg(slope) => {
                let a = io.acc.expect("AccAvg needs acc");
                // SAFETY: row tt of `acc` belongs to this block; no other reference to it.
                let a = unsafe { a.part(tt * c, tt * c + c) };
                for (a, v) in a.iter_mut().zip(v.iter_mut()) {
                    let y = (*a + *v) / 3.0;
                    let y = if slope > 0.0 { y.max(y * slope) } else { y };
                    *a = y;
                    *v = y;
                }
            }
            e => {
                // SAFETY: row tt of `out` belongs to this block; no other reference to it.
                unsafe { io.out.part(tt * c, tt * c + c) }.copy_from_slice(v);
                if let Some(a) = io.acc {
                    // SAFETY: as above, for `acc` (a different buffer from `out`).
                    let a = unsafe { a.part(tt * c, tt * c + c) };
                    match e {
                        Epi::AccSet => a.copy_from_slice(v),
                        Epi::AccAdd => a.iter_mut().zip(v.iter()).for_each(|(a, y)| *a += *y),
                        _ => {}
                    }
                }
            }
        }
    }
    if let Some(st) = io.stats {
        let w = slot_len(c);
        // SAFETY: slot `blk` is written only by the worker that owns block `blk`.
        let slot = unsafe { st.part(blk * w, (blk + 1) * w) };
        block_stats(o, rows, c, slot);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn sin2_4_matches_f64() {
        use std::arch::aarch64::*;
        let mut worst = 0f64;
        for i in -2_000_000i32..2_000_000 {
            let y = i as f32 * 1.7e-4;
            // SAFETY: register-only NEON arithmetic.
            let s2 = unsafe { vgetq_lane_f32::<0>(super::sin2_4(vdupq_n_f32(y))) };
            let e = (s2 as f64 - (y as f64).sin().powi(2)).abs();
            worst = worst.max(e);
        }
        assert!(worst < 4e-7, "sin2_4: max abs error {worst:e}");
    }

    use super::*;
    use crate::cpu_vocoder::team;

    /// The SME path (NEON transforms + `sme::kernel_planes`) against an f64 direct convolution,
    /// with a residual, the MRF epilogue modes and the statistics, for 1 and 5 workers.
    #[test]
    fn sme_path_matches_direct_f64() {
        if !crate::sme::available() {
            return;
        }
        let c = 64;
        let mut seed = 3u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        };
        for (k, xfs) in [(3usize, vec![Xf::Wino6, Xf::Wino4]), (7, vec![Xf::Fft32]), (11, vec![Xf::Fft32])] {
            for d in [1usize, 3, 5] {
                for t in [1usize, 2, 5, 23, 64, 129, 700, 2900] {
                    let taps: Vec<f32> = (0..k * c * c).map(|_| rnd() * 0.3).collect();
                    let bias: Vec<f32> = (0..c).map(|_| rnd()).collect();
                    let x: Vec<f32> = (0..t * c).map(|_| rnd()).collect();
                    let acc0: Vec<f32> = (0..t * c).map(|_| rnd()).collect();
                    let p = d * (k - 1) / 2;
                    let mut want = vec![0f64; t * c];
                    for tt in 0..t {
                        for o in 0..c {
                            let mut s = bias[o] as f64;
                            for j in 0..k {
                                let ti = tt as isize + (d * j) as isize - p as isize;
                                if ti < 0 || ti as usize >= t {
                                    continue;
                                }
                                for ci in 0..c {
                                    s += x[ti as usize * c + ci] as f64 * taps[(j * c + ci) * c + o] as f64;
                                }
                            }
                            want[tt * c + o] = s + x[tt * c + o] as f64;
                        }
                    }
                    let mx = want.iter().fold(1f64, |m, v| m.max(v.abs()));
                    for &xf in &xfs {
                        let cv = GenConv::new(taps.clone(), bias.clone(), k, d, Alg::Sme(xf));
                        for (epi, workers) in [(Epi::Store, 1usize), (Epi::AccAdd, 5), (Epi::AccAvg(0.1), 3)] {
                            let mut xin = x.clone();
                            let mut out = vec![0f32; t * c];
                            let mut acc = acc0.clone();
                            let nb = cv.blocks(t);
                            let mut slots = vec![0f32; nb * slot_len(c)];
                            let (bx, bo, ba, bs) = (Buf::of(&mut xin), Buf::of(&mut out), Buf::of(&mut acc), Buf::of(&mut slots));
                            let io = Io { xin: bx, res: Some(bx), out: bo, acc: Some(ba), epi, stats: Some(bs) };
                            team::run(workers, |ctx| {
                                let mut sc = Scratch::default();
                                cv.run(ctx, t, None, &io, &mut sc);
                            });
                            let got: Vec<f64> = match epi {
                                Epi::AccAvg(sl) => (0..t * c)
                                    .map(|i| {
                                        let y = (acc0[i] as f64 + want[i]) / 3.0;
                                        let _ = sl;
                                        let g = acc[i] as f64;
                                        // compare before the LeakyReLU: invert it on the result
                                        let gy = if g < 0.0 { g / 0.1 } else { g };
                                        gy - y + want[i]
                                    })
                                    .collect(),
                                Epi::AccAdd => {
                                    assert!(acc.iter().zip(&acc0).zip(&out).all(|((a, a0), o)| (*a - (*a0 + *o)).abs() <= 1e-5 * (1.0 + a.abs())));
                                    out.iter().map(|v| *v as f64).collect()
                                }
                                _ => out.iter().map(|v| *v as f64).collect(),
                            };
                            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
                            assert!(err <= 2e-5 * mx, "{xf:?} k {k} d {d} t {t} {epi:?}: err {err} (max {mx})");
                            let st = Stats::from_slots(&slots, nb, c);
                            assert_eq!(st.n as usize, t);
                            let vals: Vec<f64> = match epi {
                                Epi::AccAvg(_) => acc.iter().map(|v| *v as f64).collect(),
                                _ => out.iter().map(|v| *v as f64).collect(),
                            };
                            for o in 0..c {
                                let mean = (0..t).map(|tt| vals[tt * c + o]).sum::<f64>() / t as f64;
                                let var = (0..t).map(|tt| (vals[tt * c + o] - mean).powi(2)).sum::<f64>() / t as f64;
                                assert!((st.mean[o] - mean).abs() <= 1e-5 * (1.0 + mean.abs()), "mean");
                                assert!((st.var(o) - var).abs() <= 1e-4 * (1e-3 + var), "var {} vs {var}", st.var(o));
                            }
                        }
                    }
                }
            }
        }
    }

    /// The integer mixing modes (round 5) against an f64 direct convolution: errors of the
    /// expected size for 8- / 16-bit activations and 8-bit weights, and the same bits for any
    /// team size.
    #[test]
    fn int_mixing_is_close_and_deterministic() {
        if !crate::sme::available() {
            return;
        }
        let c = 128;
        let mut seed = 5u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        };
        for (k, xf) in [(3usize, Xf::Wino6), (11, Xf::Fft32)] {
            let (d, t) = (3usize, 1500usize);
            let taps: Vec<f32> = (0..k * c * c).map(|_| rnd() * 0.1).collect();
            let bias = vec![0f32; c];
            let x: Vec<f32> = (0..t * c).map(|_| rnd()).collect();
            let p = d * (k - 1) / 2;
            let mut want = vec![0f64; t * c];
            for tt in 0..t {
                for o in 0..c {
                    let mut s = 0f64;
                    for j in 0..k {
                        let ti = tt as isize + (d * j) as isize - p as isize;
                        if ti >= 0 && (ti as usize) < t {
                            for ci in 0..c {
                                s += x[ti as usize * c + ci] as f64 * taps[(j * c + ci) * c + o] as f64;
                            }
                        }
                    }
                    want[tt * c + o] = s;
                }
            }
            let den = want.iter().map(|v| v * v).sum::<f64>().sqrt();
            // measured on this data: int16 x int8 2.2e-2 (k 3) / 8.6e-3 (k 11), int8 3.4e-2 / 1.2e-2;
            // the bounds leave ~1.8x room and still catch an exact (f32) or broken path
            for (prec, tol) in [(Precision::Int16x8, 4e-2), (Precision::Int8, 6e-2)] {
                let cv = GenConv::new(taps.clone(), bias.clone(), k, d, Alg::Sme(xf)).with_precision(prec);
                let mut outs = vec![];
                for workers in [1usize, 4] {
                    let mut xin = x.clone();
                    let mut out = vec![0f32; t * c];
                    let (bx, bo) = (Buf::of(&mut xin), Buf::of(&mut out));
                    let io = Io { xin: bx, res: None, out: bo, acc: None, epi: Epi::Store, stats: None };
                    team::run(workers, |ctx| {
                        let mut sc = Scratch::default();
                        cv.run(ctx, t, None, &io, &mut sc);
                    });
                    outs.push(out);
                }
                assert!(outs[0].iter().zip(&outs[1]).all(|(a, b)| a.to_bits() == b.to_bits()), "{prec:?}: team size changed the bits");
                let num = outs[0].iter().zip(&want).map(|(a, b)| (*a as f64 - b).powi(2)).sum::<f64>().sqrt();
                let rel = num / den;
                assert!(rel < tol && rel > tol / 100.0, "{prec:?} k {k}: rel L2 {rel:e} (tolerance {tol:e})");
            }
        }
    }

    /// Every algorithm against an f64 direct convolution, over awkward lengths and dilations.
    #[test]
    fn algorithms_match_direct_f64() {
        let c = 8;
        let mut seed = 1u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        };
        for (k, algs) in [(3usize, vec![Alg::Direct, Alg::Wino, Alg::Fft(8)]), (7, vec![Alg::Direct, Alg::Fft(16), Alg::Fft(32)]), (11, vec![Alg::Direct, Alg::Fft(16), Alg::Fft(64)])] {
            for d in [1usize, 3, 5] {
                for t in [1usize, 2, 5, 17, 64, 129, 700] {
                    let taps: Vec<f32> = (0..k * c * c).map(|_| rnd()).collect();
                    let bias: Vec<f32> = (0..c).map(|_| rnd()).collect();
                    let x: Vec<f32> = (0..t * c).map(|_| rnd()).collect();
                    let p = d * (k - 1) / 2;
                    let mut want = vec![0f64; t * c];
                    for tt in 0..t {
                        for o in 0..c {
                            let mut s = bias[o] as f64;
                            for j in 0..k {
                                let ti = tt as isize + (d * j) as isize - p as isize;
                                if ti < 0 || ti as usize >= t {
                                    continue;
                                }
                                for ci in 0..c {
                                    s += x[ti as usize * c + ci] as f64 * taps[(j * c + ci) * c + o] as f64;
                                }
                            }
                            want[tt * c + o] = s + x[tt * c + o] as f64; // with residual
                        }
                    }
                    for &alg in &algs {
                        let cv = GenConv::new(taps.clone(), bias.clone(), k, d, alg);
                        let mut xin = x.clone();
                        let mut out = vec![0f32; t * c];
                        let nb = cv.blocks(t);
                        let mut slots = vec![0f32; nb * slot_len(c)];
                        let (bx, bo, bs) = (Buf::of(&mut xin), Buf::of(&mut out), Buf::of(&mut slots));
                        let io = Io { xin: bx, res: Some(bx), out: bo, acc: None, epi: Epi::Store, stats: Some(bs) };
                        team::run(3, |ctx| {
                            let mut sc = Scratch::default();
                            cv.run(ctx, t, None, &io, &mut sc);
                        });
                        let mx = want.iter().fold(1f64, |m, v| m.max(v.abs()));
                        let err = out.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
                        assert!(err <= 2e-5 * mx, "k {k} d {d} t {t} {alg:?}: err {err} (max {mx})");
                        // statistics
                        let st = Stats::from_slots(&slots, nb, c);
                        assert_eq!(st.n as usize, t);
                        for o in 0..c {
                            let mean = (0..t).map(|tt| out[tt * c + o] as f64).sum::<f64>() / t as f64;
                            let var = (0..t).map(|tt| (out[tt * c + o] as f64 - mean).powi(2)).sum::<f64>() / t as f64;
                            assert!((st.mean[o] - mean).abs() <= 1e-5 * (1.0 + mean.abs()), "mean");
                            assert!((st.var(o) - var).abs() <= 1e-4 * (1e-3 + var), "var {} vs {var}", st.var(o));
                        }
                    }
                }
            }
        }
    }
}
