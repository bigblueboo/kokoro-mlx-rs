//! Spike (round 4): the generator's stage-1 MRF (C = 128, resblocks k = 3 / 7 / 11, dilations
//! 1 / 3 / 5, AdaIN + Snake) on the CPU with Accelerate sgemm (SME) + NEON, against the GPU's
//! `Generator::mrf(1, ..)` on the same input (fixture `gen1_ups + gen1_x_source`).
//!
//! Every conv is a "transform-domain" conv on blocks of tiles:
//!   gather (AdaIN affine + Snake applied once per input row of the block, zero padding) ->
//!   forward transform as one GEMM `Z [nz, B*C] = F [nz, n] X [n, B*C]` ->
//!   mix (per transform point: Winograd `Z_a U_a`, or per frequency the complex product as
//!   4 real GEMMs `[B, C] x [C, C]`) ->
//!   inverse transform as one GEMM `O [m, B*C] = A [m, nz] Y [nz, B*C]` ->
//!   epilogue (bias, residual, MRF average, f64 per-channel sums for the next AdaIN).
//! `direct` runs a conv as k accumulated GEMMs on shifted row pointers (no tiling).
//! A dilated conv runs on its polyphase components (tiles of one phase are strided rows).
//!
//! Usage: bench_cpu_vocoder [--case c4_10s] [--workers 8] [--blas multi|single]
//!        [--k3 direct|wino] [--k7 direct|fft16|fft32|fft64] [--k11 direct|fft32|fft64|fft128]
//!        [--tiles 64] [--reps 5] [--gpu] [--profile]
use anyhow::{ensure, Result};
use kokoro_mlx::accel::{sgemm, Trans};
use kokoro_mlx::decoder::Decoder;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;
use std::sync::Barrier;
use std::time::Instant;

fn host(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

// ---------------------------------------------------------------------------------------------
// sin (Cephes sinf, branch-free so the channel loops vectorise)
// ---------------------------------------------------------------------------------------------

#[inline(always)]
fn sin_f32(x: f32) -> f32 {
    let j = (x * std::f32::consts::FRAC_2_PI).round_ties_even();
    let r = j.mul_add(-1.570_312_5, x);
    let r = j.mul_add(-4.837_513e-4, r);
    let r = j.mul_add(-7.549_79e-8, r);
    let q = j as i32;
    let z = r * r;
    let s = (z * r).mul_add((-1.951_529_6e-4f32).mul_add(z, 8.332_161e-3).mul_add(z, -1.666_665_5e-1), r);
    let c = (z * z).mul_add((2.443_315_7e-5f32).mul_add(z, -1.388_731_6e-3).mul_add(z, 4.166_664_6e-2), (-0.5f32).mul_add(z, 1.0));
    let v = if q & 1 != 0 { c } else { s };
    if q & 2 != 0 {
        -v
    } else {
        v
    }
}

// ---------------------------------------------------------------------------------------------
// Conv weights / algorithms
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Alg {
    Direct,
    Wino,
    Fft(usize),
}

impl Alg {
    fn parse(s: &str) -> Alg {
        match s {
            "direct" => Alg::Direct,
            "wino" => Alg::Wino,
            _ if s.starts_with("fft") => Alg::Fft(s[3..].parse().expect("fft<n>")),
            _ => panic!("unknown alg {s}"),
        }
    }
}

struct Conv {
    k: usize,
    d: usize,
    c: usize,
    alg: Alg,
    /// `[k][cin][cout]`
    taps: Vec<f32>,
    bias: Vec<f32>,
    /// tile length (inputs) / outputs per tile / transform points
    n: usize,
    m: usize,
    nz: usize,
    /// forward transform `[nz][n]`, inverse `[m][nz]`
    fwd: Vec<f32>,
    inv: Vec<f32>,
    /// mix weights: Winograd `[6][C][C]`; FFT: slot 0 `[C][C]` (DC), slot 1 (Nyquist), then per
    /// complex frequency f = 1..n/2-1: Gr, Gi (each `[C][C]`)
    mixw: Vec<f32>,
}

fn load_conv(w: &Weights, prefix: &str, k: usize, d: usize, alg: Alg) -> Conv {
    let v = host(&w.get(&format!("{prefix}.weight_v")).unwrap()); // [out, in, k]
    let g = host(&w.get(&format!("{prefix}.weight_g")).unwrap()); // [out]
    let bias = host(&w.get(&format!("{prefix}.bias")).unwrap());
    let c = bias.len();
    assert_eq!(v.len(), c * c * k);
    let mut taps = vec![0f32; k * c * c];
    for o in 0..c {
        let row = &v[o * c * k..(o + 1) * c * k];
        let norm = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let sc = g[o] as f64 / norm;
        for ci in 0..c {
            for j in 0..k {
                taps[(j * c + ci) * c + o] = (row[ci * k + j] as f64 * sc) as f32;
            }
        }
    }
    let mut cv = Conv { k, d, c, alg, taps, bias, n: 0, m: 0, nz: 0, fwd: vec![], inv: vec![], mixw: vec![] };
    match alg {
        Alg::Direct => {}
        Alg::Wino => {
            assert_eq!(k, 3);
            cv.n = 6;
            cv.m = 4;
            cv.nz = 6;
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
            let mut u = vec![0f32; 6 * c * c];
            for a in 0..6 {
                for i in 0..c * c {
                    let mut s = 0f64;
                    for j in 0..3 {
                        s += gm[a * 3 + j] * cv.taps[j * c * c + i] as f64;
                    }
                    u[a * c * c + i] = s as f32;
                }
            }
            cv.mixw = u;
        }
        Alg::Fft(n) => {
            assert!(n > k && n.is_power_of_two());
            let m = n - k + 1;
            cv.n = n;
            cv.m = m;
            cv.nz = n;
            let h = n / 2;
            let ang = |f: usize, i: usize| 2.0 * std::f64::consts::PI * ((f * i) % n) as f64 / n as f64;
            // rows: 0 = Re X0, 1 = Re X_{n/2}, 2f = Re X_f, 2f + 1 = Im X_f (f = 1..h-1)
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
            for i in 0..m {
                let s = 1.0 / n as f64;
                inv[i * n] = s as f32;
                inv[i * n + 1] = (if i % 2 == 0 { s } else { -s }) as f32;
                for f in 1..h {
                    inv[i * n + 2 * f] = (2.0 * s * ang(f, i).cos()) as f32;
                    inv[i * n + 2 * f + 1] = (-2.0 * s * ang(f, i).sin()) as f32;
                }
            }
            cv.fwd = fwd;
            cv.inv = inv;
            // G_f = sum_j W_j e^{+2 pi i f j / n}
            let cc = c * c;
            let mut mix = vec![0f32; 2 * h * cc];
            for f in 0..=h {
                let (mut gr, mut gi) = (vec![0f64; cc], vec![0f64; cc]);
                for j in 0..k {
                    let (co, si) = (ang(f, j).cos(), ang(f, j).sin());
                    let t = &cv.taps[j * cc..(j + 1) * cc];
                    for i in 0..cc {
                        gr[i] += co * t[i] as f64;
                        gi[i] += si * t[i] as f64;
                    }
                }
                let slot = |s: usize, src: &[f64], mix: &mut Vec<f32>| {
                    for i in 0..cc {
                        mix[s * cc + i] = src[i] as f32;
                    }
                };
                if f == 0 {
                    slot(0, &gr, &mut mix);
                } else if f == h {
                    slot(1, &gr, &mut mix);
                } else {
                    slot(2 * f, &gr, &mut mix);
                    slot(2 * f + 1, &gi, &mut mix);
                }
            }
            cv.mixw = mix;
        }
    }
    cv
}

struct AdaIn {
    /// gamma then beta, `[2C]` (= fc(s))
    h: Vec<f32>,
    alpha: Vec<f32>,
    ialpha: Vec<f32>,
}

fn load_adain(w: &Weights, prefix: &str, alpha_key: &str, s: &[f32]) -> AdaIn {
    let fw = host(&w.get(&format!("{prefix}.fc.weight")).unwrap()); // [2C, 128]
    let fb = host(&w.get(&format!("{prefix}.fc.bias")).unwrap());
    let c2 = fb.len();
    let mut h = vec![0f32; c2];
    for o in 0..c2 {
        let mut acc = 0f64;
        for i in 0..s.len() {
            acc += fw[o * s.len() + i] as f64 * s[i] as f64;
        }
        h[o] = (acc + fb[o] as f64) as f32;
    }
    let alpha = host(&w.get(alpha_key).unwrap());
    let ialpha = alpha.iter().map(|a| 1.0 / a).collect();
    AdaIn { h, alpha, ialpha }
}

struct ResBlock {
    convs1: Vec<Conv>,
    convs2: Vec<Conv>,
    ad1: Vec<AdaIn>,
    ad2: Vec<AdaIn>,
}

// ---------------------------------------------------------------------------------------------
// Shared buffers between the workers (disjoint writes, barrier-separated reads)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Buf {
    p: *mut f32,
    len: usize,
}
// SAFETY: a `Buf` is only a pointer + length into a Vec that outlives the worker scope; the
// protocol (each worker writes only its own rows of a buffer during one phase, a barrier separates
// phases, and nobody reads a buffer in a phase where it is written except the writer's own rows)
// makes the accesses race-free.
unsafe impl Send for Buf {}
unsafe impl Sync for Buf {}

impl Buf {
    fn of(v: &mut [f32]) -> Self {
        Buf { p: v.as_mut_ptr(), len: v.len() }
    }
    /// SAFETY (caller): no other thread writes `[0, len)` during the borrow.
    unsafe fn read(&self) -> &[f32] {
        std::slice::from_raw_parts(self.p, self.len)
    }
    /// SAFETY (caller): `[a, b)` is accessed by no other thread during the borrow.
    unsafe fn rows_mut(&self, a: usize, b: usize) -> &mut [f32] {
        assert!(a <= b && b <= self.len);
        std::slice::from_raw_parts_mut(self.p.add(a), b - a)
    }
}

/// Per-channel prologue: v = (x - mean) * sc + beta; v + ialpha * sin(alpha v)^2.
#[derive(Clone)]
struct Aff {
    mu: Vec<f32>,
    sc: Vec<f32>,
    be: Vec<f32>,
    al: Vec<f32>,
    ial: Vec<f32>,
}

/// Running per-channel statistics (count, mean, M2), merged with Chan et al.'s formula.
#[derive(Clone)]
struct Stats {
    n: f64,
    mean: Vec<f64>,
    m2: Vec<f64>,
}

impl Stats {
    fn new(c: usize) -> Self {
        Stats { n: 0.0, mean: vec![0.0; c], m2: vec![0.0; c] }
    }
    fn reset(&mut self) {
        self.n = 0.0;
        self.mean.fill(0.0);
        self.m2.fill(0.0);
    }
    fn merge_parts(&mut self, nb: f64, mb: impl Iterator<Item = f64>, qb: impl Iterator<Item = f64>) {
        if nb == 0.0 {
            return;
        }
        let na = self.n;
        let nab = na + nb;
        for ((ma, qa), (mb, qb)) in self.mean.iter_mut().zip(self.m2.iter_mut()).zip(mb.zip(qb)) {
            let dl = mb - *ma;
            *ma += dl * (nb / nab);
            *qa += qb + dl * dl * (na * nb / nab);
        }
        self.n = nab;
    }
    fn merge(&mut self, o: &Stats) {
        self.merge_parts(o.n, o.mean.iter().copied(), o.m2.iter().copied());
    }
}

/// Mean / M2 of the rows `idx` of `o` (row length c) in f32, two passes, merged into `st`.
fn block_stats(o: &[f32], idx: &[(usize, usize)], c: usize, tmp: &mut Vec<f32>, st: &mut Stats) {
    if idx.is_empty() {
        return;
    }
    tmp.clear();
    tmp.resize(2 * c, 0.0);
    let (sm, q) = tmp.split_at_mut(c);
    for &(oi, _) in idx {
        sm.iter_mut().zip(&o[oi * c..oi * c + c]).for_each(|(s, v)| *s += *v);
    }
    let inv = 1.0 / idx.len() as f32;
    sm.iter_mut().for_each(|s| *s *= inv);
    for &(oi, _) in idx {
        q.iter_mut().zip(&o[oi * c..oi * c + c]).zip(sm.iter()).for_each(|((q, v), m)| {
            let dv = *v - *m;
            *q = dv.mul_add(dv, *q);
        });
    }
    st.merge_parts(idx.len() as f64, sm.iter().map(|v| *v as f64), q.iter().map(|v| *v as f64));
}

fn affine(stats: &[Stats], ad: &AdaIn) -> Aff {
    let c = ad.alpha.len();
    let mut all = Stats::new(c);
    for s in stats {
        all.merge(s);
    }
    let mut f = Aff { mu: vec![0.0; c], sc: vec![0.0; c], be: vec![0.0; c], al: ad.alpha.clone(), ial: ad.ialpha.clone() };
    for i in 0..c {
        let var = all.m2[i] / all.n;
        f.mu[i] = all.mean[i] as f32;
        let rstd = 1.0 / ((var as f32) + 1e-5).sqrt();
        f.sc[i] = (1.0 + ad.h[i]) * rstd;
        f.be[i] = ad.h[c + i];
    }
    f
}

#[inline(always)]
fn prologue_row(x: &[f32], a: &Aff, out: &mut [f32]) {
    let c = x.len();
    assert!(c % 4 == 0 && out.len() == c && a.mu.len() == c && a.sc.len() == c && a.be.len() == c && a.al.len() == c && a.ial.len() == c);
    use std::arch::aarch64::*;
    // SAFETY: every load/store is at k..k+4 <= c on slices of length c (checked above).
    unsafe {
        let d = |v: f32| vdupq_n_f32(v);
        for k in (0..c).step_by(4) {
            let xv = vld1q_f32(x.as_ptr().add(k));
            let v = vfmaq_f32(vld1q_f32(a.be.as_ptr().add(k)), vsubq_f32(xv, vld1q_f32(a.mu.as_ptr().add(k))), vld1q_f32(a.sc.as_ptr().add(k)));
            let ax = vmulq_f32(vld1q_f32(a.al.as_ptr().add(k)), v);
            // sin(ax): Cephes, reduction by pi/2
            let j = vrndnq_f32(vmulq_f32(ax, d(std::f32::consts::FRAC_2_PI)));
            let r = vfmaq_f32(ax, j, d(-1.570_312_5));
            let r = vfmaq_f32(r, j, d(-4.837_513e-4));
            let r = vfmaq_f32(r, j, d(-7.549_79e-8));
            let q = vcvtq_s32_f32(j);
            let z = vmulq_f32(r, r);
            let ps = vfmaq_f32(d(-1.666_665_5e-1), vfmaq_f32(d(8.332_161e-3), d(-1.951_529_6e-4), z), z);
            let s = vfmaq_f32(r, vmulq_f32(z, r), ps);
            let pc = vfmaq_f32(d(4.166_664_6e-2), vfmaq_f32(d(-1.388_731_6e-3), d(2.443_315_7e-5), z), z);
            let cc = vfmaq_f32(vfmaq_f32(d(1.0), d(-0.5), z), vmulq_f32(z, z), pc);
            let odd = vtstq_s32(q, vdupq_n_s32(1));
            let sv = vbslq_f32(odd, cc, s);
            let sign = vshlq_n_u32::<30>(vandq_u32(vreinterpretq_u32_s32(q), vdupq_n_u32(2)));
            let sv = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sv), sign));
            let o = vfmaq_f32(v, vld1q_f32(a.ial.as_ptr().add(k)), vmulq_f32(sv, sv));
            vst1q_f32(out.as_mut_ptr().add(k), o);
        }
    }
}

/// What the epilogue does with a conv's output row `v` (bias already added).
#[derive(Clone, Copy)]
enum Epi {
    /// y = v (+ res)
    Store,
    /// y = v + res; acc = y (first resblock of the MRF)
    AccSet,
    /// y = v + res; acc += y
    AccAdd,
    /// acc = (acc + (v + res)) / 3
    AccAvg,
}

struct Scratch {
    s: Vec<f32>,
    x: Vec<f32>,
    z: Vec<f32>,
    y: Vec<f32>,
}

type Sums = Stats;

/// Epilogue over rows `idx` = (row of `o`, output time t): v = o + bias (+ res[t]); out[t] = v;
/// MRF accumulation; `o` rows are overwritten with v; their statistics merged into `st`.
#[allow(clippy::too_many_arguments)]
fn finish(o: &mut [f32], idx: &[(usize, usize)], c: usize, bias: &[f32], res: Option<Buf>, out: Buf, acc: Option<Buf>, epi: Epi, tmp: &mut Vec<f32>, st: &mut Stats) {
    for &(oi, tt) in idx {
        let v = &mut o[oi * c..oi * c + c];
        v.iter_mut().zip(bias).for_each(|(v, b)| *v += *b);
        if let Some(r) = res {
            // SAFETY: row tt of `res` belongs to this worker in this phase; the shared borrow
            // ends before `out` (possibly the same buffer) is borrowed mutably.
            let r = unsafe { &*r.rows_mut(tt * c, tt * c + c) };
            v.iter_mut().zip(r).for_each(|(v, r)| *v += *r);
        }
        // SAFETY: as above, row tt of `out` / `acc` is this worker's; one borrow at a time.
        unsafe { out.rows_mut(tt * c, tt * c + c) }.copy_from_slice(v);
        if let Some(a) = acc {
            let a = unsafe { a.rows_mut(tt * c, tt * c + c) };
            match epi {
                Epi::AccSet => a.copy_from_slice(v),
                Epi::AccAdd => a.iter_mut().zip(v.iter()).for_each(|(a, y)| *a += *y),
                Epi::AccAvg => a.iter_mut().zip(v.iter()).for_each(|(a, y)| *a = (*a + *y) / 3.0),
                Epi::Store => {}
            }
        }
    }
    block_stats(o, idx, c, tmp, st);
}

/// One conv over the worker's share of the output. `xin`: input (pre-prologue), `res`: residual
/// source (may equal `out`, rows read before written), `out` / `acc`: outputs.
#[allow(clippy::too_many_arguments)]
fn conv_part(cv: &Conv, t: usize, aff: &Aff, xin: Buf, res: Option<Buf>, out: Buf, acc: Option<Buf>, epi: Epi, w: usize, nw: usize, tiles: usize, sc: &mut Scratch, sums: &mut Sums, prof: &mut [f64; 4]) {
    let c = cv.c;
    let d = cv.d;
    let p1 = (cv.k - 1) / 2;
    sums.reset();
    // SAFETY: during this conv nobody writes `xin` (it is the previous conv's output or the MRF
    // input), and `res`/`out`/`acc` rows are touched only for this worker's output rows.
    let x = unsafe { xin.read() };
    let mut idx: Vec<(usize, usize)> = vec![];
    let mut tmp: Vec<f32> = vec![];
    let prol = |ts0: isize, ts1: isize, s: &mut Vec<f32>| {
        let rows = (ts1 - ts0) as usize;
        s.resize(rows * c, 0.0);
        for (ri, tt) in (ts0..ts1).enumerate() {
            let dst = &mut s[ri * c..ri * c + c];
            if tt < 0 || tt as usize >= t {
                dst.fill(0.0);
            } else {
                let tt = tt as usize;
                prologue_row(&x[tt * c..tt * c + c], aff, dst);
            }
        }
    };
    match cv.alg {
        Alg::Direct => {
            // rows split evenly; blocks of `tiles * 16` rows
            let (a, b) = (t * w / nw, t * (w + 1) / nw);
            let blk = (tiles * 16).max(64);
            let mut t0 = a;
            while t0 < b {
                let t1 = (t0 + blk).min(b);
                let l = t1 - t0;
                let tm = Instant::now();
                prol(t0 as isize - (d * p1) as isize, (t1 + d * p1) as isize, &mut sc.s);
                prof[0] += tm.elapsed().as_secs_f64();
                let tm = Instant::now();
                sc.y.resize(l * c, 0.0);
                for j in 0..cv.k {
                    sgemm(Trans::No, Trans::No, l, c, c, 1.0, &sc.s[j * d * c..], c, &cv.taps[j * c * c..(j + 1) * c * c], c, if j == 0 { 0.0 } else { 1.0 }, &mut sc.y, c);
                }
                prof[2] += tm.elapsed().as_secs_f64();
                let tm = Instant::now();
                idx.clear();
                idx.extend((t0..t1).map(|tt| (tt - t0, tt)));
                finish(&mut sc.y, &idx, c, &cv.bias, res, out, acc, epi, &mut tmp, sums);
                prof[3] += tm.elapsed().as_secs_f64();
                t0 = t1;
            }
        }
        Alg::Wino | Alg::Fft(_) => {
            let (n, m, nz) = (cv.n, cv.m, cv.nz);
            let tp = t.div_ceil(d); // longest phase
            let q_all = tp.div_ceil(m);
            let (qa, qb) = (q_all * w / nw, q_all * (w + 1) / nw);
            let qblk = (tiles / d).max(1);
            let mut qs = qa;
            while qs < qb {
                let qe = (qs + qblk).min(qb);
                let nq = qe - qs;
                let bt = d * nq;
                let tm = Instant::now();
                let ts0 = (d * qs * m) as isize - (d * p1) as isize;
                let ts1 = (d * ((qe - 1) * m + n)) as isize - (d * p1) as isize;
                prol(ts0, ts1, &mut sc.s);
                // gather X [n][bt][C]
                sc.x.resize(n.max(m) * bt * c, 0.0);
                for i in 0..n {
                    for r in 0..d {
                        for q in qs..qe {
                            let b = r * nq + (q - qs);
                            let tt = (d * (q * m + i) + r) as isize - (d * p1) as isize; // t of input u = q m - p1 + i
                            let si = (tt - ts0) as usize;
                            sc.x[(i * bt + b) * c..(i * bt + b + 1) * c].copy_from_slice(&sc.s[si * c..si * c + c]);
                        }
                    }
                }
                prof[0] += tm.elapsed().as_secs_f64();
                let tm = Instant::now();
                let cols = bt * c;
                sc.z.resize(nz * cols, 0.0);
                sc.y.resize(nz * cols, 0.0);
                sgemm(Trans::No, Trans::No, nz, cols, n, 1.0, &cv.fwd, n, &sc.x, cols, 0.0, &mut sc.z, cols);
                prof[1] += tm.elapsed().as_secs_f64();
                let tm = Instant::now();
                let cc = c * c;
                match cv.alg {
                    Alg::Wino => {
                        for a in 0..6 {
                            sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[a * cols..], c, &cv.mixw[a * cc..(a + 1) * cc], c, 0.0, &mut sc.y[a * cols..], c);
                        }
                    }
                    _ => {
                        let h = n / 2;
                        for s in 0..2 {
                            sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[s * cols..], c, &cv.mixw[s * cc..(s + 1) * cc], c, 0.0, &mut sc.y[s * cols..], c);
                        }
                        for f in 1..h {
                            let (re, im) = (2 * f * cols, (2 * f + 1) * cols);
                            let (gr, gi) = (&cv.mixw[2 * f * cc..(2 * f + 1) * cc], &cv.mixw[(2 * f + 1) * cc..(2 * f + 2) * cc]);
                            let (ylo, yhi) = sc.y.split_at_mut(im);
                            sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[re..], c, gr, c, 0.0, &mut ylo[re..], c);
                            sgemm(Trans::No, Trans::No, bt, c, c, -1.0, &sc.z[im..], c, gi, c, 1.0, &mut ylo[re..], c);
                            sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[re..], c, gi, c, 0.0, yhi, c);
                            sgemm(Trans::No, Trans::No, bt, c, c, 1.0, &sc.z[im..], c, gr, c, 1.0, yhi, c);
                        }
                    }
                }
                prof[2] += tm.elapsed().as_secs_f64();
                let tm = Instant::now();
                sgemm(Trans::No, Trans::No, m, cols, nz, 1.0, &cv.inv, nz, &sc.y, cols, 0.0, &mut sc.x, cols);
                prof[1] += tm.elapsed().as_secs_f64();
                let tm = Instant::now();
                idx.clear();
                for i in 0..m {
                    for r in 0..d {
                        for q in qs..qe {
                            let tt = d * (q * m + i) + r;
                            if tt < t {
                                idx.push((i * bt + r * nq + (q - qs), tt));
                            }
                        }
                    }
                }
                finish(&mut sc.x, &idx, c, &cv.bias, res, out, acc, epi, &mut tmp, sums);
                prof[3] += tm.elapsed().as_secs_f64();
                qs = qe;
            }
        }
    }
}

/// Stage-1 MRF on the CPU: `(rb0(x) + rb1(x) + rb2(x)) / 3`.
fn mrf_cpu(rbs: &[ResBlock], x0: &[f32], t: usize, c: usize, nw: usize, tiles: usize, conv_times: &mut Vec<(String, f64)>, prof_out: &mut [f64; 4]) -> Vec<f32> {
    let mut out = vec![0f32; t * c];
    let mut cur = vec![0f32; t * c];
    let mut tmp = vec![0f32; t * c];
    let mut x0v = x0.to_vec();
    let (bx0, bout, bcur, btmp) = (Buf::of(&mut x0v), Buf::of(&mut out), Buf::of(&mut cur), Buf::of(&mut tmp));
    let barrier = Barrier::new(nw);
    let slots: Vec<std::sync::Mutex<Sums>> = (0..nw).map(|_| std::sync::Mutex::new(Stats::new(c))).collect();
    let times = std::sync::Mutex::new(vec![]);
    let profs = std::sync::Mutex::new([0f64; 4]);
    std::thread::scope(|s| {
        for w in 0..nw {
            let (barrier, slots, times, profs) = (&barrier, &slots, &times, &profs);
            s.spawn(move || {
                let mut sc = Scratch { s: vec![], x: vec![], z: vec![], y: vec![] };
                let mut sums: Sums = Stats::new(c);
                let mut prof = [0f64; 4];
                let gather = |slots: &[std::sync::Mutex<Sums>]| -> Vec<Sums> { slots.iter().map(|m| m.lock().unwrap().clone()).collect() };
                // statistics of x0
                {
                    let (a, b) = (t * w / nw, t * (w + 1) / nw);
                    // SAFETY: x0 is read-only for the whole scope.
                    let x = unsafe { bx0.read() };
                    let idx: Vec<(usize, usize)> = (a..b).map(|tt| (tt, tt)).collect();
                    let mut tmp = vec![];
                    block_stats(x, &idx, c, &mut tmp, &mut sums);
                    *slots[w].lock().unwrap() = sums.clone();
                }
                barrier.wait();
                let st_x0 = gather(slots);
                barrier.wait();
                let mut tm = Instant::now();
                for (j, rb) in rbs.iter().enumerate() {
                    let mut st_in = st_x0.clone();
                    for b in 0..3 {
                        let a1 = affine(&st_in, &rb.ad1[b]);
                        let src = if b == 0 { bx0 } else { bcur };
                        conv_part(&rb.convs1[b], t, &a1, src, None, btmp, None, Epi::Store, w, nw, tiles, &mut sc, &mut sums, &mut prof);
                        *slots[w].lock().unwrap() = sums.clone();
                        barrier.wait();
                        let st_tmp = gather(slots);
                        if w == 0 {
                            times.lock().unwrap().push((format!("rb{j} c1.{b} k{} d{}", rb.convs1[b].k, rb.convs1[b].d), tm.elapsed().as_secs_f64()));
                            tm = Instant::now();
                        }
                        barrier.wait();
                        let a2 = affine(&st_tmp, &rb.ad2[b]);
                        let epi = if b < 2 { Epi::Store } else { [Epi::AccSet, Epi::AccAdd, Epi::AccAvg][j] };
                        let res = if b == 0 { bx0 } else { bcur };
                        conv_part(&rb.convs2[b], t, &a2, btmp, Some(res), bcur, if b == 2 { Some(bout) } else { None }, epi, w, nw, tiles, &mut sc, &mut sums, &mut prof);
                        *slots[w].lock().unwrap() = sums.clone();
                        barrier.wait();
                        st_in = gather(slots);
                        if w == 0 {
                            times.lock().unwrap().push((format!("rb{j} c2.{b} k{}", rb.convs2[b].k), tm.elapsed().as_secs_f64()));
                            tm = Instant::now();
                        }
                        barrier.wait();
                    }
                }
                let mut p = profs.lock().unwrap();
                for i in 0..4 {
                    p[i] += prof[i];
                }
            });
        }
    });
    *conv_times = times.into_inner().unwrap();
    *prof_out = profs.into_inner().unwrap();
    let _ = (bcur, btmp);
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, def: &str| -> String { args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| def.to_string()) };
    let flag = |name: &str| args.iter().any(|a| a == name);
    let case = arg("--case", "c4_10s");
    let nw: usize = arg("--workers", "8").parse()?;
    let tiles: usize = arg("--tiles", "64").parse()?;
    let reps: usize = arg("--reps", "5").parse()?;
    let algs = [Alg::parse(&arg("--k3", "wino")), Alg::parse(&arg("--k7", "fft32")), Alg::parse(&arg("--k11", "fft32"))];
    match arg("--blas", "default").as_str() {
        "multi" => assert!(kokoro_mlx::accel::set_blas_multithreaded(true)),
        "single" => assert!(kokoro_mlx::accel::set_blas_multithreaded(false)),
        _ => {}
    }
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join(format!("{case}.safetensors")))?;
    let s = &fx["s_dec"];
    let xin = fx["gen1_ups"].add(&fx["gen1_x_source"])?.transpose_axes(&[0, 2, 1])?; // [1, T, C]
    let x0 = host(&xin);
    let (t, c) = (xin.shape()[1] as usize, xin.shape()[2] as usize);
    let sv = host(s);
    println!("case {case}: T = {t}, C = {c}, workers {nw}, tiles {tiles}, algs {algs:?}, blas {}", arg("--blas", "default"));

    let mut rbs = vec![];
    for (j, k) in [3usize, 7, 11].iter().enumerate() {
        let p = format!("decoder.generator.resblocks.{}", 3 + j);
        let mut rb = ResBlock { convs1: vec![], convs2: vec![], ad1: vec![], ad2: vec![] };
        for (b, d) in [1usize, 3, 5].iter().enumerate() {
            rb.convs1.push(load_conv(&w, &format!("{p}.convs1.{b}"), *k, *d, algs[j]));
            rb.convs2.push(load_conv(&w, &format!("{p}.convs2.{b}"), *k, 1, algs[j]));
            rb.ad1.push(load_adain(&w, &format!("{p}.adain1.{b}"), &format!("{p}.alpha1.{b}"), &sv));
            rb.ad2.push(load_adain(&w, &format!("{p}.adain2.{b}"), &format!("{p}.alpha2.{b}"), &sv));
        }
        rbs.push(rb);
    }

    if flag("--gemm") {
        // single-thread sgemm throughput at the mix / transform shapes (operands L2-resident)
        for &(m, n, k, ta) in &[
            (32usize, 128usize, 128usize, false),
            (64, 128, 128, false),
            (128, 128, 128, false),
            (512, 128, 128, false),
            (32, 256, 128, false),
            (256, 32, 256, false),
            (256, 64, 256, false),
            (256, 128, 256, false),
            (32, 32 * 128, 32, false),
            (64, 64 * 128, 64, false),
            (6, 64 * 128, 6, false),
            (32, 128, 256, true),
        ] {
            let a = vec![0.5f32; m * k];
            let b = vec![0.25f32; k * n];
            let mut cm = vec![0f32; m * n];
            let iters = ((2e9 / (2.0 * (m * n * k) as f64)) as usize).max(10);
            let t0 = Instant::now();
            for _ in 0..iters {
                if ta {
                    sgemm(Trans::Yes, Trans::No, m, n, k, 1.0, &a, m, &b, n, 0.0, &mut cm, n);
                } else {
                    sgemm(Trans::No, Trans::No, m, n, k, 1.0, &a, k, &b, n, 0.0, &mut cm, n);
                }
            }
            let dt = t0.elapsed().as_secs_f64() / iters as f64;
            println!("gemm m={m:4} n={n:5} k={k:4} ta={ta}: {:7.2} us  {:.2} TFLOPS", dt * 1e6, 2.0 * (m * n * k) as f64 / dt / 1e12);
        }
        return Ok(());
    }
    if flag("--micro") {
        // single-thread costs of the NEON parts, per element
        let a = affine(&[{
            let mut st = Stats::new(c);
            let idx: Vec<(usize, usize)> = (0..t).map(|i| (i, i)).collect();
            block_stats(&x0, &idx, c, &mut vec![], &mut st);
            st
        }], &rbs[0].ad1[0]);
        let mut out = vec![0f32; t * c];
        for _ in 0..2 {
            let t0 = Instant::now();
            for r in 0..t {
                prologue_row(&x0[r * c..r * c + c], &a, &mut out[r * c..r * c + c]);
            }
            let dt = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let mut s = 0f32;
            for (i, v) in out.iter_mut().enumerate() {
                *v = sin_f32(x0[i] * 3.0);
                s += *v;
            }
            let ds = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let mut st = Stats::new(c);
            let idx: Vec<(usize, usize)> = (0..t).map(|i| (i, i)).collect();
            block_stats(&out, &idx, c, &mut vec![], &mut st);
            let dst = t0.elapsed().as_secs_f64();
            println!(
                "micro: prologue {:.2} ns/elem, sin {:.2} ns/elem ({s}), stats {:.2} ns/elem",
                dt * 1e9 / (t * c) as f64,
                ds * 1e9 / (t * c) as f64,
                dst * 1e9 / (t * c) as f64
            );
        }
        // max sin error vs f64 over the prologue's argument range
        let mut me = 0f64;
        for i in 0..2_000_000 {
            let x = -300.0 + i as f32 * 3e-4;
            let e = (sin_f32(x) as f64 - (x as f64).sin()).abs();
            me = me.max(e);
        }
        println!("micro: max |sin err| on [-300, 300]: {me:.3e}");
        return Ok(());
    }

    // GPU reference
    let dec = Decoder::new(&w)?;
    let gref = dec.generator.mrf(1, &xin, s)?;
    gref.eval()?;
    let want = host(&gref);
    if flag("--gpu") {
        let mut v = vec![];
        for _ in 0..reps {
            let t0 = Instant::now();
            dec.generator.mrf(1, &xin, s)?.eval()?;
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = v[v.len() / 2];
        println!("GPU mrf(1): median {med:.2} ms ({:.1} ns/sample, {:.1} ns/sample/conv), all {v:.2?}", med * 1e6 / t as f64, med * 1e6 / t as f64 / 18.0);
    }

    let mut v = vec![];
    let mut got = vec![];
    let mut ct = vec![];
    let mut prof = [0f64; 4];
    for _ in 0..reps {
        let t0 = Instant::now();
        got = mrf_cpu(&rbs, &x0, t, c, nw, tiles, &mut ct, &mut prof);
        v.push(t0.elapsed().as_secs_f64() * 1e3);
    }
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in got.iter().zip(&want) {
        num += ((*a - *b) as f64).powi(2);
        den += (*b as f64).powi(2);
    }
    let rel = (num / den).sqrt();
    let mut vs = v.clone();
    vs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = vs[vs.len() / 2];
    println!(
        "CPU mrf(1): median {med:.2} ms ({:.1} ns/sample, {:.1} ns/sample/conv), all {v:.2?}; rel L2 vs GPU {rel:.3e}",
        med * 1e6 / t as f64,
        med * 1e6 / t as f64 / 18.0
    );
    if flag("--profile") {
        let tot: f64 = prof.iter().sum();
        println!(
            "  worker-time split (last rep summed over workers, all reps): prologue+gather {:.0}%  transforms {:.0}%  mix/direct GEMM {:.0}%  epilogue {:.0}%",
            100.0 * prof[0] / tot,
            100.0 * prof[1] / tot,
            100.0 * prof[2] / tot,
            100.0 * prof[3] / tot
        );
        for (name, dt) in &ct {
            println!("  {name:18} {:7.3} ms  {:5.1} ns/sample", dt * 1e3, dt * 1e9 / t as f64);
        }
    }
    ensure!(rel < 1e-4, "CPU MRF differs from the GPU: rel L2 {rel:.3e}");
    Ok(())
}
