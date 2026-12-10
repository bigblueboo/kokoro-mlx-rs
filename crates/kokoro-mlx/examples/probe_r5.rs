//! Round 5 (GPU) probe.
//!
//! * default (`--fused`): bounded falsification of a fused transform + mixing kernel for the
//!   generator's stage-1 k = 11 FFT conv (C = 128, T = 60001). The candidate kernel reads the
//!   time-domain input directly (no spectrum write / read) and keeps the intended fused
//!   footprint: one threadgroup = 8 SIMD-groups = (BM tiles, G = 8 frequency slots, BN output
//!   columns); per 8-channel K chunk all 256 threads load the n input samples of one (tile,
//!   channel) each, run a transform *stub* (one add per sample, no twiddles) into a 16 KB
//!   threadgroup A tile (G slots x BM tiles x 16 K rows), then SIMD-group `s` multiplies slot s's A
//!   fragments with that slot's weight fragments loaded straight from device memory (8x8
//!   `simdgroup_matrix`), accumulators in registers (BM/8 x BN/8 fragments per SIMD-group). Its
//!   output is the product spectrum in the current layout, so the existing inverse kernel finishes
//!   the conv. Also: the same kernel reading the materialised spectrum instead (`zin`: custom GEMM
//!   efficiency alone, checked against MLX's matmul). Numbers: ms per conv, dependent chain of 6
//!   complete convs, median of `--reps`.
//! * `--conv1d`: MLX's native `conv1d` (implicit GEMM) against the FFT conv (current default
//!   variant per shape) at the real stage-0 / stage-1 shapes.
//! * `--affine`: the cost of the separate AdaIN-affine dispatch between two convs (bounds the
//!   "fuse transform-out of conv i with transform-in of conv i+1" idea).
//!
//! `heavy cargo run --release -p kokoro-mlx --example probe_r5 -- [--conv1d | --affine]`

use anyhow::{Context, Result};
use kokoro_mlx::fftconv::{FftConv1d, FftKernels};
use kokoro_mlx::istftnet::Conv1d;
use mlx_rs::fast::{MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg};
use mlx_rs::{ops, random, Array, Dtype};
use std::time::Instant;

/// Fused-footprint mixing kernel (see the module doc). Template: N (tile), NS (slots), C, M
/// (outputs per tile), P1 (left pad), BM, BN, G (= 8 = SIMD-groups), ZIN (read the spectrum
/// `[NS, S, 2C]` instead of x and skip the stub).
const FUSED_SRC: &str = r#"
    const int NB = (2 * C) / BN;
    int combo = int(threadgroup_position_in_grid.x);
    int grp = combo / NB; int nb = combo - grp * NB;
    int tb = int(threadgroup_position_in_grid.y);
    int T = ip[0]; int S = ip[1];
    int tid = int(thread_index_in_threadgroup);
    int sg = int(simdgroup_index_in_threadgroup);
    int lane = int(thread_index_in_simdgroup);
    threadgroup float As[G * BM * 16];
    simdgroup_float8x8 acc[BM / 8][BN / 8];
    #pragma unroll
    for (int i = 0; i < BM / 8; ++i)
        #pragma unroll
        for (int j = 0; j < BN / 8; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    int f = grp * G + sg;
    const device float* wf = w + size_t(f) * (2 * C) * (2 * C) + nb * BN;
    // A-producer role: (tile row tr, channel cc) of the current 8-channel chunk; RPT rows / thread
    const int RPT = BM / 32;
    int cc = tid & 7;
    for (int c0 = 0; c0 < C; c0 += 8) {
        #pragma unroll
        for (int rr = 0; rr < RPT; ++rr) {
            int tr = (tid >> 3) + 32 * rr;
            int s = tb * BM + tr;
            if (ZIN) {
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    float re = 0.0f, im = 0.0f;
                    if (s < S) {
                        size_t o = (size_t(grp * G + g) * S + s) * (2 * C) + c0 + cc;
                        re = x[o]; im = x[o + C];
                    }
                    As[(g * BM + tr) * 16 + cc] = re;
                    As[(g * BM + tr) * 16 + 8 + cc] = im;
                }
            } else {
                float o[2 * G];
                #pragma unroll
                for (int g = 0; g < 2 * G; ++g) o[g] = 0.0f;
                if (s < S) {
                    int base = s * M - P1;
                    #pragma unroll
                    for (int i = 0; i < N; ++i) {
                        int t = base + i;
                        float v = (t >= 0 && t < T) ? x[t * C + c0 + cc] : 0.0f;
                        o[i & (2 * G - 1)] += v;
                    }
                }
                #pragma unroll
                for (int g = 0; g < G; ++g) {
                    As[(g * BM + tr) * 16 + cc] = o[2 * g];
                    As[(g * BM + tr) * 16 + 8 + cc] = o[2 * g + 1];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            simdgroup_float8x8 a[BM / 8];
            #pragma unroll
            for (int i = 0; i < BM / 8; ++i) simdgroup_load(a[i], &As[(sg * BM + i * 8) * 16 + kk * 8], 16);
            const device float* wk = wf + size_t(kk * C + c0) * (2 * C);
            #pragma unroll
            for (int j = 0; j < BN / 8; ++j) {
                simdgroup_float8x8 b;
                simdgroup_load(b, wk + j * 8, 2 * C);
                #pragma unroll
                for (int i = 0; i < BM / 8; ++i) simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float* pf = p + size_t(f) * S * (2 * C) + nb * BN;
    threadgroup float* stg = As + sg * 64;
    #pragma unroll
    for (int i = 0; i < BM / 8; ++i) {
        int r0 = tb * BM + i * 8;
        if (r0 >= S) { break; }
        #pragma unroll
        for (int j = 0; j < BN / 8; ++j) {
            if (r0 + 8 <= S) {
                simdgroup_store(acc[i][j], pf + size_t(r0) * (2 * C) + j * 8, 2 * C);
            } else {
                simdgroup_store(acc[i][j], stg, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (int e = lane; e < 64; e += 32) {
                    int rr = e / 8, cl = e - rr * 8;
                    if (r0 + rr < S) { pf[size_t(r0 + rr) * (2 * C) + j * 8 + cl] = stg[e]; }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
"#;

fn med(reps: usize, f: &dyn Fn() -> Vec<Array>) -> f64 {
    for _ in 0..3 {
        mlx_rs::transforms::eval(&f()).unwrap();
    }
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            mlx_rs::transforms::eval(&f()).unwrap();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn rel(a: &Array, b: &Array) -> f64 {
    let d = a.subtract(b).unwrap().square().unwrap().sum(None).unwrap().sqrt().unwrap();
    let n = b.square().unwrap().sum(None).unwrap().sqrt().unwrap();
    (d.item::<f32>() / n.item::<f32>()) as f64
}

fn mk_conv(c: i32, k: i32, d: i32) -> Result<Conv1d> {
    let w = random::normal::<f32>(&[c, k, c], None, None, None)?.multiply(Array::from_f32(1.0 / ((c * k) as f32).sqrt()))?;
    let b = random::normal::<f32>(&[c], None, None, None)?.multiply(Array::from_f32(0.1))?;
    w.eval()?;
    b.eval()?;
    Ok(Conv1d { w, b: Some(b), stride: 1, padding: d * (k - 1) / 2, dilation: d })
}

fn aff_rows(c: i32) -> Result<Array> {
    let a = ops::concatenate(&[random::normal::<f32>(&[1, c], None, None, None)?.multiply(Array::from_f32(0.1))?, Array::ones::<f32>(&[1, c])?.multiply(Array::from_f32(0.7))?, random::normal::<f32>(&[1, c], None, None, None)?.multiply(Array::from_f32(0.1))?, Array::ones::<f32>(&[1, c])?.multiply(Array::from_f32(1.3))?, Array::ones::<f32>(&[1, c])?.multiply(Array::from_f32(1.0 / 1.3))?], 0)?;
    a.eval()?;
    Ok(a)
}

struct Fused {
    k: MetalKernel,
}

impl Fused {
    fn new() -> Result<Self> {
        let opts = MetalKernelOptions { header: String::new(), ensure_row_contiguous: true, atomic_outputs: false };
        Ok(Self { k: MetalKernel::new("r5_fused_stub", &["x", "w", "ip"], &["p"], FUSED_SRC, opts)? })
    }

    /// x: `[1, T, C]` (stub) or the spectrum `[NS, S, 2C]` (`zin`); returns products `[NS, S, 2C]`.
    #[allow(clippy::too_many_arguments)]
    fn apply(&self, fc: &FftConv1d, x: &Array, t: i32, bm: i32, bn: i32, zin: bool) -> Result<Array> {
        let (n, c, k) = (fc.n(), fc.channels(), fc.k());
        let ns = fc.slots();
        let (q, s) = fc.tiles(t);
        assert_eq!(q, s, "stub supports d = 1 only");
        let g = 8;
        let combos = (ns / g) * (2 * c / bn);
        let tbs = (s + bm - 1) / bm;
        let ip = Array::from_slice(&[t, s], &[2]);
        // SAFETY: probe kernel. x is [1, T, C] (or [NS, S, 2C] with zin), w is [NS, 2C, 2C], all f32
        // and row-contiguous; each threadgroup (combo, tile block) reads x rows 0 <= t < T (or spectrum
        // rows s < S), its slot's weight rows and writes product rows s < S of its slot and column
        // block only (full 8-row blocks with simdgroup_store, the tail element-wise); NS % 8 == 0,
        // 2C % BN == 0, BM % 32 == 0.
        let out = unsafe {
            self.k.apply(
                &[x, fc.weights(), &ip],
                &[MetalKernelOutput { shape: vec![ns, s, 2 * c], dtype: Dtype::Float32 }],
                (combos * 256, tbs, 1),
                (256, 1, 1),
                MetalKernelApplyOptions {
                    template_args: vec![
                        ("N".into(), TemplateArg::Int(n)),
                        ("C".into(), TemplateArg::Int(c)),
                        ("M".into(), TemplateArg::Int(n - k + 1)),
                        ("P1".into(), TemplateArg::Int((k - 1) / 2)),
                        ("BM".into(), TemplateArg::Int(bm)),
                        ("BN".into(), TemplateArg::Int(bn)),
                        ("G".into(), TemplateArg::Int(g)),
                        ("ZIN".into(), TemplateArg::Bool(zin)),
                    ],
                    ..Default::default()
                },
            )?
        };
        out.into_iter().next().context("fused output")
    }
}

fn fused(reps: usize) -> Result<()> {
    let kern = FftKernels::new()?;
    let fk = Fused::new()?;
    let (t, c, k) = (60001, 128, 11);
    let conv = mk_conv(c, k, 1)?;
    let aff = aff_rows(c)?;
    let x0 = random::normal::<f32>(&[1, t, c], None, None, None)?;
    x0.eval()?;
    const L: usize = 6;
    for n in [128, 64] {
        let fc = FftConv1d::from_conv(&conv, n)?;
        fc.weights().eval()?;
        let (_, s) = fc.tiles(t);
        // check the custom GEMM (zin) against MLX's matmul
        let z = fc.transform_in(&kern, &x0, Some(&aff))?;
        z.eval()?;
        let pref = fc.mix(&z)?;
        pref.eval()?;
        for (bm, bn) in [(32, 64), (32, 32), (64, 32)] {
            let pz = fk.apply(&fc, &z, t, bm, bn, true)?;
            println!("n={n} S={s} zin BM={bm} BN={bn}: rel vs MLX matmul {:.2e}", rel(&pz, &pref));
        }
        // components (single dispatch each)
        let fwd = med(reps, &|| vec![fc.transform_in(&kern, &x0, Some(&aff)).unwrap()]);
        let gemm = med(reps, &|| vec![fc.mix(&z).unwrap()]);
        let inv = med(reps, &|| {
            let (y, p) = fc.transform_out(&kern, &pref, t, Some(&x0)).unwrap();
            vec![y, p]
        });
        println!("n={n} parts: fwd {fwd:.3} + steel gemm {gemm:.3} + inv {inv:.3} = {:.3} ms", fwd + gemm + inv);
        for (bm, bn) in [(32, 64), (32, 32), (64, 32)] {
            let st = med(reps, &|| vec![fk.apply(&fc, &x0, t, bm, bn, false).unwrap()]);
            let zg = med(reps, &|| vec![fk.apply(&fc, &z, t, bm, bn, true).unwrap()]);
            println!("n={n} BM={bm} BN={bn}: fused stub alone {st:.3} ms, custom gemm on spectrum (zin) {zg:.3} ms");
        }
        // complete convs, dependent chain of L
        let cur = med(reps, &|| {
            let mut x = x0.clone();
            let mut out = vec![];
            for _ in 0..L {
                let (y, p) = fc.forward(&kern, &x, Some(&aff), Some(&x)).unwrap();
                out.push(p);
                x = y;
            }
            out.push(x);
            out
        }) / L as f64;
        println!("n={n} complete conv, current (fwd + steel + inv): {cur:.3} ms/conv");
        for (bm, bn) in [(32, 64), (32, 32), (64, 32)] {
            let stub = med(reps, &|| {
                let mut x = x0.clone();
                let mut out = vec![];
                for _ in 0..L {
                    let p = fk.apply(&fc, &x, t, bm, bn, false).unwrap();
                    let (y, pt) = fc.transform_out(&kern, &p, t, Some(&x)).unwrap();
                    out.push(pt);
                    x = y;
                }
                out.push(x);
                out
            }) / L as f64;
            println!("n={n} complete conv, fused stub BM={bm} BN={bn} (+ inv): {stub:.3} ms/conv ({:+.1} % vs current)", (stub / cur - 1.0) * 100.0);
        }
    }
    Ok(())
}

/// MLX conv1d (implicit GEMM) vs the FFT conv at the generator's real shapes: plain conv (no
/// prologue / epilogue) and the complete fused FFT conv.
fn conv1d_vs_fft(reps: usize) -> Result<()> {
    let kern = FftKernels::new()?;
    let aff = |c| aff_rows(c).unwrap();
    // (stage, C, T, k, d, n): stage 0 = 20 F, stage 1 = 120 F + 1 at F = 500 (c4_10s) and F = 186 (c1_fox)
    let mut cases = vec![];
    for (f, tag) in [(500, "c4"), (186, "c1")] {
        for (k, d) in [(7, 1), (7, 3), (11, 1), (11, 5)] {
            cases.push((tag, 0, 256, 20 * f, k, d, 64));
            cases.push((tag, 1, 128, 120 * f + 1, k, d, if k == 11 { 128 } else { 64 }));
        }
    }
    for (tag, st, c, t, k, d, n) in cases {
        let conv = mk_conv(c, k, d)?;
        let a = aff(c);
        let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
        x.eval()?;
        let mut fc = FftConv1d::from_conv(&conv, n)?;
        if st == 0 {
            fc.set_compact(kokoro_mlx::istftnet::COMPACT_MAX_TILES)?;
        }
        fc.weights().eval()?;
        let direct = med(reps, &|| vec![conv.forward(&x).unwrap()]);
        let plain = med(reps, &|| vec![fc.forward(&kern, &x, None, None).unwrap().0]);
        let full = med(reps, &|| {
            let (y, p) = fc.forward(&kern, &x, Some(&a), Some(&x)).unwrap();
            vec![y, p]
        });
        let (y0, _) = fc.forward(&kern, &x, None, None)?;
        let e = rel(&y0, &conv.forward(&x)?);
        println!("{tag} stage {st} C={c} T={t:5} k={k:2} d={d} n={n:3}: mlx conv1d {direct:6.3} ms | fft conv plain {plain:6.3} | fft conv with prologue/residual/stats {full:6.3} | conv1d/fft-plain {:.2}x | rel {e:.1e}", direct / plain);
    }
    Ok(())
}

/// Chain of 6 convs: with the affine computed between convs from the previous statistics (as the
/// resblocks do) vs with one fixed affine (no dependent affine dispatch): the upper bound of what
/// folding the affine into the neighbouring transforms can save.
fn affine_cost(reps: usize) -> Result<()> {
    let kern = FftKernels::new()?;
    for (c, t, n, k) in [(256, 1000, 64, 7), (128, 6001, 64, 7), (256, 10000, 64, 7), (128, 60001, 128, 11)] {
        let conv = mk_conv(c, k, 1)?;
        let fc = FftConv1d::from_conv(&conv, n)?;
        fc.weights().eval()?;
        let a = aff_rows(c)?;
        let h = random::normal::<f32>(&[2 * c], None, None, None)?;
        let al = Array::ones::<f32>(&[c])?;
        mlx_rs::transforms::eval([&h, &al])?;
        let x0 = random::normal::<f32>(&[1, t, c], None, None, None)?;
        x0.eval()?;
        let run = |dyn_aff: bool| {
            med(reps, &|| {
                let mut x = x0.clone();
                let mut p = kern.partials(&x).unwrap();
                for _ in 0..6 {
                    let af = if dyn_aff { kern.affine(&p, &h, &al, &al).unwrap() } else { a.clone() };
                    let (y, pn) = fc.forward(&kern, &x, Some(&af), Some(&x)).unwrap();
                    x = y;
                    p = pn;
                }
                vec![x, p]
            }) / 6.0
        };
        let (with, without) = (run(true), run(false));
        println!("C={c} T={t:5} n={n}: per conv with affine dispatch {with:.4} ms, fixed affine {without:.4} ms, difference {:.4} ms ({:.1} %)", with - without, (with / without - 1.0) * 100.0);
    }
    Ok(())
}

/// Diagnostics: the fused-footprint kernel alone (stub and spectrum input) for several BM / BN.
fn diag(reps: usize) -> Result<()> {
    let kern = FftKernels::new()?;
    let fk = Fused::new()?;
    let (t, c, k) = (60001, 128, 11);
    let conv = mk_conv(c, k, 1)?;
    let aff = aff_rows(c)?;
    let x0 = random::normal::<f32>(&[1, t, c], None, None, None)?;
    x0.eval()?;
    let fc = FftConv1d::from_conv(&conv, 128)?;
    fc.weights().eval()?;
    let z = fc.transform_in(&kern, &x0, Some(&aff))?;
    z.eval()?;
    let gemm = med(reps, &|| vec![fc.mix(&z).unwrap()]);
    let fl = 2.0 * 64.0 * fc.tiles(t).1 as f64 * 256.0 * 256.0;
    println!("steel {gemm:.3} ms ({:.2} TF)", fl / gemm / 1e9);
    for (bm, bn) in [(32, 64), (32, 32), (32, 16), (32, 8), (64, 16), (64, 8)] {
        let zg = med(reps, &|| vec![fk.apply(&fc, &z, t, bm, bn, true).unwrap()]);
        let st = med(reps, &|| vec![fk.apply(&fc, &x0, t, bm, bn, false).unwrap()]);
        println!("BM={bm} BN={bn}: zin {zg:.3} ms ({:.2} TF), stub {st:.3} ms", fl / zg / 1e9);
    }
    Ok(())
}

fn main() -> Result<()> {
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let args: Vec<String> = std::env::args().collect();
    let reps = args.iter().position(|a| a == "--reps").map(|i| args[i + 1].parse().unwrap()).unwrap_or(15);
    println!("MLX {}", kokoro_mlx::model::mlx_version());
    if args.iter().any(|a| a == "--conv1d") {
        return conv1d_vs_fft(reps);
    }
    if args.iter().any(|a| a == "--diag") {
        return diag(reps);
    }
    if args.iter().any(|a| a == "--affine") {
        return affine_cost(reps);
    }
    fused(reps)
}
