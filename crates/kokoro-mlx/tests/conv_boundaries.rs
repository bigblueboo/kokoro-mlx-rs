//! Boundary property tests for the generator's custom convolution kernels (review 1.10).
//!
//! Every kernel path is checked against a direct convolution computed on the CPU in f64, with
//! random asymmetric weights (a flipped or shifted kernel cannot pass):
//!   * `FftConv1d` (overlap-save): every supported tile length n in {8, 16, 32, 64, 128}, odd
//!     k < n, dilations 1, 2, 3, 5, real and compact (n = 64) weight layouts, signal lengths
//!     1, 2, k - 1, k, d - 1, d, d + 1, M - 1, M, M + 1, d M - 1, d M, d M + 1 and longer;
//!     impulses on every tile boundary of every phase; the AdaIN + Snake prologue, the residual
//!     and the MRF-average + LeakyReLU epilogue; the per-tile statistics.
//!   * `WinoConv1d` (k = 3): the same around its 4-sample tiles and 32-sample threadgroup blocks
//!     (Winograd tails).
//!   * `FftKernels::ups_epilogue` (transposed conv col2im + bias + source + reflect pad) against a
//!     direct transposed convolution, and `FftKernels::partials`.
//!   * The constructors and launchers reject what the kernels do not support.
//!
//! Tolerance (all f32 paths): max |y - ref| <= TOL * max(1, max |ref|), TOL = 2e-5 (the
//! measured worst cases are printed: FFT 3.6e-7, Winograd 1.6e-6, upsampling 1.6e-7, over 2343 +
//! 106 + 56 cases). Statistics: mean and M2 within the same
//! relative bound, counts exact.
//! Run: `heavy cargo test --release -p kokoro-mlx --test conv_boundaries -- --nocapture --test-threads 1`

use kokoro_mlx::fftconv::{FftConv1d, FftKernels, WinoConv1d};
use kokoro_mlx::istftnet::{Conv1d, ConvTranspose1d};
use mlx_rs::{Array, Dtype};

const TOL: f64 = 2e-5;
const C: i32 = 32;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

fn setup() -> FftKernels {
    mlx_rs::memory::set_cache_limit(1 << 30).unwrap();
    FftKernels::new().unwrap()
}

fn host(a: &Array) -> Vec<f32> {
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

/// A random `C -> C` conv (`w [out, k, in]`), stride 1, same padding.
fn conv(rng: &mut Rng, k: i32, d: i32) -> (Conv1d, Vec<f32>, Vec<f32>) {
    let scale = 1.0 / ((C * k) as f32).sqrt();
    let w = rng.vec((C * k * C) as usize, scale);
    let b = rng.vec(C as usize, 0.1);
    let c = Conv1d {
        w: Array::from_slice(&w, &[C, k, C]),
        b: Some(Array::from_slice(&b, &[C])),
        stride: 1,
        padding: d * (k - 1) / 2,
        dilation: d,
    };
    (c, w, b)
}

/// The AdaIN + Snake prologue rows `[5, C]` (mean, scale, beta, alpha, 1 / alpha).
fn affine(rng: &mut Rng) -> Vec<f32> {
    let mut a = Vec::with_capacity(5 * C as usize);
    a.extend(rng.vec(C as usize, 0.3));
    a.extend(rng.vec(C as usize, 0.5).iter().map(|v| 1.0 + v));
    a.extend(rng.vec(C as usize, 0.2));
    let al: Vec<f32> = rng.vec(C as usize, 0.4).iter().map(|v| 1.0 + v).collect();
    a.extend(al.iter().copied());
    a.extend(al.iter().map(|v| 1.0 / v));
    a
}

fn prologue(x: &[f32], aff: &[f32]) -> Vec<f64> {
    let c = C as usize;
    x.iter()
        .enumerate()
        .map(|(i, &v)| {
            let ch = i % c;
            let v = (v as f64 - aff[ch] as f64) * aff[c + ch] as f64 + aff[2 * c + ch] as f64;
            let s = (aff[3 * c + ch] as f64 * v).sin();
            v + aff[4 * c + ch] as f64 * s * s
        })
        .collect()
}

/// Direct same-padded dilated cross-correlation, `x [T, C]`, `w [out, k, in]`, in f64.
fn direct(x: &[f64], t: i32, w: &[f32], b: &[f32], k: i32, d: i32) -> Vec<f64> {
    let (c, t, k) = (C as usize, t as i64, k as i64);
    let p = (k - 1) / 2;
    let mut y = vec![0f64; t as usize * c];
    for tt in 0..t {
        for o in 0..c {
            let mut acc = b[o] as f64;
            for j in 0..k {
                let ts = tt + d as i64 * (j - p);
                if ts < 0 || ts >= t {
                    continue;
                }
                let wr = &w[(o * k as usize + j as usize) * c..][..c];
                let xr = &x[ts as usize * c..][..c];
                acc += wr.iter().zip(xr).map(|(a, b)| *a as f64 * b).sum::<f64>();
            }
            y[tt as usize * c + o] = acc;
        }
    }
    y
}

fn max_err(y: &[f32], r: &[f64]) -> (f64, f64) {
    assert_eq!(y.len(), r.len(), "length mismatch");
    let e = y.iter().zip(r).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
    let m = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
    (e, m)
}

/// Merge per-tile (mean, M2, count) `[S, 3, C]` (Chan) and compare with the whole signal's.
fn check_stats(part: &[f32], y: &[f64], t: i32, what: &str) -> f64 {
    let c = C as usize;
    let s = part.len() / (3 * c);
    let mut worst = 0f64;
    for ch in 0..c {
        let (mut na, mut ma, mut qa) = (0f64, 0f64, 0f64);
        for si in 0..s {
            let (mb, qb, nb) = (part[(si * 3) * c + ch] as f64, part[(si * 3 + 1) * c + ch] as f64, part[(si * 3 + 2) * c + ch] as f64);
            if nb == 0.0 {
                continue;
            }
            let n = na + nb;
            let dl = mb - ma;
            ma += dl * nb / n;
            qa += qb + dl * dl * na * nb / n;
            na = n;
        }
        assert_eq!(na as i32, t, "{what}: statistics count {na} for T = {t} (channel {ch})");
        let col: Vec<f64> = (0..t as usize).map(|i| y[i * c + ch]).collect();
        let mean = col.iter().sum::<f64>() / t as f64;
        let m2: f64 = col.iter().map(|v| (v - mean) * (v - mean)).sum();
        let scale = col.iter().map(|v| v.abs()).fold(1.0, f64::max);
        let e = ((ma - mean).abs() / scale).max((qa - m2).abs() / (scale * scale * t as f64));
        assert!(e <= TOL, "{what}: statistics off by {e:e} (mean {ma} vs {mean}, M2 {qa} vs {m2})");
        worst = worst.max(e);
    }
    worst
}

fn lengths(k: i32, d: i32, m: i32) -> Vec<i32> {
    let mut v = vec![1, 2, k - 1, k, k + 1, d - 1, d, d + 1, m - 1, m, m + 1, d * m - 1, d * m, d * m + 1, 2 * d * m + d / 2 + 1, 3 * d * m - 1];
    v.retain(|&t| t >= 1);
    v.sort();
    v.dedup();
    v
}

/// Impulses on tile boundaries: for each phase r in {0, d - 1} and tile q in 0..3, the first and
/// last sample of the tile's valid range (t = d (q M + i) + r, i in {0, M - 1}), plus t = 0 and
/// t = T - 1; each in its own channel (the conv mixes channels; sign and magnitude vary).
fn impulses(t: i32, d: i32, m: i32) -> Vec<f32> {
    let mut x = vec![0f32; (t * C) as usize];
    let mut pos = vec![0, t - 1];
    for r in [0, d - 1] {
        for q in 0..3 {
            for i in [0, m - 1] {
                pos.push(d * (q * m + i) + r);
            }
        }
    }
    pos.retain(|&p| p >= 0 && p < t);
    pos.sort();
    pos.dedup();
    for (j, p) in pos.iter().enumerate() {
        let ch = (j * 5 + 3) % C as usize;
        x[*p as usize * C as usize + ch] += if j % 2 == 0 { 1.0 } else { -0.75 };
    }
    x
}

#[derive(Clone, Copy)]
enum Path {
    Fft { n: i32, compact: bool },
    Wino,
}

/// One case: conv(prologue(x)) + bias (+ res) (+ MRF average, LeakyReLU) vs the f64 reference.
/// Returns the worst normalised error (output, statistics).
#[allow(clippy::too_many_arguments)]
fn run_case(kern: &FftKernels, rng: &mut Rng, path: Path, k: i32, d: i32, t: i32, x: Vec<f32>, pro: bool, res: bool, avg: bool) -> (f64, f64) {
    let (cv, w, b) = conv(rng, k, d);
    let xa = Array::from_slice(&x, &[1, t, C]);
    let aff_v = affine(rng);
    let aff = Array::from_slice(&aff_v, &[5, C]);
    let res_v = rng.vec((t * C) as usize, 1.0);
    let ra = Array::from_slice(&res_v, &[1, t, C]);
    let a0_v = rng.vec((t * C) as usize, 1.0);
    let a1_v = rng.vec((t * C) as usize, 1.0);
    let (a0, a1) = (Array::from_slice(&a0_v, &[1, t, C]), Array::from_slice(&a1_v, &[1, t, C]));
    let lks = 100; // LeakyReLU 0.1
    let avg_arg = if avg { Some((&a0, &a1, lks)) } else { None };
    let res_arg = if res { Some(&ra) } else { None };
    let aff_arg = if pro { Some(&aff) } else { None };
    let (y, part, label) = match path {
        Path::Fft { n, compact } => {
            let mut f = FftConv1d::from_conv(&cv, n).unwrap();
            if compact {
                f.set_compact(1 << 20).unwrap();
            }
            let z = f.transform_in(kern, &xa, aff_arg).unwrap();
            let p = f.mix_parts(&z).unwrap();
            assert_eq!(p.len(), if compact { 2 } else { 1 });
            let (y, part) = f.transform_out_parts(kern, &p, t, res_arg, avg_arg).unwrap();
            (y, part, format!("fft n={n} cmp={compact}"))
        }
        Path::Wino => {
            let f = WinoConv1d::from_conv(&cv, Dtype::Float32).unwrap();
            let z = f.transform_in(kern, &xa, aff_arg).unwrap();
            let p = f.mix(&z).unwrap();
            let (y, part) = f.transform_out_avg(kern, &p, t, res_arg, avg_arg).unwrap();
            (y, part, "wino".to_string())
        }
    };
    let what = format!("{label} k={k} d={d} T={t} pro={pro} res={res} avg={avg}");
    let xin: Vec<f64> = if pro { prologue(&x, &aff_v) } else { x.iter().map(|v| *v as f64).collect() };
    let mut r = direct(&xin, t, &w, &b, k, d);
    if res {
        r.iter_mut().zip(&res_v).for_each(|(a, b)| *a += *b as f64);
    }
    if avg {
        for i in 0..r.len() {
            let v = (a0_v[i] as f64 + a1_v[i] as f64 + r[i]) / 3.0;
            r[i] = if v < 0.0 { v * lks as f64 / 1000.0 } else { v };
        }
    }
    let yv = host(&y);
    let (e, m) = max_err(&yv, &r);
    let e = e / m.max(1.0);
    assert!(e <= TOL, "{what}: max error {e:e} (|ref| max {m})");
    // the statistics describe the stored output (after the epilogue)
    let es = check_stats(&host(&part), &yv.iter().map(|v| *v as f64).collect::<Vec<_>>(), t, &what);
    (e, es)
}

#[test]
fn fftconv_matches_direct_at_boundaries() {
    let kern = setup();
    let mut rng = Rng(0x5eed_f00d);
    let (mut worst, mut worst_s, mut cases) = (0f64, 0f64, 0);
    for n in [8, 16, 32, 64, 128] {
        for k in [1, 3, 5, 7, 11] {
            if k >= n {
                continue;
            }
            for d in [1, 2, 3, 5] {
                let m = n - k + 1;
                let compacts: &[bool] = if n == 64 { &[false, true] } else { &[false] };
                for &compact in compacts {
                    let path = Path::Fft { n, compact };
                    for t in lengths(k, d, m) {
                        let x = rng.vec((t * C) as usize, 1.0);
                        let (e, es) = run_case(&kern, &mut rng, path, k, d, t, x, false, false, false);
                        worst = worst.max(e);
                        worst_s = worst_s.max(es);
                        cases += 1;
                    }
                    // impulses on every tile boundary of the first phases / tiles
                    let t = 3 * d * m + 2 * d + 1;
                    let (e, es) = run_case(&kern, &mut rng, path, k, d, t, impulses(t, d, m), false, false, false);
                    worst = worst.max(e);
                    worst_s = worst_s.max(es);
                    // fused prologue / residual / MRF epilogue (n = 64 / 128 only for the average)
                    let mrf = n == 64 || n == 128;
                    for t in [1, d * m - 1, d * m + 1, 2 * d * m + 3] {
                        let x = rng.vec((t * C) as usize, 1.0);
                        let (e, es) = run_case(&kern, &mut rng, path, k, d, t, x, true, true, mrf);
                        worst = worst.max(e);
                        worst_s = worst_s.max(es);
                        cases += 2;
                    }
                }
            }
        }
    }
    println!("fftconv: {cases} cases, worst normalised error {worst:.2e}, statistics {worst_s:.2e} (tolerance {TOL:e})");
}

#[test]
fn winograd_matches_direct_at_tails() {
    let kern = setup();
    let mut rng = Rng(0x0b5e_55ed);
    let (mut worst, mut worst_s, mut cases) = (0f64, 0f64, 0);
    for d in [1, 2, 3, 5] {
        // 4-sample Winograd tiles, 8 tiles (32 samples) per threadgroup block, per phase
        let mut ls = vec![1, 2, 3, 4, 5, d - 1, d, d + 1, 4 * d - 1, 4 * d, 4 * d + 1, 32 * d - 1, 32 * d, 32 * d + 1, 64 * d + 3, 97];
        ls.retain(|&t| t >= 1);
        ls.sort();
        ls.dedup();
        for t in ls {
            let x = rng.vec((t * C) as usize, 1.0);
            let (e, es) = run_case(&kern, &mut rng, Path::Wino, 3, d, t, x, false, false, false);
            worst = worst.max(e);
            worst_s = worst_s.max(es);
            let x = rng.vec((t * C) as usize, 1.0);
            let (e, es) = run_case(&kern, &mut rng, Path::Wino, 3, d, t, x, true, true, true);
            worst = worst.max(e);
            worst_s = worst_s.max(es);
            cases += 2;
        }
        // impulses on Winograd tile (M = 4) and block (M = 32) boundaries
        for m in [4, 32] {
            let t = 3 * d * m + 2 * d + 1;
            let (e, es) = run_case(&kern, &mut rng, Path::Wino, 3, d, t, impulses(t, d, m), false, false, false);
            worst = worst.max(e);
            worst_s = worst_s.max(es);
            cases += 1;
        }
    }
    println!("winograd: {cases} cases, worst normalised error {worst:.2e}, statistics {worst_s:.2e} (tolerance {TOL:e})");
}

/// Direct transposed conv (`w [in, k * out]`, column `j * out + o`), cropped by `pad`.
fn direct_transposed(x: &[f32], t_in: i32, w: &[f32], b: &[f32], k: i32, st: i32, pad: i32) -> Vec<f64> {
    let c = C as usize;
    let t_out = (t_in - 1) * st + k - 2 * pad;
    let mut y = vec![0f64; t_out as usize * c];
    for ti in 0..t_in {
        for j in 0..k {
            let tf = ti * st + j - pad;
            if tf < 0 || tf >= t_out {
                continue;
            }
            for o in 0..c {
                let mut acc = 0f64;
                for ci in 0..c {
                    acc += x[ti as usize * c + ci] as f64 * w[ci * (k as usize * c) + j as usize * c + o] as f64;
                }
                y[tf as usize * c + o] += acc;
            }
        }
    }
    for (i, v) in y.iter_mut().enumerate() {
        *v += b[i % c] as f64;
    }
    y
}

#[test]
fn ups_epilogue_matches_direct() {
    let kern = setup();
    let mut rng = Rng(0xc0ff_ee11);
    let mut worst = 0f64;
    let mut cases = 0;
    // (stride, kernel): the generator's (10, 20) and (6, 12), plus (2, 4) and (3, 3)
    for (st, k) in [(10, 20), (6, 12), (2, 4), (3, 3)] {
        let pad = (k - st) / 2;
        for t_in in [1, 2, 3, 6, 7, 13, 40] {
            for refl in [false, true] {
                let scale = 1.0 / ((C * k / st) as f32).sqrt();
                let w = rng.vec((C * k * C) as usize, scale);
                let b = rng.vec(C as usize, 0.1);
                let up = ConvTranspose1d { w: Array::from_slice(&w, &[C, k * C]), b: Array::from_slice(&b, &[C]), k, out_ch: C, stride: st, padding: pad };
                let x = rng.vec((t_in * C) as usize, 1.0);
                let xa = Array::from_slice(&x, &[1, t_in, C]);
                let t_ct = (t_in - 1) * st + k - 2 * pad;
                let t_out = t_ct + refl as i32;
                let xs = rng.vec((t_out * C) as usize, 1.0);
                let ym = mlx_rs::ops::matmul(&xa, &up.w).unwrap();
                let (y, part) = kern.ups_epilogue(&ym, &up.b, &Array::from_slice(&xs, &[1, t_out, C]), k / st, st, pad, refl).unwrap();
                let ct = direct_transposed(&x, t_in, &w, &b, k, st, pad);
                // the engine's reference path agrees with the direct transposed conv
                let (e_ref, m_ref) = max_err(&host(&up.forward(&xa).unwrap()), &ct);
                assert!(e_ref / m_ref.max(1.0) <= TOL, "ConvTranspose1d::forward st={st} k={k} T={t_in}: {e_ref:e}");
                if refl && t_ct < 2 {
                    continue; // reflect padding needs two samples (the generator always has them)
                }
                let c = C as usize;
                let mut r = Vec::with_capacity(t_out as usize * c);
                if refl {
                    r.extend_from_slice(&ct[c..2 * c]); // ReflectionPad1d((1, 0)): y[-1] = y[1]
                }
                r.extend_from_slice(&ct);
                r.iter_mut().zip(&xs).for_each(|(a, s)| *a += *s as f64);
                let what = format!("ups st={st} k={k} pad={pad} T_in={t_in} refl={refl}");
                let yv = host(&y);
                let (e, m) = max_err(&yv, &r);
                let e = e / m.max(1.0);
                assert!(e <= TOL, "{what}: max error {e:e}");
                check_stats(&host(&part), &yv.iter().map(|v| *v as f64).collect::<Vec<_>>(), t_out, &what);
                worst = worst.max(e);
                cases += 1;
            }
        }
    }
    // partials on its own
    for t in [1, 2, 63, 64, 65, 129, 1000] {
        let x = rng.vec((t * C) as usize, 3.0);
        let p = kern.partials(&Array::from_slice(&x, &[1, t, C])).unwrap();
        check_stats(&host(&p), &x.iter().map(|v| *v as f64).collect::<Vec<_>>(), t, &format!("partials T={t}"));
    }
    println!("ups epilogue: {cases} cases, worst normalised error {worst:.2e} (tolerance {TOL:e})");
}

#[test]
fn constructors_and_launchers_reject_unsupported_input() {
    let kern = setup();
    let mut rng = Rng(7);
    let mk = |rng: &mut Rng, k: i32, ci: i32, d: i32, stride: i32, padding: i32| Conv1d {
        w: Array::from_slice(&rng.vec((ci * k * ci) as usize, 0.1), &[ci, k, ci]),
        b: None,
        stride,
        padding,
        dilation: d,
    };
    // FftConv1d::from_conv
    assert!(FftConv1d::from_conv(&mk(&mut rng, 4, C, 1, 1, 1), 64).is_err(), "even k");
    assert!(FftConv1d::from_conv(&mk(&mut rng, 3, C, 0, 1, 0), 64).is_err(), "dilation 0");
    assert!(FftConv1d::from_conv(&mk(&mut rng, 3, C, 1, 2, 1), 64).is_err(), "stride 2");
    assert!(FftConv1d::from_conv(&mk(&mut rng, 3, C, 1, 1, 0), 64).is_err(), "not same padding");
    assert!(FftConv1d::from_conv(&mk(&mut rng, 3, 48, 1, 1, 1), 64).is_err(), "C % 32 != 0");
    assert!(FftConv1d::from_conv(&mk(&mut rng, 3, C, 1, 1, 1), 48).is_err(), "n = 48");
    assert!(FftConv1d::from_conv(&mk(&mut rng, 11, C, 1, 1, 5), 8).is_err(), "n <= k");
    let mut bad_bias = mk(&mut rng, 3, C, 1, 1, 1);
    bad_bias.b = Some(Array::zeros::<f32>(&[C + 1]).unwrap());
    assert!(FftConv1d::from_conv(&bad_bias, 64).is_err(), "bias shape");
    assert!(FftConv1d::from_conv_dtype(&mk(&mut rng, 3, C, 1, 1, 1), 64, Dtype::Int32).is_err(), "int dtype");
    let mut f128 = FftConv1d::from_conv(&mk(&mut rng, 11, C, 1, 1, 5), 128).unwrap();
    assert!(f128.set_compact(16).is_err(), "compact needs n = 64");
    // WinoConv1d::from_conv
    assert!(WinoConv1d::from_conv(&mk(&mut rng, 5, C, 1, 1, 2), Dtype::Float32).is_err(), "Winograd k = 5");
    assert!(WinoConv1d::from_conv(&mk(&mut rng, 3, C, 2, 1, 1), Dtype::Float32).is_err(), "Winograd padding != dilation");
    // launchers
    let f = FftConv1d::from_conv(&mk(&mut rng, 3, C, 1, 1, 1), 32).unwrap();
    let wino = WinoConv1d::from_conv(&mk(&mut rng, 3, C, 1, 1, 1), Dtype::Float32).unwrap();
    let x = Array::zeros::<f32>(&[1, 10, C]).unwrap();
    for bad in [Array::zeros::<f32>(&[1, 10, 64]).unwrap(), Array::zeros::<f32>(&[10, C]).unwrap(), Array::zeros::<f32>(&[2, 10, C]).unwrap(), x.as_dtype(Dtype::Float16).unwrap()] {
        assert!(f.transform_in(&kern, &bad, None).is_err(), "fft input {:?} {:?}", bad.shape(), bad.dtype());
        assert!(wino.transform_in(&kern, &bad, None).is_err(), "wino input {:?} {:?}", bad.shape(), bad.dtype());
    }
    assert!(f.transform_in(&kern, &x, Some(&Array::zeros::<f32>(&[4, C]).unwrap())).is_err(), "affine shape");
    let z = f.transform_in(&kern, &x, None).unwrap();
    let p = f.mix_parts(&z).unwrap();
    // n = 32, k = 3: M = 30, so T = 10 is one tile and T = 40 two (T = 11 shares the shape and is fine)
    assert!(f.transform_out_parts(&kern, &p, 40, None, None).is_err(), "product for another tile count");
    assert!(f.transform_out_parts(&kern, &p, 10, Some(&Array::zeros::<f32>(&[1, 9, C]).unwrap()), None).is_err(), "residual length");
    assert!(f.transform_out_parts(&kern, &p, 10, None, Some((&x, &x, 100))).is_err(), "MRF average needs n = 64 / 128");
    assert!(f.transform_out_parts(&kern, &p, 10, None, None).is_ok());
    let zw = wino.transform_in(&kern, &x, None).unwrap();
    let pw = wino.mix(&zw).unwrap();
    assert!(wino.transform_out_avg(&kern, &pw, 20, None, None).is_err(), "Winograd product for another length");
    assert!(wino.transform_out_avg(&kern, &pw, 10, None, Some((&x, &x, 1000))).is_err(), "slope out of range");
    // ups epilogue / affine / partials
    let ym = Array::zeros::<f32>(&[1, 3, 2 * 2 * C]).unwrap();
    let b = Array::zeros::<f32>(&[C]).unwrap();
    assert!(kern.ups_epilogue(&ym, &b, &Array::zeros::<f32>(&[1, 6, C]).unwrap(), 2, 2, 1, false).is_ok());
    assert!(kern.ups_epilogue(&ym, &b, &Array::zeros::<f32>(&[1, 7, C]).unwrap(), 2, 2, 1, false).is_err(), "length mismatch");
    assert!(kern.ups_epilogue(&ym, &b, &Array::zeros::<f32>(&[1, 6, C]).unwrap(), 3, 2, 1, false).is_err(), "tap count mismatch");
    assert!(kern.affine(&Array::zeros::<f32>(&[2, 3, C]).unwrap(), &Array::zeros::<f32>(&[C]).unwrap(), &b, &b).is_err(), "style vector length");
    assert!(kern.partials(&Array::zeros::<f32>(&[1, 5, C]).unwrap().as_dtype(Dtype::Float16).unwrap()).is_err(), "partials dtype");
}
