//! Boundary property tests for the round-4b generator conv variants, in the style of
//! `conv_boundaries.rs` (same f64 CPU reference, same tolerance):
//!   * `ShortFftConv1d` (16- / 32-point tiles, compact weights gathered from an n = 64 or
//!     n = 128 conv; one tile per thread, 8 tiles per threadgroup): odd k < n, dilations
//!     1, 2, 3, 5, lengths around tiles, phases and 8-tile threadgroups, impulses on tile
//!     boundaries, the fused prologue / residual / MRF + LeakyReLU epilogue, statistics.
//!   * `FftConv1d::derive(64)` (n = 64 blocks as a strided view of an n = 128 conv's), real and
//!     compact layouts.
//!   * `WinoConv1d` F(6, 3) (8-point transforms, 6-output tiles, 48-output threadgroups).
//!   * The `*_nostats` inverse transforms store exactly the same output as the ones with
//!     statistics.
//!   * Constructors and launchers reject what the new kernels do not support.
//!
//! Run: `heavy cargo test --release -p kokoro-mlx --test conv_variants -- --nocapture --test-threads 1`

use kokoro_mlx::fftconv::{FftConv1d, FftKernels, GenConv, ShortFftConv1d, WinoConv1d};
use kokoro_mlx::istftnet::Conv1d;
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

fn conv(rng: &mut Rng, k: i32, d: i32) -> (Conv1d, Vec<f32>, Vec<f32>) {
    let scale = 1.0 / ((C * k) as f32).sqrt();
    let w = rng.vec((C * k * C) as usize, scale);
    let b = rng.vec(C as usize, 0.1);
    let c = Conv1d { w: Array::from_slice(&w, &[C, k, C]), b: Some(Array::from_slice(&b, &[C])), stride: 1, padding: d * (k - 1) / 2, dilation: d };
    (c, w, b)
}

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

/// Lengths around tiles (m outputs), phases (d) and 8-tile threadgroups.
fn lengths(k: i32, d: i32, m: i32) -> Vec<i32> {
    let mut v = vec![1, 2, k - 1, k, k + 1, d - 1, d, d + 1, m - 1, m, m + 1, d * m - 1, d * m, d * m + 1, 2 * d * m + d / 2 + 1, 3 * d * m - 1, 8 * d * m - 1, 8 * d * m, 8 * d * m + 1, 9 * d * m + 2];
    v.retain(|&t| t >= 1);
    v.sort();
    v.dedup();
    v
}

fn impulses(t: i32, d: i32, m: i32) -> Vec<f32> {
    let mut x = vec![0f32; (t * C) as usize];
    let mut pos = vec![0, t - 1];
    for r in [0, d - 1] {
        for q in [0, 1, 2, 7, 8] {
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

#[derive(Clone, Copy, Debug)]
enum Path {
    /// `ShortFftConv1d` with n tiles, gathered from an n = `parent` conv
    Short { n: i32, parent: i32 },
    /// `FftConv1d::derive(64)` from n = 128
    Derived { compact: bool },
    /// Winograd F(6, 3)
    Wino6,
}

impl Path {
    fn build(self, cv: &Conv1d) -> GenConv {
        match self {
            Path::Short { n, parent } => GenConv::Short(ShortFftConv1d::from_fft(&FftConv1d::from_conv(cv, parent).unwrap(), n).unwrap()),
            Path::Derived { compact } => {
                let mut f = FftConv1d::from_conv(cv, 128).unwrap().derive(64).unwrap();
                if compact {
                    f.set_compact(1 << 20).unwrap();
                }
                GenConv::Fft(f)
            }
            Path::Wino6 => GenConv::Wino(WinoConv1d::from_conv_tile(cv, Dtype::Float32, 6).unwrap()),
        }
    }
}

/// conv(prologue(x)) + bias (+ res) (+ MRF average, LeakyReLU) vs the f64 reference; also checks
/// that the no-statistics inverse stores the same output bit for bit.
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
    let lks = 100;
    let avg_arg = if avg { Some((&a0, &a1, lks)) } else { None };
    let res_arg = if res { Some(&ra) } else { None };
    let aff_arg = if pro { Some(&aff) } else { None };
    let g = path.build(&cv);
    let z = g.transform_in(kern, &xa, aff_arg).unwrap();
    let p = g.mix(&z).unwrap();
    let (y, part) = g.transform_out_avg(kern, &p, t, res_arg, avg_arg).unwrap();
    let y_ns = g.transform_out_nostats(kern, &p, t, res_arg, avg_arg).unwrap();
    let what = format!("{path:?} k={k} d={d} T={t} pro={pro} res={res} avg={avg}");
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
    assert_eq!(yv, host(&y_ns), "{what}: no-statistics output differs");
    let e = yv.iter().zip(&r).map(|(a, b)| (*a as f64 - b).abs()).fold(0.0, f64::max);
    let m = r.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let e = e / m.max(1.0);
    assert!(e <= TOL, "{what}: max error {e:e} (|ref| max {m})");
    let es = check_stats(&host(&part), &yv.iter().map(|v| *v as f64).collect::<Vec<_>>(), t, &what);
    (e, es)
}

fn sweep(kern: &FftKernels, rng: &mut Rng, path: Path, k: i32, m: i32, worst: &mut (f64, f64, usize)) {
    for d in [1, 2, 3, 5] {
        for t in lengths(k, d, m) {
            let x = rng.vec((t * C) as usize, 1.0);
            let (e, es) = run_case(kern, rng, path, k, d, t, x, false, false, false);
            *worst = (worst.0.max(e), worst.1.max(es), worst.2 + 1);
        }
        let t = 9 * d * m + 2 * d + 1;
        let (e, es) = run_case(kern, rng, path, k, d, t, impulses(t, d, m), false, false, false);
        *worst = (worst.0.max(e), worst.1.max(es), worst.2 + 1);
        for t in [1, d * m - 1, d * m + 1, 8 * d * m + 3] {
            let x = rng.vec((t * C) as usize, 1.0);
            let (e, es) = run_case(kern, rng, path, k, d, t, x.clone(), true, true, true);
            *worst = (worst.0.max(e), worst.1.max(es), worst.2 + 1);
            let (e, es) = run_case(kern, rng, path, k, d, t, x, true, true, false);
            *worst = (worst.0.max(e), worst.1.max(es), worst.2 + 1);
        }
    }
}

#[test]
fn short_tiles_match_direct_at_boundaries() {
    let kern = setup();
    let mut rng = Rng(0x5407_7115);
    let mut worst = (0f64, 0f64, 0usize);
    for (n, parent) in [(16, 64), (32, 64), (16, 128), (32, 128)] {
        for k in [1, 3, 5, 7, 11] {
            if k >= n {
                continue;
            }
            sweep(&kern, &mut rng, Path::Short { n, parent }, k, n - k + 1, &mut worst);
        }
    }
    println!("short tiles: {} cases, worst normalised error {:.2e}, statistics {:.2e} (tolerance {TOL:e})", worst.2, worst.0, worst.1);
}

#[test]
fn derived_n64_matches_direct_at_boundaries() {
    let kern = setup();
    let mut rng = Rng(0xde21_7ed6);
    let mut worst = (0f64, 0f64, 0usize);
    for compact in [false, true] {
        for k in [3, 7, 11] {
            sweep(&kern, &mut rng, Path::Derived { compact }, k, 64 - k + 1, &mut worst);
        }
    }
    println!("derived n = 64: {} cases, worst normalised error {:.2e}, statistics {:.2e} (tolerance {TOL:e})", worst.2, worst.0, worst.1);
}

#[test]
fn winograd6_matches_direct_at_tails() {
    let kern = setup();
    let mut rng = Rng(0x6363_0663);
    let mut worst = (0f64, 0f64, 0usize);
    sweep(&kern, &mut rng, Path::Wino6, 3, 6, &mut worst);
    // cancellation-heavy input: large offset, small variation
    for d in [1, 3] {
        let t = 8 * 6 * d + 5;
        let x: Vec<f32> = rng.vec((t * C) as usize, 0.01).iter().map(|v| v + 100.0).collect();
        let (e, es) = run_case(&kern, &mut rng, Path::Wino6, 3, d, t, x, false, false, false);
        worst = (worst.0.max(e), worst.1.max(es), worst.2 + 1);
    }
    println!("winograd F(6, 3): {} cases, worst normalised error {:.2e}, statistics {:.2e} (tolerance {TOL:e})", worst.2, worst.0, worst.1);
}

#[test]
fn variants_reject_unsupported_input() {
    let kern = setup();
    let mut rng = Rng(7);
    let (c7, _, _) = conv(&mut rng, 7, 1);
    let (c11, _, _) = conv(&mut rng, 11, 1);
    let (c3, _, _) = conv(&mut rng, 3, 1);
    let (c17, _, _) = conv(&mut rng, 17, 1);
    let f64_ = FftConv1d::from_conv(&c7, 64).unwrap();
    assert!(ShortFftConv1d::from_fft(&f64_, 8).is_err(), "short tiles: n = 8");
    assert!(ShortFftConv1d::from_fft(&f64_, 64).is_err(), "short tiles: n = 64");
    assert!(ShortFftConv1d::from_fft(&FftConv1d::from_conv(&c17, 64).unwrap(), 16).is_err(), "short tiles: k = 17 >= n = 16");
    assert!(ShortFftConv1d::from_fft(&FftConv1d::from_conv(&c11, 64).unwrap(), 16).is_ok(), "short tiles: k = 11 < n = 16");
    assert!(ShortFftConv1d::from_fft(&FftConv1d::from_conv(&c7, 32).unwrap(), 16).is_err(), "short tiles from an n = 32 conv");
    assert!(f64_.derive(64).is_err(), "derive n = 64 from n = 64");
    assert!(FftConv1d::from_conv(&c7, 128).unwrap().derive(32).is_err(), "derive supports only n = 64");
    assert!(WinoConv1d::from_conv_tile(&c3, Dtype::Float32, 5).is_err(), "Winograd tile 5");
    let s = ShortFftConv1d::from_fft(&f64_, 16).unwrap();
    let x = Array::zeros::<f32>(&[1, 10, C]).unwrap();
    assert!(s.transform_in(&kern, &Array::zeros::<f32>(&[1, 10, 16]).unwrap(), None).is_err(), "wrong channel count");
    assert!(s.transform_in(&kern, &x, Some(&Array::zeros::<f32>(&[4, C]).unwrap())).is_err(), "bad affine");
    let p = s.mix(&s.transform_in(&kern, &x, None).unwrap()).unwrap();
    assert!(s.transform_out_avg(&kern, &p, 40, None, None).is_err(), "product for another length");
    assert!(s.transform_out_avg(&kern, &p, 10, Some(&Array::zeros::<f32>(&[1, 9, C]).unwrap()), None).is_err(), "residual length");
    assert!(s.transform_out_avg(&kern, &p[..1], 10, None, None).is_err(), "one product");
    assert!(s.transform_out_avg(&kern, &p, 10, None, Some((&x, &x, 1000))).is_err(), "slope out of range");
    assert!(s.transform_out_avg(&kern, &p, 10, None, None).is_ok());
    let w6 = WinoConv1d::from_conv_tile(&c3, Dtype::Float32, 6).unwrap();
    let pw = w6.mix(&w6.transform_in(&kern, &x, None).unwrap()).unwrap();
    assert!(w6.transform_out_avg(&kern, &pw, 20, None, None).is_err(), "F(6, 3) product for another length");
    assert!(w6.transform_out_avg(&kern, &pw, 10, None, None).is_ok());
}
