//! Round 4b (GPU) probe: length-adaptive tile / weight choice for the generator's FFT convs.
//!
//! * `--check`: every variant (n = 64 compact / real, n = 64 derived from n = 128, short-tile
//!   n = 32 / 16) against MLX's direct conv (no prologue) and against the main path (with the
//!   AdaIN + Snake prologue, residual, statistics) at boundary lengths.
//! * default: complete-conv timing sweep. For each variant, a dependent chain of 6 convs (distinct
//!   weights, dilations 1, 3, 5 interleaved with d = 1 as in a resblock), each one prologue
//!   (affine from the previous statistics) + forward transform + mixing GEMM(s) + inverse
//!   transform with residual and statistics: ms per conv, median of 15.
//!
//! `heavy cargo run --release -p kokoro-mlx --example probe_r4b -- [--check]`

use anyhow::Result;
use kokoro_mlx::fftconv::{FftConv1d, FftKernels, GenConv, ShortFftConv1d, WinoConv1d};
use kokoro_mlx::istftnet::Conv1d;
use mlx_rs::{ops, random, Array};
use std::time::Instant;

fn rel(a: &Array, b: &Array) -> f64 {
    let d = a.subtract(b).unwrap().square().unwrap().sum(None).unwrap().sqrt().unwrap();
    let n = b.square().unwrap().sum(None).unwrap().sqrt().unwrap();
    (d.item_exact::<f32>() / n.item_exact::<f32>()) as f64
}

fn mk_conv(c: i32, k: i32, d: i32) -> Result<Conv1d> {
    let w = random::normal::<f32>(&[c, k, c], None, None, None)?.multiply(Array::from_f32(1.0 / ((c * k) as f32).sqrt()))?;
    let b = random::normal::<f32>(&[c], None, None, None)?.multiply(Array::from_f32(0.1))?;
    w.eval()?;
    b.eval()?;
    Ok(Conv1d { w, b: Some(b), stride: 1, padding: d * (k - 1) / 2, dilation: d })
}

/// The variants of one conv: (name, conv).
fn variants(conv: &Conv1d, c: i32, k: i32) -> Result<Vec<(String, GenConv)>> {
    let mut v = vec![];
    let f64_ = FftConv1d::from_conv(conv, 64)?;
    if c == 256 {
        // current default for stage 0: n = 64, compact up to 128 tiles
        let mut a = FftConv1d::from_conv(conv, 64)?;
        a.set_compact(128)?;
        a.weights().eval()?;
        v.push(("n64c128".to_string(), GenConv::Fft(a)));
        let mut a = FftConv1d::from_conv(conv, 64)?;
        a.set_compact(1 << 20)?;
        a.weights().eval()?;
        v.push(("n64c".to_string(), GenConv::Fft(a)));
    } else if k == 11 {
        let a = FftConv1d::from_conv(conv, 128)?;
        a.weights().eval()?;
        let d64 = a.derive(64)?;
        let mut d64c = a.derive(64)?;
        d64c.set_compact(1 << 20)?;
        v.push(("n128".to_string(), GenConv::Fft(a)));
        v.push(("n64d".to_string(), GenConv::Fft(d64)));
        v.push(("n64dc".to_string(), GenConv::Fft(d64c)));
    } else {
        let a = FftConv1d::from_conv(conv, 64)?;
        a.weights().eval()?;
        let mut ac = FftConv1d::from_conv(conv, 64)?;
        ac.set_compact(1 << 20)?;
        ac.weights().eval()?;
        v.push(("n64".to_string(), GenConv::Fft(a)));
        v.push(("n64c".to_string(), GenConv::Fft(ac)));
    }
    f64_.weights().eval()?;
    v.push(("s32".to_string(), GenConv::Short(ShortFftConv1d::from_fft(&f64_, 32)?)));
    if k < 16 && k <= 9 {
        v.push(("s16".to_string(), GenConv::Short(ShortFftConv1d::from_fft(&f64_, 16)?)));
    }
    Ok(v)
}

fn aff_rows(c: i32) -> Result<Array> {
    let a = ops::concatenate(&[random::normal::<f32>(&[1, c], None, None, None)?.multiply(Array::from_f32(0.1))?, Array::ones::<f32>(&[1, c])?.multiply(Array::from_f32(0.7))?, random::normal::<f32>(&[1, c], None, None, None)?.multiply(Array::from_f32(0.1))?, Array::ones::<f32>(&[1, c])?.multiply(Array::from_f32(1.3))?, Array::ones::<f32>(&[1, c])?.multiply(Array::from_f32(1.0 / 1.3))?], 0)?;
    a.eval()?;
    Ok(a)
}

fn check() -> Result<()> {
    let kern = FftKernels::new()?;
    let mut worst_direct = 0f64;
    let mut worst_main = 0f64;
    let mut worst_stat = 0f64;
    for &(c, k) in &[(256, 7), (256, 11), (128, 11), (128, 7)] {
        for &d in &[1, 3, 5] {
            let conv = mk_conv(c, k, d)?;
            let vs = variants(&conv, c, k)?;
            for &t in &[1, 2, 3, 5, 9, 10, 11, 21, 22, 23, 25, 26, 27, 53, 54, 55, 57, 58, 59, 77, 78, 79, 131, 1000, 3001] {
                let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
                let res = random::normal::<f32>(&[1, t, c], None, None, None)?;
                let aff = aff_rows(c)?;
                let yd = conv.forward(&x)?;
                let (y_main, p_main) = vs[0].1.forward(&kern, &x, Some(&aff), Some(&res))?;
                let one = Array::ones::<f32>(&[c])?;
                let h0 = Array::zeros::<f32>(&[2 * c])?;
                for (name, v) in &vs {
                    let (y0, _) = v.forward(&kern, &x, None, None)?;
                    let e0 = rel(&y0, &yd);
                    let (y1, p1) = v.forward(&kern, &x, Some(&aff), Some(&res))?;
                    let e1 = rel(&y1, &y_main);
                    // statistics: affine rows (mean, rstd) from the kernel's partials vs from the output itself
                    let a1 = kern.affine(&p1, &h0, &one, &one)?;
                    let a2 = kern.affine(&kern.partials(&y1)?, &h0, &one, &one)?;
                    let es = rel(&a1.index(0..2), &a2.index(0..2));
                    let _ = &p_main;
                    worst_direct = worst_direct.max(e0);
                    worst_main = worst_main.max(e1);
                    worst_stat = worst_stat.max(es);
                    if e0 > 2e-6 || e1 > 2e-6 || es > 1e-5 {
                        println!("C={c} k={k} d={d} T={t} {name}: vs direct {e0:.2e}, vs main {e1:.2e}, stats {es:.2e}");
                    }
                }
            }
        }
        println!("C={c} k={k}: worst so far: vs direct {worst_direct:.2e}, vs main {worst_main:.2e}, stats {worst_stat:.2e}");
    }
    Ok(())
}

use mlx_rs::ops::indexing::IndexOp;

/// Round-robin timing: every repetition runs each closure once (so drifts in machine load hit
/// every variant alike); returns the median ms per closure.
fn med_rr(fs: &[Box<dyn Fn() -> Result<Array> + '_>]) -> Result<Vec<f64>> {
    for f in fs {
        for _ in 0..3 {
            f()?.eval()?;
        }
    }
    let mut v = vec![vec![]; fs.len()];
    for _ in 0..21 {
        for (i, f) in fs.iter().enumerate() {
            let t = Instant::now();
            f()?.eval()?;
            v[i].push(t.elapsed().as_secs_f64() * 1e3);
        }
    }
    Ok(v.into_iter().map(|mut x| {
        x.sort_by(|a, b| a.partial_cmp(b).unwrap());
        x[x.len() / 2]
    }).collect())
}

fn sweep(only: Option<usize>) -> Result<()> {
    let kern = FftKernels::new()?;
    let frames = [25, 38, 50, 63, 75, 90, 100, 125, 150, 186, 219, 250, 300, 400, 500];
    for (si, &(c, k, stage)) in [(256, 7, 0), (256, 11, 0), (128, 11, 1), (128, 7, 1)].iter().enumerate() {
        if only.is_some_and(|o| o != si) {
            continue;
        }
        // a resblock-like chain, twice: (1, 1), (3, 1), (5, 1)
        let ds = [1, 1, 3, 1, 5, 1];
        let convs: Vec<Conv1d> = ds.iter().map(|&d| mk_conv(c, k, d)).collect::<Result<_>>()?;
        let vars: Vec<Vec<(String, GenConv)>> = convs.iter().map(|cv| variants(cv, c, k)).collect::<Result<_>>()?;
        let names: Vec<String> = vars[0].iter().map(|v| v.0.clone()).collect();
        println!("\nC={c} k={k} (stage {stage}): ms per complete conv (chain of 12, d = 1,1,3,1,5,1 twice; round-robin median of 21)");
        println!("{:>5} {:>6} {}", "F", "T", names.iter().map(|n| format!("{n:>9}")).collect::<String>());
        let h = Array::zeros::<f32>(&[2 * c])?;
        let al = Array::ones::<f32>(&[c])?;
        for &f in &frames {
            let t = if stage == 0 { 20 * f } else { 120 * f + 1 };
            let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
            x.eval()?;
            let (kern, vars, h, al, x) = (&kern, &vars, &h, &al, &x);
            let fs: Vec<Box<dyn Fn() -> Result<Array>>> = (0..names.len())
                .map(|vi| -> Box<dyn Fn() -> Result<Array>> {
                    Box::new(move || {
                        let mut x = x.clone();
                        let mut part = kern.partials(&x)?;
                        for _ in 0..2 {
                            for cv in vars.iter() {
                                let aff = kern.affine(&part, h, al, al)?;
                                let g = &cv[vi].1;
                                let z = g.transform_in(kern, &x, Some(&aff))?;
                                let (y, p) = g.transform_out_avg(kern, &g.mix(&z)?, t, Some(&x), None)?;
                                x = y;
                                part = p;
                            }
                        }
                        Ok(ops::add(&x.sum(None)?, &part.sum(None)?)?)
                    })
                })
                .collect();
            let ms = med_rr(&fs)?;
            let mut line = format!("{f:5} {t:6}");
            for m in ms {
                line += &format!(" {:9.4}", m / 12.0);
            }
            println!("{line}");
        }
    }
    Ok(())
}

/// Component times at stage-0 short shapes (C = 256, k = 7): forward transform, mixing GEMMs
/// with 12 distinct weight copies (streamed) vs one shared copy (cache-resident), inverse
/// transform, affine. Each component: 12 independent instances per eval, ms per instance.
fn parts() -> Result<()> {
    let kern = FftKernels::new()?;
    let c = 256;
    for &(k, f) in &[(7, 25), (7, 50), (11, 50)] {
        let t = 20 * f;
        let convs: Vec<Conv1d> = (0..12).map(|_| mk_conv(c, k, 1)).collect::<Result<_>>()?;
        let vars: Vec<Vec<(String, GenConv)>> = convs.iter().map(|cv| variants(cv, c, k)).collect::<Result<_>>()?;
        let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
        let aff = aff_rows(c)?;
        x.eval()?;
        println!("\nC={c} k={k} T={t} (F={f}): ms per instance (12 per eval)");
        for vi in 0..vars[0].len() {
            let g0 = &vars[0][vi].1;
            let z = g0.transform_in(&kern, &x, Some(&aff))?;
            z.eval()?;
            let p = g0.mix(&z)?;
            mlx_rs::transforms::eval(p.iter())?;
            let fs: Vec<Box<dyn Fn() -> Result<Array> + '_>> = vec![
                Box::new(|| Ok(ops::stack(&(0..12).map(|i| Ok(vars[i][vi].1.transform_in(&kern, &x.add(Array::from_f32(i as f32))?, Some(&aff))?.sum(None)?)).collect::<Result<Vec<_>>>()?, 0)?)),
                Box::new(|| Ok(ops::stack(&(0..12).map(|i| Ok(vars[i][vi].1.mix(&z)?.iter().map(|a| a.sum(None).unwrap()).fold(Array::from_f32(0.0), |a, b| a.add(b).unwrap()))).collect::<Result<Vec<_>>>()?, 0)?)),
                Box::new(|| Ok(ops::stack(&(0..12).map(|_| Ok(g0.mix(&z)?.iter().map(|a| a.sum(None).unwrap()).fold(Array::from_f32(0.0), |a, b| a.add(b).unwrap()))).collect::<Result<Vec<_>>>()?, 0)?)),
                Box::new(|| Ok(ops::stack(&(0..12).map(|i| { let (y, q) = vars[i][vi].1.transform_out_avg(&kern, &p, t, Some(&x), None)?; Ok(y.sum(None)?.add(q.sum(None)?)?) }).collect::<Result<Vec<_>>>()?, 0)?)),
            ];
            let ms = med_rr(&fs)?;
            println!("  {:8} fwd {:.4}  gemm streamed {:.4}  gemm shared {:.4}  inv {:.4}", vars[0][vi].0, ms[0] / 12.0, ms[1] / 12.0, ms[2] / 12.0, ms[3] / 12.0);
        }
    }
    Ok(())
}

/// f64 host reference of a stride-1 "same" conv (`w [out, k, in]`).
fn direct_host(x: &[f32], t: usize, c: usize, w: &[f32], b: &[f32], k: usize, d: usize) -> Vec<f64> {
    let pad = d * (k - 1) / 2;
    let mut y = vec![0f64; t * c];
    for tt in 0..t {
        for o in 0..c {
            let mut acc = b[o] as f64;
            for j in 0..k {
                let u = tt as i64 + (j * d) as i64 - pad as i64;
                if u < 0 || u >= t as i64 {
                    continue;
                }
                let xr = &x[u as usize * c..u as usize * c + c];
                let wr = &w[(o * k + j) * c..(o * k + j) * c + c];
                acc += xr.iter().zip(wr).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>();
            }
            y[tt * c + o] = acc;
        }
    }
    y
}

/// Winograd F(6, 3) vs F(4, 3): error against an f64 direct conv (random asymmetric weights;
/// normal, offset / cancellation-heavy and impulse inputs; lengths around the tile and
/// threadgroup boundaries; dilations 1, 2, 3, 5), metric max |y - ref| / max(1, max |ref|).
fn wino_check() -> Result<()> {
    let kern = FftKernels::new()?;
    let c = 128usize;
    let mut worst = [0f64; 2];
    let mut worst_rel = [0f64; 2];
    for &d in &[1, 2, 3, 5] {
        let conv = mk_conv(c as i32, 3, d)?;
        // asymmetric: make tap 0 larger than tap 2
        let w = conv.w.multiply(Array::from_slice(&[1.7f32, 1.0, 0.4], &[1, 3, 1]))?;
        w.eval()?;
        let conv = Conv1d { w, ..conv };
        let wh = conv.w.as_slice::<f32>().to_vec();
        let bh = conv.b.as_ref().unwrap().as_slice::<f32>().to_vec();
        let ws = [WinoConv1d::from_conv_tile(&conv, mlx_rs::Dtype::Float32, 4)?, WinoConv1d::from_conv_tile(&conv, mlx_rs::Dtype::Float32, 6)?];
        let mut lens: Vec<i32> = vec![1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 23, 24, 25, 47, 48, 49, 50, 95, 96, 97, 145, 191, 192, 193, 289, 290];
        lens.extend([d - 1, d, d + 1, 6 * d - 1, 6 * d, 6 * d + 1, 48 * d - 1, 48 * d, 48 * d + 1].iter().filter(|&&v| v >= 1));
        for &t in &lens {
            for kind in 0..4 {
                let tu = t as usize;
                let xh: Vec<f32> = match kind {
                    0 => random::normal::<f32>(&[t * c as i32], None, None, None)?.as_slice::<f32>().to_vec(),
                    1 => random::normal::<f32>(&[t * c as i32], None, None, None)?.multiply(Array::from_f32(0.01))?.add(Array::from_f32(100.0))?.as_slice::<f32>().to_vec(),
                    2 => (0..tu * c).map(|i| if (i / c) % 2 == 0 { 5.0 } else { -5.0 } + ((i * 7919) % 13) as f32 * 0.01).collect(),
                    _ => (0..tu * c).map(|i| if (i / c) % 6 == 0 || (i / c) % 6 == 5 || i / c == tu - 1 { 50.0 * (1.0 + (i % c) as f32 / c as f32) } else { 0.0 }).collect(),
                };
                let x = Array::from_slice(&xh, &[1, t, c as i32]);
                let r = direct_host(&xh, tu, c, &wh, &bh, 3, d as usize);
                let rmax = r.iter().fold(0f64, |a, v| a.max(v.abs()));
                let rn = r.iter().map(|v| v * v).sum::<f64>().sqrt();
                for (i, wc) in ws.iter().enumerate() {
                    let (y, _) = GenConv::Wino(WinoConv1d::from_conv_tile(&conv, mlx_rs::Dtype::Float32, if i == 0 { 4 } else { 6 })?).forward(&kern, &x, None, None)?;
                    let _ = wc;
                    y.eval()?;
                    let yh = y.as_slice::<f32>();
                    let e = yh.iter().zip(&r).fold(0f64, |a, (y, r)| a.max((*y as f64 - r).abs())) / rmax.max(1.0);
                    let el = yh.iter().zip(&r).map(|(y, r)| (*y as f64 - r).powi(2)).sum::<f64>().sqrt() / rn.max(1e-30);
                    worst[i] = worst[i].max(e);
                    worst_rel[i] = worst_rel[i].max(el);
                }
            }
        }
        println!("d={d}: worst max-abs metric F(4,3) {:.2e}  F(6,3) {:.2e}; worst rel L2 F(4,3) {:.2e}  F(6,3) {:.2e}", worst[0], worst[1], worst_rel[0], worst_rel[1]);
    }
    // with the prologue, residual and statistics: F(6, 3) against F(4, 3)
    let mut wp = 0f64;
    for &(c, d) in &[(128, 1), (128, 5), (256, 3)] {
        let conv = mk_conv(c, 3, d)?;
        let (a, b) = (GenConv::Wino(WinoConv1d::from_conv_tile(&conv, mlx_rs::Dtype::Float32, 4)?), GenConv::Wino(WinoConv1d::from_conv_tile(&conv, mlx_rs::Dtype::Float32, 6)?));
        for &t in &[1, 7, 100, 1001, 6001] {
            let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
            let res = random::normal::<f32>(&[1, t, c], None, None, None)?;
            let aff = aff_rows(c)?;
            let (ya, pa) = a.forward(&kern, &x, Some(&aff), Some(&res))?;
            let (yb, pb) = b.forward(&kern, &x, Some(&aff), Some(&res))?;
            let one = Array::ones::<f32>(&[c])?;
            let h0 = Array::zeros::<f32>(&[2 * c])?;
            let sa = kern.affine(&pa, &h0, &one, &one)?;
            let sb = kern.affine(&pb, &h0, &one, &one)?;
            wp = wp.max(rel(&yb, &ya)).max(rel(&sb.index(0..2), &sa.index(0..2)));
        }
    }
    println!("with prologue / residual / statistics: F(6,3) vs F(4,3) worst rel {wp:.2e}");
    Ok(())
}

/// Complete-conv timing, Winograd F(4, 3) vs F(6, 3), at stage 0 / 1 shapes (chain as `sweep`).
fn wino_sweep() -> Result<()> {
    let kern = FftKernels::new()?;
    let frames = [25, 50, 100, 186, 219, 300, 500];
    for &(c, stage) in &[(256, 0), (128, 1)] {
        let ds = [1, 1, 3, 1, 5, 1];
        let convs: Vec<Conv1d> = ds.iter().map(|&d| mk_conv(c, 3, d)).collect::<Result<_>>()?;
        let vars: Vec<Vec<GenConv>> = convs.iter().map(|cv| Ok(vec![GenConv::Wino(WinoConv1d::from_conv_tile(cv, mlx_rs::Dtype::Float32, 4)?), GenConv::Wino(WinoConv1d::from_conv_tile(cv, mlx_rs::Dtype::Float32, 6)?)])).collect::<Result<_>>()?;
        println!("\nC={c} k=3 (stage {stage}): ms per complete conv (chain of 12; round-robin median of 21)");
        println!("{:>5} {:>6} {:>9} {:>9}", "F", "T", "F(4,3)", "F(6,3)");
        let h = Array::zeros::<f32>(&[2 * c])?;
        let al = Array::ones::<f32>(&[c])?;
        for &f in &frames {
            let t = if stage == 0 { 20 * f } else { 120 * f + 1 };
            let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
            x.eval()?;
            let (kern, vars, h, al, x) = (&kern, &vars, &h, &al, &x);
            let fs: Vec<Box<dyn Fn() -> Result<Array>>> = (0..2)
                .map(|vi| -> Box<dyn Fn() -> Result<Array>> {
                    Box::new(move || {
                        let mut x = x.clone();
                        let mut part = kern.partials(&x)?;
                        for _ in 0..2 {
                            for cv in vars.iter() {
                                let aff = kern.affine(&part, h, al, al)?;
                                let g = &cv[vi];
                                let z = g.transform_in(kern, &x, Some(&aff))?;
                                let (y, p) = g.transform_out_avg(kern, &g.mix(&z)?, t, Some(&x), None)?;
                                x = y;
                                part = p;
                            }
                        }
                        Ok(ops::add(&x.sum(None)?, &part.sum(None)?)?)
                    })
                })
                .collect();
            let ms = med_rr(&fs)?;
            println!("{f:5} {t:6} {:9.4} {:9.4}", ms[0] / 12.0, ms[1] / 12.0);
        }
    }
    Ok(())
}

/// Resident memory of the fast path: MLX active memory after `Decoder::set_fast(true)` (round 4b
/// default), then with the round-4b variants switched off (round-4 configuration), and the time of
/// each step.
fn mem() -> Result<()> {
    use kokoro_mlx::decoder::Decoder;
    use kokoro_mlx::weights::{fixtures_dir, Weights};
    let mb = |b: usize| b as f64 / 1048576.0;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let mut d = Decoder::new_reference(&w)?;
    mlx_rs::memory::clear_cache()?;
    let a0 = mlx_rs::memory::active_memory()?;
    let t = Instant::now();
    d.set_fast(true)?;
    let t1 = t.elapsed().as_secs_f64();
    mlx_rs::memory::clear_cache()?;
    let a1 = mlx_rs::memory::active_memory()?;
    let t = Instant::now();
    d.generator.set_short_tiles(false)?;
    d.generator.set_wino6(false)?;
    let t2 = t.elapsed().as_secs_f64();
    mlx_rs::memory::clear_cache()?;
    let a2 = mlx_rs::memory::active_memory()?;
    println!("reference decoder {:.1} MB; set_fast(true) (r4b default) +{:.1} MB in {:.3} s; without the r4b variants +{:.1} MB (switching took {:.3} s)", mb(a0), mb(a1 - a0), t1, mb(a2 - a0), t2);
    Ok(())
}

fn main() -> Result<()> {
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    random::seed(7)?;
    if std::env::args().any(|a| a == "--check") {
        return check();
    }
    if std::env::args().any(|a| a == "--wino-check") {
        return wino_check();
    }
    if std::env::args().any(|a| a == "--wino") {
        return wino_sweep();
    }
    if std::env::args().any(|a| a == "--mem") {
        return mem();
    }
    if std::env::args().any(|a| a == "--parts") {
        return parts();
    }
    let args: Vec<String> = std::env::args().collect();
    let only = args.iter().position(|a| a == "--only").map(|i| args[i + 1].parse().unwrap());
    sweep(only)
}
