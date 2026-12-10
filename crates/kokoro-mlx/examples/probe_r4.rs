//! Round-4 probes: per-kernel cost of a dependent chain of small kernels (how much of a short
//! utterance's time is the depth of its kernel chain rather than its work), and weight-streaming
//! GEMMs at short lengths.
//!
//! `heavy target/release/examples/probe_r4`

use anyhow::Result;
use mlx_rs::{random, Array};
use std::time::Instant;

fn time(f: &dyn Fn() -> Result<Vec<Array>>) -> Result<f64> {
    let mut v = vec![];
    for _ in 0..15 {
        let t = Instant::now();
        let outs = f()?;
        mlx_rs::transforms::eval(outs.iter())?;
        v.push(t.elapsed().as_secs_f64());
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(v[7] * 1e3)
}

/// Transform kernels in isolation: `R` independent calls per eval (sync overhead amortised),
/// effective bandwidth of each against the bytes it must move.
fn transforms_probe() -> Result<()> {
    use kokoro_mlx::fftconv::{FftConv1d, FftKernels, WinoConv1d};
    use kokoro_mlx::istftnet::Conv1d;
    use mlx_rs::ops;
    const R: usize = 10;
    let kern = FftKernels::new()?;
    for &(t, c) in &[(60001, 128), (10000, 256)] {
        let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
        x.eval()?;
        let aff = ops::concatenate(&[Array::zeros::<f32>(&[1, c])?, Array::ones::<f32>(&[2, c])?.multiply(Array::from_f32(0.5))?, Array::ones::<f32>(&[2, c])?], 0)?;
        aff.eval()?;
        let a = (t as f64) * (c as f64) * 4.0 / 1e6; // MB per activation
        for &(k, d, n) in &[(7, 1, 64), (11, 1, 128), (3, 1, 0)] {
            let w = random::normal::<f32>(&[c, k, c], None, None, None)?.multiply(Array::from_f32(0.02))?;
            let conv = Conv1d { w, b: Some(Array::zeros::<f32>(&[c])?), stride: 1, padding: d * (k - 1) / 2, dilation: d };
            if n == 0 {
                let wc = WinoConv1d::from_conv(&conv, mlx_rs::Dtype::Float32)?;
                let z = wc.transform_in(&kern, &x, Some(&aff))?;
                z.eval()?;
                let zb = z.size() as f64 * 4.0 / 1e6;
                let yf = wc.mix(&z)?;
                yf.eval()?;
                let t_in = time(&|| Ok((0..R).map(|_| wc.transform_in(&kern, &x, Some(&aff)).unwrap()).collect()))? / R as f64;
                let t_mix = time(&|| Ok((0..R).map(|_| wc.mix(&z).unwrap()).collect()))? / R as f64;
                let t_out = time(&|| Ok((0..R).flat_map(|_| { let (y, p) = wc.transform_out_avg(&kern, &yf, t, Some(&x), None).unwrap(); [y, p] }).collect()))? / R as f64;
                println!("T {t} C {c} wino k=3: in {t_in:.3} ms ({:.0} GB/s) | mix {t_mix:.3} | out {t_out:.3} ms ({:.0} GB/s)", (a + zb) / t_in, (zb + 2.0 * a) / t_out);
                continue;
            }
            let fc = FftConv1d::from_conv(&conv, n)?;
            fc.weights().eval()?;
            let z = fc.transform_in(&kern, &x, Some(&aff))?;
            z.eval()?;
            let zb = z.size() as f64 * 4.0 / 1e6;
            let yf = fc.mix_parts(&z)?;
            mlx_rs::transforms::eval(yf.iter())?;
            let t_in = time(&|| Ok((0..R).map(|_| fc.transform_in(&kern, &x, Some(&aff)).unwrap()).collect()))? / R as f64;
            let t_mix = time(&|| Ok((0..R).map(|_| fc.mix(&z).unwrap()).collect()))? / R as f64;
            let t_out = time(&|| Ok((0..R).flat_map(|_| { let (y, p) = fc.transform_out_parts(&kern, &yf, t, Some(&x), None).unwrap(); [y, p] }).collect()))? / R as f64;
            println!("T {t} C {c} fft k={k} n={n}: in {t_in:.3} ms ({:.0} GB/s) | mix {t_mix:.3} | out {t_out:.3} ms ({:.0} GB/s)", (a + zb) / t_in, (zb + 2.0 * a) / t_out);
        }
        // reference: one read + one write of an activation, as an MLX element-wise op
        let t_cp = time(&|| Ok((0..R).map(|i| x.multiply(Array::from_f32(1.0 + i as f32)).unwrap()).collect()))? / R as f64;
        println!("T {t} C {c} copy-like x * a: {t_cp:.3} ms ({:.0} GB/s)", 2.0 * a / t_cp);
    }
    Ok(())
}

/// Decoder front-end k = 3 convs at short lengths: Winograd F(4, 3) GEMMs (6 C_in C_out weights)
/// vs MLX's direct conv1d (3 C_in C_out weights), `R` independent copies of the weights.
fn frontend_probe() -> Result<()> {
    use mlx_rs::ops;
    const R: usize = 10;
    for &(ci, co) in &[(1104, 1024), (1024, 1024), (1104, 512)] {
        let ww: Vec<Array> = (0..R).map(|_| random::normal::<f32>(&[6, ci, co], None, None, None).unwrap()).collect();
        let wd: Vec<Array> = (0..R).map(|_| random::normal::<f32>(&[co, 3, ci], None, None, None).unwrap()).collect();
        mlx_rs::transforms::eval(ww.iter().chain(wd.iter()))?;
        for &f in &[25, 50, 78, 100, 128, 160, 236, 400] {
            let v = random::normal::<f32>(&[6, (f + 3) / 4, ci], None, None, None)?;
            let x = random::normal::<f32>(&[1, f, ci], None, None, None)?;
            mlx_rs::transforms::eval([&v, &x])?;
            let tw = time(&|| Ok(ww.iter().map(|w| ops::matmul(&v, w).unwrap()).collect()))? / R as f64;
            let td = time(&|| Ok(wd.iter().map(|w| ops::conv1d(&x, w, 1, 1, 1, 1).unwrap()).collect()))? / R as f64;
            println!("{ci:5} -> {co:5}  T {f:4}: winograd {tw:.3} ms  direct {td:.3} ms");
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    if std::env::args().any(|a| a == "--frontend") {
        return frontend_probe();
    }
    if std::env::args().any(|a| a == "--transforms") {
        return transforms_probe();
    }
    for &(rows, c) in &[(64, 128), (1000, 256), (6000, 128), (60000, 128)] {
        let x = random::normal::<f32>(&[1, rows, c], None, None, None)?;
        x.eval()?;
        for &n in &[1usize, 50, 200] {
            // dependent chain: each op reads the previous result
            let dep = time(&|| {
                let mut y = x.clone();
                for _ in 0..n {
                    y = y.multiply(Array::from_f32(1.0001))?.add(Array::from_f32(0.5))?;
                }
                Ok(vec![y])
            })?;
            // independent: n ops on x, outputs all evaluated together
            let ind = time(&|| {
                let mut v = vec![];
                for i in 0..n {
                    v.push(x.multiply(Array::from_f32(1.0 + i as f32 * 1e-4))?.add(Array::from_f32(0.5))?);
                }
                Ok(v)
            })?;
            println!("rows {rows:6} C {c}: {n:4} x 2 ops  dependent {dep:7.3} ms ({:6.2} us/op)  independent {ind:7.3} ms ({:6.2} us/op)", dep * 1e3 / (2 * n) as f64, ind * 1e3 / (2 * n) as f64);
        }
    }
    Ok(())
}
