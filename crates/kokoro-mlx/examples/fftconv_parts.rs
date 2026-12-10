//! Component timings of one fused FFT conv at the generator's stage-1 / stage-0 shapes.
//! Run: `heavy cargo run --release -p kokoro-mlx --example fftconv_parts`
use kokoro_mlx::fftconv::{FftConv1d, FftKernels};
use kokoro_mlx::istftnet::Conv1d;
use mlx_rs::{ops, random, Array};
use std::time::Instant;

fn med(reps: usize, f: &dyn Fn() -> Array) -> f64 {
    for _ in 0..3 {
        f().eval().unwrap();
    }
    let mut v: Vec<f64> = (0..reps).map(|_| { let t = Instant::now(); f().eval().unwrap(); t.elapsed().as_secs_f64() * 1e3 }).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> anyhow::Result<()> {
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let kern = FftKernels::new()?;
    for (t, c) in [(60001, 128), (10000, 256)] {
        for (k, d, n) in [(3, 1, 32), (3, 1, 64), (7, 1, 64), (11, 1, 64), (11, 5, 64), (11, 1, 128)] {
            let w = random::normal::<f32>(&[c, k, c], None, None, None)?.multiply(Array::from_f32(0.02))?;
            let conv = Conv1d { w: w.clone(), b: Some(Array::zeros::<f32>(&[c])?), stride: 1, padding: d * (k - 1) / 2, dilation: d };
            let fc = FftConv1d::from_conv(&conv, n)?;
            let x = random::normal::<f32>(&[1, t, c], None, None, None)?;
            x.eval()?;
            let aff = ops::concatenate(&[Array::zeros::<f32>(&[1, c])?, Array::ones::<f32>(&[2, c])?.multiply(Array::from_f32(0.5))?, Array::ones::<f32>(&[2, c])?], 0)?;
            aff.eval()?;
            let direct = med(9, &|| conv.forward(&x).unwrap());
            let whole = med(9, &|| { let (y, p) = fc.forward(&kern, &x, Some(&aff), Some(&x)).unwrap(); ops::add(&y.sum(None).unwrap(), &p.sum(None).unwrap()).unwrap() });
            let (y, _) = fc.forward(&kern, &x, Some(&aff), Some(&x))?;
            let yd = conv.forward(&x)?; // without prologue: compare plain conv
            let (y0, _) = fc.forward(&kern, &x, None, None)?;
            let err = y0.subtract(&yd)?.square()?.sum(None)?.sqrt()?.divide(yd.square()?.sum(None)?.sqrt()?)?;
            y.eval()?;
            let u = (t + d - 1) / d; let (_q, s) = fc.tiles(t); let _ = u; let nf = n / 2 + 1;
            let z = random::normal::<f32>(&[nf, s, 2 * c], None, None, None)?; z.eval()?;
            let wf = random::normal::<f32>(&[nf, 2 * c, 2 * c], None, None, None)?; wf.eval()?;
            let gemm = med(9, &|| ops::matmul(&z, &wf).unwrap());
            let part = med(9, &|| kern.partials(&x).unwrap());
            let tin = med(9, &|| fc.transform_in(&kern, &x, Some(&aff)).unwrap());
            let tin0 = med(9, &|| fc.transform_in(&kern, &x, None).unwrap());
            let yf = fc.mix(&fc.transform_in(&kern, &x, Some(&aff))?)?; yf.eval()?;
            let tout = med(9, &|| { let (y, p) = fc.transform_out(&kern, &yf, t, Some(&x)).unwrap(); y.eval().unwrap(); p });
            let mb = (t * c * 4) as f64 / 1e6;
            println!("T={t} C={c} k={k:2} d={d} n={n:3}: direct {direct:6.3} | fft {whole:6.3} = in {tin:5.3} (no prologue {tin0:5.3}) + gemm {gemm:5.3} + out {tout:5.3} (S={s}) | partials {part:5.3} | x {mb:.0} MB | rel err {:.2e}", err.as_slice::<f32>()[0]);
        }
    }
    Ok(())
}
