//! Probes for the acoustic-side hill climb (round 2): GEMM layouts of the per-frequency channel
//! mixing (complex 2x2 block vs Gauss 3-multiply, 33 vs 32 bins), conv_post shapes, and
//! read+write bandwidth vs working-set size (does a working set that fits the SLC run faster?).
//!
//! Run: `heavy cargo run --release -p kokoro-mlx --example probe_shapes`
//! Each figure is the median over 9 groups of `R` identical ops evaluated together, per op.

use mlx_rs::{ops, random, Array, Dtype};
use std::time::Instant;

fn per_op_ms(r: usize, f: &dyn Fn() -> Array) -> f64 {
    let run = || {
        let outs: Vec<Array> = (0..r).map(|_| f()).collect();
        mlx_rs::transforms::eval(outs.iter().collect::<Vec<_>>()).unwrap();
    };
    for _ in 0..2 {
        run();
    }
    let mut v: Vec<f64> = (0..9)
        .map(|_| {
            let t = Instant::now();
            run();
            t.elapsed().as_secs_f64() * 1e3 / r as f64
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[4]
}

fn rnd(shape: &[i32], dt: Dtype) -> Array {
    let a = random::normal::<f32>(shape, None, None, None).unwrap().as_dtype(dt).unwrap();
    a.eval().unwrap();
    a
}

fn main() -> anyhow::Result<()> {
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let args: Vec<String> = std::env::args().collect();
    let all = args.len() < 2;
    let want = |k: &str| all || args.iter().any(|a| a == k);
    if want("gemm") {
        println!("== per-frequency GEMM layouts ==");
        for (label, b, m, k) in [("C=128 n=64 k=11 32x[1112,256]", 32, 1112, 256), ("C=128 n=128 k=11 64x[509,256]", 64, 509, 256), ("C=128 n=64 k=7 32x[1035,256]", 32, 1035, 256), ("C=128 n=128 k=7 64x[492,256]", 64, 492, 256), ("C=256 n=64 k=11 32x[186,512]", 32, 186, 512), ("C=256 n=128 k=11 64x[85,512]", 64, 85, 512)] {
            let a = rnd(&[b, m, k], Dtype::Float32);
            let w = rnd(&[b, k, k], Dtype::Float32);
            let ms = per_op_ms(10, &|| ops::matmul(&a, &w).unwrap());
            println!("{label:34}: {ms:7.3} ms  {:5.2} TFLOPS", 2.0 * (b * m) as f64 * (k * k) as f64 / (ms * 1e-3) / 1e12);
        }
        for (c, s) in [(128, 1112), (128, 968), (256, 186), (256, 162), (256, 40), (128, 200)] {
            for (label, b, m, k) in [("block 33x[2C,2C]", 33, s, 2 * c), ("block 32x[2C,2C]", 32, s, 2 * c), ("gauss 99x[C,C]", 99, s, c), ("gauss 96x[C,C]", 96, s, c)] {
                let a = rnd(&[b, m, k], Dtype::Float32);
                let w = rnd(&[b, k, k], Dtype::Float32);
                let ms = per_op_ms(10, &|| ops::matmul(&a, &w).unwrap());
                let fl = 2.0 * (b * m) as f64 * (k * k) as f64;
                println!("C={c:3} S={s:5} {label:18}: {ms:7.3} ms  {:5.2} TFLOPS", fl / (ms * 1e-3) / 1e12);
            }
        }
    }
    if want("post") {
        println!("== conv_post shapes (T = 60001, 128 -> 32, k = 7) ==");
        let x = rnd(&[1, 60001, 128], Dtype::Float32);
        let w = rnd(&[32, 7, 128], Dtype::Float32);
        let ms = per_op_ms(10, &|| ops::conv1d(&x, &w, 1, 3, 1, 1).unwrap());
        println!("conv1d 128->32 k7: {ms:7.3} ms");
        let ms1 = per_op_ms(1, &|| ops::conv1d(&x, &w, 1, 3, 1, 1).unwrap());
        println!("conv1d 128->32 k7 (one per eval): {ms1:7.3} ms");
        for co in [16, 24, 32, 48, 64] {
            let w = rnd(&[co, 7, 128], Dtype::Float32);
            let ms1 = per_op_ms(1, &|| ops::conv1d(&x, &w, 1, 3, 1, 1).unwrap());
            println!("conv1d 128->{co} k7 (one per eval): {ms1:7.3} ms");
        }
        let xs = rnd(&[1, 10000, 128], Dtype::Float32);
        let ms1 = per_op_ms(1, &|| ops::conv1d(&xs, &w, 1, 3, 1, 1).unwrap());
        println!("conv1d 128->32 k7 T=10000 (one per eval): {ms1:7.3} ms");
        let w2 = rnd(&[128, 7 * 32], Dtype::Float32);
        let ms = per_op_ms(10, &|| ops::matmul(&x, &w2).unwrap());
        println!("matmul [60001,128]x[128,224]: {ms:7.3} ms");
        let w3 = rnd(&[128, 7 * 24], Dtype::Float32);
        let ms = per_op_ms(10, &|| ops::matmul(&x, &w3).unwrap());
        println!("matmul [60001,128]x[128,168]: {ms:7.3} ms");
        let xu = rnd(&[1, 10000, 256], Dtype::Float32);
        let wu = rnd(&[256, 12 * 128], Dtype::Float32);
        let ms = per_op_ms(10, &|| ops::matmul(&xu, &wu).unwrap());
        println!("ups1 matmul [10000,256]x[256,1536]: {ms:7.3} ms ({:.2} TFLOPS)", 2.0 * 10000.0 * 256.0 * 1536.0 / (ms * 1e-3) / 1e12);
    }
    if want("bw") {
        println!("== read + write bandwidth vs size (x * 1.0001) ==");
        for mb in [2, 4, 8, 16, 24, 32, 48, 64, 128] {
            let n = (mb << 20) / 4;
            let x = rnd(&[n as i32], Dtype::Float32);
            let r = (512 / mb).max(4);
            let ms = per_op_ms(r, &|| x.multiply(Array::from_f32(1.0001)).unwrap());
            // chained: each op reads the previous op's output (the generator's pattern)
            let chain = per_op_ms(1, &|| {
                let mut y = x.clone();
                for _ in 0..r {
                    y = y.multiply(Array::from_f32(1.0001)).unwrap();
                }
                y
            }) / r as f64;
            println!("{mb:4} MB: independent {ms:7.3} ms {:6.0} GB/s | chained {chain:7.3} ms {:6.0} GB/s (r+w)", 2.0 * (mb << 20) as f64 / (ms * 1e-3) / 1e9, 2.0 * (mb << 20) as f64 / (chain * 1e-3) / 1e9);
        }
    }
    if want("front") {
        println!("== decoder front convs (k = 3): conv1d vs GEMM forms ==");
        for (t, ci, co) in [(500, 1104, 1024), (500, 1024, 1024), (1000, 1104, 512), (1000, 512, 512), (250, 1104, 1024), (500, 512, 512), (1000, 256, 256)] {
            let x = rnd(&[1, t, ci], Dtype::Float32);
            let w = rnd(&[co, 3, ci], Dtype::Float32);
            let fl = 2.0 * t as f64 * 3.0 * (ci * co) as f64;
            let conv = per_op_ms(10, &|| ops::conv1d(&x, &w, 1, 1, 1, 1).unwrap());
            let a = rnd(&[t, 3 * ci], Dtype::Float32);
            let b = rnd(&[3 * ci, co], Dtype::Float32);
            let mm = per_op_ms(10, &|| ops::matmul(&a, &b).unwrap());
            let v2 = rnd(&[4, t / 2, ci], Dtype::Float32);
            let u2 = rnd(&[4, ci, co], Dtype::Float32);
            let w2 = per_op_ms(10, &|| ops::matmul(&v2, &u2).unwrap());
            let v4 = rnd(&[6, t / 4, ci], Dtype::Float32);
            let u4 = rnd(&[6, ci, co], Dtype::Float32);
            let w4 = per_op_ms(10, &|| ops::matmul(&v4, &u4).unwrap());
            println!("T={t:5} {ci:5}->{co:5}: conv1d {conv:6.3} ms ({:4.2} TF) | im2col GEMM {mm:6.3} ({:4.2} TF) | F(2,3) GEMMs {w2:6.3} | F(4,3) GEMMs {w4:6.3}", fl / conv / 1e9, fl / mm / 1e9);
        }
    }
    if want("chain") {
        use kokoro_mlx::fftconv::{FftConv1d, FftKernels};
        use kokoro_mlx::istftnet::Conv1d;
        println!("== chained fused FFT convs (6 in a row, output feeds the next), per conv ==");
        let kern = FftKernels::new()?;
        for c in [128, 256] {
            for t in [60001, 30000, 15000, 7500, 3750] {
                let k = 11;
                let w = random::normal::<f32>(&[c, k, c], None, None, None)?.multiply(Array::from_f32(0.02))?;
                let conv = Conv1d { w, b: Some(Array::zeros::<f32>(&[c])?), stride: 1, padding: (k - 1) / 2, dilation: 1 };
                let fc = FftConv1d::from_conv(&conv, 64)?;
                fc.weights().eval()?;
                let x = rnd(&[1, t, c], Dtype::Float32);
                let ms = per_op_ms(1, &|| {
                    let mut y = x.clone();
                    for _ in 0..6 {
                        y = fc.forward(&kern, &y, None, Some(&y)).unwrap().0;
                    }
                    y
                }) / 6.0;
                println!("C={c} T={t:6}: {ms:7.3} ms per conv, {:6.2} ns per sample", ms * 1e6 / t as f64);
            }
        }
    }
    Ok(())
}
