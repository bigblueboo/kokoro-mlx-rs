//! Throughput probes for the shapes the iSTFTNet generator uses (GPU, MLX 0.32 via mlx-rs).
//! Answers "how close to the hardware are we" for matmul / conv1d / element-wise passes.
//!
//! Run: `heavy cargo run --release -p kokoro-mlx --example microbench`

use mlx_rs::{ops, random, Array, Dtype};
use std::time::Instant;

fn median_ms(reps: usize, f: &dyn Fn() -> Array) -> f64 {
    for _ in 0..3 {
        f().eval().unwrap();
    }
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            f().eval().unwrap();
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn rnd(shape: &[i32], dt: Dtype) -> Array {
    let a = random::normal::<f32>(shape, None, None, None).unwrap().as_dtype(dt).unwrap();
    a.eval().unwrap();
    a
}

fn cpu_section() {
    use mlx_rs::{Device, StreamOrDevice};
    let cpu = StreamOrDevice::cpu();
    println!("== CPU device (MLX CPU backend: Accelerate BLAS) ==");
    for (m, k, n) in [(2048, 2048, 2048), (60000, 1408, 128), (6000, 2816, 256), (33 * 1112, 256, 256)] {
        let a = rnd(&[m, k], Dtype::Float32);
        let b = rnd(&[k, n], Dtype::Float32);
        let ms = median_ms(5, &|| a.matmul_device(&b, &cpu).unwrap());
        println!("cpu matmul M={m:6} K={k:5} N={n:4} f32: {ms:8.3} ms  {:5.2} TFLOPS", 2.0 * m as f64 * k as f64 * n as f64 / (ms * 1e-3) / 1e12);
    }
    for (t, c, k) in [(60000, 128, 11), (10000, 256, 11), (500, 1024, 3)] {
        let x = rnd(&[1, t, c], Dtype::Float32);
        let w = rnd(&[c, k, c], Dtype::Float32);
        let ms = median_ms(3, &|| mlx_rs::ops::conv1d_device(&x, &w, 1, (k - 1) / 2, 1, 1, &cpu).unwrap());
        println!("cpu conv1d T={t} C={c} k={k}: {ms:8.3} ms  {:5.2} TFLOPS", 2.0 * t as f64 * (c * c * k) as f64 / (ms * 1e-3) / 1e12);
    }
    let _ = Device::cpu();
}

fn odd_channels() {
    println!("== conv1d with odd channel counts (decoder front / noise convs) vs padded ==");
    for (t, ci, co, k, st) in [(500, 1090, 1024, 3, 1), (500, 1104, 1024, 3, 1), (1000, 1090, 512, 3, 1), (1000, 1104, 512, 3, 1), (500, 514, 1024, 3, 1), (500, 528, 1024, 3, 1), (60001, 22, 256, 12, 6), (60001, 32, 256, 12, 6), (60001, 22, 128, 1, 1), (60001, 32, 128, 1, 1)] {
        let x = rnd(&[1, t, ci], Dtype::Float32);
        let w = rnd(&[co, k, ci], Dtype::Float32);
        let ms = median_ms(15, &|| ops::conv1d(&x, &w, st, (k - st + 1) / 2, 1, 1).unwrap());
        println!("conv1d T={t:6} {ci:5} -> {co:5} k={k:2} stride {st}: {ms:7.3} ms");
    }
    let x = rnd(&[1, 60001, 22], Dtype::Float32);
    let w = rnd(&[22, 128], Dtype::Float32);
    let ms = median_ms(15, &|| ops::matmul(&x, &w).unwrap());
    println!("matmul [60001, 22] x [22, 128]: {ms:7.3} ms");
}

fn main() {
    if std::env::args().any(|a| a == "--odd") {
        odd_channels();
        return;
    }
    if std::env::args().any(|a| a == "--cpu") {
        cpu_section();
        return;
    }
    let dts = [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16];
    println!("== matmul [M, K] x [K, N] ==");
    for (m, k, n) in [(60000, 128, 128), (60000, 384, 128), (60000, 1408, 128), (10000, 2816, 256), (60000, 256, 256), (4096, 4096, 4096)] {
        for dt in dts {
            let a = rnd(&[m, k], dt);
            let b = rnd(&[k, n], dt);
            let ms = median_ms(15, &|| ops::matmul(&a, &b).unwrap());
            let tf = 2.0 * m as f64 * k as f64 * n as f64 / (ms * 1e-3) / 1e12;
            println!("M={m:6} K={k:5} N={n:4} {dt:?}: {ms:8.3} ms  {tf:5.2} TFLOPS");
        }
    }
    println!("== batched matmul [B, M, K] x [B, K, N] ==");
    for (bt, m, k, n) in [(33, 1112, 256, 256), (17, 2000, 256, 256), (33, 186, 512, 512)] {
        for dt in dts {
            let a = rnd(&[bt, m, k], dt);
            let b = rnd(&[bt, k, n], dt);
            let ms = median_ms(15, &|| ops::matmul(&a, &b).unwrap());
            let tf = 2.0 * (bt * m) as f64 * k as f64 * n as f64 / (ms * 1e-3) / 1e12;
            println!("B={bt:3} M={m:5} K={k:4} N={n:4} {dt:?}: {ms:8.3} ms  {tf:5.2} TFLOPS");
        }
    }
    println!("== conv1d NLC [1, T, C] * [C, k, C] ==");
    for (t, c) in [(60000, 128), (10000, 256)] {
        for (k, d) in [(3, 1), (7, 1), (11, 1), (11, 5), (7, 5)] {
            for dt in dts {
                let x = rnd(&[1, t, c], dt);
                let w = rnd(&[c, k, c], dt);
                let pad = d * (k - 1) / 2;
                let ms = median_ms(15, &|| ops::conv1d(&x, &w, 1, pad, d, 1).unwrap());
                let tf = 2.0 * t as f64 * (c * c * k) as f64 / (ms * 1e-3) / 1e12;
                println!("T={t:6} C={c:4} k={k:2} d={d} {dt:?}: {ms:8.3} ms  {tf:5.2} TFLOPS");
            }
        }
    }
    println!("== element-wise / reductions on [1, 60000, 128] f32 (30.7 MB) ==");
    let x = rnd(&[1, 60000, 128], Dtype::Float32);
    let a = rnd(&[1, 1, 128], Dtype::Float32);
    let ms = median_ms(25, &|| x.multiply(&a).unwrap());
    println!("x * a:            {ms:7.3} ms  ({:.0} GB/s r+w)", 2.0 * 30.72e6 / (ms * 1e-3) / 1e9);
    let ms = median_ms(25, &|| x.mean_axis(1, true).unwrap());
    println!("mean over T:      {ms:7.3} ms  ({:.0} GB/s r)", 30.72e6 / (ms * 1e-3) / 1e9);
    let ms = median_ms(25, &|| x.add(&x.multiply(&a).unwrap().sin().unwrap().square().unwrap().multiply(&a).unwrap()).unwrap());
    println!("snake (5 passes): {ms:7.3} ms");
    let ms = median_ms(25, &|| ops::pad(&x, &[(0, 0), (5, 5), (0, 0)], None, None).unwrap());
    println!("pad 5 in T:       {ms:7.3} ms");
}
