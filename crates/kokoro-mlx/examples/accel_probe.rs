//! Micro-benchmarks of the Accelerate primitives the CPU text side is built on.
//! `heavy cargo run --release -p kokoro-mlx --example accel_probe`

use kokoro_mlx::accel::{exp_inplace, set_blas_multithreaded, sgemm, tanh_inplace, Trans};
use std::time::Instant;

fn med<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f();
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            t.elapsed().as_secs_f64()
        })
        .collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// 12 layers x (qkv, dense, ffn, ffn_out) with ALBERT's shapes, i.e. 22 MB of weights re-read
/// per layer, at M rows. `split` = number of column blocks run concurrently on rayon threads.
fn albert_like(m: usize, split: usize) -> f64 {
    let shapes = [(768usize, 2304usize), (768, 768), (768, 2048), (2048, 768)];
    let ws: Vec<Vec<f32>> = shapes.iter().map(|&(k, n)| vec![0.001f32; k * n]).collect();
    let x = vec![0.01f32; m * 2048];
    let mut ys: Vec<Vec<f32>> = shapes.iter().map(|&(_, n)| vec![0f32; m * n]).collect();
    med(7, || {
        for _ in 0..12 {
            for (i, &(k, n)) in shapes.iter().enumerate() {
                let w = &ws[i];
                let y = &mut ys[i];
                if split == 1 {
                    sgemm(Trans::No, Trans::No, m, n, k, 1.0, &x, k, w, n, 0.0, y, n);
                } else {
                    let nb = n / split;
                    // Each block writes columns [j*nb, (j+1)*nb) of y; disjoint.
                    let yp = y.as_mut_ptr() as usize;
                    let ylen = y.len();
                    rayon::scope(|s| {
                        for j in 0..split {
                            let x = &x;
                            s.spawn(move |_| {
                                // SAFETY: column blocks are disjoint; sgemm writes only [r*n + j*nb, +nb).
                                let y = unsafe { std::slice::from_raw_parts_mut((yp as *mut f32).add(j * nb), ylen - j * nb) };
                                sgemm(Trans::No, Trans::No, m, nb, k, 1.0, x, k, &w[j * nb..], n, 0.0, y, n);
                            });
                        }
                    });
                }
            }
        }
    })
}

fn lstm_step_variants() {
    // whh as [H, G] row-major (= W_hh^T); also W_hh [G, H] row-major for the transposed form.
    let (h, g) = (256usize, 1024usize);
    let w = vec![0.001f32; h * g];
    for &b in &[1usize, 2, 4, 8, 16, 32, 64] {
        let x = vec![0.01f32; b * h];
        let mut y = vec![0f32; b * g];
        let mut yt = vec![0f32; g * b];
        let a = med(7, || {
            for _ in 0..1000 {
                sgemm(Trans::No, Trans::No, b, g, h, 1.0, &x, h, &w, g, 1.0, &mut y, g);
            }
        });
        // Y^T [G, B] = W_hh [G, H] @ X^T  (X stored [B, H] => op(B) = X^T via Trans::Yes)
        let t = med(7, || {
            for _ in 0..1000 {
                sgemm(Trans::No, Trans::Yes, g, b, h, 1.0, &w, h, &x, h, 1.0, &mut yt, b);
            }
        });
        let v = med(7, || {
            for _ in 0..1000 {
                for r in 0..b {
                    sgemm(Trans::No, Trans::No, 1, g, h, 1.0, &x[r * h..], h, &w, g, 1.0, &mut y[r * g..], g);
                }
            }
        });
        println!("lstm step B={b}: rowmajor {:.2} us, transposed {:.2} us, B x gemv {:.2} us", a * 1e3, t * 1e3, v * 1e3);
    }
}

fn main() {
    lstm_step_variants();
    if std::env::args().any(|a| a == "lstm") {
        return;
    }
    for multi in [true, false] {
        set_blas_multithreaded(multi);
        for &m in &[13usize, 32, 100, 200, 512, 2048] {
            let line: Vec<String> = [1usize, 2, 4, 8].iter().map(|&sp| format!("split{sp} {:.2} ms", albert_like(m, sp) * 1e3)).collect();
            println!("albert-like 12 layers, multi={multi}, M={m}: {}", line.join(", "));
        }
    }
    for multi in [true, false] {
        set_blas_multithreaded(multi);
        println!("BLAS multithreaded = {multi}");
        for &(m, k, n) in &[(13, 768, 2304), (100, 768, 2304), (200, 768, 2304), (512, 768, 2048), (2048, 768, 2304), (4096, 2048, 768), (200, 640, 2048)] {
            let a = vec![0.01f32; m * k];
            let b = vec![0.02f32; k * n];
            let mut c = vec![0f32; m * n];
            let t = med(9, || sgemm(Trans::No, Trans::No, m, n, k, 1.0, &a, k, &b, n, 0.0, &mut c, n));
            println!("  sgemm {m}x{k}x{n}: {:.3} ms, {:.0} GFLOP/s", t * 1e3, 2.0 * (m * k * n) as f64 / t / 1e9);
        }
        // LSTM recurrent step: [B,256] x [256,1024].
        for &bsz in &[1usize, 4, 16, 64] {
            let a = vec![0.01f32; bsz * 256];
            let b = vec![0.02f32; 256 * 1024];
            let mut c = vec![0f32; bsz * 1024];
            let t = med(9, || {
                for _ in 0..1000 {
                    sgemm(Trans::No, Trans::No, bsz, 1024, 256, 1.0, &a, 256, &b, 1024, 1.0, &mut c, 1024);
                }
            });
            println!("  lstm step B={bsz}: {:.2} us/step", t * 1e3);
        }
    }
    let mut x = vec![0.3f32; 1 << 20];
    let t = med(9, || tanh_inplace(&mut x));
    println!("vvtanhf: {:.3} ns/elem", t * 1e9 / (1 << 20) as f64);
    let t = med(9, || exp_inplace(&mut x));
    println!("vvexpf: {:.3} ns/elem", t * 1e9 / (1 << 20) as f64);
    let t = med(9, || x.iter_mut().for_each(|v| *v = v.tanh()));
    println!("libm tanhf: {:.3} ns/elem", t * 1e9 / (1 << 20) as f64);
}
