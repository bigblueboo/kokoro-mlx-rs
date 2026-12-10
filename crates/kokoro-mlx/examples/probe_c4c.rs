//! Round 4c probes for the CPU vocoder on SME (docs/perf/ACOUSTIC_LOG.md, "Round 4c").
//!
//! `probe_c4c mix`: rate of `sme::kernel_planes` at the vocoder's mixing shapes (C = 128 / 256,
//! M = 16..256 tiles, 47 planes), on 1, 2, 4 and 8 threads (each thread its own buffers and
//! weights, as concurrent blocks of one conv; weights shared per cluster would be the same).
//! Timing runs go through bench/excl.sh.

use std::time::Instant;

fn mix(args: &[String]) {
    assert!(kokoro_mlx::sme::available(), "needs SME2");
    let reps: usize = args.first().and_then(|v| v.parse().ok()).unwrap_or(200);
    for &c in &[128usize, 256] {
        for &m in &[16usize, 32, 64, 128, 256] {
            let np = 47;
            let nb = m / 16;
            let nq = c / 64;
            for &threads in &[1usize, 2, 4, 8] {
                let shared_w: Vec<f32> = (0..np * c * c).map(|i| ((i * 53 % 97) as f32 - 48.0) * 1e-3).collect();
                let barrier = std::sync::Barrier::new(threads);
                let t0 = Instant::now();
                let times: Vec<f64> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..threads)
                        .map(|_| {
                            let (w, barrier) = (&shared_w, &barrier);
                            s.spawn(move || {
                                let a: Vec<f32> = (0..np * nb * c * 16).map(|i| ((i * 37 % 101) as f32 - 50.0) * 1e-2).collect();
                                let mut y = vec![0f32; np * m * c];
                                barrier.wait();
                                let t = Instant::now();
                                for _ in 0..reps {
                                    // SAFETY: buffers sized for np planes of nb blocks / nq panels; exclusive output.
                                    unsafe { kokoro_mlx::sme::kernel_planes(a.as_ptr(), nb * c * 16, c * 16, w.as_ptr(), c * c, c * 64, 64, c, y.as_mut_ptr(), m * c, c, np, nq, nb) };
                                }
                                std::hint::black_box(&y);
                                t.elapsed().as_secs_f64()
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let _ = t0;
                let wall = times.iter().cloned().fold(0.0, f64::max);
                let flops = 2.0 * (np * m * c * c) as f64 * reps as f64 * threads as f64;
                println!("C {c:3} M {m:3} planes {np} threads {threads}: {:7.1} us per call per thread, total {:6.0} GFLOP/s", wall / reps as f64 * 1e6, flops / wall / 1e9);
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("mix") | None => mix(&args[1.min(args.len())..]),
        Some("mixg") => {
            // the mix probe while a second thread runs the GPU decoder on c4_10s in a loop
            use kokoro_mlx::decoder::{Decoder, Noise};
            use kokoro_mlx::weights::{fixtures_dir, Weights};
            let stop = std::sync::atomic::AtomicBool::new(false);
            std::thread::scope(|s| {
                let stop = &stop;
                s.spawn(move || {
                    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
                    let d = Decoder::new(&w).unwrap();
                    let fx = mlx_rs::Array::load_safetensors(fixtures_dir().join("acoustic_side").join("c4_10s.safetensors")).unwrap();
                    let mut n = 0;
                    let t0 = Instant::now();
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let a = d.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"], &Noise::Seeded(n)).unwrap();
                        a.eval().unwrap();
                        n += 1;
                    }
                    println!("gpu load: {n} decodes, {:.1} ms each", t0.elapsed().as_secs_f64() * 1e3 / n as f64);
                });
                std::thread::sleep(std::time::Duration::from_secs(2));
                mix(&args[1.min(args.len())..]);
                stop.store(true, std::sync::atomic::Ordering::Relaxed);
            });
        }
        Some("xform") => {
            for (name, f, i) in kokoro_mlx::cpu_vocoder::bench_transforms(2_000_000) {
                println!("{name:8} forward {f:6.1} ns, inverse {i:6.1} ns per tile x 4 channels");
            }
        }
        Some(o) => panic!("unknown probe {o}"),
    }
}
