//! Round 5 probes for the CPU acoustic lane (docs/perf/ACOUSTIC_LOG.md, "Round 5: CPU lane").
//!
//! `probe_c5 rate [reps]`: rate of the SME plane kernels at the vocoder's mixing shapes (47
//! planes, C = 128 / 256, 64 rows per call), fp32 `FMOPA` (`sme::kernel_planes`) against the
//! 4-way i8 and 2-way i16 `SMOPA` (`sme::kernel_planes_int`), on 1, 2, 4 and 8 threads (each
//! thread its own operands; where each thread ran is reported as P0 / P1 / E counts).
//! Rates count 2 ops per multiply-add. Timing runs go through bench/excl.sh.

use kokoro_mlx::cpu_team::{cluster_of, cpu_now};
use kokoro_mlx::sme::{kernel_planes, kernel_planes_int, IntKind};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq)]
enum K {
    F32,
    Int(IntKind),
}

fn rate(reps: usize) {
    assert!(kokoro_mlx::sme::available(), "needs SME2");
    let np = 47;
    let m = 64;
    let nb = m / 16;
    for &c in &[128usize, 256] {
        let nq = c / 64;
        for kind in [K::F32, K::Int(IntKind::I8), K::Int(IntKind::I16)] {
            for &threads in &[1usize, 2, 4, 8] {
                let barrier = std::sync::Barrier::new(threads);
                let res: Vec<(f64, [usize; 3])> = std::thread::scope(|s| {
                    let hs: Vec<_> = (0..threads)
                        .map(|_| {
                            let barrier = &barrier;
                            s.spawn(move || {
                                let mut where_ = [0usize; 3];
                                let t;
                                match kind {
                                    K::F32 => {
                                        let w: Vec<f32> = (0..np * c * c).map(|i| ((i * 53 % 97) as f32 - 48.0) * 1e-3).collect();
                                        let a: Vec<f32> = (0..np * nb * c * 16).map(|i| ((i * 37 % 101) as f32 - 50.0) * 1e-2).collect();
                                        let mut y = vec![0f32; np * m * c];
                                        barrier.wait();
                                        let t0 = Instant::now();
                                        for r in 0..reps {
                                            if r % 16 == 0 {
                                                where_[cluster_of(cpu_now())] += 1;
                                            }
                                            // SAFETY: buffers sized for np planes of nb blocks / nq panels; exclusive output.
                                            unsafe { kernel_planes(a.as_ptr(), nb * c * 16, c * 16, w.as_ptr(), c * c, c * 64, 64, c, y.as_mut_ptr(), m * c, c, np, nq, nb) };
                                        }
                                        t = t0.elapsed().as_secs_f64();
                                        std::hint::black_box(&y);
                                    }
                                    K::Int(ik) => {
                                        // bytes: A blocks [ks][16][way], B panels [ks][64][way]; c values each
                                        let a: Vec<u8> = (0..np * nb * c * 16 * 4 / ik.way()).map(|i| (i * 37 % 101) as u8).collect();
                                        let b: Vec<u8> = (0..np * c * c * 4 / ik.way()).map(|i| (i * 53 % 97) as u8).collect();
                                        let ks = c / ik.way();
                                        let a_bs = ks * 64;
                                        let b_qs = ks * 256;
                                        let mut y = vec![0i32; np * m * c];
                                        barrier.wait();
                                        let t0 = Instant::now();
                                        for r in 0..reps {
                                            if r % 16 == 0 {
                                                where_[cluster_of(cpu_now())] += 1;
                                            }
                                            // SAFETY: as above, byte strides for the packed integer layouts.
                                            unsafe { kernel_planes_int(ik, a.as_ptr(), nb * a_bs, a_bs, b.as_ptr(), nq * b_qs, b_qs, 256, ks, y.as_mut_ptr(), m * c, c, np, nq, nb) };
                                        }
                                        t = t0.elapsed().as_secs_f64();
                                        std::hint::black_box(&y);
                                    }
                                }
                                (t, where_)
                            })
                        })
                        .collect();
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                let wall = res.iter().map(|r| r.0).fold(0.0, f64::max);
                let mut wh = [0usize; 3];
                for r in &res {
                    let mx = (0..3).max_by_key(|&i| r.1[i]).unwrap();
                    wh[mx] += 1;
                }
                let ops = 2.0 * (np * m * c * c) as f64 * reps as f64 * threads as f64;
                let name = match kind {
                    K::F32 => "f32 fmopa",
                    K::Int(IntKind::I8) => "i8 smopa ",
                    K::Int(IntKind::I16) => "i16 smopa",
                };
                println!(
                    "C {c:3} {name} threads {threads} (P0/P1/E {}/{}/{}): {:7.1} us per call per thread, total {:6.0} G op/s",
                    wh[0],
                    wh[1],
                    wh[2],
                    wall / reps as f64 * 1e6,
                    ops / wall / 1e9
                );
            }
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("rate") | None => rate(args.get(1).and_then(|v| v.parse().ok()).unwrap_or(200)),
        Some(o) => panic!("unknown probe {o}"),
    }
}
