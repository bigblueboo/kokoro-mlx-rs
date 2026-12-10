//! Round-4 probes for the CPU text side (docs/perf/TEXT_SIDE_LOG.md, "Round 4").
//! `heavy cargo run --release -p kokoro-mlx --example text_r4_probe -- [split|...]`
//!
//! `split`: ALBERT-shaped GEMM sequence (12 layers x qkv, dense, ffn, ffn_out) with the output
//! columns owned by P persistent threads (each with its own packed weight slice, single-threaded
//! BLAS), a spin barrier after every GEMM. Reports wall time and the CPUs the threads ran on.

use kokoro_mlx::accel::{set_blas_multithreaded, sgemm, Trans};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

extern "C" {
    fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
}

fn cpu_now() -> usize {
    let mut c = 0usize;
    // SAFETY: writes one usize through a valid pointer.
    unsafe { pthread_cpu_number_np(&mut c) };
    c
}

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

const SHAPES: [(usize, usize); 4] = [(768, 2304), (768, 768), (768, 2048), (2048, 768)];

struct SpinBarrier {
    n: usize,
    count: AtomicUsize,
    gen: AtomicUsize,
}

impl SpinBarrier {
    fn wait(&self) {
        let g = self.gen.load(Ordering::Acquire);
        if self.count.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
            self.count.store(0, Ordering::Relaxed);
            self.gen.store(g + 1, Ordering::Release);
        } else {
            while self.gen.load(Ordering::Acquire) == g {
                std::hint::spin_loop();
            }
        }
    }
}

fn split(m: usize, p: usize, reps: usize) -> (f64, Vec<Vec<usize>>) {
    // per thread, per shape: packed [k, nb] slice
    let slices: Vec<Vec<Vec<f32>>> = (0..p)
        .map(|j| SHAPES.iter().map(|&(k, n)| vec![0.001f32 * (j + 1) as f32; k * (n / p)]).collect())
        .collect();
    let x = vec![0.01f32; m * 2048];
    let bar = SpinBarrier { n: p, count: AtomicUsize::new(0), gen: AtomicUsize::new(0) };
    let mut times = Vec::new();
    let mut cpus = vec![Vec::new(); p];
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..p)
            .map(|j| {
                let (slices, x, bar) = (&slices, &x, &bar);
                sc.spawn(move || {
                    let mut ys: Vec<Vec<f32>> = SHAPES.iter().map(|&(_, n)| vec![0f32; m * (n / p)]).collect();
                    let mut seen = Vec::new();
                    let mut ts = Vec::new();
                    for _ in 0..reps + 1 {
                        bar.wait();
                        let t = Instant::now();
                        for _ in 0..12 {
                            for (i, &(k, n)) in SHAPES.iter().enumerate() {
                                let nb = n / p;
                                sgemm(Trans::No, Trans::No, m, nb, k, 1.0, x, k, &slices[j][i], nb, 0.0, &mut ys[i], nb);
                                bar.wait();
                            }
                        }
                        ts.push(t.elapsed().as_secs_f64());
                        let c = cpu_now();
                        if !seen.contains(&c) {
                            seen.push(c);
                        }
                    }
                    (ts, seen)
                })
            })
            .collect();
        for (j, h) in hs.into_iter().enumerate() {
            let (ts, seen) = h.join().unwrap();
            if j == 0 {
                times = ts[1..].to_vec();
            }
            cpus[j] = seen;
        }
    });
    (med(times), cpus)
}

extern "C" {
    fn pthread_set_qos_class_self_np(qos: u32, rel: i32) -> i32;
}
const QOS_USER_INTERACTIVE: u32 = 0x21;

/// 0 / 1: P clusters, 2: E cluster (M4 Pro numbering: CPUs 0-3 E, 4-7 P0, 8-11 P1).
fn cluster_of(cpu: usize) -> usize {
    match cpu {
        0..=3 => 2,
        4..=7 => 0,
        _ => 1,
    }
}

/// Column tiles of width `tw`, first half owned by P cluster 0, second by P cluster 1; members
/// take tiles from their current cluster's queue first, then steal. Returns (median wall,
/// tiles executed per cluster).
fn affine(m: usize, p: usize, tw: usize, reps: usize) -> (f64, [usize; 3]) {
    use std::sync::Mutex;
    let tiles: Vec<Vec<Vec<f32>>> = SHAPES.iter().map(|&(k, n)| (0..n / tw).map(|t| vec![0.001f32 * (t + 1) as f32; k * tw]).collect()).collect();
    let outs: Vec<Vec<Mutex<Vec<f32>>>> = SHAPES.iter().map(|&(_, n)| (0..n / tw).map(|_| Mutex::new(vec![0f32; m * tw])).collect()).collect();
    let x = vec![0.01f32; m * 2048];
    let ngemm = (reps + 1) * 48;
    let ctr: Vec<[AtomicUsize; 2]> = (0..ngemm).map(|_| [AtomicUsize::new(0), AtomicUsize::new(0)]).collect();
    let bar = SpinBarrier { n: p, count: AtomicUsize::new(0), gen: AtomicUsize::new(0) };
    let cnt: Vec<AtomicUsize> = (0..3).map(|_| AtomicUsize::new(0)).collect();
    let mut times = Vec::new();
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..p)
            .map(|_| {
                let (tiles, outs, x, bar, ctr, cnt) = (&tiles, &outs, &x, &bar, &ctr, &cnt);
                sc.spawn(move || {
                    // SAFETY: plain C call on the current thread.
                    unsafe { pthread_set_qos_class_self_np(QOS_USER_INTERACTIVE, 0) };
                    let mut ts = Vec::new();
                    let mut g = 0;
                    for _ in 0..reps + 1 {
                        bar.wait();
                        let t = Instant::now();
                        for _ in 0..12 {
                            for (i, &(k, n)) in SHAPES.iter().enumerate() {
                                let nt = n / tw;
                                let half = nt.div_ceil(2);
                                loop {
                                    let c = cluster_of(cpu_now());
                                    let order = if c == 1 { [1, 0] } else { [0, 1] };
                                    let mut got = None;
                                    for q in order {
                                        let (lo, hi) = if q == 0 { (0, half) } else { (half, nt) };
                                        let j = ctr[g][q].fetch_add(1, Ordering::Relaxed);
                                        if lo + j < hi {
                                            got = Some(lo + j);
                                            break;
                                        }
                                    }
                                    let Some(tile) = got else { break };
                                    cnt[c].fetch_add(1, Ordering::Relaxed);
                                    let mut y = outs[i][tile].lock().unwrap();
                                    sgemm(Trans::No, Trans::No, m, tw, k, 1.0, x, k, &tiles[i][tile], tw, 0.0, &mut y, tw);
                                }
                                g += 1;
                                bar.wait();
                            }
                        }
                        ts.push(t.elapsed().as_secs_f64());
                    }
                    ts
                })
            })
            .collect();
        for (j, h) in hs.into_iter().enumerate() {
            let ts = h.join().unwrap();
            if j == 0 {
                times = ts[1..].to_vec();
            }
        }
    });
    (med(times), [0, 1, 2].map(|c| cnt[c].load(Ordering::Relaxed) / (reps + 1)))
}

/// As `split` but with the SME kernel: P threads, each owning a contiguous panel range of every
/// weight (static), X packed by each thread itself.
fn sme_split(m: usize, p: usize, reps: usize) -> (f64, Vec<Vec<usize>>) {
    use kokoro_mlx::sme::{self, OutPtr, PackedB};
    let ws: Vec<PackedB> = SHAPES.iter().map(|&(k, n)| PackedB::new(&vec![0.001f32; k * n], k, n, None)).collect();
    let x = vec![0.01f32; m * 2048];
    let mut ys: Vec<Vec<f32>> = SHAPES.iter().map(|&(_, n)| vec![0f32; m * n]).collect();
    let outs: Vec<OutPtr> = ys.iter_mut().map(|y| OutPtr::new(y)).collect();
    let bar = SpinBarrier { n: p, count: AtomicUsize::new(0), gen: AtomicUsize::new(0) };
    let mut times = Vec::new();
    let mut cpus = vec![Vec::new(); p];
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..p)
            .map(|j| {
                let (ws, x, bar, outs) = (&ws, &x, &bar, &outs);
                sc.spawn(move || {
                    // SAFETY: plain C call on the current thread.
                    unsafe { pthread_set_qos_class_self_np(QOS_USER_INTERACTIVE, 0) };
                    let mut pa = Vec::new();
                    let mut seen = Vec::new();
                    let mut ts = Vec::new();
                    for _ in 0..reps + 1 {
                        bar.wait();
                        let t = Instant::now();
                        for _ in 0..12 {
                            for (i, &(k, n)) in SHAPES.iter().enumerate() {
                                sme::pack_a(x, k, m, k, &mut pa);
                                // SAFETY: thread j writes only its own panel range.
                                unsafe { sme::gemm_cols(&pa, m, &ws[i], ws[i].split(j, p), outs[i], n, false) };
                                bar.wait();
                            }
                        }
                        ts.push(t.elapsed().as_secs_f64());
                        let c = cpu_now();
                        if !seen.contains(&c) {
                            seen.push(c);
                        }
                    }
                    (ts, seen)
                })
            })
            .collect();
        for (j, h) in hs.into_iter().enumerate() {
            let (ts, seen) = h.join().unwrap();
            if j == 0 {
                times = ts[1..].to_vec();
            }
            cpus[j] = seen;
        }
    });
    (med(times), cpus)
}

fn unsplit(m: usize, reps: usize) -> f64 {
    let ws: Vec<Vec<f32>> = SHAPES.iter().map(|&(k, n)| vec![0.001f32; k * n]).collect();
    let x = vec![0.01f32; m * 2048];
    let mut ys: Vec<Vec<f32>> = SHAPES.iter().map(|&(_, n)| vec![0f32; m * n]).collect();
    let mut ts = Vec::new();
    for _ in 0..reps + 1 {
        let t = Instant::now();
        for _ in 0..12 {
            for (i, &(k, n)) in SHAPES.iter().enumerate() {
                sgemm(Trans::No, Trans::No, m, n, k, 1.0, &x, k, &ws[i], n, 0.0, &mut ys[i], n);
            }
        }
        ts.push(t.elapsed().as_secs_f64());
    }
    med(ts[1..].to_vec())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args.first().cloned().unwrap_or_else(|| "split".into());
    let ms: Vec<usize> = vec![13, 30, 100, 200, 500];
    if what == "attn" {
        for &(len, qn) in &[(14usize, 14usize), (202, 128), (512, 128), (512, 512)] {
            let (all, sm) = kokoro_mlx::text_cpu::attn_task_bench(len, qn, 51);
            println!("attention task len={len} qn={qn}: {all:.1} us (softmax {sm:.1} us = {:.2} ns/score)", sm * 1e3 / (len * qn) as f64);
        }
    }
    if what == "lstm" {
        use kokoro_mlx::cpu_math::neon;
        let (h, g) = (256usize, 1024usize);
        let w: Vec<f32> = (0..h * g).map(|i| ((i % 97) as f32 - 48.0) * 1e-3).collect();
        for &b in &[1usize, 4, 8] {
            let x = vec![0.01f32; b * h];
            let mut y = vec![0f32; b * g];
            let mut ts = Vec::new();
            for _ in 0..9 {
                let t = Instant::now();
                for _ in 0..1000 {
                    sgemm(Trans::No, Trans::No, b, g, h, 1.0, &x, h, &w, g, 0.0, &mut y, g);
                }
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            println!("accelerate step B={b}: {:.2} us", med(ts));
            // two concurrent threads, each its own weights
            let w2 = w.clone();
            let t2: Vec<f64> = std::thread::scope(|sc| {
                let hs: Vec<_> = [&w, &w2]
                    .into_iter()
                    .map(|wm| {
                        let x = x.clone();
                        sc.spawn(move || {
                            let mut y = vec![0f32; b * g];
                            let t = Instant::now();
                            for _ in 0..5000 {
                                sgemm(Trans::No, Trans::No, b, g, h, 1.0, &x, h, wm, g, 0.0, &mut y, g);
                            }
                            t.elapsed().as_secs_f64() * 1e6 / 5000.0
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            println!("  two threads concurrently: {:.2} / {:.2} us (cpus differ?)", t2[0], t2[1]);
        }
        let xg = vec![0.1f32; g];
        let gg = vec![-0.2f32; g];
        let mut c = vec![0.3f32; h];
        let mut hh = vec![0f32; h];
        let mut ts = Vec::new();
        for _ in 0..9 {
            let t = Instant::now();
            for _ in 0..10000 {
                neon::lstm_cell(&xg, &gg, &mut c, &mut hh);
                c[0] = 0.3;
            }
            ts.push(t.elapsed().as_secs_f64() * 1e2);
        }
        println!("lstm_cell (H=256): {:.3} us", med(ts));
        // realistic step: g = h @ W (Accelerate), then the cell reading g and writing h
        let mut gbuf = vec![0f32; g];
        let mut ts = Vec::new();
        for _ in 0..9 {
            let t = Instant::now();
            for _ in 0..10000 {
                sgemm(Trans::No, Trans::No, 1, g, h, 1.0, &hh, h, &w, g, 0.0, &mut gbuf, g);
                neon::lstm_cell(&xg, &gbuf, &mut c, &mut hh);
            }
            ts.push(t.elapsed().as_secs_f64() * 1e2);
        }
        println!("step = accelerate gemv + cell: {:.3} us", med(ts));
        // SME FMOPA kernel with 1 valid row
        let pw = kokoro_mlx::sme::PackedB::new(&w, h, g, None);
        let mut pa = vec![0f32; h * 16];
        let mut ts = Vec::new();
        for _ in 0..9 {
            let t = Instant::now();
            for _ in 0..10000 {
                kokoro_mlx::sme::pack_block(&hh, h, 1, h, &mut pa, 16);
                // SAFETY: gbuf is exclusively owned here.
                unsafe { kokoro_mlx::sme::gemm_cols(&pa, 1, &pw, 0..pw.panels(), kokoro_mlx::sme::OutPtr::new(&mut gbuf), g, false) };
                neon::lstm_cell(&xg, &gbuf, &mut c, &mut hh);
            }
            ts.push(t.elapsed().as_secs_f64() * 1e2);
        }
        println!("step = sme fmopa (1 row) + cell: {:.3} us", med(ts));
    }
    if what == "elem" {
        use kokoro_mlx::cpu_math::neon;
        use std::arch::aarch64::*;
        let n = 1 << 20;
        let src: Vec<f32> = (0..n).map(|i| ((i * 7919 % 10007) as f32 / 10007.0 - 0.5) * 12.0).collect();
        let time = |name: &str, f: &mut dyn FnMut(&mut [f32])| {
            let mut x = src.clone();
            let mut ts = Vec::new();
            for _ in 0..15 {
                x.copy_from_slice(&src);
                let t = Instant::now();
                f(&mut x);
                ts.push(t.elapsed().as_secs_f64());
            }
            println!("{name:24} {:.3} ns/elem", med(ts) * 1e9 / n as f64);
        };
        time("exp_slice", &mut |x| neon::exp_slice(x));
        time("tanh_slice", &mut |x| neon::tanh_slice(x));
        time("gelu (tanh form)", &mut |x| {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            let mut tmp = [0f32; 1024];
            for c in x.chunks_mut(1024) {
                for (t, &v) in tmp.iter_mut().zip(c.iter()) {
                    *t = k * (v + 0.044715 * (v * v * v));
                }
                neon::tanh_slice(&mut tmp);
                for (v, &t) in c.iter_mut().zip(tmp.iter()) {
                    *v = 0.5 * *v * (1.0 + t);
                }
            }
        });
        time("gelu (sigmoid form)", &mut |x| {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            // SAFETY: chunks of 4 inside x (len multiple of 4).
            unsafe {
                for c in x.chunks_exact_mut(4) {
                    let v = vld1q_f32(c.as_ptr());
                    let u = vmulq_f32(vdupq_n_f32(-2.0 * k), vfmaq_f32(v, vdupq_n_f32(0.044715), vmulq_f32(vmulq_f32(v, v), v)));
                    let e = neon::exp4(u);
                    vst1q_f32(c.as_mut_ptr(), vdivq_f32(v, vaddq_f32(vdupq_n_f32(1.0), e)));
                }
            }
        });
        time("gelu (sigmoid, x2 unroll)", &mut |x| {
            let k = (2.0f32 / std::f32::consts::PI).sqrt();
            // SAFETY: chunks of 8 inside x.
            unsafe {
                for c in x.chunks_exact_mut(8) {
                    let v0 = vld1q_f32(c.as_ptr());
                    let v1 = vld1q_f32(c.as_ptr().add(4));
                    let u0 = vmulq_f32(vdupq_n_f32(-2.0 * k), vfmaq_f32(v0, vdupq_n_f32(0.044715), vmulq_f32(vmulq_f32(v0, v0), v0)));
                    let u1 = vmulq_f32(vdupq_n_f32(-2.0 * k), vfmaq_f32(v1, vdupq_n_f32(0.044715), vmulq_f32(vmulq_f32(v1, v1), v1)));
                    let e0 = neon::exp4(u0);
                    let e1 = neon::exp4(u1);
                    vst1q_f32(c.as_mut_ptr(), vdivq_f32(v0, vaddq_f32(vdupq_n_f32(1.0), e0)));
                    vst1q_f32(c.as_mut_ptr().add(4), vdivq_f32(v1, vaddq_f32(vdupq_n_f32(1.0), e1)));
                }
            }
        });
        time("vvtanhf", &mut |x| kokoro_mlx::accel::tanh_inplace(x));
        time("vvexpf", &mut |x| kokoro_mlx::accel::exp_inplace(x));
    }
    if what == "cols" {
        use kokoro_mlx::sme;
        for &(m, k, n) in &[(202usize, 768usize, 2048usize), (202, 64, 256), (16, 768, 2048)] {
            let x = vec![0.01f32; m * k];
            let w: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 * 0.001).collect();
            let pw = sme::PackedB::new(&w, k, n, None);
            let mut pa = Vec::new();
            sme::pack_a(&x, k, m, k, &mut pa);
            let mut c = vec![0f32; m * n];
            let mut cp = vec![0f32; m.div_ceil(16) * n * 16];
            let mut t_rows = Vec::new();
            let mut t_cols = Vec::new();
            for _ in 0..30 {
                let t = Instant::now();
                // SAFETY: exclusive buffers.
                unsafe { sme::gemm_cols(&pa, m, &pw, 0..pw.panels(), sme::OutPtr::new(&mut c), n, false) };
                t_rows.push(t.elapsed().as_secs_f64());
                let t = Instant::now();
                for q in 0..pw.panels() {
                    // SAFETY: exclusive buffers.
                    unsafe { sme::gemm_panel_packed(&pa, m, &pw, q, sme::OutPtr::new(&mut cp)) };
                }
                t_cols.push(t.elapsed().as_secs_f64());
            }
            println!("{m}x{k}x{n}: rows store {:.1} us, cols store {:.1} us", med(t_rows) * 1e6, med(t_cols) * 1e6);
        }
    }
    if what == "sme" {
        use kokoro_mlx::sme;
        for &(m, k, n) in &[(13usize, 768usize, 2304usize), (200, 768, 2304), (200, 2048, 768), (500, 768, 2048), (1000, 768, 2304)] {
            let x = vec![0.01f32; m * k];
            let w: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 * 0.001).collect();
            let pw = sme::PackedB::new(&w, k, n, None);
            let mut c = vec![0f32; m * n];
            let mut s = Vec::new();
            let mut ts = Vec::new();
            for _ in 0..20 {
                let t = Instant::now();
                sme::gemm(&x, m, k, &pw, &mut c, &mut s);
                ts.push(t.elapsed().as_secs_f64());
            }
            let t_sme = med(ts);
            let mut ts = Vec::new();
            for _ in 0..20 {
                let t = Instant::now();
                sgemm(Trans::No, Trans::No, m, n, k, 1.0, &x, k, &w, n, 0.0, &mut c, n);
                ts.push(t.elapsed().as_secs_f64());
            }
            let t_acc = med(ts);
            let mut ts = Vec::new();
            for _ in 0..20 {
                let t = Instant::now();
                sme::pack_a(&x, k, m, k, &mut s);
                ts.push(t.elapsed().as_secs_f64());
            }
            let fl = 2.0 * (m * k * n) as f64;
            println!(
                "{m}x{k}x{n}: sme {:.1} us ({:.0} GFLOP/s, pack {:.1} us) | accelerate {:.1} us ({:.0} GFLOP/s)",
                t_sme * 1e6,
                fl / t_sme / 1e9,
                med(ts) * 1e6,
                t_acc * 1e6,
                fl / t_acc / 1e9
            );
        }
        for &m in &ms {
            let mut line = format!("M={m:4} SME albert-like:");
            for p in [1usize, 2, 4] {
                let (t, cpus) = sme_split(m, p, 9);
                line.push_str(&format!(" P{p} {:.2} ms {:?} |", t * 1e3, cpus));
            }
            println!("{line}");
        }
    }
    if what == "affine" {
        for &m in &ms {
            let mut line = format!("M={m:4} |");
            for p in [2usize, 3, 4, 6, 8] {
                for tw in [128usize, 256] {
                    let (t, cnt) = affine(m, p, tw, 9);
                    line.push_str(&format!(" P{p}/{tw} {:.2} ms {:?} |", t * 1e3, cnt));
                }
            }
            println!("{line}");
        }
    }
    if what == "split-multi" {
        set_blas_multithreaded(true);
        for &m in &ms {
            let mut line = format!("M={m:4} multiBLAS |");
            for p in [2usize, 4] {
                let (t, cpus) = split(m, p, 9);
                line.push_str(&format!(" P{p} {:.2} ms {:?} |", t * 1e3, cpus));
            }
            println!("{line}");
        }
    }
    if what == "split" {
        let reps = 9;
        set_blas_multithreaded(true);
        for &m in &ms {
            println!("M={m:4} unsplit multiBLAS {:.2} ms", unsplit(m, reps) * 1e3);
        }
        set_blas_multithreaded(false);
        for &m in &ms {
            let mut line = format!("M={m:4} unsplit 1BLAS {:.2} ms |", unsplit(m, reps) * 1e3);
            for p in [2usize, 3, 4, 6, 8] {
                let (t, cpus) = split(m, p, reps);
                line.push_str(&format!(" P{p} {:.2} ms {:?} |", t * 1e3, cpus));
            }
            println!("{line}");
        }
    }
}
