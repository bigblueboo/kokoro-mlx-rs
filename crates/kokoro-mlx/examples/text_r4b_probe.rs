//! Round-4b probes for the CPU text side (docs/perf/TEXT_SIDE_LOG.md, "Round 4b").
//! `heavy cargo run --release -p kokoro-mlx --example text_r4b_probe -- [lstmsplit|ecore|...]`
//!
//! `lstmsplit`: one LSTM direction (H = 256, W_hh 1 MB fp32) stepped by N threads in lockstep,
//! each owning 256/N hidden units (all four gates' columns of W_hh, NEON GEMV), one flag per
//! thread as the per-step barrier; optionally two directions concurrently.
//! `ecore`: SME GEMM rate on a P core (QoS user-interactive) and on an E core (QoS background).

use kokoro_mlx::accel::{sgemm, Trans};
use std::arch::aarch64::*;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

extern "C" {
    fn pthread_cpu_number_np(cpu: *mut usize) -> i32;
    fn pthread_set_qos_class_self_np(qos: u32, rel: i32) -> i32;
}

fn cpu_now() -> usize {
    let mut c = 0usize;
    // SAFETY: writes one usize through a valid pointer.
    unsafe { pthread_cpu_number_np(&mut c) };
    c
}

fn qos(q: u32) {
    // SAFETY: plain C call on the current thread.
    let r = unsafe { pthread_set_qos_class_self_np(q, 0) };
    assert_eq!(r, 0, "qos");
    if q == 0x09 {
        extern "C" {
            fn setpriority(which: i32, who: u32, prio: i32) -> i32;
        }
        // PRIO_DARWIN_THREAD, PRIO_DARWIN_BG
        // SAFETY: plain C call on the current thread.
        let r = unsafe { setpriority(3, 0, 0x1000) };
        assert_eq!(r, 0, "darwin bg");
    }
}

fn med(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[repr(align(128))]
struct Flag(AtomicU32);

const H: usize = 256;
const G: usize = 1024;

/// `out[0..64] = h[0..k] @ w` with `w` = `[k][64]` (k % 4 == 0), one FMA chain per column.
#[inline(always)]
unsafe fn gemv64(h: *const f32, w: *const f32, k: usize, out: *mut f32) {
    let mut a = [vdupq_n_f32(0.0); 16];
    let mut kk = 0;
    while kk < k {
        let hv = vld1q_f32(h.add(kk));
        macro_rules! lane {
            ($l:literal) => {
                let row = w.add((kk + $l) * 64);
                for j in 0..16 {
                    a[j] = vfmaq_laneq_f32::<$l>(a[j], vld1q_f32(row.add(4 * j)), hv);
                }
            };
        }
        lane!(0);
        lane!(1);
        lane!(2);
        lane!(3);
        kk += 4;
    }
    for j in 0..16 {
        vst1q_f32(out.add(4 * j), a[j]);
    }
}

fn lstmsplit(n: usize, dirs: usize, steps: usize, reps: usize) -> (f64, Vec<Vec<usize>>) {
    let w: Vec<f32> = (0..H * G).map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 1e-4).collect();
    let u = H / n; // units per thread
    let flags: Vec<Vec<Flag>> = (0..dirs).map(|_| (0..n).map(|_| Flag(AtomicU32::new(0))).collect()).collect();
    let hbufs: Vec<Vec<std::cell::UnsafeCell<[f32; 2 * H]>>> =
        (0..dirs).map(|_| (0..1).map(|_| std::cell::UnsafeCell::new([0f32; 2 * H])).collect()).collect();
    struct P(*mut f32);
    unsafe impl Send for P {}
    unsafe impl Sync for P {}
    let hptrs: Vec<P> = hbufs.iter().map(|v| P(v[0].get() as *mut f32)).collect();
    let mut times = Vec::new();
    let mut cpus = vec![Vec::new(); n * dirs];
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for d in 0..dirs {
            for j in 0..n {
                let (w, flags, hptrs) = (&w, &flags, &hptrs);
                hs.push(sc.spawn(move || {
                    qos(0x21);
                    // own slice: cols gate*256 + [j u, j u + u), chunks of 64 cols, [chunk][k][64]
                    let cols: Vec<usize> = (0..4).flat_map(|g| (0..u).map(move |x| g * H + j * u + x)).collect();
                    let nch = std::env::var("NCH").ok().map(|v| v.parse::<usize>().unwrap()).unwrap_or(cols.len() / 64);
                    let mut ws = vec![0f32; nch * H * 64];
                    for c in 0..nch {
                        for k in 0..H {
                            for x in 0..64 {
                                ws[(c * H + k) * 64 + x] = w[k * G + cols[c * 64 + x]];
                            }
                        }
                    }
                    let mut acc = vec![0f32; 4 * u.max(64)];
                    let mut c = vec![0f32; u];
                    let xg = vec![0.05f32; 4 * u];
                    let hp = hptrs[d].0;
                    let fl = &flags[d];
                    let mut ts = Vec::new();
                    let mut seen = Vec::new();
                    let mut gen = 0u32;
                    for _ in 0..reps + 1 {
                        let t = Instant::now();
                        for s in 0..steps {
                            // wait for every thread's h of step `gen`
                            for f in fl.iter() {
                                while f.0.load(Ordering::Acquire) < gen {
                                    std::hint::spin_loop();
                                }
                            }
                            // SAFETY: probe; hbuf half (gen % 2) is complete and nobody writes it
                            // until every thread has published gen + 1.
                            unsafe {
                                let hin = hp.add((gen as usize % 2) * H);
                                for ch in 0..nch {
                                    gemv64(hin, ws.as_ptr().add(ch * H * 64), H, acc.as_mut_ptr().add(ch * 64));
                                }
                                let hout = std::slice::from_raw_parts_mut(hp.add(((gen as usize + 1) % 2) * H + j * u), u);
                                // gates laid out [4][u]
                                kokoro_mlx::cpu_math::neon::lstm_cell(&xg, &acc, &mut c, hout);
                            }
                            gen += 1;
                            fl[j].0.store(gen, Ordering::Release);
                            let _ = s;
                        }
                        ts.push(t.elapsed().as_secs_f64() * 1e6 / steps as f64);
                        let cc = cpu_now();
                        if !seen.contains(&cc) {
                            seen.push(cc);
                        }
                    }
                    (ts, seen)
                }));
            }
        }
        for (i, h) in hs.into_iter().enumerate() {
            let (ts, seen) = h.join().unwrap();
            if i == 0 {
                times = ts[1..].to_vec();
            }
            cpus[i] = seen;
        }
    });
    (med(times), cpus)
}

fn sme_rate(m: usize, k: usize, n: usize, reps: usize) -> (f64, usize) {
    use kokoro_mlx::sme;
    let x: Vec<f32> = (0..m * k).map(|i| (i % 17) as f32 * 0.01).collect();
    let w: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 * 0.001).collect();
    let pw = sme::PackedB::new(&w, k, n, None);
    let mut c = vec![0f32; m * n];
    let mut s = Vec::new();
    let mut ts = Vec::new();
    for _ in 0..reps {
        let t = Instant::now();
        sme::gemm(&x, m, k, &pw, &mut c, &mut s);
        ts.push(t.elapsed().as_secs_f64());
    }
    (2.0 * (m * k * n) as f64 / med(ts) / 1e9, cpu_now())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args.first().cloned().unwrap_or_else(|| "lstmsplit".into());
    if what == "lstmsplit" {
        for &(n, dirs) in &[(1usize, 1usize), (2, 1), (4, 1), (8, 1), (1, 2), (2, 2), (4, 2)] {
            let (t, cpus) = lstmsplit(n, dirs, 500, 9);
            println!("threads/dir {n} dirs {dirs}: {t:.2} us/step  cpus {cpus:?}");
        }
        // reference: Accelerate GEMV + cell on one thread
        let w: Vec<f32> = (0..H * G).map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 1e-4).collect();
        let mut h = vec![0.01f32; H];
        let mut g = vec![0f32; G];
        let mut c = vec![0f32; H];
        let xg = vec![0.05f32; G];
        let mut ts = Vec::new();
        for _ in 0..9 {
            let t = Instant::now();
            for _ in 0..500 {
                sgemm(Trans::No, Trans::No, 1, G, H, 1.0, &h, H, &w, G, 0.0, &mut g, G);
                kokoro_mlx::cpu_math::neon::lstm_cell(&xg, &g, &mut c, &mut h);
            }
            ts.push(t.elapsed().as_secs_f64() * 1e6 / 500.0);
        }
        println!("accelerate gemv + cell: {:.2} us/step", med(ts));
    }
    if what == "smemt" {
        // aggregate SME throughput with N threads each running its own GEMM loop
        use kokoro_mlx::sme;
        let (m, k, n) = (512usize, 768usize, 2304usize);
        let w: Vec<f32> = (0..k * n).map(|i| (i % 13) as f32 * 0.001).collect();
        let pw = sme::PackedB::new(&w, k, n, None);
        let x: Vec<f32> = (0..m * k).map(|i| (i % 17) as f32 * 0.01).collect();
        let mut pa = Vec::new();
        sme::pack_a(&x, k, m, k, &mut pa);
        for nt in [1usize, 2, 3, 4, 6, 8] {
            let res: Vec<(f64, Vec<usize>)> = std::thread::scope(|sc| {
                let hs: Vec<_> = (0..nt)
                    .map(|_| {
                        let (pw, pa) = (&pw, &pa);
                        sc.spawn(move || {
                            qos(0x21);
                            let mut c = vec![0f32; m * n];
                            let mut seen = Vec::new();
                            let t = Instant::now();
                            let mut flops = 0f64;
                            while t.elapsed().as_millis() < 400 {
                                // SAFETY: exclusive output.
                                unsafe { sme::gemm_cols(pa, m, pw, 0..pw.panels(), sme::OutPtr::new(&mut c), n, false) };
                                flops += 2.0 * (m * k * n) as f64;
                                let cc = cpu_now();
                                if !seen.contains(&cc) {
                                    seen.push(cc);
                                }
                            }
                            (flops / t.elapsed().as_secs_f64() / 1e9, seen)
                        })
                    })
                    .collect();
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            let tot: f64 = res.iter().map(|r| r.0).sum();
            println!("{nt} threads: total {tot:.0} GFLOP/s | {:?}", res.iter().map(|r| (r.0.round(), r.1.clone())).collect::<Vec<_>>());
        }
    }
    if what == "teamgemm" {
        for &(m, k, n) in &[(510usize, 768usize, 2304usize), (510, 768, 768), (510, 2048, 768), (1000, 768, 2304), (100, 768, 2304), (13, 768, 2304)] {
            let mut line = format!("{m}x{k}x{n}:");
            for team in [2usize, 4, 6, 8] {
                let r = kokoro_mlx::text_cpu::team_gemm_bench(m, k, n, team, 24, 7);
                line.push_str(&format!(" team{team} {r:.0}"));
            }
            println!("{line} GFLOP/s");
        }
    }
    if what == "smegemv" {
        // SME GEMV steps (1 row, 1 MB W), alone and next to NEON threads streaming their own
        // 256 KB slices.
        use kokoro_mlx::cpu_math::neon;
        use kokoro_mlx::sme;
        for neon_threads in [0usize, 1, 3, 7] {
            for sme_threads in [1usize, 2] {
                let stop = std::sync::atomic::AtomicBool::new(false);
                let res: Vec<(String, f64, Vec<usize>)> = std::thread::scope(|sc| {
                    let mut hs = Vec::new();
                    for _ in 0..sme_threads {
                        let stop = &stop;
                        hs.push(sc.spawn(move || {
                            qos(0x21);
                            let w: Vec<f32> = (0..H * G).map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 1e-4).collect();
                            let mut h = vec![0.01f32; H];
                            let mut g = vec![0f32; G];
                            let mut c = vec![0f32; H];
                            let xg = vec![0.05f32; G];
                            let mut ts = Vec::new();
                            let mut seen = Vec::new();
                            for _ in 0..15 {
                                let t = Instant::now();
                                for _ in 0..500 {
                                    // SAFETY: sizes as documented.
                                    unsafe { sme::gemv_tail(h.as_ptr(), w.as_ptr(), G, H, 16, g.as_mut_ptr()) };
                                    neon::lstm_cell(&xg, &g, &mut c, &mut h);
                                }
                                ts.push(t.elapsed().as_secs_f64() * 1e6 / 500.0);
                                let cc = cpu_now();
                                if !seen.contains(&cc) {
                                    seen.push(cc);
                                }
                            }
                            stop.store(true, Ordering::Relaxed);
                            ("sme".to_string(), med(ts), seen)
                        }));
                    }
                    for _ in 0..neon_threads {
                        let stop = &stop;
                        hs.push(sc.spawn(move || {
                            qos(0x21);
                            let w: Vec<f32> = (0..H * G / 4).map(|i| ((i * 7919 % 1009) as f32 - 504.0) * 1e-4).collect();
                            let h = vec![0.01f32; H];
                            let mut acc = vec![0f32; 64];
                            let mut n = 0usize;
                            let t = Instant::now();
                            let mut seen = Vec::new();
                            while !stop.load(Ordering::Relaxed) {
                                for gq in 0..4 {
                                    // SAFETY: sizes as documented.
                                    unsafe { neon::gemm_rows_x64(h.as_ptr(), H, 1, w.as_ptr().add(gq * H * 64), H, acc.as_mut_ptr()) };
                                }
                                n += 1;
                                if n % 1000 == 0 {
                                    let cc = cpu_now();
                                    if !seen.contains(&cc) {
                                        seen.push(cc);
                                    }
                                }
                            }
                            ("neon256k".to_string(), t.elapsed().as_secs_f64() * 1e6 / n as f64, seen)
                        }));
                    }
                    hs.into_iter().map(|h| h.join().unwrap()).collect()
                });
                println!("sme {sme_threads} + neon {neon_threads}: {:?}", res.iter().map(|r| format!("{} {:.2}us {:?}", r.0, r.1, r.2)).collect::<Vec<_>>());
            }
        }
    }
    if what == "spawn" {
        for gap in [0u64, 2000] {
            for team in [1usize, 2, 4, 8] {
                let mut ts = Vec::new();
                for _ in 0..200 {
                    if gap > 0 {
                        let t = Instant::now();
                        while t.elapsed().as_micros() < gap as u128 {
                            std::thread::yield_now();
                        }
                    }
                    let t = Instant::now();
                    kokoro_mlx::cpu_team::run(team, |m| {
                        m.barrier();
                    });
                    ts.push(t.elapsed().as_secs_f64() * 1e6);
                }
                println!("cpu_team::run({team}) with one barrier, {gap} us after the last: median {:.1} us", med(ts));
            }
        }
        let mut ts = Vec::new();
        for _ in 0..200 {
            let t = Instant::now();
            std::thread::scope(|sc| {
                sc.spawn(|| 1).join().unwrap();
            });
            ts.push(t.elapsed().as_secs_f64() * 1e6);
        }
        println!("scoped spawn + join: median {:.1} us", med(ts));
    }
    if what == "smecall" {
        use kokoro_mlx::sme;
        qos(0x21);
        for &(k, ldb) in &[(4usize, 64usize), (256, 64), (256, 1024)] {
            let a = vec![0.01f32; k * 16];
            let b = vec![0.02f32; k * ldb];
            let mut c = vec![0f32; 16 * 64];
            let mut ts = Vec::new();
            for _ in 0..9 {
                let t = Instant::now();
                for _ in 0..10000 {
                    // SAFETY: sizes as documented.
                    unsafe { sme::kernel(a.as_ptr(), k * 16, b.as_ptr(), ldb, k, c.as_mut_ptr(), 64, 16 * 64, 1, 8, 64, std::ptr::null(), sme::Store::Rows) };
                }
                ts.push(t.elapsed().as_secs_f64() * 1e9 / 10000.0);
            }
            println!("kernel 1 block k={k} ldb={ldb}: {:.0} ns/call ({:.0} GB/s of B)", med(ts.clone()), (k * 256) as f64 / med(ts));
        }
    }
    if what == "ecore" {
        for &(m, k, n) in &[(512usize, 768usize, 2304usize), (128, 768, 2304), (16, 768, 2304)] {
            let p = std::thread::spawn(move || {
                qos(0x21);
                sme_rate(m, k, n, 15)
            })
            .join()
            .unwrap();
            let e = std::thread::spawn(move || {
                qos(0x09);
                let mut s = 0usize;
                let t = Instant::now();
                while t.elapsed().as_millis() < 20 { s += 1; }
                let _ = s;
                sme_rate(m, k, n, 15)
            })
            .join()
            .unwrap();
            println!("{m}x{k}x{n}: P {:.0} GFLOP/s (cpu {}) | E {:.0} GFLOP/s (cpu {})", p.0, p.1, e.0, e.1);
        }
    }
    if what == "expand" {
        // forward vs the host-side expansion and MLX output creation, per fixture.
        use kokoro_mlx::text_cpu::CpuTextSide;
        use kokoro_mlx::weights::{fixtures_dir, Weights};
        let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
        let cpu = CpuTextSide::new(&w).unwrap();
        let mut paths: Vec<_> = std::fs::read_dir(fixtures_dir().join("text_side")).unwrap().map(|e| e.unwrap().path()).collect();
        paths.sort();
        for p in paths {
            let f = mlx_rs::Array::load_safetensors(&p).unwrap();
            let ids = f["input_ids"].as_slice::<i32>().to_vec();
            let ref_s = f["ref_s"].as_slice::<f32>().to_vec();
            let o = cpu.forward(&ids, &ref_s, 1.0).unwrap();
            let (mut tf, mut te, mut to) = (Vec::new(), Vec::new(), Vec::new());
            let mut frames = 0;
            for _ in 0..7 {
                let t = Instant::now();
                let o2 = cpu.forward(&ids, &ref_s, 1.0).unwrap();
                tf.push(t.elapsed().as_secs_f64() * 1e3);
                let t = Instant::now();
                let (a, b, nf) = o2.expand_host(&o2.pred_dur);
                te.push(t.elapsed().as_secs_f64() * 1e3);
                frames = nf;
                drop((a, b));
                let t = Instant::now();
                let r = o.to_output();
                mlx_rs::transforms::eval([&r.en, &r.asr]).unwrap();
                to.push(t.elapsed().as_secs_f64() * 1e3);
            }
            println!("{:?} T={} F={frames}: forward {:.2} ms, expand_host {:.3} ms, to_output+eval {:.3} ms", p.file_name().unwrap(), ids.len(), med(tf), med(te), med(to));
        }
    }
    if what == "barrier" {
        // Cost of one team barrier / sync / 1-task par_for, by team size.
        for n in [2usize, 4, 6, 8] {
            let mut r = Vec::new();
            for kind in 0..3 {
                let mut ts = Vec::new();
                for _ in 0..7 {
                    let t = Instant::now();
                    kokoro_mlx::cpu_team::run(n, |m| {
                        for _ in 0..2000 {
                            match kind {
                                0 => m.barrier(),
                                1 => m.sync(),
                                _ => m.par_for(1, false, |_| {}),
                            }
                        }
                    });
                    ts.push(t.elapsed().as_secs_f64() * 1e6 / 2000.0);
                }
                r.push(med(ts));
            }
            println!("team {n}: barrier {:.2} us, sync {:.2} us, par_for(1) {:.2} us", r[0], r[1], r[2]);
        }
    }
}
