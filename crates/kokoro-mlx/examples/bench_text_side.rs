//! Text-side throughput benchmark (ALBERT -> durations -> en/asr).
//!
//! `heavy cargo run --release -p kokoro-mlx --example bench_text_side -- [modes...] [--reps N]`
//!
//! Modes (default `mlx`):
//!   `mlx`        TextSide::forward, one utterance at a time (GPU; NO_LSTM_METAL=1 for per-step LSTMs)
//!   `mlx-cpu`    the same MLX graph on MLX's CPU device
//!   `mlxb<B>`    TextSide::forward_batch, length-sorted padded batches of B (GPU)
//!   `cpu-host`   CpuTextSide::forward, host outputs only
//!   `cpu`        CpuTextSide::forward + to_output() (MLX en/asr arrays built and evaluated)
//!   `cpub<B>`    CpuTextSide::forward_batch, length-sorted packed batches of B (+ to_output)
//!   `cpuw<W>b<B>` W worker threads pulling packed batches of B; main thread does to_output
//! Env knobs for the CPU path: NO_TE_THREAD, NO_DIR_THREADS, SLOW_CELL, BLAS_SINGLE.
//! For each mode it reports
//!   * per-utterance time at the fixture lengths (median of reps, every output forced),
//!   * a short sentence (~30 tokens),
//!   * the 256-chunk real corpus (`bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl`,
//!     voice af_heart, speed 1), total wall time, and whether every chunk's durations equal
//!     upstream's exactly.

use kokoro_mlx::duration::{TextSide, TextSideOutput};
use kokoro_mlx::text_cpu::{CpuItem, CpuTextSide};
use kokoro_mlx::weights::{fixtures_dir, load_voice, Weights};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::Array;
use std::time::Instant;

struct Chunk {
    ids: Vec<i32>,
    ref_s: Array, // [1, 256]
    ref_v: Vec<f32>,
    want_dur: Vec<i32>,
}

fn corpus(voice: &Array) -> Vec<Chunk> {
    let path = fixtures_dir().join("../bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut out = Vec::new();
    for line in text.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        for c in v["chunks"].as_array().unwrap() {
            let ps = c["phonemes"].as_str().unwrap();
            let mut ids = vec![0];
            ids.extend(kokoro_frontend::tokens(ps));
            ids.push(0);
            let n = ps.chars().count() as i32;
            let ref_s = voice.index(n - 1); // [1, 256]
            ref_s.eval().unwrap();
            let ref_v = ref_s.as_slice::<f32>().to_vec();
            let want_dur = c["pred_dur"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
            out.push(Chunk { ids, ref_s, ref_v, want_dur });
        }
    }
    out
}

/// Length-sorted packed batches of `b` (outputs returned in input order, en/asr built + evaluated).
fn cpu_batched(cpu: &CpuTextSide, cs: &[&Chunk], b: usize) -> Vec<Vec<i32>> {
    let mut order: Vec<usize> = (0..cs.len()).collect();
    order.sort_by_key(|&i| cs[i].ids.len());
    let mut out = vec![Vec::new(); cs.len()];
    for grp in order.chunks(b) {
        let items: Vec<CpuItem> = grp.iter().map(|&i| CpuItem { ids: &cs[i].ids, ref_s: &cs[i].ref_v, speed: 1.0 }).collect();
        for (&i, o) in grp.iter().zip(cpu.forward_batch(&items).unwrap()) {
            let r = o.to_output();
            force(&r);
            out[i] = r.pred_dur;
        }
    }
    out
}

fn cpu_workers(cpu: &CpuTextSide, cs: &[&Chunk], w: usize, b: usize) -> Vec<Vec<i32>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut order: Vec<usize> = (0..cs.len()).collect();
    // Longest first so the tail of the run is short batches.
    order.sort_by_key(|&i| std::cmp::Reverse(cs[i].ids.len()));
    let groups: Vec<&[usize]> = order.chunks(b).collect();
    let host: Vec<(&[i32], &[f32])> = cs.iter().map(|c| (&c.ids[..], &c.ref_v[..])).collect();
    let host = &host;
    let next = AtomicUsize::new(0);
    let (tx, rx) = std::sync::mpsc::channel::<(usize, kokoro_mlx::text_cpu::CpuTextOut)>();
    let mut out = vec![Vec::new(); cs.len()];
    std::thread::scope(|sc| {
        for _ in 0..w {
            let tx = tx.clone();
            let (next, groups) = (&next, &groups);
            sc.spawn(move || loop {
                let g = next.fetch_add(1, Ordering::Relaxed);
                if g >= groups.len() {
                    break;
                }
                let items: Vec<CpuItem> =
                    groups[g].iter().map(|&i| CpuItem { ids: host[i].0, ref_s: host[i].1, speed: 1.0 }).collect();
                for (&i, o) in groups[g].iter().zip(cpu.forward_batch(&items).unwrap()) {
                    tx.send((i, o)).unwrap();
                }
            });
        }
        drop(tx);
        for (i, o) in rx {
            let r = o.to_output();
            force(&r);
            out[i] = r.pred_dur;
        }
    });
    out
}

fn force(o: &TextSideOutput) {
    mlx_rs::transforms::eval([&o.en, &o.asr]).unwrap();
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// One way of running a list of utterances (returns outputs, already evaluated).
type Runner<'a> = Box<dyn Fn(&[&Chunk]) -> Vec<Vec<i32>> + 'a>;

fn report(name: &str, run: &Runner, chunks: &[Chunk], reps: usize) {
    println!("== mode {name}");
    // Per-length latency: pick corpus chunks near target lengths (single utterance each).
    for &target in &[12usize, 30, 60, 100, 200, 300, 512] {
        let c = chunks.iter().min_by_key(|c| (c.ids.len() as i64 - target as i64).abs()).unwrap();
        run(&[c]); // warm
        let ts: Vec<f64> = (0..reps)
            .map(|_| {
                let t = Instant::now();
                run(&[c]);
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        println!("  T={:>4}: median {:>7.2} ms  (min {:.2})", c.ids.len(), median(ts.clone()), ts.iter().cloned().fold(f64::MAX, f64::min));
    }
    // Whole corpus.
    let refs: Vec<&Chunk> = chunks.iter().collect();
    let mut totals = Vec::new();
    let mut outs = Vec::new();
    for _ in 0..3 {
        let t = Instant::now();
        outs = run(&refs);
        totals.push(t.elapsed().as_secs_f64());
    }
    let bad: Vec<usize> = (0..chunks.len()).filter(|&i| outs[i] != chunks[i].want_dur).collect();
    println!(
        "  corpus {} chunks / {} tokens: {:.3} s (runs {:?}) | durations exact on {}/{}{}",
        chunks.len(),
        chunks.iter().map(|c| c.ids.len()).sum::<usize>(),
        median(totals.clone()),
        totals.iter().map(|t| format!("{t:.3}")).collect::<Vec<_>>(),
        chunks.len() - bad.len(),
        chunks.len(),
        if bad.is_empty() { String::new() } else { format!(" MISMATCH chunks {bad:?}") }
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut reps = 15;
    let mut modes: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--reps" {
            reps = args[i + 1].parse().unwrap();
            i += 2;
        } else {
            modes.push(args[i].clone());
            i += 1;
        }
    }
    if modes.is_empty() {
        modes = vec!["mlx".into()];
    }
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    let model = TextSide::new(&w).unwrap();
    let voice = load_voice(fixtures_dir().join("voices/af_heart.safetensors")).unwrap();
    let chunks = corpus(&voice);
    let mut cpu = CpuTextSide::new(&w).unwrap();
    if std::env::var_os("NO_TE_THREAD").is_some() {
        cpu.opts.text_encoder_thread = false;
    }
    if std::env::var_os("NO_DIR_THREADS").is_some() {
        cpu.opts.lstm_dir_threads = false;
    }
    if std::env::var_os("NO_LSTM_METAL").is_some() {
        kokoro_mlx::nn::LSTM_METAL.store(false, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::var_os("SLOW_CELL").is_some() {
        cpu.opts.fast_cell = false;
    }
    if std::env::var_os("BLAS_SINGLE").is_some() {
        kokoro_mlx::accel::set_blas_multithreaded(false);
    }
    println!("cpu opts {:?}", cpu.opts);
    let cpu = &cpu;
    println!("loaded {} corpus chunks", chunks.len());

    for m in &modes {
        let run: Runner = match m.as_str() {
            "mlx" => Box::new(|cs: &[&Chunk]| {
                cs.iter()
                    .map(|c| {
                        let o = model.forward(&c.ids, &c.ref_s, 1.0).unwrap();
                        force(&o);
                        o.pred_dur
                    })
                    .collect()
            }),
            // The MLX implementation on MLX's CPU device (option d).
            // (custom Metal kernels are GPU-only, so the per-step LSTM graph is used here)
            "mlx-cpu" => Box::new(|cs: &[&Chunk]| {
                kokoro_mlx::nn::LSTM_METAL.store(false, std::sync::atomic::Ordering::Relaxed);
                let st = mlx_rs::Stream::cpu();
                cs.iter()
                    .map(|c| {
                        mlx_rs::with_stream(&st, || {
                            let o = model.forward(&c.ids, &c.ref_s, 1.0).unwrap();
                            force(&o);
                            o.pred_dur
                        })
                    })
                    .collect()
            }),
            // CPU text side, one utterance at a time, including building the MLX en/asr arrays.
            "cpu" => Box::new(|cs: &[&Chunk]| {
                cs.iter()
                    .map(|c| {
                        let o = cpu.forward(&c.ids, &c.ref_v, 1.0).unwrap().to_output();
                        force(&o);
                        o.pred_dur
                    })
                    .collect()
            }),
            // CPU text side only (host outputs, no MLX arrays).
            "cpu-host" => Box::new(|cs: &[&Chunk]| cs.iter().map(|c| cpu.forward(&c.ids, &c.ref_v, 1.0).unwrap().pred_dur).collect()),
            m if m.starts_with("mlxb") => {
                // mlxb<B>: length-sorted padded MLX batches of B (TextSide::forward_batch).
                let b: usize = m[4..].parse().unwrap();
                let model = &model;
                Box::new(move |cs: &[&Chunk]| {
                    let mut order: Vec<usize> = (0..cs.len()).collect();
                    order.sort_by_key(|&i| cs[i].ids.len());
                    let mut out = vec![Vec::new(); cs.len()];
                    for grp in order.chunks(b) {
                        let items: Vec<(&[i32], &Array)> = grp.iter().map(|&i| (&cs[i].ids[..], &cs[i].ref_s)).collect();
                        let outs = model.forward_batch(&items, 1.0).unwrap();
                        let all: Vec<&Array> = outs.iter().flat_map(|o| [&o.en, &o.asr]).collect();
                        mlx_rs::transforms::eval(all).unwrap();
                        for (&i, o) in grp.iter().zip(outs) {
                            out[i] = o.pred_dur;
                        }
                    }
                    out
                })
            }
            m if m.starts_with("cpuw") => {
                // cpuw<W>b<B>: W worker threads pulling length-sorted packed batches of B;
                // the calling (MLX) thread converts outputs to en/asr arrays and evaluates them.
                let (w, b) = m[4..].split_once('b').unwrap();
                let (w, b): (usize, usize) = (w.parse().unwrap(), b.parse().unwrap());
                Box::new(move |cs: &[&Chunk]| cpu_workers(&cpu, cs, w, b))
            }
            m if m.starts_with("cpub") => {
                // Packed batches of B length-sorted utterances: cpubB
                let b: usize = m[4..].parse().unwrap();
                Box::new(move |cs: &[&Chunk]| cpu_batched(&cpu, cs, b))
            }
            other => panic!("unknown mode {other}"),
        };
        report(m, &run, &chunks, reps);
    }
}
