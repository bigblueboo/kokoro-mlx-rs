//! Acoustic-side throughput benchmark (F0/N predictor + decoder + iSTFTNet generator).
//!
//! For every configuration it reports:
//!   * per fixture case: median wall time (evaluation forced) and RTF;
//!   * "corpus": a run over utterances whose lengths follow the Alice ch1-3 corpus
//!     (`bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl`, every `--stride`-th chunk by
//!     length), inputs sliced from the fixture tensors; total wall / total audio = RTF;
//!   * accuracy vs the default f32 direct path on the fixtures (relative L2 of the audio).
//!
//! Run: `heavy cargo run --release -p kokoro-mlx --example bench_acoustic -- [--configs a,b] [--reps N] [--stride K]`
//! Configs: `direct` (reference f32 path), `fft64` (fused FFT-conv generator, n = 64), ...,
//! `hybrid` (= `fft64+hyb`: `Decoder::forward_hybrid`, stage 1's noise branch on a CPU team).
//! `--cpu-lstm`: the F0/N shared BiLSTM is precomputed on the CPU (untimed), as in the CLI.

use anyhow::{bail, Context, Result};
use kokoro_mlx::decoder::{Decoder, Hybrid, Noise};
use kokoro_mlx::f0n::F0NPredictor;
use kokoro_mlx::istftnet::Trace;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::{ops, Array};
use std::collections::HashMap;
use std::time::Instant;

struct Case {
    name: String,
    en: Array,
    asr: Array,
    s_pred: Array,
    s_dec: Array,
    secs: f64,
    /// the F0/N shared BiLSTM output computed on the CPU (`--cpu-lstm`, the CLI's path)
    shared: Option<Array>,
}

static CPU_LSTM: std::sync::OnceLock<Option<kokoro_mlx::text_cpu::CpuTextSide>> = std::sync::OnceLock::new();

/// With `--cpu-lstm`: the shared BiLSTM output for `en` `[1, 640, F]`, computed once on the CPU
/// (outside the timed region, as in the CLI where a text worker computes it).
fn cpu_shared(en: &Array) -> Result<Option<Array>> {
    let Some(Some(cpu)) = CPU_LSTM.get() else { return Ok(None) };
    let e = en.transpose_axes(&[0, 2, 1])?.contiguous()?;
    e.eval()?;
    let f = e.shape()[1];
    let a = Array::from_slice(&cpu.f0n_lstm_frames(e.as_slice::<f32>()), &[1, f, 512]);
    a.eval()?;
    Ok(Some(a))
}

fn load_cases() -> Result<Vec<Case>> {
    let dir = fixtures_dir().join("acoustic_side");
    let mut v = vec![];
    let mut paths: Vec<_> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false)).collect();
    paths.sort();
    for p in paths {
        let fx: HashMap<String, Array> = Array::load_safetensors(&p)?;
        let frames = fx["asr"].shape()[2];
        let c = Case {
            name: p.file_stem().unwrap().to_string_lossy().to_string(),
            en: fx["en"].clone(),
            asr: fx["asr"].clone(),
            s_pred: fx["s_pred"].clone(),
            s_dec: fx["s_dec"].clone(),
            secs: frames as f64 * 600.0 / 24000.0,
            shared: cpu_shared(&fx["en"])?,
        };
        for a in [&c.en, &c.asr, &c.s_pred, &c.s_dec] {
            a.eval()?;
        }
        v.push(c);
    }
    Ok(v)
}

/// Utterance lengths (frames) from the corpus jsonl: every `stride`-th chunk sorted by length.
fn corpus_frames(stride: usize) -> Result<Vec<i32>> {
    // `KOKORO_BENCH_UNIFORM=F`: same total audio as the corpus sample, but every utterance F
    // frames long (bounds what removing per-utterance fixed costs, e.g. by batching, could gain)
    if let Some(f) = std::env::var("KOKORO_BENCH_UNIFORM").ok().and_then(|v| v.parse::<i32>().ok()) {
        let total: i32 = corpus_frames_real(stride)?.iter().sum();
        return Ok(vec![f; ((total + f / 2) / f).max(1) as usize]);
    }
    corpus_frames_real(stride)
}

fn corpus_frames_real(stride: usize) -> Result<Vec<i32>> {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl");
    let text = std::fs::read_to_string(&p).with_context(|| p.display().to_string())?;
    let mut frames = vec![];
    for line in text.lines() {
        let j: serde_json::Value = serde_json::from_str(line)?;
        for c in j["chunks"].as_array().context("chunks")? {
            let samples = c["samples"].as_i64().context("samples")?;
            frames.push((samples / 600) as i32);
        }
    }
    frames.sort();
    Ok(frames.into_iter().skip(stride / 2).step_by(stride).collect())
}

/// Inputs for an utterance of `f` frames, cut (and if needed tiled) from the longest fixture.
fn synth_case(src: &Case, f: i32) -> Result<Case> {
    let fl = src.asr.shape()[2];
    let tile = |a: &Array| -> Result<Array> {
        let reps = (f + fl - 1) / fl;
        let t = if reps > 1 { ops::concatenate(&vec![a.clone(); reps as usize], 2)? } else { a.clone() };
        let t = t.index((.., .., 0..f));
        t.eval()?;
        Ok(t)
    };
    let en = tile(&src.en)?;
    let shared = cpu_shared(&en)?;
    Ok(Case { name: format!("f{f}"), en, asr: tile(&src.asr)?, s_pred: src.s_pred.clone(), s_dec: src.s_dec.clone(), secs: f as f64 * 0.025, shared })
}

struct Engine {
    f0n: F0NPredictor,
    dec: Decoder,
    /// `+hyb[N]`: the hybrid decoder (round 4c) with an N-worker CPU team (default 8)
    hyb: Option<Hybrid>,
}

impl Engine {
    fn run(&self, c: &Case, noise: &Noise) -> Result<Array> {
        let (f0, n) = match &c.shared {
            Some(sh) => self.f0n.forward_shared(sh, &c.s_pred)?,
            None => self.f0n.forward(&c.en, &c.s_pred)?,
        };
        let a = match &self.hyb {
            Some(h) if h.wants(c.asr.shape()[2] as usize) => self.dec.forward_hybrid(&c.asr, &f0, &n, &c.s_dec, noise, h)?,
            _ => self.dec.forward(&c.asr, &f0, &n, &c.s_dec, noise)?,
        };
        a.eval()?;
        Ok(a)
    }
}

/// `cfg` = base config, then `+`-separated modifiers: `+bank` (all AdaIN style projections in one
/// matmul, `StyleBank`), `+fftk3` (the k = 3 resblocks on FFT convolutions, as in round 2; the
/// default is Winograd F(4, 3)), `+w0` / `+w1` (Winograd at that stage only), `+c<N>` (stage 0
/// FFT convs in the compact complex layout up to N tiles), `+ss` (the generator's source branch on
/// a second GPU stream), `+hyb[N]` (the hybrid decoder with an N-worker CPU team, default 8;
/// `hybrid` = `fft64+hyb`).
fn build(w: &Weights, cfg_full: &str) -> Result<Engine> {
    let cfg_full = if cfg_full == "hybrid" { "fft64+hyb" } else { cfg_full };
    let mut parts = cfg_full.split('+');
    let cfg = parts.next().unwrap_or("");
    let mods: Vec<&str> = parts.collect();
    let mut e = build_base(w, cfg, &mods)?;
    if cfg != "direct" {
        let bank = mods.contains(&"bank");
        e.f0n.set_style_bank(bank)?;
        e.dec.set_style_bank(bank)?;
        e.dec.generator.set_side_stream(mods.contains(&"ss"));
    }
    for m in &mods {
        if let Some(v) = m.strip_prefix("hyb") {
            let workers = if v.is_empty() { 8 } else { v.parse()? };
            let cpu = std::sync::Arc::new(kokoro_mlx::cpu_vocoder::CpuAcoustic::new(w, workers)?);
            e.hyb = Some(Hybrid::stage1(cpu, workers));
            continue;
        }
        if let Some(v) = m.strip_prefix('c') {
            e.dec.generator.set_compact_stage0(v.parse()?)?;
            continue;
        }
        if !["bank", "w0", "w1", "w01", "fftk3", "ss"].contains(m) {
            bail!("unknown modifier {m}");
        }
    }
    Ok(e)
}

fn build_base(w: &Weights, cfg: &str, mods: &[&str]) -> Result<Engine> {
    let mut f0n = F0NPredictor::new_reference(w)?;
    if cfg != "direct" && !cfg.contains("noadain") {
        f0n.set_fast(true)?;
    }
    let mut dec = Decoder::new_reference(w)?;
    match cfg {
        "direct" => {}
        c if c.starts_with("fft") => {
            // fft64 = f32, fft64h = f16, fft64b = bf16 frequency domain; "x" (e.g. fft64x,
            // fft64xh) = the same tile length everywhere (no 128-point tiles for the last stage's
            // k = 11 resblocks)
            let body = c[3..].trim_end_matches("noadain");
            let (body, dt) = match body.chars().last() {
                Some('h') => (&body[..body.len() - 1], mlx_rs::Dtype::Float16),
                Some('b') => (&body[..body.len() - 1], mlx_rs::Dtype::Bfloat16),
                _ => (body, mlx_rs::Dtype::Float32),
            };
            let (num, same) = match body.strip_suffix('x') {
                Some(b) => (b, true),
                None => (body, false),
            };
            let n: i32 = num.parse().context("fftN")?;
            // default: Winograd for both stages' k = 3 resblocks; `+fftk3` = FFT there (round 2),
            // `+w0` / `+w1` = Winograd at one stage only
            let (w0, w1) = (mods.contains(&"w0"), mods.contains(&"w1"));
            let wino = if mods.contains(&"fftk3") { [false; 2] } else if w0 || w1 { [w0, w1] } else { [true; 2] };
            dec.generator.enable_fast(n, if same || n != 64 { n } else { 128 }, dt, wino)?;
            if !c.contains("noadain") {
                dec.adain = Some(kokoro_mlx::adain::AdainKernels::new()?);
            }
        }
        _ => bail!("unknown config {cfg}"),
    }
    Ok(Engine { f0n, dec, hyb: None })
}

/// Per-stage times (evaluation forced at each stage boundary), median of 7.
fn profile(e: &Engine, c: &Case, noise: &Noise, cfg: &str) -> Result<()> {
    let run = |tr: &mut Trace| -> Result<()> {
        tr.start();
        let (f0, n) = match &c.shared {
            Some(sh) => e.f0n.forward_shared_traced(sh, &c.s_pred, tr)?,
            None => e.f0n.forward_traced(&c.en, &c.s_pred, tr)?,
        };
        e.dec.forward_traced(&c.asr, &f0, &n, &c.s_dec, noise, tr)?.eval()?;
        Ok(())
    };
    for _ in 0..2 {
        run(&mut Trace::off())?;
    }
    let mut per: Vec<(String, Vec<f64>)> = vec![];
    for _ in 0..7 {
        let mut tr = Trace::timing();
        run(&mut tr)?;
        for (i, (k, dt)) in tr.timings.iter().enumerate() {
            if per.len() <= i {
                per.push((k.clone(), vec![]));
            }
            per[i].1.push(*dt);
        }
    }
    println!("== profile {cfg}: {} ({:.2} s) ==", c.name, c.secs);
    let mut sum = 0.0;
    for (k, v) in per.iter_mut() {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sum += v[3];
        println!("  {k:20} {:8.2} ms", v[3] * 1e3);
    }
    println!("  {:20} {:8.2} ms", "sum", sum * 1e3);
    Ok(())
}

fn rel_l2(a: &Array, b: &Array) -> Result<f64> {
    let a = a.as_slice::<f32>();
    let b = b.as_slice::<f32>();
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((*x - *y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    Ok((num / den).sqrt())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let configs: Vec<String> = arg("--configs").unwrap_or_else(|| "direct,fft64".into()).split(',').map(String::from).collect();
    let reps: usize = arg("--reps").map(|s| s.parse().unwrap()).unwrap_or(5);
    let stride: usize = arg("--stride").map(|s| s.parse().unwrap()).unwrap_or(8);
    let only_corpus = args.iter().any(|a| a == "--corpus-only");
    let threads: Vec<usize> = arg("--threads").map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or_default();

    let w0 = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    CPU_LSTM.get_or_init(|| if args.iter().any(|a| a == "--cpu-lstm") { Some(kokoro_mlx::text_cpu::CpuTextSide::new(&w0).unwrap()) } else { None });
    drop(w0);
    if let Some(mbs) = arg("--memory-limit-mb") {
        let prev = mlx_rs::memory::set_memory_limit(mbs.parse::<usize>()? << 20)?;
        println!("MLX memory limit set to {mbs} MB (default was {} MB)", prev >> 20);
    }
    if let Some(mbs) = arg("--cache-limit-mb") {
        let prev = mlx_rs::memory::set_cache_limit(mbs.parse::<usize>()? << 20)?;
        println!("MLX cache limit set to {mbs} MB (default was {} MB)", prev >> 20);
    }
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let cases = load_cases()?;
    let longest = cases.iter().max_by_key(|c| c.asr.shape()[2]).unwrap();
    let corpus: Vec<Case> = corpus_frames(stride)?.into_iter().map(|f| synth_case(longest, f)).collect::<Result<_>>()?;
    let corpus_secs: f64 = corpus.iter().map(|c| c.secs).sum();
    println!("corpus sample: {} utterances, {:.1} s audio (stride {stride})", corpus.len(), corpus_secs);

    let noise = Noise::Seeded(0);
    if args.iter().any(|a| a == "--hostprof") {
        // host-side cost: building the lazy graph vs evaluating it
        let e = build(&w, &configs[0])?;
        for c in &cases {
            let mut tb = vec![];
            let mut te = vec![];
            for _ in 0..9 {
                let t0 = Instant::now();
                let (f0, n) = match &c.shared {
                    Some(sh) => e.f0n.forward_shared(sh, &c.s_pred)?,
                    None => e.f0n.forward(&c.en, &c.s_pred)?,
                };
                let a = e.dec.forward(&c.asr, &f0, &n, &c.s_dec, &noise)?;
                let t1 = Instant::now();
                a.eval()?;
                tb.push((t1 - t0).as_secs_f64() * 1e3);
                te.push(t1.elapsed().as_secs_f64() * 1e3);
            }
            tb.sort_by(|a, b| a.partial_cmp(b).unwrap());
            te.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!("{:16} build {:6.2} ms  eval {:6.2} ms", c.name, tb[4], te[4]);
        }
        return Ok(());
    }
    if let Some(name) = arg("--loop") {
        // one case run back to back (for Metal System Trace / Instruments), 20 ms idle between
        let e = build(&w, &configs[0])?;
        let c = cases.iter().find(|c| c.name == name).context("--loop: no such case")?;
        let n: usize = arg("--loops").map(|s| s.parse().unwrap()).unwrap_or(50);
        for _ in 0..3 {
            e.run(c, &noise)?;
        }
        let mut v = vec![];
        for _ in 0..n {
            std::thread::sleep(std::time::Duration::from_millis(20));
            let t0 = Instant::now();
            e.run(c, &noise)?;
            v.push(t0.elapsed().as_secs_f64() * 1e3);
        }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!("{name}: median {:.2} ms over {n}", v[n / 2]);
        return Ok(());
    }
    if args.iter().any(|a| a == "--churn") {
        // Allocation churn: the same ~12.5 s utterance repeated, vs 8 lengths within +-3 %
        // (every large buffer size differs, so MLX's buffer cache cannot reuse them).
        let e = build(&w, &configs[0])?;
        let same: Vec<Case> = (0..8).map(|_| synth_case(longest, 500)).collect::<Result<_>>()?;
        let vary: Vec<Case> = (0..8).map(|i| synth_case(longest, 485 + 4 * i)).collect::<Result<_>>()?;
        for c in same.iter().chain(&vary) {
            e.run(c, &noise)?;
        }
        for round in 0..3 {
            for (name, set) in [("same", &same), ("vary", &vary)] {
                let t0 = Instant::now();
                for _ in 0..3 {
                    for c in set.iter() {
                        e.run(c, &noise)?;
                    }
                }
                let secs: f64 = set.iter().map(|c| c.secs).sum::<f64>() * 3.0;
                println!("churn round {round} {name}: {:.1} ms per utterance, RTF {:.5}", t0.elapsed().as_secs_f64() * 1e3 / 24.0, t0.elapsed().as_secs_f64() / secs);
            }
        }
        return Ok(());
    }
    if args.iter().any(|a| a == "--profile") {
        let want = arg("--case").unwrap_or_else(|| "c4_10s".into());
        let c = cases.iter().find(|c| c.name == want).context("--case")?;
        for cfg in &configs {
            let e = build(&w, cfg)?;
            profile(&e, c, &noise, cfg)?;
        }
        return Ok(());
    }
    // All engines are built up front and run round-robin inside every repetition, so slow drifts
    // in machine load (shared machine) hit every configuration alike.
    let engines: Vec<(String, Engine)> = configs.iter().map(|c| Ok((c.clone(), build(&w, c)?))).collect::<Result<_>>()?;
    for (_, e) in &engines {
        for c in &cases {
            e.run(c, &noise)?; // warm-up: compile kernels for every shape class
        }
    }
    let mb = |b: usize| b as f64 / 1048576.0;
    println!("MLX memory after warm-up: active {:.0} MB, cache {:.0} MB, peak {:.0} MB", mb(mlx_rs::memory::active_memory()?), mb(mlx_rs::memory::cache_memory()?), mb(mlx_rs::memory::peak_memory()?));
    let ne = engines.len();
    if !only_corpus {
        println!("\n{:16} {:>6}  {}", "case", "audio", engines.iter().map(|(n, _)| format!("{n:>26}")).collect::<String>());
        for c in &cases {
            let mut t: Vec<Vec<f64>> = vec![vec![]; ne];
            let mut outs: Vec<Option<Array>> = vec![None; ne];
            for _ in 0..reps {
                for (k, (_, e)) in engines.iter().enumerate() {
                    let t0 = Instant::now();
                    let a = e.run(c, &noise)?;
                    t[k].push(t0.elapsed().as_secs_f64());
                    outs[k] = Some(a);
                }
            }
            let mut line = format!("{:16} {:5.2}s ", c.name, c.secs);
            for k in 0..ne {
                t[k].sort_by(|a, b| a.partial_cmp(b).unwrap());
                let med = t[k][t[k].len() / 2];
                line += &format!("  {:7.1}ms RTF {:.4}", med * 1e3, med / c.secs);
                if k > 0 {
                    line += &format!(" ({:.0e})", rel_l2(outs[k].as_ref().unwrap(), outs[0].as_ref().unwrap())?);
                } else {
                    line += "        ";
                }
            }
            println!("{line}");
        }
        println!("(in parentheses: audio rel L2 vs the first configuration, same seeded noise)");
    }
    let mut totals: Vec<Vec<f64>> = vec![vec![]; ne];
    for _ in 0..reps.min(3) {
        for (k, (_, e)) in engines.iter().enumerate() {
            let t0 = Instant::now();
            for c in &corpus {
                e.run(c, &noise)?;
            }
            totals[k].push(t0.elapsed().as_secs_f64());
        }
    }
    println!();
    for (k, (name, _)) in engines.iter().enumerate() {
        totals[k].sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (med, min) = (totals[k][totals[k].len() / 2], totals[k][0]);
        println!("corpus {name:10} {:6.1} s audio  median {:8.1} ms  RTF {:.4}  (min {:.1} ms, RTF {:.4}; sequential)", corpus_secs, med * 1e3, med / corpus_secs, min * 1e3, min / corpus_secs);
    }
    println!("MLX memory after corpus: active {:.0} MB, cache {:.0} MB, peak {:.0} MB", mb(mlx_rs::memory::active_memory()?), mb(mlx_rs::memory::cache_memory()?), mb(mlx_rs::memory::peak_memory()?));
    drop(engines);
    for cfg in &configs {
        for nt in &threads {
            let wall = threaded_corpus(cfg, *nt, stride, reps.min(3))?;
            println!("corpus {cfg:10} {:6.1} s audio  {:8.1} ms  RTF {:.4}  ({nt} worker threads, one engine + GPU stream each)", corpus_secs, wall * 1e3, wall / corpus_secs);
            let (wall, same) = shared_corpus(cfg, *nt, stride, reps.min(3))?;
            println!("corpus {cfg:10} {:6.1} s audio  {:8.1} ms  RTF {:.4}  ({nt} worker threads sharing one engine; outputs bit-identical to sequential: {same})", corpus_secs, wall * 1e3, wall / corpus_secs);
        }
    }
    Ok(())
}

/// One engine shared by worker threads. EXPERIMENT ONLY: `mlx_rs::Array` is `!Send`/`!Sync`
/// (raw pointer), but every array in the engine is evaluated at construction and only read
/// afterwards; MLX 0.32 refcounts with atomics, gives each thread its own default GPU stream and
/// command encoder, and guards its kernel/library caches and allocator with mutexes. Outputs are
/// checked bit-for-bit against the single-threaded run.
struct Shared(Engine);
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

/// Like `threaded_corpus` but with one shared engine; returns (median wall, all outputs identical
/// to the sequential ones).
fn shared_corpus(cfg: &str, nt: usize, stride: usize, reps: usize) -> Result<(f64, bool)> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let eng = Arc::new(Shared(build(&w, cfg)?));
    let frames = corpus_frames(stride)?;
    // reference outputs, sequential, as host vectors
    let mut want = vec![];
    {
        let cases = load_cases()?;
        let longest = cases.iter().max_by_key(|c| c.asr.shape()[2]).unwrap();
        for f in &frames {
            let a = eng.0.run(&synth_case(longest, *f)?, &Noise::Seeded(0))?;
            want.push(a.as_slice::<f32>().to_vec());
        }
    }
    // docs/THREADING.md invariants 1-2: every stored array is materialised (the constructors
    // evaluate what they store; asserted here) and sealed by a second eval (status `available`)
    // before any handle crosses threads; the workers then only evaluate their own outputs.
    let mut seal = |a: &Array| {
        a.eval().expect("seal stored array");
        a.eval().expect("seal stored array");
    };
    eng.0.f0n.for_each_array(&mut seal);
    eng.0.dec.for_each_array(&mut seal);
    let want = Arc::new(want);
    let same = Arc::new(Mutex::new(true));
    let next: Vec<Arc<AtomicUsize>> = (0..reps).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let start = Arc::new(Barrier::new(nt + 1));
    let end = Arc::new(Barrier::new(nt + 1));
    let mut hs = vec![];
    for _ in 0..nt {
        let (eng, next, start, end, want, same, frames) = (eng.clone(), next.clone(), start.clone(), end.clone(), want.clone(), same.clone(), frames.clone());
        hs.push(std::thread::spawn(move || -> Result<()> {
            let cases = load_cases()?;
            let longest = cases.iter().max_by_key(|c| c.asr.shape()[2]).unwrap();
            let mut corpus: Vec<(usize, Case)> = frames.iter().enumerate().map(|(i, f)| Ok((i, synth_case(longest, *f)?))).collect::<Result<_>>()?;
            corpus.reverse();
            for r in 0..reps {
                start.wait();
                loop {
                    let i = next[r].fetch_add(1, Ordering::SeqCst);
                    if i >= corpus.len() {
                        break;
                    }
                    let (idx, c) = &corpus[i];
                    let a = eng.0.run(c, &Noise::Seeded(0))?;
                    if a.as_slice::<f32>() != &want[*idx][..] {
                        *same.lock().unwrap() = false;
                    }
                }
                end.wait();
            }
            Ok(())
        }));
    }
    let mut walls = vec![];
    for _ in 0..reps {
        start.wait();
        let t = Instant::now();
        end.wait();
        walls.push(t.elapsed().as_secs_f64());
    }
    for h in hs {
        h.join().unwrap()?;
    }
    walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let ok = *same.lock().unwrap();
    Ok((walls[walls.len() / 2], ok))
}

/// The corpus sample processed by `nt` threads, each with its own engine (MLX arrays are not
/// `Send`, so nothing is shared) and its own default GPU stream, pulling utterances (longest
/// first) from a shared counter. Returns the median wall time over `reps` passes.
fn threaded_corpus(cfg: &str, nt: usize, stride: usize, reps: usize) -> Result<f64> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    let n_utt = corpus_frames(stride)?.len();
    let next: Vec<Arc<AtomicUsize>> = (0..reps).map(|_| Arc::new(AtomicUsize::new(0))).collect();
    let start = Arc::new(Barrier::new(nt + 1));
    let end = Arc::new(Barrier::new(nt + 1));
    let mut handles = vec![];
    for _ in 0..nt {
        let (next, start, end, cfg) = (next.clone(), start.clone(), end.clone(), cfg.to_string());
        handles.push(std::thread::spawn(move || -> Result<()> {
            let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
            let e = build(&w, &cfg)?;
            let cases = load_cases()?;
            let longest = cases.iter().max_by_key(|c| c.asr.shape()[2]).unwrap();
            let mut corpus: Vec<Case> = corpus_frames(stride)?.into_iter().map(|f| synth_case(longest, f)).collect::<Result<_>>()?;
            corpus.reverse(); // longest first
            let noise = Noise::Seeded(0);
            for c in &cases {
                e.run(c, &noise)?;
            }
            for r in 0..reps {
                start.wait();
                loop {
                    let i = next[r].fetch_add(1, Ordering::SeqCst);
                    if i >= corpus.len() {
                        break;
                    }
                    e.run(&corpus[i], &noise)?;
                }
                end.wait();
            }
            Ok(())
        }));
    }
    let mut walls = vec![];
    for _ in 0..reps {
        start.wait();
        let t = Instant::now();
        end.wait();
        walls.push(t.elapsed().as_secs_f64());
    }
    for h in handles {
        h.join().unwrap()?;
    }
    let _ = n_utt;
    walls.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Ok(walls[walls.len() / 2])
}
