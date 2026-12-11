//! `kokoro`: text file in, one 24 kHz 16-bit mono WAV out (Kokoro-82M on MLX).
//!
//! ```text
//! kokoro synth book.txt [-o book.wav] [--voice af_heart] [--speed 1.0] [--seed N]
//!        [--model-dir DIR] [--frontend-dir DIR] [--frontend-threads N]
//!        [--phonemes in.jsonl] [--per-line DIR] [--stats stats.json] [--dump-phonemes out.jsonl]
//!        [--precision f32|f16] [--text-side cpu|mlx] [--acoustic-threads N] [--text-threads N]
//!        [--text-batch N] [--order longest|input] [--text-qos CLASS] [--acoustic-cpu-workers N]
//! kokoro bench corpus.txt --mode warm|latency [--passes N] [-o out.wav] [same options]
//! ```

mod assets;
mod engine;
mod wav;

use anyhow::{bail, ensure, Context, Result};
use engine::{
    read_corpus, read_phoneme_jsonl, run_pass, run_pass_pipelined_streaming, AneLane, CpuLane, Order, PassOptions, PassResult, PhonemeFeed, Qos,
    SchedOptions, TextSideKind,
};
use kokoro_frontend::{Frontend, FrontendConfig};
use kokoro_mlx::ane::AneEngine;
use kokoro_mlx::model::{Input, Kokoro, Precision, SAMPLE_RATE};
use serde::Deserialize;
use serde_json::json;
use std::collections::HashSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "\
kokoro — Kokoro-82M text-to-speech on MLX (Apple Silicon)

USAGE:
  kokoro synth <text.txt> [options]     one line of text = one utterance; writes one WAV
  kokoro bench <corpus.txt> --mode warm|latency [--passes N] [options]
                                        model-resident passes / per-line latency (JSON on stdout)
  kokoro [batch] --input <payload.json> --output-dir <dir>
                                        Dixie JSONL batch runner (one 24 kHz WAV per segment)

OPTIONS:
  -o, --out FILE          output WAV (default: input with .wav extension; bench: none)
  --voice NAME|FILE.pt    voice (default af_heart)
  --speed X               speaking rate (default 1.0)
  --seed N                noise seed (default 0); each model call gets its own stream
  --model-dir DIR         config.json + kokoro-v1_0.pth + voices/ (default: $KOKORO_MODEL_DIR,
                          then the hexgrad/Kokoro-82M snapshot in the Hugging Face cache)
  --frontend-dir DIR      G2P data (default: $KOKORO_FRONTEND_DIR, then fixtures/frontend)
  --frontend-threads N    G2P worker threads (default 8)
  --phonemes FILE.jsonl   skip the frontend; use these chunks (baseline_torch.py --dump-phonemes format)
  --per-line DIR          also write DIR/line_NNNN.wav per input line
  --stats FILE.json       timing breakdown and per-line latencies
  --dump-phonemes FILE    write the chunks, sample counts and durations (same format as --phonemes)
  --mode warm|latency     (bench) model-resident full passes, or per-line latency
  --passes N              (bench) timed passes / repetitions (default 3 / 5)
  --mlx-cache-mb N        cap on MLX's buffer cache (default 1024). Utterances all have different
                          shapes, so an uncapped cache keeps every freed buffer (>35 GB on Alice ch1-3)
  --mlx-memory-mb N       MLX memory limit (default 3072; 0 = none): above it, evaluation waits for
                          in-flight GPU work to retire its buffers instead of allocating fresh ones
  --precision f32|f16     vocoder (iSTFTNet generator) precision (default f32, the equivalence-tested
                          configuration; f16 is ~10 % faster, ~0.01 dB median log-mel from f32)

SCHEDULER (synth, bench --mode warm):
  --text-side cpu|mlx     cpu (default): text side on CPU worker threads, pipelined with the GPU
                          vocoder; mlx: the reference loop (one chunk at a time, GPU text side)
  --acoustic-threads N    MLX threads running the vocoder concurrently (default 2)
  --text-threads N        CPU text-side workers (default 1)
  --text-batch N          largest packed text-side batch (default 8)
  --order longest|input   order chunks are synthesized in (default longest); output is always in
                          line order and does not depend on this
  --text-qos CLASS        QoS of the text workers: inherit (default), user-interactive,
                          user-initiated, default, utility, background
  --warm-up-frames N      compile the vocoder kernels on an N-frame dummy utterance while the first
                          text-side batch runs (default 64; 0 = off)
  --acoustic-cpu-workers N  also run part of the acoustic side on the CPU (Accelerate, no GPU),
                          on a team of N threads (default 8; 0 = GPU only). Jobs are split between
                          the lanes before the pass by a token-count cost model, so the output
                          does not depend on timing
  --acoustic-cpu-ratio X  the cost model's CPU / GPU time per job (default 3.75)
  --acoustic-hybrid on|off  (bench --mode latency) one request at a time: compute the vocoder's
                          stage-1 noise branch on the CPU team (--acoustic-cpu-workers) while
                          the GPU runs the main path (default on; off without CPU workers)
  --ane-dir DIR           opt-in Neural Engine hybrid generator directory (plan.json, adain.bin,
                          hybrid_generator_r*.mlpackage or .mlmodelc). Runs long utterances on the
                          ANE + Metal in fp16 concurrently with the MLX GPU (~46 dB SNR / ~0.15 dB
                          median mel from f32). Unless --acoustic-cpu-workers is explicitly set,
                          uses 2-way GPU + ANE (CPU team only prepares ANE inputs)
  --ane-cache DIR         cache directory for compiled .mlmodelc bundles (default: $KOKORO_ANE_CACHE
                          or ~/Library/Caches/kokoro-mlx-ane)
  --ane-ratio X           cost of an ANE job relative to GPU for lane assignment (default: 0.72
                          for f32, 0.79 for f16)
  --ane-buckets LIST      comma-separated bucket row counts to use and preload (default 10,6)
  --ane-min-tokens N      minimum token count eligible for ANE routing (default 60)
";

#[derive(Debug)]
struct Args {
    cmd: String,
    input: Option<PathBuf>,
    out: Option<PathBuf>,
    voice: String,
    speed: f32,
    seed: u64,
    model_dir: Option<PathBuf>,
    frontend_dir: Option<PathBuf>,
    frontend_threads: usize,
    phonemes: Option<PathBuf>,
    per_line: Option<PathBuf>,
    stats: Option<PathBuf>,
    dump_phonemes: Option<PathBuf>,
    mode: String,
    passes: Option<usize>,
    mlx_cache_mb: usize,
    mlx_memory_mb: usize,
    precision: Precision,
    sched: SchedOptions,
    /// `--acoustic-hybrid`: the hybrid decoder on the single-request (latency) path
    hybrid: bool,
    /// whether `--acoustic-cpu-workers` / `--text-threads` were explicitly passed
    acoustic_cpu_workers_explicit: bool,
    text_threads_explicit: bool,
    ane_dir: Option<PathBuf>,
    ane_cache: Option<PathBuf>,
    ane_ratio: Option<f64>,
    ane_buckets: Vec<usize>,
    ane_min_tokens: usize,
    batch_input: Option<PathBuf>,
    batch_output_dir: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut raw: Vec<String> = std::env::args().skip(1).collect();
    if raw.is_empty() {
        bail!("no command given\n\n{USAGE}");
    }
    let first = raw[0].as_str();
    if first == "-h" || first == "--help" || first == "help" {
        print!("{USAGE}");
        std::process::exit(0);
    }
    // Accept both `kokoro batch --input ... --output-dir ...` and `kokoro --input ... --output-dir ...`
    // (the latter is Dixie's `resolveRunnerCommand` contract for standalone runner binaries).
    let (cmd, rest): (String, Vec<String>) = if first == "synth" || first == "bench" || first == "batch" {
        (raw.remove(0), raw)
    } else if raw.iter().any(|s| s == "--input" || s == "--output-dir") {
        ("batch".into(), raw)
    } else {
        bail!("unknown command {first:?}\n\n{USAGE}");
    };
    let mut it = rest.into_iter();
    let mut a = Args {
        cmd,
        input: None,
        out: None,
        voice: "af_heart".into(),
        speed: 1.0,
        seed: 0,
        model_dir: None,
        frontend_dir: None,
        frontend_threads: 8,
        phonemes: None,
        per_line: None,
        stats: None,
        dump_phonemes: None,
        mode: "warm".into(),
        passes: None,
        mlx_cache_mb: 1024,
        mlx_memory_mb: 3072,
        precision: Precision::F32,
        sched: SchedOptions::default(),
        hybrid: true,
        acoustic_cpu_workers_explicit: false,
        text_threads_explicit: false,
        ane_dir: None,
        ane_cache: None,
        ane_ratio: None,
        ane_buckets: vec![10],
        ane_min_tokens: 0,
        batch_input: None,
        batch_output_dir: None,
    };
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().with_context(|| format!("{name} needs a value"));
        match arg.as_str() {
            "-o" | "--out" => a.out = Some(val(&arg)?.into()),
            "--voice" => a.voice = val(&arg)?,
            "--speed" => a.speed = val(&arg)?.parse().context("--speed")?,
            "--seed" => a.seed = val(&arg)?.parse().context("--seed")?,
            "--model-dir" => a.model_dir = Some(val(&arg)?.into()),
            "--frontend-dir" => a.frontend_dir = Some(val(&arg)?.into()),
            "--frontend-threads" => a.frontend_threads = val(&arg)?.parse().context("--frontend-threads")?,
            "--phonemes" => a.phonemes = Some(val(&arg)?.into()),
            "--per-line" => a.per_line = Some(val(&arg)?.into()),
            "--stats" => a.stats = Some(val(&arg)?.into()),
            "--dump-phonemes" => a.dump_phonemes = Some(val(&arg)?.into()),
            "--mode" => a.mode = val(&arg)?,
            "--passes" => a.passes = Some(val(&arg)?.parse().context("--passes")?),
            "--mlx-cache-mb" => a.mlx_cache_mb = val(&arg)?.parse().context("--mlx-cache-mb")?,
            "--mlx-memory-mb" => a.mlx_memory_mb = val(&arg)?.parse().context("--mlx-memory-mb")?,
            "--precision" => a.precision = val(&arg)?.parse()?,
            "--text-side" => {
                a.sched.text_side = match val(&arg)?.as_str() {
                    "cpu" => TextSideKind::Cpu,
                    "mlx" => TextSideKind::Mlx,
                    v => bail!("--text-side: {v:?} is not cpu or mlx"),
                }
            }
            "--acoustic-threads" => a.sched.acoustic_threads = val(&arg)?.parse().context("--acoustic-threads")?,
            "--text-threads" => {
                a.sched.text_threads = val(&arg)?.parse().context("--text-threads")?;
                a.text_threads_explicit = true;
            }
            "--text-batch" => a.sched.max_batch = val(&arg)?.parse().context("--text-batch")?,
            "--text-queue" => a.sched.queue = val(&arg)?.parse().context("--text-queue")?,
            "--order" => {
                a.sched.order = match val(&arg)?.as_str() {
                    "longest" => Order::Longest,
                    "input" => Order::Input,
                    v => bail!("--order: {v:?} is not longest or input"),
                }
            }
            "--text-qos" => a.sched.text_qos = Qos::parse(&val(&arg)?)?,
            "--warm-up-frames" => a.sched.warm_up_frames = val(&arg)?.parse().context("--warm-up-frames")?,
            "--acoustic-cpu-workers" => {
                a.sched.acoustic_cpu_workers = val(&arg)?.parse().context("--acoustic-cpu-workers")?;
                a.acoustic_cpu_workers_explicit = true;
            }
            "--acoustic-cpu-ratio" => a.sched.acoustic_cpu_ratio = val(&arg)?.parse().context("--acoustic-cpu-ratio")?,
            "--acoustic-hybrid" => {
                a.hybrid = match val(&arg)?.as_str() {
                    "on" => true,
                    "off" => false,
                    v => bail!("--acoustic-hybrid: {v:?} is not on or off"),
                }
            }
            "--ane-dir" => a.ane_dir = Some(val(&arg)?.into()),
            "--ane-cache" => a.ane_cache = Some(val(&arg)?.into()),
            "--ane-ratio" => a.ane_ratio = Some(val(&arg)?.parse().context("--ane-ratio")?),
            "--ane-buckets" => {
                let s = val(&arg)?;
                let mut v = Vec::new();
                for part in s.split(',').filter(|p| !p.trim().is_empty()) {
                    v.push(part.trim().parse::<usize>().context("--ane-buckets")?);
                }
                if v.is_empty() {
                    bail!("--ane-buckets must not be empty");
                }
                a.ane_buckets = v;
            }
            "--ane-min-tokens" => a.ane_min_tokens = val(&arg)?.parse().context("--ane-min-tokens")?,
            "--input" => a.batch_input = Some(val(&arg)?.into()),
            "--output-dir" => a.batch_output_dir = Some(val(&arg)?.into()),
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            s if s.starts_with('-') => bail!("unknown option {s}\n\n{USAGE}"),
            s => {
                if a.input.is_some() {
                    bail!("more than one input file given ({s})");
                }
                a.input = Some(s.into());
            }
        }
    }
    if a.ane_dir.is_some() {
        if !a.acoustic_cpu_workers_explicit {
            // 2-way GPU + ANE matches 3-way throughput at ~1/3 the CPU and without thermal drift.
            a.sched.acoustic_cpu_workers = 0;
        }
        if !a.text_threads_explicit {
            // Two text workers finish Alice in ~1.7 s (vs 4.2 s), eliminating acoustic starvation.
            a.sched.text_threads = 2;
        }
    }
    validate(&a)?;
    Ok(a)
}

/// Largest accepted thread counts, batch and queue sizes (far above any useful value; they
/// stop a typo from creating millions of threads or queue slots).
const MAX_THREADS: usize = 64;
const MAX_BATCH: usize = 256;
const MAX_QUEUE: usize = 4096;
/// Largest accepted MLX cache / memory limit (1 TiB).
const MAX_MB: usize = 1 << 20;

fn validate(a: &Args) -> Result<()> {
    kokoro_mlx::duration::check_speed(a.speed).context("--speed")?;
    let range = |name: &str, v: usize, lo: usize, hi: usize| -> Result<()> {
        if !(lo..=hi).contains(&v) {
            bail!("{name} must be between {lo} and {hi}, got {v}");
        }
        Ok(())
    };
    range("--acoustic-threads", a.sched.acoustic_threads, 1, MAX_THREADS)?;
    range("--text-threads", a.sched.text_threads, 1, MAX_THREADS)?;
    range("--frontend-threads", a.frontend_threads, 1, MAX_THREADS)?;
    range("--text-batch", a.sched.max_batch, 1, MAX_BATCH)?;
    range("--text-queue", a.sched.queue, 1, MAX_QUEUE)?;
    range("--warm-up-frames", a.sched.warm_up_frames, 0, kokoro_mlx::duration::MAX_FRAMES)?;
    range("--mlx-cache-mb", a.mlx_cache_mb, 0, MAX_MB)?;
    range("--acoustic-cpu-workers", a.sched.acoustic_cpu_workers, 0, MAX_THREADS)?;
    if !(0.1..=1000.0).contains(&a.sched.acoustic_cpu_ratio) {
        bail!("--acoustic-cpu-ratio must be between 0.1 and 1000, got {}", a.sched.acoustic_cpu_ratio);
    }
    if let Some(r) = a.ane_ratio {
        if !(0.0..=100.0).contains(&r) {
            bail!("--ane-ratio must be between 0.0 and 100, got {r}");
        }
    }
    range("--mlx-memory-mb", a.mlx_memory_mb, 0, MAX_MB)?;
    if let Some(n) = a.passes {
        range("--passes", n, 1, 1_000_000)?;
    }
    if a.cmd == "bench" && a.mode != "warm" && a.mode != "latency" {
        bail!("unknown --mode {:?} (warm or latency)", a.mode);
    }
    if a.cmd == "bench" && (a.per_line.is_some() || a.dump_phonemes.is_some() || a.phonemes.is_some()) {
        bail!("--per-line, --dump-phonemes and --phonemes apply to synth only");
    }
    Ok(())
}

fn main() {
    let t0 = Instant::now();
    let r = parse_args().and_then(|a| {
        mlx_rs::memory::set_cache_limit(a.mlx_cache_mb << 20)?;
        // With only the cache capped, buffers released beyond the cap are freed (and dropped from
        // the residency set) under the allocator lock by completion handlers, stalling graph
        // building on the main thread for 2-10 ms per long utterance; the limit makes eval reuse
        // instead. Whole command: -5 % on a loaded machine, a tie on a quiet one; below ~2.5 GB
        // the waits start to serialise the GPU (docs/perf/ACOUSTIC_LOG.md, round 2, R2.5).
        if a.mlx_memory_mb > 0 {
            mlx_rs::memory::set_memory_limit(a.mlx_memory_mb << 20)?;
        }
        Ok(a)
    });
    let r = r.and_then(|a| match a.cmd.as_str() {
        "synth" => synth(&a, t0),
        "batch" => batch(&a, t0),
        _ => bench(&a, t0),
    });
    if let Err(e) = r {
        eprintln!("kokoro: error: {e:#}");
        std::process::exit(1);
    }
}

fn s(d: std::time::Duration) -> f64 {
    d.as_secs_f64()
}

fn frontend_maker(a: &Args) -> Result<impl FnOnce() -> Result<Arc<Frontend>> + Send + 'static> {
    let dir = assets::find_frontend_dir(a.frontend_dir.as_deref())?;
    Ok(move || Ok(Arc::new(Frontend::new(&FrontendConfig::new(dir))?)))
}

/// Start the opt-in ANE lane (sequentially preloading the first 2 buckets on a background thread
/// so `r=10` loads in parallel with `load_model` and the frontend).
fn open_ane_lane(a: &Args) -> Result<Option<AneLane>> {
    let Some(dir) = &a.ane_dir else { return Ok(None) };
    let engine = Arc::new(AneEngine::open(dir, a.ane_cache.as_deref(), &a.ane_buckets)?);
    let buckets: Vec<usize> = if engine.is_fft() {
        let matched: Vec<usize> = a.ane_buckets.iter().copied().filter(|r| engine.rows().contains(r)).collect();
        if matched.is_empty() {
            engine.rows().last().copied().into_iter().collect()
        } else {
            matched
        }
    } else {
        a.ane_buckets.clone()
    };
    // Multi-utterance packing eliminates fixed per-utterance bucket waste (bucket_floor = 0).
    let bucket_floor = 0.0;
    let ratio = a.ane_ratio.unwrap_or(if engine.is_fft() {
        match a.precision {
            Precision::F32 => 0.45,
            Precision::F16 => 0.55,
        }
    } else {
        match a.precision {
            Precision::F32 => 0.68,
            Precision::F16 => 0.86,
        }
    });
    Ok(Some(AneLane { engine, buckets, ratio, min_tokens: a.ane_min_tokens, bucket_floor }))
}

/// The model, its directory, and the CPU acoustic lane when `--acoustic-cpu-workers` or `--ane-dir`
/// asks for it.
fn load_model(a: &Args) -> Result<(Kokoro, PathBuf, Option<CpuLane>)> {
    let dir = match &a.model_dir {
        Some(d) => d.clone(),
        None => assets::find_model_dir()?,
    };
    let n = a.sched.acoustic_cpu_workers;
    let need_host = n > 0 || a.ane_dir.is_some();
    let cpu_workers = if n > 0 { n } else { 4 };
    let (m, host) = Kokoro::load_with_extra(&dir, a.precision, |w| {
        if n > 0 {
            kokoro_mlx::cpu_vocoder::HostWeights::extract(w).map(Some)
        } else if need_host {
            // 2-way GPU + ANE only needs F0/N + decoder front-end + source weights (~10 MB vs ~160 MB).
            kokoro_mlx::cpu_vocoder::HostWeights::extract_frontend(w).map(Some)
        } else {
            Ok(None)
        }
    })
    .with_context(|| format!("loading the model from {}", dir.display()))?;
    Ok((m, dir, host.map(|h| CpuLane::new(h, cpu_workers))))
}

fn synth(a: &Args, t0: Instant) -> Result<()> {
    // Inputs and the phoneme feed first, so the frontend starts while the model loads.
    let (texts, mut feed, n_lines) = if let Some(p) = &a.phonemes {
        let (texts, lines) = read_phoneme_jsonl(p)?;
        let n = lines.len();
        (texts, PhonemeFeed::given(lines), n)
    } else {
        let input = a.input.as_ref().context("no input text file given")?;
        let lines = Arc::new(read_corpus(input)?);
        let n = lines.len();
        let feed = PhonemeFeed::spawn(frontend_maker(a)?, lines.clone(), a.frontend_threads);
        (lines.to_vec(), feed, n)
    };
    let out = match (&a.out, &a.input) {
        (Some(o), _) => o.clone(),
        (None, Some(i)) => i.with_extension("wav"),
        (None, None) => bail!("give -o/--out (no input text file to name the output after)"),
    };
    if let Some(d) = &a.per_line {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    let t_started = t0.elapsed();

    let tm = Instant::now();
    // Kick off ANE bucket loading before `load_model` so r=10 loads in parallel with checkpoint I/O.
    let ane_lane = open_ane_lane(a)?;
    let (model, model_dir, cpu_lane) = load_model(a)?;
    let voice = model.voice(&a.voice)?;
    let model_load = tm.elapsed();

    let tp = Instant::now();
    let mut sched = a.sched;
    if !a.text_threads_explicit && ane_lane.as_ref().is_some_and(|al| al.engine.has_frontend()) {
        // With the fused ANE frontend, 1 text worker avoids nested SME cluster contention (-0.55 s).
        sched.text_threads = 1;
    }
    let opt = PassOptions {
        voice: &voice,
        speed: a.speed,
        seed: a.seed,
        per_line_dir: a.per_line.as_deref(),
        record_dump: a.dump_phonemes.is_some(),
        texts: Some(&texts),
        sched,
        cpu_lane: cpu_lane.as_ref(),
        ane_lane: ane_lane.as_ref(),
    };
    let pass = run_pass(&model, n_lines, &mut feed, &opt)?;
    let synth_s = tp.elapsed();

    let tw = Instant::now();
    wav::write_pcm16(&out, SAMPLE_RATE, &pass.pcm)?;
    let write = tw.elapsed();
    if let Some(p) = &a.dump_phonemes {
        write_jsonl(p, &pass.dump)?;
    }
    let total = t0.elapsed();
    let audio_s = pass.samples as f64 / SAMPLE_RATE as f64;
    eprintln!(
        "kokoro: {} lines, {} chunks, {:.1} s of audio in {:.2} s ({:.1}x realtime) -> {}",
        n_lines,
        pass.chunks,
        audio_s,
        s(total),
        audio_s / s(total),
        out.display()
    );
    if pass.clipped > 0 {
        eprintln!("kokoro: warning: {} samples outside [-1, 1] were clamped", pass.clipped);
    }
    if let Some(p) = &a.stats {
        let st = json!({
            "engine": "kokoro-rust-mlx", "command": "synth",
            "input": a.input, "phonemes_input": a.phonemes, "out": out, "model_dir": model_dir,
            "voice": a.voice, "speed": a.speed, "seed": a.seed,
            "lines": n_lines, "chunks": pass.chunks, "samples": pass.samples, "audio_s": audio_s,
            "clipped": pass.clipped,
            "total_s": s(total), "rtf": s(total) / audio_s,
            "startup_s": s(t_started),
            "model_load_s": s(model_load),
            "model_load": {"checkpoint_s": s(model.load_times.weights), "build_s": s(model.load_times.build),
                           "cpu_text_s": s(model.load_times.cpu_text)},
            "precision": format!("{:?}", a.precision).to_lowercase(),
            "sched": sched,
            "pipeline": pass.pipeline,
            "frontend": {
                "threads": feed.threads, "init_s": feed.init.map(s),
                "cpu_s": s(pass.frontend_cpu), "wait_s": s(feed.wait),
            },
            "synth_s": s(synth_s),
            "text_side_s": s(pass.text_side), "acoustic_s": s(pass.acoustic), "encode_s": s(pass.encode),
            "write_s": s(write),
            "mlx_peak_memory_mb": mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1048576.0,
            "mlx_cache_limit_mb": a.mlx_cache_mb,
            "mlx_memory_limit_mb": a.mlx_memory_mb,
            "per_line": pass.per_line,
        });
        write_json(p, &st)?;
    }
    Ok(())
}

fn write_json(p: &Path, v: &serde_json::Value) -> Result<()> {
    std::fs::write(p, serde_json::to_string_pretty(v)? + "\n").with_context(|| format!("writing {}", p.display()))
}

fn write_jsonl(p: &Path, rows: &[serde_json::Value]) -> Result<()> {
    let mut s = String::new();
    for r in rows {
        s += &serde_json::to_string(r)?;
        s.push('\n');
    }
    std::fs::write(p, s).with_context(|| format!("writing {}", p.display()))
}

fn summary(xs: &[f64]) -> serde_json::Value {
    if xs.is_empty() {
        return json!({});
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |q: f64| {
        let k = (v.len() - 1) as f64 * q / 100.0;
        let lo = k.floor() as usize;
        let hi = (lo + 1).min(v.len() - 1);
        v[lo] + (v[hi] - v[lo]) * (k - lo as f64)
    };
    json!({"n": v.len(), "median": pct(50.0), "p95": pct(95.0), "min": v[0], "max": v[v.len() - 1],
           "mean": v.iter().sum::<f64>() / v.len() as f64})
}

fn pass_json(p: &PassResult, pass_s: f64) -> serde_json::Value {
    let audio_s = p.samples as f64 / SAMPLE_RATE as f64;
    json!({
        "pass_s": pass_s, "samples": p.samples, "audio_s": audio_s, "rtf": pass_s / audio_s,
        "text_side_s": s(p.text_side), "acoustic_s": s(p.acoustic), "encode_s": s(p.encode),
        "frontend_cpu_s": s(p.frontend_cpu), "pipeline": p.pipeline,
        "per_line_model_s": p.per_line.iter().map(|l| l.model_s).collect::<Vec<_>>(),
    })
}

/// Model-resident benchmarks, mirroring `bench/baseline_torch.py --mode warm|latency`.
fn bench(a: &Args, t0: Instant) -> Result<()> {
    let input = a.input.as_ref().context("no corpus given")?;
    let lines = Arc::new(read_corpus(input)?);
    let fe_dir = assets::find_frontend_dir(a.frontend_dir.as_deref())?;
    let fe_handle = std::thread::spawn(move || Frontend::new(&FrontendConfig::new(fe_dir)).map(Arc::new));
    let ane_lane = open_ane_lane(a)?;
    let (model, model_dir, cpu_lane) = load_model(a)?;
    let voice = model.voice(&a.voice)?;
    let fe = fe_handle.join().map_err(|_| anyhow::anyhow!("frontend thread panicked"))??;
    let load_s = s(t0.elapsed());
    let mut sched = a.sched;
    if a.mode == "warm" && !a.text_threads_explicit && ane_lane.as_ref().is_some_and(|al| al.engine.has_frontend()) {
        sched.text_threads = 1;
    }
    let opt = PassOptions {
        voice: &voice,
        speed: a.speed,
        seed: a.seed,
        per_line_dir: None,
        record_dump: false,
        texts: None,
        sched,
        cpu_lane: cpu_lane.as_ref(),
        ane_lane: ane_lane.as_ref(),
    };

    let one_pass = |write: bool| -> Result<(PassResult, f64)> {
        let t = Instant::now();
        let fe = fe.clone();
        let mut feed = PhonemeFeed::spawn(move || Ok(fe), lines.clone(), a.frontend_threads);
        let p = run_pass(&model, lines.len(), &mut feed, &opt)?;
        if write {
            if let Some(o) = &a.out {
                wav::write_pcm16(o, SAMPLE_RATE, &p.pcm)?;
            }
        }
        Ok((p, s(t.elapsed())))
    };

    let mut rec = json!({
        "engine": "kokoro-rust-mlx", "mode": a.mode, "corpus": input, "lines": lines.len(),
        "voice": a.voice, "speed": a.speed, "seed": a.seed, "model_dir": model_dir,
        "frontend_threads": a.frontend_threads, "load_s": load_s,
        "precision": format!("{:?}", a.precision).to_lowercase(), "sched": sched,
    });
    match a.mode.as_str() {
        "warm" => {
            let (w, ws) = one_pass(true)?;
            rec["warmup_pass"] = json!({"pass_s": ws, "samples": w.samples, "audio_s": w.samples as f64 / SAMPLE_RATE as f64});
            let mut passes = vec![];
            for _ in 0..a.passes.unwrap_or(3) {
                let (p, ps) = one_pass(true)?;
                passes.push(pass_json(&p, ps));
            }
            let times: Vec<f64> = passes.iter().map(|p| p["pass_s"].as_f64().unwrap()).collect();
            rec["pass_s"] = summary(&times);
            rec["passes"] = json!(passes);
        }
        "latency" => {
            // per line: text in (G2P on this thread) -> all audio of the line on the host. One
            // chunk at a time on this thread, batch 1: nothing waits for a batch to fill.
            // `--acoustic-hybrid on` (with CPU workers): the decoder's stage-1 noise branch runs
            // on the CPU team meanwhile (`Decoder::forward_hybrid`; which utterances take it is a
            // pure function of their length, `Hybrid::wants`). The engine is built here, before
            // any timing.
            let hybrid = match (&cpu_lane, a.hybrid && a.sched.acoustic_cpu_workers > 0) {
                (Some(l), true) => Some(kokoro_mlx::decoder::Hybrid::stage1(l.engine()?, a.sched.acoustic_cpu_workers)),
                _ => None,
            };
            let ane_cpu_eng = match (&ane_lane, &cpu_lane) {
                (Some(_), Some(cl)) => Some(cl.engine()?),
                _ => None,
            };
            let voice_pack_host: Vec<f32> = if ane_lane.is_some() {
                voice.pack.eval()?;
                voice.pack.as_slice::<f32>().to_vec()
            } else {
                Vec::new()
            };
            let ane_prep_cpu = std::env::var("KOKORO_ANE_PREP_CPU").map(|v| v == "1").unwrap_or(false);
            let ane_lat_min_t0: usize = std::env::var("KOKORO_ANE_LAT_MIN_T0").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            let ane_front_hybrid = std::env::var("KOKORO_ANE_FRONT_HYBRID").map(|v| v == "1").unwrap_or(false);
            let lat_prof = std::env::var("KOKORO_LAT_PROF").map(|v| v == "1").unwrap_or(false);
            let shared_ac = model.shared_acoustic();
            rec["acoustic_hybrid"] = json!(hybrid.is_some());
            rec["ane_latency"] = json!(ane_lane.is_some());
            let run_line = |i: usize, k: &mut usize| -> Result<(f64, usize)> {
                let t = Instant::now();
                let mut n = 0;
                let chunks = fe.phonemize(&lines[i])?;
                let t_g2p = t.elapsed();
                for c in chunks {
                    let tc = Instant::now();
                    let (inp, noise) = (Input::Phonemes(&c.phonemes), engine::chunk_noise(a.seed, *k));
                    if let Some(al) = &ane_lane {
                        let u = model.prepare(inp)?;
                        let ref_s = &voice_pack_host[u.style_row * 256..(u.style_row + 1) * 256];
                        let out_one = model.cpu_text.forward(&u.ids, ref_s, a.speed)?;
                        let host = kokoro_mlx::model::HostTextOut::with_f0n_lstm(&model.cpu_text, vec![out_one]);
                        let t_txt = tc.elapsed();
                        let out = &host[0];
                        let valid_xpre = 2 * out.frames;
                        let picked_bucket = if !ane_front_hybrid && valid_xpre >= ane_lat_min_t0 {
                            al.engine.bucket_for_in(valid_xpre, &al.buckets)
                        } else {
                            None
                        };
                        if let Some(bucket) = picked_bucket {
                            let use_ane_front_f0n = al.engine.is_fft()
                                && al.engine.frontend_has_f0n()
                                && out.frames <= al.engine.frontend_max_frames()
                                && out.shared.is_some();
                            let use_ane_front_n = al.engine.is_fft()
                                && al.engine.frontend_has_n_only()
                                && out.frames <= al.engine.frontend_max_frames()
                                && out.shared.is_some();
                            let use_ane_front = al.engine.is_fft()
                                && al.engine.has_frontend()
                                && out.frames <= al.engine.frontend_max_frames();
                            let (t_prep, audio) = if use_ane_front_f0n {
                                let ceng = ane_cpu_eng.as_ref().context("ANE front_f0n requires CPU host weights for l_linear")?;
                                let (lin_w9, lin_b) = ceng.source_linear();
                                let shared = out.shared.as_ref().unwrap();
                                let (xpre, f0) = al.engine.run_frontend_f0n(&out.asr, shared, ref_s, out.frames)?;
                                let u_seed = a.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(*k as u64);
                                let tp = tc.elapsed();
                                let mut outs = al.engine.synthesize_packed_ex(bucket, &[kokoro_mlx::ane::PackedAneInputEx {
                                    payload: kokoro_mlx::ane::PackedAnePayload::F16XpreF0GpuHar {
                                        xpre_f16: &xpre,
                                        f0: &f0,
                                        lin_w9,
                                        lin_b,
                                        seed: u_seed,
                                    },
                                    frames: out.frames,
                                    style128: &ref_s[..128],
                                }])?;
                                (tp, outs.pop().unwrap())
                            } else if use_ane_front_n {
                                let ceng = ane_cpu_eng.as_ref().context("ANE front_n requires CPU host weights for l_linear")?;
                                let (lin_w9, lin_b) = ceng.source_linear();
                                let shared = out.shared.as_ref().unwrap();
                                let f0 = if ane_prep_cpu {
                                    ceng.f0_only_st(shared, out.frames, ref_s)?
                                } else {
                                    shared_ac.prepare_f0_only_batch(&[(out, ref_s)])?.pop().unwrap()
                                };
                                let xpre = al.engine.run_frontend_n_only(&out.asr, shared, &f0, ref_s, out.frames)?;
                                let u_seed = a.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(*k as u64);
                                let tp = tc.elapsed();
                                let mut outs = al.engine.synthesize_packed_ex(bucket, &[kokoro_mlx::ane::PackedAneInputEx {
                                    payload: kokoro_mlx::ane::PackedAnePayload::F16XpreF0GpuHar {
                                        xpre_f16: &xpre,
                                        f0: &f0,
                                        lin_w9,
                                        lin_b,
                                        seed: u_seed,
                                    },
                                    frames: out.frames,
                                    style128: &ref_s[..128],
                                }])?;
                                (tp, outs.pop().unwrap())
                            } else if use_ane_front {
                                let ceng = ane_cpu_eng.as_ref().context("ANE front requires CPU host weights for l_linear")?;
                                let (lin_w9, lin_b) = ceng.source_linear();
                                let (f0, n_arr) = if ane_prep_cpu {
                                    let shared = out.shared.as_ref().context("ANE latency: missing F0/N BiLSTM")?;
                                    ceng.f0n_st(shared, out.frames, ref_s)?
                                } else {
                                    shared_ac.prepare_f0n_only_batch(&[(out, ref_s)])?.pop().unwrap()
                                };
                                let xpre = al.engine.run_frontend(&out.asr, &f0, &n_arr, &ref_s[..128], out.frames)?;
                                let u_seed = a.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(*k as u64);
                                let tp = tc.elapsed();
                                let mut outs = al.engine.synthesize_packed_ex(bucket, &[kokoro_mlx::ane::PackedAneInputEx {
                                    payload: kokoro_mlx::ane::PackedAnePayload::F16XpreF0GpuHar {
                                        xpre_f16: &xpre,
                                        f0: &f0,
                                        lin_w9,
                                        lin_b,
                                        seed: u_seed,
                                    },
                                    frames: out.frames,
                                    style128: &ref_s[..128],
                                }])?;
                                (tp, outs.pop().unwrap())
                            } else {
                                let (xpre, har) = if ane_prep_cpu {
                                    let ceng = ane_cpu_eng.as_ref().context("ANE CPU prep requires CPU host weights")?;
                                    let shared = out.shared.as_ref().context("ANE latency: missing F0/N BiLSTM")?;
                                    ceng.prepare_ane(shared, &out.asr, out.frames, ref_s, &noise)?
                                } else {
                                    shared_ac.prepare_ane_gpu(out, ref_s, &noise)?
                                };
                                let tp = tc.elapsed();
                                let a = al.engine.synthesize_in_bucket(bucket, &xpre, out.frames, &har, &ref_s[..128])?;
                                (tp, a)
                            };
                            let t_ane = tc.elapsed();
                            if lat_prof {
                                eprintln!(
                                    "[lat-prof] line={i} T0={valid_xpre} b={bucket} g2p={:.2} txt={:.2} prep={:.2} ane={:.2} tot={:.2} ms",
                                    t_g2p.as_secs_f64() * 1e3,
                                    t_txt.as_secs_f64() * 1e3,
                                    (t_prep - t_txt).as_secs_f64() * 1e3,
                                    (t_ane - t_prep).as_secs_f64() * 1e3,
                                    (t_g2p + t_ane).as_secs_f64() * 1e3,
                                );
                            }
                            n += audio.len();
                        } else if al.engine.is_fft()
                            && al.engine.frontend_has_n_only()
                            && out.frames <= al.engine.frontend_max_frames()
                            && hybrid.as_ref().is_some_and(|h| h.wants(out.frames))
                            && ane_cpu_eng.is_some()
                            && out.shared.is_some()
                        {
                            let h = hybrid.as_ref().unwrap();
                            let ceng = ane_cpu_eng.as_ref().unwrap();
                            let shared = out.shared.as_ref().unwrap();
                            let f0 = ceng.f0_only_st(shared, out.frames, ref_s)?;
                            let t_f0 = tc.elapsed();
                            let audio = shared_ac.acoustic_hybrid_from_ane_front(
                                out.frames,
                                &f0,
                                ref_s,
                                &noise,
                                h,
                                || al.engine.run_frontend_n_only(&out.asr, shared, &f0, ref_s, out.frames),
                            )?;
                            let t_fb = tc.elapsed();
                            if lat_prof {
                                eprintln!(
                                    "[lat-prof] line={i} T0={valid_xpre} 3WAY-ANE+GPU+CPU g2p={:.2} txt={:.2} f0={:.2} hyb={:.2} tot={:.2} ms",
                                    t_g2p.as_secs_f64() * 1e3,
                                    t_txt.as_secs_f64() * 1e3,
                                    (t_f0 - t_txt).as_secs_f64() * 1e3,
                                    (t_fb - t_f0).as_secs_f64() * 1e3,
                                    (t_g2p + t_fb).as_secs_f64() * 1e3,
                                );
                            }
                            n += audio.len();
                        } else {
                            let audio = shared_ac.acoustic_host_with(out, ref_s, &noise, hybrid.as_ref())?;
                            let t_fb = tc.elapsed();
                            if lat_prof {
                                eprintln!(
                                    "[lat-prof] line={i} T0={valid_xpre} GPU g2p={:.2} txt={:.2} gpu={:.2} tot={:.2} ms",
                                    t_g2p.as_secs_f64() * 1e3,
                                    t_txt.as_secs_f64() * 1e3,
                                    (t_fb - t_txt).as_secs_f64() * 1e3,
                                    (t_g2p + t_fb).as_secs_f64() * 1e3,
                                );
                            }
                            n += audio.len();
                        }
                    } else {
                        let syn = match a.sched.text_side {
                            TextSideKind::Cpu => model.synthesize_cpu_with(inp, &voice, a.speed, &noise, hybrid.as_ref())?,
                            TextSideKind::Mlx => model.synthesize(inp, &voice, a.speed, &noise)?,
                        };
                        n += syn.audio.len();
                    }
                    *k += 1;
                }
                Ok((s(t.elapsed()), n))
            };
            let mut k = 0;
            let mut warm_audio = 0;
            for i in 0..lines.len() {
                warm_audio += run_line(i, &mut k)?.1;
            }
            let reps = a.passes.unwrap_or(5);
            let mut per_line: Vec<Vec<f64>> = vec![vec![]; lines.len()];
            for _ in 0..reps {
                for (i, pl) in per_line.iter_mut().enumerate() {
                    pl.push(run_line(i, &mut k)?.0);
                }
            }
            let all: Vec<f64> = per_line.iter().flatten().copied().collect();
            rec["latency_s"] = summary(&all);
            rec["latency_per_line_median_s"] =
                json!(per_line.iter().map(|v| summary(v)["median"].as_f64().unwrap()).collect::<Vec<_>>());
            rec["audio_s_per_rep"] = json!(warm_audio as f64 / SAMPLE_RATE as f64);
        }
        m => bail!("unknown --mode {m} (warm or latency)"),
    }
    rec["total_s"] = json!(s(t0.elapsed()));
    rec["mlx_peak_memory_mb"] = json!(mlx_rs::memory::peak_memory().unwrap_or(0) as f64 / 1048576.0);
    rec["mlx_cache_limit_mb"] = json!(a.mlx_cache_mb);
    rec["mlx_memory_limit_mb"] = json!(a.mlx_memory_mb);
    println!("{}", serde_json::to_string(&rec)?);
    if let Some(p) = &a.stats {
        write_json(p, &rec)?;
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchSegment {
    index: usize,
    text: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BatchPayload {
    voice: String,
    #[serde(default = "default_speed")]
    speed: f32,
    #[serde(default = "default_lang")]
    lang_code: String,
    #[serde(default = "default_repo")]
    model_repo: String,
    #[serde(default = "default_rev")]
    model_revision: String,
    #[serde(default)]
    local_path: Option<String>,
    #[serde(default)]
    frontend_dir: Option<String>,
    #[serde(default)]
    precision: Option<String>,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    ane_dir: Option<String>,
    #[serde(default)]
    ane_cache: Option<String>,
    #[serde(default)]
    ane_buckets: Option<Vec<usize>>,
    #[serde(default)]
    ane_ratio: Option<f64>,
    #[serde(default)]
    ane_min_tokens: Option<usize>,
    #[serde(default)]
    acoustic_cpu_workers: Option<usize>,
    #[serde(default)]
    mlx_cache_mb: Option<usize>,
    #[serde(default)]
    mlx_memory_mb: Option<usize>,
    segments: Vec<BatchSegment>,
}

fn default_speed() -> f32 {
    1.0
}
fn default_lang() -> String {
    "a".into()
}
fn default_repo() -> String {
    "hexgrad/Kokoro-82M".into()
}
fn default_rev() -> String {
    "f3ff3571791e39611d31c381e3a41a3af07b4987".into()
}

/// Mirror Dixie's `scripts/runner_lifeline.py`: when the worker passes
/// `DIXIE_RUNNER_EXIT_ON_STDIN_EOF=1` and holds stdin open, exit with EX_TEMPFAIL (75) as soon
/// as the parent goes away so no multi-GB runner can outlive a killed worker.
fn start_parent_lifeline() {
    if std::env::var("DIXIE_RUNNER_EXIT_ON_STDIN_EOF").as_deref() != Ok("1") {
        return;
    }
    let _ = std::thread::Builder::new().name("parent-lifeline".into()).spawn(|| {
        let mut stdin = std::io::stdin().lock();
        let mut buf = [0u8; 65536];
        loop {
            match stdin.read(&mut buf) {
                Ok(0) | Err(_) => break,
                Ok(_) => {}
            }
        }
        eprintln!("runner: parent closed stdin; exiting");
        let _ = std::io::stderr().flush();
        std::process::exit(75);
    });
}

fn emit_jsonl(v: &serde_json::Value) -> Result<()> {
    let mut out = std::io::stdout().lock();
    serde_json::to_writer(&mut out, v)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}

/// Dixie JSONL batch runner (`kokoro [batch] --input payload.json --output-dir out/`).
fn batch(a: &Args, t0: Instant) -> Result<()> {
    start_parent_lifeline();
    let input_path = a.batch_input.as_ref().context("batch mode requires --input <payload.json>")?;
    let output_dir = a.batch_output_dir.as_ref().context("batch mode requires --output-dir <dir>")?;
    std::fs::create_dir_all(output_dir).with_context(|| format!("creating {}", output_dir.display()))?;

    let raw = std::fs::read_to_string(input_path).with_context(|| format!("reading {}", input_path.display()))?;
    let p: BatchPayload = serde_json::from_str(&raw).with_context(|| format!("parsing {}", input_path.display()))?;

    ensure!(!p.segments.is_empty(), "payload requires at least one segment");
    ensure!(p.lang_code == "a", "kokoro-mlx only supports langCode=\"a\" (American English), got {:?}", p.lang_code);
    kokoro_mlx::duration::check_speed(p.speed).context("payload speed")?;
    let mut seen = HashSet::with_capacity(p.segments.len());
    let mut texts = Vec::with_capacity(p.segments.len());
    let mut indices = Vec::with_capacity(p.segments.len());
    for seg in &p.segments {
        ensure!(seen.insert(seg.index), "duplicate segment index {}", seg.index);
        ensure!(!seg.text.trim().is_empty(), "Kokoro segment {} is empty", seg.index);
        indices.push(seg.index);
        texts.push(seg.text.clone());
    }

    let precision: Precision = match p.precision.as_deref() {
        Some(s) if !s.trim().is_empty() => s.trim().parse().context("payload precision")?,
        _ => a.precision,
    };
    let mlx_cache_mb = p.mlx_cache_mb.unwrap_or(a.mlx_cache_mb);
    let mlx_memory_mb = p.mlx_memory_mb.unwrap_or(a.mlx_memory_mb);
    mlx_rs::memory::set_cache_limit(mlx_cache_mb << 20)?;
    if mlx_memory_mb > 0 {
        mlx_rs::memory::set_memory_limit(mlx_memory_mb << 20)?;
    }

    let ane_dir_path = p.ane_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from).or_else(|| a.ane_dir.clone());
    let ane_cache_path = p.ane_cache.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from).or_else(|| a.ane_cache.clone());
    let ane_buckets = p.ane_buckets.filter(|v| !v.is_empty()).unwrap_or_else(|| vec![2400]);
    let ane_ratio = p.ane_ratio.or(a.ane_ratio).unwrap_or(0.0);
    let ane_min_tokens = p.ane_min_tokens.unwrap_or(1);
    ensure!((0.0..=100.0).contains(&ane_ratio), "aneRatio must be between 0.0 and 100.0, got {ane_ratio}");

    let frontend_dir_explicit = p.frontend_dir.as_deref().map(str::trim).filter(|s| !s.is_empty()).map(PathBuf::from).or_else(|| a.frontend_dir.clone());
    let fe_dir = assets::find_frontend_dir(frontend_dir_explicit.as_deref())?;
    let lines = Arc::new(texts);
    let mut feed = PhonemeFeed::spawn(move || Ok(Arc::new(Frontend::new(&FrontendConfig::new(fe_dir))?)), lines.clone(), a.frontend_threads);

    // Start ANE preload concurrently with model loading when enabled.
    let ane_lane: Option<AneLane> = if let Some(dir) = &ane_dir_path {
        let engine = Arc::new(AneEngine::open(dir, ane_cache_path.as_deref(), &ane_buckets)?);
        let buckets: Vec<usize> = if engine.is_fft() {
            let matched: Vec<usize> = ane_buckets.iter().copied().filter(|r| engine.rows().contains(r)).collect();
            if matched.is_empty() {
                engine.rows().last().copied().into_iter().collect()
            } else {
                matched
            }
        } else {
            ane_buckets.clone()
        };
        Some(AneLane { engine, buckets, ratio: ane_ratio, min_tokens: ane_min_tokens, bucket_floor: 0.0 })
    } else {
        None
    };

    let mut sched = a.sched;
    if let Some(w) = p.acoustic_cpu_workers {
        sched.acoustic_cpu_workers = w;
    } else if ane_lane.is_some() {
        sched.acoustic_cpu_workers = 0;
    }
    if ane_lane.is_some() && !a.text_threads_explicit {
        sched.text_threads = 2;
    }

    let model_dir = if let Some(local) = p.local_path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        PathBuf::from(local)
    } else if let Some(explicit) = &a.model_dir {
        explicit.clone()
    } else {
        assets::find_model_dir_for(&p.model_repo, &p.model_revision)?
    };
    let n_cpu = sched.acoustic_cpu_workers;
    let need_host = n_cpu > 0 || ane_lane.is_some();
    let cpu_workers = if n_cpu > 0 { n_cpu } else { 4 };
    let (model, host) = Kokoro::load_with_extra(&model_dir, precision, |w| {
        if n_cpu > 0 {
            kokoro_mlx::cpu_vocoder::HostWeights::extract(w).map(Some)
        } else if need_host {
            kokoro_mlx::cpu_vocoder::HostWeights::extract_frontend(w).map(Some)
        } else {
            Ok(None)
        }
    })
    .with_context(|| format!("loading Kokoro model from {}", model_dir.display()))?;
    let cpu_lane = host.map(|h| CpuLane::new(h, cpu_workers));
    let voice = model.voice(&p.voice)?;

    let (runtime, ane_mode) = match &ane_lane {
        Some(al) if al.engine.is_fft() => ("mlx-ane", "spectral-ane"),
        Some(_) => ("mlx-ane", "folded-ane"),
        None => ("mlx-gpu", "none"),
    };
    emit_jsonl(&json!({
        "type": "ready",
        "engine": "kokoro-mlx",
        "protocolVersion": 2,
        "runtime": runtime,
        "frontend": "kokoro-mlx-rs-v1",
        "modelRepo": p.model_repo,
        "modelRevision": p.model_revision,
        "precision": format!("{precision:?}").to_lowercase(),
        "aneMode": ane_mode,
        "dixieTextPartitioning": false,
        "rendererTextPartitioning": "official-kpipeline-en-tokenize-v1",
        "audioPostprocessing": "none",
        "sampleRate": SAMPLE_RATE,
    }))?;

    let opt = PassOptions {
        voice: &voice,
        speed: p.speed,
        seed: p.seed,
        per_line_dir: None,
        record_dump: false,
        texts: None,
        sched,
        cpu_lane: cpu_lane.as_ref(),
        ane_lane: ane_lane.as_ref(),
    };
    let mut on_line = |line_idx: usize, parts: &[Vec<u8>], samples: usize| -> Result<()> {
        let seg_index = indices[line_idx];
        ensure!(samples > 0, "Kokoro segment {seg_index} produced empty audio");
        let file_name = format!("{seg_index:04}.wav");
        wav::write_pcm16(&output_dir.join(&file_name), SAMPLE_RATE, parts)?;
        let duration_ms = ((samples as f64 / SAMPLE_RATE as f64) * 1000.0).round() as u64;
        emit_jsonl(&json!({
            "type": "segment",
            "index": seg_index,
            "fileName": file_name,
            "durationMs": duration_ms,
        }))
    };
    let pass = run_pass_pipelined_streaming(&model, lines.len(), &mut feed, &opt, Some(&mut on_line))?;
    if pass.clipped > 0 {
        eprintln!("kokoro: warning: {} samples outside [-1, 1] were clamped", pass.clipped);
    }
    let audio_s = pass.samples as f64 / SAMPLE_RATE as f64;
    let total_s = s(t0.elapsed());
    eprintln!(
        "kokoro batch: {} segments, {} chunks, {:.1} s of audio in {:.2} s ({:.1}x realtime)",
        lines.len(),
        pass.chunks,
        audio_s,
        total_s,
        if total_s > 0.0 { audio_s / total_s } else { 0.0 }
    );
    emit_jsonl(&json!({ "type": "done" }))?;
    let _ = std::io::stderr().flush();
    Ok(())
}
