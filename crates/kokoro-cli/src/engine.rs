//! Corpus driver: phonemes for every line come from a frontend thread pool (or a phoneme file) in
//! any order, the model runs them, and the audio comes back as one PCM_16 stream in line order.
//!
//! Two schedulers (`SchedOptions::text_side`):
//!
//! * `Cpu` (default) - pipelined. Every chunk of every line becomes a job. The text side runs on
//!   `text_threads` CPU worker threads (`CpuTextSide`, packed batches whose size ramps 1, 2, 4,
//!   ... `max_batch`), expands durations to frames on the host and hands each result to a
//!   bounded queue. `acoustic_threads` MLX threads pull from that queue and run F0/N + decoder
//!   (they share one engine, see `SharedAcoustic`; MLX gives each thread its own GPU stream, so
//!   two threads fill the GPU's gaps). The calling thread collects the audio, encodes PCM_16 and
//!   puts every chunk back in line order. Jobs are issued longest first by default (or in input
//!   order): long utterances start the GPU at full load, and the many short ones at the end are
//!   what two threads overlap best. Each chunk's noise stream is keyed by its position in input
//!   order and the CPU text side is bit-identical batched or not, so the output does not depend
//!   on the order, the batch sizes or the thread counts.
//!
//!   With `acoustic_cpu_workers > 0` a second acoustic lane runs on the CPU (`CpuAcoustic`, a
//!   team of that many threads, no MLX in its forward pass) next to the GPU threads. Which lane
//!   a job takes is decided before the pass, by a list schedule over the jobs (most tokens first)
//!   with a token-count cost model (`lanes_for`): a pure function of the jobs' token counts and
//!   `--acoustic-cpu-ratio`, never of timing, issue order, batch sizes or thread counts. The CPU lane computes the same function as the GPU path (audio within
//!   ~1e-5 rel. L2 of it, given the same F0; `crates/kokoro-mlx/tests/cpu_vocoder.rs`), and each
//!   lane is deterministic, so the output stays byte-identical from run to run.
//! * `Mlx` - the reference loop: one chunk at a time in input order, MLX text side then acoustic
//!   side on the calling thread (upstream's order, batch 1).

use crate::wav;
use anyhow::{anyhow, bail, ensure, Context, Result};
use kokoro_frontend::Frontend;
use kokoro_mlx::ane::AneEngine;
use kokoro_mlx::cpu_vocoder::{CpuAcoustic, HostWeights};
use kokoro_mlx::decoder::Noise;
use kokoro_mlx::model::{HostTextOut, Input, Kokoro, Voice};
use kokoro_mlx::text_cpu::{CpuItem, CpuJob};
use serde::Serialize;
use std::collections::BTreeMap;
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, TryRecvError};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::Scope;
use std::time::{Duration, Instant};

/// One line's chunks (phoneme strings, one model call each) and their graphemes.
#[derive(Clone, Debug, Default)]
pub struct LineChunks {
    pub phonemes: Vec<String>,
    pub graphemes: Vec<String>,
    /// frontend time spent on this line (on its worker thread)
    pub g2p: Duration,
}

enum Msg {
    Init(Result<Duration>),
    Line(usize, Result<LineChunks>),
}

/// Per-line phonemes, produced in any order, consumed in line order.
pub struct PhonemeFeed {
    rx: Receiver<Msg>,
    buf: BTreeMap<usize, Result<LineChunks>>,
    /// time the consumer spent blocked waiting for phonemes
    pub wait: Duration,
    /// frontend construction time (on the frontend thread), once known
    pub init: Option<Duration>,
    pub threads: usize,
}

impl PhonemeFeed {
    /// Phonemes given up front (`--phonemes file.jsonl`).
    pub fn given(lines: Vec<LineChunks>) -> Self {
        let (tx, rx) = channel();
        for (i, l) in lines.into_iter().enumerate() {
            tx.send(Msg::Line(i, Ok(l))).unwrap();
        }
        Self { rx, buf: BTreeMap::new(), wait: Duration::ZERO, init: Some(Duration::ZERO), threads: 0 }
    }

    /// Start the frontend on background threads: `make` builds (or hands over) the frontend on
    /// the first thread — so construction overlaps whatever the caller does next (model loading)
    /// — then `threads` workers phonemize the lines in parallel.
    pub fn spawn<F>(make: F, lines: Arc<Vec<String>>, threads: usize) -> Self
    where
        F: FnOnce() -> Result<Arc<Frontend>> + Send + 'static,
    {
        let threads = threads.max(1);
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let t = Instant::now();
            let fe = match make() {
                Ok(fe) => {
                    let _ = tx.send(Msg::Init(Ok(t.elapsed())));
                    fe
                }
                Err(e) => {
                    let _ = tx.send(Msg::Init(Err(e)));
                    return;
                }
            };
            let next = AtomicUsize::new(0);
            std::thread::scope(|s| {
                for _ in 0..threads {
                    let (tx, fe, lines, next) = (tx.clone(), &fe, &lines, &next);
                    s.spawn(move || loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= lines.len() {
                            break;
                        }
                        let t = Instant::now();
                        let r = fe.phonemize(&lines[i]).map(|chunks| {
                            let (graphemes, phonemes) = chunks.into_iter().map(|c| (c.graphemes, c.phonemes)).unzip();
                            LineChunks { phonemes, graphemes, g2p: t.elapsed() }
                        });
                        if tx.send(Msg::Line(i, r)).is_err() {
                            break;
                        }
                    });
                }
            });
        });
        Self { rx, buf: BTreeMap::new(), wait: Duration::ZERO, init: None, threads }
    }

    /// Line `i`'s chunks (blocks until the frontend has produced them).
    pub fn get(&mut self, i: usize) -> Result<LineChunks> {
        let t = Instant::now();
        let r = loop {
            if let Some(r) = self.buf.remove(&i) {
                break r;
            }
            match self.rx.recv() {
                Ok(Msg::Init(Ok(d))) => self.init = Some(d),
                Ok(Msg::Init(Err(e))) => break Err(e.context("starting the frontend")),
                Ok(Msg::Line(j, r)) => {
                    self.buf.insert(j, r);
                }
                Err(_) => break Err(anyhow!("frontend stopped before line {i}")),
            }
        };
        self.wait += t.elapsed();
        r.with_context(|| format!("phonemizing line {}", i + 1))
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct LineStat {
    pub line: usize,
    pub chunks: usize,
    pub samples: usize,
    /// model time for this line, excluding any wait for phonemes. Sequential scheduler: wall
    /// time of the line's model calls. Pipelined scheduler: the line's share of text-side batch
    /// time (apportioned by tokens) plus its chunks' acoustic-call times; a service time, not
    /// the time from submission to audio (chunks of other lines run concurrently).
    pub model_s: f64,
    pub text_side_s: f64,
    pub acoustic_s: f64,
    pub g2p_s: f64,
}

#[derive(Debug, Default)]
pub struct PassResult {
    /// PCM_16 little-endian, in line order, as consecutive parts (write them back to back)
    pub pcm: Vec<Vec<u8>>,
    pub samples: usize,
    pub chunks: usize,
    pub clipped: usize,
    pub text_side: Duration,
    pub acoustic: Duration,
    pub encode: Duration,
    pub frontend_cpu: Duration,
    pub per_line: Vec<LineStat>,
    /// upstream-format phoneme dump records (when requested)
    pub dump: Vec<serde_json::Value>,
    /// pipelined scheduler only
    pub pipeline: Option<PipelineStats>,
}

pub struct PassOptions<'a> {
    pub voice: &'a Voice,
    pub speed: f32,
    pub seed: u64,
    pub per_line_dir: Option<&'a Path>,
    pub record_dump: bool,
    pub texts: Option<&'a [String]>,
    pub sched: SchedOptions,
    /// the CPU acoustic engine (used when `sched.acoustic_cpu_workers > 0`, and for ANE frontend prep)
    pub cpu_lane: Option<&'a CpuLane>,
    /// opt-in Neural Engine hybrid generator lane (`--ane-dir`)
    pub ane_lane: Option<&'a AneLane>,
}

/// Opt-in Neural Engine hybrid generator lane (`--ane-dir`), running folded fp16 convolutions on
/// the ANE + Metal AdaIN concurrently with the MLX GPU lane.
pub struct AneLane {
    pub engine: Arc<AneEngine>,
    /// Allowed bucket row counts (e.g. `[10, 6]`), in preload order.
    pub buckets: Vec<usize>,
    /// Cost of an ANE job relative to the GPU lane for deterministic lane assignment.
    pub ratio: f64,
    /// Minimum token count to consider for ANE routing (short chunks stay on GPU).
    pub min_tokens: usize,
    /// Effective token floor per ANE job (accounts for fixed-bucket cost).
    pub bucket_floor: f64,
}

/// The CPU acoustic engine of the heterogeneous scheduler, built on first use (on the CPU
/// lane's thread, while the GPU already works) from weights copied at model load.
pub struct CpuLane {
    workers: usize,
    src: Mutex<Option<HostWeights>>,
    eng: Mutex<Option<Arc<CpuAcoustic>>>,
}

impl CpuLane {
    pub fn new(src: HostWeights, workers: usize) -> Self {
        Self { workers, src: Mutex::new(Some(src)), eng: Mutex::new(None) }
    }

    /// The engine (built by the first call).
    pub fn engine(&self) -> Result<Arc<CpuAcoustic>> {
        let mut e = lock(&self.eng);
        if let Some(a) = e.as_ref() {
            return Ok(a.clone());
        }
        let src = lock(&self.src).take().context("CPU acoustic engine: an earlier build failed")?;
        let a = Arc::new(CpuAcoustic::from_host_with(&src, self.workers, cpu_precision()?).context("building the CPU acoustic engine")?);
        *e = Some(a.clone());
        Ok(a)
    }
}

/// Mixing arithmetic of the CPU lane's generator convs: f32 (default), or, opt-in for
/// measurement, `KOKORO_CPU_PRECISION=int8` / `int16x8` (round 5: both miss the quality bar,
/// 0.13-0.40 / 0.07-0.20 dB median mel distance to f32 against <= 0.05; docs/perf/ACOUSTIC_LOG.md).
fn cpu_precision() -> Result<kokoro_mlx::cpu_vocoder::CpuPrecision> {
    use kokoro_mlx::cpu_vocoder::CpuPrecision as P;
    Ok(match std::env::var("KOKORO_CPU_PRECISION").as_deref() {
        Err(_) | Ok("") | Ok("f32") => P::F32,
        Ok("int8") => P::Int8,
        Ok("int16x8") => P::Int16x8,
        Ok(o) => anyhow::bail!("KOKORO_CPU_PRECISION: unknown value {o:?} (f32, int8, int16x8)"),
    })
}

/// Acoustic lane assigned to a job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane {
    Gpu,
    Cpu,
    Ane,
}

/// Deterministic 2- or 3-lane assignment from the jobs' token counts alone.
///
/// When `ane` is `None`, matches `lanes_for` identically (GPU + optional CPU).
/// When `ane = Some((ane_ratio, min_tokens, bucket_floor))`, routes the longest eligible jobs
/// (`tokens >= min_tokens`, highest ANE bucket fill factor) to the ANE up to the balanced split
/// point, then splits remaining jobs between GPU and optional CPU. Pure function of `tokens`.
#[allow(dead_code)]
pub fn lanes_for_all(tokens: &[usize], cpu_ratio: Option<f64>, ane: Option<(f64, usize, f64)>) -> Vec<Lane> {
    lanes_for_all_capped(tokens, cpu_ratio, ane, usize::MAX)
}

/// Same as `lanes_for_all`, additionally restricting ANE routing to jobs with `tokens <= max_ane_tokens`
/// (e.g. so SLC-resident `t1200` buckets take medium/short utterances while the GPU takes the longest ones).
pub fn lanes_for_all_capped(
    tokens: &[usize],
    cpu_ratio: Option<f64>,
    ane: Option<(f64, usize, f64)>,
    max_ane_tokens: usize,
) -> Vec<Lane> {
    let n = tokens.len();
    let Some((ane_ratio, min_tokens, bucket_floor)) = ane else {
        return match cpu_ratio {
            Some(r) => lanes_for(tokens, r).into_iter().map(|c| if c { Lane::Cpu } else { Lane::Gpu }).collect(),
            None => vec![Lane::Gpu; n],
        };
    };
    let mut canon: Vec<usize> = (0..n).collect();
    canon.sort_by_key(|&j| std::cmp::Reverse(tokens[j])); // stable

    let cpu_rate = cpu_ratio.map_or(0.0, |r| 1.0 / r);
    let non_ane_rate = 1.0 + cpu_rate;
    let total_w: f64 = tokens.iter().map(|&t| t as f64 + 8.0).sum();

    let mut lane = vec![Lane::Gpu; n];
    // Special 0%-GPU heterogeneous mode: when `ane_ratio == 0.0` AND `cpu_ratio = Some(cr)`
    // (user explicitly requested both `--ane-ratio 0.0` and `--acoustic-cpu-workers N > 0`),
    // split eligible jobs ONLY between ANE and CPU SME with ZERO MLX GPU contention!
    if ane_ratio == 0.0 {
        if let Some(cr) = cpu_ratio {
            let (mut ane_c, mut cpu_c) = (0.0f64, 0.0f64);
            for &j in &canon {
                let w = tokens[j] as f64 + 8.0;
                if tokens[j] >= min_tokens && tokens[j] <= max_ane_tokens {
                    if cpu_c + cr * w < ane_c + w {
                        cpu_c += cr * w;
                        lane[j] = Lane::Cpu;
                    } else {
                        ane_c += w;
                        lane[j] = Lane::Ane;
                    }
                } else {
                    cpu_c += cr * w;
                    lane[j] = Lane::Cpu;
                }
            }
            return lane;
        }
    }
    let (mut ane_time, mut ane_w) = (0.0f64, 0.0f64);
    if bucket_floor <= 0.0 {
        // Multi-utterance packed ANE mode: take complementary longest + shortest eligible jobs
        // (outside-in) so ANE pairs 9+1, 8+2, 7+3 rows to ~98% fill while GPU gets sweet-spot
        // chunks without short-sentence launch overhead.
        let elig: Vec<usize> = canon
            .iter()
            .copied()
            .filter(|&j| tokens[j] >= min_tokens && tokens[j] <= max_ane_tokens)
            .collect();
        let (mut lo, mut hi) = (0usize, elig.len());
        let mut take_front = true;
        while lo < hi {
            let j = if take_front {
                let x = elig[lo];
                lo += 1;
                x
            } else {
                hi -= 1;
                elig[hi]
            };
            take_front = !take_front;
            let w = tokens[j] as f64 + 8.0;
            let next_ane_time = ane_time + ane_ratio * w;
            let rem_time_if_kept = (total_w - ane_w) / non_ane_rate;
            let rem_time_if_moved = (total_w - ane_w - w) / non_ane_rate;
            let makespan_keep = ane_time.max(rem_time_if_kept);
            let makespan_move = next_ane_time.max(rem_time_if_moved);
            if makespan_move < makespan_keep {
                lane[j] = Lane::Ane;
                ane_time = next_ane_time;
                ane_w += w;
            }
        }
    } else {
        for &j in &canon {
            if tokens[j] < min_tokens {
                break;
            }
            if tokens[j] > max_ane_tokens {
                continue;
            }
            let w = tokens[j] as f64 + 8.0;
            let next_ane_time = ane_time + ane_ratio * w.max(bucket_floor);
            let rem_time_if_kept = (total_w - ane_w) / non_ane_rate;
            let rem_time_if_moved = (total_w - ane_w - w) / non_ane_rate;
            let makespan_keep = ane_time.max(rem_time_if_kept);
            let makespan_move = next_ane_time.max(rem_time_if_moved);
            if makespan_move < makespan_keep {
                lane[j] = Lane::Ane;
                ane_time = next_ane_time;
                ane_w += w;
            }
        }
    }

    if let Some(cr) = cpu_ratio {
        let (mut g, mut c) = (0.0f64, 0.0f64);
        for &j in &canon {
            if lane[j] == Lane::Ane {
                continue;
            }
            let w = tokens[j] as f64 + 8.0;
            if c + cr * w < g + w {
                c += cr * w;
                lane[j] = Lane::Cpu;
            } else {
                g += w;
            }
        }
    }
    lane
}

/// Interleave `order` for packed ANE mode: order ANE jobs outside-in (largest, smallest, ...)
/// so `r=10` batches pack immediately to 9–10 rows from the very first batch without waiting for
/// the end of the corpus. Does not affect lane assignment or output bytes.
fn interleave_ane_order_packed(order: &[usize], lanes: &[Lane]) -> Vec<usize> {
    let mut ane_raw = Vec::new();
    let mut other_jobs = Vec::new();
    for &j in order {
        if lanes[j] == Lane::Ane {
            ane_raw.push(j);
        } else {
            other_jobs.push(j);
        }
    }
    if ane_raw.is_empty() {
        return order.to_vec();
    }
    // Outside-in pairing of ANE jobs: largest, smallest, 2nd-largest, 2nd-smallest, ...
    // Always run this even when 100% of jobs go to ANE (`other_jobs.is_empty()`), so packed
    // buckets pair complementary lengths to ~94-97% fill from the very first batch!
    let mut ane_jobs = Vec::with_capacity(ane_raw.len());
    let (mut lo, mut hi) = (0usize, ane_raw.len());
    while lo < hi {
        ane_jobs.push(ane_raw[lo]);
        lo += 1;
        if lo < hi {
            hi -= 1;
            ane_jobs.push(ane_raw[hi]);
        }
    }
    if other_jobs.is_empty() {
        return ane_jobs;
    }
    let mut out = Vec::with_capacity(order.len());
    let (mut ai, mut oi) = (0usize, 0usize);
    // Start 1 GPU job + 2 ANE jobs immediately so BOTH the GPU and ANE pipelines light up in the
    // very first text batches (~0.05 s) with zero cold-start starvation!
    if oi < other_jobs.len() {
        out.push(other_jobs[oi]);
        oi += 1;
    }
    for _ in 0..3 {
        if ai < ane_jobs.len() {
            out.push(ane_jobs[ai]);
            ai += 1;
        }
    }
    while ai < ane_jobs.len() || oi < other_jobs.len() {
        if oi < other_jobs.len() {
            out.push(other_jobs[oi]);
            oi += 1;
        }
        for _ in 0..2 {
            if ai < ane_jobs.len() {
                out.push(ane_jobs[ai]);
                ai += 1;
            }
        }
    }
    out
}

/// Interleave `order` across ANE and non-ANE lanes so both lanes receive work immediately (4 GPU
/// jobs first so GPU threads saturate at t ~ 0.05 s, then 1:1 ANE/GPU until all ANE jobs are
/// emitted so ANE never starves behind a full GPU queue) while preserving each lane's internal
/// longest-first order (so all `r=10` ANE jobs run before `r=6` ANE jobs). Does not affect lane
/// assignment or output bytes.
fn interleave_ane_order(order: &[usize], lanes: &[Lane]) -> Vec<usize> {
    let mut ane_jobs = Vec::new();
    let mut other_jobs = Vec::new();
    for &j in order {
        if lanes[j] == Lane::Ane {
            ane_jobs.push(j);
        } else {
            other_jobs.push(j);
        }
    }
    if ane_jobs.is_empty() || other_jobs.is_empty() {
        return order.to_vec();
    }
    let mut out = Vec::with_capacity(order.len());
    let (mut ai, mut oi) = (0usize, 0usize);
    // Seed 2 GPU jobs first so both GPU workers start immediately at t ~ 0.05 s.
    for _ in 0..2 {
        if oi < other_jobs.len() {
            out.push(other_jobs[oi]);
            oi += 1;
        }
    }
    // Emit ANE and GPU jobs 1:1 so GPU workers stay saturated from t ~ 0.05 s while all ANE jobs
    // still reach `aqueue` before the enlarged GPU queue can ever backpressure the text worker.
    while ai < ane_jobs.len() || oi < other_jobs.len() {
        if ai < ane_jobs.len() {
            out.push(ane_jobs[ai]);
            ai += 1;
        }
        if oi < other_jobs.len() {
            out.push(other_jobs[oi]);
            oi += 1;
        }
    }
    out
}

/// Lane of every job (`true` = CPU), from the jobs' token counts alone: `assign_lanes` over the
/// canonical order (most tokens first, ties in input order), whatever order the pass issues the
/// jobs in, so `--order` / batch sizes / thread counts cannot change which lane (and hence which
/// engine's bytes) a job gets.
pub fn lanes_for(tokens: &[usize], ratio: f64) -> Vec<bool> {
    let mut canon: Vec<usize> = (0..tokens.len()).collect();
    canon.sort_by_key(|&j| std::cmp::Reverse(tokens[j])); // stable
    assign_lanes(&canon, tokens, ratio)
}

/// A list schedule over `order` with job cost `tokens + 8` on the GPU lane and `ratio` times
/// that on the CPU lane; each job goes to the lane that would finish it first (ties to the GPU).
/// A pure function of its arguments.
pub fn assign_lanes(order: &[usize], tokens: &[usize], ratio: f64) -> Vec<bool> {
    let mut cpu = vec![false; tokens.len()];
    let (mut g, mut c) = (0.0f64, 0.0f64);
    for &j in order {
        let w = tokens[j] as f64 + 8.0;
        if c + ratio * w < g + w {
            c += ratio * w;
            cpu[j] = true;
        } else {
            g += w;
        }
    }
    cpu
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TextSideKind {
    /// CPU text side on worker threads, pipelined with the GPU acoustic side (default).
    Cpu,
    /// MLX (GPU) text side, one chunk at a time on the calling thread (the reference loop).
    Mlx,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Order {
    /// most tokens first
    Longest,
    /// input order
    Input,
}

/// macOS thread QoS class for the text-side workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Qos {
    /// leave the inherited class alone
    Inherit,
    UserInteractive,
    UserInitiated,
    Default,
    Utility,
    Background,
}

impl Qos {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "inherit" => Self::Inherit,
            "user-interactive" => Self::UserInteractive,
            "user-initiated" => Self::UserInitiated,
            "default" => Self::Default,
            "utility" => Self::Utility,
            "background" => Self::Background,
            _ => anyhow::bail!("unknown QoS {s:?} (inherit, user-interactive, user-initiated, default, utility, background)"),
        })
    }

    /// Apply to the calling thread (threads it creates afterwards inherit the class).
    pub fn apply(self) {
        #[cfg(target_os = "macos")]
        {
            extern "C" {
                fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
            }
            let c = match self {
                Self::Inherit => return,
                Self::UserInteractive => 0x21,
                Self::UserInitiated => 0x19,
                Self::Default => 0x15,
                Self::Utility => 0x11,
                Self::Background => 0x09,
            };
            // SAFETY: plain libpthread call on the current thread; failure leaves the class as is.
            unsafe {
                pthread_set_qos_class_self_np(c, 0);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct SchedOptions {
    pub text_side: TextSideKind,
    /// MLX threads running the acoustic side concurrently (sharing one engine)
    pub acoustic_threads: usize,
    /// CPU text-side worker threads
    pub text_threads: usize,
    /// largest packed text-side batch (batches ramp 1, 2, 4, ... up to this)
    pub max_batch: usize,
    /// text-side results allowed to wait for the acoustic side (bounds memory and run-ahead)
    pub queue: usize,
    pub order: Order,
    pub text_qos: Qos,
    /// frames of the dummy utterance that warms the acoustic kernels up while the first text-side
    /// batch runs (0 = no warm-up)
    pub warm_up_frames: usize,
    /// team size of the CPU acoustic lane (0 = GPU only)
    pub acoustic_cpu_workers: usize,
    /// cost of a job on the CPU lane relative to the GPU lane, for `assign_lanes`
    pub acoustic_cpu_ratio: f64,
}

impl Default for SchedOptions {
    fn default() -> Self {
        Self {
            text_side: TextSideKind::Cpu,
            acoustic_threads: 2,
            text_threads: 1,
            max_batch: 8,
            queue: 32,
            order: Order::Longest,
            text_qos: Qos::Inherit,
            warm_up_frames: 64,
            // measured on Alice ch1-3 (docs/perf/ACOUSTIC_LOG.md, round 5 CPU lane, C5.5):
            // 8 workers, ratio 3.75 (round 4c: 6 workers, ratio 3.5)
            acoustic_cpu_workers: 8,
            acoustic_cpu_ratio: 3.75,
        }
    }
}

/// Where the pipelined pass spent its time (all `*_s` instants in seconds from the start of the
/// pass; `*_cpu_s` are CPU times).
#[derive(Clone, Debug, Default, Serialize)]
pub struct PipelineStats {
    /// all lines phonemized and every chunk prepared (the jobs exist)
    pub jobs_ready_s: f64,
    /// first text-side result available
    pub first_text_s: f64,
    /// first chunk's audio back on the host (in the acoustic worker, right after the copy)
    pub first_audio_s: f64,
    /// text side finished (every result handed to the queue)
    pub text_done_s: f64,
    /// last acoustic worker finished (its last chunk's audio is on the host and handed to the
    /// collector), measured when the collector sees the audio channel close
    pub acoustic_done_s: f64,
    /// PCM assembled in line order
    pub done_s: f64,
    /// summed over acoustic threads: time waiting for a text-side result (after each thread's
    /// first job: start-up excluded)
    pub acoustic_starved_s: f64,
    /// summed over acoustic threads: wall time inside the acoustic side
    pub acoustic_busy_s: f64,
    /// summed over text worker threads: wall time inside the text side (`forward_batch`, the
    /// F0/N BiLSTM, frame expansion). Elapsed time, not CPU time: these calls also run work on
    /// helper threads (an LSTM direction thread, the text-encoder thread, the rayon pool,
    /// Accelerate), and the worker can be descheduled.
    pub text_work_elapsed_s: f64,
    /// summed over text worker threads: time blocked on a full queue (the bound on run-ahead)
    pub text_blocked_s: f64,
    /// CPU time of the text worker threads themselves (thread CPU clock). Excludes the helper
    /// threads above, so it is a lower bound on the text side's CPU consumption.
    pub text_worker_cpu_s: f64,
    /// CPU time of the acoustic worker threads (graph building, submission, host copy)
    pub acoustic_worker_cpu_s: f64,
    /// CPU time of the whole process during the pass, all threads (frontend, text side and its
    /// helpers, acoustic workers, MLX / Metal threads, collector)
    pub process_cpu_s: f64,
    pub batches: usize,
    pub collector_encode_s: f64,
    /// dummy-utterance kernel warm-up finished (0 = no warm-up)
    pub warm_up_done_s: f64,
    /// CPU acoustic lane: jobs, wall time inside the engine, last job finished
    pub cpu_acoustic_jobs: usize,
    pub cpu_acoustic_busy_s: f64,
    pub cpu_acoustic_done_s: f64,
    /// samples of audio the CPU acoustic lane produced (for the lanes' delivered rates)
    pub cpu_acoustic_samples: usize,
    /// last GPU acoustic worker finished (its loop ended), for the lanes' delivered rates
    pub gpu_acoustic_done_s: f64,
    /// ANE hybrid acoustic lane: jobs, wall time inside ANE synthesis, last job finished, samples
    pub ane_acoustic_jobs: usize,
    pub ane_acoustic_busy_s: f64,
    pub ane_acoustic_done_s: f64,
    pub ane_acoustic_samples: usize,
}

/// CPU time (seconds) of the calling thread or of the whole process.
fn cpu_time(thread: bool) -> f64 {
    #[cfg(target_os = "macos")]
    {
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        extern "C" {
            fn clock_gettime(clk: u32, tp: *mut Timespec) -> i32;
        }
        // <time.h>: _CLOCK_PROCESS_CPUTIME_ID = 12, _CLOCK_THREAD_CPUTIME_ID = 16
        let mut ts = Timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: writes one timespec; returns 0 on success.
        if unsafe { clock_gettime(if thread { 16 } else { 12 }, &mut ts) } == 0 {
            return ts.tv_sec as f64 + ts.tv_nsec as f64 * 1e-9;
        }
    }
    let _ = thread;
    0.0
}

/// Noise for the `k`-th model call of a run: an independent stream per chunk, reproducible from
/// the run seed (upstream draws fresh noise on every call, so any fixed seed is as valid as another).
pub fn chunk_noise(seed: u64, k: usize) -> Noise {
    Noise::Seeded(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(k as u64))
}

pub fn run_pass(model: &Kokoro, n_lines: usize, feed: &mut PhonemeFeed, opt: &PassOptions) -> Result<PassResult> {
    match opt.sched.text_side {
        TextSideKind::Cpu => run_pass_pipelined(model, n_lines, feed, opt),
        TextSideKind::Mlx => run_pass_sequential(model, n_lines, feed, opt),
    }
}

/// Write one line's WAV from its chunks' PCM (PCM_16 encoding is per sample, so the
/// concatenated chunk encodings are exactly the encoding of the concatenated audio).
fn write_line_wav(dir: &Path, i: usize, parts: &[Vec<u8>]) -> Result<()> {
    wav::write_pcm16(&per_line_path(dir, i), kokoro_mlx::model::SAMPLE_RATE, parts)
}

/// The reference loop: one line at a time, chunks in order, batch 1 (upstream's order), MLX text
/// side, everything on the calling thread.
pub fn run_pass_sequential(model: &Kokoro, n_lines: usize, feed: &mut PhonemeFeed, opt: &PassOptions) -> Result<PassResult> {
    let mut r = PassResult::default();
    let mut k = 0usize;
    for i in 0..n_lines {
        let lc = feed.get(i)?;
        let mut st = LineStat { line: i, chunks: lc.phonemes.len(), g2p_s: lc.g2p.as_secs_f64(), ..Default::default() };
        r.frontend_cpu += lc.g2p;
        let t_line = Instant::now();
        let mut line_pcm = vec![];
        let mut dump_chunks = vec![];
        for (ci, ps) in lc.phonemes.iter().enumerate() {
            let ctx = || format!("line {}, chunk {}", i + 1, ci + 1);
            let syn = model.synthesize(Input::Phonemes(ps), opt.voice, opt.speed, &chunk_noise(opt.seed, k)).with_context(ctx)?;
            k += 1;
            r.text_side += syn.times.text_side;
            r.acoustic += syn.times.acoustic;
            st.text_side_s += syn.times.text_side.as_secs_f64();
            st.acoustic_s += syn.times.acoustic.as_secs_f64();
            r.samples += syn.audio.len();
            wav::check_size(r.samples as u64)?;
            let te = Instant::now();
            let mut pcm = Vec::with_capacity(syn.audio.len() * 2);
            r.clipped += wav::encode_pcm16(&syn.audio, &mut pcm).with_context(ctx)?;
            r.encode += te.elapsed();
            st.samples += syn.audio.len();
            if opt.record_dump {
                dump_chunks.push(serde_json::json!({
                    "graphemes": lc.graphemes.get(ci).cloned().unwrap_or_default(),
                    "phonemes": ps, "samples": syn.audio.len(), "pred_dur": syn.pred_dur,
                }));
            }
            line_pcm.push(pcm);
        }
        st.model_s = t_line.elapsed().as_secs_f64();
        if let Some(dir) = opt.per_line_dir {
            write_line_wav(dir, i, &line_pcm)?;
        }
        r.pcm.extend(line_pcm);
        if opt.record_dump {
            r.dump.push(serde_json::json!({
                "line": i, "text": opt.texts.and_then(|t| t.get(i)).cloned().unwrap_or_default(),
                "n_chunks": lc.phonemes.len(), "chunks": dump_chunks,
            }));
        }
        r.chunks += st.chunks;
        r.per_line.push(st);
    }
    Ok(r)
}

/// One model call of the pipelined pass.
struct Job {
    line: usize,
    /// chunk index within the line
    ci: usize,
    /// chunk index in input order over the whole pass (keys the noise stream)
    k: usize,
    cpu: CpuJob,
}

/// A finished chunk as the collector keeps it.
struct Collected {
    pcm: Vec<u8>,
    clipped: usize,
    samples: usize,
    pred_dur: Vec<i32>,
    text_s: f64,
    acoustic_s: f64,
}

/// Batches over `order`: sizes 1, 2, 4, ... `max_batch` (the first result comes from a
/// single-utterance pass, later ones get the packed-batch throughput).
fn ramp_batches(n: usize, max_batch: usize) -> Vec<Range<usize>> {
    let mut v = vec![];
    let (mut i, mut b) = (0, 1);
    while i < n {
        let end = (i + b).min(n);
        v.push(i..end);
        i = end;
        b = (b * 2).min(max_batch.max(1));
    }
    v
}

// ---------------------------------------------------------------------------------------------
// The pipeline core: warm-up, text workers -> bounded queue -> acoustic workers -> collector,
// with failure handling. Generic over the stages so that it is tested with injected faults.
// ---------------------------------------------------------------------------------------------

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Opens once the acoustic kernels are warm (the warm-up thread, or acoustic thread 0's first
/// call when there is no warm-up), or when the pass is cancelled.
struct Gate {
    open: Mutex<bool>,
    cv: Condvar,
}

impl Gate {
    fn new() -> Self {
        Self { open: Mutex::new(false), cv: Condvar::new() }
    }
    fn open(&self) {
        *lock(&self.open) = true;
        self.cv.notify_all();
    }
    fn wait(&self) {
        let mut g = lock(&self.open);
        while !*g {
            g = self.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Opens the gate when dropped, however its owner ends (return, error, panic, or a thread that
/// was never started because its spawn failed).
struct OpenOnDrop<'g>(Option<&'g Gate>);

impl OpenOnDrop<'_> {
    fn open_now(&mut self) {
        if let Some(g) = self.0.take() {
            g.open();
        }
    }
}

impl Drop for OpenOnDrop<'_> {
    fn drop(&mut self) {
        self.open_now();
    }
}

/// Shared failure state: the first error is kept, the pass is cancelled, both gates open.
struct Ctl {
    cancel: AtomicBool,
    err: Mutex<Option<anyhow::Error>>,
    gate: Gate,
    /// Opens once the text side finishes (or a text worker would block on a full queue), so the
    /// CPU acoustic lane does not contend with the text side for the M4 Pro's two SME units.
    text_gate: Gate,
}

impl Ctl {
    fn fail(&self, e: anyhow::Error) {
        lock(&self.err).get_or_insert(e);
        self.cancel.store(true, Ordering::SeqCst);
        self.gate.open();
        self.text_gate.open();
    }
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::SeqCst)
    }
}

/// Decrements `left` on drop and opens `gate` when it reaches 0 (guarantees `text_gate` opens
/// even if a text worker panics, errors, or fails to spawn).
struct TextGateGuard<'a> {
    left: &'a AtomicUsize,
    gate: &'a Gate,
}

impl Drop for TextGateGuard<'_> {
    fn drop(&mut self) {
        if self.left.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.gate.open();
        }
    }
}

fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "unknown panic payload".into())
}

/// Run `f`, turning an error or a panic into a cancellation of the pass.
fn guarded(ctl: &Ctl, what: &str, f: impl FnOnce() -> Result<()>) {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {}
        Ok(Err(e)) => ctl.fail(e),
        Err(p) => ctl.fail(anyhow!("{what} panicked: {}", panic_message(p.as_ref()))),
    }
}

/// The receiving end of the text queue, shared by the acoustic workers. Each worker holds a
/// `Consumer`; when the last one goes (normally, on error, on panic, or because its thread never
/// started) the receiver is dropped, so text workers blocked on a full queue fail their `send`
/// and stop instead of waiting forever.
struct Queue<M> {
    rx: Mutex<Option<Receiver<M>>>,
    consumers: AtomicUsize,
}

struct Consumer<'q, M>(&'q Queue<M>);

impl<M> Queue<M> {
    fn consumer(&self) -> Consumer<'_, M> {
        self.consumers.fetch_add(1, Ordering::SeqCst);
        Consumer(self)
    }
}

impl<M> Drop for Consumer<'_, M> {
    fn drop(&mut self) {
        if self.0.consumers.fetch_sub(1, Ordering::SeqCst) == 1 {
            drop(lock(&self.0.rx).take());
        }
    }
}

/// The work plan: jobs in issue order, cut into text-side batches; `weights` (tokens per job)
/// apportion a batch's text time to its jobs; `cpu[j]` / `ane[j]`: job `j` takes the CPU or ANE
/// acoustic lane (empty = none does).
pub(crate) struct Plan<'a> {
    pub order: &'a [usize],
    pub batches: &'a [Range<usize>],
    pub weights: &'a [usize],
    pub cpu: &'a [bool],
    pub ane: &'a [bool],
}

/// Result of ANE CPU preparation: either ready for ANE execution, or rerouted to the GPU lane
/// (e.g. when actual expanded frame count exceeds the largest resident ANE bucket).
pub(crate) enum AnePrep<P, O> {
    Ready(P),
    RerouteGpu(O),
}

/// Pipelined ANE lane callbacks: `prep` prepares ANE inputs on the CPU (0 % GPU) for job `k+1`
/// concurrently while `exec` runs `AneEngine::synthesize` for job `k`.
pub(crate) struct AneLaneFns<'a, O, P, R> {
    pub prep: &'a (dyn Fn(usize, usize, O) -> Result<AnePrep<P, O>> + Sync),
    pub prep_batch: Option<&'a (dyn Fn(usize, Vec<(usize, O)>) -> Result<Vec<(usize, AnePrep<P, O>)>> + Sync)>,
    pub exec_batch: &'a (dyn Fn(Vec<(usize, P)>) -> Result<Vec<(usize, R)>> + Sync),
    pub item_rows: &'a (dyn Fn(&P) -> usize + Sync),
    pub pack_cap: usize,
    pub max_items: usize,
    pub default_prep: usize,
    pub prep_gpu_count: usize,
    pub exec_workers: usize,
}

/// Fault injection for the tests: refuse to spawn threads whose name starts with this.
#[derive(Clone, Copy, Default)]
pub(crate) struct Hooks {
    pub fail_spawn: Option<&'static str>,
}

struct TextMsg<O> {
    job: usize,
    out: O,
    text_s: f64,
}

struct AudioMsg<R> {
    job: usize,
    out: R,
    text_s: f64,
    acoustic_s: f64,
}

#[derive(Default)]
struct Times {
    first_text: Option<f64>,
    text_done: f64,
    text_elapsed: f64,
    text_blocked: f64,
    text_cpu: f64,
    starved: f64,
    busy: f64,
    acoustic_cpu: f64,
    first_audio: Option<f64>,
    warm_done: f64,
    cpu_jobs: usize,
    cpu_busy: f64,
    cpu_done: f64,
    gpu_done: f64,
    ane_jobs: usize,
    ane_busy: f64,
    ane_done: f64,
}

fn spawn<'s, 'e>(s: &'s Scope<'s, 'e>, name: String, hooks: Hooks, f: impl FnOnce() + Send + 's) -> Result<()> {
    if hooks.fail_spawn.is_some_and(|p| name.starts_with(p)) {
        bail!("spawning {name}: injected failure");
    }
    std::thread::Builder::new().name(name.clone()).spawn_scoped(s, f).with_context(|| format!("spawning {name}"))?;
    Ok(())
}

/// Run the pipeline. `warm` (optional) runs on its own thread first; the acoustic workers start
/// when it is done (or, without it, worker 0 runs one job alone first). `text` maps a batch of
/// job indices to one output per job, `acoustic` turns one into a result, `collect` receives the
/// results on the calling thread in completion order. `cpu_acoustic` (optional) is the CPU
/// lane: one more worker, with its own queue, that runs the jobs `plan.cpu` gives it (it does
/// not wait for the GPU warm-up).
///
/// Failure handling: the first error or panic anywhere (warm-up, text, acoustic, collector,
/// thread creation) is kept and cancels the pass: the gate opens, text workers stop at the next
/// batch or send, acoustic workers stop at the next job, and blocked senders are released when
/// the last acoustic worker drops the queue's receiver. The call then returns that error.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_core<O: Send, P: Send, R: Send>(
    so: &SchedOptions,
    t0: Instant,
    plan: Plan,
    warm: Option<&(dyn Fn() -> Result<()> + Sync)>,
    text: &(dyn Fn(&[usize]) -> Result<Vec<O>> + Sync),
    acoustic: &(dyn Fn(usize, O) -> Result<R> + Sync),
    cpu_acoustic: Option<&(dyn Fn(usize, O) -> Result<R> + Sync)>,
    ane_acoustic: Option<AneLaneFns<'_, O, P, R>>,
    collect: &mut dyn FnMut(usize, R, f64, f64) -> Result<()>,
    hooks: Hooks,
) -> Result<PipelineStats> {
    let secs = |t: Instant| t.duration_since(t0).as_secs_f64();
    let ctl = Ctl { cancel: AtomicBool::new(false), err: Mutex::new(None), gate: Gate::new(), text_gate: Gate::new() };
    let wait_text = std::env::var("KOKORO_CPU_WAIT_TEXT").is_ok_and(|v| v == "1")
        || (ane_acoustic.is_some() && cpu_acoustic.is_some() && !plan.ane.iter().all(|&b| !b));
    let text_left = AtomicUsize::new(1); // spawner holds 1 until all text workers are spawned
    let times = Mutex::new(Times::default());
    let next_batch = AtomicUsize::new(0);
    let has_ane = ane_acoustic.is_some();
    // When ANE is active, enlarge the GPU queue so the text worker finishes emitting all ANE and
    // CPU jobs without ever stalling on GPU backpressure (each `HostTextOut` is ~200 KB).
    let gpu_q = if has_ane { so.queue.max(128) } else { so.queue.max(1) };
    let (ttx, trx) = sync_channel::<TextMsg<O>>(gpu_q);
    let queue = Queue { rx: Mutex::new(Some(trx)), consumers: AtomicUsize::new(0) };
    let cpu_q = if has_ane { so.queue.max(128) } else { so.queue.max(1) };
    let (ctx_cpu, crx) = sync_channel::<TextMsg<O>>(cpu_q);
    let cqueue = Queue { rx: Mutex::new(Some(crx)), consumers: AtomicUsize::new(0) };
    // Unbounded queue for ANE so ANE bucket loading / bursts never head-of-line block the text
    // worker from feeding the GPU lane (each `HostTextOut` is ~200 KB).
    let (atx_ane, arx_ane) = channel::<TextMsg<O>>();
    let aqueue = Queue { rx: Mutex::new(Some(arx_ane)), consumers: AtomicUsize::new(0) };
    let to_cpu = |job: usize| cpu_acoustic.is_some() && plan.cpu.get(job).copied().unwrap_or(false);
    let to_ane = |job: usize| has_ane && plan.ane.get(job).copied().unwrap_or(false);
    let (atx, arx) = channel::<AudioMsg<R>>();
    let cpu0 = cpu_time(false);
    let mut acoustic_done = 0.0;

    std::thread::scope(|s| {
        let (ctl, times, queue, cqueue, aqueue, next_batch, plan, to_cpu, to_ane, text_left) =
            (&ctl, &times, &queue, &cqueue, &aqueue, &next_batch, &plan, &to_cpu, &to_ane, &text_left);
        // Held while the acoustic workers are being started, so that the receiver is dropped
        // even when none of them could be started.
        let starter = queue.consumer();
        let cstarter = cqueue.consumer();
        let astarter = aqueue.consumer();
        // Held while text workers are being spawned; opens `text_gate` when the last worker ends.
        let spawner_text = TextGateGuard { left: text_left, gate: &ctl.text_gate };
        // Warm-up: the gate opens when it ends, however it ends.
        if let Some(warm) = warm {
            let opener = OpenOnDrop(Some(&ctl.gate));
            let r = spawn(s, "kokoro-acoustic-warm".into(), hooks, move || {
                let mut opener = opener;
                guarded(ctl, "acoustic warm-up", || warm().context("acoustic warm-up"));
                lock(times).warm_done = secs(Instant::now());
                opener.open_now();
            });
            if let Err(e) = r {
                ctl.fail(e);
            }
        }
        // Text workers.
        for w in 0..so.text_threads.max(1) {
            if ctl.cancelled() {
                break;
            }
            let ttx = ttx.clone();
            let ctx_cpu = ctx_cpu.clone();
            let atx_ane = atx_ane.clone();
            text_left.fetch_add(1, Ordering::SeqCst);
            let tguard = TextGateGuard { left: text_left, gate: &ctl.text_gate };
            let r = spawn(s, format!("kokoro-text-{w}"), hooks, move || {
                let _tguard = tguard;
                so.text_qos.apply();
                let c0 = cpu_time(true);
                let (mut elapsed, mut blocked) = (0.0, 0.0);
                guarded(ctl, "text side", || loop {
                    if ctl.cancelled() {
                        return Ok(());
                    }
                    let b = next_batch.fetch_add(1, Ordering::SeqCst);
                    let Some(range) = plan.batches.get(b) else { return Ok(()) };
                    let idx = &plan.order[range.clone()];
                    let tb = Instant::now();
                    let outs = text(idx)?;
                    ensure!(outs.len() == idx.len(), "text side returned {} results for {} jobs", outs.len(), idx.len());
                    let dt = tb.elapsed().as_secs_f64();
                    elapsed += dt;
                    {
                        let mut t = lock(times);
                        let now = secs(Instant::now());
                        t.first_text = Some(t.first_text.map_or(now, |f| f.min(now)));
                    }
                    let total: usize = idx.iter().map(|&j| plan.weights[j]).sum::<usize>().max(1);
                    for (&job, out) in idx.iter().zip(outs) {
                        if ctl.cancelled() {
                            return Ok(());
                        }
                        let tq = Instant::now();
                        let text_s = dt * plan.weights[job] as f64 / total as f64;
                        let msg = TextMsg { job, out, text_s };
                        // Try non-blocking first; if a queue is full (small `--text-queue` or huge
                        // book), open `text_gate` before blocking so the CPU lane can drain it.
                        let sent = if to_ane(job) {
                            atx_ane.send(msg)
                        } else if to_cpu(job) {
                            match ctx_cpu.try_send(msg) {
                                Ok(()) => Ok(()),
                                Err(std::sync::mpsc::TrySendError::Full(m)) => {
                                    ctl.text_gate.open();
                                    ctx_cpu.send(m)
                                }
                                Err(std::sync::mpsc::TrySendError::Disconnected(m)) => Err(std::sync::mpsc::SendError(m)),
                            }
                        } else {
                            match ttx.try_send(msg) {
                                Ok(()) => Ok(()),
                                Err(std::sync::mpsc::TrySendError::Full(m)) => {
                                    ctl.text_gate.open();
                                    ttx.send(m)
                                }
                                Err(std::sync::mpsc::TrySendError::Disconnected(m)) => Err(std::sync::mpsc::SendError(m)),
                            }
                        };
                        if sent.is_err() {
                            return Ok(()); // every acoustic worker is gone (the pass was cancelled)
                        }
                        blocked += tq.elapsed().as_secs_f64();
                    }
                });
                let mut t = lock(times);
                t.text_done = t.text_done.max(secs(Instant::now()));
                t.text_elapsed += elapsed;
                t.text_blocked += blocked;
                t.text_cpu += cpu_time(true) - c0;
            });
            if let Err(e) = r {
                ctl.fail(e);
            }
        }
        drop(spawner_text);
        let ttx_reroute = if has_ane { Some(ttx.clone()) } else { None };
        drop(ttx);
        drop(ctx_cpu);
        drop(atx_ane);
        // The ANE hybrid acoustic lane: pipelined CPU `prep` -> FFD row-packed `exec` (ANE + Metal).
        if let Some(af) = ane_acoustic.filter(|_| !ctl.cancelled()) {
            let (ptx, prx) = sync_channel::<(usize, P, f64)>(64);
            let default_prep = af.default_prep;
            let prep_threads: usize = std::env::var("KOKORO_ANE_PREP_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(default_prep)
                .clamp(1, 8);
            let prep_fn = af.prep;
            let prep_batch_fn = af.prep_batch;
            let prep_gpu_count = af.prep_gpu_count;
            let prep_batch_max: usize = std::env::var("KOKORO_ANE_PREP_BATCH")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4)
                .clamp(1, 16);
            let prep_wait_text: usize = std::env::var("KOKORO_ANE_PREP_WAIT_TEXT")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if prep_gpu_count > 0 && prep_gpu_count < usize::MAX { 1 } else { 0 });
            for pw in 0..prep_threads {
                let consumer = aqueue.consumer();
                let ptx = ptx.clone();
                let ttx_r = ttx_reroute.clone();
                let should_wait_text = prep_wait_text > 0 && prep_gpu_count < usize::MAX
                    && pw >= prep_gpu_count.saturating_add(prep_wait_text.saturating_sub(1));
                let is_gpu_prep = pw < prep_gpu_count;
                let r_prep = spawn(s, format!("kokoro-ane-prep-{pw}"), hooks, move || {
                    let _consumer = consumer;
                    let _ttx_keep = &ttx_r;
                    if should_wait_text {
                        ctl.text_gate.wait();
                    }
                    let mut calls = 0usize;
                    guarded(ctl, "ANE prep", || loop {
                        if ctl.cancelled() {
                            return Ok(());
                        }
                        let mut batch_msgs: Vec<TextMsg<O>> = Vec::new();
                        {
                            let rx_guard = lock(&aqueue.rx);
                            let Some(rx) = rx_guard.as_ref() else { return Ok(()) };
                            let Ok(first) = rx.recv() else { return Ok(()) };
                            batch_msgs.push(first);
                            // Non-blocking micro-batch drain for GPU prep (first 2 calls stay size 1 for instant first_exec!).
                            let target_b = if is_gpu_prep && prep_batch_fn.is_some() && calls >= 2 { prep_batch_max } else { 1 };
                            while batch_msgs.len() < target_b {
                                match rx.try_recv() {
                                    Ok(m) => batch_msgs.push(m),
                                    Err(_) => break,
                                }
                            }
                        }
                        calls += 1;
                        if ctl.cancelled() {
                            return Ok(());
                        }
                        if let Some(pbf) = prep_batch_fn.filter(|_| is_gpu_prep) {
                            let text_ss: Vec<f64> = batch_msgs.iter().map(|m| m.text_s).collect();
                            let req: Vec<(usize, O)> = batch_msgs.into_iter().map(|m| (m.job, m.out)).collect();
                            let outs = pbf(pw, req)?;
                            for ((job, res), text_s) in outs.into_iter().zip(text_ss.into_iter()) {
                                match res {
                                    AnePrep::Ready(prepared) => {
                                        if ptx.send((job, prepared, text_s)).is_err() {
                                            return Ok(());
                                        }
                                    }
                                    AnePrep::RerouteGpu(orig_out) => {
                                        if let Some(tx) = &ttx_r {
                                            if tx.send(TextMsg { job, out: orig_out, text_s }).is_err() {
                                                return Ok(());
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            for m in batch_msgs {
                                match prep_fn(pw, m.job, m.out)? {
                                    AnePrep::Ready(prepared) => {
                                        if ptx.send((m.job, prepared, m.text_s)).is_err() {
                                            return Ok(());
                                        }
                                    }
                                    AnePrep::RerouteGpu(orig_out) => {
                                        if let Some(tx) = &ttx_r {
                                            if tx.send(TextMsg { job: m.job, out: orig_out, text_s: m.text_s }).is_err() {
                                                return Ok(());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    });
                });
                if let Err(e) = r_prep {
                    ctl.fail(e);
                }
            }
            drop(ptx);
            drop(ttx_reroute);
            let atx = atx.clone();
            let exec_batch_fn = af.exec_batch;
            let item_rows_fn = af.item_rows;
            let pack_cap = af.pack_cap;
            let max_items_cap = af.max_items.max(1);
            let exec_workers = af.exec_workers.max(1);
            let r_exec = spawn(s, "kokoro-ane-exec".into(), hooks, move || {
                let busy_total = Mutex::new((0.0f64, 0usize, 0.0f64)); // (busy_s, jobs, worker_starved_s)
                let idle_workers = AtomicUsize::new(exec_workers);
                let sched_prof = std::env::var_os("KOKORO_ANE_SCHED_PROF").is_some();
                let mut first_exec_s = 0.0f64;
                let mut empty_wait_s = 0.0f64;
                let mut pack_wait_s = 0.0f64;
                let mut total_rows_run = 0usize;
                let mut batches_run = 0usize;
                let early0_pct: usize = std::env::var("KOKORO_ANE_EARLY0_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
                let early1_pct: usize = std::env::var("KOKORO_ANE_EARLY1_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(50);
                let fill_pct: usize = std::env::var("KOKORO_ANE_FILL_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(88);
                let idle_fill_pct: usize = std::env::var("KOKORO_ANE_IDLE_FILL_PCT").ok().and_then(|v| v.parse().ok()).unwrap_or(76);
                let idle_wait_ms: u64 = std::env::var("KOKORO_ANE_IDLE_WAIT_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
                if exec_workers >= 2 {
                    type PackedBatch<P> = (Vec<(usize, P)>, Vec<(usize, f64, usize)>, usize);
                    let (btx, brx) = sync_channel::<PackedBatch<P>>(2);
                    let bqueue = Queue { rx: Mutex::new(Some(brx)), consumers: AtomicUsize::new(0) };
                    let bstarter = bqueue.consumer();
                    std::thread::scope(|es| {
                        for ew in 0..exec_workers {
                            let atx_w = atx.clone();
                            let bq_ref = &bqueue;
                            let bconsumer = bq_ref.consumer();
                            let busy_ref = &busy_total;
                            let idle_ref = &idle_workers;
                            let r_w = spawn(es, format!("kokoro-ane-exec-w{ew}"), hooks, move || {
                                let _bconsumer = bconsumer;
                                let mut seen = false;
                                guarded(ctl, "ANE acoustic worker", || loop {
                                    if ctl.cancelled() {
                                        return Ok(());
                                    }
                                    let tw = Instant::now();
                                    let msg = match lock(&bq_ref.rx).as_ref() {
                                        Some(rx) => rx.recv().ok(),
                                        None => None,
                                    };
                                    let wait_dt = tw.elapsed().as_secs_f64();
                                    let Some((inputs, meta, total_rows)) = msg else { return Ok(()) };
                                    if seen {
                                        lock(busy_ref).2 += wait_dt;
                                    }
                                    seen = true;
                                    if ctl.cancelled() {
                                        return Ok(());
                                    }
                                    idle_ref.fetch_sub(1, Ordering::Relaxed);
                                    let ta = Instant::now();
                                    let outs = exec_batch_fn(inputs)?;
                                    let dt = ta.elapsed().as_secs_f64();
                                    idle_ref.fetch_add(1, Ordering::Relaxed);
                                    {
                                        let mut b = lock(busy_ref);
                                        b.0 += dt;
                                        b.1 += outs.len();
                                    }
                                    {
                                        let mut t = lock(times);
                                        let now = secs(Instant::now());
                                        t.first_audio = Some(t.first_audio.map_or(now, |f| f.min(now)));
                                    }
                                    ensure!(
                                        outs.len() == meta.len(),
                                        "ANE exec_batch returned {} outputs for {} inputs",
                                        outs.len(),
                                        meta.len()
                                    );
                                    for ((j_out, out), (j_exp, text_s, r_u)) in outs.into_iter().zip(meta.into_iter()) {
                                        ensure!(j_out == j_exp, "ANE exec_batch output job id mismatch: got {j_out}, expected {j_exp}");
                                        let share = dt * (r_u as f64) / (total_rows as f64);
                                        if atx_w.send(AudioMsg { job: j_out, out, text_s, acoustic_s: share }).is_err() {
                                            return Ok(());
                                        }
                                    }
                                });
                            });
                            if let Err(e) = r_w {
                                ctl.fail(e);
                            }
                        }
                        drop(bstarter);
                        guarded(ctl, "ANE acoustic packer", || {
                            let mut pending: Vec<(usize, P, f64, usize)> = Vec::new();
                            let mut closed = false;
                            loop {
                                if ctl.cancelled() {
                                    return Ok(());
                                }
                                while !closed {
                                    match prx.try_recv() {
                                        Ok((job, prep, text_s)) => {
                                            let rows = item_rows_fn(&prep);
                                            pending.push((job, prep, text_s, rows));
                                        }
                                        Err(TryRecvError::Empty) => break,
                                        Err(TryRecvError::Disconnected) => {
                                            closed = true;
                                            break;
                                        }
                                    }
                                }
                                let best_ffd_used = |pend: &[(usize, P, f64, usize)]| -> usize {
                                    if pend.is_empty() { return 0; }
                                    let mut sizes: Vec<usize> = pend.iter().map(|x| x.3).collect();
                                    sizes.sort_unstable_by(|a, b| b.cmp(a));
                                    let mut used = sizes[0];
                                    let mut cnt = 1usize;
                                    let max_items = max_items_cap;
                                    for &sz in &sizes[1..] {
                                        if cnt < max_items && sz > 0 && used + sz <= pack_cap {
                                            used += sz;
                                            cnt += 1;
                                        }
                                    }
                                    used
                                };
                                while !closed {
                                    if pack_cap == 0 && !pending.is_empty() { break; }
                                    if pack_cap > 0 {
                                        let fill = best_ffd_used(&pending);
                                        let target = if pack_cap >= 100 { (pack_cap * fill_pct) / 100 } else { pack_cap.saturating_sub(1).max(1) };
                                        let max_pend = if pack_cap >= 100 { max_items_cap.max(8) } else { 4 };
                                        if fill >= target || pending.len() >= max_pend { break; }
                                        if batches_run == 0 && fill >= (pack_cap * early0_pct) / 100 { break; }
                                        if batches_run == 1 && fill >= (pack_cap * early1_pct) / 100 { break; }
                                    }
                                    let was_empty = pending.is_empty();
                                    let tw = Instant::now();
                                    let fill_now = if pack_cap > 0 { best_ffd_used(&pending) } else { 0 };
                                    let worker_idle = idle_workers.load(Ordering::Relaxed) > 0;
                                    let use_timeout = !was_empty && pack_cap >= 100 && (
                                        fill_now >= (pack_cap * 84) / 100
                                        || (worker_idle && fill_now >= (pack_cap * idle_fill_pct) / 100)
                                    );
                                    let wait_ms = if worker_idle && fill_now >= (pack_cap * idle_fill_pct) / 100 { idle_wait_ms } else { 4 };
                                    if use_timeout {
                                        match prx.recv_timeout(Duration::from_millis(wait_ms)) {
                                            Ok((job, prep, text_s)) => {
                                                pack_wait_s += tw.elapsed().as_secs_f64();
                                                let rows = item_rows_fn(&prep);
                                                pending.push((job, prep, text_s, rows));
                                            }
                                            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                                pack_wait_s += tw.elapsed().as_secs_f64();
                                                break;
                                            }
                                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                                pack_wait_s += tw.elapsed().as_secs_f64();
                                                closed = true;
                                                break;
                                            }
                                        }
                                    } else {
                                        match prx.recv() {
                                            Ok((job, prep, text_s)) => {
                                                let dw = tw.elapsed().as_secs_f64();
                                                if was_empty { empty_wait_s += dw; } else { pack_wait_s += dw; }
                                                let rows = item_rows_fn(&prep);
                                                pending.push((job, prep, text_s, rows));
                                            }
                                            Err(_) => {
                                                let dw = tw.elapsed().as_secs_f64();
                                                if was_empty { empty_wait_s += dw; } else { pack_wait_s += dw; }
                                                closed = true;
                                                break;
                                            }
                                        }
                                    }
                                }
                                if pending.is_empty() || ctl.cancelled() { return Ok(()); }
                                let mut batch: Vec<(usize, P, f64, usize)> = Vec::new();
                                if pack_cap == 0 {
                                    batch.push(pending.remove(0));
                                } else {
                                    let first_idx = pending.iter().enumerate().max_by_key(|&(_, x)| x.3).map(|(i, _)| i).unwrap();
                                    let first = pending.remove(first_idx);
                                    let mut used = first.3;
                                    batch.push(first);
                                    let max_items = max_items_cap;
                                    while used < pack_cap && batch.len() < max_items {
                                        let rem = pack_cap - used;
                                        let next_idx = pending.iter().enumerate().filter(|&(_, x)| x.3 > 0 && x.3 <= rem).max_by_key(|&(_, x)| x.3).map(|(i, _)| i);
                                        let Some(idx) = next_idx else { break };
                                        let item = pending.remove(idx);
                                        used += item.3;
                                        batch.push(item);
                                    }
                                }
                                if batches_run == 0 { first_exec_s = secs(Instant::now()); }
                                batches_run += 1;
                                let total_rows: usize = batch.iter().map(|x| x.3).sum::<usize>().max(1);
                                total_rows_run += total_rows;
                                let meta: Vec<(usize, f64, usize)> = batch.iter().map(|x| (x.0, x.2, x.3)).collect();
                                let inputs: Vec<(usize, P)> = batch.into_iter().map(|(j, p, _, _)| (j, p)).collect();
                                if btx.send((inputs, meta, total_rows)).is_err() {
                                    return Ok(());
                                }
                            }
                        });
                        drop(btx);
                    });
                } else {
                let (mut busy, mut jobs) = (0.0, 0);
                guarded(ctl, "ANE acoustic lane", || {
                    let mut pending: Vec<(usize, P, f64, usize)> = Vec::new();
                    let mut closed = false;
                    loop {
                        if ctl.cancelled() {
                            return Ok(());
                        }
                        // Drain all immediately ready prepared items.
                        while !closed {
                            match prx.try_recv() {
                                Ok((job, prep, text_s)) => {
                                    let rows = item_rows_fn(&prep);
                                    pending.push((job, prep, text_s, rows));
                                }
                                Err(TryRecvError::Empty) => break,
                                Err(TryRecvError::Disconnected) => {
                                    closed = true;
                                    break;
                                }
                            }
                        }
                        // Fill until an actual FFD pack achieves high fill (>= 92% of pack_cap),
                        // not merely when sum_rows >= pack_cap (which can emit a 58%-full batch!).
                        let best_ffd_used = |pend: &[(usize, P, f64, usize)]| -> usize {
                            if pend.is_empty() {
                                return 0;
                            }
                            let mut sizes: Vec<usize> = pend.iter().map(|x| x.3).collect();
                            sizes.sort_unstable_by(|a, b| b.cmp(a));
                            let mut used = sizes[0];
                            let mut cnt = 1usize;
                            let max_items = max_items_cap;
                            for &sz in &sizes[1..] {
                                if cnt < max_items && sz > 0 && used + sz <= pack_cap {
                                    used += sz;
                                    cnt += 1;
                                }
                            }
                            used
                        };
                        while !closed {
                            if pack_cap == 0 && !pending.is_empty() {
                                break;
                            }
                            if pack_cap > 0 {
                                let fill = best_ffd_used(&pending);
                                // For folded buckets (pack_cap <= 16), pack as soon as we hit pack_cap (or 6 items);
                                // for FFT buckets, >= 92% fill or 8 items so prep queue never stalls ANE!
                                // Avoid blocking ANE in `pack_wait` once a high-fill batch is ready:
                                // folded `r=6` launches at >= 5/6 rows (83%), `r=10` at >= 9/10,
                                // and Spectral-ANE `t2400` at >= 86% fill.
                                let target = if pack_cap >= 100 {
                                    (pack_cap * 88) / 100
                                } else {
                                    pack_cap.saturating_sub(1).max(1)
                                };
                                let max_pend = if pack_cap >= 100 { 8 } else { 4 };
                                if fill >= target || pending.len() >= max_pend {
                                    break;
                                }
                                if batches_run == 0 && fill >= (pack_cap * 3) / 5 {
                                    break;
                                }
                            }
                            let was_empty = pending.is_empty();
                            let tw = Instant::now();
                            // Only apply a short pack-wait timeout once the batch is already well-filled (>= 84%),
                            // so we don't flush 65%-full batches and inflate total ANE dispatch count!
                            let fill_now = if pack_cap > 0 { best_ffd_used(&pending) } else { 0 };
                            let use_timeout = !was_empty && pack_cap >= 100 && fill_now >= (pack_cap * 84) / 100;
                            if use_timeout {
                                match prx.recv_timeout(Duration::from_millis(4)) {
                                    Ok((job, prep, text_s)) => {
                                        pack_wait_s += tw.elapsed().as_secs_f64();
                                        let rows = item_rows_fn(&prep);
                                        pending.push((job, prep, text_s, rows));
                                    }
                                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                                        pack_wait_s += tw.elapsed().as_secs_f64();
                                        break;
                                    }
                                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                                        pack_wait_s += tw.elapsed().as_secs_f64();
                                        closed = true;
                                        break;
                                    }
                                }
                            } else {
                                match prx.recv() {
                                    Ok((job, prep, text_s)) => {
                                        let dw = tw.elapsed().as_secs_f64();
                                        if was_empty { empty_wait_s += dw; } else { pack_wait_s += dw; }
                                        let rows = item_rows_fn(&prep);
                                        pending.push((job, prep, text_s, rows));
                                    }
                                    Err(_) => {
                                        let dw = tw.elapsed().as_secs_f64();
                                        if was_empty { empty_wait_s += dw; } else { pack_wait_s += dw; }
                                        closed = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if pending.is_empty() {
                            return Ok(());
                        }
                        if ctl.cancelled() {
                            return Ok(());
                        }
                        // Select a batch via First-Fit Decreasing up to `pack_cap` rows.
                        let mut batch: Vec<(usize, P, f64, usize)> = Vec::new();
                        if pack_cap == 0 {
                            batch.push(pending.remove(0));
                        } else {
                            let first_idx = pending
                                .iter()
                                .enumerate()
                                .max_by_key(|&(_, x)| x.3)
                                .map(|(i, _)| i)
                                .unwrap();
                            let first = pending.remove(first_idx);
                            let mut used = first.3;
                            batch.push(first);
                            let max_items = max_items_cap;
                            while used < pack_cap && batch.len() < max_items {
                                let rem = pack_cap - used;
                                let next_idx = pending
                                    .iter()
                                    .enumerate()
                                    .filter(|&(_, x)| x.3 > 0 && x.3 <= rem)
                                    .max_by_key(|&(_, x)| x.3)
                                    .map(|(i, _)| i);
                                let Some(idx) = next_idx else { break };
                                let item = pending.remove(idx);
                                used += item.3;
                                batch.push(item);
                            }
                        }
                        if batches_run == 0 {
                            first_exec_s = secs(Instant::now());
                        }
                        batches_run += 1;
                        let total_rows: usize = batch.iter().map(|x| x.3).sum::<usize>().max(1);
                        total_rows_run += total_rows;
                        let meta: Vec<(usize, f64, usize)> = batch.iter().map(|x| (x.0, x.2, x.3)).collect();
                        let inputs: Vec<(usize, P)> = batch.into_iter().map(|(j, p, _, _)| (j, p)).collect();
                        let ta = Instant::now();
                        let outs = exec_batch_fn(inputs)?;
                        let dt = ta.elapsed().as_secs_f64();
                        busy += dt;
                        jobs += outs.len();
                        {
                            let mut t = lock(times);
                            let now = secs(Instant::now());
                            t.first_audio = Some(t.first_audio.map_or(now, |f| f.min(now)));
                        }
                        ensure!(
                            outs.len() == meta.len(),
                            "ANE exec_batch returned {} outputs for {} inputs",
                            outs.len(),
                            meta.len()
                        );
                        for ((j_out, out), (j_exp, text_s, r_u)) in outs.into_iter().zip(meta.into_iter()) {
                            ensure!(j_out == j_exp, "ANE exec_batch output job id mismatch: got {j_out}, expected {j_exp}");
                            let share = dt * (r_u as f64) / (total_rows as f64);
                            if atx.send(AudioMsg { job: j_out, out, text_s, acoustic_s: share }).is_err() {
                                return Ok(());
                            }
                        }
                    }
                });
                {
                    let mut b = lock(&busy_total);
                    b.0 = busy;
                    b.1 = jobs;
                }
                }
                let (busy, jobs, w_starved) = *lock(&busy_total);
                let done_s = secs(Instant::now());
                if sched_prof {
                    let avg_fill = if batches_run > 0 && pack_cap > 0 {
                        100.0 * (total_rows_run as f64) / ((batches_run * pack_cap) as f64)
                    } else {
                        0.0
                    };
                    eprintln!(
                        "[ane-sched] first_exec={first_exec_s:.3}s empty_wait={empty_wait_s:.3}s pack_wait={pack_wait_s:.3}s w_starved={w_starved:.3}s busy={busy:.3}s done={done_s:.3}s batches={batches_run} jobs={jobs} avg_fill={avg_fill:.1}%"
                    );
                }
                let mut t = lock(times);
                t.ane_busy += busy;
                t.ane_jobs += jobs;
                t.ane_done = done_s;
            });
            if let Err(e) = r_exec {
                ctl.fail(e);
            }
        } else {
            drop(ttx_reroute);
        }
        drop(astarter);
        // The CPU acoustic lane.
        if let Some(cpu_acoustic) = cpu_acoustic.filter(|_| !ctl.cancelled()) {
            let atx = atx.clone();
            let consumer = cqueue.consumer();
            let r = spawn(s, "kokoro-acoustic-cpu".into(), hooks, move || {
                let _consumer = consumer;
                if wait_text {
                    ctl.text_gate.wait();
                }
                let (mut busy, mut jobs) = (0.0, 0);
                guarded(ctl, "CPU acoustic lane", || loop {
                    if ctl.cancelled() {
                        return Ok(());
                    }
                    let msg = match lock(&cqueue.rx).as_ref() {
                        Some(rx) => rx.recv().ok(),
                        None => None,
                    };
                    let Some(m) = msg else { return Ok(()) };
                    if ctl.cancelled() {
                        return Ok(());
                    }
                    let ta = Instant::now();
                    let res = cpu_acoustic(m.job, m.out);
                    let dt = ta.elapsed().as_secs_f64();
                    busy += dt;
                    jobs += 1;
                    let out = res?;
                    if atx.send(AudioMsg { job: m.job, out, text_s: m.text_s, acoustic_s: dt }).is_err() {
                        return Ok(());
                    }
                });
                let mut t = lock(times);
                t.cpu_busy += busy;
                t.cpu_jobs += jobs;
                t.cpu_done = secs(Instant::now());
            });
            if let Err(e) = r {
                ctl.fail(e);
            }
        }
        drop(cstarter);
        // Acoustic workers.
        for w in 0..so.acoustic_threads.max(1) {
            if ctl.cancelled() {
                break;
            }
            let atx = atx.clone();
            let consumer = queue.consumer();
            // Without a warm-up thread, worker 0 runs the first job alone and then opens the gate.
            let first = w == 0 && warm.is_none();
            let opener = OpenOnDrop(if first { Some(&ctl.gate) } else { None });
            let r = spawn(s, format!("kokoro-acoustic-{w}"), hooks, move || {
                let _consumer = consumer;
                let mut opener = opener;
                if !first {
                    ctl.gate.wait();
                }
                let c0 = cpu_time(true);
                let (mut starved, mut busy, mut seen) = (0.0, 0.0, false);
                guarded(ctl, "acoustic side", || {
                    loop {
                        if ctl.cancelled() {
                            return Ok(());
                        }
                        let tw = Instant::now();
                        let msg = match lock(&queue.rx).as_ref() {
                            Some(rx) => rx.recv().ok(),
                            None => None,
                        };
                        let Some(m) = msg else { return Ok(()) };
                        if seen {
                            starved += tw.elapsed().as_secs_f64();
                        }
                        seen = true;
                        if ctl.cancelled() {
                            return Ok(());
                        }
                        let ta = Instant::now();
                        let res = acoustic(m.job, m.out);
                        let dt = ta.elapsed().as_secs_f64();
                        busy += dt;
                        opener.open_now();
                        let out = res?;
                        {
                            let mut t = lock(times);
                            let now = secs(Instant::now());
                            t.first_audio = Some(t.first_audio.map_or(now, |f| f.min(now)));
                        }
                        if atx.send(AudioMsg { job: m.job, out, text_s: m.text_s, acoustic_s: dt }).is_err() {
                            return Ok(());
                        }
                    }
                });
                let mut t = lock(times);
                t.gpu_done = t.gpu_done.max(secs(Instant::now()));
                t.starved += starved;
                t.busy += busy;
                t.acoustic_cpu += cpu_time(true) - c0;
            });
            if let Err(e) = r {
                ctl.fail(e);
            }
        }
        drop(atx);
        drop(starter);
        // Collector (this thread). On a collector error the pass is cancelled and the channel is
        // drained (cheaply) until the workers have stopped.
        guarded(ctl, "collector", || {
            for m in arx.iter() {
                if ctl.cancelled() {
                    continue;
                }
                if let Err(e) = collect(m.job, m.out, m.text_s, m.acoustic_s) {
                    ctl.fail(e);
                }
            }
            Ok(())
        });
        acoustic_done = secs(Instant::now());
        // Make sure nothing still waits for the collector (e.g. after a collector panic).
        if ctl.cancelled() {
            ctl.gate.open();
            ctl.text_gate.open();
        }
    });

    if let Some(e) = lock(&ctl.err).take() {
        return Err(e);
    }
    let t = lock(&times);
    Ok(PipelineStats {
        first_text_s: t.first_text.unwrap_or(0.0),
        first_audio_s: t.first_audio.unwrap_or(0.0),
        text_done_s: t.text_done,
        acoustic_done_s: acoustic_done,
        acoustic_starved_s: t.starved,
        acoustic_busy_s: t.busy,
        text_work_elapsed_s: t.text_elapsed,
        text_blocked_s: t.text_blocked,
        text_worker_cpu_s: t.text_cpu,
        acoustic_worker_cpu_s: t.acoustic_cpu,
        process_cpu_s: cpu_time(false) - cpu0,
        batches: plan.batches.len(),
        warm_up_done_s: t.warm_done,
        cpu_acoustic_jobs: t.cpu_jobs,
        cpu_acoustic_busy_s: t.cpu_busy,
        cpu_acoustic_done_s: t.cpu_done,
        gpu_acoustic_done_s: t.gpu_done,
        ane_acoustic_jobs: t.ane_jobs,
        ane_acoustic_busy_s: t.ane_busy,
        ane_acoustic_done_s: t.ane_done,
        ..Default::default()
    })
}

/// SCHEDULER: the pipelined pass (see the module documentation).
pub fn run_pass_pipelined(model: &Kokoro, n_lines: usize, feed: &mut PhonemeFeed, opt: &PassOptions) -> Result<PassResult> {
    run_pass_pipelined_streaming(model, n_lines, feed, opt, None)
}

/// Pipelined pass with an optional streaming per-line callback `on_line(line_idx, pcm_parts, samples)`.
/// When `on_line` is `Some`, each line's PCM buffers are handed to the callback as soon as all of
/// that line's chunks finish and immediately freed (keeping `PassResult::pcm` empty and bounding
/// memory on long batches).
pub fn run_pass_pipelined_streaming(
    model: &Kokoro,
    n_lines: usize,
    feed: &mut PhonemeFeed,
    opt: &PassOptions,
    mut on_line: Option<&mut dyn FnMut(usize, &[Vec<u8>], usize) -> Result<()>>,
) -> Result<PassResult> {
    let t0 = Instant::now();
    let so = opt.sched;
    let secs = |t: Instant| t.duration_since(t0).as_secs_f64();
    let mut r = PassResult::default();

    // 1. All lines' chunks -> jobs (the frontend has normally finished by now: it started before
    //    the model was loaded).
    let pack = &opt.voice.pack;
    pack.eval()?;
    anyhow::ensure!(pack.ndim() >= 1 && pack.size() % 256 == 0, "voice {}: pack of shape {:?} is not rows of 256 values", opt.voice.name, pack.shape());
    let pack_rows = pack.shape()[0] as usize;
    let pack_host: Vec<f32> = pack.as_slice::<f32>().to_vec();
    let row_len = pack_host.len() / pack_rows.max(1);
    anyhow::ensure!(row_len == 256, "voice {}: expected 256 values per row, got {row_len}", opt.voice.name);
    let mut lines: Vec<LineChunks> = Vec::with_capacity(n_lines);
    let mut line_ranges: Vec<Range<usize>> = Vec::with_capacity(n_lines);
    let mut line_left: Vec<usize> = Vec::with_capacity(n_lines);
    let mut jobs: Vec<Job> = vec![];
    for i in 0..n_lines {
        let lc = feed.get(i)?;
        let start = jobs.len();
        if on_line.is_some() && lc.phonemes.is_empty() {
            bail!("line {} produced no speakable phonemes", i + 1);
        }
        for (ci, p) in lc.phonemes.iter().enumerate() {
            let u = model.prepare(Input::Phonemes(p)).with_context(|| format!("line {}, chunk {}", i + 1, ci + 1))?;
            anyhow::ensure!(u.style_row < pack_rows, "voice {}: style row {} out of range", opt.voice.name, u.style_row);
            let ref_s = pack_host[u.style_row * 256..(u.style_row + 1) * 256].to_vec();
            let k = jobs.len();
            jobs.push(Job { line: i, ci, k, cpu: CpuJob { ids: u.ids, ref_s, speed: opt.speed } });
        }
        line_ranges.push(start..jobs.len());
        line_left.push(jobs.len() - start);
        lines.push(lc);
    }
    let jobs_ready_s = secs(Instant::now());
    let mut order: Vec<usize> = (0..jobs.len()).collect();
    if so.order == Order::Longest {
        order.sort_by_key(|&j| std::cmp::Reverse(jobs[j].cpu.ids.len()));
    }
    let weights: Vec<usize> = jobs.iter().map(|j| j.cpu.ids.len()).collect();
    let throughput_hybrid = std::env::var("KOKORO_THROUGHPUT_HYBRID").is_ok_and(|v| v == "1");
    let cpu_lane = opt.cpu_lane.filter(|_| so.acoustic_cpu_workers > 0);
    let ane_lane = opt.ane_lane;
    let max_ane_xpre = ane_lane
        .map(|a| a.buckets.iter().copied().max().unwrap_or(0) * a.engine.core())
        .unwrap_or(usize::MAX);
    let max_ane_tokens: usize = if max_ane_xpre < 2000 { (max_ane_xpre * 15) / 100 } else { usize::MAX };
    let all_lanes = lanes_for_all_capped(
        &weights,
        if cpu_lane.is_some() && !throughput_hybrid { Some(so.acoustic_cpu_ratio) } else { None },
        ane_lane.map(|a| (a.ratio, a.min_tokens, a.bucket_floor)),
        max_ane_tokens,
    );
    let lanes: Vec<bool> = all_lanes.iter().map(|&l| l == Lane::Cpu).collect();
    let ane_lanes: Vec<bool> = all_lanes.iter().map(|&l| l == Lane::Ane).collect();
    let has_ane_jobs = ane_lane.is_some() && ane_lanes.iter().any(|&b| b);
    let ane_pack_cap = ane_lane.and_then(|a| a.buckets.iter().copied().max()).unwrap_or(0);
    if has_ane_jobs && so.order == Order::Longest {
        order = if ane_lane.is_some_and(|a| a.bucket_floor <= 0.0) {
            interleave_ane_order_packed(&order, &all_lanes)
        } else {
            interleave_ane_order(&order, &all_lanes)
        };
    }
    let batches = ramp_batches(order.len(), so.max_batch);
    let hybrid_eng = if throughput_hybrid {
        cpu_lane.map(|cl| cl.engine().map(|eng| Arc::new(kokoro_mlx::decoder::Hybrid::stage1(eng, so.acoustic_cpu_workers)))).transpose()?
    } else {
        None
    };

    // 2. The pipeline.
    let cpu = model.cpu_text.clone();
    let acoustic = model.shared_acoustic();
    let seed = opt.seed;
    let frames_total = AtomicU64::new(0);
    let has_gpu_jobs = all_lanes.iter().any(|&l| l == Lane::Gpu);
    let mut so = so;
    if !has_gpu_jobs {
        so.warm_up_frames = 0;
    }
    let frames = so.warm_up_frames;
    let warm = move || acoustic.warm_up(frames);
    let text = |idx: &[usize]| -> Result<Vec<HostTextOut>> {
        let items: Vec<CpuItem> = idx.iter().map(|&j| jobs[j].cpu.item()).collect();
        let outs = cpu.forward_batch(&items).with_context(|| {
            let j = &jobs[idx[0]];
            format!("text side, batch starting at line {}, chunk {}", j.line + 1, j.ci + 1)
        })?;
        // the F0/N predictor's shared BiLSTM runs here too, on the CPU
        let host = HostTextOut::with_f0n_lstm(&cpu, outs);
        // The output size is known here, long before the audio exists: refuse early what a WAV
        // header could not describe.
        let f: u64 = host.iter().map(|o| o.frames as u64).sum();
        let total = frames_total.fetch_add(f, Ordering::SeqCst) + f;
        wav::check_size(total * 600)?;
        Ok(host)
    };
    let run_acoustic = |j: usize, out: HostTextOut| -> Result<(Vec<f32>, Vec<i32>)> {
        let job = &jobs[j];
        let audio = acoustic
            .acoustic_host_with(&out, &job.cpu.ref_s, &chunk_noise(seed, job.k), hybrid_eng.as_deref())
            .with_context(|| format!("line {}, chunk {}", job.line + 1, job.ci + 1))?;
        Ok((audio, out.pred_dur))
    };
    let run_cpu_acoustic = |j: usize, out: HostTextOut| -> Result<(Vec<f32>, Vec<i32>)> {
        let job = &jobs[j];
        let eng = cpu_lane.context("no CPU acoustic engine")?.engine()?;
        out.check()?;
        let shared = out.shared.as_ref().context("CPU acoustic lane: the F0/N BiLSTM output is missing")?;
        let audio = eng
            .acoustic_host(shared, &out.asr, out.frames, &job.cpu.ref_s, &chunk_noise(seed, job.k))
            .with_context(|| format!("line {}, chunk {} (CPU acoustic lane)", job.line + 1, job.ci + 1))?;
        ensure!(audio.len() == 600 * out.frames, "CPU acoustic lane: {} samples for {} frames", audio.len(), out.frames);
        Ok((audio, out.pred_dur))
    };
    enum PreparedPayload {
        F32 { xpre: Vec<f32>, har: Vec<f32> },
        F16Activated { xpre: Vec<u16>, har: Vec<u16> },
        #[allow(dead_code)]
        F16XpreF32Har { xpre: Vec<u16>, har: Vec<f32> },
        F16XpreF0GpuHar { xpre: Vec<u16>, f0: Vec<f32>, seed: u64 },
    }
    struct PreparedAne {
        payload: PreparedPayload,
        frames: usize,
        rows_needed: usize,
        pred_dur: Vec<i32>,
    }
    let exec_workers = if ane_lane.is_some_and(|a| a.engine.is_fft() && a.buckets.len() == 1)
        && std::env::var("KOKORO_ANE_EXEC_WORKERS").is_ok_and(|v| v == "2")
    {
        2
    } else {
        1
    };
    // Prep strategy:
    //   - `KOKORO_ANE_PREP_GPU=1`: all prep workers use MLX GPU `prepare_ane_gpu`.
    //   - `KOKORO_ANE_PREP_GPU=0`: all prep workers use CPU `prepare_ane_st`.
    //   - `KOKORO_ANE_PREP_GPU=mix` (or default when `exec_workers >= 2 && !has_gpu_jobs`):
    //     worker 0 runs MLX GPU prep while workers 1..N run CPU `prepare_ane_st`, keeping both
    //     ANE workers 100% saturated without GPU prep stalling behind 2 concurrent ANE buckets!
    let prep_gpu_count: usize = match std::env::var("KOKORO_ANE_PREP_GPU").as_deref() {
        Ok("1") => usize::MAX,
        Ok("0") => 0,
        Ok("mix") => 1,
        Ok(s) => s.parse().unwrap_or(if !has_gpu_jobs { 1 } else { 0 }),
        _ => if ane_lane.is_some_and(|a| a.engine.frontend_has_f0n()) {
            0 // 11-block ANE Front v2 + pure NEON source+STFT: 0% GPU, 0% CPU SME!
        } else if !has_gpu_jobs {
            if exec_workers >= 2 { 1 } else { usize::MAX }
        } else {
            0
        },
    };
    let ane_cpu_lane = opt.cpu_lane;
    let run_ane_prep = |pw: usize, j: usize, out: HostTextOut| -> Result<AnePrep<PreparedAne, HostTextOut>> {
        let job = &jobs[j];
        let al = ane_lane.context("no ANE lane")?;
        out.check()?;
        let valid_xpre = 2 * out.frames;
        let max_bucket = al.buckets.iter().copied().max().unwrap_or(0);
        let fits = al.engine.bucket_for_in(valid_xpre, &al.buckets).is_some()
            || (max_bucket > 0 && valid_xpre <= max_bucket * al.engine.core());
        if fits {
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
            let payload = if use_ane_front_f0n && pw >= prep_gpu_count {
                // 11-block ANE Front v2 -> GPU source+STFT inside cbPrep
                let shared = out.shared.as_ref().unwrap();
                let (xpre, f0) = al
                    .engine
                    .run_frontend_f0n(&out.asr, shared, &job.cpu.ref_s, out.frames)
                    .with_context(|| format!("line {}, chunk {} (ANE frontend_f0n)", job.line + 1, job.ci + 1))?;
                let u_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(job.k as u64);
                PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed: u_seed }
            } else if pw < prep_gpu_count {
                if use_ane_front_n {
                    // Exact-FP32 GPU f0_only (3 blocks!) + 8-block N-only ANE frontend + Metal GPU source+STFT!
                    let f0 = acoustic
                        .prepare_f0_only_batch(&[(&out, &job.cpu.ref_s)])
                        .with_context(|| format!("line {}, chunk {} (ANE GPU f0_only prep)", job.line + 1, job.ci + 1))?
                        .pop()
                        .unwrap();
                    let shared = out.shared.as_ref().unwrap();
                    let xpre = al
                        .engine
                        .run_frontend_n_only(&out.asr, shared, &f0, &job.cpu.ref_s, out.frames)
                        .with_context(|| format!("line {}, chunk {} (ANE frontend_n_only)", job.line + 1, job.ci + 1))?;
                    let u_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(job.k as u64);
                    PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed: u_seed }
                } else if use_ane_front {
                    // Exact-FP32 GPU f0n_only + 5-block ANE frontend + Metal GPU source+STFT in cbPrep!
                    let mut res = acoustic
                        .prepare_f0n_only_batch(&[(&out, &job.cpu.ref_s)])
                        .with_context(|| format!("line {}, chunk {} (ANE GPU f0n prep)", job.line + 1, job.ci + 1))?;
                    let (f0, n) = res.pop().unwrap();
                    let xpre = al
                        .engine
                        .run_frontend(&out.asr, &f0, &n, &job.cpu.ref_s[..128], out.frames)
                        .with_context(|| format!("line {}, chunk {} (ANE frontend)", job.line + 1, job.ci + 1))?;
                    let u_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(job.k as u64);
                    PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed: u_seed }
                } else if al.engine.is_fft() {
                    let noise = chunk_noise(seed, job.k);
                    let mut res = acoustic
                        .prepare_ane_gpu_batch_f16(&[(&out, &job.cpu.ref_s, &noise)])
                        .with_context(|| format!("line {}, chunk {} (ANE GPU f16 prep)", job.line + 1, job.ci + 1))?;
                    let (xpre, har) = res.pop().unwrap();
                    PreparedPayload::F16Activated { xpre, har }
                } else {
                    let (xpre, har) = acoustic
                        .prepare_ane_gpu(&out, &job.cpu.ref_s, &chunk_noise(seed, job.k))
                        .with_context(|| format!("line {}, chunk {} (ANE GPU prep)", job.line + 1, job.ci + 1))?;
                    PreparedPayload::F32 { xpre, har }
                }
            } else {
                let eng = ane_cpu_lane.context("ANE lane requires CPU host weights for frontend prep")?.engine()?;
                let shared = out.shared.as_ref().context("ANE acoustic lane: the F0/N BiLSTM output is missing")?;
                if use_ane_front_n {
                    // Exact-FP32 CPU f0_only_st (3 blocks — half SME!) + 8-block N-only ANE frontend + Metal GPU source+STFT!
                    let f0 = eng
                        .f0_only_st(shared, out.frames, &job.cpu.ref_s)
                        .with_context(|| format!("line {}, chunk {} (ANE CPU f0_only prep)", job.line + 1, job.ci + 1))?;
                    let xpre = al
                        .engine
                        .run_frontend_n_only(&out.asr, shared, &f0, &job.cpu.ref_s, out.frames)
                        .with_context(|| format!("line {}, chunk {} (ANE frontend_n_only)", job.line + 1, job.ci + 1))?;
                    let u_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(job.k as u64);
                    PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed: u_seed }
                } else if use_ane_front {
                    // Exact-FP32 CPU f0n_st + 5-block ANE frontend + Metal GPU source+STFT in cbPrep (0% MLX GPU, 0% CPU source!)
                    let (f0, n) = eng
                        .f0n_st(shared, out.frames, &job.cpu.ref_s)
                        .with_context(|| format!("line {}, chunk {} (ANE CPU f0n prep)", job.line + 1, job.ci + 1))?;
                    let xpre = al
                        .engine
                        .run_frontend(&out.asr, &f0, &n, &job.cpu.ref_s[..128], out.frames)
                        .with_context(|| format!("line {}, chunk {} (ANE frontend)", job.line + 1, job.ci + 1))?;
                    let u_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(job.k as u64);
                    PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed: u_seed }
                } else {
                    let (xpre, har) = eng
                        .prepare_ane_st(shared, &out.asr, out.frames, &job.cpu.ref_s, &chunk_noise(seed, job.k))
                        .with_context(|| format!("line {}, chunk {} (ANE prep)", job.line + 1, job.ci + 1))?;
                    PreparedPayload::F32 { xpre, har }
                }
            };
            let rows_needed = al.engine.rows_needed(out.frames);
            Ok(AnePrep::Ready(PreparedAne { payload, frames: out.frames, rows_needed, pred_dur: out.pred_dur }))
        } else {
            Ok(AnePrep::RerouteGpu(out))
        }
    };
    let run_ane_prep_batch = |_pw: usize, batch: Vec<(usize, HostTextOut)>| -> Result<Vec<(usize, AnePrep<PreparedAne, HostTextOut>)>> {
        let al = ane_lane.context("no ANE lane")?;
        if !al.engine.is_fft() {
            let mut out = Vec::with_capacity(batch.len());
            for (j, o) in batch {
                out.push((j, run_ane_prep(_pw, j, o)?));
            }
            return Ok(out);
        }
        let max_bucket = al.buckets.iter().copied().max().unwrap_or(0);
        let mut results: Vec<Option<(usize, AnePrep<PreparedAne, HostTextOut>)>> = (0..batch.len()).map(|_| None).collect();
        let mut fit_indices: Vec<usize> = Vec::with_capacity(batch.len());
        let mut fit_jobs: Vec<(usize, HostTextOut, kokoro_mlx::istftnet::Noise)> = Vec::with_capacity(batch.len());
        for (idx, (j, out)) in batch.into_iter().enumerate() {
            out.check()?;
            let valid_xpre = 2 * out.frames;
            let fits = al.engine.bucket_for_in(valid_xpre, &al.buckets).is_some()
                || (max_bucket > 0 && valid_xpre <= max_bucket * al.engine.core());
            if fits {
                let noise = chunk_noise(seed, jobs[j].k);
                fit_indices.push(idx);
                fit_jobs.push((j, out, noise));
            } else {
                results[idx] = Some((j, AnePrep::RerouteGpu(out)));
            }
        }
        if !fit_jobs.is_empty() {
            let refs: Vec<(&HostTextOut, &[f32], &kokoro_mlx::istftnet::Noise)> = fit_jobs
                .iter()
                .map(|(j, out, noise)| (out, jobs[*j].cpu.ref_s.as_slice(), noise))
                .collect();
            let all_front_n = al.engine.frontend_has_n_only()
                && fit_jobs.iter().all(|(_, o, _)| o.frames <= al.engine.frontend_max_frames() && o.shared.is_some());
            let all_front = al.engine.has_frontend()
                && fit_jobs.iter().all(|(_, o, _)| o.frames <= al.engine.frontend_max_frames());
            if all_front_n {
                let f0_refs: Vec<(&HostTextOut, &[f32])> = fit_jobs
                    .iter()
                    .map(|(j, out, _)| (out, jobs[*j].cpu.ref_s.as_slice()))
                    .collect();
                let f0s = acoustic.prepare_f0_only_batch(&f0_refs)?;
                for ((idx, (j, out, _)), f0) in fit_indices.into_iter().zip(fit_jobs.into_iter()).zip(f0s.into_iter()) {
                    let shared = out.shared.as_ref().unwrap();
                    let xpre = al.engine.run_frontend_n_only(&out.asr, shared, &f0, &jobs[j].cpu.ref_s, out.frames)?;
                    let u_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(jobs[j].k as u64);
                    let rows_needed = al.engine.rows_needed(out.frames);
                    results[idx] = Some((
                        j,
                        AnePrep::Ready(PreparedAne {
                            payload: PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed: u_seed },
                            frames: out.frames,
                            rows_needed,
                            pred_dur: out.pred_dur,
                        }),
                    ));
                }
            } else if all_front {
                let f0n_refs: Vec<(&HostTextOut, &[f32])> = fit_jobs
                    .iter()
                    .map(|(j, out, _)| (out, jobs[*j].cpu.ref_s.as_slice()))
                    .collect();
                let f0ns = acoustic.prepare_f0n_only_batch(&f0n_refs)?;
                for ((idx, (j, out, _)), (f0, n)) in fit_indices.into_iter().zip(fit_jobs.into_iter()).zip(f0ns.into_iter()) {
                    let xpre = al.engine.run_frontend(&out.asr, &f0, &n, &jobs[j].cpu.ref_s[..128], out.frames)?;
                    let u_seed = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(jobs[j].k as u64);
                    let rows_needed = al.engine.rows_needed(out.frames);
                    results[idx] = Some((
                        j,
                        AnePrep::Ready(PreparedAne {
                            payload: PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed: u_seed },
                            frames: out.frames,
                            rows_needed,
                            pred_dur: out.pred_dur,
                        }),
                    ));
                }
            } else {
                let prepped = acoustic.prepare_ane_gpu_batch_f16(&refs)?;
                for ((idx, (j, out, _)), (xpre, har)) in fit_indices.into_iter().zip(fit_jobs.into_iter()).zip(prepped.into_iter()) {
                    let rows_needed = al.engine.rows_needed(out.frames);
                    results[idx] = Some((
                        j,
                        AnePrep::Ready(PreparedAne {
                            payload: PreparedPayload::F16Activated { xpre, har },
                            frames: out.frames,
                            rows_needed,
                            pred_dur: out.pred_dur,
                        }),
                    ));
                }
            }
        }
        Ok(results.into_iter().map(|x| x.unwrap()).collect())
    };
    let ane_item_rows = |p: &PreparedAne| -> usize { p.rows_needed };
    let run_ane_exec_batch = |batch: Vec<(usize, PreparedAne)>| -> Result<Vec<(usize, (Vec<f32>, Vec<i32>))>> {
        let al = ane_lane.context("no ANE lane")?;
        let mut total_rows = 0usize;
        let mut items_meta: Vec<(usize, PreparedPayload, usize, Vec<i32>)> = Vec::with_capacity(batch.len());
        for (j, p) in batch {
            total_rows += p.rows_needed;
            items_meta.push((j, p.payload, p.frames, p.pred_dur));
        }
        let n_items = items_meta.len();
        let bucket = al
            .buckets
            .iter()
            .copied()
            .filter(|&r| r >= total_rows && al.engine.rows().contains(&r) && n_items <= al.engine.max_utts(r))
            .min()
            .with_context(|| format!("no allowed ANE bucket in {:?} holds {total_rows} rows / {n_items} items", al.buckets))?;
        let lin_src: Option<(Vec<f32>, f32)> = if items_meta.iter().any(|(_, p, _, _)| matches!(p, PreparedPayload::F16XpreF0GpuHar { .. })) {
            let eng = ane_cpu_lane.context("ANE GPU source requires CPU host weights for l_linear")?.engine()?;
            let (lw, lb) = eng.source_linear();
            Some((lw.to_vec(), lb))
        } else {
            None
        };
        let packed_inputs: Vec<kokoro_mlx::ane::PackedAneInputEx<'_>> = items_meta
            .iter()
            .map(|(j, payload, frames, _)| kokoro_mlx::ane::PackedAneInputEx {
                payload: match payload {
                    PreparedPayload::F32 { xpre, har } => kokoro_mlx::ane::PackedAnePayload::F32 { xpre_nlc: xpre, har_nlc: har },
                    PreparedPayload::F16Activated { xpre, har } => kokoro_mlx::ane::PackedAnePayload::F16Activated { xpre_f16: xpre, har_f16: har },
                    PreparedPayload::F16XpreF32Har { xpre, har } => kokoro_mlx::ane::PackedAnePayload::F16XpreF32Har { xpre_f16: xpre, har_nlc: har },
                    PreparedPayload::F16XpreF0GpuHar { xpre, f0, seed } => {
                        let (ref lw, lb) = *lin_src.as_ref().unwrap();
                        kokoro_mlx::ane::PackedAnePayload::F16XpreF0GpuHar {
                            xpre_f16: xpre,
                            f0,
                            lin_w9: lw,
                            lin_b: lb,
                            seed: *seed,
                        }
                    }
                },
                frames: *frames,
                style128: &jobs[*j].cpu.ref_s[..128],
            })
            .collect();
        let audios = al
            .engine
            .synthesize_packed_ex(bucket, &packed_inputs)
            .with_context(|| format!("ANE packed batch (r={bucket}, n={})", packed_inputs.len()))?;
        ensure!(audios.len() == items_meta.len(), "ANE synthesize_packed_ex returned {} audios for {} items", audios.len(), items_meta.len());
        let mut results = Vec::with_capacity(items_meta.len());
        for ((j, _, frames, pred_dur), audio) in items_meta.into_iter().zip(audios.into_iter()) {
            ensure!(audio.len() == 600 * frames, "ANE acoustic lane: {} samples for {} frames", audio.len(), frames);
            results.push((j, (audio, pred_dur)));
        }
        Ok(results)
    };
    let mut slots: Vec<Option<Collected>> = (0..jobs.len()).map(|_| None).collect();
    let mut streamed_samples: Vec<usize> = vec![0; n_lines];
    let mut streamed_clipped = 0usize;
    let mut streamed_text_s = 0.0f64;
    let mut streamed_acoustic_s = 0.0f64;
    let mut encode = Duration::ZERO;
    let streaming = on_line.is_some();
    let mut collect = |j: usize, (audio, pred_dur): (Vec<f32>, Vec<i32>), text_s: f64, acoustic_s: f64| -> Result<()> {
        ensure!(slots[j].is_none(), "collector received duplicate result for job {j}");
        let te = Instant::now();
        let mut pcm = Vec::with_capacity(audio.len() * 2);
        let clipped = wav::encode_pcm16(&audio, &mut pcm).with_context(|| format!("line {}, chunk {}", jobs[j].line + 1, jobs[j].ci + 1))?;
        encode += te.elapsed();
        slots[j] = Some(Collected { pcm, clipped, samples: audio.len(), pred_dur, text_s, acoustic_s });
        if let Some(cb) = on_line.as_deref_mut() {
            let line_idx = jobs[j].line;
            line_left[line_idx] -= 1;
            if line_left[line_idx] == 0 {
                let range = line_ranges[line_idx].clone();
                let mut parts = Vec::with_capacity(range.len());
                let mut samples = 0usize;
                for idx in range {
                    let a = slots[idx].take().with_context(|| format!("line {} missing chunk slot {idx}", line_idx + 1))?;
                    samples += a.samples;
                    streamed_clipped += a.clipped;
                    streamed_text_s += a.text_s;
                    streamed_acoustic_s += a.acoustic_s;
                    parts.push(a.pcm);
                }
                streamed_samples[line_idx] = samples;
                cb(line_idx, &parts, samples)?;
            }
        }
        Ok(())
    };
    let mut ps = run_core(
        &so,
        t0,
        Plan { order: &order, batches: &batches, weights: &weights, cpu: &lanes, ane: &ane_lanes },
        if frames > 0 { Some(&warm) } else { None },
        &text,
        &run_acoustic,
        if cpu_lane.is_some() && !throughput_hybrid { Some(&run_cpu_acoustic) } else { None },
        if has_ane_jobs {
            let max_items = ane_lane
                .map(|a| a.engine.max_utts(ane_pack_cap))
                .unwrap_or(1)
                .min(16);
            let default_prep = if prep_gpu_count == usize::MAX {
                1
            } else if prep_gpu_count > 0 && exec_workers >= 2 {
                3 // 1 GPU prep + 2 CPU prep workers
            } else if ane_pack_cap >= 100 {
                4
            } else {
                2
            };
            Some(AneLaneFns {
                prep: &run_ane_prep,
                prep_batch: Some(&run_ane_prep_batch),
                exec_batch: &run_ane_exec_batch,
                item_rows: &ane_item_rows,
                pack_cap: ane_pack_cap,
                max_items,
                default_prep,
                prep_gpu_count,
                exec_workers,
            })
        } else {
            None
        },
        &mut collect,
        Hooks::default(),
    )?;
    ps.jobs_ready_s = jobs_ready_s;
    ps.cpu_acoustic_samples = slots.iter().zip(&lanes).filter(|(_, &c)| c).map(|(a, _)| a.as_ref().map_or(0, |a| a.samples)).sum();
    ps.ane_acoustic_samples = slots.iter().zip(&ane_lanes).filter(|(_, &c)| c).map(|(a, _)| a.as_ref().map_or(0, |a| a.samples)).sum();
    // CPU-lane hardware counters (`KOKORO_CPU_DIAG=1`, round 5 diagnostics)
    if cpu_lane.is_some() {
        if let Some(r) = kokoro_mlx::cpu_vocoder::diag_report() {
            eprint!("{r}");
        }
    }

    // 3. Line order: PCM, per-line stats and WAVs, dump records.
    if streaming {
        for (i, lc) in lines.iter().enumerate() {
            r.frontend_cpu += lc.g2p;
            r.samples += streamed_samples[i];
            r.chunks += lc.phonemes.len();
        }
        r.clipped = streamed_clipped;
        r.text_side = Duration::from_secs_f64(streamed_text_s);
        r.acoustic = Duration::from_secs_f64(streamed_acoustic_s);
        r.encode = encode;
        ps.collector_encode_s = encode.as_secs_f64();
        ps.done_s = secs(Instant::now());
        r.pipeline = Some(ps);
        return Ok(r);
    }
    let mut ji = 0;
    for (i, lc) in lines.iter().enumerate() {
        let mut st = LineStat { line: i, chunks: lc.phonemes.len(), g2p_s: lc.g2p.as_secs_f64(), ..Default::default() };
        r.frontend_cpu += lc.g2p;
        let mut dump_chunks = vec![];
        let first_part = r.pcm.len();
        for ci in 0..lc.phonemes.len() {
            let a = slots[ji].take().with_context(|| format!("line {}, chunk {}: no audio", i + 1, ci + 1))?;
            debug_assert_eq!((jobs[ji].line, jobs[ji].ci), (i, ci));
            ji += 1;
            st.text_side_s += a.text_s;
            st.acoustic_s += a.acoustic_s;
            st.samples += a.samples;
            r.clipped += a.clipped;
            if opt.record_dump {
                dump_chunks.push(serde_json::json!({
                    "graphemes": lc.graphemes.get(ci).cloned().unwrap_or_default(),
                    "phonemes": lc.phonemes[ci], "samples": a.samples, "pred_dur": a.pred_dur,
                }));
            }
            r.pcm.push(a.pcm);
        }
        st.model_s = st.text_side_s + st.acoustic_s;
        r.text_side += Duration::from_secs_f64(st.text_side_s);
        r.acoustic += Duration::from_secs_f64(st.acoustic_s);
        if let Some(dir) = opt.per_line_dir {
            write_line_wav(dir, i, &r.pcm[first_part..])?;
        }
        if opt.record_dump {
            r.dump.push(serde_json::json!({
                "line": i, "text": opt.texts.and_then(|t| t.get(i)).cloned().unwrap_or_default(),
                "n_chunks": lc.phonemes.len(), "chunks": dump_chunks,
            }));
        }
        r.samples += st.samples;
        r.chunks += st.chunks;
        r.per_line.push(st);
    }
    r.encode = encode;
    ps.collector_encode_s = encode.as_secs_f64();
    ps.done_s = secs(Instant::now());
    r.pipeline = Some(ps);
    Ok(r)
}

pub fn per_line_path(dir: &Path, i: usize) -> PathBuf {
    dir.join(format!("line_{i:04}.wav"))
}

/// Read a phoneme dump in the format of `bench/baseline_torch.py --dump-phonemes` (one JSON
/// object per line: `{"line", "text", "chunks": [{"phonemes", "graphemes", ...}]}`).
pub fn read_phoneme_jsonl(path: &Path) -> Result<(Vec<String>, Vec<LineChunks>)> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut rows: Vec<(usize, String, LineChunks)> = vec![];
    for (n, l) in text.lines().enumerate().filter(|(_, l)| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(l).with_context(|| format!("{}:{}", path.display(), n + 1))?;
        let idx = v["line"].as_u64().map(|x| x as usize).unwrap_or(rows.len());
        let mut lc = LineChunks::default();
        for c in v["chunks"].as_array().with_context(|| format!("{}:{}: no 'chunks'", path.display(), n + 1))? {
            lc.phonemes.push(c["phonemes"].as_str().context("chunk without 'phonemes'")?.to_string());
            lc.graphemes.push(c["graphemes"].as_str().unwrap_or("").to_string());
        }
        rows.push((idx, v["text"].as_str().unwrap_or("").to_string(), lc));
    }
    rows.sort_by_key(|r| r.0);
    for (want, r) in rows.iter().enumerate() {
        anyhow::ensure!(r.0 == want, "{}: line numbers are not 0..n (missing line {want})", path.display());
    }
    Ok(rows.into_iter().map(|(_, t, lc)| (t, lc)).unzip())
}

/// Corpus lines exactly as the benchmark scripts read them: split on `\n`, one trailing empty
/// line dropped; empty lines inside the file are kept (they produce no audio).
pub fn read_corpus(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut lines: Vec<String> = text.split('\n').map(str::to_string).collect();
    if lines.last().is_some_and(|l| l.is_empty()) {
        lines.pop();
    }
    Ok(lines)
}

#[cfg(test)]
mod tests {
    //! Fault injection for the pipeline core: every failure must end the pass promptly with an
    //! error (a hang fails the test through the timeout).
    use super::*;
    use std::sync::mpsc::RecvTimeoutError;

    #[derive(Clone, Copy, PartialEq, Debug)]
    enum Fault {
        None,
        Panic,
        Error,
    }

    #[derive(Clone, Copy)]
    struct Case {
        warm: Option<Fault>,
        /// fault on this text batch
        text: Option<(usize, Fault)>,
        /// fault on this job's acoustic call (`usize::MAX` = every call)
        acoustic: Option<(usize, Fault)>,
        collect_err_at: Option<usize>,
        spawn: Option<&'static str>,
        acoustic_threads: usize,
        text_threads: usize,
        /// every third job takes the CPU lane
        cpu_lane: bool,
        /// every fourth job (not CPU) takes the ANE lane (or every job if `ane_all`)
        ane_lane: bool,
        ane_all: bool,
        ane_exec_workers: usize,
        /// fault on this job's ANE prep call
        ane_prep: Option<(usize, Fault)>,
    }

    const OK: Case = Case {
        warm: Some(Fault::None),
        text: None,
        acoustic: None,
        collect_err_at: None,
        spawn: None,
        acoustic_threads: 2,
        text_threads: 1,
        cpu_lane: false,
        ane_lane: false,
        ane_all: false,
        ane_exec_workers: 1,
        ane_prep: None,
    };

    fn fault(f: Fault, what: &str) -> Result<()> {
        match f {
            Fault::None => Ok(()),
            Fault::Panic => panic!("injected panic in {what}"),
            Fault::Error => bail!("injected error in {what}"),
        }
    }

    /// Run 40 jobs through a queue of 1 (so text workers block on sends) under `c`; returns the
    /// collected job ids or the error, failing the test if the pass does not end within 20 s.
    fn run(c: Case) -> Result<Vec<usize>> {
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let n = 40;
            let order: Vec<usize> = (0..n).collect();
            let batches = ramp_batches(n, 4);
            let weights = vec![1; n];
            let so = SchedOptions { acoustic_threads: c.acoustic_threads, text_threads: c.text_threads, queue: 1, max_batch: 4, ..Default::default() };
            let warm = move || fault(c.warm.unwrap_or(Fault::None), "warm-up");
            let calls = AtomicUsize::new(0);
            let text = |idx: &[usize]| -> Result<Vec<usize>> {
                let b = calls.fetch_add(1, Ordering::SeqCst);
                if let Some((at, f)) = c.text {
                    if at == b {
                        fault(f, "text side")?;
                    }
                }
                Ok(idx.to_vec())
            };
            let acoustic = |j: usize, o: usize| -> Result<usize> {
                assert_eq!(j, o);
                std::thread::sleep(Duration::from_millis(1));
                if let Some((at, f)) = c.acoustic {
                    if at == j || at == usize::MAX {
                        fault(f, "acoustic side")?;
                    }
                }
                Ok(j)
            };
            let mut got = vec![];
            let mut collect = |j: usize, r: usize, _: f64, _: f64| -> Result<()> {
                assert_eq!(j, r);
                if c.collect_err_at == Some(got.len()) {
                    bail!("injected error in collector");
                }
                got.push(j);
                Ok(())
            };
            let warm_ref: Option<&(dyn Fn() -> Result<()> + Sync)> = if c.warm.is_some() { Some(&warm) } else { None };
            let lanes: Vec<bool> = (0..n).map(|j| c.cpu_lane && j % 3 == 0).collect();
            let ane_lanes: Vec<bool> = (0..n).map(|j| c.ane_lane && !lanes[j] && (c.ane_all || j % 4 == 0)).collect();
            let cpu_ref: Option<&(dyn Fn(usize, usize) -> Result<usize> + Sync)> = if c.cpu_lane { Some(&acoustic) } else { None };
            let ane_prep_fn = |_pw: usize, j: usize, o: usize| -> Result<AnePrep<usize, usize>> {
                assert_eq!(j, o);
                if let Some((at, f)) = c.ane_prep {
                    if at == j || at == usize::MAX {
                        fault(f, "ANE prep")?;
                    }
                }
                Ok(AnePrep::Ready(j))
            };
            let ane_exec_batch = |batch: Vec<(usize, usize)>| -> Result<Vec<(usize, usize)>> {
                let mut out = Vec::with_capacity(batch.len());
                for (j, o) in batch {
                    out.push((j, acoustic(j, o)?));
                }
                Ok(out)
            };
            let ane_rows_fn = |_: &usize| -> usize { 2 };
            let ane_fns = if c.ane_lane {
                Some(AneLaneFns { prep: &ane_prep_fn, prep_batch: None, exec_batch: &ane_exec_batch, item_rows: &ane_rows_fn, pack_cap: 10, max_items: 10, default_prep: 1, prep_gpu_count: 0, exec_workers: c.ane_exec_workers })
            } else {
                None
            };
            let r = run_core::<usize, usize, usize>(
                &so,
                Instant::now(),
                Plan { order: &order, batches: &batches, weights: &weights, cpu: &lanes, ane: &ane_lanes },
                warm_ref,
                &text,
                &acoustic,
                cpu_ref,
                ane_fns,
                &mut collect,
                Hooks { fail_spawn: c.spawn },
            );
            let _ = tx.send(r.map(|_| got));
        });
        match rx.recv_timeout(Duration::from_secs(20)) {
            Ok(r) => r,
            Err(RecvTimeoutError::Timeout) => panic!("the pass hung"),
            Err(RecvTimeoutError::Disconnected) => panic!("the pass panicked instead of returning an error"),
        }
    }

    fn err(c: Case, want: &str) {
        let e = run(c).expect_err("the pass should fail");
        let msg = format!("{e:#}");
        assert!(msg.contains(want), "error {msg:?} does not mention {want:?}");
    }

    #[test]
    fn completes_without_faults() {
        for c in [
            OK,
            Case { warm: None, ..OK },
            Case { acoustic_threads: 3, text_threads: 2, ..OK },
            Case { cpu_lane: true, ..OK },
            Case { cpu_lane: true, warm: None, text_threads: 2, ..OK },
            Case { ane_lane: true, ..OK },
            Case { ane_lane: true, cpu_lane: true, text_threads: 2, ..OK },
        ] {
            let mut got = run(c).unwrap();
            got.sort();
            assert_eq!(got, (0..40).collect::<Vec<_>>());
        }
    }

    #[test]
    fn ane_lane_failure_ends_the_pass() {
        let c = Case { ane_lane: true, ..OK };
        // job 4 takes the ANE lane (every fourth job does)
        err(Case { ane_prep: Some((4, Fault::Panic)), ..c }, "ANE prep panicked");
        err(Case { ane_prep: Some((4, Fault::Error)), ..c }, "injected error in ANE prep");
        err(Case { acoustic: Some((4, Fault::Panic)), ..c }, "ANE acoustic lane panicked");
        err(Case { acoustic: Some((4, Fault::Error)), ..c }, "injected error in acoustic side");
        err(Case { spawn: Some("kokoro-ane-prep"), ..c }, "injected failure");
        err(Case { spawn: Some("kokoro-ane-exec"), ..c }, "injected failure");
    }

    #[test]
    fn ane_two_worker_failure_ends_the_pass() {
        // Route all 40 jobs (8 packed batches of 5) through the 2-worker ANE executor so
        // the packer exercises backpressure on the 2-slot batch queue.
        let c = Case { ane_lane: true, ane_all: true, ane_exec_workers: 2, ..OK };
        let mut got = run(c).unwrap();
        got.sort();
        assert_eq!(got, (0..40).collect::<Vec<_>>());
        err(Case { acoustic: Some((0, Fault::Error)), ..c }, "injected error in acoustic side");
        err(Case { acoustic: Some((usize::MAX, Fault::Error)), ..c }, "injected error in acoustic side");
        err(Case { acoustic: Some((0, Fault::Panic)), ..c }, "ANE acoustic worker panicked");
        err(Case { acoustic: Some((usize::MAX, Fault::Panic)), ..c }, "ANE acoustic worker panicked");
        err(Case { spawn: Some("kokoro-ane-exec-w0"), ..c }, "spawning kokoro-ane-exec-w0");
        err(Case { spawn: Some("kokoro-ane-exec-w"), ..c }, "spawning kokoro-ane-exec-w");
    }

    #[test]
    fn ane_lanes_and_interleave_invariants() {
        let tokens: Vec<usize> = (0..60).map(|i| 10 + (i * 41) % 240).collect();
        let lanes = lanes_for_all(&tokens, None, Some((0.75, 60, 90.0)));
        assert_eq!(lanes, lanes_for_all(&tokens, None, Some((0.75, 60, 90.0))));
        // Short chunks (< min_tokens) must stay off the ANE
        for (j, &l) in lanes.iter().enumerate() {
            if tokens[j] < 60 {
                assert_eq!(l, Lane::Gpu, "short job {j} ({} tok) routed to ANE", tokens[j]);
            }
        }
        assert!(lanes.iter().any(|&l| l == Lane::Ane), "long jobs should use ANE");
        let mut order: Vec<usize> = (0..tokens.len()).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(tokens[j]));
        let interleaved = interleave_ane_order(&order, &lanes);
        assert_eq!(interleaved.len(), order.len());
        // Starts with GPU jobs so GPU never starves during ANE warmup
        assert_eq!(lanes[interleaved[0]], Lane::Gpu);
        // Preserves longest-first order within the ANE lane (so r=10 runs before r=6)
        let ane_toks: Vec<usize> = interleaved.iter().copied().filter(|&j| lanes[j] == Lane::Ane).map(|j| tokens[j]).collect();
        assert!(ane_toks.windows(2).all(|w| w[0] >= w[1]));
    }

    #[test]
    fn warm_up_failure_ends_the_pass() {
        err(Case { warm: Some(Fault::Panic), ..OK }, "acoustic warm-up panicked: injected panic in warm-up");
        err(Case { warm: Some(Fault::Error), ..OK }, "injected error in warm-up");
    }

    #[test]
    fn text_failure_ends_the_pass() {
        for b in [0, 3] {
            err(Case { text: Some((b, Fault::Panic)), ..OK }, "text side panicked");
            err(Case { text: Some((b, Fault::Error)), ..OK }, "injected error in text side");
            err(Case { text: Some((b, Fault::Error)), text_threads: 2, ..OK }, "injected error in text side");
        }
    }

    #[test]
    fn acoustic_failure_ends_the_pass() {
        for warm in [Some(Fault::None), None] {
            // every consumer dies: blocked text senders must be released
            err(Case { warm, acoustic: Some((usize::MAX, Fault::Panic)), ..OK }, "acoustic side panicked");
            err(Case { warm, acoustic: Some((usize::MAX, Fault::Error)), ..OK }, "injected error in acoustic side");
            // one job fails (the first one: the gate opener when there is no warm-up)
            err(Case { warm, acoustic: Some((0, Fault::Panic)), ..OK }, "acoustic side panicked");
            err(Case { warm, acoustic: Some((17, Fault::Error)), ..OK }, "injected error in acoustic side");
        }
    }

    #[test]
    fn cpu_lane_failure_ends_the_pass() {
        let c = Case { cpu_lane: true, ..OK };
        // job 3 takes the CPU lane (every third job does)
        err(Case { acoustic: Some((3, Fault::Panic)), ..c }, "CPU acoustic lane panicked");
        err(Case { acoustic: Some((3, Fault::Error)), ..c }, "injected error in acoustic side");
        err(Case { acoustic: Some((usize::MAX, Fault::Error)), ..c }, "injected error in acoustic side");
        err(Case { spawn: Some("kokoro-acoustic-cpu"), ..c }, "injected failure");
    }

    #[test]
    fn lanes_are_a_pure_function_of_the_jobs() {
        let tokens: Vec<usize> = (0..50).map(|i| 5 + (i * 37) % 200).collect();
        let mut order: Vec<usize> = (0..50).collect();
        order.sort_by_key(|&j| std::cmp::Reverse(tokens[j]));
        let a = assign_lanes(&order, &tokens, 3.0);
        assert_eq!(a, assign_lanes(&order, &tokens, 3.0));
        let cpu: usize = (0..50).filter(|&j| a[j]).map(|j| tokens[j] + 8).sum();
        let all: usize = tokens.iter().map(|t| t + 8).sum();
        // about 1 / (1 + ratio) of the work goes to the CPU lane
        assert!((cpu as f64 / all as f64 - 0.25).abs() < 0.05, "{cpu} of {all}");
        assert!(!a[order[0]], "the first job goes to the GPU");
        assert!(assign_lanes(&order, &tokens, 1e9).iter().all(|&c| !c));
        // the canonical order is the longest-first issue order; any other gives the same lanes
        assert_eq!(lanes_for(&tokens, 3.0), a);
    }

    #[test]
    fn collector_failure_ends_the_pass() {
        err(Case { collect_err_at: Some(5), ..OK }, "injected error in collector");
    }

    #[test]
    fn spawn_failure_ends_the_pass() {
        err(Case { spawn: Some("kokoro-acoustic-warm"), ..OK }, "spawning kokoro-acoustic-warm");
        err(Case { spawn: Some("kokoro-text"), ..OK }, "spawning kokoro-text-0");
        // no consumer at all while the text worker fills the queue
        err(Case { spawn: Some("kokoro-acoustic-"), warm: None, ..OK }, "spawning kokoro-acoustic-0");
        err(Case { spawn: Some("kokoro-acoustic-1"), ..OK }, "spawning kokoro-acoustic-1");
    }
}
