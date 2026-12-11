//! The whole model: `KModel.forward_with_tokens` + the per-chunk part of `KPipeline` (voice row
//! selection, speed, context-length check), composed from the text side (`duration.rs`), the F0/N
//! predictor (`f0n.rs`) and the decoder (`decoder.rs`).
//!
//! Synthesis is split into explicit stages so that a scheduler can drive them separately later
//! (e.g. batch the text side over many utterances, then run the acoustic side per utterance):
//!
//! ```text
//! phonemes ──prepare──▶ Utterance{ids, style_row} ──text_side──▶ TextSideOutput ──acoustic──▶ audio
//! ```
//!
//! `Kokoro::synthesize` runs all three for one utterance (batch 1, exactly like upstream).
//! `Kokoro::synthesize_cpu` does the same with the CPU text side (`text_cpu.rs`, the path the CLI
//! uses). For throughput, the CLI's scheduler runs `cpu_text` on worker threads and the acoustic
//! side through `SharedAcoustic` on several MLX threads (`crates/kokoro-cli/src/engine.rs`).
//! `Precision::F16` (opt-in, `load_with`) builds the generator's frequency-domain operands in f16.
//!
//! Memory: every utterance has different tensor shapes, so MLX's allocator cache keeps growing
//! with freed buffers of new sizes (peak footprint > 35 GB over Alice ch. 1-3 when uncapped).
//! Long-running callers should cap it, e.g. `mlx_rs::memory::set_cache_limit(1 << 30)` (the CLI
//! does, `--mlx-cache-mb`); that gives ~4 GB peak with no measurable slowdown.

use crate::decoder::{Decoder, Noise};
use crate::duration::{TextSide, TextSideOutput};
use crate::f0n::F0NPredictor;
use crate::text_cpu::{CpuJob, CpuTextOut, CpuTextSide};
use crate::torchpt;
use crate::weights::{self, Weights};
use anyhow::{bail, ensure, Context, Result};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::Array;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const SAMPLE_RATE: u32 = 24_000;
/// Upstream `KPipeline` truncates (and `KModel` asserts) at 510 phonemes per call.
pub const MAX_PHONEMES: usize = 510;
pub const HF_REPO_DIR: &str = "models--hexgrad--Kokoro-82M";
pub const CHECKPOINT: &str = "kokoro-v1_0.pth";

/// The parts of `config.json` the engine uses (the architecture itself is fixed in the layers).
#[derive(Clone, Debug)]
pub struct ModelConfig {
    /// phoneme -> token id (`config['vocab']`)
    pub vocab: HashMap<char, i32>,
    /// `plbert.max_position_embeddings` (= `KModel.context_length`, 512)
    pub context_length: usize,
    pub n_token: usize,
}

impl ModelConfig {
    pub fn from_json(text: &str) -> Result<Self> {
        let v: serde_json::Value = serde_json::from_str(text).context("config.json is not JSON")?;
        let mut vocab = HashMap::new();
        for (k, id) in v["vocab"].as_object().context("config.json: no 'vocab'")? {
            let mut cs = k.chars();
            let (Some(c), None) = (cs.next(), cs.next()) else { bail!("config.json: vocab key {k:?} is not one character") };
            vocab.insert(c, id.as_i64().context("vocab id")? as i32);
        }
        let context_length =
            v["plbert"]["max_position_embeddings"].as_u64().context("config.json: no plbert.max_position_embeddings")? as usize;
        let n_token = v["n_token"].as_u64().context("config.json: no n_token")? as usize;
        Ok(Self { vocab, context_length, n_token })
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Self::from_json(&text).with_context(|| format!("parsing {}", path.display()))
    }

    /// `KModel.forward`: phonemes -> ids, symbols missing from the vocabulary dropped (no pads).
    pub fn tokenize(&self, phonemes: &str) -> Vec<i32> {
        phonemes.chars().filter_map(|c| self.vocab.get(&c).copied()).collect()
    }
}

/// A voice pack `[510, 1, 256]`. Row `n - 1` is the style for an `n`-phoneme utterance.
#[derive(Clone)]
pub struct Voice {
    pub name: String,
    pub pack: Array,
    /// Host-resident contiguous copy of `pack` (`rows * 256` f32), materialized once at load so
    /// `cpu_job` / single-utterance latency never pays a per-call GPU sync to read 256 floats.
    host: Arc<[f32]>,
}

impl Voice {
    /// `pack[len(ps) - 1]` -> `ref_s` `[1, 256]`.
    pub fn style(&self, style_row: usize) -> Result<Array> {
        let rows = self.pack.shape()[0] as usize;
        ensure!(style_row < rows, "voice {}: style row {style_row} out of range (pack has {rows} rows)", self.name);
        Ok(self.pack.index(style_row as i32))
    }

    /// Host slice `&[f32]` (256 values) for `style_row` with zero GPU synchronization.
    pub fn style_host(&self, style_row: usize) -> Result<&[f32]> {
        let rows = self.host.len() / 256;
        ensure!(style_row < rows, "voice {}: style row {style_row} out of range (pack has {rows} rows)", self.name);
        Ok(&self.host[style_row * 256..(style_row + 1) * 256])
    }
}

/// One model call (one chunk of at most 510 phonemes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Utterance {
    /// token ids including the leading and trailing 0
    pub ids: Vec<i32>,
    /// voice pack row: `len(phonemes) - 1` (upstream counts phoneme *characters*, including any
    /// that are not in the vocabulary)
    pub style_row: usize,
}

/// What to synthesize.
#[derive(Clone, Copy, Debug)]
pub enum Input<'a> {
    /// A phoneme string, as `KPipeline` passes to `KModel` (voice row = character count - 1).
    Phonemes(&'a str),
    /// Token ids without the leading/trailing 0 (voice row = id count - 1, which equals upstream
    /// whenever every phoneme is in the vocabulary).
    Tokens(&'a [i32]),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StageTimes {
    pub text_side: Duration,
    pub acoustic: Duration,
}

pub struct Synthesis {
    /// 24 kHz mono float audio, `600 * sum(pred_dur)` samples
    pub audio: Vec<f32>,
    /// frames per token (including the two pads)
    pub pred_dur: Vec<i32>,
    pub times: StageTimes,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoadTimes {
    /// reading + parsing the checkpoint into MLX arrays
    pub weights: Duration,
    /// building the layers (layout conversions, materialisation), CPU text side included
    pub build: Duration,
    /// of `build`: copying the text-side weights to host memory for `CpuTextSide`
    pub cpu_text: Duration,
}

/// Generator precision (only the iSTFTNet generator's frequency-domain operands change; durations,
/// frame counts and everything upstream of the generator stay f32).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// The default and the equivalence-tested configuration.
    F32,
    /// Opt-in: tile spectra and weight blocks in f16 (f32 accumulation); audio within ~0.01 dB
    /// median log-mel of the f32 path (`docs/perf/ACOUSTIC_LOG.md` section 9).
    F16,
}

impl Precision {
    pub fn dtype(self) -> mlx_rs::Dtype {
        match self {
            Self::F32 => mlx_rs::Dtype::Float32,
            Self::F16 => mlx_rs::Dtype::Float16,
        }
    }
}

impl std::str::FromStr for Precision {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            _ => bail!("unknown precision {s:?} (f32 or f16)"),
        }
    }
}

/// The model. Its MLX layers are private and built only by the constructors below: that is
/// what lets `SharedAcoustic` hand the acoustic side to several threads (see its documentation
/// and `docs/THREADING.md`). Stage-wise access goes through methods that only *read* them.
pub struct Kokoro {
    pub config: ModelConfig,
    text: TextSide,
    f0n: F0NPredictor,
    decoder: Decoder,
    /// The text side on the CPU (Accelerate; no MLX in its forward pass, `Send + Sync`): what the
    /// CLI's scheduler runs on worker threads while the GPU vocodes.
    pub cpu_text: Arc<CpuTextSide>,
    precision: Precision,
    pub load_times: LoadTimes,
    voice_dir: Option<PathBuf>,
    voices: RefCell<HashMap<String, Voice>>,
    warmed: std::sync::atomic::AtomicBool,
}

impl Kokoro {
    /// Load from a model directory: either the Hugging Face snapshot layout (`config.json`,
    /// `kokoro-v1_0.pth`, `voices/<name>.pt`) read natively, or the dev export written by
    /// `oracle/export_weights.py` (`config.json`, `weights.safetensors`, `voices/<name>.safetensors`).
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_with(model_dir, Precision::F32)
    }

    /// `load` with the generator built directly in the given precision (no f32 build first).
    pub fn load_with(model_dir: impl AsRef<Path>, precision: Precision) -> Result<Self> {
        Ok(Self::load_with_extra(model_dir, precision, |_| Ok(()))?.0)
    }

    /// `load_with`, and `extra` applied to the loaded checkpoint before it is dropped (e.g.
    /// `cpu_vocoder::HostWeights::extract` for the CPU acoustic engine).
    pub fn load_with_extra<T>(model_dir: impl AsRef<Path>, precision: Precision, extra: impl FnOnce(&Weights) -> Result<T>) -> Result<(Self, T)> {
        let dir = model_dir.as_ref();
        let config = ModelConfig::load(&dir.join("config.json"))?;
        let t = Instant::now();
        let weights = if dir.join(CHECKPOINT).exists() {
            Weights::from_map(torchpt::load_kmodel_checkpoint(&dir.join(CHECKPOINT))?)
        } else if dir.join("weights.safetensors").exists() {
            Weights::load_safetensors(dir.join("weights.safetensors"))?
        } else {
            bail!("{}: neither {CHECKPOINT} nor weights.safetensors found", dir.display());
        };
        let wt = t.elapsed();
        let mut m = Self::from_weights_with(&weights, config, precision)?;
        m.load_times.weights = wt;
        m.voice_dir = Some(dir.join("voices"));
        let x = extra(&weights)?;
        Ok((m, x))
    }

    /// Build from an already loaded weight map (no voice directory: use `add_voice`).
    pub fn from_weights(w: &Weights, config: ModelConfig) -> Result<Self> {
        Self::from_weights_with(w, config, Precision::F32)
    }

    pub fn from_weights_with(w: &Weights, config: ModelConfig, precision: Precision) -> Result<Self> {
        let t = Instant::now();
        let cpu_text = Arc::new(CpuTextSide::new(w)?);
        let cpu_text_t = t.elapsed();
        let mut decoder = Decoder::new_reference(w)?;
        decoder.set_fast_dtype(precision.dtype())?;
        let mut m = Self {
            text: TextSide::new(w)?,
            f0n: F0NPredictor::new(w)?,
            decoder,
            cpu_text,
            precision,
            config,
            load_times: LoadTimes::default(),
            voice_dir: None,
            voices: RefCell::new(HashMap::new()),
            warmed: std::sync::atomic::AtomicBool::new(false),
        };
        m.seal_acoustic()?;
        let build = t.elapsed();
        Ok(Self { load_times: LoadTimes { weights: Duration::ZERO, build, cpu_text: cpu_text_t }, ..m })
    }

    /// The generator precision this model was built with.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The MLX (GPU) text side (`text_side` runs it with the usual checks; this gives the
    /// layers themselves, e.g. for `TextSide::forward_debug`). It is not shared across threads.
    pub fn text(&self) -> &TextSide {
        &self.text
    }

    /// Switch the generator's precision (rebuilds its frequency-domain weights, ~0.1 s). Takes
    /// `&mut self`, so no `SharedAcoustic` handle can be alive meanwhile.
    pub fn set_precision(&mut self, p: Precision) -> Result<()> {
        if p != self.precision {
            self.decoder.set_fast_dtype(p.dtype())?;
            self.precision = p;
            self.warmed.store(false, std::sync::atomic::Ordering::Release);
            self.seal_acoustic()?;
        }
        Ok(())
    }

    /// Make every array the acoustic side stores safe to share (docs/THREADING.md): evaluate it
    /// (invariant 1: materialised) and evaluate it again, which moves MLX's status from
    /// `evaluated` to `available` (`array.cpp:132-153`). From then on `wait` / `eval` on a
    /// stored array only read it, so invariant 2 holds even against a stray `eval`. Called by
    /// every constructor and by `set_precision`, before any `SharedAcoustic` can exist.
    fn seal_acoustic(&mut self) -> Result<()> {
        let mut res = Ok(());
        let mut seal = |a: &Array| {
            if res.is_ok() {
                res = a.eval().and_then(|_| a.eval());
            }
        };
        self.f0n.for_each_array(&mut seal);
        self.decoder.for_each_array(&mut seal);
        res.context("sealing the acoustic weights")
    }

    pub fn add_voice(&self, voice: Voice) {
        self.voices.borrow_mut().insert(voice.name.clone(), voice);
    }

    /// A voice by name (`voices/<name>.pt` in the model directory, cached) or by path to a
    /// `.pt` / `.safetensors` file.
    pub fn voice(&self, name: &str) -> Result<Voice> {
        if let Some(v) = self.voices.borrow().get(name) {
            return Ok(v.clone());
        }
        let as_path = Path::new(name);
        let path = if name.ends_with(".pt") || name.ends_with(".safetensors") {
            as_path.to_path_buf()
        } else {
            let dir = self.voice_dir.as_ref().context("no voice directory (model built from weights); use add_voice")?;
            let pt = dir.join(format!("{name}.pt"));
            if pt.exists() { pt } else { dir.join(format!("{name}.safetensors")) }
        };
        let pack = if path.extension().is_some_and(|e| e == "pt") {
            torchpt::load_voice_pack(&path)?
        } else {
            weights::load_voice(&path)?
        };
        pack.eval()?;
        let pack_f32 = if pack.dtype() == mlx_rs::Dtype::Float32 {
            pack.contiguous()?
        } else {
            pack.as_dtype(mlx_rs::Dtype::Float32)?.contiguous()?
        };
        pack_f32.eval()?;
        let host: Arc<[f32]> = Arc::from(pack_f32.as_slice::<f32>().to_vec());
        let v = Voice { name: name.to_string(), pack, host };
        self.add_voice(v.clone());
        Ok(v)
    }

    /// Phonemes / token ids -> `Utterance` (vocabulary lookup, pads, upstream's context check).
    pub fn prepare(&self, input: Input) -> Result<Utterance> {
        let (ids, n) = match input {
            Input::Phonemes(ps) => (self.config.tokenize(ps), ps.chars().count()),
            Input::Tokens(ids) => (ids.to_vec(), ids.len()),
        };
        ensure!(n >= 1, "empty utterance");
        ensure!(n <= MAX_PHONEMES, "utterance of {n} phonemes exceeds {MAX_PHONEMES} (split or truncate it first)");
        // KModel.forward: assert len(input_ids)+2 <= self.context_length
        ensure!(ids.len() + 2 <= self.config.context_length, "{} tokens + 2 exceed the context length {}", ids.len(), self.config.context_length);
        if let Some(bad) = ids.iter().find(|&&i| i <= 0 || i as usize >= self.config.n_token) {
            bail!("token id {bad} out of range 1..{}", self.config.n_token);
        }
        let mut with_pads = Vec::with_capacity(ids.len() + 2);
        with_pads.push(0);
        with_pads.extend_from_slice(&ids);
        with_pads.push(0);
        Ok(Utterance { ids: with_pads, style_row: n - 1 })
    }

    /// Text side for one utterance. `en` / `asr` are evaluated so stage timings are attributable.
    pub fn text_side(&self, u: &Utterance, ref_s: &Array, speed: f32) -> Result<TextSideOutput> {
        crate::duration::check_speed(speed)?;
        let out = self.text.forward(&u.ids, ref_s, speed)?;
        mlx_rs::transforms::eval([&out.en, &out.asr])?;
        Ok(out)
    }

    /// F0/N prediction + decoder for one utterance. Returns audio `[1, samples]` (evaluated).
    pub fn acoustic(&self, ts: &TextSideOutput, ref_s: &Array, noise: &Noise) -> Result<Array> {
        ensure!(ref_s.shape() == [1, 256], "ref_s must be [1, 256], got {:?}", ref_s.shape());
        let s_dec = ref_s.index((.., ..128));
        let s_pred = ref_s.index((.., 128..));
        let (f0, n) = self.f0n.forward(&ts.en, &s_pred)?;
        let audio = self.decoder.forward(&ts.asr, &f0, &n, &s_dec, noise)?;
        audio.eval()?;
        Ok(audio)
    }

    /// The host-side job for `CpuTextSide` (token ids with pads, the voice row as 256 floats).
    pub fn cpu_job(&self, u: &Utterance, voice: &Voice, speed: f32) -> Result<CpuJob> {
        Ok(CpuJob { ids: u.ids.clone(), ref_s: voice.style_host(u.style_row)?.to_vec(), speed })
    }

    /// `synthesize_utterance` with the CPU text side (batch 1, on the calling thread): the path
    /// the CLI uses. Durations equal the MLX text side's; `en`/`asr` agree to ~1e-6.
    pub fn synthesize_cpu(&self, input: Input, voice: &Voice, speed: f32, noise: &Noise) -> Result<Synthesis> {
        self.synthesize_cpu_with(input, voice, speed, noise, None)
    }

    /// `synthesize_cpu` with the hybrid decoder (`Decoder::forward_hybrid`) when `hybrid` is
    /// given and `Hybrid::wants(frames)` (a pure function of the utterance length).
    pub fn synthesize_cpu_with(&self, input: Input, voice: &Voice, speed: f32, noise: &Noise, hybrid: Option<&crate::decoder::Hybrid>) -> Result<Synthesis> {
        crate::duration::check_speed(speed)?;
        let u = self.prepare(input)?;
        let job = self.cpu_job(&u, voice, speed)?;
        let t0 = Instant::now();
        let out = self.cpu_text.forward(&job.ids, &job.ref_s, speed)?;
        let host = HostTextOut::with_f0n_lstm(&self.cpu_text, vec![out]).pop().context("text side output")?;
        let t1 = Instant::now();
        let audio = self.shared_acoustic().acoustic_host_with(&host, &job.ref_s, noise, hybrid)?;
        let t2 = Instant::now();
        Ok(Synthesis { audio, pred_dur: host.pred_dur, times: StageTimes { text_side: t1 - t0, acoustic: t2 - t1 } })
    }

    /// The acoustic side as a handle that may be shared with worker threads (see `SharedAcoustic`).
    pub fn shared_acoustic(&self) -> SharedAcoustic<'_> {
        SharedAcoustic { f0n: &self.f0n, decoder: &self.decoder, warmed: &self.warmed }
    }

    /// `KPipeline.infer(model, ps, pack, speed)` -> audio and durations, for one chunk.
    pub fn synthesize(&self, input: Input, voice: &Voice, speed: f32, noise: &Noise) -> Result<Synthesis> {
        let u = self.prepare(input)?;
        self.synthesize_utterance(&u, voice, speed, noise)
    }

    pub fn synthesize_utterance(&self, u: &Utterance, voice: &Voice, speed: f32, noise: &Noise) -> Result<Synthesis> {
        let ref_s = voice.style(u.style_row)?;
        let t0 = Instant::now();
        let ts = self.text_side(u, &ref_s, speed)?;
        let t1 = Instant::now();
        let audio = self.acoustic(&ts, &ref_s, noise)?;
        let audio = audio.as_slice::<f32>().to_vec();
        let t2 = Instant::now();
        let frames: usize = ts.pred_dur.iter().map(|&d| d.max(0) as usize).sum();
        ensure!(audio.len() == 600 * frames, "audio has {} samples, expected 600 * {frames}", audio.len());
        check_finite(&audio)?;
        Ok(Synthesis { audio, pred_dur: ts.pred_dur, times: StageTimes { text_side: t1 - t0, acoustic: t2 - t1 } })
    }
}

/// A text-side result already expanded to frames on the host (PyTorch layouts `en [640, F]`,
/// `asr [512, F]`), so the thread that drives the GPU only wraps it in MLX arrays.
///
/// When `shared` is set (`with_f0n_lstm`), the F0/N predictor's shared BiLSTM already ran on the
/// CPU: `shared` is its output `[F, 512]` (channels-last), `en` is left empty and the GPU starts
/// at the predictor's residual blocks.
pub struct HostTextOut {
    pub pred_dur: Vec<i32>,
    pub frames: usize,
    pub en: Vec<f32>,
    pub asr: Vec<f32>,
    pub shared: Option<Vec<f32>>,
}

impl HostTextOut {
    /// Consistency of the host buffers with `frames` (they become MLX arrays of those shapes):
    /// `1 <= frames <= MAX_FRAMES`, `asr` is `512 * frames`, and either `shared` is
    /// `512 * frames` or `en` is `640 * frames`; `pred_dur`, when given, sums to `frames`.
    pub fn check(&self) -> Result<()> {
        let f = self.frames;
        ensure!((1..=crate::duration::MAX_FRAMES).contains(&f), "{f} frames outside 1..={}", crate::duration::MAX_FRAMES);
        ensure!(self.asr.len() == 512 * f, "asr has {} values, expected 512 * {f}", self.asr.len());
        match &self.shared {
            Some(sh) => ensure!(sh.len() == 512 * f, "shared LSTM output has {} values, expected 512 * {f}", sh.len()),
            None => ensure!(self.en.len() == 640 * f, "en has {} values, expected 640 * {f}", self.en.len()),
        }
        if !self.pred_dur.is_empty() {
            let sum: i64 = self.pred_dur.iter().map(|&d| d as i64).sum();
            ensure!(sum == f as i64, "pred_dur sums to {sum}, not {f} frames");
        }
        Ok(())
    }

    /// `en` / `asr` only (the GPU runs the shared BiLSTM).
    pub fn new(out: CpuTextOut) -> Self {
        let (en, asr, frames) = out.expand_host(&out.pred_dur);
        Self { pred_dur: out.pred_dur, frames, en, asr, shared: None }
    }

    /// A batch of text-side results with the F0/N shared BiLSTM run on the CPU
    /// (`CpuTextSide::f0n_lstm`, lockstep over the batch): what the CLI's text workers hand to
    /// the GPU threads.
    pub fn with_f0n_lstm(cpu: &CpuTextSide, outs: Vec<CpuTextOut>) -> Vec<Self> {
        let shared = cpu.f0n_lstm(&outs.iter().collect::<Vec<_>>());
        outs.into_iter()
            .zip(shared)
            .map(|(o, sh)| {
                let asr = o.expand_asr_host(&o.pred_dur);
                let frames = sh.len() / 512;
                Self { pred_dur: o.pred_dur, frames, en: vec![], asr, shared: Some(sh) }
            })
            .collect()
    }
}

/// The MLX version mlx-sys was built from (as MLX reports it).
pub fn mlx_version() -> String {
    // SAFETY: mlx-c string API: new, filled by mlx_version, read as a C string, freed once.
    unsafe {
        let mut s = mlx_sys::mlx_string_new();
        let rc = mlx_sys::mlx_version(&mut s);
        let v = if rc == 0 && !mlx_sys::mlx_string_data(s).is_null() {
            std::ffi::CStr::from_ptr(mlx_sys::mlx_string_data(s)).to_string_lossy().into_owned()
        } else {
            String::new()
        };
        mlx_sys::mlx_string_free(s);
        v
    }
}

/// The MLX version `SharedAcoustic`'s thread-safety audit was done against (docs/THREADING.md).
pub const AUDITED_MLX_VERSION: &str = "0.32.2";

/// Error if any sample is NaN or infinite (a numerical failure must not reach the WAV writer,
/// where a NaN would quietly become a 0 sample).
pub fn check_finite(audio: &[f32]) -> Result<()> {
    if let Some(i) = audio.iter().position(|v| !v.is_finite()) {
        bail!("non-finite audio sample {} at {i} of {}", audio[i], audio.len());
    }
    Ok(())
}

/// Read-only access to the acoustic side (F0/N predictor + decoder) from several threads at once.
///
/// `mlx_rs::Array` is `!Send`/`!Sync` because it wraps a raw pointer. The argument that sharing
/// one set of evaluated arrays between threads is sound for the pinned MLX build (mlx-rs 0.34.0
/// / mlx-sys 0.7.0 / mlx-c, MLX v0.32.2) is in `docs/THREADING.md`, with source references. In
/// short, it rests on these invariants:
///
/// 1. Every array the F0/N predictor and the decoder hold is evaluated and detached from its
///    graph when `Kokoro` is constructed (the layer constructors materialise what they store),
///    so concurrent graph construction and `eval` only *read* them (status, shape, data
///    pointer) and copy their `shared_ptr`s (atomic reference counts).
/// 2. No status writes during inference: `Kokoro::seal_acoustic` evaluates every stored
///    array twice at construction and after `set_precision`, so each is `available` and a later
///    `wait` / `eval` only reads it; the forward passes do not evaluate stored arrays anyway.
/// 3. The layers are reachable only through this type and `Kokoro`'s own methods: `Kokoro`'s
///    MLX fields are private, the only constructor of `SharedAcoustic` is
///    `Kokoro::shared_acoustic`, and anything that could replace an array (`set_precision`)
///    needs `&mut Kokoro`, which the borrow inside this handle excludes.
/// 4. Each call creates its inputs and every intermediate on the calling thread, on that
///    thread's default stream (MLX keeps one per thread, with a thread-local command encoder);
///    the Metal kernel objects are immutable after construction, and MLX's kernel / library
///    caches, allocator and scheduler are internally synchronised.
///
/// Measured as well (a regression test, not the argument): two threads sharing one engine give
/// bit-identical audio to one thread (`crates/kokoro-cli/tests/cli.rs`, `--acoustic-threads 1`
/// vs `3`).
#[derive(Clone, Copy)]
pub struct SharedAcoustic<'a> {
    f0n: &'a F0NPredictor,
    decoder: &'a Decoder,
    warmed: &'a std::sync::atomic::AtomicBool,
}

// SAFETY: see the type's documentation and docs/THREADING.md: shared read-only use of evaluated,
// detached MLX arrays and immutable kernel objects, under the pinned MLX version.
unsafe impl Send for SharedAcoustic<'_> {}
unsafe impl Sync for SharedAcoustic<'_> {}

impl SharedAcoustic<'_> {
    /// The F0/N predictor after its shared BiLSTM: `x` `[1, F, 512]` (the BiLSTM output,
    /// channels-last), `s_pred` `[1, 128]`. Returns `(f0, n)`, each `[1, 2F]` (lazy).
    pub fn f0n_shared(&self, x: &Array, s_pred: &Array) -> Result<(Array, Array)> {
        ensure!(s_pred.shape() == [1, 128], "s_pred must be [1, 128], got {:?}", s_pred.shape());
        self.f0n.forward_shared(x, s_pred)
    }

    /// The decoder: `asr` `[1, 512, F]`, `f0` / `n` `[1, 2F]`, `s_dec` `[1, 128]`. Returns
    /// audio `[1, 600 F]` (lazy).
    pub fn decode(&self, asr: &Array, f0: &Array, n: &Array, s_dec: &Array, noise: &Noise) -> Result<Array> {
        ensure!(s_dec.shape() == [1, 128], "s_dec must be [1, 128], got {:?}", s_dec.shape());
        let frames = asr.shape().get(2).copied().unwrap_or(0);
        ensure!(frames >= 1 && frames as usize <= crate::duration::MAX_FRAMES, "asr must be [1, 512, F] with 1 <= F <= {}, got {:?}", crate::duration::MAX_FRAMES, asr.shape());
        self.decoder.forward(asr, f0, n, s_dec, noise)
    }

    /// Run the acoustic side once on a dummy `frames`-frame utterance (zeros, no noise) and
    /// discard the result: compiles the Metal kernels and initialises MLX's per-thread state, so
    /// a scheduler can do it while the first text-side result is still being computed.
    pub fn warm_up(&self, frames: usize) -> Result<()> {
        if self.warmed.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(());
        }
        let t = HostTextOut { pred_dur: vec![], frames, en: vec![], asr: vec![0.0; 512 * frames], shared: Some(vec![0.0; 512 * frames]) };
        self.acoustic_host(&t, &[0.0; 256], &Noise::Zero)?;
        self.warmed.store(true, std::sync::atomic::Ordering::Release);
        Ok(())
    }

    /// F0/N + decoder for one utterance from host inputs; returns the audio on the host
    /// (`600 * frames` samples).
    pub fn acoustic_host(&self, t: &HostTextOut, ref_s: &[f32], noise: &Noise) -> Result<Vec<f32>> {
        self.acoustic_host_with(t, ref_s, noise, None)
    }

    /// `acoustic_host`, with the hybrid decoder (`Decoder::forward_hybrid`) when `hybrid` is
    /// given and wants this utterance (`Hybrid::wants`, a pure function of its length).
    pub fn acoustic_host_with(&self, t: &HostTextOut, ref_s: &[f32], noise: &Noise, hybrid: Option<&crate::decoder::Hybrid>) -> Result<Vec<f32>> {
        ensure!(ref_s.len() == 256, "ref_s must have 256 values");
        t.check()?;
        let f = t.frames as i32;
        let asr = Array::from_slice(&t.asr, &[1, 512, f]);
        let s_dec = Array::from_slice(&ref_s[..128], &[1, 128]);
        let s_pred = Array::from_slice(&ref_s[128..], &[1, 128]);
        let (f0, n) = match &t.shared {
            Some(sh) => self.f0n.forward_shared(&Array::from_slice(sh, &[1, f, 512]), &s_pred)?,
            None => self.f0n.forward(&Array::from_slice(&t.en, &[1, 640, f]), &s_pred)?,
        };
        let audio = match hybrid {
            Some(h) if h.wants(t.frames) => self.decoder.forward_hybrid(&asr, &f0, &n, &s_dec, noise, h)?,
            _ => self.decoder.forward(&asr, &f0, &n, &s_dec, noise)?,
        };
        audio.eval()?;
        let audio = audio.as_slice::<f32>().to_vec();
        ensure!(audio.len() == 600 * t.frames, "audio has {} samples, expected 600 * {}", audio.len(), t.frames);
        check_finite(&audio)?;
        Ok(audio)
    }

    /// 3-way heterogeneous ANE + GPU + CPU single-utterance acoustic forward:
    /// runs `make_xpre_f16()` (typically M4 ANE fused `N + decoder frontend`, ~0.8–1.5 ms) **in
    /// parallel** with `harmonic_spec(f0)` + Stage-0 noise on the GPU, then executes the hybrid
    /// GPU + CPU generator (Stage-1 `nr1` and MRF1 `k=3` on CPU alongside GPU `f16` FFT-conv).
    pub fn acoustic_hybrid_from_ane_front<F>(
        &self,
        frames: usize,
        f0: &[f32],
        ref_s: &[f32],
        noise: &Noise,
        hybrid: &crate::decoder::Hybrid,
        make_xpre_f16: F,
    ) -> Result<Vec<f32>>
    where
        F: FnOnce() -> Result<Vec<u16>>,
    {
        ensure!(ref_s.len() == 256, "ref_s must have 256 values");
        ensure!(frames >= 1 && frames <= crate::duration::MAX_FRAMES, "invalid frames {frames}");
        ensure!(f0.len() == 2 * frames, "f0 len {} != 2 * {frames}", f0.len());
        let f2 = (2 * frames) as i32;
        let f0_arr = Array::from_slice(f0, &[1, f2]);
        let s_dec = Array::from_slice(&ref_s[..128], &[1, 128]);
        let audio = self.decoder.forward_hybrid_from_xpre_fn(frames, &f0_arr, &s_dec, noise, hybrid, true, || {
            let bits = make_xpre_f16()?;
            crate::hostarray::array_from_f16_bits(&bits, &[1, f2, 512])
        })?;
        audio.eval()?;
        let audio = audio.as_slice::<f32>().to_vec();
        ensure!(audio.len() == 600 * frames, "audio has {} samples, expected 600 * {}", audio.len(), frames);
        check_finite(&audio)?;
        Ok(audio)
    }

    /// GPU-accelerated ANE preparation (`F0/N + decoder frontend + harmonic_spec`) evaluated in
    /// one MLX batch (~2.5 ms for short sentences vs ~16 ms on CPU). Returns `(x_pre_nlc [2F*512],
    /// har_nlc [(120F+1)*22])` on the host.
    pub fn prepare_ane_gpu(&self, t: &HostTextOut, ref_s: &[f32], noise: &Noise) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(ref_s.len() == 256, "ref_s must have 256 values");
        t.check()?;
        let f = t.frames as i32;
        let asr = Array::from_slice(&t.asr, &[1, 512, f]);
        let s_dec = Array::from_slice(&ref_s[..128], &[1, 128]);
        let s_pred = Array::from_slice(&ref_s[128..], &[1, 128]);
        let (f0, n) = match &t.shared {
            Some(sh) => self.f0n.forward_shared(&Array::from_slice(sh, &[1, f, 512]), &s_pred)?,
            None => self.f0n.forward(&Array::from_slice(&t.en, &[1, 640, f]), &s_pred)?,
        };
        let (x, har) = self.decoder.prepare_ane_gpu(&asr, &f0, &n, &s_dec, noise)?;
        let x = if x.dtype() == mlx_rs::Dtype::Float32 { x } else { x.as_dtype(mlx_rs::Dtype::Float32)? };
        let har = if har.dtype() == mlx_rs::Dtype::Float32 { har } else { har.as_dtype(mlx_rs::Dtype::Float32)? };
        mlx_rs::transforms::eval([&x, &har])?;
        Ok((x.as_slice::<f32>().to_vec(), har.as_slice::<f32>().to_vec()))
    }

    /// Batched GPU-accelerated ANE preparation emitting pre-activated FP16 (`half(leaky_relu_0.1(xpre_f32))`
    /// and `half(har_f32)` as raw IEEE-754 `u16` bits) in ONE `mlx_rs::transforms::eval` call across
    /// `items.len()` independent utterances. Keeps all F0/N, frontend, and harmonic phase arithmetic
    /// in exact FP32, amortizes MLX GPU submission/sync, and halves host memory traffic (1.09 GB -> 0.55 GB).
    pub fn prepare_ane_gpu_batch_f16(&self, items: &[(&HostTextOut, &[f32], &Noise)]) -> Result<Vec<(Vec<u16>, Vec<u16>)>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        if std::env::var_os("KOKORO_PREP_SPLIT_PROF").is_some() && items.len() == 1 {
            let &(t, ref_s, noise) = &items[0];
            let f = t.frames as i32;
            let asr = Array::from_slice(&t.asr, &[1, 512, f]);
            let s_dec = Array::from_slice(&ref_s[..128], &[1, 128]);
            let s_pred = Array::from_slice(&ref_s[128..], &[1, 128]);
            let ta = std::time::Instant::now();
            let (f0, n) = match &t.shared {
                Some(sh) => self.f0n.forward_shared(&Array::from_slice(sh, &[1, f, 512]), &s_pred)?,
                None => self.f0n.forward(&Array::from_slice(&t.en, &[1, 640, f]), &s_pred)?,
            };
            mlx_rs::transforms::eval([&f0, &n])?;
            let tb = std::time::Instant::now();
            let asr_nlc = asr.transpose_axes(&[0, 2, 1])?;
            let mut tr = crate::istftnet::Trace::off();
            let x = self.decoder.prepare_ane_frontend_only(&asr_nlc, &f0, &n, &s_dec, &mut tr)?;
            let x16 = crate::istftnet::leaky_relu(&x, 0.1)?.as_dtype(mlx_rs::Dtype::Float16)?.contiguous()?.view_dtype(mlx_rs::Dtype::Uint16)?;
            mlx_rs::transforms::eval([&x16])?;
            let tc = std::time::Instant::now();
            let har = self.decoder.generator.harmonic_spec(&f0, noise, &mut tr)?;
            let har16 = har.as_dtype(mlx_rs::Dtype::Float16)?.contiguous()?.view_dtype(mlx_rs::Dtype::Uint16)?;
            mlx_rs::transforms::eval([&har16])?;
            let td = std::time::Instant::now();
            let out = vec![(x16.as_slice::<u16>().to_vec(), har16.as_slice::<u16>().to_vec())];
            let te = std::time::Instant::now();
            eprintln!(
                "[prep-split] F={} f0n={:.2}ms front={:.2}ms har={:.2}ms copy={:.2}ms tot={:.2}ms",
                f,
                (tb - ta).as_secs_f64() * 1e3,
                (tc - tb).as_secs_f64() * 1e3,
                (td - tc).as_secs_f64() * 1e3,
                (te - td).as_secs_f64() * 1e3,
                (te - ta).as_secs_f64() * 1e3,
            );
            return Ok(out);
        }
        let prof = std::env::var_os("KOKORO_PREP_PROF").is_some();
        let front_f16 = !std::env::var("KOKORO_PREP_FRONT_F16").is_ok_and(|v| v == "0");
        let f0n_f16 = std::env::var("KOKORO_PREP_F0N_F16").is_ok_and(|v| v == "1");
        let t0 = std::time::Instant::now();
        let b_n = items.len();
        let mut asrs = Vec::with_capacity(b_n);
        let mut s_decs = Vec::with_capacity(b_n);
        let mut s_preds = Vec::with_capacity(b_n);
        let mut shareds = Vec::with_capacity(b_n);
        let mut noises = Vec::with_capacity(b_n);
        let mut all_shared = true;
        for &(t, ref_s, noise) in items {
            ensure!(ref_s.len() == 256, "ref_s must have 256 values");
            t.check()?;
            let f = t.frames as i32;
            asrs.push(Array::from_slice(&t.asr, &[1, 512, f]));
            s_decs.push(Array::from_slice(&ref_s[..128], &[1, 128]));
            s_preds.push(Array::from_slice(&ref_s[128..], &[1, 128]));
            noises.push(noise);
            if let Some(sh) = &t.shared {
                shareds.push(Array::from_slice(sh, &[1, f, 512]));
            } else {
                all_shared = false;
            }
        }
        let (f0s, ns): (Vec<Array>, Vec<Array>) = if all_shared {
            self.f0n.forward_shared_batch(&shareds, &s_preds, f0n_f16)?.into_iter().unzip()
        } else {
            let mut f0v = Vec::with_capacity(b_n);
            let mut nv = Vec::with_capacity(b_n);
            for (i, &(t, _, _)) in items.iter().enumerate() {
                let f = t.frames as i32;
                let (f0, n) = match &t.shared {
                    Some(sh) => self.f0n.forward_shared(&Array::from_slice(sh, &[1, f, 512]), &s_preds[i])?,
                    None => self.f0n.forward(&Array::from_slice(&t.en, &[1, 640, f]), &s_preds[i])?,
                };
                f0v.push(f0);
                nv.push(n);
            }
            (f0v, nv)
        };
        let pairs = self.decoder.prepare_ane_gpu_batch(&asrs, &f0s, &ns, &s_decs, &noises, front_f16)?;
        let mut arrays: Vec<Array> = Vec::with_capacity(b_n * 2);
        for (x, har) in pairs {
            let x_act = crate::istftnet::leaky_relu(&x, 0.1)?;
            let x16 = x_act.as_dtype(mlx_rs::Dtype::Float16)?.contiguous()?.view_dtype(mlx_rs::Dtype::Uint16)?;
            let har16 = har.as_dtype(mlx_rs::Dtype::Float16)?.contiguous()?.view_dtype(mlx_rs::Dtype::Uint16)?;
            arrays.push(x16);
            arrays.push(har16);
        }
        let t_build = t0.elapsed();
        mlx_rs::transforms::eval(arrays.iter())?;
        let t_eval = t0.elapsed();
        let mut out = Vec::with_capacity(items.len());
        for pair in arrays.chunks_exact(2) {
            out.push((pair[0].as_slice::<u16>().to_vec(), pair[1].as_slice::<u16>().to_vec()));
        }
        if prof {
            let frames_sum: usize = items.iter().map(|&(t, _, _)| t.frames).sum();
            let t_copy = t0.elapsed();
            eprintln!(
                "[prep-gpu] b={} frames={} build={:.2}ms eval={:.2}ms copy={:.2}ms tot={:.2}ms",
                items.len(),
                frames_sum,
                t_build.as_secs_f64() * 1e3,
                (t_eval - t_build).as_secs_f64() * 1e3,
                (t_copy - t_eval).as_secs_f64() * 1e3,
                t_copy.as_secs_f64() * 1e3,
            );
        }
        Ok(out)
    }

    /// Batched GPU-accelerated exact-FP32 `F0/N + harmonic_spec` preparation (skips the 5-block
    /// decoder frontend, which runs on M4 ANE via `AneEngine::run_frontend` at 5.3x faster & 0% GPU).
    /// Returns `(f0 [2F], n [2F], har_f16 [(120F+1)*22])` per utterance in ONE `eval` call.
    pub fn prepare_f0n_har_batch_f16(&self, items: &[(&HostTextOut, &[f32], &Noise)]) -> Result<Vec<(Vec<f32>, Vec<f32>, Vec<u16>)>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let b_n = items.len();
        let mut s_preds = Vec::with_capacity(b_n);
        let mut shareds = Vec::with_capacity(b_n);
        let mut all_shared = true;
        for &(t, ref_s, _) in items {
            ensure!(ref_s.len() == 256, "ref_s must have 256 values");
            t.check()?;
            let f = t.frames as i32;
            s_preds.push(Array::from_slice(&ref_s[128..], &[1, 128]));
            if let Some(sh) = &t.shared {
                shareds.push(Array::from_slice(sh, &[1, f, 512]));
            } else {
                all_shared = false;
            }
        }
        let (f0s, ns): (Vec<Array>, Vec<Array>) = if all_shared {
            self.f0n.forward_shared_batch(&shareds, &s_preds, false)?.into_iter().unzip()
        } else {
            let mut f0v = Vec::with_capacity(b_n);
            let mut nv = Vec::with_capacity(b_n);
            for (i, &(t, _, _)) in items.iter().enumerate() {
                let f = t.frames as i32;
                let (f0, n) = match &t.shared {
                    Some(sh) => self.f0n.forward_shared(&Array::from_slice(sh, &[1, f, 512]), &s_preds[i])?,
                    None => self.f0n.forward(&Array::from_slice(&t.en, &[1, 640, f]), &s_preds[i])?,
                };
                f0v.push(f0);
                nv.push(n);
            }
            (f0v, nv)
        };
        let mut tr = crate::istftnet::Trace::off();
        let mut arrays: Vec<Array> = Vec::with_capacity(b_n * 3);
        for i in 0..b_n {
            let f0_c = f0s[i].as_dtype(mlx_rs::Dtype::Float32)?.contiguous()?;
            let n_c = ns[i].as_dtype(mlx_rs::Dtype::Float32)?.contiguous()?;
            let har = self.decoder.generator.harmonic_spec(&f0_c, items[i].2, &mut tr)?;
            let har16 = har.as_dtype(mlx_rs::Dtype::Float16)?.contiguous()?.view_dtype(mlx_rs::Dtype::Uint16)?;
            arrays.push(f0_c);
            arrays.push(n_c);
            arrays.push(har16);
        }
        mlx_rs::transforms::eval(arrays.iter())?;
        let mut out = Vec::with_capacity(b_n);
        for trip in arrays.chunks_exact(3) {
            out.push((
                trip[0].as_slice::<f32>().to_vec(),
                trip[1].as_slice::<f32>().to_vec(),
                trip[2].as_slice::<u16>().to_vec(),
            ));
        }
        Ok(out)
    }

    /// Batched GPU exact-FP32 `F0/N` prediction ONLY (skips both 5-block decoder frontend -> ANE
    /// and harmonic source + STFT -> Metal `cbPrep`!). Returns `(f0 [2F], n [2F])` in exact FP32.
    pub fn prepare_f0n_only_batch(&self, items: &[(&HostTextOut, &[f32])]) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let b_n = items.len();
        let mut s_preds = Vec::with_capacity(b_n);
        let mut shareds = Vec::with_capacity(b_n);
        let mut all_shared = true;
        for &(t, ref_s) in items {
            ensure!(ref_s.len() == 256, "ref_s must have 256 values");
            t.check()?;
            let f = t.frames as i32;
            s_preds.push(Array::from_slice(&ref_s[128..], &[1, 128]));
            if let Some(sh) = &t.shared {
                shareds.push(Array::from_slice(sh, &[1, f, 512]));
            } else {
                all_shared = false;
            }
        }
        let pairs = if all_shared {
            self.f0n.forward_shared_batch(&shareds, &s_preds, false)?
        } else {
            let mut pv = Vec::with_capacity(b_n);
            for (i, &(t, _)) in items.iter().enumerate() {
                let f = t.frames as i32;
                let pair = match &t.shared {
                    Some(sh) => self.f0n.forward_shared(&Array::from_slice(sh, &[1, f, 512]), &s_preds[i])?,
                    None => self.f0n.forward(&Array::from_slice(&t.en, &[1, 640, f]), &s_preds[i])?,
                };
                pv.push(pair);
            }
            pv
        };
        let mut arrays: Vec<Array> = Vec::with_capacity(b_n * 2);
        for (f0, n) in pairs {
            arrays.push(f0.as_dtype(mlx_rs::Dtype::Float32)?.contiguous()?);
            arrays.push(n.as_dtype(mlx_rs::Dtype::Float32)?.contiguous()?);
        }
        mlx_rs::transforms::eval(arrays.iter())?;
        let mut out = Vec::with_capacity(b_n);
        for pair in arrays.chunks_exact(2) {
            out.push((pair[0].as_slice::<f32>().to_vec(), pair[1].as_slice::<f32>().to_vec()));
        }
        Ok(out)
    }

    /// Batched GPU exact-FP32 `F0` ONLY prediction (`F0[0..2] + F0_proj`, 3 blocks — skips `N[0..2]`
    /// + decoder frontend -> ANE `ane_front_n` and harmonic source/STFT -> Metal `cbPrep`!).
    pub fn prepare_f0_only_batch(&self, items: &[(&HostTextOut, &[f32])]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(vec![]);
        }
        let b_n = items.len();
        let mut s_preds = Vec::with_capacity(b_n);
        let mut shareds = Vec::with_capacity(b_n);
        let mut all_shared = true;
        for &(t, ref_s) in items {
            ensure!(ref_s.len() == 256, "ref_s must have 256 values");
            t.check()?;
            let f = t.frames as i32;
            s_preds.push(Array::from_slice(&ref_s[128..], &[1, 128]));
            if let Some(sh) = &t.shared {
                shareds.push(Array::from_slice(sh, &[1, f, 512]));
            } else {
                all_shared = false;
            }
        }
        let f0s = if all_shared {
            self.f0n.forward_f0_only_batch(&shareds, &s_preds)?
        } else {
            let mut fv = Vec::with_capacity(b_n);
            for (i, &(t, _)) in items.iter().enumerate() {
                let f = t.frames as i32;
                let (f0, _) = match &t.shared {
                    Some(sh) => self.f0n.forward_shared(&Array::from_slice(sh, &[1, f, 512]), &s_preds[i])?,
                    None => self.f0n.forward(&Array::from_slice(&t.en, &[1, 640, f]), &s_preds[i])?,
                };
                fv.push(f0);
            }
            fv
        };
        let mut arrays: Vec<Array> = Vec::with_capacity(b_n);
        for f0 in f0s {
            arrays.push(f0.as_dtype(mlx_rs::Dtype::Float32)?.contiguous()?);
        }
        mlx_rs::transforms::eval(arrays.iter())?;
        Ok(arrays.iter().map(|a| a.as_slice::<f32>().to_vec()).collect())
    }
}

/// The Hugging Face hub cache directory (`$HF_HUB_CACHE`, `$HF_HOME/hub`, `~/.cache/huggingface/hub`).
pub fn hf_hub_cache() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("HF_HUB_CACHE") {
        return Some(PathBuf::from(p));
    }
    if let Some(p) = std::env::var_os("HF_HOME") {
        return Some(PathBuf::from(p).join("hub"));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
}

/// Default model directory: `$KOKORO_MODEL_DIR`, else the hexgrad/Kokoro-82M snapshot in the
/// Hugging Face cache (`refs/main` if present, else any snapshot that holds the checkpoint).
pub fn find_model_dir() -> Result<PathBuf> {
    if let Some(p) = std::env::var_os("KOKORO_MODEL_DIR") {
        return Ok(PathBuf::from(p));
    }
    let repo = hf_hub_cache().context("cannot locate the Hugging Face cache (HOME unset)")?.join(HF_REPO_DIR);
    if let Ok(rev) = std::fs::read_to_string(repo.join("refs/main")) {
        let snap = repo.join("snapshots").join(rev.trim());
        if snap.join(CHECKPOINT).exists() {
            return Ok(snap);
        }
    }
    if let Ok(rd) = std::fs::read_dir(repo.join("snapshots")) {
        let mut snaps: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.join(CHECKPOINT).exists()).collect();
        snaps.sort();
        if let Some(s) = snaps.pop() {
            return Ok(s);
        }
    }
    bail!(
        "Kokoro-82M not found: pass --model-dir, set KOKORO_MODEL_DIR, or download hexgrad/Kokoro-82M \
         (config.json, {CHECKPOINT}, voices/*.pt) into the Hugging Face cache ({})",
        repo.display()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `SharedAcoustic`'s Send/Sync rests on an audit of one MLX version: a dependency bump
    /// must come with a new audit (docs/THREADING.md) and an update of this constant.
    #[test]
    fn mlx_is_the_audited_version() {
        assert_eq!(mlx_version(), AUDITED_MLX_VERSION);
    }

    #[test]
    fn host_text_outputs_are_checked() {
        let ok = |f: usize| HostTextOut { pred_dur: vec![f as i32], frames: f, en: vec![], asr: vec![0.0; 512 * f], shared: Some(vec![0.0; 512 * f]) };
        assert!(ok(3).check().is_ok());
        assert!(ok(0).check().is_err());
        assert!(ok(crate::duration::MAX_FRAMES + 1).check().is_err());
        let mut t = ok(3);
        t.asr.pop();
        assert!(t.check().is_err(), "short asr");
        let mut t = ok(3);
        t.pred_dur = vec![1, 1];
        assert!(t.check().is_err(), "durations do not sum to frames");
        let mut t = ok(3);
        t.shared = None;
        assert!(t.check().is_err(), "no en");
        t.en = vec![0.0; 640 * 3];
        assert!(t.check().is_ok());
    }

    #[test]
    fn non_finite_audio_is_an_error() {
        assert!(check_finite(&[0.0, 1.0, -1.0]).is_ok());
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(check_finite(&[0.0, bad]).is_err());
        }
    }
}
