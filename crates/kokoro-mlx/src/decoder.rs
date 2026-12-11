//! Decoder (upstream `kokoro/istftnet.py::Decoder`): F0/N downsampling convs, the `encode` and
//! four `decode` AdainResBlk1d blocks (the last one upsamples 2x), then the iSTFTNet generator.

use crate::adain::AdainKernels;
use crate::cpu_vocoder::hybrid::SideScratch;
use crate::cpu_vocoder::CpuAcoustic;
use crate::hostarray::{PageBuf, PagePool};
use crate::istftnet::{AdainResBlk1d, Conv1d, Generator, Layout, StyleBank, Trace};
use crate::weights::Weights;
use anyhow::{bail, ensure, Context, Result};
use mlx_rs::{ops, Array};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub use crate::istftnet::Noise;

/// The CPU side of `Decoder::forward_hybrid`: the CPU acoustic engine, its team size, and which
/// stages' noise branches it computes. `Send + Sync`; concurrent hybrid calls on one `Hybrid`
/// share its scratch buffers and so run their CPU branches one at a time.
pub struct Hybrid {
    pub cpu: Arc<CpuAcoustic>,
    /// team size of the side branch (the side thread plus `workers - 1`)
    pub workers: usize,
    /// `cpu_noise[i]`: stage `i`'s noise branch on the CPU (else on the GPU)
    pub cpu_noise: [bool; 2],
    scratch: Mutex<SideScratch>,
    /// the CPU branches' output buffers (bound to MLX arrays in place)
    pages: PagePool,
    /// `KOKORO_HYBRID_PROFILE` set: print every call's `HybridTimes` to stderr
    profile: bool,
}

/// Utterances shorter than this many frames stay GPU-only under `Hybrid::wants`.
pub const HYBRID_MIN_FRAMES: usize = 1;

impl Hybrid {
    pub fn new(cpu: Arc<CpuAcoustic>, workers: usize, cpu_noise: [bool; 2]) -> Self {
        Self { cpu, workers: workers.max(1), cpu_noise, scratch: Mutex::new(SideScratch::default()), pages: PagePool::default(), profile: std::env::var_os("KOKORO_HYBRID_PROFILE").is_some() }
    }

    /// The measured best plan (round 4c): stage 1's noise branch on the CPU, stage 0's on the GPU.
    /// `KOKORO_HYBRID_NOISE=none|s0|s1|both` overrides for A/B benchmarking.
    pub fn stage1(cpu: Arc<CpuAcoustic>, workers: usize) -> Self {
        let cn = match std::env::var("KOKORO_HYBRID_NOISE").as_deref() {
            Ok("none") | Ok("0") => [false, false],
            Ok("s0") => [true, false],
            Ok("both") => [true, true],
            _ => [false, true],
        };
        Self::new(cpu, workers, cn)
    }

    /// Stage-1 MRF branch to offload to the CPU while the GPU runs the other two branches:
    /// `None` = all 3 on GPU, `Some(0)` = k=3 (Winograd) on CPU, `Some(1)` = k=7 on CPU.
    /// Pure function of `frames` (plus the `KOKORO_HYBRID_MRF1` override for benchmarking).
    pub fn mrf1_branch(&self, _frames: usize) -> Option<usize> {
        static OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
        *OVERRIDE.get_or_init(|| match std::env::var("KOKORO_HYBRID_MRF1").as_deref() {
            Ok("off") | Ok("none") => None,
            Ok("0") => Some(0),
            Ok("1") => Some(1),
            _ => Some(0),
        })
    }

    /// Whether an utterance of `frames` decoder frames takes the hybrid path: a pure function of
    /// the length (never of timing).
    pub fn wants(&self, frames: usize) -> bool {
        frames >= HYBRID_MIN_FRAMES && (self.cpu_noise.iter().any(|&b| b) || self.mrf1_branch(frames).is_some())
    }
}

/// When each piece of a hybrid forward pass was available, from the call's start (host clock).
#[derive(Clone, Debug, Default)]
pub struct HybridTimes {
    /// `har` on the host (the CPU branch starts)
    pub har: Duration,
    /// the CPU branch of stage `i` finished (zero if it ran on the GPU)
    pub cpu_done: [Duration; 2],
    /// the calling thread started waiting for it (all earlier GPU work was submitted)
    pub wait_from: [Duration; 2],
    /// the calling thread received it
    pub joined: [Duration; 2],
    /// host -> MLX array handoff of stage `i`'s branch (after the CPU finished)
    pub handoff: [Duration; 2],
    /// stage `i`'s CPU output was bound to its MLX array in place (no copy)
    pub in_place: [bool; 2],
    /// the whole graph was built and submitted up to the final eval
    pub built: Duration,
}

pub struct Decoder {
    pub encode: AdainResBlk1d,
    pub decode: Vec<AdainResBlk1d>,
    pub f0_conv: Conv1d,
    pub n_conv: Conv1d,
    pub asr_res: Conv1d,
    pub generator: Generator,
    /// fused AdainResBlk1d kernels for the front end (`Some` = fast path)
    pub adain: Option<AdainKernels>,
    /// opt-in (`set_style_bank`): every AdaIN style projection of the front end and the generator
    /// in one matmul (fast path only). Measured neutral (round 3, R3.1), so off by default.
    bank: Option<StyleBank>,
}

impl Decoder {
    /// The default (fast) configuration: see `set_fast`.
    pub fn new(w: &Weights) -> Result<Self> {
        let mut d = Self::new_reference(w)?;
        d.set_fast(true)?;
        Ok(d)
    }

    /// Fast path on/off. On: the generator's resblocks run as fused overlap-save FFT convolutions
    /// (`fftconv.rs`; f32, within ~5e-6 of the reference path). Off: the reference path, a direct
    /// transcription of upstream on MLX ops.
    ///
    /// Switching off releases the generator's frequency-domain weight blocks (~1.1 GB in f32),
    /// so a reference-path decoder holds only the checkpoint's weights.
    pub fn set_fast(&mut self, on: bool) -> Result<()> {
        if on {
            if self.generator.fft.is_none() {
                self.generator.enable_fft(64, mlx_rs::Dtype::Float32)?;
            }
            self.adain = Some(AdainKernels::new()?);
        } else {
            self.generator.disable_fft();
            self.adain = None;
            self.bank = None;
        }
        Ok(())
    }

    /// Build the generator's source branch (harmonic source, STFT, noise convs, `noise_res`) on a
    /// second GPU stream so it can overlap the front end (`false`, the default). Bit-identical;
    /// measured 2-5 % faster on short single utterances, a tie on the corpus, ~1 % slower with
    /// 2 workers (`docs/perf/ACOUSTIC_LOG.md` R3.10).
    pub fn set_side_stream(&mut self, on: bool) {
        self.generator.set_side_stream(on);
    }

    /// One matmul for every AdaIN style projection (`true`) or one matmul + add per layer
    /// (`false`, the default). Not bit-identical (MLX picks a different GEMV split for the wider
    /// matrix; the F0 difference then shows up as ~1e-3 audio rel L2 through the phase
    /// integrator) and measured neutral in time (`docs/perf/ACOUSTIC_LOG.md` R3.1).
    pub fn set_style_bank(&mut self, on: bool) -> Result<()> {
        self.bank = None;
        if on {
            let mut layers = self.encode.adains_mut();
            for d in self.decode.iter_mut() {
                layers.extend(d.adains_mut());
            }
            layers.extend(self.generator.adains_mut());
            self.bank = Some(StyleBank::build(layers)?);
        }
        Ok(())
    }

    /// Fast path with the generator's frequency-domain operands in `dtype`: `Float32` (the
    /// default, equivalence-tested), or `Float16` (opt-in: ~5 % faster on M4 Pro, audio within
    /// ~0.03 dB median log-mel of the f32 path; see `tests/acoustic_side.rs`). `Bfloat16` works but
    /// is 10x less accurate than f16 for no extra speed.
    pub fn set_fast_dtype(&mut self, dtype: mlx_rs::Dtype) -> Result<()> {
        self.generator.disable_fft();
        self.generator.enable_fft(64, dtype)?;
        self.adain = Some(AdainKernels::new()?);
        Ok(())
    }

    /// The reference configuration (MLX ops only, no fused kernels in the generator).
    pub fn new_reference(w: &Weights) -> Result<Self> {
        let mut decode = vec![];
        for i in 0..4 {
            decode.push(AdainResBlk1d::load(w, &format!("decoder.decode.{i}"), i == 3)?);
        }
        Ok(Self {
            encode: AdainResBlk1d::load(w, "decoder.encode", false)?,
            decode,
            f0_conv: Conv1d::load_wn(w, "decoder.F0_conv", 2, 1, 1)?,
            n_conv: Conv1d::load_wn(w, "decoder.N_conv", 2, 1, 1)?,
            asr_res: Conv1d::load_wn(w, "decoder.asr_res.0", 1, 0, 1)?,
            generator: Generator::load(w)?,
            adain: None,
            bank: None,
        })
    }

    /// Every stored array (weights, kernel tables), for the model's materialisation check and
    /// seal (`docs/THREADING.md`).
    pub fn for_each_array(&self, f: &mut dyn FnMut(&Array)) {
        self.encode.for_each_array(f);
        for d in &self.decode {
            d.for_each_array(f);
        }
        for c in [&self.f0_conv, &self.n_conv, &self.asr_res] {
            c.for_each_array(f);
        }
        self.generator.for_each_array(f);
        if let Some(b) = &self.bank {
            b.for_each_array(f);
        }
        if let Some(k) = &self.adain {
            k.for_each_array(f);
        }
    }

    /// asr: [1, 512, F], f0/n: [1, 2F], s: [1, 128] (= ref_s[:, :128]). Returns audio [1, samples].
    pub fn forward(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, noise: &Noise) -> Result<Array> {
        self.forward_traced(asr, f0, n, s, noise, &mut Trace::off())
    }

    pub fn forward_traced(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, noise: &Noise, trace: &mut Trace) -> Result<Array> {
        ensure!(asr.ndim() == 3 && asr.shape()[0] == 1, "asr must be [1, 512, F], got {:?}", asr.shape());
        let frames = asr.shape()[2];
        ensure!(f0.shape() == [1, 2 * frames] && n.shape() == [1, 2 * frames], "f0/n must be [1, {}]", 2 * frames);
        let asr = asr.transpose_axes(&[0, 2, 1])?; // [1, F, 512]
        let proj = match (&self.bank, &self.adain) {
            (Some(b), Some(_)) => Some(b.project(s)?),
            _ => None,
        };
        let x = self.frontend_bank(&asr, f0, n, s, proj.as_ref(), trace)?;
        self.generator.forward_bank(&x, s, proj.as_ref(), f0, noise, trace)
    }

    /// `forward` with the generator's noise branches (`noise_res[i](noise_convs[i](har))`) on a
    /// CPU team while the calling thread drives the GPU main path (round 4c,
    /// `docs/perf/ACOUSTIC_LOG.md`). Fast path only.
    ///
    /// Order of work: the GPU computes the F0/N-dependent harmonic spectrum first (`har`, which
    /// is all the CPU branch needs), then the front end and stage 0's tap GEMM, while the CPU
    /// computes the noise branches of the stages in `h.cpu_noise`. Each joins in its stage's
    /// upsampling epilogue (the `+ x_source` add) as a host -> MLX array. The joins are data
    /// dependencies, so the result is a pure function of the inputs (the CPU branch is
    /// deterministic for any team size); it agrees with `forward` to ~1e-5 (the two engines'
    /// difference on that branch).
    pub fn forward_hybrid(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, noise: &Noise, h: &Hybrid) -> Result<Array> {
        if !h.profile {
            return self.forward_hybrid_timed(asr, f0, n, s, noise, h, None);
        }
        // `KOKORO_HYBRID_PROFILE`: the times of every call to stderr (the final eval included)
        let t = Instant::now();
        let mut tm = HybridTimes::default();
        let a = self.forward_hybrid_timed(asr, f0, n, s, noise, h, Some(&mut tm))?;
        a.eval()?;
        let m = |d: Duration| d.as_secs_f64() * 1e3;
        eprintln!(
            "hybrid F={}: har {:.2}, cpu done {:.2} / {:.2} (waited from {:.2} / {:.2}), built {:.2}, total {:.2} ms, in place {:?}",
            asr.shape()[2],
            m(tm.har),
            m(tm.cpu_done[0]),
            m(tm.cpu_done[1]),
            m(tm.wait_from[0]),
            m(tm.wait_from[1]),
            m(tm.built),
            m(t.elapsed()),
            tm.in_place
        );
        Ok(a)
    }

    /// `forward_hybrid`, recording when each piece became available (`HybridTimes`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hybrid_timed(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, noise: &Noise, h: &Hybrid, tm: Option<&mut HybridTimes>) -> Result<Array> {
        ensure!(asr.ndim() == 3 && asr.shape()[0] == 1 && asr.shape()[1] == 512, "asr must be [1, 512, F], got {:?}", asr.shape());
        let frames = asr.shape()[2];
        ensure!(frames >= 1, "asr must have at least one frame");
        ensure!(f0.shape() == [1, 2 * frames] && n.shape() == [1, 2 * frames], "f0/n must be [1, {}]", 2 * frames);
        let frames_u = frames as usize;
        self.forward_hybrid_core(frames_u, f0, s, noise, h, tm, false, |proj| {
            let asr_t = asr.transpose_axes(&[0, 2, 1])?;
            self.frontend_bank(&asr_t, f0, n, s, proj, &mut Trace::off())
        })
    }

    /// 3-way heterogeneous ANE + GPU + CPU hybrid decoder: starts `harmonic_spec(f0)` on the GPU
    /// first (`async_eval`), then invokes `make_xpre()` (e.g. M4 ANE fused `N + decoder frontend`)
    /// **in parallel with the GPU harmonic source**, and feeds the resulting `[1, 2F, 512]` tensor
    /// directly into the GPU+CPU hybrid generator (`x_activated = true` when `LeakyReLU(0.1)` was
    /// already applied on ANE).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_hybrid_from_xpre_fn<F>(
        &self,
        frames: usize,
        f0: &Array,
        s: &Array,
        noise: &Noise,
        h: &Hybrid,
        x_activated: bool,
        make_xpre: F,
    ) -> Result<Array>
    where
        F: FnOnce() -> Result<Array>,
    {
        ensure!(frames >= 1, "frames must be >= 1");
        ensure!(f0.shape() == [1, 2 * frames as i32], "f0 must be [1, {}], got {:?}", 2 * frames, f0.shape());
        self.forward_hybrid_core(frames, f0, s, noise, h, None, x_activated, |_| make_xpre())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hybrid_core<F>(
        &self,
        frames: usize,
        f0: &Array,
        s: &Array,
        noise: &Noise,
        h: &Hybrid,
        mut tm: Option<&mut HybridTimes>,
        x_activated: bool,
        make_xpre: F,
    ) -> Result<Array>
    where
        F: FnOnce(Option<&Array>) -> Result<Array>,
    {
        let t_start = Instant::now();
        let (Some(k), Some(_)) = (self.generator.fft.as_ref(), self.adain.as_ref()) else {
            bail!("forward_hybrid needs the fast path (Decoder::set_fast(true))");
        };
        ensure!(s.shape() == [1, 128], "s must be [1, 128], got {:?}", s.shape());
        let gen = &self.generator;
        let (t0, th) = h.cpu.stage_lengths(frames);
        let s_host = {
            let a = s.reshape(&[128])?.as_dtype(mlx_rs::Dtype::Float32)?;
            a.eval()?;
            a.as_slice::<f32>().to_vec()
        };
        let proj = match &self.bank {
            Some(b) => Some(b.project(s)?),
            None => None,
        };
        // 1. what the CPU branch needs: F0 -> harmonic source -> STFT (submitted in its own
        //    async_eval first so `har.eval()` wakes the CPU branch as soon as `har` finishes,
        //    while `gpu_xs[0]` and `make_xpre()` (e.g. M4 ANE frontend) overlap right behind it).
        let har = gen.harmonic_spec(f0, noise, &mut Trace::off())?;
        mlx_rs::transforms::async_eval([&har])?;
        let mut gpu_xs: [Option<Array>; 2] = [None, None];
        for (i, g) in gpu_xs.iter_mut().enumerate() {
            if !h.cpu_noise[i] {
                *g = Some(gen.hybrid_noise_gpu(k, i, &har, s, proj.as_ref())?);
            }
        }
        if let Some(gx) = &gpu_xs[0] {
            mlx_rs::transforms::async_eval([gx])?;
        }
        if let Some(gx) = &gpu_xs[1] {
            mlx_rs::transforms::async_eval([gx])?;
        }
        // 2. the main path up to stage 0's join (runs on ANE while GPU computes har + gpu_xs[0]!)
        let x = make_xpre(proj.as_ref())?;
        ensure!(x.shape() == [1, 2 * frames as i32, 512], "x_pre {:?}, expected [1, {}, 512]", x.shape(), 2 * frames);
        let ym0 = gen.hybrid_taps(0, &x, x_activated)?;
        mlx_rs::transforms::async_eval([&ym0])?;
        let need_cpu_noise = h.cpu_noise.iter().any(|&b| b);
        if need_cpu_noise {
            har.eval()?;
            ensure!(har.shape() == [1, th as i32, 22], "har {:?}, expected [1, {th}, 22]", har.shape());
        }
        let har_host: &[f32] = if need_cpu_noise { har.as_slice::<f32>() } else { &[] };
        let t_har = t_start.elapsed();
        let cpu = &*h.cpu;
        let (workers, cpu_noise) = (h.workers, h.cpu_noise);
        let lens = [(t0, cpu.stage_channels(0)), (th, cpu.stage_channels(1))];
        // 3. the CPU branches' outputs: page-aligned host buffers that MLX arrays read in place
        // (`hostarray`), so the GPU graph after each join is built while the CPU still works.
        // Declared before the scope: they outlive the side thread that writes them.
        let mut bound: [Option<(Arc<PageBuf>, Option<Array>)>; 2] = [None, None];
        for i in 0..2 {
            if cpu_noise[i] {
                bound[i] = Some(h.pages.bind(lens[i].0, lens[i].1)?);
            }
        }
        let bufs: [Option<Arc<PageBuf>>; 2] = [0, 1].map(|i| bound[i].as_ref().map(|b| b.0.clone()));
        let s_ref = &s_host;
        let cpu_mrf1 = h.mrf1_branch(frames);
        // Run stage 0 and stage 1's noise branch inside the thread scope; if we are splitting
        // stage 1's MRF, exit the scope right after stage 1's noise branch finishes so `h.scratch`
        // is guaranteed free before the calling thread runs the CPU MRF branch.
        let stage1 = std::thread::scope(|scope| -> Result<Result<Array, (Array, Array, Array, crate::istftnet::PendingInv, usize)>> {
            let (tx, rx) = std::sync::mpsc::channel::<(usize, Result<()>, Duration)>();
            if need_cpu_noise {
                let side = std::thread::Builder::new().name("kokoro-hybrid-side".into());
                side.spawn_scoped(scope, move || {
                    let mut sc = h.scratch.lock().unwrap_or_else(|e| e.into_inner());
                    for (i, b) in bufs.iter().enumerate() {
                        if let Some(pb) = b {
                            let (t, c) = lens[i];
                            // SAFETY: (hostarray contract) the calling thread evaluates nothing that
                            // depends on this buffer's array before it receives this branch's
                            // message below, and the buffer came from the pool unshared.
                            let out = unsafe { pb.slice_mut(t * c) };
                            let r = cpu.noise_branch(i, har_host, frames, s_ref, workers, out, &mut sc);
                            let failed = r.is_err();
                            if tx.send((i, r, t_start.elapsed())).is_err() || failed {
                                return;
                            }
                        }
                    }
                })?;
            }
            // Wait for CPU branch `i`; returns the array to join (a copy if MLX did not bind the
            // buffer in place).
            let wait = |i: usize, tm: &mut Option<&mut HybridTimes>| -> Result<Option<Array>> {
                let t_wait = t_start.elapsed();
                let (j, r, t_done) = rx.recv().map_err(|_| anyhow::anyhow!("hybrid: the CPU side branch ended without a result"))?;
                ensure!(j == i, "hybrid: CPU branch {j} arrived for stage {i}");
                r?;
                let t_recv = t_start.elapsed();
                let copy = match &bound[i] {
                    Some((pb, None)) => {
                        let (t, c) = lens[i];
                        // SAFETY: the writer is done (message received) and wrote nothing since.
                        let v: &[f32] = unsafe { pb.slice_mut(t * c) };
                        Some(Array::from_slice(v, &[1, t as i32, c as i32]))
                    }
                    _ => None,
                };
                if let Some(tm) = tm.as_deref_mut() {
                    tm.cpu_done[i] = t_done;
                    tm.wait_from[i] = t_wait;
                    tm.joined[i] = t_recv;
                    tm.handoff[i] = t_start.elapsed() - t_recv;
                }
                Ok(copy)
            };
            // stage i's branch for graph building now: the GPU's, or the bound CPU buffer
            let early = |i: usize, gpu: &Option<Array>| -> Option<Array> { gpu.clone().or_else(|| bound[i].as_ref().and_then(|b| b.1.clone())) };
            // ---- stage 0 (the branch must be complete before anything that depends on it is evaluated)
            let xs0 = early(0, &gpu_xs[0]);
            let (y0, ym1) = match xs0 {
                Some(xs) => {
                    let y0 = gen.hybrid_join(k, 0, &ym0, &xs, s, proj.as_ref())?;
                    let ym1 = gen.hybrid_taps(1, &y0, true)?;
                    if cpu_noise[0] {
                        wait(0, &mut tm)?;
                    }
                    (y0, ym1)
                }
                None => {
                    let xs = wait(0, &mut tm)?.context("hybrid: stage-0 branch")?;
                    let y0 = gen.hybrid_join(k, 0, &ym0, &xs, s, proj.as_ref())?;
                    let ym1 = gen.hybrid_taps(1, &y0, true)?;
                    (y0, ym1)
                }
            };
            drop(y0);
            mlx_rs::transforms::async_eval([&ym1])?;
            // ---- stage 1
            if let Some(cpu_br) = cpu_mrf1 {
                let (xu, part, r_other, pending_r2) = match early(1, &gpu_xs[1]) {
                    Some(xs) => {
                        let (xu, part) = gen.hybrid_ups_epilogue(k, 1, &ym1, &xs)?;
                        let (r_other, pending_r2) = gen.hybrid_mrf_start(k, 1, cpu_br, &xu, part.clone(), s, proj.as_ref())?;
                        if cpu_noise[1] {
                            wait(1, &mut tm)?;
                        }
                        (xu, part, r_other, pending_r2)
                    }
                    None => {
                        let xs = wait(1, &mut tm)?.context("hybrid: stage-1 branch")?;
                        let (xu, part) = gen.hybrid_ups_epilogue(k, 1, &ym1, &xs)?;
                        let (r_other, pending_r2) = gen.hybrid_mrf_start(k, 1, cpu_br, &xu, part.clone(), s, proj.as_ref())?;
                        (xu, part, r_other, pending_r2)
                    }
                };
                return Ok(Err((xu, part, r_other, pending_r2, cpu_br)));
            }
            let audio = match early(1, &gpu_xs[1]) {
                Some(xs) => {
                    let y1 = gen.hybrid_join(k, 1, &ym1, &xs, s, proj.as_ref())?;
                    let audio = gen.hybrid_post(&y1)?;
                    if cpu_noise[1] {
                        wait(1, &mut tm)?;
                    }
                    audio
                }
                None => {
                    let xs = wait(1, &mut tm)?.context("hybrid: stage-1 branch")?;
                    let y1 = gen.hybrid_join(k, 1, &ym1, &xs, s, proj.as_ref())?;
                    gen.hybrid_post(&y1)?
                }
            };
            Ok(Ok(audio))
        })?;
        let audio = match stage1 {
            Ok(audio) => audio,
            Err((xu, part, r_other, pending_r2, cpu_br)) => {
                // Separate `async_eval` calls: `xu` gets its own Metal event so `xu.eval()`
                // returns as soon as `ups_epilogue` finishes. Submit `r_other` ahead of `xu.eval()`
                // to eliminate any GPU bubble, then launch `cpu.mrf_resblock` BEFORE submitting
                // `pending_r2` so that on long utterances (c6/c7, where >10 command buffers hit
                // MLX's MAX_ACTIVE_TASKS backpressure) the CPU runs in parallel instead of waiting
                // behind `async_eval(pending_r2)`.
                let xu_f32 = if xu.dtype() == mlx_rs::Dtype::Float32 { xu } else { xu.as_dtype(mlx_rs::Dtype::Float32)? };
                mlx_rs::transforms::async_eval([&xu_f32, &part])?;
                mlx_rs::transforms::async_eval([&r_other])?;
                xu_f32.eval()?;
                let c1 = cpu.stage_channels(1);
                ensure!(xu_f32.shape() == [1, th as i32, c1 as i32], "hybrid mrf1: xu {:?}, expected [1, {th}, {c1}]", xu_f32.shape());
                let xu_host: &[f32] = xu_f32.as_slice::<f32>();
                let (mrf_pb, mrf_bound) = h.pages.bind(th, c1)?;
                std::thread::scope(|scope| -> Result<()> {
                    let pb = &mrf_pb;
                    let side = std::thread::Builder::new().name("kokoro-hybrid-mrf1".into()).spawn_scoped(scope, move || -> Result<()> {
                        let mut sc = h.scratch.lock().unwrap_or_else(|e| e.into_inner());
                        // SAFETY: `pb` came from `PagePool` unshared, and nothing that reads
                        // `mrf_bound` is built or evaluated until after this scope joins.
                        let out = unsafe { pb.slice_mut(th * c1) };
                        cpu.mrf_resblock(1, cpu_br, xu_host, th, s_ref, workers, out, &mut sc)
                    })?;
                    let mut sub: Vec<&Array> = vec![&pending_r2.x_res];
                    sub.extend(pending_r2.yf.iter());
                    mlx_rs::transforms::async_eval(sub)?;
                    side.join().map_err(|_| anyhow::anyhow!("hybrid mrf1: side thread panicked"))?
                })?;
                let r_cpu = match mrf_bound {
                    Some(a) => a,
                    None => {
                        // SAFETY: `mrf_resblock` finished writing `mrf_pb` above.
                        let v: &[f32] = unsafe { mrf_pb.slice_mut(th * c1) };
                        Array::from_slice(v, &[1, th as i32, c1 as i32])
                    }
                };
                let y1 = gen.hybrid_mrf_finish(k, 1, cpu_br, &r_cpu, &r_other, pending_r2)?;
                gen.hybrid_post(&y1)?
            }
        };
        if let Some(tm) = tm.as_deref_mut() {
            tm.har = t_har;
            tm.built = t_start.elapsed();
            tm.in_place = [0, 1].map(|i| matches!(&bound[i], Some((_, Some(_)))));
        }
        Ok(audio)
    }

    /// Everything before the generator. `asr`: `[1, F, 512]` (NLC). Returns `[1, 2F, 512]`.
    pub fn frontend(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, trace: &mut Trace) -> Result<Array> {
        self.frontend_bank(asr, f0, n, s, None, trace)
    }

    pub fn prepare_ane_frontend_only(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, trace: &mut Trace) -> Result<Array> {
        let proj = match (&self.bank, &self.adain) {
            (Some(b), Some(_)) => Some(b.project(s)?),
            _ => None,
        };
        self.frontend_bank(asr, f0, n, s, proj.as_ref(), trace)
    }

    /// GPU-accelerated ANE preparation: computes `(x_pre [1, 2F, 512], har [1, 120F+1, 22])` in
    /// NLC f32 layout (lazy; caller evaluates both in a single MLX batch).
    pub fn prepare_ane_gpu(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, noise: &Noise) -> Result<(Array, Array)> {
        ensure!(asr.ndim() == 3 && asr.shape()[0] == 1, "asr must be [1, 512, F], got {:?}", asr.shape());
        let frames = asr.shape()[2];
        ensure!(f0.shape() == [1, 2 * frames] && n.shape() == [1, 2 * frames], "f0/n must be [1, {}]", 2 * frames);
        let asr = asr.transpose_axes(&[0, 2, 1])?; // [1, F, 512]
        let proj = match (&self.bank, &self.adain) {
            (Some(b), Some(_)) => Some(b.project(s)?),
            _ => None,
        };
        let mut trace = Trace::off();
        let x = self.frontend_bank(&asr, f0, n, s, proj.as_ref(), &mut trace)?;
        let har = self.generator.harmonic_spec(f0, noise, &mut trace)?;
        Ok((x, har))
    }

    /// Variable-length batched GPU ANE prep sharing ONE weight read across `asrs.len()` utterances
    /// through `encode` and `decode[0..3]` (zero padding, exact per-utterance boundaries & InstanceNorm!).
    pub fn prepare_ane_gpu_batch(
        &self,
        asrs: &[Array],
        f0s: &[Array],
        ns: &[Array],
        ss: &[Array],
        noises: &[&Noise],
        front_f16: bool,
    ) -> Result<Vec<(Array, Array)>> {
        let b_n = asrs.len();
        if b_n == 0 {
            return Ok(vec![]);
        }
        let Some(k) = self.adain.as_ref() else {
            return (0..b_n)
                .map(|i| self.prepare_ane_gpu(&asrs[i], &f0s[i], &ns[i], &ss[i], noises[i]))
                .collect();
        };
        let proj_vec = match &self.bank {
            Some(b) => Some(b.project_batch(ss)?),
            None => None,
        };
        let projs: Vec<Option<&Array>> = match &proj_vec {
            Some(v) => v.iter().map(Some).collect(),
            None => vec![None; b_n],
        };
        let mut asr_nlcs = Vec::with_capacity(b_n);
        let mut f0cs = Vec::with_capacity(b_n);
        let mut ncs = Vec::with_capacity(b_n);
        let mut xs = Vec::with_capacity(b_n);
        let mut asr_ress = Vec::with_capacity(b_n);
        for i in 0..b_n {
            let asr = asrs[i].transpose_axes(&[0, 2, 1])?; // [1, F, 512]
            let t2 = f0s[i].shape()[1];
            let f0c = self.f0_conv.forward(&f0s[i].reshape(&[1, t2, 1])?)?;
            let nc = self.n_conv.forward(&ns[i].reshape(&[1, t2, 1])?)?;
            xs.push(ops::concatenate(&[&asr, &f0c, &nc], 2)?);
            asr_ress.push(self.asr_res.forward(&asr)?);
            asr_nlcs.push(asr);
            f0cs.push(f0c);
            ncs.push(nc);
        }
        let _ = asr_nlcs;
        xs = self.encode.forward_fast_bank_batch(k, &xs, ss, &projs, front_f16)?;
        for block in &self.decode {
            for i in 0..b_n {
                xs[i] = ops::concatenate(&[&xs[i], &asr_ress[i], &f0cs[i], &ncs[i]], 2)?;
            }
            xs = block.forward_fast_bank_batch(k, &xs, ss, &projs, front_f16)?;
        }
        let mut trace = Trace::off();
        let mut out = Vec::with_capacity(b_n);
        for (i, x) in xs.into_iter().enumerate() {
            let har = self.generator.harmonic_spec(&f0s[i], noises[i], &mut trace)?;
            out.push((x, har));
        }
        Ok(out)
    }

    fn frontend_bank(&self, asr: &Array, f0: &Array, n: &Array, s: &Array, proj: Option<&Array>, trace: &mut Trace) -> Result<Array> {
        let use_f16 = self.generator.is_fast_f16() && !trace.record;
        let t2 = f0.shape()[1];
        let f0c = self.f0_conv.forward(&f0.reshape(&[1, t2, 1])?)?;
        let nc = self.n_conv.forward(&n.reshape(&[1, t2, 1])?)?;
        trace.stage("F0_conv", &f0c, Layout::Ncl)?;
        trace.stage("N_conv", &nc, Layout::Ncl)?;
        let x = ops::concatenate(&[asr, &f0c, &nc], 2)?;
        let mut x = self.encode.forward_with_bank_f16(self.adain.as_ref(), &x, s, proj, use_f16)?;
        trace.stage("encode", &x, Layout::Ncl)?;
        let asr_res = self.asr_res.forward(asr)?;
        trace.stage("asr_res", &asr_res, Layout::Ncl)?;
        // upstream concatenates the residual inputs until (and including) the first upsampling block
        for (i, block) in self.decode.iter().enumerate() {
            x = ops::concatenate(&[&x, &asr_res, &f0c, &nc], 2)?;
            x = block.forward_with_bank_f16(self.adain.as_ref(), &x, s, proj, use_f16)?;
            trace.stage(&format!("decode{i}"), &x, Layout::Ncl)?;
        }
        Ok(x)
    }
}
