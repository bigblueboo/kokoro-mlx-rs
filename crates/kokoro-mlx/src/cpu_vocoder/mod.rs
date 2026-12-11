//! A second acoustic engine on the CPU (Accelerate + NEON, no MLX in its forward pass): the
//! F0/N predictor's residual blocks and the whole decoder (front end, harmonic source + STFT,
//! iSTFTNet generator, iSTFT). It computes the same function as `F0NPredictor::forward_shared` +
//! `Decoder::forward`, so a scheduler can run some utterances here while the GPU runs the rest.
//!
//! The forward pass is SPMD on a team of `workers` threads (`team.rs`). Every partition of work
//! into blocks depends only on the utterance, never on the team size or on timing, and every
//! reduction (the InstanceNorm statistics) is merged in block order, so the output is a pure
//! function of the inputs (the same bytes for any team size; `tests/cpu_vocoder.rs`).
//!
//! Numerics: f32 throughout, with the weight-norm folding and transform matrices in f64. The
//! generator convolutions are Winograd F(4, 3) (k = 3) and 32-point overlap-save real DFTs
//! (k = 7, 11) as on the GPU; the harmonic source is bit-identical to the GPU's (same SLEEF
//! ports); against the GPU path the audio agrees to ~1-2e-5 rel. L2 given the same F0 / N (the
//! F0 / N predictor itself to ~2e-7).

mod blocks;
mod conv;
mod diag;
mod pipe;
pub mod hybrid;
mod source;
mod tables;
mod team;
mod xform;

#[doc(hidden)]
pub use xform::bench_transforms;
/// Per-category hardware-counter totals of the engine's work items (`KOKORO_CPU_DIAG=1`;
/// round 5 diagnostics), and their reset.
pub use diag::{report as diag_report, reset as diag_reset};
/// Mixing arithmetic of the generator convs (round 5; integer modes are opt-in and run the SME
/// conv path).
pub use conv::Precision as CpuPrecision;

use crate::istftnet::{Noise, HARMONICS, UPSAMPLE_SCALE};
use crate::stft::{HOP, N_BINS, N_FFT};
use crate::weights::Weights;
use anyhow::{ensure, Context, Result};
use blocks::{BlkScratch, Fc, ResBlk, SmeBufs};
use conv::{slot_len, Aff, Alg, Epi, GenConv, Io, Precision, Scratch, Stats};
use mlx_rs::{Array, Dtype};
use std::collections::HashMap;
use std::sync::Mutex;
use team::{Buf, Ctx};

// ---------------------------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------------------------

/// The checkpoint tensors the CPU engine uses, copied to plain host vectors (`Send`, unlike the
/// MLX arrays of `Weights`), so that the engine can be built on another thread.
pub struct HostWeights {
    map: HashMap<String, (Vec<f32>, Vec<usize>)>,
}

impl HostWeights {
    /// Copy every `decoder.*` tensor and the F0/N predictor's blocks and projections.
    pub fn extract(w: &Weights) -> Result<Self> {
        Self::extract_impl(w, true)
    }

    /// Copy only the F0/N + decoder front-end + harmonic source weights needed by
    /// `CpuAcoustic::prepare_ane` (skips the ~150 MB generator conv/resblock weights and their
    /// ~150 ms transform-domain build when the CPU vocoder lane is off).
    pub fn extract_frontend(w: &Weights) -> Result<Self> {
        Self::extract_impl(w, false)
    }

    fn extract_impl(w: &Weights, full_generator: bool) -> Result<Self> {
        let mut map = HashMap::new();
        for key in w.keys() {
            let wanted = if full_generator {
                key.starts_with("decoder.")
                    || ["predictor.F0.", "predictor.N.", "predictor.F0_proj.", "predictor.N_proj."].iter().any(|p| key.starts_with(p))
            } else {
                key.starts_with("decoder.generator.m_source.")
                    || (key.starts_with("decoder.") && !key.starts_with("decoder.generator."))
                    || ["predictor.F0.", "predictor.N.", "predictor.F0_proj.", "predictor.N_proj."].iter().any(|p| key.starts_with(p))
            };
            if wanted {
                let a = w.get(key)?.as_dtype(Dtype::Float32)?.contiguous()?;
                a.eval()?;
                let shape = a.shape().iter().map(|&d| d as usize).collect();
                map.insert(key.clone(), (a.as_slice::<f32>().to_vec(), shape));
            }
        }
        Ok(Self { map })
    }
    fn get(&self, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        self.map.get(key).cloned().with_context(|| format!("missing weight: {key}"))
    }
    fn contains(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }
}

fn host(w: &HostWeights, key: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    w.get(key)
}

fn host_opt(w: &HostWeights, key: &str) -> Result<Option<Vec<f32>>> {
    if w.contains(key) {
        Ok(Some(host(w, key)?.0))
    } else {
        Ok(None)
    }
}

/// `g * v / ||v||` (norm over every axis but 0) in f64, in the stored PyTorch layout.
fn weight_norm(w: &HostWeights, prefix: &str) -> Result<(Vec<f32>, Vec<usize>)> {
    let (v, sh) = host(w, &format!("{prefix}.weight_v"))?;
    let (g, _) = host(w, &format!("{prefix}.weight_g"))?;
    let n0 = sh[0];
    let per = v.len() / n0;
    ensure!(g.len() == n0, "{prefix}: weight_g has {} values for {n0} rows", g.len());
    let mut out = vec![0f32; v.len()];
    for o in 0..n0 {
        let row = &v[o * per..(o + 1) * per];
        let norm = row.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt();
        let sc = g[o] as f64 / norm;
        for (d, &x) in out[o * per..(o + 1) * per].iter_mut().zip(row) {
            *d = (x as f64 * sc) as f32;
        }
    }
    Ok((out, sh))
}

/// Conv1d weight `[out][in][k]` -> taps `[k][in][out]`.
fn conv_taps(wt: &[f32], sh: &[usize]) -> Vec<f32> {
    let (co, ci, k) = (sh[0], sh[1], sh[2]);
    let mut t = vec![0f32; k * ci * co];
    for o in 0..co {
        for c in 0..ci {
            for j in 0..k {
                t[(j * ci + c) * co + o] = wt[(o * ci + c) * k + j];
            }
        }
    }
    t
}

fn load_fc(w: &HostWeights, prefix: &str) -> Result<Fc> {
    let (wt, sh) = host(w, &format!("{prefix}.fc.weight"))?;
    let (b, _) = host(w, &format!("{prefix}.fc.bias"))?;
    ensure!(sh.len() == 2 && sh[0] == b.len(), "{prefix}: fc shapes");
    Ok(Fc { w: wt, b })
}

fn load_resblk(w: &HostWeights, prefix: &str, upsample: bool) -> Result<ResBlk> {
    let p = |n: &str| format!("{prefix}.{n}");
    let (w1, s1) = weight_norm(w, &p("conv1"))?;
    let (w2, s2) = weight_norm(w, &p("conv2"))?;
    let (cout, cin) = (s1[0], s1[1]);
    ensure!(s1[2] == 3 && s2 == [cout, cout, 3], "{prefix}: unexpected conv shapes {s1:?} {s2:?}");
    let sc = if w.contains(&p("conv1x1.weight_v")) {
        let (ws, ss) = weight_norm(w, &p("conv1x1"))?;
        ensure!(ss == [cout, cin, 1], "{prefix}: conv1x1 shape {ss:?}");
        Some((conv_taps(&ws, &ss), host_opt(w, &p("conv1x1.bias"))?))
    } else {
        ensure!(cin == cout, "{prefix}: no shortcut conv but {cin} != {cout}");
        None
    };
    let pool = if upsample {
        let (pw, ps) = weight_norm(w, &p("pool"))?;
        ensure!(ps == [cin, 1, 3], "{prefix}: pool shape {ps:?}");
        let tap = |j: usize| (0..cin).map(|c| pw[c * 3 + j]).collect::<Vec<f32>>();
        Some([tap(0), tap(1), tap(2), host(w, &p("pool.bias"))?.0])
    } else {
        None
    };
    Ok(ResBlk {
        cin,
        cout,
        norm1: load_fc(w, &p("norm1"))?,
        norm2: load_fc(w, &p("norm2"))?,
        w1: conv_taps(&w1, &s1),
        b1: host(w, &p("conv1.bias"))?.0,
        w2: conv_taps(&w2, &s2),
        b2: host(w, &p("conv2.bias"))?.0,
        sc,
        pool,
        pk: None,
    })
    .map(|mut b| {
        if sme_blocks() {
            b.pack_sme();
        }
        b
    })
}

/// F0/N and front-end blocks on the SME kernel (round 4c): with SME2 unless
/// `KOKORO_CPU_SME_BLK=0`.
fn sme_blocks() -> bool {
    crate::sme::available() && !std::env::var("KOKORO_CPU_SME_BLK").is_ok_and(|v| v == "0")
}

/// Generator resblock (`AdaINResBlock1`) on the CPU.
struct GenRes {
    c: usize,
    conv1: Vec<GenConv>,
    conv2: Vec<GenConv>,
    ad1: Vec<Fc>,
    ad2: Vec<Fc>,
    /// (alpha, 1 / alpha)
    al1: Vec<(Vec<f32>, Vec<f32>)>,
    al2: Vec<(Vec<f32>, Vec<f32>)>,
}

/// The algorithm a generator conv runs with (`conv::Alg`). Default: the round-4 Accelerate
/// path, Winograd F(4, 3) and 32-point FFTs. With `KOKORO_CPU_SME_CONV=1` and SME2 (round 4c,
/// `sme_conv`): NEON tile transforms + the SME mixing kernel in the pipelined passes, Winograd
/// F(6, 3) for k = 3 and 32-point real DFTs with Gauss's 3-multiplication product otherwise.
fn alg_for(k: usize, prec: Precision) -> Alg {
    if sme_conv() || (prec != Precision::F32 && crate::sme::available()) {
        return match k {
            3 if std::env::var("KOKORO_CPU_K3").is_ok_and(|v| v == "wino4") => Alg::Sme(xform::Xf::Wino4),
            3 => Alg::Sme(xform::Xf::Wino6),
            _ => Alg::Sme(xform::Xf::Fft32),
        };
    }
    match k {
        3 => Alg::Wino,
        _ => Alg::Fft(32),
    }
}

/// The pipelined SME conv path for the generator convs is opt-in (`KOKORO_CPU_SME_CONV=1`, with
/// `sme::available()`). Standalone it ties Accelerate (c4_10s 133.6 vs 134.9 ms), but with the
/// GPU decoding at the same time it is much slower (216 vs 165 ms): its NEON -> SME -> NEON
/// hand-offs move each block's transform-domain data between cores, which suffers under the
/// GPU's memory traffic (round 4c log).
fn sme_conv() -> bool {
    crate::sme::available() && std::env::var("KOKORO_CPU_SME_CONV").is_ok_and(|v| v == "1")
}

/// Stage-0 (C = 256) convs switch to the direct algorithm below this many rows (env
/// `KOKORO_CPU_DIRECT_BELOW` overrides it, for measurement).
fn direct_below(c: usize, prec: Precision) -> usize {
    if c < 256 {
        return 0;
    }
    let def = if sme_conv() || (prec != Precision::F32 && crate::sme::available()) { 0 } else { DIRECT_BELOW };
    std::env::var("KOKORO_CPU_DIRECT_BELOW").ok().and_then(|v| v.parse().ok()).unwrap_or(def)
}
/// Measured (round 4): direct wins below ~1500 rows (c0_hi: stage 0 10.8 -> 8.8 ms), FFT above.
const DIRECT_BELOW: usize = 1500;

fn load_genres(w: &HostWeights, prefix: &str, k: usize, prec: Precision) -> Result<GenRes> {
    let mut r = GenRes { c: 0, conv1: vec![], conv2: vec![], ad1: vec![], ad2: vec![], al1: vec![], al2: vec![] };
    let alpha = |key: String| -> Result<(Vec<f32>, Vec<f32>)> {
        let (a, _) = host(w, &key)?;
        let inv = a.iter().map(|&x| 1.0 / x).collect();
        Ok((a, inv))
    };
    for (j, d) in [1usize, 3, 5].into_iter().enumerate() {
        let mk = |name: String, d: usize| -> Result<GenConv> {
            let (wt, sh) = weight_norm(w, &name)?;
            ensure!(sh[0] == sh[1] && sh[2] == k, "{name}: unexpected shape {sh:?}");
            let b = host(w, &format!("{name}.bias"))?.0;
            let taps = conv_taps(&wt, &sh);
            let below = direct_below(sh[0], prec);
            let cv = GenConv::new(taps.clone(), b, k, d, alg_for(k, prec)).with_precision(prec);
            Ok(if below > 0 { cv.with_direct_below(taps, below) } else { cv })
        };
        r.conv1.push(mk(format!("{prefix}.convs1.{j}"), d)?);
        r.conv2.push(mk(format!("{prefix}.convs2.{j}"), 1)?);
        r.ad1.push(load_fc(w, &format!("{prefix}.adain1.{j}"))?);
        r.ad2.push(load_fc(w, &format!("{prefix}.adain2.{j}"))?);
        r.al1.push(alpha(format!("{prefix}.alpha1.{j}"))?);
        r.al2.push(alpha(format!("{prefix}.alpha2.{j}"))?);
    }
    r.c = r.conv1[0].c;
    Ok(r)
}

/// Weight-normed `ConvTranspose1d` as `[C_in][k C_out]` (column `j C_out + o`).
struct Ups {
    w: Vec<f32>,
    b: Vec<f32>,
    cin: usize,
    cout: usize,
    k: usize,
    s: usize,
    p: usize,
}

fn load_ups(w: &HostWeights, prefix: &str, s: usize) -> Result<Ups> {
    let (wt, sh) = weight_norm(w, prefix)?; // [in, out, k], norm per input channel
    let (cin, cout, k) = (sh[0], sh[1], sh[2]);
    ensure!(k % s == 0, "{prefix}: kernel {k} not a multiple of stride {s}");
    let mut m = vec![0f32; cin * k * cout];
    for c in 0..cin {
        for o in 0..cout {
            for j in 0..k {
                m[c * k * cout + j * cout + o] = wt[(c * cout + o) * k + j];
            }
        }
    }
    Ok(Ups { w: m, b: host(w, &format!("{prefix}.bias"))?.0, cin, cout, k, s, p: (k - s) / 2 })
}

/// Reusable host buffers (the big activations of one forward pass), so that a long run does not
/// page-fault fresh memory for every utterance.
#[derive(Default)]
struct Arena {
    bufs: Vec<Vec<f32>>,
    /// shared state and block slots of the pipelined SME conv passes
    pipe: pipe::Pipe,
}

impl Arena {
    /// Buffer `i`, at least `n` floats (contents unspecified).
    fn get(&mut self, i: usize, n: usize) -> Buf {
        while self.bufs.len() <= i {
            self.bufs.push(vec![]);
        }
        let b = &mut self.bufs[i];
        if b.len() < n {
            b.resize(n, 0.0);
        }
        Buf::of(&mut b[..n])
    }
}

/// The CPU acoustic engine (see the module documentation). `Send + Sync`; a forward pass uses
/// `workers` threads (the caller's plus `workers - 1` scoped ones).
pub struct CpuAcoustic {
    workers: usize,
    // F0/N predictor after the shared BiLSTM
    f0_blocks: Vec<ResBlk>,
    n_blocks: Vec<ResBlk>,
    /// 1x1 projections 256 -> 1: weight `[256]`, bias
    f0_proj: (Vec<f32>, f32),
    n_proj: (Vec<f32>, f32),
    // decoder front end
    encode: ResBlk,
    decode: Vec<ResBlk>,
    /// F0_conv / N_conv (1 -> 1, k = 3, stride 2): taps, bias
    f0_conv: ([f32; 3], f32),
    n_conv: ([f32; 3], f32),
    /// asr_res 1x1, `[512][64]`, bias `[64]`
    asr_res: (Vec<f32>, Vec<f32>),
    // generator
    lin_w: Vec<f32>,
    lin_b: f32,
    /// noise_convs.0: k = 12, stride 6, padding 3, 22 -> 256: `[12 * 22][256]`, bias
    nconv0: (Vec<f32>, Vec<f32>),
    /// noise_convs.1: 1x1, 22 -> 128: `[22][128]`, bias
    nconv1: (Vec<f32>, Vec<f32>),
    noise_res: Vec<GenRes>,
    ups: Vec<Ups>,
    resblocks: Vec<GenRes>,
    /// conv_post: 128 -> 22, k = 7, padding 3: taps `[7][128][22]`, bias
    post: (Vec<f32>, Vec<f32>),
    istft_inv: Vec<f32>,
    arena: Mutex<Arena>,
    /// Separate arena for `prepare_ane` so ANE frontend prep never blocks behind `run_decoder`.
    ane_arena: Mutex<Arena>,
    /// `KOKORO_CPU_ACOUSTIC_PROFILE` set: print per-phase times of every forward pass to stderr
    profile: bool,
    /// `KOKORO_CPU_ACOUSTIC_PROFILE=2`: also per-resblock times of worker 0
    profile_detail: bool,
}

/// Rows per block of the row-blocked phases (noise convs, upsampling epilogues, conv_post).
const ROWS: usize = 480;

/// Every AdaIN `fc(s)` of one generator resblock: `[j] -> (h1, h2)`.
type RbStyle = Vec<(Vec<f32>, Vec<f32>)>;

fn rb_style(r: &GenRes, s: &[f32]) -> RbStyle {
    (0..3).map(|j| (r.ad1[j].project(s), r.ad2[j].project(s))).collect()
}

impl CpuAcoustic {
    /// Build from the checkpoint (`decoder.*`, `predictor.F0.*` / `N.*` / `*_proj`). `workers`:
    /// the team size of a forward pass (>= 1).
    pub fn new(w: &Weights, workers: usize) -> Result<Self> {
        Self::from_host(&HostWeights::extract(w)?, workers)
    }

    /// `new` from extracted host weights (on any thread). The generator convolutions'
    /// transform-domain weights are prepared on several threads.
    pub fn from_host(w: &HostWeights, workers: usize) -> Result<Self> {
        Self::from_host_with(w, workers, Precision::F32)
    }

    /// `from_host` with the generator convs' mixing arithmetic (`CpuPrecision`; the integer
    /// modes need SME2 and fall back to f32 without it).
    pub fn from_host_with(w: &HostWeights, workers: usize, prec: Precision) -> Result<Self> {
        let g = "decoder.generator";
        let mut f0_blocks = vec![];
        let mut n_blocks = vec![];
        for i in 0..3 {
            f0_blocks.push(load_resblk(w, &format!("predictor.F0.{i}"), i == 1)?);
            n_blocks.push(load_resblk(w, &format!("predictor.N.{i}"), i == 1)?);
        }
        let proj = |name: &str| -> Result<(Vec<f32>, f32)> {
            let (wt, sh) = host(w, &format!("predictor.{name}.weight"))?;
            ensure!(sh == [1, 256, 1], "{name}: shape {sh:?}");
            Ok((wt, host(w, &format!("predictor.{name}.bias"))?.0[0]))
        };
        let small = |name: &str| -> Result<([f32; 3], f32)> {
            let (wt, sh) = weight_norm(w, &format!("decoder.{name}"))?;
            ensure!(sh == [1, 1, 3], "{name}: shape {sh:?}");
            Ok(([wt[0], wt[1], wt[2]], host(w, &format!("decoder.{name}.bias"))?.0[0]))
        };
        let (ar, ars) = weight_norm(w, "decoder.asr_res.0")?;
        ensure!(ars == [64, 512, 1], "asr_res: shape {ars:?}");
        let mut decode = vec![];
        for i in 0..4 {
            decode.push(load_resblk(w, &format!("decoder.decode.{i}"), i == 3)?);
        }
        let has_gen = w.contains(&format!("{g}.conv_post.weight_v"));
        let (nconv0, nconv1, noise_res, ups, resblocks, post) = if has_gen {
            let (n0, n0s) = host(w, &format!("{g}.noise_convs.0.weight"))?;
            ensure!(n0s == [256, 22, 12], "noise_convs.0: shape {n0s:?}");
            let (n1, n1s) = host(w, &format!("{g}.noise_convs.1.weight"))?;
            ensure!(n1s == [128, 22, 1], "noise_convs.1: shape {n1s:?}");
            let (pw, ps) = weight_norm(w, &format!("{g}.conv_post"))?;
            ensure!(ps == [22, 128, 7], "conv_post: shape {ps:?}");
            // the 8 generator resblocks (6 MRF + 2 noise) in parallel
            let specs: Vec<(String, usize)> = (0..6)
                .map(|i| (format!("{g}.resblocks.{i}"), [3, 7, 11][i % 3]))
                .chain([(format!("{g}.noise_res.0"), 7), (format!("{g}.noise_res.1"), 11)])
                .collect();
            let mut gen: Vec<GenRes> = std::thread::scope(|s| {
                let hs: Vec<_> = specs.iter().map(|(p, k)| s.spawn(move || load_genres(w, p, *k, prec))).collect();
                hs.into_iter().map(|h| h.join().unwrap_or_else(|p| std::panic::resume_unwind(p))).collect::<Result<Vec<_>>>()
            })?;
            let noise_res = gen.split_off(6);
            let resblocks = gen;
            (
                (conv_taps(&n0, &n0s), host(w, &format!("{g}.noise_convs.0.bias"))?.0),
                (conv_taps(&n1, &n1s), host(w, &format!("{g}.noise_convs.1.bias"))?.0),
                noise_res,
                vec![load_ups(w, &format!("{g}.ups.0"), 10)?, load_ups(w, &format!("{g}.ups.1"), 6)?],
                resblocks,
                (conv_taps(&pw, &ps), host(w, &format!("{g}.conv_post.bias"))?.0),
            )
        } else {
            ((vec![], vec![]), (vec![], vec![]), vec![], vec![], vec![], (vec![], vec![]))
        };
        let (lw, _) = host(w, &format!("{g}.m_source.l_linear.weight"))?;
        ensure!(lw.len() == HARMONICS, "l_linear: {} weights", lw.len());
        Ok(Self {
            workers: workers.max(1),
            f0_blocks,
            n_blocks,
            f0_proj: proj("F0_proj")?,
            n_proj: proj("N_proj")?,
            encode: load_resblk(w, "decoder.encode", false)?,
            decode,
            f0_conv: small("F0_conv")?,
            n_conv: small("N_conv")?,
            asr_res: (conv_taps(&ar, &ars), host(w, "decoder.asr_res.0.bias")?.0),
            lin_w: lw,
            lin_b: host(w, &format!("{g}.m_source.l_linear.bias"))?.0[0],
            nconv0,
            nconv1,
            noise_res,
            ups,
            resblocks,
            post,
            istft_inv: source::istft_basis(),
            arena: Mutex::new(Arena::default()),
            ane_arena: Mutex::new(Arena::default()),
            profile: std::env::var_os("KOKORO_CPU_ACOUSTIC_PROFILE").is_some(),
            profile_detail: std::env::var("KOKORO_CPU_ACOUSTIC_PROFILE").is_ok_and(|v| v == "2"),
        })
    }

    /// Team size of a forward pass.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Change the team size (does not change the output).
    pub fn set_workers(&mut self, workers: usize) {
        self.workers = workers.max(1);
    }

    /// F0/N predictor after its shared BiLSTM (`F0NPredictor::forward_shared`): `shared`
    /// `[F][512]` (channels-last), `s_pred` `[128]`. Returns `(f0, n)`, each `[2F]`.
    pub fn f0n(&self, shared: &[f32], frames: usize, s_pred: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.f0n_with_arena(shared, frames, s_pred, &self.arena)
    }

    fn f0n_with_arena(&self, shared: &[f32], frames: usize, s_pred: &[f32], arena: &Mutex<Arena>) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut ar = arena.lock().unwrap_or_else(|e| e.into_inner());
        self.f0n_with_arena_mut(shared, frames, s_pred, &mut ar, self.workers)
    }

    fn f0n_with_arena_mut(&self, shared: &[f32], frames: usize, s_pred: &[f32], ar: &mut Arena, nw: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(frames >= 1 && shared.len() == 512 * frames && s_pred.len() == 128, "f0n: bad input sizes");
        let mut out = [vec![0f32; 2 * frames], vec![0f32; 2 * frames]];
        let styles: Vec<Vec<(Vec<f32>, Vec<f32>)>> = [&self.f0_blocks, &self.n_blocks]
            .iter()
            .map(|bl| bl.iter().map(|b| (b.norm1.project(s_pred), b.norm2.project(s_pred))).collect())
            .collect();
        let t2 = 2 * frames;
        let bx = Buf::of_ref(shared);
        let (ya, yb) = (ar.get(0, t2 * 512), ar.get(1, t2 * 512));
        let (r1, r2) = (ar.get(2, (t2 + 2) * 512), ar.get(3, (t2 + 2) * 512));
        let bo = [Buf::of(&mut out[0]), Buf::of(&mut out[1])];
        let sb = self.sme_bufs(ar, 4, self.f0_blocks.iter().chain(&self.n_blocks), [frames, frames, t2]);
        let sb = sb.as_ref();
        team::run(nw, |ctx| {
            let mut ls = BlkScratch::default();
            for (bi, (bl, proj)) in [(&self.f0_blocks, &self.f0_proj), (&self.n_blocks, &self.n_proj)].into_iter().enumerate() {
                let st = &styles[bi];
                bl[0].forward(ctx, frames, bx, ya, &st[0].0, &st[0].1, r1, r2, sb, &mut ls);
                bl[1].forward(ctx, frames, ya, yb, &st[1].0, &st[1].1, r1, r2, sb, &mut ls);
                bl[2].forward(ctx, t2, yb, ya, &st[2].0, &st[2].1, r1, r2, sb, &mut ls);
                // projection 256 -> 1 (rows split; ends with the next block's barriers or the run)
                let (a, b) = ctx.share(t2);
                // SAFETY: ya is read-only until the next block's first barrier; rows [a, b) of the
                // output belong to this worker.
                let y = unsafe { ya.read() };
                let o = unsafe { bo[bi].part(a, b) };
                for (i, r) in (a..b).enumerate() {
                    let mut acc = 0f32;
                    for (v, wv) in y[r * 256..r * 256 + 256].iter().zip(&proj.0) {
                        acc = v.mul_add(*wv, acc);
                    }
                    o[i] = acc + proj.1;
                }
                ctx.barrier();
            }
        });
        let _ = ar;
        let [f, n] = out;
        Ok((f, n))
    }

    /// The decoder (`Decoder::forward`): `asr` `[512][F]` (PyTorch layout), `f0` / `n` `[2F]`,
    /// `s_dec` `[128]`. Returns `600 F` audio samples.
    pub fn forward(&self, asr: &[f32], f0: &[f32], n: &[f32], s_dec: &[f32], noise: &Noise) -> Result<Vec<f32>> {
        let frames = asr.len() / 512;
        ensure!(frames >= 1 && asr.len() == 512 * frames, "asr must be [512, F], got {} values", asr.len());
        with_noise(noise, frames, |src| self.forward_src(asr, f0, n, s_dec, src))
    }

    fn forward_src(&self, asr: &[f32], f0: &[f32], n: &[f32], s_dec: &[f32], src: &PendingSrc) -> Result<Vec<f32>> {
        ensure!(!self.resblocks.is_empty(), "CpuAcoustic was built frontend-only (without generator weights)");
        let frames = asr.len() / 512;
        ensure!(frames >= 1 && asr.len() == 512 * frames, "asr must be [512, F], got {} values", asr.len());
        ensure!(frames <= crate::duration::MAX_FRAMES, "{frames} frames exceed {}", crate::duration::MAX_FRAMES);
        ensure!(f0.len() == 2 * frames && n.len() == 2 * frames, "f0 / n must have 2F = {} values", 2 * frames);
        ensure!(s_dec.len() == 128, "s_dec must have 128 values");
        let d0 = 2 * frames;
        ensure!(d0 < 32768, "source: {d0} F0 frames exceed the fixed-point phase accumulator's range");
        let audio = self.run_decoder(asr, frames, f0, n, s_dec, src);
        if let Some(Err(e)) = src.v.get() {
            anyhow::bail!("drawing the source noise: {e}");
        }
        crate::model::check_finite(&audio)?;
        Ok(audio)
    }

    /// F0/N + decoder from the CPU text side's output (`SharedAcoustic::acoustic_host`):
    /// `shared` `[F][512]`, `asr` `[512][F]`, `ref_s` `[256]`. The source noise is drawn on a
    /// helper thread meanwhile (`with_noise`).
    pub fn acoustic_host(&self, shared: &[f32], asr: &[f32], frames: usize, ref_s: &[f32], noise: &Noise) -> Result<Vec<f32>> {
        ensure!(ref_s.len() == 256, "ref_s must have 256 values");
        with_noise(noise, frames, |src| {
            let t = std::time::Instant::now();
            let (f0, n) = self.f0n(shared, frames, &ref_s[128..])?;
            if self.profile {
                eprintln!("cpu acoustic f0n ({frames} frames): {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
            }
            self.forward_src(asr, &f0, &n, &ref_s[..128], src)
        })
    }

    /// CPU-only preparation for the ANE hybrid generator (`ane::AneEngine`): computes F0/N,
    /// decoder front end (`encode` + `decode[0..3]`), and harmonic source + STFT on the CPU
    /// (zero GPU work). Returns `(x_pre_nlc [2F * 512], har_nlc [(120F + 1) * 22])`.
    pub fn prepare_ane(&self, shared: &[f32], asr: &[f32], frames: usize, ref_s: &[f32], noise: &Noise) -> Result<(Vec<f32>, Vec<f32>)> {
        self.prepare_ane_nw(shared, asr, frames, ref_s, noise, self.workers)
    }

    /// Harmonic source `m_source.l_linear` weight (`[9]`) and bias, for fused GPU source+STFT.
    pub fn source_linear(&self) -> (&[f32], f32) {
        (&self.lin_w, self.lin_b)
    }

    /// Lock-free single-thread ANE preparation using a thread-local arena (`team::run(1)`):
    /// ideal for multiple parallel `kokoro-ane-prep` workers with zero pool/mutex contention.
    pub fn prepare_ane_st(&self, shared: &[f32], asr: &[f32], frames: usize, ref_s: &[f32], noise: &Noise) -> Result<(Vec<f32>, Vec<f32>)> {
        self.prepare_ane_nw(shared, asr, frames, ref_s, noise, 1)
    }

    /// Lock-free single-thread exact-FP32 `F0` ONLY prediction (`F0[0..2] + F0_proj`, 3 blocks —
    /// half the SME work of `f0n_st`! Pairs with N-only fused ANE frontend `ane_front_n` for zero
    /// pitch/phase drift).
    pub fn f0_only_st(&self, shared: &[f32], frames: usize, ref_s: &[f32]) -> Result<Vec<f32>> {
        ensure!(frames >= 1 && frames <= crate::duration::MAX_FRAMES, "f0_only_st: bad frames {frames}");
        ensure!(shared.len() == 512 * frames && ref_s.len() == 256, "f0_only_st: bad input sizes");
        thread_local! {
            static TL_F0_ONLY_ARENA: std::cell::RefCell<Arena> = std::cell::RefCell::new(Arena::default());
        }
        TL_F0_ONLY_ARENA.with(|cell| {
            let mut ar = cell.borrow_mut();
            let s_pred = &ref_s[128..];
            let mut out = vec![0f32; 2 * frames];
            let st: Vec<(Vec<f32>, Vec<f32>)> = self.f0_blocks.iter().map(|b| (b.norm1.project(s_pred), b.norm2.project(s_pred))).collect();
            let t2 = 2 * frames;
            let bx = Buf::of_ref(shared);
            let (ya, yb) = (ar.get(0, t2 * 512), ar.get(1, t2 * 512));
            let (r1, r2) = (ar.get(2, (t2 + 2) * 512), ar.get(3, (t2 + 2) * 512));
            let bo = Buf::of(&mut out);
            let sb = self.sme_bufs(&mut ar, 4, self.f0_blocks.iter(), [frames, frames, t2]);
            let sb = sb.as_ref();
            team::run(1, |ctx| {
                let mut ls = BlkScratch::default();
                self.f0_blocks[0].forward(ctx, frames, bx, ya, &st[0].0, &st[0].1, r1, r2, sb, &mut ls);
                self.f0_blocks[1].forward(ctx, frames, ya, yb, &st[1].0, &st[1].1, r1, r2, sb, &mut ls);
                self.f0_blocks[2].forward(ctx, t2, yb, ya, &st[2].0, &st[2].1, r1, r2, sb, &mut ls);
                // SAFETY: single-threaded team::run(1), exclusive access to ya and bo.
                let y = unsafe { ya.read() };
                let o = unsafe { bo.part(0, t2) };
                for r in 0..t2 {
                    let mut acc = 0f32;
                    for (v, wv) in y[r * 256..r * 256 + 256].iter().zip(&self.f0_proj.0) {
                        acc = v.mul_add(*wv, acc);
                    }
                    o[r] = acc + self.f0_proj.1;
                }
            });
            Ok(out)
        })
    }

    /// Lock-free single-thread exact-FP32 `F0/N` prediction only (skips decoder frontend AND
    /// harmonic source/STFT, which run on M4 ANE + Metal GPU). Uses 0% Metal GPU.
    pub fn f0n_st(&self, shared: &[f32], frames: usize, ref_s: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(frames >= 1 && frames <= crate::duration::MAX_FRAMES, "f0n_st: bad frames {frames}");
        ensure!(shared.len() == 512 * frames && ref_s.len() == 256, "f0n_st: bad input sizes");
        thread_local! {
            static TL_F0N_ONLY_ARENA: std::cell::RefCell<Arena> = std::cell::RefCell::new(Arena::default());
        }
        TL_F0N_ONLY_ARENA.with(|cell| {
            let mut ar = cell.borrow_mut();
            self.f0n_with_arena_mut(shared, frames, &ref_s[128..], &mut ar, 1)
        })
    }

    /// Lock-free single-thread exact-FP32 `F0/N + harmonic_spec` preparation on CPU (skips all 5
    /// decoder frontend blocks `encode + decode[0..3]`, which run on M4 ANE via `AneEngine::run_frontend`).
    /// Uses 0% Metal GPU and returns `(f0 [2F], n [2F], har_nlc [(120F+1)*22])`.
    pub fn prepare_f0n_har_st(&self, shared: &[f32], frames: usize, ref_s: &[f32], noise: &Noise) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        ensure!(frames >= 1 && frames <= crate::duration::MAX_FRAMES, "prepare_f0n_har_st: bad frames {frames}");
        ensure!(shared.len() == 512 * frames && ref_s.len() == 256, "prepare_f0n_har_st: bad input sizes");
        let d0 = 2 * frames;
        ensure!(d0 < 32768, "prepare_f0n_har_st: {d0} F0 frames exceed fixed-point range");
        with_noise(noise, frames, |src| {
            thread_local! {
                static TL_F0N_ARENA: std::cell::RefCell<Arena> = std::cell::RefCell::new(Arena::default());
            }
            TL_F0N_ARENA.with(|cell| {
                let mut ar = cell.borrow_mut();
                let (f0, n) = self.f0n_with_arena_mut(shared, frames, &ref_s[128..], &mut ar, 1)?;
                let l = d0 * UPSAMPLE_SCALE;
                let th = l / HOP + 1;
                let sig = ar.get(5, l + 2 * (N_FFT / 2));
                let har = ar.get(6, (th + 5) * 22);
                src.resolve(&f0);
                if let Some(Err(e)) = src.v.get() {
                    anyhow::bail!("drawing the source noise: {e}");
                }
                let (phase, noise_v) = src.get(l);
                // SAFETY: single-threaded exclusive access to `TL_F0N_ARENA` buffers `sig` and `har`.
                unsafe {
                    let o = sig.part(10, 10 + l);
                    source::source_range(&f0, &phase, &noise_v, &self.lin_w, self.lin_b, 0, l / 4, o);
                    let p = sig.part(0, l + 20);
                    for i in 1..=10 {
                        p[10 - i] = p[10 + i];
                        let j = l - 1 - i;
                        p[l + 9 + i] = p[10 + j];
                    }
                    let sg = sig.read();
                    let ho = har.part(0, th * 22);
                    source::stft_range(sg, 0, th, ho);
                    let har_out = har.part_ref(0, th * 22).to_vec();
                    Ok((f0, n, har_out))
                }
            })
        })
    }

    /// Pure lightweight NEON harmonic source + STFT on CPU given `f0` (`[2F]`) from ANE `AneFront`
    /// v2 (`has_f0n = true`): uses 0% Metal GPU and 0% CPU SME! Returns `har_nlc [(120F+1)*22]`.
    pub fn prepare_har_from_f0_st(&self, f0: &[f32], frames: usize, noise: &Noise) -> Result<Vec<f32>> {
        ensure!(frames >= 1 && frames <= crate::duration::MAX_FRAMES, "prepare_har_from_f0_st: bad frames {frames}");
        let d0 = 2 * frames;
        ensure!(f0.len() == d0, "prepare_har_from_f0_st: f0 len {} != {}", f0.len(), d0);
        ensure!(d0 < 32768, "prepare_har_from_f0_st: {d0} F0 frames exceed fixed-point range");
        with_noise(noise, frames, |src| {
            thread_local! {
                static TL_HAR_ARENA: std::cell::RefCell<Arena> = std::cell::RefCell::new(Arena::default());
            }
            TL_HAR_ARENA.with(|cell| {
                let mut ar = cell.borrow_mut();
                let l = d0 * UPSAMPLE_SCALE;
                let th = l / HOP + 1;
                let sig = ar.get(5, l + 2 * (N_FFT / 2));
                let har = ar.get(6, (th + 5) * 22);
                src.resolve(f0);
                if let Some(Err(e)) = src.v.get() {
                    anyhow::bail!("drawing the source noise: {e}");
                }
                let (phase, noise_v) = src.get(l);
                // SAFETY: single-threaded exclusive access to `TL_HAR_ARENA` buffers `sig` and `har`.
                unsafe {
                    let o = sig.part(10, 10 + l);
                    source::source_range(f0, &phase, &noise_v, &self.lin_w, self.lin_b, 0, l / 4, o);
                    let p = sig.part(0, l + 20);
                    for i in 1..=10 {
                        p[10 - i] = p[10 + i];
                        let j = l - 1 - i;
                        p[l + 9 + i] = p[10 + j];
                    }
                    let sg = sig.read();
                    let ho = har.part(0, th * 22);
                    source::stft_range(sg, 0, th, ho);
                    Ok(har.part_ref(0, th * 22).to_vec())
                }
            })
        })
    }

    fn prepare_ane_nw(&self, shared: &[f32], asr: &[f32], frames: usize, ref_s: &[f32], noise: &Noise, nw: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        ensure!(frames >= 1 && frames <= crate::duration::MAX_FRAMES, "prepare_ane: bad frames {frames}");
        ensure!(asr.len() == 512 * frames && ref_s.len() == 256, "prepare_ane: bad input sizes");
        let d0 = 2 * frames;
        ensure!(d0 < 32768, "prepare_ane: {d0} F0 frames exceed fixed-point range");
        with_noise(noise, frames, |src| {
            if nw == 1 {
                thread_local! {
                    static TL_ARENA: std::cell::RefCell<Arena> = std::cell::RefCell::new(Arena::default());
                }
                TL_ARENA.with(|cell| {
                    let mut ar = cell.borrow_mut();
                    let (f0, n) = self.f0n_with_arena_mut(shared, frames, &ref_s[128..], &mut ar, 1)?;
                    self.prepare_ane_from_f0n_mut(asr, frames, &f0, &n, &ref_s[..128], src, &mut ar, 1)
                })
            } else {
                let mut ar = self.ane_arena.lock().unwrap_or_else(|e| e.into_inner());
                let (f0, n) = self.f0n_with_arena_mut(shared, frames, &ref_s[128..], &mut ar, nw)?;
                self.prepare_ane_from_f0n_mut(asr, frames, &f0, &n, &ref_s[..128], src, &mut ar, nw)
            }
        })
    }

    /// Same as `prepare_ane` given already-computed `f0` / `n` (`[2F]`), e.g. for fixture accuracy tests.
    pub fn prepare_ane_f0n(&self, asr: &[f32], f0: &[f32], n: &[f32], s_dec: &[f32], noise: &Noise) -> Result<(Vec<f32>, Vec<f32>)> {
        let frames = asr.len() / 512;
        ensure!(frames >= 1 && asr.len() == 512 * frames && f0.len() == 2 * frames && n.len() == 2 * frames && s_dec.len() == 128, "prepare_ane_f0n: bad sizes");
        with_noise(noise, frames, |src| {
            let mut ar = self.ane_arena.lock().unwrap_or_else(|e| e.into_inner());
            self.prepare_ane_from_f0n_mut(asr, frames, f0, n, s_dec, src, &mut ar, self.workers)
        })
    }

    fn prepare_ane_from_f0n_mut(&self, asr: &[f32], frames: usize, f0: &[f32], n: &[f32], s: &[f32], src: &PendingSrc, ar: &mut Arena, nw: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let f = frames;
        let t2 = 2 * f;
        let l = t2 * UPSAMPLE_SCALE;
        let th = l / HOP + 1;
        let st_enc = (self.encode.norm1.project(s), self.encode.norm2.project(s));
        let st_dec: Vec<_> = self.decode.iter().map(|b| (b.norm1.project(s), b.norm2.project(s))).collect();
        let fe_in = ar.get(0, t2 * 1090);
        let fe_out = ar.get(1, t2 * 1090);
        let r1 = ar.get(2, (t2 + 2) * 1090);
        let r2 = ar.get(3, (t2 + 2) * 1090);
        let extra = ar.get(4, f * 66);
        let sig = ar.get(5, l + 2 * (N_FFT / 2));
        let har = ar.get(6, (th + 5) * 22);
        let sbf = self.sme_bufs(ar, 16, std::iter::once(&self.encode).chain(&self.decode), [f; 3]);
        let sbf = sbf.as_ref();
        team::run(nw, |ctx| {
            let mut ls = BlkScratch::default();
            {
                let (a, e) = ctx.share(f);
                // SAFETY: rows [a, e) of fe_in / extra are this worker's in this phase.
                let x = unsafe { fe_in.part(a * 514, e * 514) };
                let ex = unsafe { extra.part(a * 66, e * 66) };
                for (i, t) in (a..e).enumerate() {
                    let row = &mut x[i * 514..(i + 1) * 514];
                    for c in 0..512 {
                        row[c] = asr[c * f + t];
                    }
                    let tap = |v: &[f32], k: &([f32; 3], f32)| -> f32 {
                        let at = |i: isize| if i < 0 || i as usize >= v.len() { 0.0 } else { v[i as usize] };
                        let ti = 2 * t as isize - 1;
                        k.0[2].mul_add(at(ti + 2), k.0[1].mul_add(at(ti + 1), k.0[0] * at(ti))) + k.1
                    };
                    row[512] = tap(f0, &self.f0_conv);
                    row[513] = tap(n, &self.n_conv);
                    let er = &mut ex[i * 66..(i + 1) * 66];
                    er[64] = row[512];
                    er[65] = row[513];
                }
                if e > a {
                    sgemm_nn(e - a, 64, 512, x, 514, &self.asr_res.0, 64, 0.0, ex, 66);
                    for i in 0..(e - a) {
                        let er = &mut ex[i * 66..i * 66 + 64];
                        for (v, &b) in er.iter_mut().zip(&self.asr_res.1) {
                            *v += b;
                        }
                    }
                }
            }
            ctx.barrier();
            self.encode.forward(ctx, f, fe_in, fe_out, &st_enc.0, &st_enc.1, r1, r2, sbf, &mut ls);
            for (i, blk) in self.decode.iter().enumerate() {
                let (a, e) = ctx.share(f);
                {
                    // SAFETY: fe_out / extra are read-only here; rows [a, e) of fe_in are ours.
                    let y = unsafe { fe_out.read() };
                    let ex = unsafe { extra.read() };
                    let x = unsafe { fe_in.part(a * 1090, e * 1090) };
                    for (r, t) in (a..e).enumerate() {
                        x[r * 1090..r * 1090 + 1024].copy_from_slice(&y[t * 1024..(t + 1) * 1024]);
                        x[r * 1090 + 1024..(r + 1) * 1090].copy_from_slice(&ex[t * 66..(t + 1) * 66]);
                    }
                }
                ctx.barrier();
                blk.forward(ctx, f, fe_in, fe_out, &st_dec[i].0, &st_dec[i].1, r1, r2, sbf, &mut ls);
            }
            if ctx.w == 0 {
                src.resolve(f0);
            }
            ctx.barrier();
            let (phase, noise) = src.get(l);
            {
                let groups = l / 4;
                const G: usize = 512;
                for it in ctx.items(groups.div_ceil(G)) {
                    let (a, e) = (it * G, ((it + 1) * G).min(groups));
                    // SAFETY: samples [4a, 4e) (offset by 10-sample pad) are this worker's.
                    let o = unsafe { sig.part(10 + 4 * a, 10 + 4 * e) };
                    source::source_range(f0, &phase, &noise, &self.lin_w, self.lin_b, a, e, o);
                }
            }
            ctx.barrier();
            if ctx.w == 0 {
                // SAFETY: only worker 0 touches sig in this phase.
                let p = unsafe { sig.part(0, l + 20) };
                for i in 1..=10 {
                    p[10 - i] = p[10 + i];
                    let j = l - 1 - i;
                    p[l + 9 + i] = p[10 + j];
                }
            }
            ctx.barrier();
            {
                const FR: usize = 2048;
                // SAFETY: sig is read-only; har rows [3 + a, 3 + e) are this worker's.
                let sg = unsafe { sig.read() };
                for it in ctx.items(th.div_ceil(FR)) {
                    let (a, e) = (it * FR, ((it + 1) * FR).min(th));
                    // SAFETY: frames [a, e) of this claimed chunk are written by this worker only.
                    let o = unsafe { har.part((3 + a) * 22, (3 + e) * 22) };
                    source::stft_range(sg, a, e, o);
                }
            }
        });
        if let Some(Err(e)) = src.v.get() {
            anyhow::bail!("drawing the source noise: {e}");
        }
        // SAFETY: team has finished; arena lock is held exclusively here.
        let xpre = unsafe { fe_out.part_ref(0, t2 * 512) }.to_vec();
        // SAFETY: as above.
        let har_out = unsafe { har.part_ref(3 * 22, (3 + th) * 22) }.to_vec();
        Ok((xpre, har_out))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder(&self, asr: &[f32], frames: usize, f0: &[f32], n: &[f32], s: &[f32], src: &PendingSrc) -> Vec<f32> {
        let f = frames;
        let t2 = 2 * f;
        let l = t2 * UPSAMPLE_SCALE;
        let th = l / HOP + 1; // STFT frames = stage-1 length
        let t0 = self.ups[0].out_len(t2, false);
        let t1 = self.ups[1].out_len(t0, true);
        assert_eq!(t1, th, "stage-1 length {t1} vs STFT frames {th}");
        let n_audio = HOP * (th - 1);
        if self.profile && std::env::var("KOKORO_CPU_ACOUSTIC_PROFILE").is_ok_and(|v| v == "3") {
            conv::PARTS_ON.store(true, std::sync::atomic::Ordering::Relaxed);
            conv::PARTS.iter().for_each(|a| a.store(0, std::sync::atomic::Ordering::Relaxed));
        }
        // ---- styles
        let st_enc = (self.encode.norm1.project(s), self.encode.norm2.project(s));
        let st_dec: Vec<_> = self.decode.iter().map(|b| (b.norm1.project(s), b.norm2.project(s))).collect();
        let st_nres: Vec<RbStyle> = self.noise_res.iter().map(|r| rb_style(r, s)).collect();
        let st_rb: Vec<RbStyle> = self.resblocks.iter().map(|r| rb_style(r, s)).collect();
        // ---- buffers
        let c0 = self.ups[0].cout;
        let c1 = self.ups[1].cout;
        let big = (th * c1).max(t0 * c0).max(t2 * 1090);
        let mut ar = self.arena.lock().unwrap_or_else(|e| e.into_inner());
        let fe_in = ar.get(0, t2 * 1090); // front-end block input (concat)
        let fe_out = ar.get(1, t2 * 1090); // front-end block output
        let r1 = ar.get(2, (t2 + 2) * 1090);
        let r2 = ar.get(3, (t2 + 2) * 1090);
        let extra = ar.get(4, f * 66); // asr_res [F][64] then f0c, nc at [F][2]
        let sig = ar.get(5, l + 2 * (N_FFT / 2)); // reflect-padded harmonic source
        let har = ar.get(6, (th + 5) * 22); // STFT [3 zero rows, th rows, 2 zero rows][22]
        let b: Vec<Buf> = (7..11).map(|i| ar.get(i, big)).collect();
        let g0out = ar.get(11, t0 * c0);
        let frames_buf = ar.get(12, th * 20);
        let max_nb = self.max_blocks(t0, th);
        let slots: Vec<Buf> = (13..16).map(|i| ar.get(i, max_nb * slot_len(256))).collect();
        let sbf = self.sme_bufs(&mut ar, 16, std::iter::once(&self.encode).chain(&self.decode), [f; 3]);
        let sbf = sbf.as_ref();
        let mut audio = vec![0f32; n_audio];
        let audio_b = Buf::of(&mut audio);
        ar.pipe.prepare(max_nb, pipe::slots_for(self.workers));
        let pipe = &ar.pipe;
        let marks = Mutex::new(vec![("start", std::time::Instant::now())]);
        let mark = |ctx: &Ctx, name: &'static str| {
            if self.profile && ctx.w == 0 {
                marks.lock().unwrap_or_else(|e| e.into_inner()).push((name, std::time::Instant::now()));
            }
        };
        team::run(self.workers, |ctx| {
            let mut ls = BlkScratch::default();
            let mut sc = Scratch::default();
            let mut pl = pipe::PipeLocal::default();
            // ================= front end
            {
                let (a, e) = ctx.share(f);
                // SAFETY: rows [a, e) of fe_in / extra are this worker's in this phase.
                let x = unsafe { fe_in.part(a * 514, e * 514) };
                let ex = unsafe { extra.part(a * 66, e * 66) };
                for (i, t) in (a..e).enumerate() {
                    let row = &mut x[i * 514..(i + 1) * 514];
                    for c in 0..512 {
                        row[c] = asr[c * f + t];
                    }
                    let tap = |v: &[f32], k: &([f32; 3], f32)| -> f32 {
                        let at = |i: isize| if i < 0 || i as usize >= v.len() { 0.0 } else { v[i as usize] };
                        let ti = 2 * t as isize - 1;
                        // conv as MLX computes a 1-channel conv: sum of taps in order, then bias
                        k.0[2].mul_add(at(ti + 2), k.0[1].mul_add(at(ti + 1), k.0[0] * at(ti))) + k.1
                    };
                    row[512] = tap(f0, &self.f0_conv);
                    row[513] = tap(n, &self.n_conv);
                    let er = &mut ex[i * 66..(i + 1) * 66];
                    er[64] = row[512];
                    er[65] = row[513];
                }
                if e > a {
                    // asr_res 1x1 (512 -> 64) via Accelerate GEMM
                    sgemm_nn(e - a, 64, 512, x, 514, &self.asr_res.0, 64, 0.0, ex, 66);
                    for i in 0..(e - a) {
                        let er = &mut ex[i * 66..i * 66 + 64];
                        for (v, &b) in er.iter_mut().zip(&self.asr_res.1) {
                            *v += b;
                        }
                    }
                }
            }
            ctx.barrier();
            self.encode.forward(ctx, f, fe_in, fe_out, &st_enc.0, &st_enc.1, r1, r2, sbf, &mut ls);
            for (i, blk) in self.decode.iter().enumerate() {
                // concat [x (1024), asr_res (64), f0c, nc] into fe_in
                let (a, e) = ctx.share(f);
                {
                    // SAFETY: fe_out / extra are read-only here; rows [a, e) of fe_in are ours.
                    let y = unsafe { fe_out.read() };
                    let ex = unsafe { extra.read() };
                    let x = unsafe { fe_in.part(a * 1090, e * 1090) };
                    for (r, t) in (a..e).enumerate() {
                        x[r * 1090..r * 1090 + 1024].copy_from_slice(&y[t * 1024..(t + 1) * 1024]);
                        x[r * 1090 + 1024..(r + 1) * 1090].copy_from_slice(&ex[t * 66..(t + 1) * 66]);
                    }
                }
                ctx.barrier();
                blk.forward(ctx, f, fe_in, fe_out, &st_dec[i].0, &st_dec[i].1, r1, r2, sbf, &mut ls);
            }
            // fe_out = decoder front-end output [2F][512]
            mark(ctx, "front end");
            // ================= harmonic source + STFT
            if ctx.w == 0 {
                src.resolve(f0);
            }
            ctx.barrier();
            let (phase, noise) = src.get(l);
            {
                let groups = l / 4;
                const G: usize = 512;
                for it in ctx.items(groups.div_ceil(G)) {
                    let (a, e) = (it * G, ((it + 1) * G).min(groups));
                    // SAFETY: samples [4a, 4e) (offset by the 10-sample pad) are this worker's.
                    let o = unsafe { sig.part(10 + 4 * a, 10 + 4 * e) };
                    source::source_range(f0, &phase, &noise, &self.lin_w, self.lin_b, a, e, o);
                }
            }
            ctx.barrier();
            if ctx.w == 0 {
                // SAFETY: only worker 0 touches sig in this phase.
                let p = unsafe { sig.part(0, l + 20) };
                for i in 1..=10 {
                    p[10 - i] = p[10 + i];
                    let j = l - 1 - i; // padded[L + 10 + (i - 1)] = x[L - 1 - i]
                    p[l + 9 + i] = p[10 + j];
                }
            }
            ctx.barrier();
            {
                const FR: usize = 2048;
                // SAFETY: sig is read-only; har rows [3 + a, 3 + e) of a claimed chunk are ours;
                // the zero pad rows belong to worker 0.
                let sg = unsafe { sig.read() };
                for it in ctx.items(th.div_ceil(FR)) {
                    let (a, e) = (it * FR, ((it + 1) * FR).min(th));
                    // SAFETY: frames [a, e) of this claimed chunk are written by this worker only.
                    let o = unsafe { har.part((3 + a) * 22, (3 + e) * 22) };
                    source::stft_range(sg, a, e, o);
                }
                if ctx.w == 0 {
                    // SAFETY: the zero pad rows are written by worker 0 only; no one reads har in this phase.
                    unsafe { har.part(0, 3 * 22) }.fill(0.0);
                    unsafe { har.part((3 + th) * 22, (5 + th) * 22) }.fill(0.0);
                }
            }
            ctx.barrier();
            mark(ctx, "source + stft");
            // ================= stage 0
            let (xn, xt, xa, xu) = (b[0], b[1], b[2], b[3]);
            self.noise_conv0(ctx, t0, har, xn, slots[2]);
            ctx.barrier();
            let st = self.slot_stats(slots[2], t0.div_ceil(ROWS), c0);
            self.resblock_p(ctx, &self.noise_res[0], &st_nres[0], t0, xn, &st, xt, xa, None, Epi::Store, &slots[..2], &mut sc, Some((pipe, &mut pl)));
            // xa = x_source 0
            mark(ctx, "noise branch 0");
            self.ups_stage(ctx, 0, t2, fe_out, true, xa, xu, slots[2], &mut sc);
            ctx.barrier();
            mark(ctx, "ups 0");
            let st = self.slot_stats(slots[2], t0.div_ceil(ROWS), c0);
            for j in 0..3 {
                let epi = [Epi::AccSet, Epi::AccAdd, Epi::AccAvg(0.1)][j];
                self.resblock_p(ctx, &self.resblocks[j], &st_rb[j], t0, xu, &st, xt, xa, Some(g0out), epi, &slots[..2], &mut sc, Some((pipe, &mut pl)));
            }
            mark(ctx, "mrf 0");
            // ================= stage 1
            self.noise_conv1(ctx, th, har, xn, slots[2]);
            ctx.barrier();
            let st = self.slot_stats(slots[2], th.div_ceil(ROWS), c1);
            self.resblock_p(ctx, &self.noise_res[1], &st_nres[1], th, xn, &st, xt, xa, None, Epi::Store, &slots[..2], &mut sc, Some((pipe, &mut pl)));
            mark(ctx, "noise branch 1");
            self.ups_stage(ctx, 1, t0, g0out, false, xa, xu, slots[2], &mut sc);
            ctx.barrier();
            mark(ctx, "ups 1");
            let st = self.slot_stats(slots[2], th.div_ceil(ROWS), c1);
            // the MRF result accumulates in xn (free again)
            for j in 0..3 {
                let epi = [Epi::AccSet, Epi::AccAdd, Epi::AccAvg(0.01)][j];
                self.resblock_p(ctx, &self.resblocks[3 + j], &st_rb[3 + j], th, xu, &st, xt, xa, Some(xn), epi, &slots[..2], &mut sc, Some((pipe, &mut pl)));
            }
            mark(ctx, "mrf 1");
            // ================= conv_post + iSTFT
            self.post_frames(ctx, th, xn, frames_buf, &mut sc);
            ctx.barrier();
            mark(ctx, "conv_post");
            {
                let (a, e) = ctx.share(n_audio.div_ceil(HOP));
                let (n0, n1) = (a * HOP, (e * HOP).min(n_audio));
                // SAFETY: frames_buf is read-only; samples [n0, n1) are this worker's.
                let fr = unsafe { frames_buf.read() };
                let o = unsafe { audio_b.part(n0, n1) };
                source::istft_overlap(fr, th, n0, n1, o);
            }
            if self.profile {
                ctx.barrier();
                mark(ctx, "istft");
            }
        });
        let ar_diag: Vec<u64> = ar.pipe.diag.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect();
        drop(ar);
        if self.profile {
            if conv::PARTS_ON.load(std::sync::atomic::Ordering::Relaxed) {
                let p: Vec<f64> = conv::PARTS.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e6).collect();
                eprintln!("  sme conv parts (ms summed over workers): prologue {:.1}, forward {:.1}, mix {:.1}, inverse+epilogue {:.1}; blocks {}", p[0], p[1], p[2], p[3], p[4] * 1e6);
                let d = &ar_diag;
                eprintln!("  pipe (ms summed): F {:.1}, S {:.1}, E {:.1}; idle spins {}; S tasks on P0 / P1 / E: {} / {} / {}", d[0] as f64 / 1e6, d[1] as f64 / 1e6, d[2] as f64 / 1e6, d[3], d[4], d[5], d[6]);
                eprintln!(
                    "  pipe per cluster P0 / P1 / E: F ms {:.1} / {:.1} / {:.1} (tasks {} / {} / {}), E ms {:.1} / {:.1} / {:.1}",
                    d[8] as f64 / 1e6, d[9] as f64 / 1e6, d[10] as f64 / 1e6, d[14], d[15], d[16], d[11] as f64 / 1e6, d[12] as f64 / 1e6, d[13] as f64 / 1e6
                );
            }
            let m = marks.into_inner().unwrap_or_else(|e| e.into_inner());
            let parts: Vec<String> = m.windows(2).map(|w| format!("{} {:.1}", w[1].0, (w[1].1 - w[0].1).as_secs_f64() * 1e3)).collect();
            eprintln!("cpu acoustic ({frames} frames, {} workers), ms: {}", self.workers, parts.join(", "));
        }
        audio
    }

    /// SME buffers (arena slots `first..first + 4`) for front-end / F0N blocks run at input
    /// lengths `ts` (block i at `ts[i.min(2)]`), or None when the blocks run on Accelerate.
    fn sme_bufs<'a>(&self, ar: &mut Arena, first: usize, blocks: impl Iterator<Item = &'a ResBlk>, ts: [usize; 3]) -> Option<SmeBufs> {
        let mut len = [0usize; 4];
        let mut any = false;
        for (i, b) in blocks.enumerate() {
            any |= b.has_sme();
            let l = b.sme_lens(ts[(i % 3).min(2)]);
            for (m, v) in len.iter_mut().zip(l) {
                *m = (*m).max(v);
            }
        }
        any.then(|| SmeBufs { pa: ar.get(first, len[0]), px: ar.get(first + 1, len[1]), o: ar.get(first + 2, len[2]), s: ar.get(first + 3, len[3]) })
    }

    /// Largest statistics-slot count of any conv / row-blocked phase for these lengths.
    fn max_blocks(&self, t0: usize, t1: usize) -> usize {
        let mut m = t1.div_ceil(ROWS).max(t0.div_ceil(ROWS));
        for (rbs, t) in [(&self.resblocks[..3], t0), (&self.resblocks[3..], t1), (&self.noise_res[..1], t0), (&self.noise_res[1..], t1)] {
            for r in rbs {
                for c in r.conv1.iter().chain(&r.conv2) {
                    m = m.max(c.blocks(t));
                }
            }
        }
        m
    }

    fn slot_stats(&self, slots: Buf, nb: usize, c: usize) -> Stats {
        // SAFETY: called right after a barrier that ends the phase writing these slots; nobody
        // writes them again before the next barrier.
        Stats::from_slots(unsafe { slots.read() }, nb, c)
    }

    /// One generator resblock on `x` (`[t][C]`, statistics `st`): three (AdaIN + Snake, dilated
    /// conv, AdaIN + Snake, conv, residual add). Intermediates go to `xt`; the running signal to
    /// `xa`; the last conv's epilogue is `last` (with `acc` for the MRF modes). Ends with a
    /// barrier.
    #[allow(clippy::too_many_arguments)]
    fn resblock(&self, ctx: &Ctx, r: &GenRes, h: &RbStyle, t: usize, x: Buf, st: &Stats, xt: Buf, xa: Buf, acc: Option<Buf>, last: Epi, slots: &[Buf], sc: &mut Scratch) {
        self.resblock_p(ctx, r, h, t, x, st, xt, xa, acc, last, slots, sc, None)
    }

    /// `resblock` with the convs pipelined through `pp` (`pipe.rs`; None: `GenConv::run`).
    #[allow(clippy::too_many_arguments)]
    fn resblock_p(&self, ctx: &Ctx, r: &GenRes, h: &RbStyle, t: usize, x: Buf, st: &Stats, xt: Buf, xa: Buf, acc: Option<Buf>, last: Epi, slots: &[Buf], sc: &mut Scratch, mut pp: Option<(&pipe::Pipe, &mut pipe::PipeLocal)>) {
        let c = r.c;
        let mut cur = x;
        let mut st = st.clone();
        let detail = self.profile_detail;
        let mut tm = [0f64; 3];
        for j in 0..3 {
            let a1 = Aff::new(&st, &h[j].0, &r.al1[j].0, &r.al1[j].1);
            let io = Io { xin: cur, res: None, out: xt, acc: None, epi: Epi::Store, stats: Some(slots[0]) };
            let t0 = detail.then(std::time::Instant::now);
            match pp.as_mut() {
                Some((p, pl)) => r.conv1[j].run_piped(ctx, t, Some(&a1), &io, sc, p, pl),
                None => r.conv1[j].run(ctx, t, Some(&a1), &io, sc),
            }
            let t1 = detail.then(std::time::Instant::now);
            ctx.barrier();
            let t2 = detail.then(std::time::Instant::now);
            let st_t = self.slot_stats(slots[0], r.conv1[j].blocks(t), c);
            let a2 = Aff::new(&st_t, &h[j].1, &r.al2[j].0, &r.al2[j].1);
            let t3 = detail.then(std::time::Instant::now);
            let fin = j == 2;
            let io = Io { xin: xt, res: Some(cur), out: xa, acc: if fin { acc } else { None }, epi: if fin { last } else { Epi::Store }, stats: if fin { None } else { Some(slots[1]) } };
            match pp.as_mut() {
                Some((p, pl)) => r.conv2[j].run_piped(ctx, t, Some(&a2), &io, sc, p, pl),
                None => r.conv2[j].run(ctx, t, Some(&a2), &io, sc),
            }
            let t4 = detail.then(std::time::Instant::now);
            ctx.barrier();
            let t5 = detail.then(std::time::Instant::now);
            if !fin {
                st = self.slot_stats(slots[1], r.conv2[j].blocks(t), c);
            }
            if detail {
                let t6 = std::time::Instant::now();
                let (t0, t1, t2, t3, t4, t5) = (t0.unwrap(), t1.unwrap(), t2.unwrap(), t3.unwrap(), t4.unwrap(), t5.unwrap());
                tm[0] += ((t1 - t0) + (t4 - t3)).as_secs_f64() * 1e3;
                tm[1] += ((t2 - t1) + (t5 - t4)).as_secs_f64() * 1e3;
                tm[2] += ((t3 - t2) + (t6 - t5)).as_secs_f64() * 1e3;
            }
            cur = xa;
        }
        if detail {
            eprintln!("  resblock k {} C {c} t {t}: worker {} conv {:.1} ms, barrier wait {:.1} ms, stats {:.2} ms", r.conv1[0].k, ctx.w, tm[0], tm[1], tm[2]);
        }
    }

    /// `noise_convs.0` (k = 12, stride 6, padding 3) on `har` (3 zero rows in front): output
    /// `[t0][256]` plus per-block statistics.
    fn noise_conv0(&self, ctx: &Ctx, t0: usize, har: Buf, out: Buf, slots: Buf) {
        let c = 256;
        let nb = t0.div_ceil(ROWS);
        // SAFETY: har is read-only in this phase; output rows / slots of the blocks this worker claims are ours.
        let h = unsafe { har.read() };
        let mut rows = vec![];
        for blk in ctx.items(nb) {
            let (r0, r1) = (blk * ROWS, ((blk + 1) * ROWS).min(t0));
            // SAFETY: rows [r0, r1) of a claimed block are written by this worker only.
            let o = unsafe { out.part(r0 * c, r1 * c) };
            for r in 0..r1 - r0 {
                o[r * c..(r + 1) * c].copy_from_slice(&self.nconv0.1);
            }
            // out[t] = sum over rows 6t .. 6t + 12 of the padded har, as two K = 132 GEMMs
            for half in 0..2 {
                let a0 = (6 * r0 + 6 * half) * 22;
                sgemm_nn(r1 - r0, c, 132, &h[a0..], 132, &self.nconv0.0[half * 132 * c..], c, 1.0, o, c);
            }
            rows.clear();
            rows.extend((0..r1 - r0).map(|i| (i, i)));
            let w = slot_len(c);
            // SAFETY: statistics slot `blk` belongs to the worker that claimed block `blk`.
            conv::block_stats(o, &rows, c, unsafe { slots.part(blk * w, (blk + 1) * w) });
        }
    }

    /// `noise_convs.1` (1x1, 22 -> 128) on `har`: output `[th][128]` plus statistics.
    fn noise_conv1(&self, ctx: &Ctx, th: usize, har: Buf, out: Buf, slots: Buf) {
        let c = 128;
        let nb = th.div_ceil(ROWS);
        // SAFETY: as `noise_conv0` (claimed blocks are this worker's).
        let h = unsafe { har.read() };
        let mut rows = vec![];
        for blk in ctx.items(nb) {
            let (r0, r1) = (blk * ROWS, ((blk + 1) * ROWS).min(th));
            // SAFETY: rows [r0, r1) of a claimed block are written by this worker only.
            let o = unsafe { out.part(r0 * c, r1 * c) };
            for r in 0..r1 - r0 {
                o[r * c..(r + 1) * c].copy_from_slice(&self.nconv1.1);
            }
            sgemm_nn(r1 - r0, c, 22, &h[(3 + r0) * 22..], 22, &self.nconv1.0, c, 1.0, o, c);
            rows.clear();
            rows.extend((0..r1 - r0).map(|i| (i, i)));
            let w = slot_len(c);
            // SAFETY: statistics slot `blk` belongs to the worker that claimed block `blk`.
            conv::block_stats(o, &rows, c, unsafe { slots.part(blk * w, (blk + 1) * w) });
        }
    }

    /// Stage `i`'s upsampling: `LeakyReLU(0.1)` (when `act`), `ups[i]`, reflection pad (stage 1),
    /// `+ xs`; output `xu` `[t_out][C]` plus statistics. `x`: `[t_in][C_in]`.
    #[allow(clippy::too_many_arguments)]
    fn ups_stage(&self, ctx: &Ctx, i: usize, t_in: usize, x: Buf, act: bool, xs: Buf, xu: Buf, slots: Buf, sc: &mut Scratch) {
        let u = &self.ups[i];
        let refl = i == 1;
        let t_out = u.out_len(t_in, refl);
        let (cin, cout, s, m) = (u.cin, u.cout, u.s, u.k / u.s);
        let kc = u.k * cout;
        let nb = t_out.div_ceil(ROWS);
        // SAFETY: x and xs are read-only in this phase; output rows / slots of the blocks this worker claims are
        // this worker's.
        let xin = unsafe { x.read() };
        let xsr = unsafe { xs.read() };
        // ups output row (before the reflection pad) of output row n
        let src = |n: usize| if refl { if n == 0 { 1 } else { n - 1 } } else { n };
        let mut rows: Vec<(usize, usize)> = (0..ROWS).map(|i| (i, i)).collect();
        for blk in ctx.items(nb) {
            let (n0, n1) = (blk * ROWS, ((blk + 1) * ROWS).min(t_out));
            // input rows needed: t' - q for t' = (src(n) + p) / s, q < m
            let (mut lo, mut hi) = (usize::MAX, 0usize);
            for nn in [n0, n1 - 1, if refl && n0 == 0 { 1 } else { n0 }] {
                let tp = (src(nn) + u.p) / s;
                lo = lo.min(tp.saturating_sub(m - 1));
                hi = hi.max(tp.min(t_in - 1));
            }
            let nr = hi + 1 - lo;
            sc_resize(sc_x(sc), nr * cin);
            {
                let xa = sc_x(sc);
                for r in 0..nr {
                    let srow = &xin[(lo + r) * cin..(lo + r + 1) * cin];
                    let d = &mut xa[r * cin..(r + 1) * cin];
                    if act {
                        for (d, &v) in d.iter_mut().zip(srow) {
                            *d = v.max(v * 0.1);
                        }
                    } else {
                        d.copy_from_slice(srow);
                    }
                }
            }
            let (xa, y) = sc_xy(sc, nr * kc);
            sgemm_nn(nr, kc, cin, xa, cin, &u.w, kc, 0.0, y, kc);
            // SAFETY: output rows [n0, n1) of a claimed block are written by this worker only.
            let o = unsafe { xu.part(n0 * cout, n1 * cout) };
            for nn in n0..n1 {
                let uu = src(nn) + u.p;
                let (tp, r) = (uu / s, uu % s);
                let orow = &mut o[(nn - n0) * cout..(nn - n0 + 1) * cout];
                let mut first = true;
                for q in 0..m {
                    if tp < q || tp - q >= t_in {
                        continue;
                    }
                    let yr = &y[(tp - q - lo) * kc + (q * s + r) * cout..][..cout];
                    if first {
                        orow.copy_from_slice(yr);
                        first = false;
                    } else {
                        orow.iter_mut().zip(yr).for_each(|(o, v)| *o += *v);
                    }
                }
                if first {
                    orow.fill(0.0);
                }
                let xr = &xsr[nn * cout..(nn + 1) * cout];
                for ((o, b), xv) in orow.iter_mut().zip(&u.b).zip(xr) {
                    *o = (*o + *b) + *xv;
                }
            }
            let nr_out = n1 - n0;
            if rows.len() < nr_out {
                rows.extend((rows.len()..nr_out).map(|i| (i, i)));
            }
            let w = slot_len(cout);
            // SAFETY: statistics slot `blk` belongs to the worker that claimed block `blk`.
            conv::block_stats(o, &rows[..nr_out], cout, unsafe { slots.part(blk * w, (blk + 1) * w) });
        }
    }

    /// conv_post (k = 7, padding 3, 128 -> 22) on the activated stage-1 output `x` `[th][128]`,
    /// then each row's windowed iSTFT frame into `fr` `[th][20]`.
    fn post_frames(&self, ctx: &Ctx, th: usize, x: Buf, fr: Buf, sc: &mut Scratch) {
        let c = 128;
        let nb = th.div_ceil(ROWS);
        // SAFETY: x is read-only in this phase; frame rows of the blocks this worker claims are this worker's.
        let xin = unsafe { x.read() };
        for blk in ctx.items(nb) {
            let (r0, r1) = (blk * ROWS, ((blk + 1) * ROWS).min(th));
            let nr = r1 - r0;
            {
                let xs = sc_x(sc);
                sc_resize(xs, (nr + 6) * c);
                for i in 0..nr + 6 {
                    let t = r0 as isize + i as isize - 3;
                    let d = &mut xs[i * c..(i + 1) * c];
                    if t < 0 || t as usize >= th {
                        d.fill(0.0);
                    } else {
                        d.copy_from_slice(&xin[t as usize * c..(t as usize + 1) * c]);
                    }
                }
            }
            let (xs, y) = sc_xy(sc, nr * 22);
            for r in 0..nr {
                y[r * 22..(r + 1) * 22].copy_from_slice(&self.post.1);
            }
            for j in 0..7 {
                sgemm_nn(nr, 22, c, &xs[j * c..], c, &self.post.0[j * c * 22..], 22, 1.0, y, 22);
            }
            // SAFETY: frame rows [r0, r1) of a claimed block are written by this worker only.
            let o = unsafe { fr.part(r0 * 20, r1 * 20) };
            for r in 0..nr {
                let mut f = [0f32; 20];
                source::istft_frame(&y[r * 22..(r + 1) * 22], &self.istft_inv, &mut f);
                o[r * 20..(r + 1) * 20].copy_from_slice(&f);
            }
        }
    }
}

impl Ups {
    fn out_len(&self, t_in: usize, refl: bool) -> usize {
        (t_in - 1) * self.s + self.k - 2 * self.p + refl as usize
    }
}

fn sc_x(sc: &mut Scratch) -> &mut Vec<f32> {
    sc.aux_a()
}

fn sc_resize(v: &mut Vec<f32>, n: usize) {
    if v.len() < n {
        v.resize(n, 0.0);
    }
}

fn sc_xy(sc: &mut Scratch, ny: usize) -> (&[f32], &mut [f32]) {
    sc.aux_pair(ny)
}

#[allow(clippy::too_many_arguments)]
fn sgemm_nn(m: usize, n: usize, k: usize, a: &[f32], lda: usize, b: &[f32], ldb: usize, beta: f32, c: &mut [f32], ldc: usize) {
    crate::accel::sgemm(crate::accel::Trans::No, crate::accel::Trans::No, m, n, k, 1.0, a, lda, b, ldb, beta, c, ldc);
}

/// The source module's random draws on the host: `rand_ini` `[9]`, `sine_noise` `[L][9]`.
/// `Seeded` draws them with MLX's PRNG on the CPU device (the same key schedule as
/// `SourceModule::forward_padded`), so this engine never touches the GPU.
/// The source's noise for one utterance: `noise_host`'s draw (on a helper thread for
/// `Noise::Seeded`, which takes ~10 ms of MLX CPU time for 10 s of audio) and the phase from
/// it, resolved by worker 0 when the source stage starts.
struct PendingSrc<'s> {
    h: Mutex<Option<std::thread::ScopedJoinHandle<'s, Result<(Vec<f32>, Vec<f32>)>>>>,
    /// the draw when it was made up front (kinds other than `Seeded`)
    pre: Mutex<Option<Result<(Vec<f32>, Vec<f32>)>>>,
    /// (phase, sine noise), or the error text
    v: std::sync::OnceLock<std::result::Result<(Vec<f32>, Vec<f32>), String>>,
}

impl PendingSrc<'_> {
    fn resolve(&self, f0: &[f32]) {
        self.v.get_or_init(|| {
            let h = self.h.lock().unwrap_or_else(|e| e.into_inner()).take();
            let r = match h {
                Some(h) => h.join().unwrap_or_else(|p| std::panic::resume_unwind(p)),
                None => self.pre.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_else(|| Err(anyhow::anyhow!("source noise resolved twice"))),
            };
            r.map(|(rand_ini, sine_noise)| (source::phase_lo(f0, &rand_ini), sine_noise)).map_err(|e| format!("{e:#}"))
        });
    }

    /// (phase, sine noise) after `resolve`; zeros of the right sizes if drawing failed (the
    /// caller reports the error).
    fn get(&self, l: usize) -> (std::borrow::Cow<'_, [f32]>, std::borrow::Cow<'_, [f32]>) {
        match self.v.get() {
            Some(Ok((p, n))) => (p.as_slice().into(), n.as_slice().into()),
            _ => (vec![0f32; l].into(), vec![0f32; l * HARMONICS].into()),
        }
    }
}

/// Runs `f` with the source noise of a `frames`-frame utterance pending: a seeded draw starts on
/// a helper thread now (it overlaps the F0/N predictor and the decoder front end, which do not
/// need it); other kinds are read when the source stage starts.
fn with_noise<R>(noise: &Noise, frames: usize, f: impl FnOnce(&PendingSrc) -> R) -> R {
    let l = 2 * frames * UPSAMPLE_SCALE;
    std::thread::scope(|s| {
        let (h, pre) = match noise {
            Noise::Seeded(seed) => {
                let seed = *seed;
                (Some(std::thread::Builder::new().name("kokoro-cpu-ac-noise".into()).spawn_scoped(s, move || noise_host(&Noise::Seeded(seed), l)).expect("spawning the noise thread")), None)
            }
            _ => (None, Some(noise_host(noise, l))),
        };
        f(&PendingSrc { h: Mutex::new(h), pre: Mutex::new(pre), v: std::sync::OnceLock::new() })
    })
}

fn noise_host(noise: &Noise, l: usize) -> Result<(Vec<f32>, Vec<f32>)> {
    let h = HARMONICS;
    match noise {
        Noise::Zero => Ok((vec![0.0; h], vec![0.0; l * h])),
        Noise::Provided { rand_ini, sine_noise, .. } => {
            ensure!(rand_ini.size() == h, "rand_ini must have 9 elements");
            ensure!(rand_ini.dtype() == Dtype::Float32 && sine_noise.dtype() == Dtype::Float32, "provided noise must be f32");
            ensure!(sine_noise.size() == l * h, "sine_noise must be [1, {l}, 9], got {:?}", sine_noise.shape());
            let r = rand_ini.reshape(&[h as i32])?.contiguous()?;
            let n = sine_noise.reshape(&[(l * h) as i32])?.contiguous()?;
            mlx_rs::transforms::eval([&r, &n])?;
            Ok((r.as_slice::<f32>().to_vec(), n.as_slice::<f32>().to_vec()))
        }
        Noise::Seeded(seed) => {
            // the default CPU stream (a new stream would start a scheduler thread per call)
            let cpu = mlx_rs::Stream::cpu();
            mlx_rs::with_stream(&cpu, || -> Result<(Vec<f32>, Vec<f32>)> {
                let key = mlx_rs::random::key(*seed)?;
                let (k1, k2) = mlx_rs::random::split(&key, 2)?;
                let r: Array = mlx_rs::random::uniform::<_, f32>(0.0f32, 1.0f32, &[h as i32][..], &k1)?;
                let n: Array = mlx_rs::random::normal::<f32>(&[l as i32, h as i32][..], None, None, &k2)?;
                mlx_rs::transforms::eval([&r, &n])?;
                Ok((r.as_slice::<f32>().to_vec(), n.as_slice::<f32>().to_vec()))
            })
            .context("drawing the source noise")
        }
    }
}

#[allow(dead_code)]
const _: () = assert!(N_FFT == 20 && HOP == 5 && N_BINS == 11);
