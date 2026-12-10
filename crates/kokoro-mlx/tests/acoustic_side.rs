//! Acoustic side (F0/N predictor, decoder, iSTFTNet generator) vs upstream PyTorch.
//!
//! Fixtures: `fixtures/acoustic_side/<case>.safetensors`, written by `oracle/dump_acoustic_side.py`.
//! Every stage is checked twice:
//!   * chain   — the engine run end to end from the upstream inputs (errors compound);
//!   * isolated — the stage fed the *upstream* input of that stage (its own error only).
//! Run: `heavy cargo test --release -p kokoro-mlx --test acoustic_side -- --nocapture --test-threads 1`

use kokoro_mlx::decoder::{Decoder, Noise};
use kokoro_mlx::f0n::F0NPredictor;
use kokoro_mlx::istftnet::Trace;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::{ops, Array};
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

type Fx = HashMap<String, Array>;

fn cases() -> Vec<(String, PathBuf)> {
    let dir = fixtures_dir().join("acoustic_side");
    let mut v: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e} (run oracle/dump_acoustic_side.py)", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
        .map(|p| (p.file_stem().unwrap().to_string_lossy().to_string(), p))
        .collect();
    v.sort();
    v
}

fn weights() -> Weights {
    // MLX's default buffer cache (~47 GB here) lets a test process grow until the shared machine
    // swaps; 1 GB costs nothing measurable.
    mlx_rs::memory::set_cache_limit(1 << 30).unwrap();
    Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap()
}

fn nlc(a: &Array) -> Array {
    a.transpose_axes(&[0, 2, 1]).unwrap()
}

fn host(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

struct Cmp {
    rel: f64,
    max_abs: f64,
    snr_db: f64,
}

fn compare(got: &Array, want: &Array) -> Cmp {
    assert_eq!(got.shape(), want.shape(), "shape mismatch");
    let (g, w) = (host(got), host(want));
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in g.iter().zip(w.iter()) {
        let d = *a as f64 - *b as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
        mx = mx.max(d.abs());
    }
    let rel = if den > 0.0 { (num / den).sqrt() } else { num.sqrt() };
    let snr_db = if num > 0.0 { 10.0 * (den / num).log10() } else { f64::INFINITY };
    Cmp { rel, max_abs: mx, snr_db }
}

/// Phases: compare on the circle (a +pi / -pi flip is not an error).
fn compare_phase(got: &Array, want: &Array) -> Cmp {
    let d = got.subtract(want).unwrap();
    let wrapped = ops::atan2(&d.sin().unwrap(), &d.cos().unwrap()).unwrap();
    compare(&wrapped.add(want).unwrap(), want)
}

/// Branch-cut flips: entries where the raw phases differ by more than pi (a sign flip of a
/// near-zero imaginary part). Returns (bin, frame) pairs and the frame count.
fn phase_flips(got: &Array, want: &Array) -> (Vec<(usize, usize)>, usize) {
    let t = want.shape()[2] as usize;
    let (g, w) = (host(got), host(want));
    let flips = g
        .iter()
        .zip(w.iter())
        .enumerate()
        .filter(|(_, (a, b))| ((**a as f64) - (**b as f64)).abs() > std::f64::consts::PI)
        .map(|(i, _)| (i / t, i % t))
        .collect();
    (flips, t)
}

struct Report {
    rows: Vec<(String, String, &'static str, f64, f64)>,
    failures: Vec<String>,
}

impl Report {
    fn add(&mut self, case: &str, stage: &str, mode: &'static str, c: &Cmp, tol: f64) {
        self.rows.push((case.to_string(), stage.to_string(), mode, c.rel, c.max_abs));
        let flag = if c.rel <= tol { "" } else { "  <-- FAIL" };
        println!("{case:16} {mode:8} {stage:22} rel_l2={:9.3e} max_abs={:9.3e}{flag}", c.rel, c.max_abs);
        if c.rel > tol {
            self.failures.push(format!("{case} {mode} {stage}: rel {:.3e} > {tol:.0e}", c.rel));
        }
    }
}

fn provided_noise(fx: &Fx) -> Noise {
    Noise::Provided { rand_ini: fx["rand_ini"].clone(), sine_noise: fx["sine_noise"].clone(), uv_noise: fx["uv_noise"].clone() }
}

const TOL: f64 = 1e-4;

/// Engine configurations checked against upstream (all f32, same tolerances).
#[derive(Clone, Copy, Debug)]
enum Path {
    /// MLX conv1d everywhere (the original implementation)
    Direct,
    /// generator resblocks on the fused FFT-convolution path
    Fft,
}

fn decoder(w: &Weights, path: Path) -> Decoder {
    let mut d = Decoder::new(w).unwrap();
    match path {
        Path::Direct => d.set_fast(false).unwrap(),
        Path::Fft => d.set_fast(true).unwrap(),
    }
    d
}

#[test]
fn acoustic_side_matches_upstream() {
    check_upstream(Path::Direct);
}

#[test]
fn acoustic_side_fft_matches_upstream() {
    check_upstream(Path::Fft);
}

fn check_upstream(path: Path) {
    println!("=== path: {path:?} ===");
    let w = weights();
    let mut f0n = F0NPredictor::new(&w).unwrap();
    f0n.set_fast(matches!(path, Path::Fft)).unwrap();
    let dec = decoder(&w, path);
    let mut rep = Report { rows: vec![], failures: vec![] };
    let mut audio_rows = vec![];

    for (case, path) in cases() {
        let fx: Fx = Array::load_safetensors(&path).unwrap();
        let s_pred = &fx["s_pred"];
        let s_dec = &fx["s_dec"];

        // ---------------- F0/N predictor: chain
        let mut tr = Trace::recording();
        let (f0, n) = f0n.forward_traced(&fx["en"], s_pred, &mut tr).unwrap();
        for k in ["shared_out", "F0_block0", "F0_block1", "F0_block2", "N_block0", "N_block1", "N_block2"] {
            rep.add(&case, k, "chain", &compare(tr.get(k).unwrap(), &fx[k]), TOL);
        }
        rep.add(&case, "F0_pred", "chain", &compare(&f0, &fx["F0_pred"]), TOL);
        rep.add(&case, "N_pred", "chain", &compare(&n, &fx["N_pred"]), TOL);

        // ---------------- F0/N predictor: isolated
        let shared_up = &fx["shared_out"];
        for (name, blocks, proj) in [("F0", &f0n.f0, &f0n.f0_proj), ("N", &f0n.n, &f0n.n_proj)] {
            for i in 0..3 {
                let input = if i == 0 { shared_up.clone() } else { nlc(&fx[&format!("{name}_block{}", i - 1)]) };
                let out = blocks[i].forward_with(f0n.adain.as_ref(), &input, s_pred).unwrap();
                let k = format!("{name}_block{i}");
                rep.add(&case, &k, "isolated", &compare(&nlc(&out), &fx[&k]), TOL);
            }
            let x = nlc(&fx[&format!("{name}_block2")]);
            let t2 = x.shape()[1];
            let p = proj.forward(&x).unwrap().reshape(&[1, t2]).unwrap();
            rep.add(&case, &format!("{name}_pred"), "isolated", &compare(&p, &fx[&format!("{name}_pred")]), TOL);
        }

        // ---------------- Decoder: chain (upstream F0/N, provided noise)
        let noise = provided_noise(&fx);
        let mut tr = Trace::recording();
        let audio = dec.forward_traced(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], s_dec, &noise, &mut tr).unwrap();
        let keys = [
            "F0_conv", "N_conv", "encode", "asr_res", "decode0", "decode1", "decode2", "decode3", "har_source", "har_spec", "har_phase",
            "gen0_noise_conv", "gen0_x_source", "gen0_ups", "gen0", "gen1_noise_conv", "gen1_x_source", "gen1_ups", "gen1", "conv_post",
            "spec", "phase",
        ];
        for k in keys {
            let c = if k == "har_phase" { compare_phase(tr.get(k).unwrap(), &fx[k]) } else { compare(tr.get(k).unwrap(), &fx[k]) };
            rep.add(&case, k, "chain", &c, TOL);
            if k == "har_phase" {
                let (flips, t) = phase_flips(tr.get(k).unwrap(), &fx[k]);
                let edge = flips.iter().filter(|(_, f)| *f == 0 || *f == t - 1).count();
                println!("{case:16} {:8} har_phase +-pi flips: {} of {} ({} in the first/last frame) {:?}", "chain", flips.len(), 11 * t, edge, &flips[..flips.len().min(8)]);
            }
        }
        let c = compare(&audio, &fx["audio"]);
        rep.add(&case, "audio", "chain", &c, TOL);
        audio_rows.push((case.clone(), "chain", c));
        // untraced: the production path (recording disables some fusions, e.g. LeakyReLU folded
        // into the MRF average)
        let audio_u = dec.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], s_dec, &noise).unwrap();
        rep.add(&case, "audio(untraced)", "chain", &compare(&audio_u, &fx["audio"]), TOL);

        // ---------------- Decoder: isolated
        let t2 = fx["F0_pred"].shape()[1];
        let f0c = dec.f0_conv.forward(&fx["F0_pred"].reshape(&[1, t2, 1]).unwrap()).unwrap();
        rep.add(&case, "F0_conv", "isolated", &compare(&nlc(&f0c), &fx["F0_conv"]), TOL);
        let nc = dec.n_conv.forward(&fx["N_pred"].reshape(&[1, t2, 1]).unwrap()).unwrap();
        rep.add(&case, "N_conv", "isolated", &compare(&nlc(&nc), &fx["N_conv"]), TOL);
        let ar = dec.asr_res.forward(&nlc(&fx["asr"])).unwrap();
        rep.add(&case, "asr_res", "isolated", &compare(&nlc(&ar), &fx["asr_res"]), TOL);
        let e = dec.encode.forward_with(dec.adain.as_ref(), &nlc(&fx["encode_in"]), s_dec).unwrap();
        rep.add(&case, "encode", "isolated", &compare(&nlc(&e), &fx["encode"]), TOL);
        for i in 0..4 {
            let o = dec.decode[i].forward_with(dec.adain.as_ref(), &nlc(&fx[&format!("decode{i}_in")]), s_dec).unwrap();
            let k = format!("decode{i}");
            rep.add(&case, &k, "isolated", &compare(&nlc(&o), &fx[&k]), TOL);
        }
        let g = &dec.generator;
        // STFT of the upstream harmonic source
        let (mag, ph) = g.stft.transform(&fx["har_source"]).unwrap();
        rep.add(&case, "har_spec(stft)", "isolated", &compare(&nlc(&mag), &fx["har_spec"]), TOL);
        rep.add(&case, "har_phase(stft)", "isolated", &compare_phase(&nlc(&ph), &fx["har_phase"]), TOL);
        let har_up = nlc(&ops::concatenate(&[&fx["har_spec"], &fx["har_phase"]], 1).unwrap());
        for i in 0..2 {
            let nconv = g.noise_convs[i].forward(&har_up).unwrap();
            rep.add(&case, &format!("gen{i}_noise_conv"), "isolated", &compare(&nlc(&nconv), &fx[&format!("gen{i}_noise_conv")]), TOL);
            let xs = g.noise_res_forward(i, &nlc(&fx[&format!("gen{i}_noise_conv")]), s_dec).unwrap();
            rep.add(&case, &format!("gen{i}_x_source"), "isolated", &compare(&nlc(&xs), &fx[&format!("gen{i}_x_source")]), TOL);
            let prev = if i == 0 { nlc(&fx["decode3"]) } else { nlc(&fx["gen0"]) };
            let u = g.upsample(i, &prev).unwrap();
            rep.add(&case, &format!("gen{i}_ups"), "isolated", &compare(&nlc(&u), &fx[&format!("gen{i}_ups")]), TOL);
            let xin = nlc(&fx[&format!("gen{i}_ups")]).add(nlc(&fx[&format!("gen{i}_x_source")])).unwrap();
            let m = g.mrf(i, &xin, s_dec).unwrap();
            rep.add(&case, &format!("gen{i}(mrf)"), "isolated", &compare(&nlc(&m), &fx[&format!("gen{i}")]), TOL);
        }
        let mut tr = Trace::recording();
        let a = g.post(&nlc(&fx["gen1"]), &mut tr).unwrap();
        rep.add(&case, "conv_post", "isolated", &compare(tr.get("conv_post").unwrap(), &fx["conv_post"]), TOL);
        rep.add(&case, "audio(post)", "isolated", &compare(&a, &fx["audio"]), TOL);
        let istft = g.stft.inverse(&nlc(&fx["spec"]), &nlc(&fx["phase"])).unwrap();
        let c = compare(&istft, &fx["audio"]);
        rep.add(&case, "audio(istft)", "isolated", &c, TOL);

        // ---------------- full acoustic side chain: our F0/N feeding our decoder
        let audio_full = dec.forward(&fx["asr"], &f0, &n, s_dec, &noise).unwrap();
        let c = compare(&audio_full, &fx["audio"]);
        println!("{case:16} {:8} {:22} rel_l2={:9.3e} max_abs={:9.3e} snr={:.1}dB", "full", "audio(F0N+decoder)", c.rel, c.max_abs, c.snr_db);
        audio_rows.push((case.clone(), "full", c));
    }

    println!("\n=== final audio vs upstream (provided noise) ===");
    for (case, mode, c) in &audio_rows {
        println!("{case:16} {mode:6} rel_l2={:9.3e} max_abs={:9.3e} snr={:6.1} dB", c.rel, c.max_abs, c.snr_db);
    }
    if !rep.failures.is_empty() {
        println!("\n{} stage(s) above tolerance:", rep.failures.len());
        for f in &rep.failures {
            println!("  {f}");
        }
    }
    assert!(rep.failures.is_empty(), "{} stage(s) above tolerance", rep.failures.len());
}

/// The CLI path: the F0/N predictor's shared BiLSTM on the CPU (`CpuTextSide::f0n_lstm`), then
/// the GPU blocks from its output (`F0NPredictor::forward_shared`), same tolerance.
#[test]
fn f0n_cpu_lstm_matches_upstream() {
    let w = weights();
    let cpu = kokoro_mlx::text_cpu::CpuTextSide::new(&w).unwrap();
    let f0n = F0NPredictor::new(&w).unwrap();
    let mut rep = Report { rows: vec![], failures: vec![] };
    for (case, path) in cases() {
        let fx: Fx = Array::load_safetensors(&path).unwrap();
        let en = host(&nlc(&fx["en"])); // [F, 640]
        let f = (en.len() / 640) as i32;
        let sh = Array::from_slice(&cpu.f0n_lstm_frames(&en), &[1, f, 512]);
        rep.add(&case, "shared_out(cpu)", "chain", &compare(&sh, &fx["shared_out"]), TOL);
        let (f0, n) = f0n.forward_shared(&sh, &fx["s_pred"]).unwrap();
        rep.add(&case, "F0_pred(cpu lstm)", "chain", &compare(&f0, &fx["F0_pred"]), TOL);
        rep.add(&case, "N_pred(cpu lstm)", "chain", &compare(&n, &fx["N_pred"]), TOL);
    }
    assert!(rep.failures.is_empty(), "{:?}", rep.failures);
}

/// Per-stage timing for the ~12.5 s case (evaluation forced at every stage boundary), plus the
/// unsynchronised end-to-end time and real-time factor.
#[test]
fn acoustic_side_timing() {
    let w = weights();
    let f0n = F0NPredictor::new(&w).unwrap();
    let dec = Decoder::new(&w).unwrap();
    let case = std::env::var("KOKORO_TIMING_CASE").unwrap_or_else(|_| "c4_10s".into());
    let path = fixtures_dir().join("acoustic_side").join(format!("{case}.safetensors"));
    let fx: Fx = Array::load_safetensors(&path).unwrap();
    for (_, a) in fx.iter() {
        a.eval().unwrap();
    }
    let secs = fx["audio"].shape()[1] as f64 / 24000.0;
    let noise = Noise::Seeded(0);
    let run = |trace: &mut Trace| {
        trace.start();
        let (f0, n) = f0n.forward_traced(&fx["en"], &fx["s_pred"], trace).unwrap();
        let a = dec.forward_traced(&fx["asr"], &f0, &n, &fx["s_dec"], &noise, trace).unwrap();
        a.eval().unwrap();
    };
    // warm up (kernel compilation)
    for _ in 0..2 {
        run(&mut Trace::off());
    }
    let reps = 5;
    let mut totals = vec![];
    for _ in 0..reps {
        let t = Instant::now();
        run(&mut Trace::off());
        totals.push(t.elapsed().as_secs_f64());
    }
    totals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut per_stage: Vec<(String, Vec<f64>)> = vec![];
    for _ in 0..reps {
        let mut tr = Trace::timing();
        run(&mut tr);
        for (i, (name, dt)) in tr.timings.iter().enumerate() {
            if per_stage.len() <= i {
                per_stage.push((name.clone(), vec![]));
            }
            per_stage[i].1.push(*dt);
        }
    }
    println!("\n=== timing: {case} ({secs:.2} s audio), median of {reps}, eval forced per stage ===");
    let mut sum = 0.0;
    for (name, v) in per_stage.iter_mut() {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let m = v[v.len() / 2];
        sum += m;
        println!("{name:22} {:8.2} ms", m * 1e3);
    }
    println!("{:22} {:8.2} ms (sum of synced stages)", "total", sum * 1e3);
    // Where the generator's time goes: one k=11 resblock at the last stage's resolution, whole
    // block vs its six convolutions alone (the rest is AdaIN statistics / affine and Snake).
    {
        let g = &dec.generator;
        let x = nlc(&fx["gen1_ups"]);
        x.eval().unwrap();
        let s = &fx["s_dec"];
        let time = |f: &dyn Fn() -> Array| {
            let mut v = vec![];
            for _ in 0..5 {
                let t = Instant::now();
                f().eval().unwrap();
                v.push(t.elapsed().as_secs_f64());
            }
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[2] * 1e3
        };
        let rb = &g.resblocks[5];
        let whole = time(&|| rb.forward(&x, s).unwrap());
        let convs = time(&|| {
            let mut y = x.clone();
            for j in 0..3 {
                y = rb.convs1[j].forward(&y).unwrap();
                y = rb.convs2[j].forward(&y).unwrap();
            }
            y
        });
        println!("gen1 resblock k=11 [{:?}]: whole {whole:.2} ms, its 6 convs alone {convs:.2} ms", x.shape());
    }
    let med = totals[reps / 2];
    println!("unsynced end-to-end: median {:.2} ms, min {:.2} ms -> RTF {:.4} ({:.0}x real time)", med * 1e3, totals[0] * 1e3, med / secs, secs / med);
}

/// `Noise::Zero` is deterministic; `Noise::Seeded` is deterministic per seed and differs across
/// seeds; both give finite audio of the right length.
#[test]
fn noise_modes() {
    let w = weights();
    let dec = Decoder::new(&w).unwrap();
    let (_, path) = cases().into_iter().next().expect("no fixtures");
    let fx: Fx = Array::load_safetensors(&path).unwrap();
    let run = |n: &Noise| host(&dec.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"], n).unwrap());
    let z1 = run(&Noise::Zero);
    let z2 = run(&Noise::Zero);
    let s1 = run(&Noise::Seeded(7));
    let s2 = run(&Noise::Seeded(7));
    let s3 = run(&Noise::Seeded(8));
    assert_eq!(z1.len(), fx["audio"].shape()[1] as usize);
    assert!(z1.iter().chain(s1.iter()).all(|v| v.is_finite()));
    assert_eq!(z1, z2);
    assert_eq!(s1, s2);
    assert_ne!(s1, s3);
}

// ---------------------------------------------------------------------------------------------
// Log-mel distance (port of `oracle/audio_compare.py`'s mel_db: periodic Hann 1024, hop 256,
// frames fully inside the signal, |X|^2 -> 80 HTK triangular filters 0..12 kHz -> 10 log10(max(P,
// 1e-10)), both clamped at (max of A) - 80 dB, per-frame RMSE over the 80 bins).
// ---------------------------------------------------------------------------------------------

fn fft_inplace(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let (xr, xi) = (re[b] * c - im[b] * s, re[b] * s + im[b] * c);
                re[b] = re[a] - xr;
                im[b] = im[a] - xi;
                re[a] += xr;
                im[a] += xi;
            }
        }
        len <<= 1;
    }
}

fn log_mel_db(x: &[f32]) -> Vec<[f64; 80]> {
    const N: usize = 1024;
    const HOP: usize = 256;
    let hz_to_mel = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let mel_to_hz = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let (m0, m1) = (hz_to_mel(0.0), hz_to_mel(12000.0));
    let pts: Vec<f64> = (0..82).map(|i| mel_to_hz(m0 + (m1 - m0) * i as f64 / 81.0)).collect();
    let mut out = vec![];
    if x.len() < N {
        return out;
    }
    for f in 0..1 + (x.len() - N) / HOP {
        let mut re: Vec<f64> = (0..N).map(|i| x[f * HOP + i] as f64 * (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / N as f64).cos())).collect();
        let mut im = vec![0f64; N];
        fft_inplace(&mut re, &mut im);
        let mut row = [0f64; 80];
        for (m, r) in row.iter_mut().enumerate() {
            let (lo, c, hi) = (pts[m], pts[m + 1], pts[m + 2]);
            let mut p = 0.0;
            for k in 0..=N / 2 {
                let fr = k as f64 * 24000.0 / N as f64;
                let w = ((fr - lo) / (c - lo)).min((hi - fr) / (hi - c)).max(0.0);
                if w > 0.0 {
                    p += w * (re[k] * re[k] + im[k] * im[k]);
                }
            }
            *r = 10.0 * p.max(1e-10).log10();
        }
        out.push(row);
    }
    out
}

/// (median, p95, max) per-frame log-mel RMSE of `b` against reference `a`, in dB.
fn mel_distance(a: &[f32], b: &[f32]) -> (f64, f64, f64) {
    let (la, lb) = (log_mel_db(a), log_mel_db(b));
    let floor = la.iter().flat_map(|r| r.iter()).cloned().fold(f64::NEG_INFINITY, f64::max) - 80.0;
    let mut d: Vec<f64> = la
        .iter()
        .zip(lb.iter())
        .map(|(x, y)| (x.iter().zip(y.iter()).map(|(p, q)| (p.max(floor) - q.max(floor)).powi(2)).sum::<f64>() / 80.0).sqrt())
        .collect();
    d.sort_by(|p, q| p.partial_cmp(q).unwrap());
    let pct = |q: f64| d[((d.len() - 1) as f64 * q).round() as usize];
    (pct(0.5), pct(0.95), d[d.len() - 1])
}

/// Opt-in half precision (generator frequency domain in f16 / bf16) vs the default f32 fast path
/// and vs upstream, on every fixture (upstream F0/N and noise). Lengths are identical by
/// construction (the decoder never decides lengths); bounds: f16 median <= 0.1 dB, p95 <= 0.3 dB
/// (upstream's own seed-to-seed noise floor is ~0.55 dB median per line).
#[test]
fn half_precision_option() {
    let w = weights();
    let d32 = Decoder::new(&w).unwrap();
    let mut d16 = Decoder::new_reference(&w).unwrap();
    d16.set_fast_dtype(mlx_rs::Dtype::Float16).unwrap();
    let mut db16 = Decoder::new_reference(&w).unwrap();
    db16.set_fast_dtype(mlx_rs::Dtype::Bfloat16).unwrap();
    let dump = std::env::var_os("KOKORO_DUMP_DIR").map(PathBuf::from);
    let mut worst = (0f64, 0f64);
    for (case, path) in cases() {
        let fx: Fx = Array::load_safetensors(&path).unwrap();
        let noise = provided_noise(&fx);
        let run = |d: &Decoder| host(&d.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"], &noise).unwrap());
        let (a32, a16, ab16, up) = (run(&d32), run(&d16), run(&db16), host(&fx["audio"]));
        assert_eq!(a16.len(), a32.len());
        assert_eq!(ab16.len(), a32.len());
        let m32 = mel_distance(&up, &a32);
        let m16 = mel_distance(&a32, &a16);
        let mb16 = mel_distance(&a32, &ab16);
        let m16u = mel_distance(&up, &a16);
        println!(
            "{case:16} mel dB (median/p95/max): f32 vs upstream {:.4}/{:.4}/{:.4} | f16 vs f32 {:.4}/{:.4}/{:.4} | f16 vs upstream {:.4}/{:.4} | bf16 vs f32 {:.4}/{:.4}/{:.4}",
            m32.0, m32.1, m32.2, m16.0, m16.1, m16.2, m16u.0, m16u.1, mb16.0, mb16.1, mb16.2
        );
        worst = (worst.0.max(m16.0), worst.1.max(m16.1));
        if let Some(dir) = &dump {
            for (n, v) in [("f32", &a32), ("f16", &a16), ("bf16", &ab16), ("upstream", &up)] {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{case}_{n}.f32")), bytes).unwrap();
            }
        }
    }
    assert!(worst.0 <= 0.1 && worst.1 <= 0.3, "f16 mel distance too large: median {:.3} dB, p95 {:.3} dB", worst.0, worst.1);
}
