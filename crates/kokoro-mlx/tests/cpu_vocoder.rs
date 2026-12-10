//! The CPU acoustic engine (`cpu_vocoder::CpuAcoustic`) against upstream PyTorch and against the
//! GPU path, on the acoustic-side fixtures (`fixtures/acoustic_side/*.safetensors`), plus its
//! determinism (same bytes for any team size and across runs).
//! Run: `heavy cargo test --release -p kokoro-mlx --test cpu_vocoder -- --nocapture --test-threads 1`

use kokoro_mlx::cpu_vocoder::CpuAcoustic;
use kokoro_mlx::decoder::{Decoder, Noise};
use kokoro_mlx::f0n::F0NPredictor;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;
use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

type Fx = HashMap<String, Array>;

const TOL: f64 = 1e-4;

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
    mlx_rs::memory::set_cache_limit(1 << 30).unwrap();
    Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap()
}

fn host(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

/// (rel L2, max abs, SNR dB) of `got` against `want`.
fn compare(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        let d = *a as f64 - *b as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
        mx = mx.max(d.abs());
    }
    let rel = if den > 0.0 { (num / den).sqrt() } else { num.sqrt() };
    (rel, mx, if num > 0.0 { 10.0 * (den / num).log10() } else { f64::INFINITY })
}

fn provided_noise(fx: &Fx) -> Noise {
    Noise::Provided { rand_ini: fx["rand_ini"].clone(), sine_noise: fx["sine_noise"].clone(), uv_noise: fx["uv_noise"].clone() }
}

#[test]
fn cpu_acoustic_matches_upstream_and_gpu() {
    let w = weights();
    let cpu = CpuAcoustic::new(&w, 8).unwrap();
    let dec = Decoder::new(&w).unwrap();
    let f0n = F0NPredictor::new(&w).unwrap();
    let mut failures = vec![];
    let mut check = |case: &str, what: &str, got: &[f32], want: &[f32], tol: Option<f64>| {
        let (rel, mx, snr) = compare(got, want);
        let flag = match tol {
            Some(t) if rel > t => {
                failures.push(format!("{case} {what}: rel {rel:.3e} > {t:.0e}"));
                "  <-- FAIL"
            }
            Some(_) => "",
            None => "  (report only)",
        };
        println!("{case:16} {what:34} rel_l2={rel:9.3e} max_abs={mx:9.3e} snr={snr:6.1} dB{flag}");
    };
    for (case, path) in cases() {
        let fx: Fx = Array::load_safetensors(&path).unwrap();
        let asr = host(&fx["asr"]);
        let frames = asr.len() / 512;
        let (f0_up, n_up) = (host(&fx["F0_pred"]), host(&fx["N_pred"]));
        let s_dec = host(&fx["s_dec"]);
        let s_pred = host(&fx["s_pred"]);
        let noise = provided_noise(&fx);

        // F0/N residual blocks + projections from the upstream shared-LSTM output
        let shared = host(&fx["shared_out"]);
        let (f0, n) = cpu.f0n(&shared, frames, &s_pred).unwrap();
        check(&case, "F0_pred (cpu) vs upstream", &f0, &f0_up, Some(TOL));
        check(&case, "N_pred (cpu) vs upstream", &n, &n_up, Some(TOL));
        let (gf0, gn) = f0n.forward_shared(&fx["shared_out"], &fx["s_pred"]).unwrap();
        check(&case, "F0_pred (cpu) vs gpu", &f0, &host(&gf0), Some(TOL));
        check(&case, "N_pred (cpu) vs gpu", &n, &host(&gn), Some(TOL));

        // decoder from the upstream F0/N, provided noise
        let t = Instant::now();
        let audio = cpu.forward(&asr, &f0_up, &n_up, &s_dec, &noise).unwrap();
        let dt = t.elapsed();
        assert_eq!(audio.len(), 600 * frames);
        check(&case, "audio (cpu decoder) vs upstream", &audio, &host(&fx["audio"]), Some(TOL));
        let gpu = dec.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"], &noise).unwrap();
        check(&case, "audio (cpu decoder) vs gpu", &audio, &host(&gpu), Some(TOL));
        println!("{case:16} cpu decoder {:.1} ms for {:.2} s of audio", dt.as_secs_f64() * 1e3, audio.len() as f64 / 24000.0);

        // the whole CPU acoustic side (F0/N + decoder); the phase integrator amplifies F0
        // differences, so this is reported, as the GPU path's own full chain is
        let ref_s: Vec<f32> = s_dec.iter().chain(&s_pred).copied().collect();
        let full = cpu.acoustic_host(&shared, &asr, frames, &ref_s, &noise).unwrap();
        check(&case, "audio (cpu F0N + decoder) vs upstream", &full, &host(&fx["audio"]), None);
        let gfull = dec.forward(&fx["asr"], &gf0, &gn, &fx["s_dec"], &noise).unwrap();
        check(&case, "audio (gpu F0N + decoder) vs upstream", &host(&gfull), &host(&fx["audio"]), None);
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The same bytes for any team size and across repeated runs (seeded noise).
#[test]
fn cpu_acoustic_is_deterministic() {
    let w = weights();
    let mut cpu = CpuAcoustic::new(&w, 1).unwrap();
    let mut base = vec![];
    // c0_hi runs stage 0 on the direct algorithm, c1_fox on the FFT path
    for case in ["c0_hi", "c1_fox"] {
        let fx: Fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join(format!("{case}.safetensors"))).unwrap();
        let asr = host(&fx["asr"]);
        let (f0, n, s) = (host(&fx["F0_pred"]), host(&fx["N_pred"]), host(&fx["s_dec"]));
        let noise = Noise::Seeded(1234);
        cpu.set_workers(1);
        base = cpu.forward(&asr, &f0, &n, &s, &noise).unwrap();
        for workers in [1, 2, 3, 5, 8, 8, 12] {
            cpu.set_workers(workers);
            let a = cpu.forward(&asr, &f0, &n, &s, &noise).unwrap();
            let same = a.iter().zip(&base).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{case}, {workers} workers: output differs from 1 worker");
        }
    }
    let fx: Fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join("c1_fox.safetensors")).unwrap();
    let noise = Noise::Seeded(1234);
    // seeded noise: the CPU engine draws it on MLX's CPU device; report how close the result is
    // to the GPU path with the same seed
    let dec = Decoder::new(&w).unwrap();
    let gpu = host(&dec.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"], &noise).unwrap());
    let (rel, mx, _) = compare(&base, &gpu);
    println!("seeded noise, cpu vs gpu: rel_l2={rel:.3e} max_abs={mx:.3e}");
}
