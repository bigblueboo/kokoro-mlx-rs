//! The hybrid decoder (`Decoder::forward_hybrid`: noise branches on a CPU team, main path on the
//! GPU) against upstream PyTorch and the GPU path on the acoustic-side fixtures, plus its
//! determinism (same bytes for any CPU team size and across runs).
//! Run: `heavy cargo test --release -p kokoro-mlx --test hybrid_decoder -- --nocapture --test-threads 1`

use kokoro_mlx::cpu_vocoder::CpuAcoustic;
use kokoro_mlx::decoder::{Decoder, Hybrid, Noise};
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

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

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let (mut num, mut den) = (0f64, 0f64);
    for (a, b) in got.iter().zip(want) {
        let d = *a as f64 - *b as f64;
        num += d * d;
        den += (*b as f64) * (*b as f64);
    }
    (num / den).sqrt()
}

fn provided_noise(fx: &Fx) -> Noise {
    Noise::Provided { rand_ini: fx["rand_ini"].clone(), sine_noise: fx["sine_noise"].clone(), uv_noise: fx["uv_noise"].clone() }
}

/// Every plan (which stages' noise branches run on the CPU) within 1e-4 of upstream on every
/// fixture, from upstream's F0 / N with upstream's noise.
#[test]
fn hybrid_matches_upstream_and_gpu() {
    let w = weights();
    let cpu = Arc::new(CpuAcoustic::new(&w, 8).unwrap());
    let dec = Decoder::new(&w).unwrap();
    let plans = [[false, true], [true, true], [true, false]].map(|p| (p, Hybrid::new(cpu.clone(), 8, p)));
    let mut failures = vec![];
    for (case, path) in cases() {
        let fx: Fx = Array::load_safetensors(&path).unwrap();
        let noise = provided_noise(&fx);
        let want = host(&fx["audio"]);
        let (asr, f0, n, s) = (&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"]);
        let gpu = host(&dec.forward(asr, f0, n, s, &noise).unwrap());
        println!("{case:16} gpu    vs upstream rel_l2={:9.3e}", rel_l2(&gpu, &want));
        for (p, h) in &plans {
            let a = host(&dec.forward_hybrid(asr, f0, n, s, &noise, h).unwrap());
            let (up, g) = (rel_l2(&a, &want), rel_l2(&a, &gpu));
            println!("{case:16} hybrid cpu stages {p:?}: vs upstream rel_l2={up:9.3e}, vs gpu {g:9.3e}");
            if !(up <= TOL) {
                failures.push(format!("{case} {p:?}: rel {up:.3e} > {TOL:.0e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// The same bytes for any CPU team size and across repeated runs (seeded noise, the default
/// plan and the both-stages plan).
#[test]
fn hybrid_is_deterministic() {
    let w = weights();
    let cpu = Arc::new(CpuAcoustic::new(&w, 8).unwrap());
    let dec = Decoder::new(&w).unwrap();
    let noise = Noise::Seeded(77);
    for case in ["c0_hi", "c1_fox"] {
        let fx: Fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join(format!("{case}.safetensors"))).unwrap();
        let (asr, f0, n, s) = (&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"]);
        for plan in [[false, true], [true, true]] {
            let mut base: Option<Vec<f32>> = None;
            for workers in [1, 3, 8, 8, 12] {
                let h = Hybrid::new(cpu.clone(), workers, plan);
                let a = host(&dec.forward_hybrid(asr, f0, n, s, &noise, &h).unwrap());
                match &base {
                    None => base = Some(a),
                    Some(b) => assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()), "{case} {plan:?}: {workers} workers differ from 1"),
                }
            }
        }
        // the CPU branch reaches the GPU bound in place (no copy)
        let h = Hybrid::stage1(cpu.clone(), 8);
        let mut tm = kokoro_mlx::decoder::HybridTimes::default();
        dec.forward_hybrid_timed(asr, f0, n, s, &noise, &h, Some(&mut tm)).unwrap().eval().unwrap();
        assert_eq!(tm.in_place, [false, true], "{case}: stage-1 branch not bound in place");
    }
}
