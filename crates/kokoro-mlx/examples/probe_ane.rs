//! Verify and benchmark `kokoro_mlx::ane::AneEngine` + `CpuAcoustic::prepare_ane` against
//! upstream PyTorch and our f32 GPU reference on the acoustic fixtures (same F0/N and noise).
//!
//! Run: `bench/excl.sh heavy cargo run --release -p kokoro-mlx --example probe_ane -- <ane_dir> [cache_dir]`

use anyhow::Result;
use kokoro_mlx::ane::AneEngine;
use kokoro_mlx::cpu_vocoder::CpuAcoustic;
use kokoro_mlx::decoder::{Decoder, Noise};
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;
use std::path::PathBuf;
use std::time::Instant;

fn host(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

fn snr_db(ref_a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut sig, mut err) = (0f64, 0f64);
    for (&x, &y) in ref_a.iter().zip(b) {
        sig += (x as f64) * (x as f64);
        let d = (x - y) as f64;
        err += d * d;
    }
    let snr = 10.0 * (sig / err.max(1e-30)).log10();
    let rel = (err / sig.max(1e-30)).sqrt();
    (snr, rel)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let ane_dir = PathBuf::from(args.get(1).expect("usage: probe_ane <ane_dir> [cache_dir]"));
    let cache_dir = args.get(2).map(PathBuf::from);
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let dec = Decoder::new(&w)?;
    let cpu = CpuAcoustic::new(&w, 8)?;
    let ane = AneEngine::open(&ane_dir, cache_dir.as_deref(), &[])?;

    for case in ["c1_fox", "c4_10s", "c7_25s"] {
        let fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join(format!("{case}.safetensors")))?;
        let (asr, f0, n, s) = (&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"]);
        let noise = Noise::Provided {
            rand_ini: fx["rand_ini"].clone(),
            sine_noise: fx["sine_noise"].clone(),
            uv_noise: fx["uv_noise"].clone(),
        };
        let gpu_audio = host(&dec.forward(asr, f0, n, s, &noise)?);
        let up_audio = host(&fx["audio"]);
        let frames = asr.shape()[2] as usize;
        let (asr_h, f0_h, n_h, s_h) = (host(asr), host(f0), host(n), host(s));

        let t_prep = Instant::now();
        let (xpre, har) = cpu.prepare_ane_f0n(&asr_h, &f0_h, &n_h, &s_h, &noise)?;
        let prep_ms = t_prep.elapsed().as_secs_f64() * 1e3;

        // First call includes sequential bucket load
        let t_first = Instant::now();
        let ane_audio = ane.synthesize(&xpre, frames, &har, &s_h)?;
        let first_ms = t_first.elapsed().as_secs_f64() * 1e3;

        // Warm timing (5 reps)
        let mut times = vec![];
        for _ in 0..5 {
            let t = Instant::now();
            let _ = ane.synthesize(&xpre, frames, &har, &s_h)?;
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        times.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med_ms = times[times.len() / 2];

        let (snr_gpu, rel_gpu) = snr_db(&gpu_audio, &ane_audio);
        let (snr_up, rel_up) = snr_db(&up_audio, &ane_audio);
        let sec = (ane_audio.len() as f64) / 24000.0;
        println!(
            "{case:8} ({sec:5.2}s, r={:2}): load+1st={first_ms:6.1}ms  prep={prep_ms:4.1}ms  ane_med={med_ms:5.1}ms ({:5.0}x RT) | vs_gpu SNR={snr_gpu:5.1}dB rel={rel_gpu:.3e} | vs_up SNR={snr_up:5.1}dB rel={rel_up:.3e}",
            ane.bucket_for(2 * frames).unwrap(),
            sec / (med_ms * 1e-3),
        );
        // Save wavs for c4_10s so we can check mel distance via oracle/audio_compare.py
        if case == "c4_10s" {
            let save = |p: &str, v: &[f32]| {
                let mut bytes = Vec::with_capacity(44 + v.len() * 2);
                let data_len = (v.len() * 2) as u32;
                bytes.extend_from_slice(b"RIFF");
                bytes.extend_from_slice(&(36 + data_len).to_le_bytes());
                bytes.extend_from_slice(b"WAVEfmt ");
                bytes.extend_from_slice(&16u32.to_le_bytes());
                bytes.extend_from_slice(&1u16.to_le_bytes());
                bytes.extend_from_slice(&1u16.to_le_bytes());
                bytes.extend_from_slice(&24000u32.to_le_bytes());
                bytes.extend_from_slice(&(24000u32 * 2).to_le_bytes());
                bytes.extend_from_slice(&2u16.to_le_bytes());
                bytes.extend_from_slice(&16u16.to_le_bytes());
                bytes.extend_from_slice(b"data");
                bytes.extend_from_slice(&data_len.to_le_bytes());
                for &x in v {
                    let q = (x.clamp(-1.0, 1.0) * 32767.0).round() as i16;
                    bytes.extend_from_slice(&q.to_le_bytes());
                }
                std::fs::write(p, bytes).unwrap();
            };
            save("/tmp/probe_ane_c4_gpu.wav", &gpu_audio);
            save("/tmp/probe_ane_c4_ane.wav", &ane_audio);
            save("/tmp/probe_ane_c4_up.wav", &up_audio);
        }
    }

    // Test 2-thread concurrent ANE execution: r=6 (c4_10s) + r=10 (c7_25s) simultaneously!
    if args.iter().any(|a| a == "--concurrent") {
        let load_case = |name: &str| -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, usize, f64)> {
            let fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join(format!("{name}.safetensors")))?;
            let (asr, f0, n, s) = (&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"]);
            let noise = Noise::Provided { rand_ini: fx["rand_ini"].clone(), sine_noise: fx["sine_noise"].clone(), uv_noise: fx["uv_noise"].clone() };
            let frames = asr.shape()[2] as usize;
            let (asr_h, f0_h, n_h, s_h) = (host(asr), host(f0), host(n), host(s));
            let (xpre, har) = cpu.prepare_ane_f0n(&asr_h, &f0_h, &n_h, &s_h, &noise)?;
            Ok((xpre, har, s_h, frames, (frames * 600) as f64 / 24000.0))
        };
        let (x6, h6, s6, f6, sec6) = load_case("c4_10s")?;
        let (x10, h10, s10, f10, sec10) = load_case("c7_25s")?;
        // Ensure both r=6 and r=10 are resident (2 buckets <= MAX_RESIDENT_BUCKETS)
        let _ = ane.synthesize_in_bucket(6, &x6, f6, &h6, &s6)?;
        let _ = ane.synthesize_in_bucket(10, &x10, f10, &h10, &s10)?;

        // 1. Sequential baseline (10x r=6 + 5x r=10)
        let t_seq = Instant::now();
        for _ in 0..10 { let _ = ane.synthesize_in_bucket(6, &x6, f6, &h6, &s6)?; }
        for _ in 0..5 { let _ = ane.synthesize_in_bucket(10, &x10, f10, &h10, &s10)?; }
        let seq_s = t_seq.elapsed().as_secs_f64();
        let tot_audio = 10.0 * sec6 + 5.0 * sec10;
        println!("ANE sequential (10x r=6 + 5x r=10 = {tot_audio:.1}s): {seq_s:.3}s ({:.1} audio-s/s)", tot_audio / seq_s);

        // 2. Concurrent 2-thread (thread A: 10x r=6, thread B: 5x r=10)
        let t_par = Instant::now();
        std::thread::scope(|sc| {
            let ane_ref = &ane;
            let h_a = sc.spawn(|| -> Result<f64> {
                let t = Instant::now();
                for _ in 0..10 { let _ = ane_ref.synthesize_in_bucket(6, &x6, f6, &h6, &s6)?; }
                Ok(t.elapsed().as_secs_f64())
            });
            let h_b = sc.spawn(|| -> Result<f64> {
                let t = Instant::now();
                for _ in 0..5 { let _ = ane_ref.synthesize_in_bucket(10, &x10, f10, &h10, &s10)?; }
                Ok(t.elapsed().as_secs_f64())
            });
            let ta = h_a.join().unwrap().unwrap();
            let tb = h_b.join().unwrap().unwrap();
            println!("  thread r=6: {ta:.3}s, thread r=10: {tb:.3}s");
        });
        let par_s = t_par.elapsed().as_secs_f64();
        println!("ANE CONCURRENT (10x r=6 + 5x r=10 = {tot_audio:.1}s): {par_s:.3}s ({:.1} audio-s/s, {:.2}x vs seq!)", tot_audio / par_s, seq_s / par_s);
    }
    Ok(())
}
