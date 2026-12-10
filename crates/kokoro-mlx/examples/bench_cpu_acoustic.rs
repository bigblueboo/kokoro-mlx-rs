//! Time the CPU acoustic engine (`cpu_vocoder::CpuAcoustic`: F0/N blocks + decoder) on the
//! acoustic-side fixtures, optionally against the GPU decoder and with the GPU busy meanwhile.
//!
//! Usage: bench_cpu_acoustic [--cases c0_hi,c4_10s] [--workers 8] [--reps 5] [--gpu]
//!        [--gpu-load]   (a second thread runs the GPU decoder on c4_10s in a loop meanwhile)
//!        [--text-load]  (a second thread runs the CPU text side + F0/N BiLSTM on batches of 8
//!                        synthetic 150-token utterances in a loop meanwhile, as the CLI's text
//!                        worker does)
//! Set KOKORO_CPU_ACOUSTIC_PROFILE=1 for per-phase times, KOKORO_CPU_DIAG=1 for per-category
//! hardware counters of the timed reps (round 5). Timing runs go through bench/excl.sh.

use anyhow::Result;
use kokoro_mlx::cpu_vocoder::CpuAcoustic;
use kokoro_mlx::decoder::{Decoder, Noise};
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

fn host(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap().contiguous().unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |name: &str, def: &str| -> String { args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned().unwrap_or_else(|| def.to_string()) };
    let flag = |name: &str| args.iter().any(|a| a == name);
    let cases = arg("--cases", "c0_hi,c1_fox,c4_10s,c7_25s");
    let workers: usize = arg("--workers", "8").parse()?;
    let reps: usize = arg("--reps", "5").parse()?;
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let t = Instant::now();
    let cpu = CpuAcoustic::new(&w, workers)?;
    println!("CpuAcoustic::new: {:.0} ms; workers {workers}", t.elapsed().as_secs_f64() * 1e3);
    let dec = Decoder::new(&w)?;
    let stop = AtomicBool::new(false);
    std::thread::scope(|s| -> Result<()> {
        if flag("--gpu-load") {
            let stop = &stop;
            s.spawn(move || {
                // its own weights and decoder: nothing MLX crosses threads
                let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
                let d = Decoder::new(&w).unwrap();
                let fx = Array::load_safetensors(fixtures_dir().join("acoustic_side").join("c4_10s.safetensors")).unwrap();
                let mut n = 0;
                let t0 = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    let a = d.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &fx["s_dec"], &Noise::Seeded(n)).unwrap();
                    a.eval().unwrap();
                    n += 1;
                }
                let dt = t0.elapsed().as_secs_f64();
                println!("gpu load: {n} c4_10s decodes in {dt:.2} s ({:.1} ms each)", dt * 1e3 / n.max(1) as f64);
            });
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        if flag("--text-load") {
            let stop = &stop;
            s.spawn(move || {
                use kokoro_mlx::text_cpu::{CpuItem, CpuTextSide};
                let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
                let cpu = CpuTextSide::new(&w).unwrap();
                let ids: Vec<Vec<i32>> = (0..8).map(|u| std::iter::once(0).chain((0..148).map(|i| ((i * 7 + u * 13) % 170 + 1) as i32)).chain(std::iter::once(0)).collect()).collect();
                let ref_s: Vec<f32> = (0..256).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect();
                let mut n = 0;
                let t0 = Instant::now();
                while !stop.load(Ordering::Relaxed) {
                    let items: Vec<CpuItem> = ids.iter().map(|v| CpuItem { ids: v, ref_s: &ref_s, speed: 1.0 }).collect();
                    let outs = cpu.forward_batch(&items).unwrap();
                    std::hint::black_box(kokoro_mlx::model::HostTextOut::with_f0n_lstm(&cpu, outs));
                    n += 1;
                }
                let dt = t0.elapsed().as_secs_f64();
                println!("text load: {n} batches of 8 in {dt:.2} s ({:.1} ms each)", dt * 1e3 / n.max(1) as f64);
            });
            std::thread::sleep(std::time::Duration::from_secs(2));
        }
        for case in cases.split(',') {
            let path = fixtures_dir().join("acoustic_side").join(format!("{case}.safetensors"));
            let fx = Array::load_safetensors(&path)?;
            let asr = host(&fx["asr"]);
            let frames = asr.len() / 512;
            let shared = host(&fx["shared_out"]);
            let ref_s: Vec<f32> = host(&fx["s_dec"]).into_iter().chain(host(&fx["s_pred"])).collect();
            let noise = Noise::Seeded(7);
            let secs = 600.0 * frames as f64 / 24000.0;
            let mut ts = vec![];
            for r in 0..reps + 1 {
                if r == 1 {
                    kokoro_mlx::cpu_vocoder::diag_reset();
                }
                let t = Instant::now();
                let a = cpu.acoustic_host(&shared, &asr, frames, &ref_s, &noise)?;
                ts.push(t.elapsed().as_secs_f64() * 1e3);
                std::hint::black_box(a);
            }
            ts.remove(0);
            let cm = median(ts.clone());
            print!("{case:16} {secs:6.2} s audio: cpu {cm:7.1} ms (min {:.1})", ts.iter().cloned().fold(f64::MAX, f64::min));
            if flag("--gpu") && !flag("--gpu-load") {
                let mut gs = vec![];
                for _ in 0..reps + 1 {
                    let t = Instant::now();
                    let (f0, n) = (&fx["F0_pred"], &fx["N_pred"]);
                    let a = dec.forward(&fx["asr"], f0, n, &fx["s_dec"], &noise)?;
                    a.eval()?;
                    gs.push(t.elapsed().as_secs_f64() * 1e3);
                }
                gs.remove(0);
                let gm = median(gs);
                print!("  gpu decoder {gm:6.1} ms  ratio {:.2}", cm / gm);
            }
            println!();
            if let Some(r) = kokoro_mlx::cpu_vocoder::diag_report() {
                print!("{r}");
            }
        }
        stop.store(true, Ordering::Relaxed);
        Ok(())
    })?;
    Ok(())
}

