//! Loop the CPU text side on one fixture for profiling (`sample <pid>` / Instruments).
//! `heavy cargo run --release -p kokoro-mlx --example profile_text_cpu -- [fixture-prefix] [seconds] [batch]`

use kokoro_mlx::text_cpu::{CpuItem, CpuTextSide};
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let prefix = args.first().cloned().unwrap_or_else(|| "len200".into());
    let secs: f64 = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(10.0);
    let batch: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(1);
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    let mut cpu = CpuTextSide::new(&w).unwrap();
    if std::env::var_os("NO_TE_THREAD").is_some() {
        cpu.opts.text_encoder_thread = false;
    }
    if std::env::var_os("NO_DIR_THREADS").is_some() {
        cpu.opts.lstm_dir_threads = false;
    }
    if std::env::var_os("SLOW_CELL").is_some() {
        cpu.opts.fast_cell = false;
    }
    if std::env::var_os("BLAS_SINGLE").is_some() {
        kokoro_mlx::accel::set_blas_multithreaded(false);
    }
    let dir = fixtures_dir().join("text_side");
    let path = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.file_name().unwrap().to_string_lossy().starts_with(&prefix))
        .unwrap();
    let f = Array::load_safetensors(&path).unwrap();
    let ids = f["input_ids"].as_slice::<i32>().to_vec();
    let ref_s = f["ref_s"].as_slice::<f32>().to_vec();
    let items: Vec<CpuItem> = (0..batch).map(|_| CpuItem { ids: &ids, ref_s: &ref_s, speed: 1.0 }).collect();
    println!("pid {} T={} batch {batch}", std::process::id(), ids.len());
    if std::env::var_os("STAGES").is_some() {
        for _ in 0..5 {
            let v = cpu.profile_stages_batch(&items).unwrap();
            println!("{}", v.iter().map(|(l, ms)| format!("{l} {ms:.2}")).collect::<Vec<_>>().join(" | "));
            let c: Vec<usize> = kokoro_mlx::cpu_team::CLAIMS.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
            println!("GEMM panels claimed on P0/P1/E: {c:?}");
            let l: Vec<u64> = kokoro_mlx::text_cpu::LSTM_DIAG.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
            let a: Vec<u64> = kokoro_mlx::text_cpu::ATTN_DIAG.iter().map(|a| a.swap(0, std::sync::atomic::Ordering::Relaxed)).collect();
            if a[1] > 0 {
                println!("attention tasks: {} tasks, {:.2} ms summed, {:.1} us/task", a[1], a[0] as f64 / 1e6, a[0] as f64 / 1e3 / a[1] as f64);
                println!("  per task: pack Q {:.1} us, QK {:.1}, softmax {:.1}, PV {:.1}, scale {:.1}", a[2] as f64 / 1e3 / a[1] as f64, a[3] as f64 / 1e3 / a[1] as f64, a[4] as f64 / 1e3 / a[1] as f64, a[5] as f64 / 1e3 / a[1] as f64, a[6] as f64 / 1e3 / a[1] as f64);
            }
            if l[5] + l[7] > 0 {
                println!("  lockstep member steps: SME issuers {:.2} us x {}, NEON-only {:.2} us x {}", l[4] as f64 / 1e3 / l[5].max(1) as f64, l[5], l[6] as f64 / 1e3 / l[7].max(1) as f64, l[7]);
            }
            if l[2] > 0 {
                println!("LSTMs: proj {:.2} ms, recurrence {:.2} ms, {:.2} us/step (both directions), member clusters (nibbles) {:#x}", l[0] as f64 / 1e6, l[1] as f64 / 1e6, l[1] as f64 / 1e3 / l[2] as f64, l[3]);
            }
        }
        return;
    }
    let t0 = Instant::now();
    let mut times = Vec::new();
    while t0.elapsed().as_secs_f64() < secs {
        let t = Instant::now();
        cpu.forward_batch(&items).unwrap();
        times.push(t.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{} iters, median {:.2} ms, min {:.2} ms", times.len(), times[times.len() / 2], times[0]);
}
