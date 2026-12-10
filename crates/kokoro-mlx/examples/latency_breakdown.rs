//! Aligned per-request breakdown of short-sentence latency (review 3.7), the same path as
//! `kokoro bench --mode latency` (`Kokoro::synthesize_cpu`, batch 1, calling thread), split into
//!
//!   G2P | CPU text side (ALBERT, durations, text encoder) | CPU F0/N LSTM (+ asr expansion)
//!       | acoustic graph build (lazy MLX ops) | encode + commit (async_eval returns)
//!       | wait for the GPU | host copy
//!
//! Run: `heavy cargo run --release -p kokoro-mlx --example latency_breakdown -- [--reps 5]
//!       [--corpus bench/corpus_short.txt] [--precision f16]`
//! MLX limits as in the CLI (cache 1 GB, memory 3 GB).

use anyhow::{Context, Result};
use kokoro_frontend::{Frontend, FrontendConfig};
use kokoro_mlx::decoder::Noise;
use kokoro_mlx::model::{find_model_dir, HostTextOut, Input, Kokoro, Precision};
use mlx_rs::Array;
use std::time::Instant;

#[derive(Default, Clone)]
struct T {
    g2p: f64,
    text: f64,
    lstm: f64,
    build: f64,
    encode: f64,
    wait: f64,
    copy: f64,
    total: f64,
    frames: usize,
}

fn med(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let reps: usize = arg("--reps").map(|s| s.parse().unwrap()).unwrap_or(5);
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let corpus = arg("--corpus").map(std::path::PathBuf::from).unwrap_or_else(|| root.join("bench/corpus_short.txt"));
    let precision: Precision = arg("--precision").unwrap_or_else(|| "f32".into()).parse()?;
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    mlx_rs::memory::set_memory_limit(3072 << 20)?;
    let lines: Vec<String> = std::fs::read_to_string(&corpus)?.lines().filter(|l| !l.trim().is_empty()).map(String::from).collect();
    let fe = Frontend::new(&FrontendConfig::new(root.join("fixtures/frontend")))?;
    let model = Kokoro::load_with(find_model_dir()?, precision)?;
    let voice = model.voice("af_heart")?;
    let acoustic = model.shared_acoustic();
    let _ = acoustic; // the breakdown below re-implements `acoustic_host` with timers

    let run_line = |line: &str, k: &mut u64| -> Result<T> {
        let mut t = T::default();
        let t0 = Instant::now();
        let chunks = fe.phonemize(line)?;
        t.g2p = t0.elapsed().as_secs_f64();
        for c in chunks {
            let u = model.prepare(Input::Phonemes(&c.phonemes))?;
            let job = model.cpu_job(&u, &voice, 1.0)?;
            let a = Instant::now();
            let out = model.cpu_text.forward(&job.ids, &job.ref_s, 1.0)?;
            let b = Instant::now();
            let host: HostTextOut = HostTextOut::with_f0n_lstm(&model.cpu_text, vec![out]).pop().context("text out")?;
            let c1 = Instant::now();
            let f = host.frames as i32;
            let asr = Array::from_slice(&host.asr, &[1, 512, f]);
            let s_dec = Array::from_slice(&job.ref_s[..128], &[1, 128]);
            let s_pred = Array::from_slice(&job.ref_s[128..], &[1, 128]);
            let sh = Array::from_slice(host.shared.as_ref().context("shared")?, &[1, f, 512]);
            let (f0, n) = model.shared_acoustic().f0n_shared(&sh, &s_pred)?;
            let audio = model.shared_acoustic().decode(&asr, &f0, &n, &s_dec, &Noise::Seeded(*k))?;
            let d = Instant::now();
            mlx_rs::transforms::async_eval([&audio])?;
            let e = Instant::now();
            audio.eval()?;
            let g = Instant::now();
            let v = audio.as_slice::<f32>().to_vec();
            let h = Instant::now();
            assert_eq!(v.len(), 600 * host.frames);
            *k += 1;
            t.text += (b - a).as_secs_f64();
            t.lstm += (c1 - b).as_secs_f64();
            t.build += (d - c1).as_secs_f64();
            t.encode += (e - d).as_secs_f64();
            t.wait += (g - e).as_secs_f64();
            t.copy += (h - g).as_secs_f64();
            t.frames += host.frames;
        }
        t.total = t0.elapsed().as_secs_f64();
        Ok(t)
    };
    let mut k = 0u64;
    for l in &lines {
        run_line(l, &mut k)?; // warm-up
    }
    let mut per: Vec<Vec<T>> = vec![vec![]; lines.len()];
    for _ in 0..reps {
        for (i, l) in lines.iter().enumerate() {
            per[i].push(run_line(l, &mut k)?);
        }
    }
    println!("{:>4} {:>6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}   (ms, median of {reps})", "line", "frames", "g2p", "text", "lstm", "build", "encode", "wait", "copy", "total");
    let mut cols: Vec<Vec<f64>> = vec![vec![]; 8];
    for (i, v) in per.iter().enumerate() {
        let m = |f: fn(&T) -> f64| med(&mut v.iter().map(f).collect::<Vec<_>>()) * 1e3;
        let r = [m(|t| t.g2p), m(|t| t.text), m(|t| t.lstm), m(|t| t.build), m(|t| t.encode), m(|t| t.wait), m(|t| t.copy), m(|t| t.total)];
        println!("{:>4} {:>6} {}", i, v[0].frames, r.iter().map(|x| format!("{x:7.2} ")).collect::<String>());
        for (j, x) in r.iter().enumerate() {
            cols[j].push(*x);
        }
    }
    let names = ["g2p", "text", "lstm", "build", "encode", "wait", "copy", "total"];
    println!("median over lines:");
    for (n, c) in names.iter().zip(cols.iter_mut()) {
        println!("  {n:7} {:7.2} ms", med(c));
    }
    let mut all: Vec<f64> = per.iter().flatten().map(|t| t.total * 1e3).collect();
    all.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("total over all runs: median {:.2} ms, p95 {:.2} ms", all[all.len() / 2], all[(all.len() as f64 * 0.95) as usize]);
    Ok(())
}
