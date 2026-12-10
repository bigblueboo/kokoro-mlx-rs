//! Does the CPU text side hide behind GPU vocoding? Whole 256-chunk corpus, end to end
//! (text side + F0N + decoder, audio copied to host), three ways:
//!   seq-mlx   : TextSide::forward (GPU) then acoustic, one chunk at a time (today's pipeline)
//!   seq-cpu   : CpuTextSide::forward then acoustic, same thread (no overlap)
//!   pipe-cpu  : a worker thread runs CpuTextSide ahead (packed batches of B, bounded queue);
//!               the MLX thread only does to_output() + acoustic
//! Also reports acoustic-only time (text side precomputed) as the floor.
//! `heavy cargo run --release -p kokoro-mlx --example overlap_text_side -- [B] [limit]`

use kokoro_mlx::decoder::Noise;
use kokoro_mlx::model::{Kokoro, ModelConfig};
use kokoro_mlx::text_cpu::{CpuJob, CpuTextSide};
use kokoro_mlx::weights::{fixtures_dir, load_voice, Weights};
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::Array;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let b: usize = args.first().map(|s| s.parse().unwrap()).unwrap_or(4);
    let limit: usize = args.get(1).map(|s| s.parse().unwrap()).unwrap_or(usize::MAX);
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    let cfg = ModelConfig::load(&fixtures_dir().join("config.json")).unwrap();
    let k = Kokoro::from_weights(&w, cfg).unwrap();
    let cpu = std::sync::Arc::new(CpuTextSide::new(&w).unwrap());
    let voice = load_voice(fixtures_dir().join("voices/af_heart.safetensors")).unwrap();
    let text = std::fs::read_to_string(fixtures_dir().join("../bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl")).unwrap();
    let mut chunks: Vec<(Vec<i32>, Array, Vec<f32>, Vec<i32>)> = Vec::new();
    for line in text.lines() {
        let v: serde_json::Value = serde_json::from_str(line).unwrap();
        for c in v["chunks"].as_array().unwrap() {
            let ps = c["phonemes"].as_str().unwrap();
            let mut ids = vec![0];
            ids.extend(kokoro_frontend::tokens(ps));
            ids.push(0);
            let r = voice.index(ps.chars().count() as i32 - 1);
            r.eval().unwrap();
            let rv = r.as_slice::<f32>().to_vec();
            let want = c["pred_dur"].as_array().unwrap().iter().map(|x| x.as_i64().unwrap() as i32).collect();
            chunks.push((ids, r, rv, want));
        }
    }
    chunks.truncate(limit);
    let n = chunks.len();
    let acoustic = |ts: &kokoro_mlx::duration::TextSideOutput, r: &Array| {
        let a = k.acoustic(ts, r, &Noise::Seeded(0)).unwrap();
        a.as_slice::<f32>().len()
    };
    // Warm-up (kernel compilation etc.).
    for c in chunks.iter().take(3) {
        let ts = k.text().forward(&c.0, &c.1, 1.0).unwrap();
        acoustic(&ts, &c.1);
    }

    let reps: usize = std::env::var("REPS").ok().map(|s| s.parse().unwrap()).unwrap_or(2);
    for rep in 0..reps {
        // Acoustic only (text side precomputed on CPU, outside the timer).
        let pre: Vec<_> = chunks.iter().map(|c| cpu.forward(&c.0, &c.2, 1.0).unwrap().to_output()).collect();
        for p in &pre {
            mlx_rs::transforms::eval([&p.en, &p.asr]).unwrap();
        }
        let t = Instant::now();
        for (c, p) in chunks.iter().zip(&pre) {
            acoustic(p, &c.1);
        }
        let floor = t.elapsed().as_secs_f64();
        drop(pre);

        let t = Instant::now();
        let mut ok = 0;
        for c in &chunks {
            let ts = k.text().forward(&c.0, &c.1, 1.0).unwrap();
            ok += (ts.pred_dur == c.3) as usize;
            acoustic(&ts, &c.1);
        }
        let seq_mlx = t.elapsed().as_secs_f64();

        let t = Instant::now();
        for c in &chunks {
            let ts = cpu.forward(&c.0, &c.2, 1.0).unwrap().to_output();
            acoustic(&ts, &c.1);
        }
        let seq_cpu = t.elapsed().as_secs_f64();

        // Pipelined: CpuTextSide::spawn_pipeline runs ahead on a worker thread.
        let jobs: Vec<CpuJob> = chunks.iter().map(|c| CpuJob { ids: c.0.clone(), ref_s: c.2.clone(), speed: 1.0 }).collect();
        let t = Instant::now();
        let mut first = 0.0;
        let mut ok_pipe = 0;
        let rx = cpu.clone().spawn_pipeline(jobs, b, 2);
        for (i, o) in rx.into_iter().enumerate() {
            let ts = o.unwrap().to_output();
            ok_pipe += (ts.pred_dur == chunks[i].3) as usize;
            acoustic(&ts, &chunks[i].1);
            if i == 0 {
                first = t.elapsed().as_secs_f64();
            }
        }
        let pipe = t.elapsed().as_secs_f64();
        println!(
            "rep {rep} ({n} chunks): acoustic-only {floor:.2} s | seq-mlx {seq_mlx:.2} s (dur exact {ok}/{n}) | seq-cpu {seq_cpu:.2} s | pipe-cpu B={b} {pipe:.2} s (first chunk done at {:.0} ms, dur exact {ok_pipe}/{n})",
            first * 1e3
        );
    }
}
