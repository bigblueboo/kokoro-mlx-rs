//! Durations from our two text sides for the chunks upstream processed (equivalence evidence,
//! bench/EQUIVALENCE.md). Reads an `oracle/duration_probe.py` output file (`*_up.jsonl`: per case
//! a voice, speeds and the chunks' phonemes as upstream chunked them) and writes, per chunk:
//! the pre-division sums `u` from the CPU and the MLX text side (each at speed 1), and for every
//! speed both sides' pre-rounding durations and rounded `pred_dur`.
//!
//! `heavy cargo run --release -p kokoro-mlx --example duration_probe -- IN_up.jsonl OUT_rust.jsonl`
//! (fixtures from `KOKORO_FIXTURES`, default `fixtures/`; MLX cache capped at 256 MB).

use anyhow::{Context, Result};
use kokoro_mlx::model::{Input, Kokoro, ModelConfig};
use kokoro_mlx::weights::{fixtures_dir, load_voice, Weights};
use mlx_rs::ops::indexing::IndexOp;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::Write;

fn strs(v: &[f32]) -> Vec<String> {
    v.iter().map(|x| format!("{x:?}")).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(args.len() == 2, "usage: duration_probe IN_up.jsonl OUT.jsonl");
    mlx_rs::memory::set_cache_limit(256 << 20)?;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let cfg = ModelConfig::load(&fixtures_dir().join("config.json"))?;
    let k = Kokoro::from_weights(&w, cfg)?;
    let cpu = k.cpu_text.clone();
    let mut voices = HashMap::new();
    let text = std::fs::read_to_string(&args[0]).with_context(|| args[0].clone())?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[1])?);
    let (mut n_chunks, mut n_speeds) = (0usize, 0usize);
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        let case: Value = serde_json::from_str(line)?;
        let vname = case["voice"].as_str().context("voice")?.to_string();
        if !voices.contains_key(&vname) {
            voices.insert(vname.clone(), load_voice(fixtures_dir().join(format!("voices/{vname}.safetensors")))?);
        }
        let pack = &voices[&vname];
        let speeds: Vec<f32> = case["speeds"].as_array().context("speeds")?.iter().map(|s| s.as_f64().unwrap() as f32).collect();
        let mut chunks = vec![];
        for c in case["chunks"].as_array().context("chunks")? {
            let ps = c["phonemes"].as_str().context("phonemes")?;
            let u = k.prepare(Input::Phonemes(ps))?;
            let r = pack.index(u.style_row as i32);
            r.eval()?;
            let rv: Vec<f32> = r.as_slice::<f32>().to_vec();
            let u_cpu = cpu.forward(&u.ids, &rv, 1.0)?.duration;
            let u_mlx = k.text().forward_debug(&u.ids, &r, 1.0, None)?.duration;
            let mut per = vec![];
            for &sp in &speeds {
                let c_out = cpu.forward(&u.ids, &rv, sp)?;
                let m_out = k.text().forward_debug(&u.ids, &r, sp, None)?;
                per.push(json!({
                    "speed": format!("{sp:?}"),
                    "cpu_dur": strs(&c_out.duration), "cpu_pred": c_out.pred_dur,
                    "mlx_dur": strs(&m_out.duration), "mlx_pred": m_out.pred_dur,
                }));
                n_speeds += 1;
            }
            chunks.push(json!({"phonemes": ps, "u_cpu": strs(&u_cpu), "u_mlx": strs(&u_mlx), "speeds": per}));
            n_chunks += 1;
        }
        writeln!(out, "{}", json!({"id": case["id"], "voice": vname, "chunks": chunks}))?;
    }
    eprintln!("duration_probe: {n_chunks} chunks, {n_speeds} chunk-speeds -> {}", args[1]);
    Ok(())
}
