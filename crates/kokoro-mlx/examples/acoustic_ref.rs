//! Cross-build accuracy check for the acoustic side (round 4): run the library default
//! (`F0NPredictor::new` + `Decoder::new`, GPU LSTM, `Noise::Seeded(0)`) on every fixture and
//! either save the audio and F0 (`--save <file.safetensors>`) or compare against a saved file
//! (`--compare <file.safetensors>`): audio rel L2 and max |F0 difference| per fixture.
//!
//! `bench_acoustic` only compares configurations inside one binary; this compares a modified
//! build against the outputs of an earlier one.
//!
//! Run: `heavy target/release/examples/acoustic_ref --save bench/out/r4_ref.safetensors`

use anyhow::{bail, Context, Result};
use kokoro_mlx::decoder::{Decoder, Noise};
use kokoro_mlx::f0n::F0NPredictor;
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::Array;
use std::collections::HashMap;

fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
    let (mut num, mut den) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        num += ((*x - *y) as f64).powi(2);
        den += (*y as f64).powi(2);
    }
    (num / den).sqrt()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let f0n = F0NPredictor::new(&w)?;
    let mut dec = Decoder::new(&w)?;
    if args.iter().any(|a| a == "--f16") {
        dec.set_fast_dtype(mlx_rs::Dtype::Float16)?;
    }
    let dir = fixtures_dir().join("acoustic_side");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false)).collect();
    paths.sort();
    let mut out: HashMap<String, Array> = HashMap::new();
    for p in &paths {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let fx: HashMap<String, Array> = Array::load_safetensors(p)?;
        let (f0, n) = f0n.forward(&fx["en"], &fx["s_pred"])?;
        let audio = dec.forward(&fx["asr"], &f0, &n, &fx["s_dec"], &Noise::Seeded(0))?;
        audio.eval()?;
        f0.eval()?;
        out.insert(format!("{name}.audio"), audio);
        out.insert(format!("{name}.f0"), f0);
    }
    if let Some(path) = arg("--save") {
        Array::save_safetensors(&out, None, &path)?;
        println!("saved {} arrays to {path}", out.len());
        return Ok(());
    }
    let Some(path) = arg("--compare") else { bail!("need --save <file> or --compare <file>") };
    let want: HashMap<String, Array> = Array::load_safetensors(&path)?;
    let mut worst = 0f64;
    for p in &paths {
        let name = p.file_stem().unwrap().to_string_lossy().to_string();
        let (ga, wa) = (&out[&format!("{name}.audio")], want.get(&format!("{name}.audio")).context("missing audio")?);
        let (gf, wf) = (&out[&format!("{name}.f0")], want.get(&format!("{name}.f0")).context("missing f0")?);
        anyhow::ensure!(ga.shape() == wa.shape(), "{name}: audio shape {:?} vs {:?}", ga.shape(), wa.shape());
        let r = rel_l2(ga.as_slice::<f32>(), wa.as_slice::<f32>());
        let df = gf.as_slice::<f32>().iter().zip(wf.as_slice::<f32>()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        worst = worst.max(r);
        println!("{name:16} audio rel L2 {r:.3e}   max |dF0| {df:.3e}");
    }
    println!("worst audio rel L2 {worst:.3e} ({})", if worst <= 1e-4 { "within 1e-4" } else { "ABOVE 1e-4" });
    Ok(())
}
