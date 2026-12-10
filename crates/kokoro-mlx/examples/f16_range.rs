//! f16 range instrumentation for the generator's fast-path convolutions (review 1.11).
//!
//! Runs the decoder over the acoustic fixtures (plus style-scaled stress variants) with
//! `fftconv::range_probe` on, once with f32 frequency-domain operands (the true magnitudes, which
//! f16 would have to hold) and once with f16 (what actually happens: non-finite counts). Reports
//! per conv shape and operand: max |v|, headroom against f16's 65504, non-finite values and the
//! fractions that are subnormal / flush to zero in f16.
//!
//! Run: `heavy cargo run --release -p kokoro-mlx --example f16_range`

use kokoro_mlx::decoder::{Decoder, Noise};
use kokoro_mlx::fftconv::range_probe::{self, Record, F16_MAX};
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::{Array, Dtype};
use std::collections::BTreeMap;

#[derive(Default)]
struct Agg {
    max_abs: f32,
    elems: u64,
    nonfinite: u64,
    subnormal: u64,
    underflow: u64,
    nonzero: u64,
}

fn main() -> anyhow::Result<()> {
    mlx_rs::memory::set_cache_limit(1 << 30)?;
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors"))?;
    let dir = fixtures_dir().join("acoustic_side");
    let mut cases: Vec<_> = std::fs::read_dir(&dir)?.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "safetensors")).collect();
    cases.sort();
    for dtype in [Dtype::Float32, Dtype::Float16] {
        let mut dec = Decoder::new_reference(&w)?;
        dec.set_fast_dtype(dtype)?;
        // (conv, operand) -> aggregate; also per input variant the overall max
        let mut agg: BTreeMap<(String, &'static str, &'static str), Agg> = BTreeMap::new();
        println!("\n=== frequency-domain operands in {dtype:?} ===");
        for path in &cases {
            let case = path.file_stem().unwrap().to_string_lossy().to_string();
            let fx: std::collections::HashMap<String, Array> = Array::load_safetensors(path)?;
            let noise = Noise::Provided { rand_ini: fx["rand_ini"].clone(), sine_noise: fx["sine_noise"].clone(), uv_noise: fx["uv_noise"].clone() };
            // style scaled by 1, 2 and 4 (an out-of-distribution stress: real styles are
            // fixture-sized); the long cases cover the long-signal spectra
            for scale in [1.0f32, 2.0, 4.0] {
                let s = fx["s_dec"].multiply(Array::from_f32(scale))?;
                range_probe::start();
                let audio = dec.forward(&fx["asr"], &fx["F0_pred"], &fx["N_pred"], &s, &noise)?;
                audio.eval()?;
                let recs = range_probe::stop();
                let fin = audio.is_finite()?.all(None)?.item_exact::<bool>();
                let worst = recs.iter().map(|r| r.max_abs).fold(0.0f32, f32::max);
                let nf: u64 = recs.iter().map(|r| r.nonfinite).sum();
                println!("{case:16} style x{scale}: {} records, max |v| {worst:9.1} (headroom {:6.1}x), non-finite {nf}, audio finite {fin}", recs.len(), F16_MAX / worst);
                for r in recs {
                    add(agg.entry((r.conv.clone(), r.what, "x1,2,4")).or_default(), &r);
                    if scale == 1.0 {
                        add(agg.entry((r.conv.clone(), r.what, "x1")).or_default(), &r);
                    }
                }
            }
        }
        println!("\n{:24} {:9} {:7} {:>10} {:>9} {:>10} {:>11} {:>11}", "conv", "operand", "style", "max |v|", "headroom", "nonfinite", "subnormal%", "flush-to-0%");
        for ((conv, what, tag), a) in &agg {
            let pct = |n: u64| 100.0 * n as f64 / a.nonzero.max(1) as f64;
            println!("{conv:24} {what:9} {tag:7} {:10.2} {:8.1}x {:10} {:11.4} {:11.5}", a.max_abs, F16_MAX / a.max_abs, a.nonfinite, pct(a.subnormal), pct(a.underflow));
        }
    }
    Ok(())
}

fn add(a: &mut Agg, r: &Record) {
    a.max_abs = a.max_abs.max(r.max_abs);
    a.elems += r.elems;
    a.nonfinite += r.nonfinite;
    a.subnormal += r.subnormal;
    a.underflow += r.underflow;
    a.nonzero += r.nonzero;
}
