//! End to end vs upstream: identical phonemes, the voice loaded natively from the HF snapshot's
//! `voices/<name>.pt`, the model from `kokoro-v1_0.pth`, and upstream's exact random draws
//! (`Noise::Provided`). Fixtures: `fixtures/e2e/*.safetensors` from `oracle/dump_e2e.py`
//! (upstream `KPipeline(lang_code='a')` + `KModel`, CPU f32, one thread).
//!
//! Checked per chunk:
//!   * token ids and the voice row (`pack[len(ps) - 1]`) equal upstream's, bit for bit;
//!   * `pred_dur` equal upstream's exactly (hence identical sample counts);
//!   * the waveform: SNR, max |Δ|, relative L2 against upstream's audio.
//!
//! Waveform thresholds. The vocoder's harmonic source integrates F0 into a phase over the whole
//! utterance, so any ~1e-6 relative difference in the predicted F0 (float summation order in
//! LSTMs / convolutions on GPU vs PyTorch CPU) becomes a slowly growing phase offset of the
//! harmonics. The acoustic-side work measured this: feeding upstream's own F0 the decoder is
//! near bit-exact, feeding our predicted F0 gives 31–43 dB, and perturbing upstream's F0 by 1e-7
//! moves upstream against itself by the same amount. So the bar here is not bit-exactness but
//! (a) exact durations and (b) an SNR far above the seed-to-seed noise floor of upstream itself
//! (19.5 dB median, 18.7 dB min; bench/BASELINE.md). `MIN_SNR_DB` is set from the measured
//! numbers with headroom (see bench/EQUIVALENCE.md for the table).
//!
//! Both text-side paths are checked with the same thresholds: `Kokoro::synthesize` (MLX text side,
//! the reference) and `Kokoro::synthesize_cpu` (CPU text side + host-input acoustic side, the path
//! the CLI's scheduler runs).
//!
//! Run: `heavy cargo test --release -p kokoro-mlx --test e2e -- --nocapture --test-threads 1`
//! (`KOKORO_E2E_JSON=path` also writes the per-case table as JSON.)

use kokoro_mlx::decoder::Noise;
use kokoro_mlx::model::{find_model_dir, Input, Kokoro};
use kokoro_mlx::weights::fixtures_dir;
use mlx_rs::Array;
use std::time::Instant;

/// Minimum per-chunk SNR (dB) of our waveform against upstream's with identical noise.
const MIN_SNR_DB: f64 = 25.0;
/// Minimum SNR summed over all chunks (energy-weighted).
const MIN_TOTAL_SNR_DB: f64 = 30.0;

fn host_f32(a: &Array) -> Vec<f32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().to_vec()
}

#[test]
fn e2e_provided_noise_matches_upstream() {
    let dir = fixtures_dir().join("e2e");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e} (run oracle/dump_e2e.py)", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    paths.sort();
    assert!(paths.len() >= 12, "expected >= 12 e2e fixtures in {}", dir.display());

    mlx_rs::memory::set_cache_limit(1 << 30).unwrap(); // shapes vary per case; keep the cache small
    let t = Instant::now();
    let model = Kokoro::load(find_model_dir().unwrap()).unwrap();
    println!("model loaded natively in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);

    println!(
        "{:<26} {:>10} {:>5} {:>5} {:>6} {:>7} | {:>8} {:>10} {:>10} {:>6}",
        "case", "voice", "speed", "ps", "frames", "audio_s", "SNR dB", "max|Δ|", "rel L2", "ms"
    );
    let mut rows = vec![];
    let mut failures = vec![];
    let mut totals = vec![];
    for path in ["mlx", "cpu"] {
        println!("-- text side: {path}");
        let (mut num_all, mut den_all) = (0f64, 0f64);
        for p in &paths {
            let name = p.file_stem().unwrap().to_string_lossy().into_owned();
            let (fx, meta) = Array::load_safetensors_with_metadata(p).unwrap();
            let ps = meta["phonemes"].clone();
            let voice_name = meta["voice"].clone();
            let speed = fx["speed"].as_slice::<f32>()[0];
            let voice = model.voice(&voice_name).unwrap();

            // inputs exactly as upstream built them
            let u = model.prepare(Input::Phonemes(&ps)).unwrap();
            assert_eq!(u.ids, fx["input_ids"].as_slice::<i32>(), "{name}: input ids");
            let ref_s = voice.style(u.style_row).unwrap();
            assert_eq!(host_f32(&ref_s), host_f32(&fx["ref_s"]), "{name}: voice row pack[len(ps)-1]");

            let noise = Noise::Provided {
                rand_ini: fx["rand_ini"].clone(),
                sine_noise: fx["sine_noise"].clone(),
                uv_noise: fx["uv_noise"].clone(),
            };
            let t = Instant::now();
            let syn = match path {
                "mlx" => model.synthesize(Input::Phonemes(&ps), &voice, speed, &noise).unwrap(),
                _ => model.synthesize_cpu(Input::Phonemes(&ps), &voice, speed, &noise).unwrap(),
            };
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let want_dur = fx["pred_dur"].as_slice::<i32>().to_vec();
            let want = host_f32(&fx["audio"]);
            if syn.pred_dur != want_dur {
                failures.push(format!("{path} {name}: pred_dur differs"));
                println!("{name}: pred_dur differs\n  got  {:?}\n  want {:?}", syn.pred_dur, want_dur);
                continue;
            }
            assert_eq!(syn.audio.len(), want.len(), "{name}: sample count");
            let (mut num, mut den, mut mx) = (0f64, 0f64, 0f64);
            for (a, b) in syn.audio.iter().zip(&want) {
                let d = *a as f64 - *b as f64;
                num += d * d;
                den += (*b as f64).powi(2);
                mx = mx.max(d.abs());
            }
            num_all += num;
            den_all += den;
            let snr = 10.0 * (den / num.max(1e-30)).log10();
            let rel = (num / den).sqrt();
            let frames: i32 = want_dur.iter().sum();
            println!(
                "{name:<26} {voice_name:>10} {speed:>5.2} {:>5} {frames:>6} {:>7.2} | {snr:>8.2} {mx:>10.3e} {rel:>10.3e} {ms:>6.0}",
                ps.chars().count(),
                want.len() as f64 / 24000.0
            );
            if snr < MIN_SNR_DB {
                failures.push(format!("{path} {name}: SNR {snr:.2} dB < {MIN_SNR_DB}"));
            }
            rows.push(serde_json::json!({
                "text_side": path, "case": name, "voice": voice_name, "speed": speed, "phonemes": ps.chars().count(),
                "frames": frames, "samples": want.len(), "pred_dur_equal": true,
                "snr_db": snr, "max_abs": mx, "rel_l2": rel,
            }));
        }
        let total_snr = 10.0 * (den_all / num_all.max(1e-30)).log10();
        println!("{path}: all chunks: SNR {total_snr:.2} dB (thresholds: per chunk >= {MIN_SNR_DB} dB, overall >= {MIN_TOTAL_SNR_DB} dB)");
        if total_snr < MIN_TOTAL_SNR_DB {
            failures.push(format!("{path}: overall SNR {total_snr:.2} dB < {MIN_TOTAL_SNR_DB}"));
        }
        totals.push(serde_json::json!({"text_side": path, "overall_snr_db": total_snr}));
    }
    if let Some(p) = std::env::var_os("KOKORO_E2E_JSON") {
        let v = serde_json::json!({"cases": rows, "overall_snr_db": totals,
            "min_snr_db": MIN_SNR_DB, "min_total_snr_db": MIN_TOTAL_SNR_DB});
        std::fs::write(p, serde_json::to_string_pretty(&v).unwrap()).unwrap();
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
