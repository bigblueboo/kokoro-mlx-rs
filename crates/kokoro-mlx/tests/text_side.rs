//! Stage-by-stage equivalence of the Rust/MLX text side against upstream PyTorch fixtures
//! written by `oracle/dump_text_side.py` (fixtures/text_side/*.safetensors).
//!
//! Run: `heavy cargo test --release -p kokoro-mlx --test text_side -- --nocapture --test-threads=1`

use kokoro_mlx::duration::{alignment_indices, TextSide};
use kokoro_mlx::weights::{fixtures_dir, Weights};
use mlx_rs::{ops, Array};
use std::collections::HashMap;
use std::time::Instant;

const TOL: f32 = 1e-4;

fn load_model() -> TextSide {
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    TextSide::new(&w).unwrap()
}

fn cases() -> Vec<(String, HashMap<String, Array>)> {
    let dir = fixtures_dir().join("text_side");
    let mut paths: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e} (run oracle/dump_text_side.py)", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    paths.sort();
    assert!(!paths.is_empty(), "no fixtures in {}", dir.display());
    paths
        .into_iter()
        .map(|p| (p.file_stem().unwrap().to_string_lossy().into_owned(), Array::load_safetensors(&p).unwrap()))
        .collect()
}

/// (relative L2 error, max abs error) of `got` vs `want`; shapes must match exactly.
fn rel_err(name: &str, got: &Array, want: &Array) -> (f32, f32) {
    assert_eq!(got.shape(), want.shape(), "{name}: shape mismatch");
    let diff = got.subtract(want).unwrap();
    let num = diff.square().unwrap().sum(false).unwrap().sqrt().unwrap();
    let den = want.square().unwrap().sum(false).unwrap().sqrt().unwrap();
    let max = diff.abs().unwrap().max(false).unwrap();
    (num.item_exact::<f32>() / den.item_exact::<f32>(), max.item_exact::<f32>())
}

fn t(a: &Array) -> Array {
    a.transpose_axes(&[0, 2, 1]).unwrap()
}

#[test]
fn text_side_matches_upstream() {
    let model = load_model();
    let mut failures = Vec::new();
    println!(
        "{:<22} {:>4} {:>5} | {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} | dur",
        "case", "T", "F", "bert_dur", "d_en", "d", "x", "logits", "duration", "t_en", "en", "asr"
    );
    for (name, f) in cases() {
        let ids = f["input_ids"].as_slice::<i32>().to_vec();
        let ref_s = &f["ref_s"];
        let speed = f["speed"].as_slice::<f32>()[0];
        let want_dur = f["pred_dur"].as_slice::<i32>().to_vec();
        // Align with the reference durations so en/asr are tested independently of rounding.
        let r = model.forward_debug(&ids, ref_s, speed, Some(&want_dur)).unwrap();

        let dur_ref = Array::from_slice(f["duration"].as_slice::<f32>(), &[ids.len() as i32]);
        let dur_got = Array::from_slice(&r.duration, &[ids.len() as i32]);
        let stages: Vec<(&str, Array, &Array)> = vec![
            ("bert_dur", r.bert_dur.clone(), &f["bert_dur"]),
            ("d_en", t(&r.d_en), &f["d_en"]),
            ("d", r.d.clone(), &f["d"]),
            ("x", r.x.clone(), &f["x"]),
            ("duration_logits", r.duration_logits.clone(), &f["duration_logits"]),
            ("duration", dur_got, &dur_ref),
            ("t_en", t(&r.t_en), &f["t_en"]),
            ("en", r.en.clone(), &f["en"]),
            ("asr", r.asr.clone(), &f["asr"]),
        ];
        let mut line = format!("{:<22} {:>4} {:>5} |", name, ids.len(), want_dur.iter().sum::<i32>());
        for (stage, got, want) in &stages {
            let (rel, max) = rel_err(stage, got, want);
            line.push_str(&format!(" {rel:>9.2e}"));
            if !(rel <= TOL) {
                failures.push(format!("{name}/{stage}: rel L2 {rel:.3e} (max abs {max:.3e}) > {TOL:e}"));
            }
        }
        let mismatched: Vec<_> = (0..ids.len()).filter(|&i| r.pred_dur[i] != want_dur[i]).collect();
        line.push_str(if mismatched.is_empty() { " | exact" } else { " | MISMATCH" });
        println!("{line}");
        if !mismatched.is_empty() {
            let detail: Vec<_> = mismatched
                .iter()
                .map(|&i| format!("tok {i}: got {} want {} (pre-round {})", r.pred_dur[i], want_dur[i], r.duration[i]))
                .collect();
            failures.push(format!("{name}/pred_dur: {}", detail.join("; ")));
        } else {
            // Public forward (own durations) must equal the debug path.
            let out = model.forward(&ids, ref_s, speed).unwrap();
            assert_eq!(out.pred_dur, want_dur);
            assert_eq!(rel_err("en", &out.en, &f["en"]).0, rel_err("en", &r.en, &f["en"]).0);
        }
    }
    assert!(failures.is_empty(), "stage mismatches:\n{}", failures.join("\n"));
}

/// Rough per-stage wall time on the ~200-token fixture (each stage forced with eval).
#[test]
fn text_side_stage_timing() {
    let model = load_model();
    let (name, f) = cases().into_iter().find(|(n, _)| n.starts_with("len200")).expect("len200 fixture");
    let ids = f["input_ids"].as_slice::<i32>().to_vec();
    let n = ids.len() as i32;
    let ref_s = &f["ref_s"];
    let s = mlx_rs::ops::indexing::IndexOp::index(ref_s, (.., 128..));
    let ids_a = Array::from_slice(&ids, &[1, n]);

    for iter in 0..4 {
        let mut times = Vec::new();
        let t0 = Instant::now();
        let tick = |label: &'static str, a: &Array, times: &mut Vec<(&str, f64)>, since: &mut Instant| {
            a.eval().unwrap();
            times.push((label, since.elapsed().as_secs_f64() * 1e3));
            *since = Instant::now();
        };
        let mut since = Instant::now();
        let bert = model.albert.forward(&ids_a, None).unwrap();
        tick("albert", &bert, &mut times, &mut since);
        let d_en = model.bert_encoder.forward(&bert).unwrap();
        let d = model.dur_encoder.forward(&d_en, &s, None, None).unwrap();
        tick("bert_encoder+dur_encoder", &d, &mut times, &mut since);
        let x = model.dur_lstm.forward(&d, None).unwrap();
        let logits = model.duration_proj.forward(&x).unwrap();
        let dur = ops::sigmoid(&logits).unwrap().sum_axis(-1, false).unwrap();
        tick("dur_lstm+proj", &dur, &mut times, &mut since);
        let t_en = model.text_encoder.forward(&ids_a, None, None).unwrap();
        tick("text_encoder", &t_en, &mut times, &mut since);
        let pd: Vec<i32> = dur.as_slice::<f32>().iter().map(|v| (v.round_ties_even() as i32).max(1)).collect();
        let idx = Array::from_slice(&alignment_indices(&pd), &[pd.iter().sum()]);
        let en = d.take_axis(&idx, 1).unwrap();
        let asr = t_en.take_axis(&idx, 1).unwrap();
        mlx_rs::transforms::eval([&en, &asr]).unwrap();
        times.push(("alignment", since.elapsed().as_secs_f64() * 1e3));
        let total = t0.elapsed().as_secs_f64() * 1e3;
        let full_t = Instant::now();
        let out = model.forward(&ids, ref_s, 1.0).unwrap();
        mlx_rs::transforms::eval([&out.en, &out.asr]).unwrap();
        let full = full_t.elapsed().as_secs_f64() * 1e3;
        let parts: Vec<_> = times.iter().map(|(l, ms)| format!("{l} {ms:.1}ms")).collect();
        println!("{name} T={n} iter {iter}: {} | staged total {total:.1}ms | forward() {full:.1}ms", parts.join(", "));
    }
}

// ---------------------------------------------------------------------------------------------
// CPU text side (`text_cpu`, Accelerate + Rust, no MLX in the forward pass).

use kokoro_mlx::text_cpu::{CpuItem, CpuTextOut, CpuTextSide};

fn load_cpu() -> CpuTextSide {
    let w = Weights::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    CpuTextSide::new(&w).unwrap()
}

fn arr(v: &[f32], shape: &[i32]) -> Array {
    Array::from_slice(v, shape)
}

/// Every stage of the CPU path vs the upstream fixtures (same TOL as the MLX path).
#[test]
fn cpu_text_side_matches_upstream() {
    let cpu = load_cpu();
    let mut failures = Vec::new();
    let mut worst: HashMap<&str, f32> = HashMap::new();
    for (name, f) in cases() {
        let ids = f["input_ids"].as_slice::<i32>().to_vec();
        let ref_s = f["ref_s"].as_slice::<f32>().to_vec();
        let speed = f["speed"].as_slice::<f32>()[0];
        let want_dur = f["pred_dur"].as_slice::<i32>().to_vec();
        let n = ids.len() as i32;
        let r = cpu.forward_batch_debug(&[CpuItem { ids: &ids, ref_s: &ref_s, speed }]).unwrap().pop().unwrap();
        let dbg = r.debug.as_ref().unwrap();
        let out = r.to_output_with(&want_dur);
        let stages: Vec<(&str, Array, &Array)> = vec![
            ("bert_dur", arr(&dbg.bert_dur, &[1, n, 768]), &f["bert_dur"]),
            ("d_en", t(&arr(&dbg.d_en, &[1, n, 512])), &f["d_en"]),
            ("d", arr(&r.d, &[1, n, 640]), &f["d"]),
            ("x", arr(&dbg.x, &[1, n, 512]), &f["x"]),
            ("duration_logits", arr(&dbg.duration_logits, &[1, n, 50]), &f["duration_logits"]),
            ("duration", arr(&r.duration, &[n]), &f["duration"]),
            ("t_en", t(&arr(&r.t_en, &[1, n, 512])), &f["t_en"]),
            ("en", out.en.clone(), &f["en"]),
            ("asr", out.asr.clone(), &f["asr"]),
        ];
        let mut line = format!("{:<22} {:>4} |", name, n);
        for (stage, got, want) in &stages {
            let (rel, max) = rel_err(stage, got, want);
            line.push_str(&format!(" {stage} {rel:.2e}"));
            let w = worst.entry(stage).or_insert(0.0);
            *w = w.max(rel);
            if !(rel <= TOL) {
                failures.push(format!("{name}/{stage}: rel L2 {rel:.3e} (max abs {max:.3e}) > {TOL:e}"));
            }
        }
        let mism: Vec<_> = (0..ids.len()).filter(|&i| r.pred_dur[i] != want_dur[i]).collect();
        line.push_str(if mism.is_empty() { " | dur exact" } else { " | dur MISMATCH" });
        println!("{line}");
        for i in mism {
            failures.push(format!("{name}/pred_dur tok {i}: got {} want {} (pre-round {})", r.pred_dur[i], want_dur[i], r.duration[i]));
        }
    }
    let mut w: Vec<_> = worst.into_iter().collect();
    w.sort_by(|a, b| a.0.cmp(b.0));
    println!("worst rel L2 per stage: {w:?}");
    assert!(failures.is_empty(), "CPU path mismatches:\n{}", failures.join("\n"));
}

fn host_rel(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num / den.max(1e-30)).sqrt() as f32
}

/// All ten fixtures (7 ... 512 tokens, five voices, three speeds) in one packed batch, in a
/// shuffled order, equal to running each alone: durations exactly, `d` / `t_en` to 1e-5.
#[test]
fn cpu_batch_matches_single() {
    let cpu = load_cpu();
    let cs = cases();
    let data: Vec<(Vec<i32>, Vec<f32>, f32)> = cs
        .iter()
        .map(|(_, f)| (f["input_ids"].as_slice::<i32>().to_vec(), f["ref_s"].as_slice::<f32>().to_vec(), f["speed"].as_slice::<f32>()[0]))
        .collect();
    let order = [3usize, 9, 0, 6, 1, 8, 2, 5, 7, 4];
    let items: Vec<CpuItem> = order.iter().map(|&i| CpuItem { ids: &data[i].0, ref_s: &data[i].1, speed: data[i].2 }).collect();
    let lens: Vec<usize> = items.iter().map(|i| i.ids.len()).collect();
    assert!(lens.contains(&7) && lens.contains(&512), "{lens:?}");
    let batch = cpu.forward_batch(&items).unwrap();
    let mut worst = 0f32;
    for (k, &i) in order.iter().enumerate() {
        let single: CpuTextOut = cpu.forward(&data[i].0, &data[i].1, data[i].2).unwrap();
        let b = &batch[k];
        assert_eq!(b.pred_dur, single.pred_dur, "{}: durations differ batch vs single", cs[i].0);
        let e = host_rel(&b.d, &single.d).max(host_rel(&b.t_en, &single.t_en)).max(host_rel(&b.duration, &single.duration));
        println!("{:<22} T={:>3}: batch vs single rel {e:.2e}", cs[i].0, data[i].0.len());
        worst = worst.max(e);
    }
    println!("worst batch-vs-single rel L2: {worst:.2e}");
    assert!(worst <= 1e-5, "batch vs single {worst:e}");
}

/// MLX padded batch (`TextSide::forward_batch`) == `TextSide::forward` per utterance: all ten
/// fixtures (7 ... 512 tokens) in one batch, shuffled. Durations exact; en/asr to 2e-5.
///
/// Why 2e-5 and not 1e-5: padding + masking alone is bit-exact (see `mlx_batch_albert_drift`:
/// one row padded 302 -> 512 tokens with the key mask gives 0.0 difference), but MLX picks GEMM
/// kernels/tiling by shape, so a [B*T, 768] matmul rounds differently from a [T, 768] one
/// (ALBERT output 5e-6, the same size as single-vs-upstream). The LSTM chain amplifies this most
/// on len300 (1.2e-5). The CPU path (`cpu_batch_matches_single`) is bit-identical instead.
/// The s1.0 fixtures are also checked against upstream directly at TOL.
/// (One speed per batch in this API, so speeds are forced to 1.0 here.)
#[test]
fn mlx_batch_matches_single() {
    let model = load_model();
    let cs = cases();
    let order = [3usize, 9, 0, 6, 1, 8, 2, 5, 7, 4];
    let ids: Vec<Vec<i32>> = cs.iter().map(|(_, f)| f["input_ids"].as_slice::<i32>().to_vec()).collect();
    let items: Vec<(&[i32], &Array)> = order.iter().map(|&i| (&ids[i][..], &cs[i].1["ref_s"])).collect();
    let batch = model.forward_batch(&items, 1.0).unwrap();
    let mut worst = 0f32;
    for (k, &i) in order.iter().enumerate() {
        let single = model.forward(&ids[i], &cs[i].1["ref_s"], 1.0).unwrap();
        let b = &batch[k];
        assert_eq!(b.pred_dur, single.pred_dur, "{}: durations differ batch vs single", cs[i].0);
        let e = rel_err("en", &b.en, &single.en).0.max(rel_err("asr", &b.asr, &single.asr).0);
        let mut up = String::new();
        if cs[i].0.ends_with("s1.0") {
            let f = &cs[i].1;
            assert_eq!(b.pred_dur, f["pred_dur"].as_slice::<i32>().to_vec(), "{}: durations vs upstream", cs[i].0);
            let u = rel_err("en", &b.en, &f["en"]).0.max(rel_err("asr", &b.asr, &f["asr"]).0);
            assert!(u <= TOL, "{}: batch vs upstream {u:e}", cs[i].0);
            up = format!(", batch vs upstream {u:.2e}");
        }
        println!("{:<22} T={:>3}: MLX batch vs single rel {e:.2e}{up}", cs[i].0, ids[i].len());
        worst = worst.max(e);
    }
    println!("worst MLX batch-vs-single rel L2: {worst:.2e}");
    assert!(worst <= 2e-5, "MLX batch vs single {worst:e}");
}

/// Diagnostic: where does MLX batch-vs-single drift come from? (ALBERT only, len300 padded to 512.)
#[test]
#[ignore]
fn mlx_batch_albert_drift() {
    use mlx_rs::ops::indexing::IndexOp;
    let model = load_model();
    let cs = cases();
    let a = cs.iter().find(|c| c.0.starts_with("len300")).unwrap();
    let b = cs.iter().find(|c| c.0.starts_with("len510")).unwrap();
    let ia = a.1["input_ids"].as_slice::<i32>().to_vec();
    let ib = b.1["input_ids"].as_slice::<i32>().to_vec();
    let t = ib.len();
    let mut ids = vec![0i32; 2 * t];
    ids[..ia.len()].copy_from_slice(&ia);
    ids[t..].copy_from_slice(&ib);
    let ids = Array::from_slice(&ids, &[2, t as i32]);
    let mask = kokoro_mlx::nn::pad_mask(&[ia.len() as i32, t as i32], t as i32).unwrap();
    let batch = model.albert.forward(&ids, Some(&mask)).unwrap();
    let single = model.albert.forward(&Array::from_slice(&ia, &[1, ia.len() as i32]), None).unwrap();
    let ba = batch.index((0..1, ..ia.len() as i32, ..));
    println!("albert batch(mask) vs single: {:?}", rel_err("bert", &ba, &single));
    println!("albert single vs upstream: {:?}", rel_err("bert", &single, &a.1["bert_dur"]));
    println!("albert batch vs upstream: {:?}", rel_err("bert", &ba, &a.1["bert_dur"]));
    // Same ids padded, no second row: isolates masking from GEMM tiling.
    let mut p = vec![0i32; t];
    p[..ia.len()].copy_from_slice(&ia);
    let m1 = kokoro_mlx::nn::pad_mask(&[ia.len() as i32], t as i32).unwrap();
    let pad1 = model.albert.forward(&Array::from_slice(&p, &[1, t as i32]), Some(&m1)).unwrap();
    println!("albert padded-1 vs single: {:?}", rel_err("bert", &pad1.index((.., ..ia.len() as i32, ..)), &single));
}

/// `spawn_pipeline` returns every job's result, in order, equal to `forward` on that job.
#[test]
fn cpu_pipeline_in_order() {
    use kokoro_mlx::text_cpu::CpuJob;
    let cpu = std::sync::Arc::new(load_cpu());
    let jobs: Vec<CpuJob> = cases()
        .iter()
        .map(|(_, f)| CpuJob {
            ids: f["input_ids"].as_slice::<i32>().to_vec(),
            ref_s: f["ref_s"].as_slice::<f32>().to_vec(),
            speed: f["speed"].as_slice::<f32>()[0],
        })
        .collect();
    let got: Vec<CpuTextOut> = cpu.clone().spawn_pipeline(jobs.clone(), 4, 1).into_iter().map(|r| r.unwrap()).collect();
    assert_eq!(got.len(), jobs.len());
    for (j, g) in jobs.iter().zip(&got) {
        let s = cpu.forward(&j.ids, &j.ref_s, j.speed).unwrap();
        assert_eq!(g.pred_dur, s.pred_dur);
        assert_eq!(g.d, s.d);
        assert_eq!(g.t_en, s.t_en);
    }
}
