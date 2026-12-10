//! The native `.pth` / `.pt` reader against the safetensors export of the same files
//! (`oracle/export_weights.py` -> fixtures/weights.safetensors, fixtures/voices/*.safetensors):
//! same key set, same shapes, bit-identical values.
//!
//! Needs the hexgrad/Kokoro-82M snapshot (`KOKORO_MODEL_DIR` or the Hugging Face cache).
//! Run: `heavy cargo test --release -p kokoro-mlx --test torchpt -- --nocapture`

use kokoro_mlx::model::{find_model_dir, Kokoro, CHECKPOINT};
use kokoro_mlx::torchpt;
use kokoro_mlx::weights::{fixtures_dir, load_voice};
use mlx_rs::Array;
use std::time::Instant;

fn bits(a: &Array) -> Vec<u32> {
    let a = a.as_dtype(mlx_rs::Dtype::Float32).unwrap();
    a.eval().unwrap();
    a.as_slice::<f32>().iter().map(|x| x.to_bits()).collect()
}

fn assert_identical(name: &str, got: &Array, want: &Array) {
    assert_eq!(got.shape(), want.shape(), "{name}: shape");
    assert_eq!(got.dtype(), want.dtype(), "{name}: dtype");
    assert!(bits(got) == bits(want), "{name}: values differ");
}

#[test]
fn checkpoint_is_bit_identical_to_safetensors_export() {
    let dir = find_model_dir().expect("model dir");
    let t = Instant::now();
    let native = torchpt::load_kmodel_checkpoint(&dir.join(CHECKPOINT)).unwrap();
    let dt = t.elapsed();
    let export = Array::load_safetensors(fixtures_dir().join("weights.safetensors")).unwrap();
    let mut a: Vec<_> = native.keys().cloned().collect();
    let mut b: Vec<_> = export.keys().cloned().collect();
    a.sort();
    b.sort();
    assert_eq!(a, b, "key sets differ");
    let params: usize = native.values().map(|v| v.size()).sum();
    for k in &a {
        assert_identical(k, &native[k], &export[k]);
    }
    println!("{} tensors, {params} params, bit-identical; native load of {CHECKPOINT}: {:.1} ms", a.len(), dt.as_secs_f64() * 1e3);
}

#[test]
fn voices_are_bit_identical_to_safetensors_export() {
    let dir = find_model_dir().expect("model dir");
    let vdir = fixtures_dir().join("voices");
    let mut n = 0;
    for e in std::fs::read_dir(&vdir).unwrap() {
        let p = e.unwrap().path();
        let name = p.file_stem().unwrap().to_string_lossy().into_owned();
        let pt = dir.join("voices").join(format!("{name}.pt"));
        let t = Instant::now();
        let got = torchpt::load_voice_pack(&pt).unwrap();
        let dt = t.elapsed();
        assert_identical(&name, &got, &load_voice(&p).unwrap());
        println!("{name}: {:?} bit-identical ({:.2} ms)", got.shape(), dt.as_secs_f64() * 1e3);
        n += 1;
    }
    assert!(n >= 5, "expected the 5 exported voices");
}

#[test]
fn model_loads_from_snapshot() {
    let dir = find_model_dir().expect("model dir");
    let t = Instant::now();
    let m = Kokoro::load(&dir).unwrap();
    let v = m.voice("af_heart").unwrap();
    println!(
        "Kokoro::load: {:.0} ms total (checkpoint {:.0} ms, build {:.0} ms); vocab {} symbols, context {}",
        t.elapsed().as_secs_f64() * 1e3,
        m.load_times.weights.as_secs_f64() * 1e3,
        m.load_times.build.as_secs_f64() * 1e3,
        m.config.vocab.len(),
        m.config.context_length
    );
    assert_eq!(v.pack.shape(), &[510, 1, 256]);
    assert_eq!(m.config.context_length, 512);
    // the frontend's built-in vocabulary is the model's
    let mut fe: Vec<(char, i32)> = kokoro_frontend::VOCAB.to_vec();
    let mut cfg: Vec<(char, i32)> = m.config.vocab.iter().map(|(c, i)| (*c, *i)).collect();
    fe.sort();
    cfg.sort();
    assert_eq!(fe, cfg, "kokoro_frontend::VOCAB differs from config.json vocab");
}
