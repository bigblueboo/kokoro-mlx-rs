//! The `kokoro` binary end to end on the first lines of the Alice corpus, against upstream's
//! phoneme/duration dump (`bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl`, written by
//! `bench/baseline_torch.py --device cpu --dump-phonemes`):
//!   * text mode: identical chunks and phonemes, identical `pred_dur` per chunk, identical sample
//!     counts per line; a valid 24 kHz mono PCM_16 WAV of exactly that length;
//!   * `--phonemes` mode on upstream's chunks gives a byte-identical WAV (same seed);
//!   * `--per-line` files concatenate to the whole WAV;
//!   * the scheduler's knobs (acoustic threads, order, text-side batching and threads) do not
//!     change a single byte; the reference loop (`--text-side mlx`) gives the same sample counts;
//!   * `--precision f16` gives the same sample counts.
//! The whole-corpus audio comparison is `bench/equivalence.sh`.
//!
//! Run: `heavy cargo test --release -p kokoro-cli -- --nocapture`

use std::path::{Path, PathBuf};
use std::process::Command;

const LINES: usize = 12;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn scratch() -> PathBuf {
    let d = std::env::temp_dir().join(format!("kokoro-cli-test-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn upstream() -> Vec<serde_json::Value> {
    let p = root().join("bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl");
    std::fs::read_to_string(p).unwrap().lines().take(LINES).map(|l| serde_json::from_str(l).unwrap()).collect()
}

fn kokoro(args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_kokoro")).args(args).output().unwrap();
    assert!(out.status.success(), "kokoro {args:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    eprint!("{}", String::from_utf8_lossy(&out.stderr));
}

fn wav_samples(p: &Path) -> Vec<u8> {
    let b = std::fs::read(p).unwrap();
    assert_eq!(&b[0..4], b"RIFF");
    assert_eq!(&b[8..16], b"WAVEfmt ");
    assert_eq!(u16::from_le_bytes([b[20], b[21]]), 1, "PCM");
    assert_eq!(u16::from_le_bytes([b[22], b[23]]), 1, "mono");
    assert_eq!(u32::from_le_bytes(b[24..28].try_into().unwrap()), 24000);
    assert_eq!(u16::from_le_bytes([b[34], b[35]]), 16);
    assert_eq!(&b[36..40], b"data");
    let n = u32::from_le_bytes(b[40..44].try_into().unwrap()) as usize;
    assert_eq!(b.len(), 44 + n);
    b[44..].to_vec()
}

#[test]
fn cli_matches_upstream_chunks_and_durations() {
    let up = upstream();
    let dir = scratch();
    let text: String = up.iter().map(|r| format!("{}\n", r["text"].as_str().unwrap())).collect();
    let txt = dir.join("lines.txt");
    std::fs::write(&txt, text).unwrap();
    let (wav, dump, stats, per) = (dir.join("a.wav"), dir.join("a.jsonl"), dir.join("a.json"), dir.join("lines"));
    kokoro(&["synth", txt.to_str().unwrap(), "-o", wav.to_str().unwrap(), "--dump-phonemes", dump.to_str().unwrap(),
        "--stats", stats.to_str().unwrap(), "--per-line", per.to_str().unwrap(), "--seed", "7"]);

    let ours: Vec<serde_json::Value> =
        std::fs::read_to_string(&dump).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    assert_eq!(ours.len(), up.len());
    let mut total = 0usize;
    for (a, b) in up.iter().zip(&ours) {
        let (ca, cb) = (a["chunks"].as_array().unwrap(), b["chunks"].as_array().unwrap());
        assert_eq!(ca.len(), cb.len(), "line {}: chunk count", a["line"]);
        for (x, y) in ca.iter().zip(cb) {
            assert_eq!(x["phonemes"], y["phonemes"], "line {}: phonemes", a["line"]);
            assert_eq!(x["pred_dur"], y["pred_dur"], "line {}: pred_dur", a["line"]);
            assert_eq!(x["samples"], y["samples"], "line {}: samples", a["line"]);
            total += x["samples"].as_u64().unwrap() as usize;
        }
    }
    let pcm = wav_samples(&wav);
    assert_eq!(pcm.len(), 2 * total);

    // per-line files concatenate to the whole
    let mut joined = vec![];
    for i in 0..LINES {
        joined.extend(wav_samples(&per.join(format!("line_{i:04}.wav"))));
    }
    assert!(joined == pcm, "per-line WAVs differ from the whole");

    let st: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&stats).unwrap()).unwrap();
    assert_eq!(st["samples"].as_u64().unwrap() as usize, total);
    assert_eq!(st["per_line"].as_array().unwrap().len(), LINES);

    // --phonemes mode with upstream's own chunks: same audio, byte for byte
    let up_jsonl = dir.join("up.jsonl");
    std::fs::write(&up_jsonl, up.iter().map(|r| format!("{r}\n")).collect::<String>()).unwrap();
    let wav2 = dir.join("b.wav");
    kokoro(&["synth", "--phonemes", up_jsonl.to_str().unwrap(), "-o", wav2.to_str().unwrap(), "--seed", "7"]);
    assert!(wav_samples(&wav2) == pcm, "--phonemes output differs from text-mode output");

    // scheduling does not change the output
    let txt_s = txt.to_str().unwrap();
    for (i, extra) in [
        &["--acoustic-threads", "1", "--order", "input", "--text-batch", "1"][..],
        &["--acoustic-threads", "3", "--text-threads", "2", "--text-batch", "3", "--warm-up-frames", "0"][..],
    ]
    .iter()
    .enumerate()
    {
        let w = dir.join(format!("sched{i}.wav"));
        let mut args = vec!["synth", txt_s, "-o", w.to_str().unwrap(), "--seed", "7"];
        args.extend_from_slice(extra);
        kokoro(&args);
        assert!(wav_samples(&w) == pcm, "scheduler options {extra:?} changed the output");
    }
    for extra in [&["--text-side", "mlx"][..], &["--precision", "f16"][..]] {
        let w = dir.join("other.wav");
        let mut args = vec!["synth", txt_s, "-o", w.to_str().unwrap(), "--seed", "7"];
        args.extend_from_slice(extra);
        kokoro(&args);
        assert_eq!(wav_samples(&w).len(), pcm.len(), "{extra:?}: sample count");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Bad arguments are rejected up front with a message naming the option (before any model or
/// frontend loading, so these need no fixtures).
#[test]
fn invalid_arguments_are_rejected() {
    let cases: &[(&[&str], &str)] = &[
        (&["synth", "x.txt", "--speed", "0"], "--speed"),
        (&["synth", "x.txt", "--speed", "nan"], "--speed"),
        (&["synth", "x.txt", "--speed", "-1"], "--speed"),
        (&["synth", "x.txt", "--speed", "100"], "--speed"),
        (&["bench", "x.txt", "--passes", "0"], "--passes"),
        (&["bench", "x.txt", "--mode", "cold"], "--mode"),
        (&["bench", "x.txt", "--per-line", "d"], "synth only"),
        (&["synth", "x.txt", "--text-queue", "0"], "--text-queue"),
        (&["synth", "x.txt", "--text-batch", "0"], "--text-batch"),
        (&["synth", "x.txt", "--acoustic-threads", "0"], "--acoustic-threads"),
        (&["synth", "x.txt", "--acoustic-threads", "100000"], "--acoustic-threads"),
        (&["synth", "x.txt", "--text-threads", "0"], "--text-threads"),
        (&["synth", "x.txt", "--frontend-threads", "0"], "--frontend-threads"),
        (&["synth", "x.txt", "--warm-up-frames", "100000"], "--warm-up-frames"),
        (&["synth", "x.txt", "--mlx-cache-mb", "18446744073709551615"], "--mlx-cache-mb"),
        (&["synth", "x.txt", "--mlx-memory-mb", "99999999999"], "--mlx-memory-mb"),
    ];
    for (args, want) in cases {
        let out = Command::new(env!("CARGO_BIN_EXE_kokoro")).args(*args).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success(), "{args:?} was accepted");
        assert!(err.contains(want), "{args:?}: error {err:?} does not mention {want:?}");
        assert!(!err.contains("panicked"), "{args:?} panicked: {err}");
    }
}
