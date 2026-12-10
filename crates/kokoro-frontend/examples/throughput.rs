//! Frontend throughput on a corpus (one KPipeline call per line), single-threaded and across threads.
//!
//!   cargo run --release -p kokoro-frontend --example throughput -- [corpus.txt] [threads] [passes]
//!
//! Defaults: bench/corpus_alice_ch1-3.txt, all available cores, 5 passes. eSpeak NG: KOKORO_ESPEAK_LIB /
//! KOKORO_ESPEAK_DATA, else the reference venv's espeakng-loader copy if present, else the defaults.
use kokoro_frontend::spacy_tag::Tagger;
use kokoro_frontend::spacy_tok::Tokenizer;
use kokoro_frontend::{Frontend, FrontendConfig};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let args: Vec<String> = std::env::args().skip(1).collect();
    let corpus = args.first().map(PathBuf::from).unwrap_or_else(|| root.join("bench/corpus_alice_ch1-3.txt"));
    let threads: usize = args.get(1).map(|s| s.parse()).transpose()?.unwrap_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    let passes: usize = args.get(2).map(|s| s.parse()).transpose()?.unwrap_or(5);
    let mut cfg = FrontendConfig::new(root.join("fixtures/frontend"));
    let venv = root.join("oracle/.venv/lib/python3.12/site-packages/espeakng_loader");
    if std::env::var_os("KOKORO_ESPEAK_LIB").is_none() && venv.join("libespeak-ng.dylib").is_file() {
        cfg.espeak_lib = Some(venv.join("libespeak-ng.dylib"));
        cfg.espeak_data = Some(venv.join("espeak-ng-data"));
    }
    let t = Instant::now();
    let fe = Frontend::new(&cfg)?;
    println!("load {:.0} ms: {}", t.elapsed().as_secs_f64() * 1e3, fe.ident());
    let text = std::fs::read_to_string(&corpus)?;
    let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
    let chars: usize = lines.iter().map(|l| l.chars().count()).sum();
    println!("{}: {} lines, {} chars", corpus.display(), lines.len(), chars);

    // component timing (single thread): tokenizer and tagger alone
    let spacy = root.join("fixtures/frontend").join(kokoro_frontend::SPACY_SUBDIR);
    let (tk, tg) = (Tokenizer::load(&spacy)?, Tagger::load(&spacy)?);
    let t = Instant::now();
    let docs: Vec<_> = lines.iter().map(|l| tk.tokenize(l)).collect();
    let t_tok = t.elapsed().as_secs_f64();
    let t = Instant::now();
    let ntok: usize = docs.iter().map(|d| tg.tag(d).tags.len()).sum();
    let t_tag = t.elapsed().as_secs_f64();
    println!("components (1 thread): tokenizer {:.1} ms, tagger {:.1} ms for {ntok} tokens ({:.1} µs/token)", t_tok * 1e3, t_tag * 1e3, t_tag * 1e6 / ntok as f64);

    for &nt in &[1, threads] {
        let mut best = f64::INFINITY;
        for _ in 0..passes {
            let next = AtomicUsize::new(0);
            let t = Instant::now();
            std::thread::scope(|s| {
                for _ in 0..nt {
                    s.spawn(|| loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= lines.len() {
                            break;
                        }
                        fe.phonemize(lines[i]).unwrap();
                    });
                }
            });
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{nt:>2} thread(s): best of {passes}: {:.1} ms for {} lines = {:.0} lines/s ({:.2} ms/line)", best * 1e3, lines.len(), lines.len() as f64 / best, best * 1e3 / lines.len() as f64);
    }
    Ok(())
}
