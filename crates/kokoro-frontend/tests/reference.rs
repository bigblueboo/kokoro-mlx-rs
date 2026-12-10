//! End-to-end equivalence with upstream: for every line of every corpus, the native frontend (native
//! spaCy tokenizer + tagger, native misaki logic, eSpeak NG 1.52.0 from the reference venv via dlopen)
//! must produce EXACTLY the chunks upstream `KPipeline(lang_code='a')` feeds the model: the same chunk
//! boundaries (graphemes), the same phoneme strings and the same token ids. Lines where upstream raises
//! must fail natively with the same exception class. Nothing recorded from the reference (tokens, tags,
//! fallback outputs) is replayed. Fixtures: oracle/frontend/gen_reference.py.
//!
//! (Adapted from tests/frontend_pipeline.rs of mdenil/kokoro-rust, Apache-2.0.)
use kokoro_frontend::{tokens, Chunk, Frontend, FrontendConfig, Unresolved};

mod support;

struct Report {
    lines: usize,
    exact: usize,
    upstream_errors: usize,
    chunks: usize,
    bad: Vec<String>,
}

fn check(name: &str) -> Report {
    let fe = support::frontend();
    let recs = support::reference(name);
    let mut rep = Report { lines: 0, exact: 0, upstream_errors: 0, chunks: 0, bad: vec![] };
    for r in &recs {
        if r["blank"].as_bool() == Some(true) {
            continue;
        }
        rep.lines += 1;
        let line = r["line"].as_u64().unwrap();
        let text = r["text"].as_str().unwrap();
        let got = fe.phonemize(text);
        let mut why = vec![];
        if let Some(err) = r.get("error").and_then(|e| e.as_str()) {
            rep.upstream_errors += 1;
            let class = err.split(':').next().unwrap();
            match &got {
                Ok(_) => why.push(format!("upstream raises {err:?}; native did not fail")),
                Err(e) if !format!("{e:#}").contains(class) => why.push(format!("upstream raises {class}; native fails differently: {e:#}")),
                Err(_) => {}
            }
        } else {
            let want: Vec<Chunk> = r["chunks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| Chunk { graphemes: c["graphemes"].as_str().unwrap().into(), phonemes: c["phonemes"].as_str().unwrap().into() })
                .collect();
            rep.chunks += want.len();
            match &got {
                Err(e) => why.push(format!("native error: {e:#}")),
                Ok(got) => {
                    if got.len() != want.len() || got.iter().zip(&want).any(|(a, b)| a.graphemes != b.graphemes) {
                        why.push(format!("chunk boundaries\n   got  {:?}\n   want {:?}", got.iter().map(|c| &c.graphemes).collect::<Vec<_>>(), want.iter().map(|c| &c.graphemes).collect::<Vec<_>>()));
                    }
                    for (i, (a, b)) in got.iter().zip(&want).enumerate() {
                        if a.phonemes != b.phonemes {
                            why.push(format!("chunk {i} phonemes\n   got  {}\n   want {}", a.phonemes, b.phonemes));
                        }
                    }
                    for (i, (a, c)) in got.iter().zip(r["chunks"].as_array().unwrap()).enumerate() {
                        let want_ids: Vec<i32> = c["ids"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
                        if tokens(&a.phonemes) != want_ids {
                            why.push(format!("chunk {i} token ids differ"));
                        }
                    }
                }
            }
        }
        if why.is_empty() {
            rep.exact += 1;
        } else {
            rep.bad.push(format!("line {line} {text:?}: {}", why.join("; ")));
        }
    }
    println!(
        "{name}: {}/{} lines exact ({:.2}%; {} chunks; {} lines where upstream raises, reproduced as errors)",
        rep.exact,
        rep.lines,
        100.0 * rep.exact as f64 / rep.lines.max(1) as f64,
        rep.chunks,
        rep.upstream_errors
    );
    for b in rep.bad.iter().take(20) {
        println!("  {b}");
    }
    assert!(rep.lines > 0, "{name}: no lines checked");
    rep
}

#[test]
fn edge_cases() {
    assert!(check("edge_cases").bad.is_empty());
}

#[test]
fn link_features() {
    assert!(check("link_features").bad.is_empty());
}

#[test]
fn alice_ch1_3() {
    let r = check("alice_ch1-3");
    assert_eq!(r.lines, 251);
    assert!(r.bad.is_empty());
}

#[test]
fn modern() {
    assert!(check("modern").bad.is_empty());
}

/// 4000 generated lines of hard constructs (numbers/currency/abbreviations/quotes/links/unicode/long
/// multi-chunk lines), including one line upstream itself fails on (TypeError).
#[test]
fn fuzz() {
    let r = check("fuzz");
    assert_eq!(r.upstream_errors, 1);
    assert!(r.bad.is_empty());
}

/// 3000 lines of character soup (tokenizer regexes, Unicode, upstream crash paths; 22 upstream errors).
#[test]
fn soup() {
    let r = check("soup");
    assert_eq!(r.upstream_errors, 22);
    assert!(r.bad.is_empty());
}

/// misaki's own phoneme string per g2p segment (before chunking) must match too.
#[test]
fn misaki_phoneme_strings() {
    let fe = support::frontend();
    let (mut n, mut bad) = (0, vec![]);
    for name in support::CORPORA {
        for r in support::reference(name) {
            for s in r["segments"].as_array().into_iter().flatten() {
                let Some(want) = s["phonemes"].as_str() else { continue };
                n += 1;
                match fe.g2p(s["text"].as_str().unwrap()) {
                    Ok((ps, _)) if ps == want => {}
                    Ok((ps, _)) => bad.push(format!("{name}:{} got {ps:?} want {want:?}", r["line"])),
                    Err(e) => bad.push(format!("{name}:{} error {e:#}", r["line"])),
                }
            }
        }
    }
    println!("misaki phoneme strings: {}/{n} segments exact", n - bad.len());
    for b in bad.iter().take(10) {
        println!("  {b}");
    }
    assert!(bad.is_empty());
}

/// Opt-in strict mode: exactly the lines where upstream silently drops a word are refused
/// ("unresolved word"); every other line is unaffected.
#[test]
fn strict_mode_refuses_exactly_the_dropped_word_lines() {
    let strict = Frontend::new(&FrontendConfig { unresolved: Unresolved::Error, ..support::reference_config() }).unwrap();
    let (mut refused, mut expected, mut bad) = (0, 0, vec![]);
    for name in support::CORPORA {
        for r in support::reference(name) {
            if r.get("error").is_some() || r["blank"].as_bool() == Some(true) {
                continue;
            }
            let dropped = r["segments"].as_array().unwrap().iter().any(|s| s["dropped"].as_array().map_or(false, |d| !d.is_empty()));
            expected += dropped as usize;
            match strict.phonemize(r["text"].as_str().unwrap()) {
                Err(e) if format!("{e:#}").contains("unresolved word") => {
                    refused += 1;
                    if !dropped {
                        bad.push(format!("{name}:{} refused but upstream dropped nothing", r["line"]));
                    }
                }
                Err(e) => bad.push(format!("{name}:{} unexpected error {e:#}", r["line"])),
                Ok(_) if dropped => bad.push(format!("{name}:{} upstream dropped {:?}; strict mode did not refuse", r["line"], r["segments"])),
                Ok(_) => {}
            }
        }
    }
    println!("strict mode: refused {refused} lines; upstream dropped words on {expected} lines");
    for b in bad.iter().take(10) {
        println!("  {b}");
    }
    assert!(bad.is_empty());
}

/// Opt-in Oversize::Error: refuses exactly the lines where upstream truncated a chunk to 510
/// phonemes (each such line has a 510-phoneme chunk in the reference); proves the truncation path
/// is exercised by the corpora.
#[test]
fn oversize_chunks_are_truncated_like_upstream() {
    use kokoro_frontend::Oversize;
    let strict = Frontend::new(&FrontendConfig { oversize: Oversize::Error, ..support::reference_config() }).unwrap();
    let (mut refused, mut bad) = (0, vec![]);
    for name in support::CORPORA {
        for r in support::reference(name) {
            if r.get("error").is_some() || r["blank"].as_bool() == Some(true) {
                continue;
            }
            let has510 = r["chunks"].as_array().unwrap().iter().any(|c| c["phonemes"].as_str().unwrap().chars().count() == 510);
            match strict.phonemize(r["text"].as_str().unwrap()) {
                Err(e) if format!("{e:#}").contains("exceeds 510") => {
                    refused += 1;
                    if !has510 {
                        bad.push(format!("{name}:{} refused, but no 510-phoneme chunk upstream", r["line"]));
                    }
                }
                Err(e) => bad.push(format!("{name}:{} unexpected error {e:#}", r["line"])),
                Ok(_) => {}
            }
        }
    }
    println!("oversize: {refused} lines had a chunk > 510 phonemes that upstream truncated");
    assert!(refused > 0, "truncation path not exercised");
    assert!(bad.is_empty(), "{bad:?}");
}
