//! Native misaki EspeakFallback (phonemizer EspeakBackend semantics over libespeak-ng, dlopen'ed)
//! with the eSpeak NG 1.52.0 copy upstream uses (espeakng-loader 0.2.4 in the reference venv) must
//! reproduce every fallback call upstream made on the corpora, and the synthetic hard cases, exactly.
//!
//! (Adapted from tests/frontend_espeak.rs of mdenil/kokoro-rust, Apache-2.0.)
use kokoro_frontend::espeak::{Espeak, EspeakSource};
use std::collections::BTreeSet;

mod support;

fn espeak() -> &'static Espeak {
    let (library, data) = support::espeak_reference();
    Espeak::get(&EspeakSource { library: Some(library), data: Some(data) }).expect("reference eSpeak NG copy — missing is NOT a pass")
}

#[test]
fn fallback_matches_reference_on_corpora() {
    let e = espeak();
    println!("{}", e.describe());
    assert!(e.version.starts_with("1.52.0"), "{}", e.version);
    for name in support::CORPORA {
        let mut calls = BTreeSet::new();
        for r in support::reference(name) {
            for s in r["segments"].as_array().into_iter().flatten() {
                for c in s["fallback"].as_array().unwrap() {
                    calls.insert((c[0].as_str().unwrap().to_string(), c[1].as_str().map(String::from)));
                }
            }
        }
        let bad: Vec<String> = calls
            .iter()
            .filter_map(|(text, want)| {
                let got = e.fallback(text).unwrap();
                (&got != want).then(|| format!("{text:?}: got {got:?} want {want:?}"))
            })
            .collect();
        println!("{name}: {}/{} distinct fallback calls exact", calls.len() - bad.len(), calls.len());
        for b in bad.iter().take(15) {
            println!("  {b}");
        }
        assert!(bad.is_empty());
    }
}

/// phonemizer punctuation preserve/restore, clauses, digits, non-ASCII, empty results: both the raw
/// phonemize() list and the misaki mapping must match.
#[test]
fn fallback_matches_reference_synthetic() {
    let e = espeak();
    let rows = support::load_jsonl("fixtures/frontend/unit/espeak_synthetic.jsonl");
    let mut bad = vec![];
    for r in &rows {
        let t = r["text"].as_str().unwrap();
        let raw: Vec<String> = r["phonemize"].as_array().unwrap().iter().map(|v| v.as_str().unwrap().to_string()).collect();
        let (got_raw, got) = (e.phonemize(t).unwrap(), e.fallback(t).unwrap());
        if got_raw != raw || got.as_deref() != r["phonemes"].as_str() {
            bad.push(format!("{t:?}: raw {got_raw:?} want {raw:?}; got {got:?} want {}", r["phonemes"]));
        }
    }
    println!("synthetic: {}/{} exact", rows.len() - bad.len(), rows.len());
    for b in &bad {
        println!("  {b}");
    }
    assert_eq!(rows.len(), 83);
    assert!(bad.is_empty());
}

#[test]
fn bad_paths_are_errors() {
    let e = Espeak::get(&EspeakSource { library: Some("/nonexistent/libespeak-ng.dylib".into()), data: None });
    assert!(e.is_err());
    let (lib, _) = support::espeak_reference();
    let e = Espeak::get(&EspeakSource { library: Some(lib), data: Some("/nonexistent".into()) });
    assert!(format!("{:#}", e.err().unwrap()).contains("phontab"));
}
