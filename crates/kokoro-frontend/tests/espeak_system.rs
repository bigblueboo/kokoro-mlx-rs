//! The frontend with its DEFAULT eSpeak NG discovery (no explicit paths: KOKORO_ESPEAK_LIB/DATA, else
//! Homebrew / MacPorts, else the dynamic loader) vs upstream, which uses espeakng-loader's 1.52.0
//! build. Reports (does not require) agreement: a system eSpeak NG of another version or build may
//! pronounce fallback words differently. Skipped with a message when no system eSpeak NG is found.
//!
//! (Adapted from tests/frontend_system_espeak.rs of mdenil/kokoro-rust, Apache-2.0.)
use kokoro_frontend::espeak::{Espeak, EspeakSource};
use kokoro_frontend::{Frontend, FrontendConfig};
use std::collections::BTreeSet;

mod support;

#[test]
fn system_espeak_vs_reference() {
    let e = match Espeak::get(&EspeakSource::default()) {
        Ok(e) => e,
        Err(err) => {
            println!("no system eSpeak NG ({err:#}); skipped");
            return;
        }
    };
    println!("system: {} ({} / {})", e.describe(), e.library.display(), e.data_dir.display());
    let fe = Frontend::new(&FrontendConfig::new(support::assets())).unwrap();
    let (mut calls_n, mut calls_bad, mut lines_n, mut lines_bad) = (0, 0, 0, 0);
    for name in support::CORPORA {
        let mut calls = BTreeSet::new();
        let (mut ln, mut lb) = (0, vec![]);
        for r in support::reference(name) {
            for s in r["segments"].as_array().into_iter().flatten() {
                for c in s["fallback"].as_array().unwrap() {
                    calls.insert((c[0].as_str().unwrap().to_string(), c[1].as_str().map(String::from)));
                }
            }
            if r.get("error").is_some() || r["blank"].as_bool() == Some(true) {
                continue;
            }
            ln += 1;
            let got: Vec<String> = fe.phonemize(r["text"].as_str().unwrap()).unwrap().into_iter().map(|c| c.phonemes).collect();
            let want: Vec<String> = r["chunks"].as_array().unwrap().iter().map(|c| c["phonemes"].as_str().unwrap().to_string()).collect();
            if got != want {
                lb.push(r["line"].as_u64().unwrap());
            }
        }
        let bad: Vec<String> = calls.iter().filter_map(|(t, want)| {
            let got = e.fallback(t).unwrap();
            (&got != want).then(|| format!("{t:?}: system {got:?} reference {want:?}"))
        }).collect();
        println!("{name}: fallback calls {}/{} identical; lines {}/{} identical{}", calls.len() - bad.len(), calls.len(), ln - lb.len(), ln, if lb.is_empty() { String::new() } else { format!(" (differing lines {:?})", &lb[..lb.len().min(20)]) });
        for b in bad.iter().take(5) {
            println!("  {b}");
        }
        calls_n += calls.len();
        calls_bad += bad.len();
        lines_n += ln;
        lines_bad += lb.len();
    }
    println!("TOTAL system vs reference eSpeak NG: fallback calls {}/{calls_n} identical, lines {}/{lines_n} identical", calls_n - calls_bad, lines_n - lines_bad);
}
