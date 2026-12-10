//! Exhaustive differential test of the Python str-semantics helpers against the reference interpreter
//! (oracle/.venv: Python 3.12.13, Unicode 15.0.0): every Unicode scalar value, isalpha / isdigit
//! (+ numeric value) / isspace / isupper and lower / upper / capitalize-first-char mappings.
//!
//! (Adapted from tests/frontend_pystr.rs of mdenil/kokoro-rust, Apache-2.0.)
use kokoro_frontend::pystr;
use kokoro_frontend::spacy_tok::py_isspace;
use std::collections::HashMap;

mod support;

#[test]
fn pystr_matches_python_exhaustively() {
    let path = support::root().join("fixtures/frontend/unit/pystr_unicode.json");
    let t: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).expect("pystr table — missing is NOT a pass")).unwrap();
    assert_eq!(pystr::table_basis(), (t["python"].as_str().unwrap(), t["unicodedata"].as_str().unwrap()), "compiled tables vs reference interpreter");
    let map = |k: &str| -> HashMap<u32, String> { t[k].as_object().unwrap().iter().map(|(a, b)| (a.parse().unwrap(), b.as_str().unwrap().to_string())).collect() };
    let (lower, upper, title) = (map("lower"), map("upper"), map("title"));
    let digits: HashMap<u32, u32> = t["isdigit"].as_object().unwrap().iter().map(|(a, b)| (a.parse().unwrap(), b.as_u64().unwrap() as u32)).collect();
    let bits = |k: &str| {
        let mut v = vec![false; 0x110000];
        for x in t[k].as_array().unwrap() {
            for cp in x[0].as_u64().unwrap()..=x[1].as_u64().unwrap() {
                v[cp as usize] = true;
            }
        }
        v
    };
    let (alpha, space, isup) = (bits("isalpha"), bits("isspace"), bits("isupper"));
    let mut diff: HashMap<&str, Vec<u32>> = HashMap::new();
    let mut n = 0usize;
    for cp in 0..0x110000u32 {
        let Some(c) = char::from_u32(cp) else { continue };
        n += 1;
        let s = c.to_string();
        let mut d = |k: &'static str, bad: bool| {
            if bad {
                diff.entry(k).or_default().push(cp);
            }
        };
        d("isalpha", pystr::char_isalpha(c) != alpha[cp as usize]);
        d("isspace", py_isspace(c) != space[cp as usize]);
        d("isupper", pystr::char_isupper(c) != isup[cp as usize]);
        d("isdigit", pystr::char_isdigit(c) != digits.contains_key(&cp));
        if let Some(v) = digits.get(&cp) {
            d("digit_value", pystr::digit_value(c) != Some(*v));
        }
        d("lower", pystr::lower(&s) != *lower.get(&cp).unwrap_or(&s));
        d("upper", pystr::upper(&s) != *upper.get(&cp).unwrap_or(&s));
        d("capitalize", pystr::capitalize(&s) != *title.get(&cp).unwrap_or(&s));
    }
    assert_eq!(n, 0x110000 - 0x800);
    // Final_Sigma context + multi-char strings (values from Python)
    assert_eq!(pystr::lower("ΟΔΟΣ"), "οδος");
    assert_eq!(pystr::lower("ΣΑΣ"), "σας");
    assert_eq!(pystr::lower("Σ"), "σ");
    assert_eq!(pystr::lower("A.Σ."), "a.ς.");
    assert_eq!(pystr::capitalize("ΣΑΣ ΣΑΣ"), "Σας σας");
    assert_eq!(pystr::capitalize("ǆemal"), "ǅemal");
    assert_eq!(pystr::capitalize("ßa"), "Ssa");
    assert_eq!(pystr::lower("İstanbul"), "i\u{307}stanbul");
    assert_eq!(pystr::upper("straße"), "STRASSE");
    assert_eq!(pystr::strip("\u{1c} a \u{85}"), "a");
    for (k, v) in &diff {
        println!("{k}: {} code points differ; first: {:?}", v.len(), v.iter().take(12).map(|c| format!("U+{c:04X}")).collect::<Vec<_>>());
    }
    println!("checked {n} scalar values");
    assert!(diff.is_empty());
}
