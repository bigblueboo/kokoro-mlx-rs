//! Native spaCy en_core_web_sm 3.8.0 tokenizer / lexeme features / tok2vec + tagger vs the real spaCy
//! (oracle/frontend/gen_unit_fixtures.py) on misaki-preprocessed corpus lines: tokens and whitespace
//! exact, feature ids exact, tags exact, tok2vec tensor and tagger scores within 1e-4.
//!
//! (Adapted from tests/frontend_spacy.rs of mdenil/kokoro-rust, Apache-2.0.)
use kokoro_frontend::spacy_tag::{word_shape, Tagger};
use kokoro_frontend::spacy_tok::Tokenizer;
use std::path::PathBuf;

mod support;

const CORPORA: [&str; 3] = ["edge_cases", "alice_ch1-3", "modern"];

fn spacy_dir() -> PathBuf {
    support::assets().join(kokoro_frontend::SPACY_SUBDIR)
}

struct Line {
    line: u64,
    text: String,
    toks: Vec<serde_json::Value>,
}

fn load(name: &str) -> Vec<Line> {
    support::load_jsonl(&format!("fixtures/frontend/unit/spacy_{name}.jsonl"))
        .iter()
        .map(|r| Line { line: r["line"].as_u64().unwrap(), text: r["text"].as_str().unwrap().into(), toks: r["tokens"].as_array().unwrap().clone() })
        .collect()
}

#[test]
fn tokenizer_matches_spacy() {
    let tk = Tokenizer::load(&spacy_dir()).unwrap();
    for name in CORPORA {
        let lines = load(name);
        let mut bad = vec![];
        for l in &lines {
            let got: Vec<(String, String)> = tk.tokenize(&l.text).into_iter().map(|t| (t.text, if t.space { " ".into() } else { String::new() })).collect();
            let want: Vec<(String, String)> = l.toks.iter().map(|t| (t["text"].as_str().unwrap().to_string(), t["ws"].as_str().unwrap().to_string())).collect();
            if got != want {
                bad.push(format!("line {}:\n  got  {got:?}\n  want {want:?}", l.line));
            }
        }
        println!("{name}: {}/{} lines token-exact", lines.len() - bad.len(), lines.len());
        for b in bad.iter().take(10) {
            println!("{b}");
        }
        assert!(!lines.is_empty());
        assert!(bad.is_empty());
    }
}

#[test]
fn tagger_matches_spacy() {
    let tk = Tokenizer::load(&spacy_dir()).unwrap();
    let tg = Tagger::load(&spacy_dir()).unwrap();
    for name in CORPORA {
        let lines = load(name);
        let seams = kokoro_frontend::st::load(&support::root().join(format!("fixtures/frontend/unit/spacy_{name}.safetensors"))).unwrap();
        assert_eq!(seams.len(), 2 * lines.len());
        let (mut ntok, mut tag_bad, mut feat_bad, mut max_d, mut max_ds, mut bad_lines) = (0usize, 0usize, 0usize, 0f32, 0f32, vec![]);
        for l in &lines {
            let toks = tk.tokenize(&l.text);
            assert_eq!(toks.len(), l.toks.len(), "line {}: token count", l.line);
            let mut why = vec![];
            for (t, w) in toks.iter().zip(&l.toks) {
                let ids = tg.features(t);
                let want: Vec<u64> = w["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
                if ids[..] != want[..] || tg.norm(t) != w["norm"].as_str().unwrap() || word_shape(&t.text) != w["shape"].as_str().unwrap() {
                    feat_bad += 1;
                    why.push(format!("features {:?}: got {ids:?} norm {:?} want {w}", t.text, tg.norm(t)));
                }
            }
            let out = tg.tag(&toks);
            let tensor = seams[&format!("l{}.tensor", l.line)].f32().unwrap();
            let scores = seams[&format!("l{}.scores", l.line)].f32().unwrap();
            assert_eq!(tensor.len(), out.tensor.len(), "line {}: tensor size", l.line);
            assert_eq!(scores.len(), out.scores.len(), "line {}: scores size", l.line);
            let d = tensor.iter().zip(&out.tensor).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            let ds = scores.iter().zip(&out.scores).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            max_d = max_d.max(d);
            max_ds = max_ds.max(ds);
            if d > 1e-4 || ds > 1e-4 {
                why.push(format!("tensor max|d| {d:.3e}, scores max|d| {ds:.3e}"));
            }
            for (i, (got, w)) in out.tags.iter().zip(&l.toks).enumerate() {
                ntok += 1;
                if got != w["tag"].as_str().unwrap() {
                    tag_bad += 1;
                    why.push(format!("tag[{i}] {:?}: got {got} want {}", w["text"], w["tag"]));
                }
            }
            if !why.is_empty() {
                bad_lines.push(format!("line {}: {}", l.line, why.join("; ")));
            }
        }
        println!("{name}: {} lines, {ntok} tokens; feature mismatches {feat_bad}; tag mismatches {tag_bad}; tensor max|d| {max_d:.3e}; score max|d| {max_ds:.3e}", lines.len());
        for b in bad_lines.iter().take(10) {
            println!("  {b}");
        }
        assert!(bad_lines.is_empty());
    }
}

/// Every subtle rule the tagger port depends on must be load-bearing on Alice.
#[test]
fn tagger_negative_controls() {
    let tk = Tokenizer::load(&spacy_dir()).unwrap();
    let docs: Vec<_> = load("alice_ch1-3").iter().map(|l| tk.tokenize(&l.text)).collect();
    let base = Tagger::load(&spacy_dir()).unwrap();
    let want: Vec<Vec<String>> = docs.iter().map(|d| base.tag(d).tags).collect();
    for ctl in ["no_symbols", "no_lexeme_norm", "no_pad"] {
        let mut t = Tagger::load(&spacy_dir()).unwrap();
        t.negative_control(ctl);
        let changed = docs.iter().zip(&want).filter(|(d, w)| t.tag(d).tags != **w).count();
        println!("negative control {ctl}: {changed}/{} lines change tags", docs.len());
        assert!(changed > 0, "{ctl} not detected");
    }
    let toks = tk.tokenize("I don't know.");
    let nt = toks.iter().find(|t| t.text == "n't").expect("n't token");
    assert_eq!(base.norm(nt), "not");
    assert_eq!(word_shape("Hello"), "Xxxxx");
    assert_eq!(word_shape("1984"), "dddd");
    assert_eq!(word_shape("C3PO-xyz!"), "XdXX-xxx!");
    assert_eq!(word_shape(&"a".repeat(100)), "LONG");
}

/// Regression (from kokoro-rust's fuzzing): special-case spans apply only when span.text (WITH
/// internal spaces) is a rule. ":(" is an emoticon rule; ": (" is not.
#[test]
fn special_case_spans_respect_internal_whitespace() {
    let tk = Tokenizer::load(&spacy_dir()).unwrap();
    let show = |s: &str| -> Vec<(String, bool)> { tk.tokenize(s).into_iter().map(|t| (t.text, t.space)).collect() };
    let v = |xs: &[(&str, bool)]| xs.iter().map(|(a, b)| (a.to_string(), *b)).collect::<Vec<_>>();
    assert_eq!(show("sad :( face"), v(&[("sad", true), (":(", true), ("face", false)]));
    assert_eq!(show("note: (aside)"), v(&[("note", false), (":", true), ("(", false), ("aside", false), (")", false)]));
    assert_eq!(show("x = (y)"), v(&[("x", true), ("=", true), ("(", false), ("y", false), (")", false)]));
    assert_eq!(show("'a' 'b'"), v(&[("'", false), ("a", false), ("'", true), ("'", false), ("b", false), ("'", false)]));
}
