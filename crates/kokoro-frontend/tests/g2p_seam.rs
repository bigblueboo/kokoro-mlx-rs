//! Seam test of the misaki logic alone: fed the ORACLE's spaCy tokens/tags and the recorded eSpeak NG
//! fallback outputs, the native G2P + chunking must reproduce upstream's phoneme strings and chunks
//! exactly (isolates misaki-port bugs from tokenizer/tagger/eSpeak differences). Plus negative
//! controls proving the comparison is sensitive to tags, the fallback and the lexicon.
//!
//! (Adapted from tests/frontend_g2p.rs of mdenil/kokoro-rust, Apache-2.0.)
use kokoro_frontend::g2p::{en_tokenize, g2p, Fallback};
use kokoro_frontend::lexicon::Lexicon;
use kokoro_frontend::{MToken, SpacyToken};
use std::cell::RefCell;
use std::collections::HashMap;

mod support;

struct Recorded {
    map: HashMap<String, Option<String>>,
    missing: RefCell<Vec<String>>,
}

impl Fallback for Recorded {
    fn g2p(&self, tk: &MToken) -> anyhow::Result<(Option<String>, Option<i32>)> {
        Ok(match self.map.get(&tk.text) {
            Some(Some(p)) => (Some(p.clone()), Some(2)),
            Some(None) => (None, None),
            None => {
                self.missing.borrow_mut().push(tk.text.clone());
                (None, None)
            }
        })
    }
}

fn segment_inputs(seg: &serde_json::Value) -> (Vec<SpacyToken>, Recorded) {
    let spacy = seg["spacy"].as_array().unwrap().iter().map(|t| SpacyToken { text: t[0].as_str().unwrap().into(), ws: t[1].as_str().unwrap().into(), tag: t[2].as_str().unwrap().into() }).collect();
    let map = seg["fallback"].as_array().unwrap().iter().map(|c| (c[0].as_str().unwrap().to_string(), c[1].as_str().map(String::from))).collect();
    (spacy, Recorded { map, missing: RefCell::new(vec![]) })
}

fn lexicon(british: bool) -> Lexicon {
    Lexicon::load(&support::assets().join(kokoro_frontend::LEXICON_SUBDIR), british).unwrap()
}

#[test]
fn g2p_matches_reference_given_reference_tokens() {
    let lex = lexicon(false);
    for name in ["edge_cases", "alice_ch1-3", "modern", "fuzz"] {
        let (mut n, mut bad) = (0, vec![]);
        for r in support::reference(name) {
            // seam inputs exist only for single-segment lines without link features (the oracle
            // records spaCy over preprocessed text; features need the full pipeline)
            let segs = r["segments"].as_array().cloned().unwrap_or_default();
            if r.get("error").is_some() || segs.len() != 1 || r["text"].as_str().unwrap().contains("](") {
                continue;
            }
            let seg = &segs[0];
            n += 1;
            let (spacy, fb) = segment_inputs(seg);
            let (ps, mut toks) = g2p(&lex, &spacy, Some(&fb), "").unwrap();
            let chunks: Vec<(String, String)> = en_tokenize(&mut toks).into_iter().map(|(g, p)| (g, p.chars().take(510).collect())).collect();
            let want: Vec<(String, String)> = r["chunks"].as_array().unwrap().iter().map(|c| (c["graphemes"].as_str().unwrap().into(), c["phonemes"].as_str().unwrap().into())).collect();
            let mut why = vec![];
            if ps != seg["phonemes"].as_str().unwrap() {
                why.push(format!("phonemes\n   got  {ps}\n   want {}", seg["phonemes"]));
            }
            if chunks != want {
                why.push("chunks differ".into());
            }
            if !fb.missing.borrow().is_empty() {
                why.push(format!("unexpected fallback on {:?}", fb.missing.borrow()));
            }
            if !why.is_empty() {
                bad.push(format!("line {}: {}", r["line"], why.join("; ")));
            }
        }
        println!("{name}: {}/{n} single-segment lines exact given reference spaCy tokens + fallback outputs", n - bad.len());
        for b in bad.iter().take(10) {
            println!("  {b}");
        }
        assert!(n > 0);
        assert!(bad.is_empty());
    }
}

/// The comparator must fail under deliberate perturbation: flattened POS tags, no fallback, and the
/// British lexicon each have to produce mismatches on Alice.
#[test]
fn g2p_negative_controls_are_detected() {
    let (us, gb) = (lexicon(false), lexicon(true));
    let (mut tag_diff, mut nofb_diff, mut gb_diff, mut n) = (0, 0, 0, 0);
    for r in support::reference("alice_ch1-3") {
        let seg = &r["segments"][0];
        let want = seg["phonemes"].as_str().unwrap();
        let (spacy, fb) = segment_inputs(seg);
        let flat: Vec<SpacyToken> = spacy.iter().map(|t| SpacyToken { tag: "NN".into(), ..t.clone() }).collect();
        n += 1;
        tag_diff += (g2p(&us, &flat, Some(&fb), "").unwrap().0 != want) as usize;
        nofb_diff += (g2p(&us, &spacy, None, "").unwrap().0 != want) as usize;
        gb_diff += (g2p(&gb, &spacy, Some(&fb), "").unwrap().0 != want) as usize;
    }
    println!("mismatching lines of {n}: flattened tags {tag_diff}, no fallback {nofb_diff}, british lexicon {gb_diff}");
    assert!(tag_diff > 0 && nofb_diff > 0 && gb_diff > 0, "a perturbation went undetected");
}
