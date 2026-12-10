//! Native English text frontend for Kokoro-82M: text -> the exact (graphemes, phonemes) chunks and
//! token ids that upstream `KPipeline(lang_code='a')` produces (kokoro 0.9.4, misaki 0.9.4,
//! spaCy en_core_web_sm 3.8.0, eSpeak NG fallback).
//!
//! Derived from the frontend of mdenil/kokoro-rust (Apache-2.0); see NOTICE. The spaCy tokenizer +
//! tok2vec/tagger network run natively on the CPU; eSpeak NG (GPL-3.0-or-later) is loaded at
//! runtime with dlopen from a separate installation and is never linked or bundled.
//!
//! ```no_run
//! use kokoro_frontend::{Frontend, FrontendConfig};
//! let fe = Frontend::new(&FrontendConfig::new("fixtures/frontend"))?;
//! for chunk in fe.phonemize("Hello, world!")? {
//!     let ids = kokoro_frontend::tokens(&chunk.phonemes);
//!     println!("{} -> {} ({} ids)", chunk.graphemes, chunk.phonemes, ids.len());
//! }
//! # Ok::<(), anyhow::Error>(())
//! ```

#[allow(unsafe_code)]
pub mod espeak;
pub mod g2p;
pub mod lexicon;
pub mod num2words;
mod pipeline;
pub mod pystr;
#[rustfmt::skip]
mod pyunicode;
pub mod spacy_tag;
pub mod spacy_tok;
pub mod st;

pub use pipeline::{Frontend, LEXICON_SUBDIR, SPACY_SUBDIR};
use std::path::PathBuf;

/// What to do with a word that neither the lexicon nor eSpeak NG can pronounce.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Unresolved {
    /// Upstream behaviour: the word gets no phonemes and is silently left out of the audio.
    #[default]
    Drop,
    /// Fail the line ("unresolved word ..."), so no word is ever silently dropped.
    Error,
}

/// What to do with a chunk longer than 510 phonemes (a run with no punctuation to split at).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Oversize {
    /// Upstream behaviour (KPipeline.__call__): keep the first 510 phonemes.
    #[default]
    Truncate,
    /// Fail the line.
    Error,
}

#[derive(Clone, Debug)]
pub struct FrontendConfig {
    /// Directory with `misaki-0.9.4/` and `spacy-en_core_web_sm-3.8.0/`
    /// (produced by scripts/frontend/prepare_assets.sh; default `fixtures/frontend`).
    pub assets_dir: PathBuf,
    /// libespeak-ng shared library. None: `KOKORO_ESPEAK_LIB`, then Homebrew / MacPorts
    /// locations, then the dynamic loader's search (`espeak::DEFAULT_LIBRARIES`).
    pub espeak_lib: Option<PathBuf>,
    /// `espeak-ng-data` directory (or its parent). None: `KOKORO_ESPEAK_DATA`, then the
    /// library's compiled-in default location.
    pub espeak_data: Option<PathBuf>,
    /// Words without any pronunciation (default: drop silently, as upstream).
    pub unresolved: Unresolved,
    /// Chunks over 510 phonemes (default: truncate, as upstream).
    pub oversize: Oversize,
}

impl FrontendConfig {
    pub fn new(assets_dir: impl Into<PathBuf>) -> Self {
        Self { assets_dir: assets_dir.into(), espeak_lib: None, espeak_data: None, unresolved: Unresolved::Drop, oversize: Oversize::Truncate }
    }
}

impl Default for FrontendConfig {
    fn default() -> Self {
        Self::new("fixtures/frontend")
    }
}

/// One model call: the text it covers and its phoneme string (at most 510 phonemes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub graphemes: String,
    pub phonemes: String,
}

/// Kokoro-82M vocabulary (config.json `vocab`, hexgrad/Kokoro-82M f3ff3571): phoneme -> token id.
pub static VOCAB: &[(char, i32)] = &[
    (';', 1), (':', 2), (',', 3), ('.', 4), ('!', 5), ('?', 6), ('\u{2014}', 9), ('\u{2026}', 10), ('"', 11), ('(', 12),
    (')', 13), ('\u{201c}', 14), ('\u{201d}', 15), (' ', 16), ('\u{303}', 17), ('\u{2a3}', 18), ('\u{2a5}', 19), ('\u{2a6}', 20), ('\u{2a8}', 21), ('\u{1d5d}', 22),
    ('\u{ab67}', 23), ('A', 24), ('I', 25), ('O', 31), ('Q', 33), ('S', 35), ('T', 36), ('W', 39), ('Y', 41), ('\u{1d4a}', 42),
    ('a', 43), ('b', 44), ('c', 45), ('d', 46), ('e', 47), ('f', 48), ('h', 50), ('i', 51), ('j', 52), ('k', 53),
    ('l', 54), ('m', 55), ('n', 56), ('o', 57), ('p', 58), ('q', 59), ('r', 60), ('s', 61), ('t', 62), ('u', 63),
    ('v', 64), ('w', 65), ('x', 66), ('y', 67), ('z', 68), ('\u{251}', 69), ('\u{250}', 70), ('\u{252}', 71), ('\u{e6}', 72), ('\u{3b2}', 75),
    ('\u{254}', 76), ('\u{255}', 77), ('\u{e7}', 78), ('\u{256}', 80), ('\u{f0}', 81), ('\u{2a4}', 82), ('\u{259}', 83), ('\u{25a}', 85), ('\u{25b}', 86), ('\u{25c}', 87),
    ('\u{25f}', 90), ('\u{261}', 92), ('\u{265}', 99), ('\u{268}', 101), ('\u{26a}', 102), ('\u{29d}', 103), ('\u{26f}', 110), ('\u{270}', 111), ('\u{14b}', 112), ('\u{273}', 113),
    ('\u{272}', 114), ('\u{274}', 115), ('\u{f8}', 116), ('\u{278}', 118), ('\u{3b8}', 119), ('\u{153}', 120), ('\u{279}', 123), ('\u{27e}', 125), ('\u{27b}', 126), ('\u{281}', 128),
    ('\u{27d}', 129), ('\u{282}', 130), ('\u{283}', 131), ('\u{288}', 132), ('\u{2a7}', 133), ('\u{28a}', 135), ('\u{28b}', 136), ('\u{28c}', 138), ('\u{263}', 139), ('\u{264}', 140),
    ('\u{3c7}', 142), ('\u{28e}', 143), ('\u{292}', 147), ('\u{294}', 148), ('\u{2c8}', 156), ('\u{2cc}', 157), ('\u{2d0}', 158), ('\u{2b0}', 162), ('\u{2b2}', 164), ('\u{2193}', 169),
    ('\u{2192}', 171), ('\u{2197}', 172), ('\u{2198}', 173), ('\u{1d7b}', 177),
];

/// Kokoro vocab: phoneme string -> token ids, without the leading/trailing 0 pad. Symbols not in
/// the vocabulary are dropped, as upstream KModel.forward does.
pub fn tokens(phonemes: &str) -> Vec<i32> {
    static MAP: std::sync::OnceLock<std::collections::HashMap<char, i32>> = std::sync::OnceLock::new();
    let map = MAP.get_or_init(|| VOCAB.iter().copied().collect());
    phonemes.chars().filter_map(|c| map.get(&c).copied()).collect()
}

/// misaki MToken (token.py) with the `_` underscore fields flattened.
#[derive(Clone, Debug, Default)]
pub struct MToken {
    pub text: String,
    pub tag: String,
    pub whitespace: String,
    pub phonemes: Option<String>,
    pub rating: Option<i32>,
    pub is_head: bool,
    pub alias: Option<String>,
    pub stress: Option<f64>,
    pub currency: Option<String>,
    pub num_flags: String,
    pub prespace: bool,
}

/// One spaCy token as the frontend consumes it (text, trailing whitespace, fine-grained tag).
#[derive(Clone, Debug)]
pub struct SpacyToken {
    pub text: String,
    pub ws: String,
    pub tag: String,
}

#[cfg(test)]
mod tests {
    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn frontend_is_send_sync() {
        assert_send_sync::<super::Frontend>();
    }

    #[test]
    fn tokens_drop_unknown_symbols() {
        assert_eq!(super::VOCAB.len(), 114);
        assert_eq!(super::tokens("hə"), vec![50, 83]);
        assert_eq!(super::tokens("a#b"), vec![43, 44]);
        assert_eq!(super::tokens("\u{303}"), vec![17]);
    }
}
