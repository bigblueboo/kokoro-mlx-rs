//! Shared helpers for the frontend tests: repo paths, the reference eSpeak NG copy, fixture loading.
//! Missing fixtures are a test FAILURE (never a silent pass): run scripts/frontend/prepare_assets.sh,
//! oracle/frontend/gen_reference.py and oracle/frontend/gen_unit_fixtures.py first.
#![allow(dead_code)]

use kokoro_frontend::{Frontend, FrontendConfig};
use std::path::PathBuf;
use std::sync::OnceLock;

pub fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

pub fn assets() -> PathBuf {
    root().join("fixtures/frontend")
}

/// The eSpeak NG 1.52.0 that upstream actually uses (espeakng-loader 0.2.4 in the reference venv);
/// overridable with KOKORO_ESPEAK_LIB / KOKORO_ESPEAK_DATA.
pub fn espeak_reference() -> (PathBuf, PathBuf) {
    let base = root().join("oracle/.venv/lib/python3.12/site-packages/espeakng_loader");
    let lib = std::env::var_os("KOKORO_ESPEAK_LIB").map(PathBuf::from).unwrap_or_else(|| base.join("libespeak-ng.dylib"));
    let data = std::env::var_os("KOKORO_ESPEAK_DATA").map(PathBuf::from).unwrap_or_else(|| base.join("espeak-ng-data"));
    assert!(lib.is_file(), "reference eSpeak NG library missing: {} — NOT a pass", lib.display());
    (lib, data)
}

pub fn reference_config() -> FrontendConfig {
    let (lib, data) = espeak_reference();
    FrontendConfig { espeak_lib: Some(lib), espeak_data: Some(data), ..FrontendConfig::new(assets()) }
}

/// One shared frontend (upstream-default policies, reference eSpeak NG).
pub fn frontend() -> &'static Frontend {
    static FE: OnceLock<Frontend> = OnceLock::new();
    FE.get_or_init(|| Frontend::new(&reference_config()).expect("frontend assets — missing is NOT a pass"))
}

pub fn load_jsonl(rel: &str) -> Vec<serde_json::Value> {
    let path = root().join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e} — fixture missing is NOT a pass", path.display()));
    assert!(text.ends_with('\n'), "{}: truncated (no final newline)", path.display());
    text.lines().map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{}: bad JSON: {e}", path.display()))).collect()
}

/// Reference records of a corpus (fixtures/frontend/reference/<name>.jsonl), meta record checked
/// and removed; line numbers must be exactly 1..=N.
pub fn reference(name: &str) -> Vec<serde_json::Value> {
    let mut recs = load_jsonl(&format!("fixtures/frontend/reference/{name}.jsonl"));
    let meta = recs.remove(0);
    let n = meta["meta"]["lines"].as_u64().expect("meta record") as usize;
    assert_eq!(recs.len(), n, "{name}: record count != meta lines");
    for (i, r) in recs.iter().enumerate() {
        assert_eq!(r["line"].as_u64(), Some(i as u64 + 1), "{name}: line numbering");
    }
    // the input file must still be the one the fixture was generated from
    let input = root().join(meta["meta"]["input"].as_str().unwrap());
    let bytes = std::fs::read(&input).unwrap_or_else(|e| panic!("{}: {e}", input.display()));
    assert_eq!(sha256_hex(&bytes), meta["meta"]["input_sha256"].as_str().unwrap(), "{name}: corpus changed since the reference was generated");
    recs
}

pub fn sha256_hex(b: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

pub const CORPORA: [&str; 6] = ["edge_cases", "link_features", "alice_ch1-3", "modern", "fuzz", "soup"];
