//! Native number words vs num2words 0.5.14 as misaki calls it (cardinal / ordinal / year / float),
//! exact strings (oracle/frontend/gen_unit_fixtures.py).
//!
//! (Adapted from tests/frontend_num2words.rs of mdenil/kokoro-rust, Apache-2.0.)
use kokoro_frontend::num2words;

mod support;

#[test]
fn num2words_matches_oracle_exactly() {
    let rows = support::load_jsonl("fixtures/frontend/unit/num2words.jsonl");
    let mut kinds = std::collections::BTreeMap::new();
    let mut bad = vec![];
    for row in &rows {
        let r: Vec<String> = serde_json::from_value(row.clone()).unwrap();
        *kinds.entry(r[0].clone()).or_insert(0usize) += 1;
        let got = match r[0].as_str() {
            "cardinal" => num2words::cardinal(r[1].parse().unwrap()),
            "ordinal" => num2words::ordinal(r[1].parse().unwrap()),
            "year" => num2words::year(r[1].parse().unwrap()),
            "float" => num2words::float_str(&r[1]).unwrap_or_default(),
            k => panic!("unknown kind {k}"),
        };
        if got != r[2] {
            bad.push(format!("{} {}: got {got:?} want {:?}", r[0], r[1], r[2]));
        }
    }
    println!("{} rows {kinds:?}, {} mismatches", rows.len(), bad.len());
    assert_eq!(kinds.len(), 4);
    assert!(bad.is_empty(), "first mismatches: {:#?}", &bad[..bad.len().min(20)]);
}
