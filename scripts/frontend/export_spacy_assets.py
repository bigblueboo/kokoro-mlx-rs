"""Export the tokenizer data, lexeme norms and tok2vec + tagger weights of spaCy's en_core_web_sm 3.8.0
model, plus spaCy's base norm exceptions, into the directory the native frontend reads
(fixtures/frontend/spacy-en_core_web_sm-3.8.0/). Data only; the Rust frontend implements the algorithms.

Derived from scripts/export_spacy_assets.py of mdenil/kokoro-rust (Apache-2.0). Changes: the
version pins are those of this repo's reference venv (oracle/.venv: spaCy 3.8.18, thinc 8.3.14,
numpy 2.5.5) instead of spaCy 3.8.14 / thinc 8.3.13 / numpy 2.4.6; the model wheel
(en_core_web_sm 3.8.0) is the same. The output is byte-identical to the 3.8.14 export (the pinned
hashes in scripts/frontend/prepare_assets.sh are Misha Denil's, and they verify).

    oracle/.venv/bin/python scripts/frontend/export_spacy_assets.py <output-dir>
"""
import importlib.metadata
import json
import pathlib
import sys

PINS = {"spacy": "3.8.18", "en_core_web_sm": "3.8.0", "thinc": "8.3.14", "safetensors": "0.8.0"}


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: export_spacy_assets.py <output-dir>")
    for pkg, want in PINS.items():
        got = importlib.metadata.version(pkg)
        if got != want:
            print(f"warning: {pkg} {got} is installed; this export was verified with {pkg}=={want}", file=sys.stderr)
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import spacy
    import spacy.lang.norm_exceptions
    from safetensors.numpy import save_file
    from spacy import symbols
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    tok = nlp.tokenizer
    data = {
        "prefix": tok.prefix_search.__self__.pattern if tok.prefix_search else None,
        "suffix": tok.suffix_search.__self__.pattern if tok.suffix_search else None,
        "infix": tok.infix_finditer.__self__.pattern if tok.infix_finditer else None,
        "token_match": tok.token_match.__self__.pattern if tok.token_match else None,
        "url_match": tok.url_match.__self__.pattern if tok.url_match else None,
        "faster_heuristics": tok.faster_heuristics,
        "rules": {k: [{"ORTH": s.get(65, s.get("ORTH")), "NORM": s.get(67, s.get("NORM"))} for s in v] for k, v in tok.rules.items()},
    }
    # rules use int attr ids 65 (ORTH) / 67 (NORM) or strings
    (out / "tokenizer.json").write_text(json.dumps(data, ensure_ascii=False))
    tables = {name: dict(nlp.vocab.lookups.get_table(name)) for name in nlp.vocab.lookups.tables}
    (out / "lookups.json").write_text(json.dumps({k: {str(a): b for a, b in v.items()} for k, v in tables.items()}, ensure_ascii=False))
    # StringStore.add returns the symbol id (not the string hash) for strings in SYMBOLS_BY_STR
    (out / "symbols.json").write_text(json.dumps({k: int(v) for k, v in symbols.IDS.items()}, ensure_ascii=False, sort_keys=True))
    # spaCy's language-independent norm exceptions (lexeme NORM fallback)
    (out / "base_norms.json").write_text(json.dumps(spacy.lang.norm_exceptions.BASE_NORMS, ensure_ascii=False))
    tagger = nlp.get_pipe("tagger")
    tok2vec = nlp.get_pipe("tok2vec")
    arrays, nodes = {}, []
    for label, model in (("tok2vec", tok2vec.model), ("tagger", tagger.model)):
        for i, node in enumerate(model.walk()):
            info = {"model": label, "i": i, "name": node.name, "id": node.id,
                    "dims": {d: node.maybe_get_dim(d) for d in node.dim_names},
                    "attrs": {k: (v if isinstance(v, (int, float, str, bool, list)) or v is None else repr(v)) for k, v in node.attrs.items()},
                    "params": []}
            for p in node.param_names:
                if node.has_param(p):
                    key = f"{label}.{i}.{node.name}.{p}"
                    arrays[key] = np.ascontiguousarray(node.get_param(p)).astype(np.float32)
                    info["params"].append({"name": p, "key": key, "shape": list(arrays[key].shape)})
            nodes.append(info)
    save_file(arrays, str(out / "tagger_weights.safetensors"))
    (out / "model_structure.json").write_text(json.dumps({"labels": list(tagger.labels), "nodes": nodes}, indent=1, default=str))
    print(f"exported {len(data['rules'])} tokenizer rules, {len(tables)} lookup tables, {len(arrays)} weight arrays, "
          f"{len(tagger.labels)} tags -> {out}")


if __name__ == "__main__":
    main()
