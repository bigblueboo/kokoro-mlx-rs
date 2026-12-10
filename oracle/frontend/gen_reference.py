"""Reference oracle for the native English frontend: run the REAL upstream KPipeline(lang_code='a')
text path (kokoro 0.9.4 + misaki 0.9.4 + spaCy en_core_web_sm 3.8.0 + espeakng-loader's eSpeak NG
1.52.0) on each corpus line and record exactly what it would feed the model.

Per input line (one KPipeline call per line; blank lines are recorded as blank):
  chunks    [{graphemes, phonemes, ids}] from `KPipeline.__call__(line, model=False)` -- the same
            generator that synthesizes audio, incl. the r'\\n+' split, en_tokenize chunking and the
            510-phoneme truncation; ids = [vocab[p] for p in phonemes if p in vocab] (KModel.forward,
            without the leading/trailing 0)
  error     "<ExceptionClass>: <message>" when upstream raises on the line (then chunks = [])
  segments  diagnostics per g2p call: misaki's phoneme string, the raw spaCy tokens (text, ws, tag),
            every eSpeak NG fallback call (text -> phonemes), and the words upstream silently dropped
Output: fixtures/frontend/reference/<name>.jsonl, first record {"meta": ...}.

Usage: oracle/.venv/bin/python oracle/frontend/gen_reference.py [corpus-name ...]
(Adapted from oracle/frontend_oracle.py of mdenil/kokoro-rust, Apache-2.0.)
"""
import hashlib
import importlib.metadata as md
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
CORPORA = {
    "edge_cases": ROOT / "oracle/frontend/corpora/edge_cases.txt",
    "link_features": ROOT / "oracle/frontend/corpora/link_features.txt",
    "alice_ch1-3": ROOT / "bench/corpus_alice_ch1-3.txt",
    "modern": ROOT / "oracle/frontend/corpora/modern.txt",
    "fuzz": ROOT / "oracle/frontend/corpora/fuzz.txt",
    "soup": ROOT / "oracle/frontend/corpora/soup.txt",
}
OUT = ROOT / "fixtures/frontend/reference"
PKGS = ["kokoro", "misaki", "spacy", "thinc", "en_core_web_sm", "espeakng-loader", "phonemizer-fork", "num2words", "numpy", "torch"]


def sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def dropped(tokens):
    """Words upstream leaves without any phoneme letter (silently missing from the audio)."""
    return [t.text for t in tokens
            if any(c.isalnum() for c in t.text) and (t._.rating if t._ else None) != 5
            and not any(c.isalpha() for c in (t.phonemes or ""))]


def main():
    names = sys.argv[1:] or list(CORPORA)
    import espeakng_loader
    from kokoro.pipeline import KPipeline
    from misaki import en
    vocab = json.loads((ROOT / "fixtures/config.json").read_text())["vocab"]
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=False)
    g2p = pipe.g2p
    segs = []
    real_fallback = g2p.fallback

    def fallback(tk):
        ps, rating = real_fallback(tk)
        if segs:
            segs[-1]["fallback"].append([tk.text, ps])
        return ps, rating
    g2p.fallback = fallback

    class Recorder:
        """Stands in for pipe.g2p: records each segment's g2p result, then returns it unchanged."""
        def __call__(self, text):
            seg = {"text": text, "fallback": []}
            segs.append(seg)
            ptext, _, _ = en.G2P.preprocess(text)
            seg["spacy"] = [[t.text, t.whitespace_, t.tag_] for t in g2p.nlp(ptext)]
            ps, tokens = g2p(text)
            seg["phonemes"] = ps
            seg["dropped"] = dropped(tokens)
            return ps, tokens
    pipe.g2p = Recorder()

    OUT.mkdir(parents=True, exist_ok=True)
    meta_common = {
        "python": sys.version.split()[0],
        "versions": {p: md.version(p) for p in PKGS},
        "espeak_library": espeakng_loader.get_library_path(),
        "espeak_library_sha256": sha256(espeakng_loader.get_library_path()),
        "espeak_version": ".".join(map(str, real_fallback.backend.version())),
        "lexicon_sha256": {f: sha256(pathlib.Path(en.__file__).parent / "data" / f) for f in ("us_gold.json", "us_silver.json")},
        "config_sha256": sha256(ROOT / "fixtures/config.json"),
    }
    for name in names:
        src = CORPORA[name]
        raw = src.read_bytes()
        lines = raw.decode("utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        t0 = time.time()
        stats = {"lines": 0, "blank": 0, "errors": 0, "chunks": 0, "lines_with_dropped": 0, "fallback_calls": 0}
        dst = OUT / f"{name}.jsonl"
        with open(dst, "w", encoding="utf-8") as out:
            out.write(json.dumps({"meta": {"corpus": name, "input": str(src.relative_to(ROOT)), "input_sha256": hashlib.sha256(raw).hexdigest(),
                                           "lines": len(lines), **meta_common}}, ensure_ascii=False) + "\n")
            for no, line in enumerate(lines, 1):
                stats["lines"] += 1
                rec = {"line": no, "text": line}
                segs.clear()
                if not line.strip():
                    stats["blank"] += 1
                    rec.update(blank=True, chunks=[])
                else:
                    try:
                        rec["chunks"] = [{"graphemes": r.graphemes, "phonemes": r.phonemes,
                                          "ids": [vocab[p] for p in r.phonemes if p in vocab]} for r in pipe(line)]
                    except Exception as e:  # noqa: BLE001 -- upstream fails this line; record how
                        stats["errors"] += 1
                        rec["chunks"] = []
                        rec["error"] = f"{type(e).__name__}: {e}"
                    rec["segments"] = list(segs)
                stats["chunks"] += len(rec["chunks"])
                stats["lines_with_dropped"] += any(s.get("dropped") for s in segs)
                stats["fallback_calls"] += sum(len(s["fallback"]) for s in segs)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"{name}: {stats} in {time.time() - t0:.1f}s -> {dst.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
