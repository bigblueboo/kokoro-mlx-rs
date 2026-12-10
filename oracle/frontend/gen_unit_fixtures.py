"""Unit-level oracle fixtures for the native frontend's component tests (fixtures/frontend/unit/):

  pystr_unicode.json      exhaustive Python str semantics of the reference interpreter (isalpha / isdigit
                          + numeric value / isspace / isupper, lower / upper / title maps, Final_Sigma)
  num2words.jsonl         ["cardinal"|"ordinal"|"year"|"float", input, num2words output] as misaki calls it
  espeak_synthetic.jsonl  misaki EspeakFallback on hard single tokens (+ the raw phonemizer output)
  spacy_<corpus>.jsonl    per line: misaki-preprocessed text, spaCy tokens (text, ws, norm, shape, tag,
                          feature ids) -- the tokenizer/tagger parity target
  spacy_<corpus>.safetensors  per line: tok2vec output "l<n>.tensor" [T, 96] and tagger scores "l<n>.scores"

Usage: oracle/.venv/bin/python oracle/frontend/gen_unit_fixtures.py
(Adapted from oracle/{pystr_oracle,spacy_oracle,espeak_oracle}.py of mdenil/kokoro-rust, Apache-2.0.)
"""
import json
import os
import pathlib
import random
import sys
import unicodedata

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "fixtures/frontend/unit"
SPACY_CORPORA = {
    "edge_cases": ROOT / "oracle/frontend/corpora/edge_cases.txt",
    "alice_ch1-3": ROOT / "bench/corpus_alice_ch1-3.txt",
    "modern": ROOT / "oracle/frontend/corpora/modern.txt",
}
ESPEAK_CASES = [
    "Kokoro", "U.S.A.", "U.S.A", "...", "…", "(hello)", "hello)", "(hello", "a,b", "a, b", "!!", "?!",
    "“quoted”", "\"quoted\"", "x—y—z", "—", "it!—That", "can;—but", "e.g.", "i.e.,", "Dr.", "St.John",
    "naïve", "café", "Ångström", "Zoë", "ﬁnance", "Ⅻ", "123", "3.14", "1,000", "10:30", "50%", "$5",
    "#hashtag", "@user", "foo_bar", "foo-bar", "foo/bar", "a&b", "C++", "x²", "½", "WWII", "NASA",
    "Llanfairpwllgwyngyll", "Tchaikovsky", "Nguyen", "Xiaoming", "Dvořák", "Łódź", "Ōsaka", "日本",
    "Привет", "hello world", "  spaced  ", "[bracket]", "{brace}", "«guillemets»", "¡Hola!", "¿Qué?",
    "a;b:c", "end.", ".start", "mid.dle", "tab\there", "x", "zzz", "hmm", "brrr", "shh", "pfft",
    "psst", "tsk", "mmhmm", "uh-huh", "ok", "OK", "ok.", "O'Brien", "rock'n'roll", "’tis", "y’all",
]


def pystr_table():
    def ranges(pred):
        out, start = [], None
        for cp in range(0x110000):
            ok = not (0xD800 <= cp <= 0xDFFF) and pred(chr(cp))
            if ok and start is None:
                start = cp
            elif not ok and start is not None:
                out.append([start, cp - 1])
                start = None
        if start is not None:
            out.append([start, 0x10FFFF])
        return out

    def mapping(f):
        return {str(cp): f(chr(cp)) for cp in range(0x110000) if not (0xD800 <= cp <= 0xDFFF) and f(chr(cp)) != chr(cp)}
    digits = {str(cp): int(unicodedata.numeric(chr(cp))) for cp in range(0x110000)
              if not (0xD800 <= cp <= 0xDFFF) and chr(cp).isdigit()}
    return {
        "python": sys.version.split()[0], "unicodedata": unicodedata.unidata_version,
        "isalpha": ranges(str.isalpha), "isdigit": digits, "isspace": ranges(str.isspace),
        "isupper": ranges(str.isupper), "lower": mapping(str.lower), "upper": mapping(str.upper),
        "title": mapping(str.title),
        "sigma_cased": ranges(lambda c: ("AΣ" + c).lower()[1] == "σ"),
        "sigma_ignorable": ranges(lambda c: ("AΣ" + c + "A").lower()[1] == "σ" and ("AΣ" + c).lower()[1] != "σ"),
    }


def num2words_rows():
    from num2words import num2words
    r = random.Random(7)
    ints = list(range(0, 2101)) + [10 ** k for k in range(3, 22)] + [10 ** k + 1 for k in range(3, 22)]
    ints += [r.randrange(10 ** r.randrange(2, 22)) for _ in range(6000)]
    rows = []
    for n in ints:
        rows.append(["cardinal", str(n), num2words(n)])
        rows.append(["cardinal", str(-n), num2words(-n)])
        rows.append(["ordinal", str(n), num2words(n, to="ordinal")])
    for y in list(range(1, 10000)) + [-r.randrange(1, 3000) for _ in range(200)]:
        rows.append(["year", str(y), num2words(y, to="year")])
    floats = set()
    for _ in range(4000):
        a = r.randrange(0, 10 ** r.randrange(1, 9))
        b = "".join(r.choice("0123456789") for _ in range(r.randrange(1, 5)))
        floats.add(f"{a}.{b}")
    floats |= {"0.5", "3.14", "12.50", "1.05", "0.001", "100.0", "2.675", "1e3", "0.1", "0.3", "9.99", "123456.789"}
    for f in sorted(floats):
        rows.append(["float", f, num2words(float(f))])
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pystr_unicode.json").write_text(json.dumps(pystr_table(), ensure_ascii=False, sort_keys=True))
    rows = num2words_rows()
    with open(OUT / "num2words.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("num2words rows", len(rows))

    from misaki import en, espeak
    fb = espeak.EspeakFallback(british=False)
    with open(OUT / "espeak_synthetic.jsonl", "w", encoding="utf-8") as out:
        for text in ESPEAK_CASES:
            ps, rating = fb(en.MToken(text=text, tag="NN", whitespace=""))
            raw = fb.backend.phonemize([text])
            out.write(json.dumps({"text": text, "phonemes": ps, "rating": rating, "phonemize": raw}, ensure_ascii=False) + "\n")
    print("espeak cases", len(ESPEAK_CASES))

    import numpy as np
    import spacy
    from safetensors.numpy import save_file
    nlp = spacy.load("en_core_web_sm", enable=["tok2vec", "tagger"])
    tagger = nlp.get_pipe("tagger")
    for name, src in SPACY_CORPORA.items():
        lines = src.read_text(encoding="utf-8").split("\n")
        if lines and lines[-1] == "":
            lines.pop()
        tensors = {}
        with open(OUT / f"spacy_{name}.jsonl", "w", encoding="utf-8") as out:
            for no, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                text, _, _ = en.G2P.preprocess(line)
                doc = nlp(text)
                scores = tagger.model.predict([doc])[0]
                ids = doc.to_array(["NORM", "PREFIX", "SUFFIX", "SHAPE", "SPACY", "IS_SPACE"]).astype(np.uint64)
                toks = [{"ids": [int(x) for x in ids[i]], "text": t.text, "ws": t.whitespace_, "norm": t.norm_,
                         "shape": t.shape_, "tag": t.tag_} for i, t in enumerate(doc)]
                out.write(json.dumps({"line": no, "text": text, "tokens": toks}, ensure_ascii=False) + "\n")
                tensors[f"l{no}.tensor"] = np.ascontiguousarray(doc.tensor, dtype=np.float32)
                tensors[f"l{no}.scores"] = np.ascontiguousarray(scores, dtype=np.float32)
        save_file(tensors, str(OUT / f"spacy_{name}.safetensors"))
        print(f"spacy {name}: {len(tensors) // 2} lines")


if __name__ == "__main__":
    main()
