"""Per-line f16 vs f32 of two Rust CLI runs with the same seed (bench/out/rust_corpus{,_f16}.wav +
.jsonl, written by bench/equivalence.sh), with oracle/audio_compare. Checks identical durations and
lengths; writes the metric distributions.

  oracle/.venv/bin/python bench/compare_f16_f32.py . bench/results/equivalence_f16_vs_f32.json
"""
import json, sys, pathlib, statistics
import numpy as np, soundfile as sf
ROOT = pathlib.Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "oracle"))
import audio_compare
def rows(p): return [json.loads(l) for l in open(p) if l.strip()]
a_rows, b_rows = rows(ROOT/"bench/out/rust_corpus.jsonl"), rows(ROOT/"bench/out/rust_corpus_f16.jsonl")
la = [sum(c["samples"] for c in r["chunks"]) for r in a_rows]; lb = [sum(c["samples"] for c in r["chunks"]) for r in b_rows]
assert la == lb, "line lengths differ"
durs_equal = all(ca["pred_dur"] == cb["pred_dur"] for ra, rb in zip(a_rows, b_rows) for ca, cb in zip(ra["chunks"], rb["chunks"]))
a, _ = sf.read(ROOT/"bench/out/rust_corpus.wav", dtype="float32"); b, _ = sf.read(ROOT/"bench/out/rust_corpus_f16.wav", dtype="float32")
assert len(a) == len(b) == sum(la)
idx = np.cumsum([0] + la)
keys = ["mel_db_median", "mel_db_p95", "mel_db_max", "gspec_mean_abs_db", "snr_db", "corr"]
vals = {k: [] for k in keys}
for i in range(len(la)):
    if la[i] == 0: continue
    r = audio_compare.compare(a[idx[i]:idx[i+1]], b[idx[i]:idx[i+1]])
    for k in keys:
        if r.get(k) is not None: vals[k].append(r[k])
def d(x):
    x = sorted(x); return {"n": len(x), "median": statistics.median(x), "p05": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)), "min": x[0], "max": x[-1]}
out = {"lines_equal_length": True, "pred_dur_equal": durs_equal, "total_samples": int(len(a)), "f16_vs_f32": {k: d(v) for k, v in vals.items()}}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k in keys: print(k, {kk: round(vv, 4) for kk, vv in out["f16_vs_f32"][k].items()})
print("pred_dur equal:", durs_equal, "samples:", len(a))
