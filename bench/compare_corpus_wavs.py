"""Per-line comparison of two whole-corpus WAVs (one WAV = all lines joined, as the baselines write).

Line boundaries come from a phoneme dump written by `baseline_torch.py --dump-phonemes`
(per line: chunks[].samples). `--lens-a` gives A's boundaries; `--lens-b` gives B's (default: the
same as A's, which is only valid when B's durations are identical — checked by the total length).
Each line pair is compared with oracle/audio_compare.compare (with DTW when lengths differ).

  oracle/.venv/bin/python bench/compare_corpus_wavs.py A.wav B.wav --lens-a bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl
"""
import argparse
import json
import pathlib
import statistics
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "oracle"))
import audio_compare  # noqa: E402


def line_lengths(path):
    out = []
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        out.append(sum(c["samples"] for c in r["chunks"]))
    return out


def split(x, lens):
    if sum(lens) != len(x):
        raise SystemExit(f"line lengths sum to {sum(lens)} but the WAV has {len(x)} samples")
    idx = np.cumsum([0] + lens)
    return [x[idx[i]:idx[i + 1]] for i in range(len(lens))]


def summarize(rows):
    def col(k):
        return [r[k] for r in rows if r.get(k) is not None and r[k] != float("inf")]
    s = {"lines": len(rows), "length_mismatches": sum(r["len_diff"] != 0 for r in rows)}
    for k in ("corr", "snr_db", "gspec_mean_abs_db", "mel_db_median", "mel_db_p95", "mel_db_max", "mel_dtw_db_median"):
        v = col(k)
        if v:
            s[f"{k}_median"] = statistics.median(v)
            s[f"{k}_worst"] = min(v) if k in ("corr", "snr_db") else max(v)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--lens-a", required=True)
    ap.add_argument("--lens-b")
    ap.add_argument("--out", help="write per-line JSON here")
    ap.add_argument("--dtw", action="store_true", help="DTW for every line (always on for lines whose lengths differ)")
    args = ap.parse_args()
    a, _ = audio_compare.load_wav(args.a)
    b, _ = audio_compare.load_wav(args.b)
    la = line_lengths(args.lens_a)
    lb = line_lengths(args.lens_b) if args.lens_b else la
    rows = []
    for i, (x, y) in enumerate(zip(split(a, la), split(b, lb))):
        if len(x) == 0 and len(y) == 0:
            continue
        r = audio_compare.compare(x, y, dtw=args.dtw or len(x) != len(y))
        r["line"] = i
        rows.append(r)
    s = summarize(rows)
    print(json.dumps(s, indent=1))
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps({"a": args.a, "b": args.b, "summary": s, "lines": rows}))


if __name__ == "__main__":
    sys.exit(main())
