"""Whole-pipeline equivalence of the Rust engine against upstream on a corpus (text in, WAV out).

Inputs (written by bench/equivalence.sh):
  --up1 / --up2      two upstream torch-cpu runs with different seeds (WAV + --dump-phonemes jsonl)
  --rust             the Rust CLI run (WAV + --dump-phonemes jsonl)

Checks:
  1. chunking and phonemes: every line's chunk list (phoneme strings) identical to upstream's;
  2. durations: every chunk's pred_dur identical; every line has the same number of samples;
     the total equals --expect-samples;
  3. audio: per-line metrics (oracle/audio_compare.compare: mel distance, G-SPEC, SNR, corr) of
     rust-vs-up1, against upstream's own seed-to-seed floor up2-vs-up1 on the same lines.
     Pass criterion: median over lines of the per-line mel median <= floor median * MEL_RATIO_MAX,
     and the worst line's mel median <= the floor's worst line * MEL_RATIO_MAX.
  4. optional (--asr N): Whisper small.en transcripts of N lines spread over the corpus for both
     engines; WER against the text and between the engines.

Writes --out (JSON) and prints a summary. Exit code 1 if any check fails.
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "oracle"))
sys.path.insert(0, str(ROOT / "bench"))
import audio_compare  # noqa: E402

MEL_RATIO_MAX = 1.10


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def line_lens(rows):
    return [sum(c["samples"] for c in r["chunks"]) for r in rows]


def split(x, lens):
    assert sum(lens) == len(x), (sum(lens), len(x))
    idx = np.cumsum([0] + lens)
    return [x[idx[i]:idx[i + 1]] for i in range(len(lens))]


def dist(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    return {"n": len(xs), "median": statistics.median(xs), "mean": statistics.fmean(xs),
            "p05": float(np.percentile(xs, 5)), "p95": float(np.percentile(xs, 95)),
            "min": xs[0], "max": xs[-1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--up1", required=True, help="upstream WAV (seed A); its .jsonl next to it")
    ap.add_argument("--up2", required=True, help="upstream WAV (seed B)")
    ap.add_argument("--rust", required=True, help="Rust CLI WAV; its .jsonl next to it")
    ap.add_argument("--expect-samples", type=int, default=44_808_600)
    ap.add_argument("--asr", type=int, default=0, help="Whisper check on this many lines (0 = skip)")
    ap.add_argument("--out", default=str(ROOT / "bench/results/equivalence.json"))
    args = ap.parse_args()

    j = lambda w: pathlib.Path(w).with_suffix(".jsonl")
    up1, up2, ru = load_jsonl(j(args.up1)), load_jsonl(j(args.up2)), load_jsonl(j(args.rust))
    fails = []
    res = {"inputs": {"up1": args.up1, "up2": args.up2, "rust": args.rust}, "lines": len(up1)}

    # 1-2: chunks, phonemes, durations, lengths
    assert len(up1) == len(ru) == len(up2), (len(up1), len(ru), len(up2))
    ph_diff, dur_diff, len_diff = [], [], []
    n_chunks = 0
    for a, b in zip(up1, ru):
        pa = [c["phonemes"] for c in a["chunks"]]
        pb = [c["phonemes"] for c in b["chunks"]]
        n_chunks += len(pa)
        if pa != pb:
            ph_diff.append(a["line"])
        else:
            for ca, cb in zip(a["chunks"], b["chunks"]):
                if ca["pred_dur"] != cb["pred_dur"]:
                    dur_diff.append(a["line"])
                    break
        if sum(c["samples"] for c in a["chunks"]) != sum(c["samples"] for c in b["chunks"]):
            len_diff.append(a["line"])
    la, lb, l2 = line_lens(up1), line_lens(ru), line_lens(up2)
    assert la == l2, "the two upstream runs differ in length (should never happen)"
    res["chunks"] = n_chunks
    res["phoneme_mismatch_lines"] = ph_diff
    res["pred_dur_mismatch_lines"] = dur_diff
    res["length_mismatch_lines"] = len_diff
    res["samples_upstream"], res["samples_rust"] = sum(la), sum(lb)
    if ph_diff:
        fails.append(f"phonemes differ on {len(ph_diff)} lines")
    if dur_diff:
        fails.append(f"pred_dur differs on {len(dur_diff)} lines")
    if len_diff:
        fails.append(f"sample counts differ on {len(len_diff)} lines")
    if sum(lb) != args.expect_samples or sum(la) != args.expect_samples:
        fails.append(f"total samples rust {sum(lb)} / upstream {sum(la)} != {args.expect_samples}")

    # 3: audio
    t = time.time()
    a1, _ = audio_compare.load_wav(args.up1)
    a2, _ = audio_compare.load_wav(args.up2)
    ar, _ = audio_compare.load_wav(args.rust)
    s1, s2, sr = split(a1, la), split(a2, la), split(ar, lb)
    rows = []
    for i in range(len(la)):
        if len(s1[i]) == 0:
            continue
        rr = audio_compare.compare(s1[i], sr[i], dtw=len(s1[i]) != len(sr[i]))
        ff = audio_compare.compare(s1[i], s2[i])
        rows.append({"line": i, "rust_vs_up": rr, "up2_vs_up": ff})
    keys = ["mel_db_median", "mel_db_p95", "mel_db_max", "gspec_mean_abs_db", "snr_db", "corr"]
    summ = {}
    for which in ("rust_vs_up", "up2_vs_up"):
        summ[which] = {k: dist([r[which].get(k) for r in rows]) for k in keys}
    # paired: per line, rust-vs-up minus floor
    summ["mel_median_excess_db"] = dist([r["rust_vs_up"]["mel_db_median"] - r["up2_vs_up"]["mel_db_median"] for r in rows])
    summ["lines_rust_mel_median_above_floor_worst"] = sum(
        r["rust_vs_up"]["mel_db_median"] > summ["up2_vs_up"]["mel_db_median"]["max"] for r in rows)
    res["audio"] = summ
    res["audio_compare_s"] = time.time() - t
    rm, fm = summ["rust_vs_up"]["mel_db_median"], summ["up2_vs_up"]["mel_db_median"]
    res["criteria"] = {"mel_ratio_max": MEL_RATIO_MAX,
                       "median_ratio": rm["median"] / fm["median"], "worst_ratio": rm["max"] / fm["max"]}
    if rm["median"] > fm["median"] * MEL_RATIO_MAX:
        fails.append(f"median per-line mel {rm['median']:.3f} dB > {MEL_RATIO_MAX} x floor {fm['median']:.3f} dB")
    if rm["max"] > fm["max"] * MEL_RATIO_MAX:
        fails.append(f"worst line mel median {rm['max']:.3f} dB > {MEL_RATIO_MAX} x floor worst {fm['max']:.3f} dB")

    # 4: ASR
    if args.asr:
        texts = [r["text"] for r in up1]
        cand = [i for i in range(len(la)) if la[i] > 0]
        pick = [cand[int(k * (len(cand) - 1) / max(args.asr - 1, 1))] for k in range(args.asr)]
        asr_rows = []
        try:
            for i in pick:
                tu = audio_compare.transcribe(s1[i])
                tr = audio_compare.transcribe(sr[i])
                asr_rows.append({"line": i, "text": texts[i], "asr_upstream": tu, "asr_rust": tr,
                                 "wer_upstream": audio_compare.wer(texts[i], tu),
                                 "wer_rust": audio_compare.wer(texts[i], tr),
                                 "wer_rust_vs_upstream": audio_compare.wer(tu, tr)})
            def words(s):
                return len(audio_compare._words(s))
            tot = sum(words(r["text"]) for r in asr_rows)
            res["asr"] = {
                "model": audio_compare.DEFAULT_ASR_MODEL, "lines": pick,
                "wer_upstream_vs_text": sum(r["wer_upstream"] * words(r["text"]) for r in asr_rows) / tot,
                "wer_rust_vs_text": sum(r["wer_rust"] * words(r["text"]) for r in asr_rows) / tot,
                "wer_rust_vs_upstream_mean": statistics.fmean(r["wer_rust_vs_upstream"] for r in asr_rows),
                "rows": asr_rows,
            }
        except Exception as e:  # optional check: record why it did not run
            res["asr"] = {"error": f"{type(e).__name__}: {e}", "rows": asr_rows}

    res["per_line"] = [{"line": r["line"],
                        **{f"rust_{k}": r["rust_vs_up"].get(k) for k in keys},
                        **{f"floor_{k}": r["up2_vs_up"].get(k) for k in keys}} for r in rows]
    res["failures"] = fails
    res["pass"] = not fails
    pathlib.Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    short = {k: v for k, v in res.items() if k not in ("per_line",)}
    if "asr" in short:
        short["asr"] = {k: v for k, v in short["asr"].items() if k != "rows"}
    print(json.dumps(short, indent=1, ensure_ascii=False))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
