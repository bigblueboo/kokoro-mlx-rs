#!/usr/bin/env python3
"""Multi-seed distributional check: does our output vary across noise seeds the way upstream's
does, and are our outputs as close to upstream's as upstream's are to each other?

Upstream draws fresh noise on every call, so no single upstream WAV is "the" reference. This
script compares sets of outputs instead.
- 4 upstream seeds and 4 of ours on 30 lines.
- Our runs read upstream's own phoneme dump (``--phonemes``), so chunking and phonemes are
  identical and only the model differs.
- Per line, the log-mel distance (median over frames of the 80-bin RMSE, oracle/audio_compare.py)
  is computed for every pair:
    within_up    6 pairs of upstream seeds
    within_ours  6 pairs of our seeds
    across      16 (upstream seed, our seed) pairs
- Each line contributes the mean over its pairs in each group.
- Two-sided Wilcoxon signed-rank tests over the 30 lines, each pairing two groups line by line:
    across vs within_up       are ours as close to upstream as upstream is to itself?
    within_ours vs within_up  is our seed-to-seed spread the same as upstream's?
- Under "same distribution", the expected differences are 0. A small p-value means a
  difference in either direction.

    bench/multiseed.sh   (generates the WAVs through `heavy`, then runs this)
"""
import argparse
import itertools
import json
import pathlib
import statistics
import sys

import numpy as np
from scipy.stats import wilcoxon

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "oracle"))
sys.path.insert(0, str(ROOT / "bench"))
import audio_compare  # noqa: E402
from equivalence import line_lens, load_jsonl, split  # noqa: E402


def load(wav):
    rows = load_jsonl(pathlib.Path(wav).with_suffix(".jsonl"))
    x, _ = audio_compare.load_wav(wav)
    return rows, split(x, line_lens(rows))


def dist(a, b):
    if len(a) == len(b):
        return audio_compare.compare(a, b)["mel_db_median"]
    return audio_compare.compare(a, b, dtw=True)["mel_dtw_db_median"]


def summary(xs):
    return {"median": statistics.median(xs), "mean": statistics.fmean(xs), "min": min(xs), "max": max(xs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--up", nargs="+", required=True)
    ap.add_argument("--ours", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    up = [load(w) for w in a.up]
    ours = [load(w) for w in a.ours]
    n = len(up[0][1])
    res = {"up": a.up, "ours": a.ours, "lines": n}
    # durations: all runs must agree (noise does not touch the text side)
    pd = lambda rows: [[c["pred_dur"] for c in r["chunks"]] for r in rows]
    res["pred_dur_equal_runs"] = f"{sum(pd(r) == pd(up[0][0]) for r, _ in up + ours)} of {len(up) + len(ours)}"
    res["length_equal_lines"] = f"{sum(all(len(s[i]) == len(up[0][1][i]) for _, s in up + ours) for i in range(n))} of {n}"
    per = []
    for i in range(n):
        if len(up[0][1][i]) == 0:
            continue
        wu = [dist(up[p][1][i], up[q][1][i]) for p, q in itertools.combinations(range(len(up)), 2)]
        wo = [dist(ours[p][1][i], ours[q][1][i]) for p, q in itertools.combinations(range(len(ours)), 2)]
        ac = [dist(u[1][i], o[1][i]) for u in up for o in ours]
        per.append({"line": i, "within_up": statistics.fmean(wu), "within_ours": statistics.fmean(wo),
                    "across": statistics.fmean(ac)})
    res["per_line"] = per
    g = {k: [r[k] for r in per] for k in ("within_up", "within_ours", "across")}
    res["groups_db"] = {k: summary(v) for k, v in g.items()}
    for x, y in (("across", "within_up"), ("within_ours", "within_up"), ("across", "within_ours")):
        d = np.array(g[x]) - np.array(g[y])
        t = wilcoxon(g[x], g[y], alternative="two-sided")
        res[f"{x}_minus_{y}"] = {"median_db": float(np.median(d)), "mean_db": float(d.mean()),
                                 "lines_x_greater": int((d > 0).sum()), "lines": len(d),
                                 "wilcoxon_two_sided_p": float(t.pvalue)}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "per_line"}, indent=1))


if __name__ == "__main__":
    main()
