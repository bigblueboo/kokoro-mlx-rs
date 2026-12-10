"""Collect bench/results/raw/{cold,warm,latency}-rust* (written by bench/run_rust.sh) into
bench/results/rust_summary.json and print Markdown tables next to the baselines
(bench/results/baseline.json), with speedups.

Contention is classified like bench/summarize_baselines.py: a run is contended if its
<name>.contention file saw another heavy job. Headline medians use uncontended runs when at least
3 exist, else all runs (stated in the output).

  oracle/.venv/bin/python bench/summarize_rust.py [--tag ""]
"""
import argparse
import json
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from summarize_baselines import parse_meta, parse_time  # noqa: E402

OWN = "/usr/bin/time -l"


def contention_jobs(raw, name):
    jobs = set()
    p = raw / f"{name}.contention"
    if p.exists():
        for line in p.read_text().splitlines():
            m = re.match(r"^\S+\s+running\s+\d+\s+\S+\s+(.*)$", line.strip())
            if m and OWN not in m.group(1):
                jobs.add(m.group(1).strip())
    return sorted(jobs)


def load(raw, name):
    rec = {"name": name}
    meta = parse_meta((raw / f"{name}.meta").read_text()) if (raw / f"{name}.meta").exists() else {}
    rec["rc"] = int(meta.get("rc", "-1"))
    rec.update(parse_time((raw / f"{name}.err").read_text()) if (raw / f"{name}.err").exists() else {})
    rec["contention"] = contention_jobs(raw, name)
    rec["contended"] = bool(rec["contention"])
    rec["date_start"] = meta.get("date_start")
    rec["uptime_start"] = meta.get("uptime_start")
    j = raw / f"{name}.json"
    if j.exists():
        rec["stats"] = json.loads(j.read_text())
    return rec


def med(xs):
    return statistics.median(xs) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "bench/results"))
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    res = pathlib.Path(a.results)
    raw = res / "raw"
    tag = a.tag
    cold_names = sorted((p.stem for p in raw.glob(f"cold-rust{tag}-r*.meta")), key=lambda s: int(s.rsplit("-r", 1)[1]))
    cold = [load(raw, n) for n in cold_names]
    cold = [c for c in cold if c["rc"] == 0 and "real_s" in c]
    unc = [c for c in cold if not c["contended"]]
    used = unc if len(unc) >= 3 else cold
    out = {"cold": {
        "runs": cold,
        "headline_runs": [c["name"] for c in used],
        "headline_basis": "uncontended" if used is unc else "all runs (fewer than 3 uncontended)",
        "external_real_s_median": med([c["real_s"] for c in used]),
        "external_real_s_all_median": med([c["real_s"] for c in cold]),
        "internal_total_s_median": med([c["stats"]["total_s"] for c in used]),
        "max_rss_mb_median": med([c.get("max_rss_mb") for c in used if c.get("max_rss_mb")]),
        "peak_footprint_mb_median": med([c.get("peak_footprint_mb") for c in used if c.get("peak_footprint_mb")]),
    }}
    if used:
        keys = ["startup_s", "model_load_s", "synth_s", "text_side_s", "acoustic_s", "encode_s", "write_s", "total_s"]
        out["cold"]["breakdown_median"] = {k: med([c["stats"][k] for c in used]) for k in keys}
        out["cold"]["breakdown_median"]["frontend_init_s"] = med([c["stats"]["frontend"]["init_s"] for c in used])
        out["cold"]["breakdown_median"]["frontend_cpu_s"] = med([c["stats"]["frontend"]["cpu_s"] for c in used])
        out["cold"]["breakdown_median"]["frontend_wait_s"] = med([c["stats"]["frontend"]["wait_s"] for c in used])
        out["cold"]["audio_s"] = used[0]["stats"]["audio_s"]
        out["cold"]["samples"] = used[0]["stats"]["samples"]
        out["cold"]["external_minus_internal_s_median"] = med([c["real_s"] - c["stats"]["total_s"] for c in used])
    for mode in ("warm", "latency"):
        names = sorted(p.stem for p in raw.glob(f"{mode}-rust{tag}*.meta"))
        out[mode] = [load(raw, n) for n in names]

    base = json.loads((res / "baseline.json").read_text())["configs"] if (res / "baseline.json").exists() else {}
    out["baseline_cold_external_s"] = {cfg: v["cold"]["external_real_s"]["median"] for cfg, v in base.items()}
    if c_med := out["cold"]["external_real_s_median"]:
        out["speedup_vs_baseline"] = {cfg: b / c_med for cfg, b in out["baseline_cold_external_s"].items()}
    (res / "rust_summary.json").write_text(json.dumps(out, indent=1) + "\n")

    # Markdown
    c = out["cold"]
    print("| run | external wall s | internal total s | contended |")
    print("|---|---|---|---|")
    for r in cold:
        print(f"| {r['name']} | {r['real_s']:.2f} | {r['stats']['total_s']:.2f} | {'; '.join(r['contention']) or 'no'} |")
    print(f"\nheadline (median of {c['headline_basis']}: {', '.join(c['headline_runs'])}): {c['external_real_s_median']}")
    print(json.dumps(c.get("breakdown_median"), indent=1))
    print("speedups:", json.dumps(out.get("speedup_vs_baseline")))
    for mode in ("warm", "latency"):
        for r in out[mode]:
            st = r.get("stats", {})
            if mode == "warm" and st:
                print(mode, r["name"], [round(p["pass_s"], 2) for p in st["passes"]], "median", st["pass_s"]["median"],
                      "contended:", r["contention"] or "no")
            elif st:
                print(mode, r["name"], {k: round(v * 1e3, 1) for k, v in st["latency_s"].items() if k != "n"}, "ms",
                      "contended:", r["contention"] or "no")


if __name__ == "__main__":
    sys.exit(main())
