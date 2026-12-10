"""Summarize a same-session run of bench/run_session.sh (Rust f32 + f16 interleaved with mlx-audio
fp32) into <results>/session_summary.json and print Markdown tables.

Headline medians use the uncontended runs (no other heavy job and no external process matching
run_session.sh's QUIET_PGREP seen during the run) when at least 3 exist, else all runs.
Speedups are given against the same-session mlx-audio fp32 runs and against the earlier
baseline medians in bench/results/baseline.json.

  oracle/.venv/bin/python bench/summarize_session.py [--results bench/results/session_d]
"""
import argparse
import json
import pathlib
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
from summarize_baselines import contention, parse_meta, parse_time  # noqa: E402

AUDIO_S = 44_808_600 / 24_000


def last_json(p):
    if not p.exists():
        return None
    text = p.read_text()
    try:
        return json.loads(text)  # Rust --stats: one (pretty-printed) object
    except json.JSONDecodeError:
        pass
    for line in reversed(text.strip().splitlines()):  # baselines: last JSON line of stdout
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def run(raw, name):
    meta = parse_meta((raw / f"{name}.meta").read_text())
    r = {"name": name, "rc": int(meta.get("rc", "-1"))}
    r.update(parse_time((raw / f"{name}.err").read_text(errors="replace")))
    r.update(contention(raw, name, meta))
    r["date_start"] = meta.get("date_start")
    r["stats"] = last_json(raw / f"{name}.json")
    return r


def med(xs):
    return statistics.median(xs) if xs else None


def headline(runs):
    ok = [r for r in runs if r["rc"] == 0]
    clean = [r for r in ok if r["contended"] is False]
    basis = "uncontended" if len(clean) >= 3 else "all runs (fewer than 3 uncontended)"
    use = clean if len(clean) >= 3 else ok
    return use, basis


def rust_breakdown(runs):
    keys = {
        "startup_s": lambda s: s["startup_s"],
        "model_load_s": lambda s: s["model_load_s"],
        "checkpoint_s": lambda s: s["model_load"]["checkpoint_s"],
        "build_s": lambda s: s["model_load"]["build_s"],
        "cpu_text_build_s": lambda s: s["model_load"].get("cpu_text_s"),
        "frontend_init_s": lambda s: s["frontend"]["init_s"],
        "frontend_wait_s": lambda s: s["frontend"]["wait_s"],
        "frontend_cpu_s": lambda s: s["frontend"]["cpu_s"],
        "synth_s": lambda s: s["synth_s"],
        "jobs_ready_s": lambda s: s["pipeline"]["jobs_ready_s"],
        "first_text_s": lambda s: s["pipeline"]["first_text_s"],
        "first_audio_s": lambda s: s["pipeline"]["first_audio_s"],
        "text_done_s": lambda s: s["pipeline"]["text_done_s"],
        "acoustic_done_s": lambda s: s["pipeline"]["acoustic_done_s"],
        "text_work_elapsed_s": lambda s: s["pipeline"].get("text_work_elapsed_s", s["pipeline"].get("text_busy_s")),
        "acoustic_busy_s": lambda s: s["pipeline"]["acoustic_busy_s"],
        "acoustic_starved_s": lambda s: s["pipeline"]["acoustic_starved_s"],
        "encode_s": lambda s: s["encode_s"],
        "write_s": lambda s: s["write_s"],
        "total_s": lambda s: s["total_s"],
        "mlx_peak_memory_mb": lambda s: s["mlx_peak_memory_mb"],
    }
    out = {}
    for k, f in keys.items():
        xs = []
        for r in runs:
            try:
                v = f(r["stats"])
            except (KeyError, TypeError):
                v = None
            if v is not None:
                xs.append(v)
        out[k] = med(xs)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "bench/results/session_d"))
    args = ap.parse_args()
    res = pathlib.Path(args.results)
    raw = res / "raw"
    base = json.loads((ROOT / "bench/results/baseline.json").read_text())["configs"]
    earlier = {c: base[c]["cold"]["external_real_s"]["median"] for c in base}

    def cold(prefix):
        names = sorted((p.stem for p in raw.glob(f"{prefix}-r*.meta")), key=lambda s: int(s.rsplit("-r", 1)[1]))
        return [run(raw, n) for n in names]

    configs = {"rust-f32": cold("cold-rust-d"), "rust-f16": cold("cold-rust-d-f16"), "mlx-fp32 (same session)": cold("cold-mlx-fp32")}
    out = {"results": str(res), "earlier_baselines_external_real_s": earlier, "configs": {}}
    for c, runs in configs.items():
        use, basis = headline(runs)
        m = med([r["real_s"] for r in use])
        entry = {
            "runs": [{k: v for k, v in r.items() if k != "stats"} | {"internal_total_s": (r["stats"] or {}).get("total_s")} for r in runs],
            "headline_basis": basis,
            "external_real_s": {"median": m, "min": min(r["real_s"] for r in use), "max": max(r["real_s"] for r in use), "n": len(use)},
            "rtf": m / AUDIO_S,
            "x_realtime": AUDIO_S / m,
            "peak_footprint_mb": med([r.get("peak_footprint_mb") for r in use if r.get("peak_footprint_mb")]),
            "max_rss_mb": med([r.get("max_rss_mb") for r in use if r.get("max_rss_mb")]),
        }
        if c.startswith("rust"):
            entry["breakdown_median"] = rust_breakdown(use)
        out["configs"][c] = entry
    same = out["configs"]["mlx-fp32 (same session)"]["external_real_s"]["median"]
    for c in ("rust-f32", "rust-f16"):
        m = out["configs"][c]["external_real_s"]["median"]
        out["configs"][c]["speedup"] = {
            "vs_mlx_fp32_same_session": same / m if same else None,
            **{f"vs_{k}_earlier": v / m for k, v in earlier.items()},
        }
    for mode in ("warm", "latency"):
        for tag in ("-d", "-d-f16"):
            name = f"{mode}-rust{tag}"
            if (raw / f"{name}.meta").exists():
                r = run(raw, name)
                s = r.pop("stats") or {}
                r["pass_s"] = s.get("pass_s")
                r["latency_s"] = s.get("latency_s")
                out[name] = r
    (res / "session_summary.json").write_text(json.dumps(out, indent=1) + "\n")

    print("| config | runs (external wall s) | median | RTF | x realtime | peak footprint MB |")
    print("|---|---|---|---|---|---|")
    for c, e in out["configs"].items():
        runs = ", ".join(f"{r['real_s']:.2f}{'*' if r['contended'] else ''}" for r in e["runs"] if "real_s" in r)
        x = e["external_real_s"]
        print(f"| {c} | {runs} | {x['median']:.2f} ({e['headline_basis']}) | {e['rtf']:.4f} | {e['x_realtime']:.1f} | {e['peak_footprint_mb']:.0f} |")
    for c in ("rust-f32", "rust-f16"):
        print(c, {k: round(v, 2) for k, v in out["configs"][c]["speedup"].items() if v})
        print("  breakdown", {k: (round(v, 3) if v is not None else None) for k, v in out["configs"][c]["breakdown_median"].items()})
    for k, v in out.items():
        if k.startswith(("warm-", "latency-")):
            print(k, "contended" if v["contended"] else "clean", json.dumps({"pass_s": v["pass_s"], "latency_s": v["latency_s"]})[:300])


if __name__ == "__main__":
    main()
