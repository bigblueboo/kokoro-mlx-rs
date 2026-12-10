"""Collect bench/results/raw/* (written by run_baselines.sh) into bench/results/baseline.json and
print Markdown tables.

Contention: `heavy` admits several jobs at once (other projects and sessions share the machine),
so each run is classified from (a) its <name>.contention file (other heavy jobs sampled every 5 s
while it ran; runs from before the sampler existed have none) and (b) the `heavy status`
snapshots taken just before and just after it. `contended` is True if another job was seen,
False if the sampler ran and saw none, None ("unknown") if there was no sampler and both snapshots
were empty. Headline medians use the uncontended runs (False, else also None) when at least 3 exist.

  oracle/.venv/bin/python bench/summarize_baselines.py [--results bench/results]
"""
import argparse
import json
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONFIG_ORDER = ["torch-cpu", "torch-mps", "mlx-fp32", "mlx-bf16"]
OWN = "/usr/bin/time -l"


def parse_time(err_text):
    """/usr/bin/time -l (macOS) output -> dict."""
    out = {}
    m = re.search(r"^\s*([\d.]+) real\s+([\d.]+) user\s+([\d.]+) sys", err_text, re.M)
    if m:
        out.update(real_s=float(m.group(1)), user_s=float(m.group(2)), sys_s=float(m.group(3)))
    m = re.search(r"^\s*(\d+)\s+maximum resident set size", err_text, re.M)
    if m:
        out["max_rss_mb"] = int(m.group(1)) / 2**20
    m = re.search(r"^\s*(\d+)\s+peak memory footprint", err_text, re.M)
    if m:
        out["peak_footprint_mb"] = int(m.group(1)) / 2**20
    return out


def parse_meta(text):
    d = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            d[k] = v.strip()
    return d


def contention(raw, name, meta):
    jobs = set()
    path = raw / f"{name}.contention"
    sampled = path.exists()
    if sampled:
        for line in path.read_text().splitlines():
            m = re.match(r"^\S+\s+running\s+\d+\s+\S+\s+(.*)$", line.strip())
            if m and OWN not in m.group(1):
                jobs.add(m.group(1).strip())
    for key in ("heavy_status_start", "heavy_status_end"):
        snap = meta.get(key, "")
        for m in re.finditer(r"running\s+\d+\s+\S+\s+(.*?)(?=\s+running\s|\s+pressure:|$)", snap):
            if OWN not in m.group(1):
                jobs.add(m.group(1).strip())
    contended = True if jobs else (False if sampled else None)
    return {"contended": contended, "sampled": sampled, "other_jobs": sorted(jobs)}


def load_run(raw, name):
    js = (raw / f"{name}.json").read_text().strip().splitlines()
    rec = None
    for line in reversed(js):
        if line.startswith("{"):
            rec = json.loads(line)
            break
    err = (raw / f"{name}.err").read_text(errors="replace")
    meta = parse_meta((raw / f"{name}.meta").read_text())
    hits = [l for l in err.splitlines() if re.search(r"(?i)fallback|error|traceback|not currently implemented", l)]
    return rec, parse_time(err), meta, hits, contention(raw, name, meta)


def rng(xs):
    return {"median": statistics.median(xs), "min": min(xs), "max": max(xs), "n": len(xs), "all": xs} if xs else None


def clean(runs):
    """Uncontended runs: sampled-and-clean first; fall back to also 'unknown'; else all."""
    c = [r for r in runs if r["contended"] is False]
    if len(c) >= 3:
        return c, "uncontended (sampled)"
    c = [r for r in runs if r["contended"] is not True]
    if len(c) >= 3:
        return c, "uncontended or unknown"
    return runs, "all runs (fewer than 3 uncontended)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(ROOT / "bench/results"))
    args = ap.parse_args()
    res = pathlib.Path(args.results)
    raw = res / "raw"
    names = sorted(p.stem for p in raw.glob("*.meta"))
    out = {"configs": {}}

    for cfg in CONFIG_ORDER:
        c = {}
        # ---- cold
        cold = [n for n in names if re.fullmatch(rf"cold-{re.escape(cfg)}-r\d+", n)]
        cold.sort(key=lambda n: int(n.rsplit("-r", 1)[1]))
        runs, first = [], None
        for n in cold:
            rec, t, meta, hits, cont = load_run(raw, n)
            if rec is None:
                runs.append({"name": n, "failed": True, "rc": meta.get("rc"), "stderr_hits": hits[:20], **cont})
                continue
            first = first or rec
            p = rec["pass"]
            runs.append({
                "name": n, "rc": int(meta.get("rc", -1)), **cont,
                "external_real_s": t.get("real_s"), "user_s": t.get("user_s"), "sys_s": t.get("sys_s"),
                "max_rss_mb": t.get("max_rss_mb"), "peak_footprint_mb": t.get("peak_footprint_mb"),
                "internal_total_s": rec["total_s"], "import_s": rec["import_s"], "load_s": rec["load_s"],
                "synth_s": p["synth_s"], "pass_s": p["pass_s"], "samples": p["samples"], "audio_s": p["audio_s"],
                "chunks": sum(p["chunks_per_line"]), "first_line_s": p["per_line_s"][0] if p["per_line_s"] else None,
                "date_start": meta.get("date_start"), "uptime_start": meta.get("uptime_start"),
                "heavy_status_start": meta.get("heavy_status_start"), "wav_sha256": meta.get("wav_sha256"),
                "stderr_hits": hits[:10],
            })
        ok = [r for r in runs if not r.get("failed")]
        if first:
            sel, basis = clean(ok)
            a = ok[0]["audio_s"]
            k = {
                "corpus": first["corpus"], "corpus_sha256": first["corpus_sha256"], "lines": first["lines"],
                "audio_s": a, "samples": sorted({r["samples"] for r in ok}), "chunks": ok[0]["chunks"],
                "runs": runs, "headline_basis": basis, "headline_runs": [r["name"] for r in sel],
                "external_real_s_all": rng([r["external_real_s"] for r in ok]),
            }
            for key in ("external_real_s", "internal_total_s", "import_s", "load_s", "synth_s", "max_rss_mb"):
                k[key] = rng([r[key] for r in sel if r[key] is not None])
            med = k["external_real_s"]["median"]
            k["rtf_external"] = med / a
            k["x_realtime_external"] = a / med
            k["rtf_synth_only"] = k["synth_s"]["median"] / a
            c["cold"] = k
            c["versions"] = {key: first.get(key) for key in (
                "torch", "torch_threads", "torch_interop_threads", "kokoro", "misaki", "mlx", "mlx_audio", "model",
                "model_path", "dtype", "param_dtypes", "device", "mlx_device", "numpy", "mps_fallback_env") if key in first}
            c["host"] = first.get("host")
            c["warnings"] = first.get("warnings")
        elif runs:
            c["cold"] = {"runs": runs, "failed": True}

        # ---- warm / latency (possibly several runs: warm-<cfg>, warm-<cfg>-b, ...)
        for phase in ("warm", "latency"):
            cands = [n for n in names if re.fullmatch(rf"{phase}-{re.escape(cfg)}(-\w+)?", n)]
            entries = []
            for n in cands:
                rec, t, meta, hits, cont = load_run(raw, n)
                if rec is None:
                    entries.append({"name": n, "failed": True, "rc": meta.get("rc"), "stderr_hits": hits[:20], **cont})
                    continue
                e = {"name": n, **cont, "corpus": rec["corpus"], "warmup_pass_s": rec["warmup_pass"]["pass_s"],
                     "external_real_s": t.get("real_s"), "date_start": meta.get("date_start"),
                     "uptime_start": meta.get("uptime_start"), "heavy_status_start": meta.get("heavy_status_start")}
                if phase == "warm":
                    ps = [p["pass_s"] for p in rec["passes"]]
                    a = rec["passes"][0]["audio_s"]
                    e.update(pass_s=rng(ps), synth_s=rng([p["synth_s"] for p in rec["passes"]]), audio_s=a,
                             rtf=statistics.median(ps) / a, x_realtime=a / statistics.median(ps))
                else:
                    e.update(sentences=rec["lines"], reps=rec["latency_s"]["n"] // rec["lines"],
                             latency_s=rec["latency_s"], audio_s_per_rep=rec["audio_s_per_rep"],
                             per_sentence_median_s=rec["latency_per_line_median_s"])
                entries.append(e)
            good = [e for e in entries if not e.get("failed")]
            # headline: sampled+clean, else unknown, else contended; within a class the run with the
            # lowest median (contention only ever adds time, so the fastest run is the least disturbed)
            rank = {False: 0, None: 1, True: 2}

            def med(e):
                return (e.get("pass_s") or e.get("latency_s"))["median"]
            head = sorted(good, key=lambda e: (rank[e["contended"]], med(e)))[:1]
            if entries:
                c[phase] = {"runs": entries, "headline": head[0]["name"] if head else None}

        if c:
            out["configs"][cfg] = c

    (res / "baseline.json").write_text(json.dumps(out, indent=1))

    # ---- markdown
    def f(x, p=2):
        return "-" if x is None else f"{x:.{p}f}"

    def mark(r):
        return {True: "*", None: "?", False: ""}[r["contended"]]

    print("Cold whole command (`*` = another heavy job ran at the same time, `?` = unknown, not sampled)\n")
    print("| config | corpus | every timed run, external wall s | headline median (range) | basis | internal total | import / load / synth | audio s | RTF | x realtime |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for cfg, c in out["configs"].items():
        k = c.get("cold")
        if not k or k.get("failed"):
            continue
        allr = ", ".join(f"{f(r['external_real_s'], 1)}{mark(r)}" for r in k["runs"] if not r.get("failed"))
        e = k["external_real_s"]
        print(f"| {cfg} | {pathlib.Path(k['corpus']).name} | {allr} | {f(e['median'])} ({f(e['min'], 1)}–{f(e['max'], 1)}, n={e['n']}) | "
              f"{k['headline_basis']} | {f(k['internal_total_s']['median'])} | "
              f"{f(k['import_s']['median'])} / {f(k['load_s']['median'])} / {f(k['synth_s']['median'])} | "
              f"{f(k['audio_s'], 1)} | {f(k['rtf_external'], 4)} | {f(k['x_realtime_external'], 1)} |")
    print("\nModel resident (warm) and short-sentence latency\n")
    print("| config | run | warm: timed passes s | median | RTF | x realtime | latency run | latency median / p95 ms (n) |")
    print("|---|---|---|---|---|---|---|---|")
    for cfg, c in out["configs"].items():
        w = next((e for e in c.get("warm", {}).get("runs", []) if e["name"] == c["warm"]["headline"]), None) if "warm" in c else None
        lt = next((e for e in c.get("latency", {}).get("runs", []) if e["name"] == c["latency"]["headline"]), None) if "latency" in c else None
        wp = w["pass_s"] if w else None
        ls = lt["latency_s"] if lt else None
        print(f"| {cfg} | {w['name'] + mark(w) if w else '-'} | {', '.join(f(x) for x in wp['all']) if wp else '-'} | "
              f"{f(wp['median']) if wp else '-'} | {f(w['rtf'], 4) if w else '-'} | {f(w['x_realtime'], 1) if w else '-'} | "
              f"{lt['name'] + mark(lt) if lt else '-'} | "
              f"{(f(ls['median'] * 1e3, 0) + ' / ' + f(ls['p95'] * 1e3, 0) + ' (' + str(ls['n']) + ')') if ls else '-'} |")


if __name__ == "__main__":
    sys.exit(main())
