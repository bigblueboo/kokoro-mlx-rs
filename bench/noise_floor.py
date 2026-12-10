"""Upstream Kokoro's own run-to-run variation (the noise floor for equivalence tolerances).

Kokoro's vocoder draws random numbers on every forward (istftnet.py: SineGen `torch.rand` phase
init (l.150, which never reaches the output per kokoro-rust OQ-2) and `torch.randn_like` additive
noise on the harmonic source (l.205); SourceModule `randn_like` (l.253, unused by the Generator)).
Two upstream runs therefore differ. This script synthesizes N corpus lines with upstream KPipeline
(lang 'a', af_heart) and compares, line by line with oracle/audio_compare.py:

  seeds     CPU, torch default threads, torch.manual_seed(s) before each line, for seed pairs
            (1,2), (3,4), (5,6): the NOISE FLOOR between two legitimate upstream runs.
  repeat    CPU, same seed twice: is upstream CPU bit-deterministic given the seed?
  threads   CPU, same seed, torch default threads vs 1 thread: pure float-reordering floor
            (same noise, different summation order).
  mps       CPU seed 1 vs MPS seed 1 (MPS has its own RNG stream, so noise differs too).
  mlx_fp32  CPU seed 1 vs mlx-audio Kokoro (float32 checkpoint), mx.random.seed(1) per line.
  mlx_bf16  CPU seed 1 vs mlx-audio Kokoro cast to bfloat16.

Writes the full per-line JSON to --out and prints a summary table.

  heavy oracle/.venv/bin/python bench/noise_floor.py --lines 10 --out bench/results/noise_floor.json
"""
import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import pathlib  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "oracle"))
import audio_compare  # noqa: E402
import benchlib  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=str(ROOT / "bench/corpus_alice_ch1.txt"))
    ap.add_argument("--lines", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "bench/results/noise_floor.json"))
    ap.add_argument("--wav-dir", default=None, help="optionally keep every synthesized line as WAV here")
    ap.add_argument("--skip", default="", help="comma list of comparisons to skip (mps,mlx_fp32,mlx_bf16)")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))

    import numpy as np
    import torch
    from kokoro import KPipeline

    lines = [l for l in benchlib.read_corpus(args.corpus) if l.strip()][: args.lines]
    default_threads = torch.get_num_threads()
    cpu = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")

    def synth_torch(pipe, line, seed, threads=None):
        old = torch.get_num_threads()
        if threads:
            torch.set_num_threads(threads)
        try:
            torch.manual_seed(seed)
            return np.concatenate([r.audio.numpy() for r in pipe(line, voice="af_heart")])
        finally:
            torch.set_num_threads(old)

    t0 = time.perf_counter()
    runs = {}  # name -> list of per-line arrays
    for s in (1, 2, 3, 4, 5, 6):
        runs[f"cpu_s{s}"] = [synth_torch(cpu, l, s) for l in lines]
    runs["cpu_s1_again"] = [synth_torch(cpu, l, 1) for l in lines]
    runs["cpu_s1_t1"] = [synth_torch(cpu, l, 1, threads=1) for l in lines]

    if "mps" not in skip:
        mps = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="mps")
        runs["mps_s1"] = [synth_torch(mps, l, 1) for l in lines]
        runs["mps_s2"] = [synth_torch(mps, l, 2) for l in lines]
        del mps

    if not {"mlx_fp32", "mlx_bf16"} <= skip:
        import mlx.core as mx
        from mlx_audio.tts.utils import load_model

        def synth_mlx(model, line, seed):
            mx.random.seed(seed)
            return np.concatenate([np.array(r.audio, dtype=np.float32)
                                   for r in model.generate(line, voice="af_heart", lang_code="a")])

        m = load_model("mlx-community/Kokoro-82M-bf16")
        if "mlx_fp32" not in skip:
            runs["mlx_fp32_s1"] = [synth_mlx(m, l, 1) for l in lines]
            runs["mlx_fp32_s2"] = [synth_mlx(m, l, 2) for l in lines]
        if "mlx_bf16" not in skip:
            m.set_dtype(mx.bfloat16)
            runs["mlx_bf16_s1"] = [synth_mlx(m, l, 1) for l in lines]
    synth_s = time.perf_counter() - t0

    if args.wav_dir:
        import soundfile as sf
        d = pathlib.Path(args.wav_dir)
        d.mkdir(parents=True, exist_ok=True)
        for name, arrs in runs.items():
            for i, a in enumerate(arrs):
                sf.write(str(d / f"{name}_{i:02d}.wav"), a, 24000, subtype="FLOAT")

    comparisons = {
        "seeds": [("cpu_s1", "cpu_s2"), ("cpu_s3", "cpu_s4"), ("cpu_s5", "cpu_s6")],
        "repeat": [("cpu_s1", "cpu_s1_again")],
        "threads": [("cpu_s1", "cpu_s1_t1")],
        "mps": [("cpu_s1", "mps_s1"), ("cpu_s2", "mps_s2")],
        "mps_seeds": [("mps_s1", "mps_s2")],
        "mlx_fp32": [("cpu_s1", "mlx_fp32_s1"), ("cpu_s2", "mlx_fp32_s2")],
        "mlx_fp32_seeds": [("mlx_fp32_s1", "mlx_fp32_s2")],
        "mlx_bf16": [("cpu_s1", "mlx_bf16_s1")],
    }
    result = {"corpus": args.corpus, "lines": lines, "torch": torch.__version__,
              "torch_threads_default": default_threads, "synth_s": synth_s, "groups": {}}
    keys = ["corr", "snr_db", "gspec_mean_abs_db", "mel_db_median", "mel_db_p95", "mel_db_max",
            "mel_dtw_db_median", "mel_dtw_db_max", "len_diff", "max_abs_diff", "rms_diff"]
    print(f"{'group':16s} {'pairs':>5s} {'len!=':>5s} {'corr med/min':>16s} {'SNR dB med/min':>16s} "
          f"{'gspec med/max':>14s} {'mel med(med)':>12s} {'mel p95(max)':>12s} {'mel max(max)':>12s} {'dtw med':>8s}")
    for g, pairs in comparisons.items():
        rows = []
        for x, y in pairs:
            if x not in runs or y not in runs:
                continue
            for i in range(len(lines)):
                r = audio_compare.compare(runs[x][i], runs[y][i], dtw=True)
                r.update({"a": x, "b": y, "line": i})
                rows.append(r)
        if not rows:
            continue

        def col(k):
            return [r[k] for r in rows if r.get(k) is not None]

        def fin(v):
            return [x for x in v if x != float("inf")]

        corr, snr = col("corr"), fin(col("snr_db"))
        agg = {
            "pairs": len(rows),
            "length_mismatches": sum(r["len_diff"] != 0 for r in rows),
            "bit_identical": sum(r["max_abs_diff"] == 0.0 for r in rows if r["max_abs_diff"] is not None),
            "corr_median": statistics.median(corr) if corr else None, "corr_min": min(corr) if corr else None,
            "snr_db_median": statistics.median(snr) if snr else None, "snr_db_min": min(snr) if snr else None,
            "gspec_mean_abs_db_median": statistics.median(col("gspec_mean_abs_db")),
            "gspec_mean_abs_db_max": max(col("gspec_mean_abs_db")),
            "mel_db_median_median": statistics.median(col("mel_db_median")),
            "mel_db_p95_max": max(col("mel_db_p95")),
            "mel_db_max_max": max(col("mel_db_max")),
            "mel_dtw_db_median_median": statistics.median(col("mel_dtw_db_median")),
            "max_abs_diff_max": max(col("max_abs_diff")) if col("max_abs_diff") else None,
        }
        result["groups"][g] = {"summary": agg, "rows": rows}

        def f(v, p=3):
            return "-" if v is None else f"{v:.{p}g}"

        print(f"{g:16s} {agg['pairs']:5d} {agg['length_mismatches']:5d} "
              f"{f(agg['corr_median'], 5) + '/' + f(agg['corr_min'], 5):>16s} "
              f"{f(agg['snr_db_median']) + '/' + f(agg['snr_db_min']):>16s} "
              f"{f(agg['gspec_mean_abs_db_median']) + '/' + f(agg['gspec_mean_abs_db_max']):>14s} "
              f"{f(agg['mel_db_median_median']):>12s} {f(agg['mel_db_p95_max']):>12s} "
              f"{f(agg['mel_db_max_max']):>12s} {f(agg['mel_dtw_db_median_median']):>8s}"
              f"  bit-identical {agg['bit_identical']}/{agg['pairs']}")
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    sys.exit(main())
