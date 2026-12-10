"""Baseline: mlx-audio's Kokoro (Python on MLX) with the same protocol as baseline_torch.py.

The model is loaded with mlx_audio.tts.utils.load_model(<repo>) and driven through its public
`model.generate(line, voice='af_heart', lang_code='a')` API, line by line; every yielded segment's
audio is converted to numpy (which forces MLX evaluation; Model.__call__ also calls mx.eval on the
audio before returning), the lines are joined and written once as ONE 24 kHz 16-bit WAV.

Note on precision: `mlx-community/Kokoro-82M-bf16` (the checkpoint mlx-audio's README and docs
name for Kokoro) actually stores float32 tensors; it is byte-identical to `prince-canuma/Kokoro-82M`
(the class's REPO_ID). So the default run computes in float32. `--dtype bfloat16` additionally
casts all parameters with `model.set_dtype(mx.bfloat16)` after loading, for a true-bf16 data point.

Modes are those of baseline_torch.py (cold / warm / latency); prints ONE JSON line on stdout.

Examples:
  heavy oracle/.venv/bin/python bench/baseline_mlx_audio.py --corpus bench/corpus_alice_ch1-3.txt --out /tmp/mlx.wav
  heavy oracle/.venv/bin/python bench/baseline_mlx_audio.py --mode latency --corpus bench/corpus_short.txt --passes 5
"""
import time

T0 = time.perf_counter()

import argparse  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import benchlib  # noqa: E402

DEFAULT_REPO = "mlx-community/Kokoro-82M-bf16"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_REPO)
    ap.add_argument("--dtype", choices=["checkpoint", "bfloat16", "float16"], default="checkpoint",
                    help="cast parameters after loading (default: keep the checkpoint's float32)")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out")
    ap.add_argument("--mode", choices=["cold", "warm", "latency"], default="cold")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=None, help="mx.random.seed before each pass")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    import numpy as np
    import mlx.core as mx
    from mlx.utils import tree_flatten
    import mlx_audio
    from mlx_audio.tts.utils import load_model

    t_import = time.perf_counter()
    model = load_model(args.model)  # lazy=False: parameters are evaluated (in memory) on return
    if args.dtype != "checkpoint":
        model.set_dtype(getattr(mx, args.dtype))
        mx.eval(model.parameters())
    # Build the G2P pipeline now so it is part of load, not of the first line (as KPipeline does).
    model._get_pipeline("a")
    t_load = time.perf_counter()
    param_dtypes = sorted({str(v.dtype) for _, v in tree_flatten(model.parameters())})

    lines = benchlib.read_corpus(args.corpus)

    def one_pass(write_wav):
        if args.seed is not None:
            mx.random.seed(args.seed)
        t = time.perf_counter()
        whole, per_line, chunks_per_line = [], [], []
        samples = 0
        for line in lines:
            tl = time.perf_counter()
            chunks = []
            if line.strip():  # generate() asserts on empty output; KPipeline yields nothing for blank lines
                for r in model.generate(line, voice=args.voice, speed=args.speed, lang_code="a"):
                    chunks.append(np.array(r.audio, dtype=np.float32))
            audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            per_line.append(time.perf_counter() - tl)
            chunks_per_line.append(len(chunks))
            whole.append(audio)
            samples += audio.shape[0]
        t_synth = time.perf_counter() - t
        if write_wav and args.out:
            benchlib.write_wav(args.out, whole)
        wall = time.perf_counter() - t
        return {
            "pass_s": wall, "synth_s": t_synth, "samples": samples, "audio_s": samples / benchlib.SAMPLE_RATE,
            "rtf": wall / (samples / benchlib.SAMPLE_RATE) if samples else None,
            "per_line_s": per_line, "chunks_per_line": chunks_per_line,
        }

    rec = {
        "engine": "mlx-audio", "label": args.label, "mode": args.mode, "model": args.model,
        "model_path": str(model.config.model_path), "dtype": args.dtype, "param_dtypes": param_dtypes,
        "corpus": args.corpus, "corpus_sha256": benchlib.sha256_file(args.corpus), "lines": len(lines),
        "voice": args.voice, "speed": args.speed, "seed": args.seed,
        "mlx": mx.__version__, "mlx_audio": getattr(mlx_audio, "__version__", None), "numpy": np.__version__,
        "mlx_device": str(mx.default_device()),
        "import_s": t_import - T0, "load_s": t_load - t_import, "host": benchlib.host_info(),
    }
    try:
        from mlx_audio.version import __version__ as v
        rec["mlx_audio"] = v
    except Exception:  # noqa: BLE001
        pass

    if args.mode == "cold":
        p = one_pass(write_wav=True)
        rec.update({"total_s": time.perf_counter() - T0, "pass": p})
    else:
        warm = one_pass(write_wav=args.mode == "warm")
        rec["warmup_pass"] = {k: warm[k] for k in ("pass_s", "synth_s", "samples", "audio_s")}
        passes = [one_pass(write_wav=args.mode == "warm") for _ in range(args.passes)]
        if args.mode == "warm":
            rec["passes"] = passes
            rec["pass_s"] = benchlib.summary([p["pass_s"] for p in passes])
        else:
            lat = [x for p in passes for x in p["per_line_s"]]
            rec["latency_s"] = benchlib.summary(lat)
            rec["latency_per_line_median_s"] = [
                benchlib.summary([p["per_line_s"][i] for p in passes])["median"] for i in range(len(lines))]
            rec["audio_s_per_rep"] = passes[0]["audio_s"]
        rec["total_s"] = time.perf_counter() - T0
    rec["peak_memory_gb"] = mx.get_peak_memory() / 1e9
    benchlib.emit(rec)


if __name__ == "__main__":
    sys.exit(main())
