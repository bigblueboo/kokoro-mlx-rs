"""Baseline: upstream Kokoro (hexgrad kokoro 0.9.4, PyTorch) used exactly as production does.

KPipeline(lang_code='a') called line by line over a corpus with voice af_heart, the chunk audio
of every line joined in order and written once at the end as ONE 24 kHz 16-bit WAV. This is the
protocol of Misha Denil's kokoro-rust bench/system_reference.py --single-wav.

Modes (each invocation is one process; prints ONE JSON line on stdout):
  --mode cold     import + model/G2P load + one pass over --corpus + WAV write. `total_s` is
                  measured from the first statement of this file (before importing torch) to the
                  end of the WAV write. Interpreter start-up before line 1 is not included; the
                  driver (run_baselines.sh) measures the whole command externally as well.
  --mode warm     load, one untimed warm-up pass, then --passes N timed passes (model resident).
  --mode latency  load, one untimed warm-up pass over --corpus, then --passes N repetitions of
                  every line; per-call latency = text in -> all audio of that line on the host.

Examples:
  heavy oracle/.venv/bin/python bench/baseline_torch.py --device cpu \
      --corpus bench/corpus_alice_ch1-3.txt --out /tmp/out.wav --dump-phonemes /tmp/ph.jsonl
  heavy oracle/.venv/bin/python bench/baseline_torch.py --device mps --mode latency \
      --corpus bench/corpus_short.txt --passes 5
"""
import time

T0 = time.perf_counter()

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import pathlib  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import benchlib  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", help="output WAV (whole corpus joined). Omit to skip writing (latency mode).")
    ap.add_argument("--mode", choices=["cold", "warm", "latency"], default="cold")
    ap.add_argument("--passes", type=int, default=3, help="timed passes (warm) / repetitions (latency)")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=0, help="torch.set_num_threads (0 = torch default)")
    ap.add_argument("--seed", type=int, default=None, help="torch.manual_seed before each pass (default: unseeded)")
    ap.add_argument("--dump-phonemes", help="jsonl: per line, the phoneme string, graphemes and audio "
                    "samples of every chunk KPipeline produced, plus pred_dur (first pass only)")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    if args.device == "mps":
        # KPipeline refuses device='mps' unless CPU fallback for unsupported ops is enabled.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    caught = []
    _show = warnings.showwarning

    def showwarning(message, category, filename, lineno, file=None, line=None):
        caught.append(f"{category.__name__}: {message}"[:500])
        _show(message, category, filename, lineno, file, line)

    warnings.showwarning = showwarning

    import numpy as np
    import torch
    import kokoro
    import misaki
    from kokoro import KPipeline

    if args.threads:
        torch.set_num_threads(args.threads)
    t_import = time.perf_counter()
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=args.device)
    pipe.load_voice(args.voice)
    t_load = time.perf_counter()

    lines = benchlib.read_corpus(args.corpus)
    dump = open(args.dump_phonemes, "w", encoding="utf-8") if args.dump_phonemes else None

    def one_pass(write_wav, record_phonemes):
        if args.seed is not None:
            torch.manual_seed(args.seed)
        t = time.perf_counter()
        whole, per_line, chunks_per_line = [], [], []
        samples = 0
        for i, line in enumerate(lines):
            tl = time.perf_counter()
            results = list(pipe(line, voice=args.voice, speed=args.speed))
            chunks = [r.audio.numpy() for r in results]
            audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            per_line.append(time.perf_counter() - tl)
            chunks_per_line.append(len(chunks))
            whole.append(audio)
            samples += audio.shape[0]
            if record_phonemes and dump is not None:
                dump.write(json.dumps({
                    "line": i, "text": line, "n_chunks": len(results),
                    "chunks": [{
                        "graphemes": r.graphemes, "phonemes": r.phonemes,
                        "samples": int(r.audio.shape[0]),
                        "pred_dur": r.pred_dur.tolist() if r.pred_dur is not None else None,
                    } for r in results],
                }, ensure_ascii=False) + "\n")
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
        "engine": "torch", "label": args.label, "mode": args.mode, "device_requested": args.device,
        "device": str(pipe.model.device), "corpus": args.corpus, "corpus_sha256": benchlib.sha256_file(args.corpus),
        "lines": len(lines), "voice": args.voice, "speed": args.speed, "seed": args.seed,
        "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "kokoro": getattr(kokoro, "__version__", None), "misaki": getattr(misaki, "__version__", None),
        "numpy": np.__version__,
        "mps_fallback_env": os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"),
        "import_s": t_import - T0, "load_s": t_load - t_import, "host": benchlib.host_info(),
    }

    if args.mode == "cold":
        p = one_pass(write_wav=True, record_phonemes=True)
        t_end = time.perf_counter()
        rec.update({"total_s": t_end - T0, "pass": p})
    else:
        warm = one_pass(write_wav=args.mode == "warm", record_phonemes=True)
        rec["warmup_pass"] = {k: warm[k] for k in ("pass_s", "synth_s", "samples", "audio_s")}
        passes = [one_pass(write_wav=args.mode == "warm", record_phonemes=False) for _ in range(args.passes)]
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
    if dump is not None:
        dump.close()
    rec["warnings"] = sorted(set(caught))
    benchlib.emit(rec)


if __name__ == "__main__":
    sys.exit(main())
