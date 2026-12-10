"""Shared helpers for the baseline benchmark scripts (bench/baseline_*.py).

Kept dependency-free at import time (stdlib only) so importing it does not move the
"import" part of the timed process around; numpy/soundfile are imported lazily.
"""
import hashlib
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys

SAMPLE_RATE = 24000


def read_corpus(path):
    """One utterance per line, exactly as Misha's system_reference.py: split on '\\n', drop one
    trailing empty line. Empty lines inside the file are kept (they produce no audio)."""
    lines = pathlib.Path(path).read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_wav(path, chunks):
    """Join float32 chunks and write one 24 kHz 16-bit PCM WAV (soundfile, like upstream)."""
    import numpy as np
    import soundfile as sf

    audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
    return int(audio.shape[0])


def pct(xs, q):
    """Linear-interpolated percentile (q in 0..100), numpy-compatible 'linear' method."""
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * q / 100.0
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summary(xs):
    if not xs:
        return {}
    return {
        "n": len(xs),
        "median": statistics.median(xs),
        "p95": pct(xs, 95),
        "min": min(xs),
        "max": max(xs),
        "mean": statistics.fmean(xs),
    }


def host_info():
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "loadavg_start": os.getloadavg(),
    }
    try:
        info["cpu_brand"] = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
        ).stdout.strip()
        info["perf_cores"] = int(subprocess.run(
            ["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True
        ).stdout.strip() or 0)
        info["eff_cores"] = int(subprocess.run(
            ["sysctl", "-n", "hw.perflevel1.physicalcpu"], capture_output=True, text=True
        ).stdout.strip() or 0)
    except Exception:  # noqa: BLE001 - informational only
        pass
    return info


def emit(record):
    """Print exactly one JSON line on stdout (the drivers parse the last stdout line)."""
    record["loadavg_end"] = os.getloadavg()
    sys.stdout.write(json.dumps(record) + "\n")
    sys.stdout.flush()
