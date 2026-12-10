"""Compare two Kokoro outputs (WAV files or float arrays): how close is audio B to reference A?

Importable (``from oracle.audio_compare import compare`` or put ``oracle/`` on sys.path) and a CLI.
Only numpy (+ soundfile to read WAVs, scipy for ASR resampling) is required; ASR is optional.

Metrics (all at 24 kHz; inputs are mono float in [-1, 1], 16-bit WAVs are read as float):

  len_a, len_b, len_diff        sample counts and len_b - len_a.

  Waveform (only when the lengths match exactly; otherwise None):
    corr                        Pearson correlation of the two waveforms.
    snr_db                      10*log10( sum(a^2) / sum((a-b)^2) ), A as the reference.
    max_abs_diff, rms_diff      max |a-b| and sqrt(mean((a-b)^2)).

  Spectral, on the common prefix of min(len_a, len_b) samples (``aligned`` says "exact" when
  the lengths match, "truncated" when they don't — then also see the DTW metric):
    STFT: periodic Hann window 1024, hop 256, frames fully inside the signal (no padding),
    i.e. n_frames = 1 + (n - 1024) // 256 (identical framing to kokoro-rust's G-SPEC).

    gspec_mean_abs_db           kokoro-rust's G-SPEC metric (tests/common_gates.rs), for
                                comparability with Misha's numbers: dB = 20*log10(max(|X|, 1e-5))
                                per bin, mean over all 513 bins x frames of |dB_a - dB_b|.

    mel_db_{median,p95,max,mean}
                                80-bin log-mel distance. Power spectrum |X|^2 -> 80 triangular
                                HTK-mel filters spanning 0..12000 Hz (unnormalized; a per-bin scale
                                cancels in a dB difference) -> dB = 10*log10(max(P, 1e-10)), then
                                both spectrograms are clamped below at (max dB of A over the whole
                                clip) - 80 dB, so near-silence differences cannot dominate.
                                Per-frame distance = RMSE over the 80 bins of (dB_a - dB_b), in dB;
                                reported as median / 95th percentile / max / mean over frames.

    mel_dtw_db_{median,p95,max,mean} (only with dtw=True)
                                Same per-frame RMSE, but frames paired along a DTW path
                                (steps (1,1),(1,0),(0,1), cost = per-frame RMSE) so that signals of
                                different lengths (e.g. one phoneme one frame longer) are compared
                                against the right frames. Statistics over the path pairs.

  ASR (only with asr=True; needs a Whisper model via mlx-audio, downloaded on first use):
    asr_text_a, asr_text_b, wer_b_vs_a, and with ref_text also wer_a / wer_b against that text.
    WER normalisation: lowercase, keep [a-z0-9'] words, everything else is a separator.

CLI:
  oracle/.venv/bin/python oracle/audio_compare.py A.wav B.wav [--dtw] [--asr] [--text "..."] [--json]
  oracle/.venv/bin/python oracle/audio_compare.py DIR_A DIR_B [--dtw]   # pairs *.wav by file name,
                                                                         # prints per-file + summary
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys

import numpy as np

SR = 24000
N_FFT = 1024
HOP = 256
N_MELS = 80
FMAX = 12000.0
MEL_DYN_RANGE_DB = 80.0


# --------------------------------------------------------------------------------------------- io

def load_wav(path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    return x, sr


def _as_array(x) -> np.ndarray:
    if isinstance(x, (str, pathlib.Path)):
        a, sr = load_wav(x)
        if sr != SR:
            raise ValueError(f"{x}: sample rate {sr}, expected {SR}")
        return a.astype(np.float64)
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    return a


# --------------------------------------------------------------------------------------- spectra

def _frames(x: np.ndarray) -> np.ndarray:
    if len(x) < N_FFT:
        return np.zeros((0, N_FFT))
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return x[idx]


_WIN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)  # periodic Hann


def stft_mag(x: np.ndarray) -> np.ndarray:
    """|STFT|, shape [frames, 513]."""
    return np.abs(np.fft.rfft(_frames(x) * _WIN, axis=1))


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(n_mels=N_MELS, n_fft=N_FFT, sr=SR, fmin=0.0, fmax=FMAX) -> np.ndarray:
    """[n_mels, n_fft//2+1] triangular HTK-mel filters (peak 1, unnormalized)."""
    freqs = np.arange(n_fft // 2 + 1) * sr / n_fft
    pts = _mel_to_hz(np.linspace(_hz_to_mel(fmin), _hz_to_mel(fmax), n_mels + 2))
    fb = np.zeros((n_mels, len(freqs)))
    for m in range(n_mels):
        lo, c, hi = pts[m], pts[m + 1], pts[m + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


_FB = mel_filterbank()


def log_mel_db(mag: np.ndarray) -> np.ndarray:
    """[frames, 80] in dB (10*log10 of mel power), before the relative clamp."""
    return 10.0 * np.log10(np.maximum((mag ** 2) @ _FB.T, 1e-10))


def _stats(prefix: str, d: np.ndarray) -> dict:
    if d.size == 0:
        return {f"{prefix}_median": None, f"{prefix}_p95": None, f"{prefix}_max": None, f"{prefix}_mean": None}
    return {
        f"{prefix}_median": float(np.median(d)),
        f"{prefix}_p95": float(np.percentile(d, 95)),
        f"{prefix}_max": float(np.max(d)),
        f"{prefix}_mean": float(np.mean(d)),
    }


def dtw_path(cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Plain DTW (steps (1,1),(1,0),(0,1)) on a [N, M] cost matrix; returns index arrays (i, j).

    Rows are computed vectorised: with t[j] = c[i,j] + min(D[i-1,j-1], D[i-1,j]),
    D[i,j] = min(t[j], c[i,j] + D[i,j-1]) = S[j] + cummin_k<=j (t[k] - S[k]), S = cumsum(c[i]).
    """
    n, m = cost.shape
    D = np.empty((n, m))
    D[0] = np.cumsum(cost[0])
    for i in range(1, n):
        c = cost[i]
        prev = D[i - 1]
        diag = np.concatenate(([np.inf], prev[:-1]))
        t = c + np.minimum(prev, diag)
        S = np.cumsum(c)
        D[i] = S + np.minimum.accumulate(t - S)
    # backtrack
    i, j = n - 1, m - 1
    pi, pj = [i], [j]
    while i > 0 or j > 0:
        if i == 0:
            j -= 1
        elif j == 0:
            i -= 1
        else:
            k = np.argmin((D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]))
            if k == 0:
                i, j = i - 1, j - 1
            elif k == 1:
                i -= 1
            else:
                j -= 1
        pi.append(i)
        pj.append(j)
    return np.array(pi[::-1]), np.array(pj[::-1])


# ---------------------------------------------------------------------------------------- compare

def compare(a, b, *, dtw: bool = False, asr: bool = False, ref_text: str | None = None,
            asr_model: str | None = None) -> dict:
    """Compare B against reference A. a, b: WAV paths or 1-D float arrays at 24 kHz."""
    a = _as_array(a)
    b = _as_array(b)
    out: dict = {"len_a": int(len(a)), "len_b": int(len(b)), "len_diff": int(len(b) - len(a))}

    if len(a) == len(b) and len(a) > 0:
        d = a - b
        ea, ed = float(np.sum(a * a)), float(np.sum(d * d))
        sa, sb = np.std(a), np.std(b)
        out["corr"] = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)) if sa > 0 and sb > 0 else None
        out["snr_db"] = (10 * math.log10(ea / ed) if ed > 0 else math.inf) if ea > 0 else None
        out["max_abs_diff"] = float(np.max(np.abs(d)))
        out["rms_diff"] = float(np.sqrt(np.mean(d * d)))
    else:
        out.update({"corr": None, "snr_db": None, "max_abs_diff": None, "rms_diff": None})

    n = min(len(a), len(b))
    out["aligned"] = "exact" if len(a) == len(b) else "truncated"
    ma_full, mb_full = stft_mag(a), stft_mag(b)
    nf = min(len(ma_full), len(mb_full))
    ma, mb = ma_full[:nf], mb_full[:nf]  # common prefix frames (== frames of the first n samples)
    assert nf == len(_frames(a[:n]))
    out["frames"] = int(nf)
    if nf:
        ga = 20 * np.log10(np.maximum(ma, 1e-5))
        gb = 20 * np.log10(np.maximum(mb, 1e-5))
        out["gspec_mean_abs_db"] = float(np.mean(np.abs(ga - gb)))
    else:
        out["gspec_mean_abs_db"] = None

    la_full, lb_full = log_mel_db(ma_full), log_mel_db(mb_full)
    floor = (la_full.max() if la_full.size else 0.0) - MEL_DYN_RANGE_DB
    la_full = np.maximum(la_full, floor)
    lb_full = np.maximum(lb_full, floor)
    per_frame = np.sqrt(np.mean((la_full[:nf] - lb_full[:nf]) ** 2, axis=1))
    out.update(_stats("mel_db", per_frame))

    if dtw and len(la_full) * len(lb_full) > 6e7:
        out["mel_dtw_skipped"] = "clip too long for full DTW (meant for per-line clips, < ~5 min)"
    elif dtw and len(la_full) and len(lb_full):
        # pairwise per-frame RMSE between all frames: ||x-y||^2 = |x|^2 + |y|^2 - 2 x.y
        x2 = np.sum(la_full ** 2, axis=1)[:, None]
        y2 = np.sum(lb_full ** 2, axis=1)[None, :]
        cost = np.sqrt(np.maximum(x2 + y2 - 2 * la_full @ lb_full.T, 0.0) / N_MELS)
        pi, pj = dtw_path(cost)
        out.update(_stats("mel_dtw_db", cost[pi, pj]))
        out["dtw_path_len"] = int(len(pi))

    if asr:
        ta, tb = transcribe(a, asr_model), transcribe(b, asr_model)
        out["asr_text_a"], out["asr_text_b"] = ta, tb
        out["wer_b_vs_a"] = wer(ta, tb)
        if ref_text is not None:
            out["wer_a"] = wer(ref_text, ta)
            out["wer_b"] = wer(ref_text, tb)
    return out


# -------------------------------------------------------------------------------------------- ASR

DEFAULT_ASR_MODEL = "mlx-community/whisper-small.en-mlx"
# The mlx-community Whisper conversions ship weights only; the tokenizer/feature-extractor files
# come from the matching OpenAI repo (a few hundred kB).
ASR_PROCESSOR = {"mlx-community/whisper-small.en-mlx": "openai/whisper-small.en",
                 "mlx-community/whisper-base.en-mlx": "openai/whisper-base.en",
                 "mlx-community/whisper-small-mlx": "openai/whisper-small"}
_ASR = {}


def transcribe(x, model: str | None = None) -> str:
    """Whisper (mlx-audio STT) transcription of a 24 kHz float array or WAV path. Greedy
    (temperature 0 first, mlx-audio's default fallback schedule), language forced to English."""
    from scipy.signal import resample_poly
    from mlx_audio.stt import load

    model = model or DEFAULT_ASR_MODEL
    if model not in _ASR:
        m = load(model)
        if getattr(m, "_processor", None) is None and model in ASR_PROCESSOR:
            from transformers import WhisperProcessor
            m._processor = WhisperProcessor.from_pretrained(ASR_PROCESSOR[model])
        _ASR[model] = m
    a = _as_array(x)
    a16 = resample_poly(a, 2, 3).astype(np.float32)  # 24 kHz -> 16 kHz
    r = _ASR[model].generate(a16, language="en", verbose=False)
    return r.text.strip()


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", s.lower().replace("’", "'"))


def wer(ref: str, hyp: str) -> float | None:
    r, h = _words(ref), _words(hyp)
    if not r:
        return None if not h else math.inf
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(r)


# -------------------------------------------------------------------------------------------- CLI

SUMMARY_KEYS = ["len_diff", "corr", "snr_db", "gspec_mean_abs_db", "mel_db_median", "mel_db_p95",
                "mel_db_max", "mel_dtw_db_median", "mel_dtw_db_max", "wer_b_vs_a"]


def _fmt(r: dict) -> str:
    parts = []
    for k in SUMMARY_KEYS:
        if k in r:
            v = r[k]
            parts.append(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}")
    return "  ".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="reference WAV (or directory of WAVs)")
    ap.add_argument("b", help="test WAV (or directory of WAVs with the same names)")
    ap.add_argument("--dtw", action="store_true", help="also DTW-aligned log-mel distance")
    ap.add_argument("--asr", action="store_true", help="also Whisper transcription + WER (slow, downloads a model)")
    ap.add_argument("--asr-model", default=None)
    ap.add_argument("--text", default=None, help="reference text for absolute WER")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a summary line")
    args = ap.parse_args(argv)

    pa, pb = pathlib.Path(args.a), pathlib.Path(args.b)
    if pa.is_dir():
        names = sorted(p.name for p in pa.glob("*.wav") if (pb / p.name).exists())
        rows = []
        for name in names:
            r = compare(pa / name, pb / name, dtw=args.dtw, asr=args.asr, asr_model=args.asr_model)
            r["file"] = name
            rows.append(r)
            if not args.json:
                print(f"{name}: {_fmt(r)}")
        agg = {"files": len(rows), "length_mismatches": sum(r["len_diff"] != 0 for r in rows)}
        for k in ("corr", "snr_db", "gspec_mean_abs_db", "mel_db_median", "mel_db_max", "mel_dtw_db_median"):
            v = [r[k] for r in rows if r.get(k) is not None]
            if v:
                agg[f"{k}_median_over_files"] = float(np.median(v))
                agg[f"{k}_worst_over_files"] = float(min(v) if k in ("corr", "snr_db") else max(v))
        print(json.dumps({"files": rows, "summary": agg}) if args.json else json.dumps(agg, indent=1))
    else:
        r = compare(pa, pb, dtw=args.dtw, asr=args.asr, ref_text=args.text, asr_model=args.asr_model)
        print(json.dumps(r, indent=1) if args.json else _fmt(r))


if __name__ == "__main__":
    sys.exit(main())
