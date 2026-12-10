# Baselines: upstream Kokoro (PyTorch) and mlx-audio on this machine

Measured 2026-12-09 on the shared M4 Pro Mac mini (12 cores: 8 performance + 4 efficiency, 48 GB,
macOS 26.5.1). Raw records: `bench/results/raw/`. Summary: `bench/results/baseline.json`
(regenerate with `oracle/.venv/bin/python bench/summarize_baselines.py`).

## Headline

Whole command on `bench/corpus_alice_ch1-3.txt`: 251 lines, voice `af_heart`, 44,808,600 samples =
**1867.0 s (31.1 min) of audio**. Each run is a fresh process writing one 24 kHz 16-bit WAV. The disk
cache was warmed first.

| config | whole command, median (range) | RTF | × realtime | model resident, full pass | short-sentence latency, median / p95 |
|---|---|---|---|---|---|
| **torch-cpu** (upstream, reference) | **127.93 s** (127.7–134.7) | 0.0685 | 14.6× | 124.1 s | 226 / 348 ms |
| torch-mps (upstream on GPU) | 79.36 s (78.4–79.6) | 0.0425 | 23.5× | 68.3 s | 140 / 216 ms |
| **mlx-fp32** (mlx-audio default) | **60.53 s** (60.2–67.4) | 0.0324 | 30.8× | 58.1 s | 114 / 177 ms |
| mlx-bf16 (mlx-audio, params cast) | 61.20 s (61.1–61.7) | 0.0328 | 30.5× | 59.6 s | 114 / 181 ms |

RTF is wall time divided by audio duration (lower is better); × realtime is the inverse.

**4× targets for the Rust engine** (same corpus, whole command): ≤ 32.0 s against upstream
torch-cpu, and ≤ 15.1 s against the fastest Python baseline here (mlx-audio, 60.53 s). For
reference, Misha's kokoro-rust took 5.06 s on an RTX 4090, where his Python baseline took 52.46 s.

## Every run

### Cold: whole command, fresh process each run
In the run lists, `*` marks a run during which another job on the machine was seen running at the
same time (details under Contention below). `?` marks a run from the first round, which had no
sampler; its start and end snapshots showed nothing else running. Runs r1–r3 came from the first
round; r4–r6 came from a second round, which recorded contention every 5 s.

| config | external wall s, r1…r6 | headline median (runs used) | in-process total | import / load / synth (medians) | peak RSS |
|---|---|---|---|---|---|
| torch-cpu | 134.74?, 127.77?, 134.13*, 128.09, 127.69, 131.90* | 127.93 (r1 r2 r4 r5) | 127.52 | 1.94 / 1.28 / 124.10 | ~6.0 GB |
| torch-mps | 79.54?, 78.42?, **179.41***, 79.18, 79.60, 79.48* | 79.36 (r1 r2 r4 r5) | 78.90 | 1.95 / 1.45 / 74.98 | ~4.6 GB |
| mlx-fp32 | 67.36?, 60.76?, 60.53?, 60.27, 60.18, 60.02* | 60.53 (r1–r5) | 60.30 | 0.14 / 2.16 / 57.49 | ~1.15 GB |
| mlx-bf16 | 61.72?, 61.20?, 61.16?, 61.12, 61.29, 62.86* | 61.20 (r1–r5) | 60.97 | 0.14 / 2.06 / 58.59 | ~0.85 GB |

Over all 6 runs, including contended ones, the medians are 130.00 / 79.51 / 60.40 / 61.25 s.
Torch-mps r3 (179 s) overlapped with another engineer's `cargo test -p kokoro-mlx` GPU test, so it
is excluded. Cache-warm runs, untimed and not in the table: torch-cpu 132.9 s, torch-mps 160.5 s
(the first MPS run also compiles Metal kernels), mlx-fp32 64.7 s, mlx-bf16 63.0 s.

### Model resident (warm)
One process loads the model and runs one untimed warm-up pass over ch1–3, then 3 timed passes.
Each pass includes G2P and writing the WAV, like a cold run. All of these runs overlapped with other
jobs, so every run is listed. The headline is the run with the lowest median.

| config | run | timed passes s | median | warm-up pass s |
|---|---|---|---|---|
| torch-cpu | warm-torch-cpu* | 132.04, 125.44, 125.46 | 125.46 | 124.2 |
| torch-cpu | warm-torch-cpu-b* | 126.64, 142.12, 135.91 | 135.91 | 126.6 |
| torch-cpu | **warm-torch-cpu-c*** | 134.51, 123.92, 124.12 | **124.12** | 129.3 |
| torch-mps | warm-torch-mps* | 68.63, 67.60, 68.61 | 68.61 | 74.9 |
| torch-mps | **warm-torch-mps-b*** | 68.90, 68.10, 68.25 | **68.25** | 75.9 |
| mlx-fp32 | **warm-mlx-fp32*** | 57.65, 58.34, 58.12 | **58.12** | 57.6 |
| mlx-fp32 | warm-mlx-fp32-b* | 58.55, 57.74, 58.38 | 58.38 | 58.2 |
| mlx-bf16 | warm-mlx-bf16* | 61.76, 63.28, 60.88 | 61.76 | 62.1 |
| mlx-bf16 | **warm-mlx-bf16-b*** | 59.78, 59.54, 59.58 | **59.58** | 59.6 |

### Short-sentence latency (`bench/corpus_short.txt`)
One process loads the model, runs one untimed warm-up pass over the 30 sentences (115.3 s of audio),
then 5 repetitions of every sentence. Latency is measured per sentence, from the text going in to
the whole utterance's audio being on the host as numpy. It includes G2P and is not streaming.
Statistics are over 150 samples (30 sentences × 5).

| config | runs: median / p95 / max ms | headline median / p95 |
|---|---|---|
| torch-cpu | 234/337/517*, **226/348/502***, 240/372/470* | 226 / 348 ms |
| torch-mps | 151/227/408*, **140/216/251***, 143/217/253* | 140 / 216 ms |
| mlx-fp32 | 151/253/370*, **114/177/185***, 138/222/249* | 114 / 177 ms |
| mlx-bf16 | 140/208/243*, **114/181/191** (uncontended) | 114 / 181 ms |

The fastest sentence took 139 ms on torch-cpu, 85 ms on torch-mps, 69 ms on mlx-fp32 and 73 ms on
mlx-bf16. `per_sentence_median_s` in baseline.json has the per-sentence breakdown.

## How it was measured

- **Protocol** (Misha Denil's `bench/system_reference.py --single-wav`): the corpus is split on
  `\n`, and the pipeline is called once per line. The chunk audio of all lines is joined and
  written once at the end with soundfile, as a 24 kHz PCM_16 WAV.
  - Torch: `KPipeline(lang_code='a', repo_id='hexgrad/Kokoro-82M', device=…)` then
    `pipe(line, voice='af_heart')`, with kokoro 0.9.4 and misaki 0.9.4.
  - mlx-audio: `load_model(repo)` then `model.generate(line, voice='af_heart', lang_code='a')`, its
    public API. That call reloads the voice on every line and clears the MLX cache after every
    segment; this is the library's normal behaviour and was left as is.
  - Every segment's audio is converted to numpy inside the timed region. For MLX this forces
    evaluation; `Model.__call__` also calls `mx.eval` itself. For torch, `KModel.forward` already
    calls `.cpu()`.
- **External time** is `/usr/bin/time -l` wall time ("real") around the Python process. It is the
  headline number. The command is `heavy /usr/bin/time -l python …`, so time spent queued for a
  `heavy` slot is not counted. Note that `heavy` runs commands at low priority (nice), as it does for
  every heavy job on this machine.
- **Internal time** is measured from the first statement of the script, before importing torch,
  numpy or mlx, to the end of the WAV write. Interpreter start-up accounts for the roughly 0.4 s
  between internal and external time. The JSON also records:
  - `import_s`: import time. mlx-audio imports most of its code lazily inside `load_model`, so for
    the MLX configs that time is counted in `load_s` instead.
  - `load_s`: model, voice and G2P construction.
  - `synth_s`: all lines.
  - `pass_s`: `synth_s` plus the WAV write.
  - per-line latencies and chunks per line.
- **Disk cache warm:** each config ran once untimed first. The timed runs were then interleaved
  across configs (r1: cpu, mps, fp32, bf16; r2: …).
- **Environment:**
  - `HF_HUB_OFFLINE=1`, so weights and voices resolve from the local HF cache with no network
    round-trip inside the timing. Without it, kokoro and huggingface_hub make HEAD requests.
  - `TOKENIZERS_PARALLELISM=false`.
  - torch's default thread count: `torch.get_num_threads()` = 8 (the performance cores), 12 interop
    threads.
- **Versions:**
  - Python 3.12, torch 2.15.0, kokoro 0.9.4, misaki 0.9.4, spaCy 3.8.18 with en_core_web_sm 3.8.0.
  - mlx 0.32.5, mlx-audio 0.6.10 (identical to `reference/repos/mlx-audio` at c69a7fc), numpy 2.5.5.
  - `oracle/requirements.txt` pins all of these.
- **Load:**
  - Every run's `heavy status` and `uptime` at start and end are in `raw/<run>.meta`. The
    1-minute load average at run start was 1.9–8.2, and swap was 0–7 GB; the breaker stayed ok and
    nothing was stopped.
  - Second-round runs also have `raw/<run>.contention`, which lists every other heavy job seen
    while they ran.
- **Correctness of the outputs:**
  - torch-cpu, torch-mps and mlx-fp32 all produced exactly 44,808,600 samples (256 model chunks).
    That is identical to the sample count Misha reports for upstream Python on CUDA.
  - mlx-bf16 produced 44,796,600 samples, because bf16 changes predicted durations.
  - The phoneme dump of the torch-cpu run matches kokoro-rust's `bench/corpus_alice_ch1.chunks.jsonl`
    chunk for chunk (69/69 chunks on ch1).

### Contention (honest caveat)
`heavy` admits up to 5 jobs at once, and other projects ran heavy jobs during most of this session:
`npm run voice` (another TTS job), `npx playwright test`, `vitest`, and the kokoro-mlx
`cargo test`. Runs flagged `*` overlapped with one of these.

The GPU configs (mlx, torch-mps) are very stable under that load, apart from the one MPS outlier.
Torch-cpu is the most sensitive: its cold runs spread 127.7–134.7 s, and warm passes spread
123.9–142.1 s. The torch-cpu numbers are therefore best read as "~124–128 s on a quiet machine".
The 4× comparison should be re-run with `bench/run_baselines.sh`, alternating with the Rust engine,
when the machine is quiet.

## What was not measured / didn't work
- **No true bf16 mlx-audio checkpoint exists.** `mlx-community/Kokoro-82M-bf16`, the checkpoint
  mlx-audio's README and docs name for Kokoro, stores **float32** tensors. It is byte-identical to
  `prince-canuma/Kokoro-82M` (sha256 `4e9ecdf0…`, 327 MB). So "mlx-fp32" is simply mlx-audio's
  default. "mlx-bf16" is that model after `model.set_dtype(mx.bfloat16)`.
  - It is no faster: 61.2 s against 60.5 s.
  - It is not equivalent: predicted durations change on 6 of 10 test lines, and the waveform is
    unrelated (see the noise floor table).
  - Only the peak RSS shrinks.
- Torch-MPS needs `PYTORCH_ENABLE_MPS_FALLBACK=1`; KPipeline refuses `device='mps'` without it.
  - It runs without any fallback warning (no op fell back to CPU) and produces the same durations
    and length as CPU.
  - **Its audio is measurably different from CPU, beyond the noise floor** (below). Everything
    up to the decoder input matches CPU to about 1e-6 relative error.
  - The divergence starts in the vocoder's harmonic source: SineGen's phase accumulation differs
    by about 4e-3 relative error between CPU and MPS, even with identical injected noise. The STFT
    phase of near-silent bins amplifies that to about 22% relative waveform difference.
  - So MPS is not a valid equivalence reference; use torch-cpu. This sensitivity of the SineGen
    phase path also matters for the Rust engine (kokoro-rust's OQ-2/OQ-9 notes say the same).
- No ch1-only fallback was needed; every config finished ch1–3 in well under 6 minutes.
- Not measured:
  - time-to-first-audio when streaming (the latency above is the whole sentence);
  - batch or concurrent synthesis;
  - power draw;
  - torch with a non-default thread count;
  - `mx.compile` variants of mlx-audio.

## Upstream noise floor (run-to-run variation)

Upstream draws random numbers in the vocoder on every forward:
- `istftnet.py` l.150 `torch.rand` (SineGen phase init; its effect never reaches the output, per
  kokoro-rust OQ-2);
- l.205 `torch.randn_like` (additive noise on the harmonic source);
- l.253 (SourceModule noise; unused by the Generator).

Two legitimate upstream runs therefore differ. `bench/noise_floor.py` synthesized the first 10
lines of `corpus_alice_ch1.txt` (2.9 min of audio, short and long lines, including chunked ones) on
CPU with `torch.manual_seed(s)` before each line. It compared the lines pairwise with
`oracle/audio_compare.py` on float arrays (no 16-bit quantization). Results are in
`bench/results/noise_floor.json`.

| comparison | line pairs | len ≠ | corr median / min | SNR dB median / min | G-SPEC dB median / max | mel dB: median of per-line medians | mel dB: max p95 | mel dB: max of maxes |
|---|---|---|---|---|---|---|---|---|
| **upstream CPU, seed pairs (1,2) (3,4) (5,6): noise floor** | 30 | 0 | **0.9945 / 0.9933** | **19.5 / 18.7** | **1.28 / 1.35** | **0.556** | **1.21** | **4.05** |
| upstream CPU, same seed twice | 10 | 0 | 1 / 1 | ∞ (bit-identical 10/10) | 0 | 0 | 0 | 0 |
| upstream CPU, same seed, 8 threads vs 1 | 10 | 0 | 1 / 1 | 113 / 110 (8/10 bit-identical) | 0 / 0.0003 | 0 | 0.0003 | 0.0007 |
| CPU vs MPS (seed 1 each) | 20 | 0 | 0.9717 / 0.9688 | 12.5 / 12.1 | 3.37 / 3.46 | 2.23 | 5.40 | 7.56 |
| MPS vs MPS, seeds 1 vs 2 | 10 | 0 | 0.9878 / 0.9849 | 16.1 / 15.2 | 2.19 / 2.32 | 1.01 | 1.98 | 6.10 |
| CPU vs mlx-audio fp32 | 20 | 0 | 0.9934 / **0.5447** | 18.7 / **0.5** | 1.54 / 2.35 | 0.836 | 3.15 | 5.41 |
| mlx-audio fp32, seeds 1 vs 2 | 10 | 0 | 0.9948 / 0.9938 | 19.8 / 19.1 | 1.27 / 1.33 | 0.556 | 1.18 | 3.26 |
| CPU vs mlx-audio bf16 | 10 | **6** | 0.228 / 0.083 | −1.8 / −2.5 | 6.21 / 11.8 | 2.21 (DTW-aligned: 1.83) | 27.7 | 47.1 |

The same check on the **whole ch1–3 corpus** (`bench/compare_corpus_wavs.py` on the cold-run WAVs,
split per line, 251 lines) was done on 16-bit WAVs. Quantization noise raises G-SPEC in near-silence
but barely moves the mel metric.

| whole corpus, per line | len ≠ | corr median / worst | SNR median / worst | G-SPEC median / worst | mel median: median / worst line | mel max: worst |
|---|---|---|---|---|---|---|
| torch-cpu r1 vs r2 (unseeded): **noise floor** | 0/251 | 0.9946 / 0.9910 | 19.6 / 17.5 | 1.70 / 2.22 | **0.543 / 0.595** | 4.28 |
| mlx-fp32 r1 vs r2 | 0/251 | 0.9945 / 0.9867 | 19.6 / 15.8 | 1.69 / 2.21 | 0.548 / 0.623 | 4.82 |
| torch-cpu vs torch-mps | 0/251 | 0.9717 / 0.9573 | 12.5 / 10.8 | 3.65 / 3.91 | 2.09 / 2.42 | 8.19 |
| torch-mps r1 vs r2 | 0/251 | 0.9877 / 0.9768 | 16.1 / 13.3 | 2.59 / 3.08 | 0.977 / 1.08 | 6.18 |
| torch-cpu vs mlx-fp32 | 0/251 | 0.9933 / **0.381** | 18.6 / **−0.8** | 1.99 / 2.86 | 0.816 / 1.12 | 6.22 |

What this means for equivalence tolerances:
- **Durations are deterministic.** Two upstream runs never differ in length, so any length mismatch
  is a real difference in the duration predictor or its rounding.
- **Upstream CPU is bit-deterministic for a given seed.** The noise is the only source of
  run-to-run variation. Thread count changes the output only at about −110 dB.
- **Floor for unfrozen noise, per line:**
  - log-mel distance: median ≈ 0.55 dB (per-line median ≤ 0.6 dB), p95 ≤ 1.3 dB, frame max ≤ 4.3 dB;
  - SNR ≈ 19.5 dB (≥ 17.5);
  - correlation ≈ 0.9945 (≥ 0.991);
  - G-SPEC ≈ 1.3 dB on float audio or 1.7 dB on 16-bit audio.

  A natural tolerance is "within about 1.5–2× of the floor": per-line mel median ≤ ~1 dB, with
  lengths equal.
- **Waveform correlation and SNR are fragile.** mlx-audio fp32 sits at 0.8 dB mel median, about 1.5×
  the floor, which sounds the same. Yet on 3 of 10 lines (and on ch1–3, worst line corr 0.38) its
  correlation collapses, because a small difference in F0 / phase accumulates over a long line.
  Use mel distance (and DTW mel for length mismatches) as the primary metric. Use correlation and
  SNR only with frozen, injected noise, where bit-level parity is possible (Misha's approach: inject
  upstream's `randn` draws verbatim).

## How to run

All commands are run from the repo root. Every heavy command must go through `heavy`.

```sh
# Full suite: cache-warm + 3 cold reps × 4 configs, warm passes, latency. About 1.5 h on a quiet machine.
bench/run_baselines.sh
#   knobs:
#     PHASES="cold warm latency"
#     CONFIGS="torch-cpu torch-mps mlx-fp32 mlx-bf16"
#     REPS=3  WARM_PASSES=3  LAT_REPS=5
#     REP_START=4 SKIP_CACHEWARM=1   # extra reps
#     TAG=-b                         # suffix for warm/latency run names
#     CORPUS_torch_mps=bench/corpus_alice_ch1.txt   # per-config corpus
#     WAV_DIR=…
oracle/.venv/bin/python bench/summarize_baselines.py      # -> bench/results/baseline.json + tables

# Single runs (prints one JSON line on stdout)
heavy oracle/.venv/bin/python bench/baseline_torch.py --device cpu --corpus bench/corpus_alice_ch1-3.txt \
    --out /tmp/torch.wav --dump-phonemes /tmp/phonemes.jsonl         # --mode cold (default)
heavy oracle/.venv/bin/python bench/baseline_torch.py --device mps --mode warm --passes 3 --corpus bench/corpus_alice_ch1.txt --out /tmp/x.wav
heavy oracle/.venv/bin/python bench/baseline_torch.py --device cpu --mode latency --passes 5 --corpus bench/corpus_short.txt
heavy oracle/.venv/bin/python bench/baseline_mlx_audio.py [--dtype bfloat16] --corpus bench/corpus_alice_ch1-3.txt --out /tmp/mlx.wav
#   other flags: --seed N (fixed RNG per pass), --threads N (torch), --model <repo> (mlx)

# Noise floor
heavy oracle/.venv/bin/python bench/noise_floor.py --lines 10 --out bench/results/noise_floor.json

# Audio comparison (B against reference A)
oracle/.venv/bin/python oracle/audio_compare.py A.wav B.wav [--dtw] [--asr --text "..."] [--json]
oracle/.venv/bin/python oracle/audio_compare.py DIR_A DIR_B --dtw        # per-file, matched by name
oracle/.venv/bin/python bench/compare_corpus_wavs.py A.wav B.wav \
    --lens-a bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl [--lens-b B_phonemes.jsonl] --out cmp.json
```

`bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl` gives, per line, the text, every chunk's
phoneme string and grapheme span, its sample count, and upstream's `pred_dur`. Use it to drive the
Rust engine on identical phonemes, and to split whole-corpus WAVs per line.

`oracle/audio_compare.py` metric definitions are in its docstring:
- **G-SPEC:** kokoro-rust's metric. Mean |Δ| of 20·log10(max(|STFT|, 1e-5)), over all bins and
  frames, using periodic Hann(1024) with hop 256 and no padding.
- **mel dB:** per frame, the RMSE over 80 HTK-mel bands (0–12 kHz) of 10·log10 mel power. Both
  signals are clamped at the reference's max − 80 dB. Reported as median / p95 / max / mean over
  frames.
- **mel DTW:** the same distance, with frames paired along a DTW path. Use it when lengths differ.
- **ASR (optional):** Whisper small.en through mlx-audio. Its tokenizer files come from
  `openai/whisper-small.en`, because the mlx-community conversion ships weights only. It reports
  WER between the two transcripts, and against a reference text if one is given. Checked on
  3 Alice lines: torch-cpu and mlx-bf16 both have WER 0.
