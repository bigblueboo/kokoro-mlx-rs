# kokoro-mlx-rs

**The fastest Kokoro-82M text-to-speech engine on Apple Silicon.**

A native Rust inference engine for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) that treats the entire Apple Silicon SoC as a heterogeneous co-execution target — combining **fused FFT/Winograd custom Metal kernels inside [MLX](https://github.com/ml-explore/mlx)**, **hand-written ARM64 SME / NEON CPU kernels**, and an **opt-in Hybrid Direct + Spectral-ANE Neural Engine + Metal `IOSurface` pipeline**.

Give it a text file and it writes a 24 kHz 16-bit mono WAV (American English, matching upstream `lang_code='a'`).

### Headline Numbers (Apple M4 Pro, 31.1 min *Alice in Wonderland* ch. I–III)

- **450× real-time median / 461× best** (**4.15 s** locked median / **4.05 s** best warm model-resident; **5.06 s** external median / **4.97 s** min fresh CLI process) with the opt-in **Spectral-ANE + 8-Block N-Only ANE Frontend + Metal GPU Source/STFT** pipeline — synthesizing ~30 minutes of speech in **~4 seconds** warm (~**4.8–4.9 s** end-to-end including process start, weight load, G2P, and writing an ~89 MB WAV).
- **25.3×–30.8× faster** than upstream PyTorch CPU (`127.9 s`).
- **11.9×–14.5× faster** than `mlx-audio` (`60.3–60.5 s`).
- **4.1× faster** on corpus throughput than `kokoro-coreml`'s fastest paper path (`17.22 s` engine-only).
- **24.24 ms** median short-sentence latency (**35.49 ms** p95, **36.99 ms** max) on `--precision f16` hybrid (**4.7× faster** than `mlx-audio`, **7.4× lower p95** than `kokoro-coreml`'s SDK `261.6 ms`), and **27.63 ms** med / **42.38 ms** p95 in **default exact float32**.
- **Strict 251-line equivalence verified:** exact **44,808,600** samples, **0** phoneme / duration / length mismatches, and **1.0011** median mel ratio (**1.0074** worst line vs. `1.10` contract and `1.02` stretch gate) on the ANE N-only throughput champion.

---

## Performance

All timings were measured on the same **Apple M4 Pro** Mac mini (12-core CPU: 8P + 4E with 2 SME units, 16-core GPU, 16-core ANE with 32 MB on-chip SRAM, 48 GB LPDDR5X @ 273 GB/s, macOS 26.5.1) under warm filesystem, Metal shader, and `.mlmodelc` caches. Full tables, per-cycle logs, and reproduction commands are in [bench/RESULTS.md](bench/RESULTS.md), [bench/BASELINE.md](bench/BASELINE.md), and [bench/RIVALS.md](bench/RIVALS.md).

### 1. Corpus Throughput — 31.1 Minutes of Audio (251 lines, 44,808,600 samples, `af_heart`)

| Engine | Precision / Mode | Fresh Process (ext.) | Model-Resident | × Realtime | Speedup vs PyTorch CPU |
|---|---|---:|---:|---:|---:|
| Upstream Kokoro 0.9.4 (PyTorch CPU) | f32 | 127.93 s | 124.12 s | 14.6× | 1.0× |
| Upstream Kokoro 0.9.4 (PyTorch MPS) | f32 | 79.36 s | 68.25 s | 23.5× | 1.6× |
| `mlx-audio` 0.6.10 (Python MLX) | f32 | 60.53 s | 58.12 s | 30.8× | 2.1× |
| `kokoro-coreml` SDK (1 / 8 instances) | fp16 ANE+GPU | 50.63 s / 24.6 s | — | 39× / 80× | 2.5× / 5.2× |
| `FluidAudio` v0.18.6 (`KokoroAne` v3) | fp16 ANE | — | 44.6 s | 43× | 2.8× |
| `kokoro-coreml` paper path (`kokoro-bench --batch`)* | fp16 ANE+GPU | *(32.56 s w/ reloads)* | 17.22 s | 108× | 7.2× |
| `kokoro-mlx-rs` (True Rust Baseline, Round 3) | exact f32 (GPU) | 12.15 s | 11.87 s | 154× / 157× | 10.5× / 10.8× |
| **`kokoro-mlx-rs` (default)** | **exact f32 (GPU + CPU/SME)** | **11.06 s** *(1st: 10.05 s)* | **9.90–10.98 s** | **169×–189×** | **11.6×–12.5×** |
| **`kokoro-mlx-rs --precision f16`** | **f16 vocoder (GPU + CPU/SME)** | **8.38–9.60 s** | — | **194×–223×** | **13.3×–15.3×** |
| **`kokoro-mlx-rs` (Spectral-ANE + N-Only Front, `t3600` 2W)**† | **exact f32 F0 + fp16 ANE/Metal** | **5.06 s med** *(4.97 s min; 4.92 s int med)* | **4.15 s med** *(4.05 s best; 4.49–4.72 s late tail)* | **369× / 450×** *(461× best)* | **25.3× / 30.8×** |

*\* `kokoro-coreml`'s 17.22 s figure sums resident engine `wall_time_s` starting from pre-computed token IDs (excluding G2P, model reloads, and WAV I/O). All `kokoro-mlx-rs` times include full text-to-phoneme G2P and WAV encoding/output.*
*† Back-to-back 5× warm passes on the M4 Pro Mac mini ran `[4.096, 4.153, 4.122, 4.494, 4.716]` s (late-run thermal/scheduling tail ~400× RT); 5× consecutive fresh processes ran `[5.064, 5.137, 5.080, 5.029, 4.968]` s external (`4.84–4.99 s` internal) with zero spikes.*

### 2. Single-Utterance Latency (Model Resident)

**Short sentences** (`bench/corpus_short.txt`, 30 sentences × 5 reps = 150 runs, text in → full PCM on host):

| Engine | Median | p95 | Min / Max | Speedup vs PyTorch CPU |
|---|---:|---:|---:|---:|
| Upstream PyTorch CPU | 226 ms | 348 ms | — | 1.0× |
| Upstream PyTorch MPS | 140 ms | 216 ms | — | 1.6× |
| `mlx-audio` (fp32) | 114 ms | 177 ms | — | 2.0× |
| `FluidAudio` v3 | 69.8 ms | — | — | 3.2× |
| `kokoro-coreml` SDK | 41.9 ms | 261.6 ms | — | 5.4× *(reloads spike p95)* |
| `kokoro-mlx-rs` (True Rust Baseline) | 41.5 ms | 58.1 ms | — | 5.4× / 6.0× |
| **`kokoro-mlx-rs` (exact f32 hybrid, default)** | **27.63 ms** | **42.38 ms** | 17.49 / 43.77 ms | **8.2× / 8.2×** |
| **`kokoro-mlx-rs` (`--precision f16` hybrid)** | **24.24 ms** | **35.49 ms** | 15.68 / 36.99 ms | **9.3× / 9.8×** |

**Single long utterances** (acoustic stage: GPU-only exact f32 vs. Hybrid exact f32 vs. Hybrid Direct + Spectral-ANE):

| Fixture (Audio Length) | GPU-Only Exact f32 | Hybrid Exact f32 (GPU + CPU/SME) | **Hybrid Direct + Spectral-ANE** (fp16, ~51.8 dB SNR) |
|---|---:|---:|---:|
| `c0_hi` (1.25 s) | 11.4 ms | **9.4 ms** (133× RT) | 13.82 ms (90× RT) |
| `c1_fox` (4.65 s) | 29.6 ms | 22.5 ms (207× RT) | **16.03 ms** (290× RT) |
| `c4_10s` (12.50 s) | 68.7 ms | 51.8 ms (241× RT) | **31.66 ms** (395× RT) |
| `c7_25s` (26.93 s) | 147.1 ms | 111.7 ms (241× RT) | **53–63 ms** (426–507× RT; 2W `pack4`: 484–493× RT) |

---

## Why It's Fast

This is not a mechanical Python-to-Rust port. The 25×–31× speedup over upstream PyTorch (and 12×–15× over `mlx-audio`) comes from four architectural layers:

1. **Algorithmic rewrite of the iSTFTNet vocoder (~5× over `mlx-audio` on the GPU alone):**
   - Wide 1D convolutions (`k = 7, 11`) are converted into **FFT-domain overlap-save batched GEMMs** (`FftConv1d` / `ShortFftConv1d`), and `k = 3` convolutions use **Winograd `F(4, 3)`** (`WinoConv1d`).
   - AdaIN normalization, Snake1D activations, Winograd transforms, pocketfft-exact STFT, and threadgroup-cached iSTFT are **fused into custom Metal kernels** inside MLX (`crates/kokoro-mlx/src/{fftconv,adain,stft,istftnet}.rs`).
2. **Self-contained Hybrid Direct + Spectral-ANE backend (`crates/kokoro-mlx/src/ane_fft_bridge.mm`, `scripts/export_ane_fft.py`):**
   - Expresses wide `k = 7, 11` vocoder convolutions as **64-point unitary RFFT `groups=32` 1×1 convolutions** on the Neural Engine (cutting ANE MACs 2.2×–3.4× while keeping each frequency group inside M4 ANE's 32 MB on-chip SRAM) paired with **time-major Direct 1D-as-2D** for `k = 3` (`rb0, rb3`) to relieve GPU FFT traffic, plus polyphase ANE `nc0 / ups0 / ups1`.
   - Zero-copy `IOSurface` handoff between private per-bucket Metal command queues and direct ANE execution, a double-buffered 2-worker replica pool on `t3600` super-buckets, and a work-conserving bin packer (`76%` idle-fill threshold).
   - **Fused Metal GPU harmonic source + reflect-pad + 20-pt Hann `radf5/radf4` STFT** inside `cbPrep`, eliminating CPU source/STFT cost and MLX's `1.61 GB` `sine_noise` DRAM allocation while remaining packing-order invariant.
3. **Precision-aware 8-block `N`-Only ANE Frontend (`scripts/export_ane_front.py --with-n-only`):**
   - Running `F0` in FP16 degrades audio equivalence (`2.004` mel ratio) because sub-Hz pitch error integrates into cumulative harmonic phase drift. Keeping `F0[0..2] + F0_proj` **exact FP32** on CPU (`f0_only_st`) while fusing `N[0..2] + N_proj` into the 5-block M4 ANE decoder frontend (`F0_conv + N_conv + asr_res + encode + decode[0..3] + LeakyReLU`) halves F0/N compute while achieving **`1.0011`** median / **`1.0074`** worst-line mel equivalence.
4. **Whole-SoC CPU + SME + zero-overhead Rust systems layer:**
   - Parallel Rust G2P frontend, ALBERT + BiLSTM text/prosody stack using hand-written ARM64 SME assembly (with runtime feature detection and Accelerate/NEON fallback), zero-sync host voice-pack cache (`Voice::style_host`), FP16 Winograd decoder frontend (`--precision f16`), and Stage-1 hybrid CPU noise + MRF1 split (`--acoustic-hybrid on`) for single-request latency.

---

## Supported Hardware & Portability Caveats

> **Read this section before extrapolating M4 Pro benchmarks to other machines.** All headline numbers above were measured on one **Apple M4 Pro** (8P+4E CPU with 2 SME units, 16-core GPU, 16-core ANE / 32 MB SRAM, 48 GB unified memory @ 273 GB/s, macOS 26.5.1). Performance, optimal flags, and memory headroom vary materially across Apple Silicon generations and tiers:

### Apple Silicon Families & Tiers
- **M1 / M2 / M3 (no ARM64 SME, smaller ANE / SRAM):**
  - **CPU/SME fallback:** Every SME kernel is guarded by `hw.optional.arm.FEAT_SME` and falls back transparently to Apple Accelerate / NEON. Expect the CPU text side and CPU hybrid branches to run ~**1.5×–2.2× slower** than on M4, reducing short-sentence latency and text-side gains accordingly.
  - **ANE bucket sizing:** The `t3600` super-bucket (`{rb0, rb3} Direct + 6 FFT64`) and 2-worker replica pool were tuned for M4 Pro's 32 MB ANE SRAM and 273 GB/s memory bandwidth. On M1/M2/M3 (or Base M4 with 120 GB/s bandwidth), smaller buckets (`--ane-buckets 2400` or `1200`) and single-worker execution (`KOKORO_ANE_EXEC_WORKERS=1`) often avoid SRAM/bandwidth thrashing and run faster.
- **M-series Max / Ultra (32–80 GPU cores, 400–800 GB/s bandwidth):**
  - The GPU scales 2×–5× wider than our 16-core M4 Pro while the ANE stays 16 cores (32 on Ultra). On Max/Ultra chips, the MLX GPU path (`--precision f16` or exact f32) is proportionally much faster; for ANE co-execution, let the scheduler share work across GPU + ANE (omit `--ane-ratio 0.0` or tune `--ane-ratio` upward) rather than routing 100% of utterances to the ANE.
- **Fanless laptops (MacBook Air) & thermal throttling:**
  - Even on an actively cooled M4 Pro Mac mini, sustained back-to-back 31-minute passes warm from `4.09–4.15 s` to `4.49–4.72 s` (`~400× RT`). Fanless MacBooks will throttle sooner under simultaneous CPU + GPU + ANE load; pass `--acoustic-cpu-workers 0` (and/or `KOKORO_ANE_EXEC_WORKERS=1`) for lower heat, power, and contention on shared or battery-powered machines.
- **Unified memory footprint:**
  - Default MLX path peaks around **3.9–5.2 GB** (`--mlx-memory-mb 3072`, `--mlx-cache-mb 1024`).
  - The 2-worker `t3600` Spectral-ANE pool plus MLX weights works best on **16 GB+ unified memory** (tested on 48 GB). On **8 GB Macs**, use smaller buckets (`1200`), 1 ANE worker, `--acoustic-cpu-workers 0`, and lower `--mlx-cache-mb 512 --mlx-memory-mb 1536`.

### Operating System, Caching & Target Constraints
- **macOS version:** Default MLX path requires **macOS 14+**. Opt-in `--ane-dir` multi-function Core ML bundles require **macOS 15+** (tested on macOS 26.5.1).
- **Private ANE framework SPIs (opt-in Spectral-ANE only):** The Spectral-ANE bridge (`ane_fft_bridge.mm`) uses Apple's private `AppleNeuralEngine.framework` (`_ANEInMemoryModel`) for zero-XPC dispatch. Future macOS updates could change or restrict private SPIs; the default MLX GPU+CPU path (`kokoro synth` without `--ane-dir`) uses only public Metal/MLX/Accelerate APIs and is unaffected.
- **Cold-cache vs. warm-cache startup:** Exporting an ANE bundle (`export_ane_fft.py` / `export_ane_front.py`) is a one-time ~15–20 s step, and the **first run** of a new bundle compiles `.mlpackage → .mlmodelc` (~8–15 s, cached in `$KOKORO_ANE_CACHE`). Reported "fresh process" numbers (`4.97–5.06 s`) assume warm OS filesystem, Metal shader, and `.mlmodelc` caches.
- **Binary portability:** `.cargo/config.toml` sets `-C target-cpu=native` for `aarch64-apple-darwin` to enable local CPU scheduling and ARMv8.2+ atomics. Remove or override `RUSTFLAGS` when compiling portable binaries for older M-series Macs.
- **Non-Apple-Silicon platforms (Linux / Windows / x86_64 / NVIDIA / AMD):** `kokoro-mlx` rejects non-`aarch64-apple-darwin` targets at compile time (`compile_error!`). For x86_64 and NVIDIA GPUs, see Misha Denil's [kokoro-rust](https://github.com/mdenil/kokoro-rust).

### Software Prerequisites
- **Xcode + Metal Toolchain:** `mlx-sys` compiles MLX and its Metal shaders from source via `xcrun metal`. On modern Xcode installs, fetch the Metal toolchain once:
  ```sh
  xcodebuild -downloadComponent MetalToolchain
  ```
- **CMake** (for `mlx-sys`) and a **stable Rust toolchain** (tested with `rustc 1.97`).
- **Python 3 + `coremltools >= 9.0` + PyTorch** *(only needed once if exporting optional `--ane-dir` bundles or running equivalence/frontend scripts)*.
- **eSpeak NG** *(optional, for out-of-vocabulary words)*: loaded dynamically via `dlopen` if installed (`brew install espeak-ng`). Not linked or bundled.

---

## Setup & Usage

### 1. Download Model Weights & Prepare Frontend Data

The repository does not bundle weights or lexicons.

- **Model weights (`hexgrad/Kokoro-82M`):** Download `config.json`, `kokoro-v1_0.pth`, and `voices/*.pt` from [huggingface.co/hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M). `kokoro` automatically finds them in the standard Hugging Face cache (`~/.cache/huggingface/hub/models--hexgrad--Kokoro-82M/snapshots/...`), in `$KOKORO_MODEL_DIR`, or via `--model-dir DIR`.
- **Frontend assets (misaki 0.9.4 lexicons + spaCy `en_core_web_sm` 3.8.0):** Export into `fixtures/frontend/` using the provided script (from a Python env matching `oracle/requirements.txt`):
  ```sh
  scripts/frontend/prepare_assets.sh
  ```
  Override the location with `$KOKORO_FRONTEND_DIR` or `--frontend-dir DIR`.

### 2. Build

```sh
cargo build --release
```

### 3. Synthesize Audio

Each line of the input text file becomes one utterance in a single 24 kHz 16-bit mono WAV:

```sh
# Default: exact float32 (GPU + CPU/SME), highest numerical fidelity
target/release/kokoro synth book.txt -o book.wav

# Choose voice, speaking rate (0.1–10.0), and dump timing stats
target/release/kokoro synth book.txt -o book.wav --voice bf_emma --speed 1.1 --stats stats.json

# Faster vocoder in f16 (223× RT on M4 Pro, ~0.001 dB excess log-mel over upstream floor)
target/release/kokoro synth book.txt -o book.wav --precision f16

# Lower CPU usage on shared or battery-powered machines (GPU-only vocoder)
target/release/kokoro synth book.txt -o book.wav --acoustic-cpu-workers 0
```

### 4. Optional Self-Contained Spectral-ANE + N-Only Frontend Setup (Up to 450×–461× RT)

No external checkpoints or repositories are needed — export the Core ML bundles directly from `fixtures/weights.safetensors`:

```sh
# 1. Export Pareto-optimal Hybrid Direct + Spectral-ANE t3600 super-bucket
#    (use 2400:544:2784 or 1200:320:1472 on M1/M2/M3 or 8 GB Macs)
python3 scripts/export_ane_fft.py \
  --out-dir /tmp/ane_bundle \
  --buckets 3600:768:4096 \
  --hybrid-direct

# 2. Export 8-block N-only ANE decoder frontend (keeps F0 exact FP32!)
python3 scripts/export_ane_front.py \
  --out-dir /tmp/ane_bundle \
  --with-n-only

# 3. Run max-throughput synthesis (auto-selects --text-threads 1 with ANE frontend)
KOKORO_ANE_EXEC_WORKERS=2 KOKORO_ANE_PREP_THREADS=2 KOKORO_ANE_PREP_GPU=0 \
target/release/kokoro synth book.txt -o book.wav \
  --ane-dir /tmp/ane_bundle --ane-buckets 3600 \
  --ane-ratio 0.0 --ane-min-tokens 0 --warm-up-frames 0
```

Compiled `.mlmodelc` bundles are cached automatically in `$KOKORO_ANE_CACHE` (default `~/Library/Caches/kokoro-mlx-ane`, keyed by SHA-256 `plan_hash`).

### 5. Benchmark

```sh
# Model-resident corpus throughput (warm, JSON on stdout)
target/release/kokoro bench bench/corpus_alice_ch1-3.txt --mode warm --passes 5

# Short-sentence resident latency (f16 hybrid champion: ~24.2 ms med / 35.5 ms p95 on M4 Pro)
target/release/kokoro bench bench/corpus_short.txt --mode latency --passes 5 \
  --precision f16 --acoustic-cpu-workers 8 --acoustic-hybrid on

# Full CLI help
target/release/kokoro --help
```

---

## Correctness & Equivalence

Verified against upstream `kokoro 0.9.4` on PyTorch CPU (`float32`) — details in [bench/EQUIVALENCE.md](bench/EQUIVALENCE.md) and [bench/RESULTS.md](bench/RESULTS.md):

- **Workspace release test suite:** **110+ tests passing** (`cargo test --release --workspace -- --test-threads=1`, 0 library/CLI compiler warnings), including 2,500+ boundary cases for custom Metal kernels, fault-injection scheduler tests, CPU vocoder parity, and Cycle 10 release-gate hardening ([cycle10_hardening.rs](crates/kokoro-mlx/tests/cycle10_hardening.rs): exhaustive 65,536-pattern `array_from_f16_bits` bit-exact round-trip, `forward_hybrid_from_xpre_fn` reference parity & error recovery, ANE frontend `1..1152` boundary & IOSurface padding-isolation checks, and `source_sig_gpu` silent-frame NaN guard & packing-order invariance).
- **Stage-by-stage exactness (default f32):** Every model stage matches upstream PyTorch within `≤ 1e-4` relative L2 (most `2e-6`–`5e-6`).
- **Durations & sample counts:** Identical to upstream on **256/256** Alice corpus chunks (**44,808,600** exact samples) and 685 chunk/speed test combinations across 5 voices and speeds `0.70–1.40`. *(Note: pre-rounding durations differ by up to `~5e-4` frames, so synthetic inputs placed within `5e-4` of a `k + 0.5` rounding boundary can flip by 1 frame.)*
- **Full-corpus 251-line audio equivalence (`bench/equivalence.py`, limit `1.10`):**
  - Default exact f32: **PASS** — median mel ratio **1.0006**, worst **1.0349**.
  - **Spectral-ANE + N-Only Frontend (`t3600` 2W):** **PASS** — median mel ratio **1.001121**, worst **1.007438** (passes both `1.10` contract and `1.02` stretch gate; `0.5441 dB` vs. `0.5435 dB` upstream seed-to-seed floor; `corr = 0.99446`).
  - **`--precision f16` hybrid (FP16 frontend + f16 generator):** **PASS** — median mel ratio **1.002457**, worst **1.037482** (`0.5448 dB` mel; `corr = 0.99444`).
- **Determinism:** Output is deterministic for a fixed seed across scheduler thread counts, chunk ordering, and ANE batch packing order.

---

## Project Structure & Documentation

- `crates/kokoro-frontend` — Rust port of misaki English G2P, spaCy tokenizer/tagger, number reading, chunking, and optional `dlopen` eSpeak NG fallback.
- `crates/kokoro-mlx` — Native `.pth`/`.pt` loader, CPU+SME text/prosody stack, MLX + custom Metal FFT/Winograd vocoder, native CPU vocoder, and Objective-C++ Core ML / Spectral-ANE / Metal `IOSurface` bridges (`ane_bridge.mm`, `ane_fft_bridge.mm`).
- `crates/kokoro-cli` — `kokoro` binary with parallel frontend, deterministic multi-lane scheduler, work-conserving ANE packer, and `synth`/`bench`/`batch` subcommands.
- `scripts/export_ane_fft.py` & `scripts/export_ane_front.py` — Self-contained Core ML exporters for Hybrid Direct + Spectral-ANE buckets and the 8-block N-only ANE frontend.
- [bench/RESULTS.md](bench/RESULTS.md) — Complete benchmark history across Rounds 1–7 and Cycles 1–10.
- [bench/RIVALS.md](bench/RIVALS.md) — Head-to-head measurements against `kokoro-coreml`, `FluidAudio`, and `mlx-audio`.
- [bench/EQUIVALENCE.md](bench/EQUIVALENCE.md) — Numerical contract and multi-seed audio validation.
- [docs/THREADING.md](docs/THREADING.md) — Soundness audit for sharing the MLX acoustic model across threads.
- [docs/perf/](docs/perf/) & [journal/](journal/) — Detailed optimization logs and progress chart.

---

## License & Attribution

Licensed under the **Apache License 2.0** ([LICENSE](LICENSE)). See [THIRD_PARTY.md](THIRD_PARTY.md) for full notices and license texts.

- English frontend, PyTorch checkpoint reader, and CLI architecture adapted from [kokoro-rust](https://github.com/mdenil/kokoro-rust) by Misha Denil (Apache-2.0).
- Opt-in folded Neural Engine + Metal hybrid generator architecture and base Metal kernels adapted from [kokoro-coreml](https://github.com/mattmireles/kokoro-coreml) by Matt Mireles (Apache-2.0).
- Model architecture and weights: [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) by hexgrad (Apache-2.0), based on StyleTTS 2 and iSTFTNet.
- Numerics ported from SLEEF (Boost-1.0), pocketfft (BSD-3-Clause), and Cephes.
