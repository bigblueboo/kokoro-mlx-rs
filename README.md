# kokoro-mlx-rs

**The fastest Kokoro-82M text-to-speech engine on Apple Silicon.**

A native Rust inference engine for [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) that treats the entire Apple Silicon SoC as a heterogeneous co-execution target — combining **fused FFT/Winograd custom Metal kernels inside [MLX](https://github.com/ml-explore/mlx)**, **hand-written ARM64 SME / NEON CPU kernels**, and an **opt-in Neural Engine + Metal `IOSurface` co-execution lane**.

Give it a text file and it writes a 24 kHz 16-bit mono WAV (American English, matching upstream `lang_code='a'`).

### Headline Numbers (M4 Pro, 31.1 min *Alice in Wonderland* ch. I–III)

- **Up to 273× real-time** (**6.84 s** model-resident / **7.72 s** fresh process) with opt-in ANE + f16 co-execution.
- **189× real-time** (**9.90 s** model-resident / **11.06 s** fresh process) in **default exact float32** — matching upstream PyTorch durations on **256/256** corpus chunks and audio log-mel distance within upstream's own seed-to-seed noise floor.
- **11.6–18.1× faster** than upstream PyTorch CPU (`127.9 s`).
- **5.5–8.5× faster** than `mlx-audio` (`60.5 s`).
- **1.6–2.5× faster** on corpus throughput — and **~1.3× faster** on 27 s single utterances — than `kokoro-coreml`'s fastest paper path (`17.2 s` engine-only / `160.9 ms` for 27.4 s).
- **25.2–26.8 ms** median short-sentence latency (**37.7–40.9 ms** p95), **6.4–6.9× lower p95** than `kokoro-coreml`'s SDK (`261.6 ms`).

---

## Performance

All timings were measured on the same **Apple M4 Pro** Mac mini (12-core CPU: 8P + 4E with 2 SME units, 16-core GPU, 16-core ANE, 48 GB unified memory, macOS 26.5.1) using locked single-job runs (`bench/excl.sh`). Full tables and commands are in [bench/RESULTS.md](bench/RESULTS.md), [bench/BASELINE.md](bench/BASELINE.md), and [bench/RIVALS.md](bench/RIVALS.md).

### 1. Corpus Throughput — 31.1 Minutes of Audio (251 lines, 44,808,600 samples, `af_heart`)

| Engine | Precision / Mode | Fresh Process | Model-Resident | × Realtime | Speedup vs PyTorch CPU |
|---|---|---|---|---|---|
| Upstream Kokoro 0.9.4 (PyTorch CPU) | f32 | 127.93 s | 124.12 s | 14.6× | 1.0× |
| Upstream Kokoro 0.9.4 (PyTorch MPS) | f32 | 79.36 s | 68.25 s | 23.5× | 1.6× |
| `mlx-audio` 0.6.10 (Python MLX) | f32 | 60.53 s | 58.12 s | 30.8× | 2.1× |
| `kokoro-coreml` SDK (1 / 8 instances) | fp16 ANE+GPU | 50.63 s / 24.6 s | — | 39× / 80× | 2.5× / 5.2× |
| `FluidAudio` v0.18.6 (`KokoroAne` v3) | fp16 ANE | — | 44.6 s | 43× | 2.8× |
| `kokoro-coreml` paper path (`kokoro-bench --batch`)* | fp16 ANE+GPU | *(32.56 s w/ reloads)* | 17.22 s | 108× | 7.2× |
| **`kokoro-mlx-rs` (default)** | **exact f32 (GPU + CPU/SME)** | **11.06 s** *(1st: 10.05 s)* | **9.90 s** | **169× / 189×** | **11.6× / 12.5×** |
| **`kokoro-mlx-rs --precision f16`** | **f16 vocoder (GPU + CPU/SME)** | **9.60 s** | — | **194×** | **13.3×** |
| **`kokoro-mlx-rs --ane-dir`** | **exact f32 GPU + fp16 ANE** | **8.67 s** | **7.60 s** | **215× / 246×** | **14.8× / 16.3×** |
| **`kokoro-mlx-rs --ane-dir --precision f16`** | **f16 GPU + fp16 ANE** | **7.72 s** | **6.84 s** | **242× / 273×** | **16.6× / 18.1×** |

*\* `kokoro-coreml`'s 17.22 s figure is the sum of resident engine `wall_time_s` starting from pre-computed token IDs (excluding G2P, model reloads, and WAV I/O). All `kokoro-mlx-rs` times include full text-to-phoneme G2P and WAV output.*

### 2. Single-Utterance Latency (Model Resident)

**Short sentences** (`bench/corpus_short.txt`, 30 sentences × 5 reps, text in → full PCM on host):

| Engine | Median | p95 | Speedup vs PyTorch CPU |
|---|---|---|---|
| Upstream PyTorch CPU | 226 ms | 348 ms | 1.0× |
| Upstream PyTorch MPS | 140 ms | 216 ms | 1.6× |
| `mlx-audio` (fp32) | 114 ms | 177 ms | 2.0× |
| `FluidAudio` v3 | 69.8 ms | — | 3.2× |
| `kokoro-coreml` SDK | 41.9 ms | 261.6 ms | 5.4× *(reloads spike p95)* |
| **`kokoro-mlx-rs` (exact f32, default)** | **26.8 ms** | **40.9 ms** | **8.4× / 8.5×** |
| **`kokoro-mlx-rs` (`--precision f16`)** | **25.2 ms** | **37.7 ms** | **9.0× / 9.2×** |

**Single long utterances** (acoustic stage in exact f32 hybrid vs. standalone ANE bridge):

| Fixture (Audio Length) | GPU-Only Exact f32 | **Hybrid Exact f32** (GPU + CPU/SME) | **ANE Standalone** (fp16, ~46.5 dB SNR) |
|---|---|---|---|
| `c0_hi` (1.25 s) | 11.4 ms | **9.4 ms** (133× RT) | — |
| `c1_fox` (4.65 s) | 29.6 ms | **22.5 ms** (207× RT) | 25.2 ms (184× RT) |
| `c4_10s` (12.50 s) | 68.7 ms | **51.8 ms** (241× RT) | 65.6 ms (191× RT) |
| `c5_15s` (17.23 s) | 94.3 ms | **71.2 ms** (242× RT) | — |
| `c6_20s` (21.98 s) | 119.8 ms | **90.7 ms** (242× RT) | — |
| `c7_25s` (26.93 s) | 147.1 ms | **111.7 ms** (241× RT) | **104.7 ms** (257× RT) |

For reference, `kokoro-coreml`'s paper path takes **160.9 ms** (*170× RT*) on a 27.4 s utterance from token IDs; adding ~15–20 ms for our CPU text/duration stage puts `kokoro-mlx-rs` at **~120–130 ms** (~1.25–1.35× faster) even in exact float32.

---

## Why It's Fast

This isn't a mechanical Python-to-Rust port. The speedup comes from stacking three layers:

1. **Algorithmic rewrite of the iSTFTNet vocoder (~5× over `mlx-audio` on the GPU alone):**
   - Wide 1D convolutions (`k = 7, 11`) are converted into **FFT-domain overlap-add batched GEMMs** (`FftConv1d` / `ShortFftConv1d`), and `k = 3` convolutions use **Winograd `F(4, 3)`** (`WinoConv1d`).
   - AdaIN normalization, Snake1D activations, Winograd output transforms, pocketfft-exact STFT, and threadgroup-cached iSTFT are **fused into custom Metal kernels** inside MLX (`crates/kokoro-mlx/src/{fftconv,adain,stft,istftnet}.rs`).
2. **Whole-SoC heterogeneous co-execution (GPU + CPU/SME + optional ANE):**
   - **CPU + Apple SME:** Runs the parallel Rust G2P frontend, ALBERT + BiLSTM text/duration/F0N stack (via hand-written ARM64 SME assembly with automatic non-SME Accelerate fallback), a parallel CPU vocoder lane (`--acoustic-cpu-workers`), and a Stage-2 hybrid noise branch for single-request latency (`--acoustic-hybrid`).
   - **Apple GPU (MLX + Metal):** Runs two concurrent threads sharing one sealed acoustic model (soundness audited against pinned MLX v0.32.2 in [docs/THREADING.md](docs/THREADING.md)).
   - **Apple Neural Engine (`--ane-dir`, opt-in):** A zero-allocation Objective-C++ Core ML + Metal `IOSurface` bridge (`crates/kokoro-mlx/src/ane_bridge.mm`) runs folded long-utterance generator convolutions concurrently with the GPU, with fused 1-pass MRF join and residual-fusing `unshuffle` Metal kernels, direct NEON f32→fp16 folding, and L1/L2-tiled `cblas_sgemm` iSTFT.
3. **Zero-overhead Rust systems layer:**
   - Native PyTorch `.pth` / `.pt` reader, deterministic pre-assigned lane scheduling (output is byte-identical regardless of thread count or ordering), bounded MLX buffer cache/memory limits, and zero Python/GC overhead.

---

## Supported Hardware & Prerequisites

### Hardware
- **Apple Silicon Macs (`aarch64-apple-darwin`)** — M1, M2, M3, M4 families (Base, Pro, Max, Ultra).
  - **M4 / M4 Pro / M4 Max (tested target):** Automatically detects and uses ARM64 **SME** (`hw.optional.arm.FEAT_SME`) for CPU matrix multiplies.
  - **M1 / M2 / M3:** Fully supported — every SME entry point is guarded by a runtime feature check and falls back transparently to Apple Accelerate / NEON.
  - **Non-Apple-Silicon targets:** `kokoro-mlx` rejects non-`aarch64-apple-darwin` targets at compile time (`compile_error!`).
- **Memory:** ~5.2 GB peak unified memory footprint on long corpora (default `--mlx-memory-mb 3072`, `--mlx-cache-mb 1024`). Recommended: **16 GB+ unified memory**. On shared or memory-constrained machines, pass `--acoustic-cpu-workers 0` to keep CPU usage low.

### Software Prerequisites
- **macOS 14 or later** (required by MLX's Metal backend; opt-in `--ane-dir` multi-function Core ML bundles require macOS 15+, tested on macOS 26.5.1).
- **Xcode + Metal Toolchain:** `mlx-sys` compiles MLX and its Metal shaders from source via `xcrun metal`. On modern Xcode installs, fetch the Metal toolchain once:
  ```sh
  xcodebuild -downloadComponent MetalToolchain
  ```
- **CMake** (for `mlx-sys`) and a **stable Rust toolchain** (tested with `rustc 1.97`).
- **eSpeak NG** *(optional, for out-of-vocabulary words)*: loaded dynamically via `dlopen` if installed (e.g. `brew install espeak-ng`). Not linked or bundled.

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

*(Note: `.cargo/config.toml` sets `-C target-cpu=native` for `aarch64-apple-darwin` to unlock ARMv8.2+ LSE atomics and local CPU scheduling. Remove or override `RUSTFLAGS` if building a portable binary for an older M-series Mac.)*

### 3. Synthesize Audio

Each line of the input text file becomes one utterance in a single 24 kHz 16-bit mono WAV:

```sh
# Default: exact float32 (GPU + CPU/SME), highest numerical fidelity
target/release/kokoro synth book.txt -o book.wav

# Choose voice, speaking rate (0.1–10.0), and dump timing stats
target/release/kokoro synth book.txt -o book.wav --voice bf_emma --speed 1.1 --stats stats.json

# Faster vocoder in f16 (~0.01 dB median log-mel from f32)
target/release/kokoro synth book.txt -o book.wav --precision f16

# Lower CPU usage on shared machines (GPU-only vocoder)
target/release/kokoro synth book.txt -o book.wav --acoustic-cpu-workers 0

# Opt-in Neural Engine + GPU co-execution (up to 242×–273× RT)
target/release/kokoro synth book.txt -o book.wav --ane-dir /path/to/ane-bundle --precision f16
```

### 4. Benchmark

```sh
# Model-resident corpus throughput (3 passes, JSON on stdout)
target/release/kokoro bench bench/corpus_alice_ch1-3.txt --mode warm --passes 3

# Per-sentence resident latency (5 reps, median / p95 / max)
target/release/kokoro bench bench/corpus_short.txt --mode latency --passes 5

# Full CLI help
target/release/kokoro --help
```

### 5. Optional `--ane-dir` Setup (Neural Engine Co-Execution)

To enable the optional ANE lane, pass `--ane-dir DIR` pointing to a directory containing the folded hybrid generator bundles (`plan.json`, `adain.bin`, and `hybrid_generator_r{rows}.mlpackage` or `.mlmodelc`) from the [mattmireles/kokoro-coreml](https://github.com/mattmireles/kokoro-coreml) full SDK bundle (`coreml/`).

- By default, `--ane-buckets 10,6` preloads the two largest buckets sequentially on a background thread (~0.72 s/bucket) while the GPU is already decoding, staying within Apple's 128-model-per-process ANE driver limit (`2 × 53 = 106` functions).
- Compiled `.mlmodelc` bundles are cached automatically in `$KOKORO_ANE_CACHE` (default `~/Library/Caches/kokoro-mlx-ane`).
- Accuracy: **46.3–46.9 dB SNR** vs. exact f32 on identical noise, and **0.546 dB** corpus log-mel vs. upstream (within 0.003 dB of upstream's own seed-to-seed floor).

---

## Correctness & Equivalence

Verified against upstream `kokoro 0.9.4` on PyTorch CPU (`float32`) — details in [bench/EQUIVALENCE.md](bench/EQUIVALENCE.md):

- **Workspace test suite:** 112 tests passing (`cargo test --release --workspace -- --test-threads=1`), including 2,500+ boundary cases for custom Metal kernels, fault-injection scheduler tests, CPU vocoder parity, and ANE bridge checks.
- **Stage-by-stage exactness (default f32):** Every model stage matches upstream PyTorch within `≤ 1e-4` relative L2 (most `2e-6`–`5e-6`).
- **Durations & sample counts:** Identical to upstream on **256/256** Alice corpus chunks (44,808,600 samples) and 685 chunk/speed test combinations across 5 voices and speeds `0.70–1.40`. *(Note: pre-rounding durations differ by up to `~5e-4` frames, so inputs deliberately placed within `5e-4` of a `k + 0.5` rounding boundary can flip by 1 frame.)*
- **Full-corpus audio equivalence (`bench/equivalence.sh`):**
  - Default exact f32: **PASS** — median mel ratio **1.0006**, worst **1.0349** (limit `1.10`).
  - `--ane-dir` + f32 GPU: **PASS** — median mel ratio **1.0036**, worst **1.0732**.
  - `--ane-dir` + f16 GPU: **PASS** — median mel ratio **1.0040**, worst **1.0732**.
- **Determinism:** CLI output is byte-identical across scheduler settings (thread counts, batch sizes, chunk order) for a fixed seed.

---

## Project Structure & Documentation

- `crates/kokoro-frontend` — Rust port of misaki English G2P, spaCy tokenizer/tagger, number reading, chunking, and optional `dlopen` eSpeak NG fallback.
- `crates/kokoro-mlx` — Native `.pth`/`.pt` loader, CPU+SME text/prosody stack, MLX + custom Metal FFT/Winograd vocoder, native CPU vocoder, and Objective-C++ Core ML/Metal ANE bridge.
- `crates/kokoro-cli` — `kokoro` binary with parallel frontend, deterministic multi-lane scheduler, and `synth`/`bench` subcommands.
- [bench/RESULTS.md](bench/RESULTS.md) — Complete benchmark history across Rounds 1–7.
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
