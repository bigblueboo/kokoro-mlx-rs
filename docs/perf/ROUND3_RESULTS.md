# Round 3 results: acoustic side after the expert review

Machine: M4 Pro (8P + 4E), 16-core GPU, 48 GB, shared with other projects. Every run went
through `heavy`, and the MLX buffer cache was capped (1 GB). Raw data is in
`bench/results/session_f/`. The full experiment log, including rejected ideas, is the "Round 3"
section of `docs/perf/ACOUSTIC_LOG.md`.

## What changed by default

| change | review item | effect |
|---|---|---|
| Winograd F(4, 3) for the generator's 12 k = 3 convs (fused AdaIN + Snake prologue, fused bias / residual / MRF / statistics epilogue) | 3.2 | c0 -10 %, c1 -6 %, long cases -1-2 %; -240 MB weights; rel. 2e-6 |
| Compact complex weights (`[Gr \| Gi]`, half the bytes) for stage-0 FFT convs up to 128 tiles | 3.5 | c0 -11 %, c1-c3 -2-5 %; rel. 3e-6 |
| Kernel-boundary validation on every safe kernel launcher; `from_conv` rejects unsupported k / d / n | 1.2 | none measurable |
| `set_fast(false)` releases the ~0.88 GB of frequency-domain weights | review | memory only |

## Opt-in only (measured, not default)

| option | review item | why not default |
|---|---|---|
| `StyleBank`: the ~140 AdaIN style projections as one GEMV (`set_style_bank`) | 3.1 | neutral in time (c0 14.6 vs 14.4 ms, corpus within noise) and not bit-identical (audio rel. 2e-3 to 1e-2) |
| Source branch on a second GPU stream (`Decoder::set_side_stream`) | 3.7 | bit-identical; a small win on short single utterances, neutral on the corpus and with 2 workers (see below) |

## Rejected or not attempted

* `MLX_MAX_OPS_PER_BUFFER` 10 / 200 / 1000 against the default 50: every alternative is slower
  (corpus +4-5 %).
* Batching short utterances (3.3): the measured upper bound is <= ~7 % of the acoustic side.
  A corpus of equal-length utterances, with no per-utterance fixed cost, runs at RTF 0.0059 vs
  0.0063. The equivalence risk is high, so it was not built. The design and integration are in the
  log (R3.4).
* Fused transform + custom complex GEMM (3.4) and real-input FFT-64 / tile tables (3.6): not
  attempted. They are bounded at a few % and cost weeks; reasons in the log.

## Whole command (`bench/run_session.sh`, Alice ch. 1-3 corpus)

Five runs each, interleaved with the same-session mlx-audio fp32 baseline. The machine was quiet
(load 2-3; `heavy status` showed no other jobs), and every run is marked uncontended. Session e
(`bench/RESULTS.md`) is the end of round 2.

| config | runs (wall s) | median | session e | change | vs mlx-audio fp32 (60.25 s, same session) |
|---|---|---|---|---|---|
| f32 (default) | 12.16, 12.11, 12.08, 12.04, 12.43 | **12.11** | 12.56 | -3.6 % | 4.98x |
| f16 (`--precision f16`) | 10.77, 10.74, 10.72, 10.66, 10.66 | **10.72** | 11.10 | -3.4 % | 5.62x |

Model-resident passes (`--mode warm`, median of 3): f32 11.98 s, f16 10.10 s. Peak footprint: f32
3888 MB, f16 3808 MB (MLX peak 3.19 / 2.64 GB).

## Short-sentence latency (`kokoro bench --mode latency`, 150 requests, warm)

| config | median | p95 | session e median / p95 |
|---|---|---|---|
| f32 | **41.5 ms** | 58.6 ms | 43.2 / 60.7 |
| f16 | **37.1 ms** | 52.9 ms | 38.9 / 55.8 |

An aligned per-request breakdown (`examples/latency_breakdown.rs`, f32, medians) before this
round:
* total 43.4 ms;
* CPU text side 12.1 ms;
* GPU graph build 0.7 ms;
* GPU encode 5.1 ms plus wait 21.6 ms. Both are GPU execution time: past 10 in-flight command
  buffers the encoder blocks on the GPU.

A Metal System Trace shows the GPU busy back to back (12 command buffers per short utterance,
~1 us gaps), so MLX submission is not the bottleneck. Changing the command-buffer size was
measured and lost.

## Acoustic side per case (`bench_acoustic`, interleaved, quiet, 7 reps)

Round 2 defaults (`fft64+fftk3+c0`) against round 3 (`fft64`):

| case | f32 r2 | f32 r3 | f16 r2 | f16 r3 |
|---|---|---|---|---|
| c0_hi (1.25 s) | 16.6 ms | 16.1 | 15.2 | 13.9 |
| c1_fox (4.65 s) | 33.3 | 33.2 | 30.9 | 31.1 |
| c2_alice_short (4.58 s) | 31.5 | 30.9 | 28.7 | 27.4 |
| c3_question (5.47 s) | 38.9 | 38.2 | 35.8 | 32.9 |
| c4_10s (12.5 s) | 74.7 | 74.5 | 69.3 | 64.5 |
| c5_15s (17.2 s) | 103.6 | 101.1 | 93.4 | 88.0 |
| c6_20s (22.0 s) | 130.8 | 127.9 | 126.0 | 112.6 |
| c7_25s (26.9 s) | 163.2 | 160.4 | 145.3 | 142.7 |
| corpus sample, sequential | 1647.1 | 1598.1 | 1470.2 | 1395.5 |
| corpus sample, 2 threads (shared engine) | 1541.8 | 1524.0 | 1333.8 | 1273.9 |

An earlier interleaved A/B under load ~7 showed the short cases more clearly (c0 14.6 -> 13.2 ms,
c3 38.6 -> 36.9). Audio rel. L2 of round 3 against round 2 is 2e-6 (f32).

Side stream (`+ss`, opt-in), clean runs in both orders: c0 -0.5 to -0.7 ms, c1 -0.8 to -0.9,
c2 -0.7 to -0.9. Long cases within noise; corpus sequential a tie; 2 threads +1 %. Bit-identical.

## Equivalence and tests

* `heavy cargo test --release --workspace -- --test-threads=1`: 75 passed, 0 failed, 1 ignored
  (pre-existing). All existing tolerances are unchanged.
* `bench/equivalence.sh` (Alice ch. 1-3 against upstream torch-cpu): **pass**.
  * 44,808,600 samples, identical to upstream.
  * Per-line SNR median 19.534 dB (round 2: 19.534).
  * Mel median excess 0.0005 dB; worst-line ratio 1.030 (round 2: 1.030).
  * Copy: `bench/results/session_f/equivalence.json`.
* New `tests/conv_boundaries.rs` (review 1.10), against an f64 direct convolution with asymmetric
  weights, tolerance 2e-5 relative to max(1, max |ref|):
  * **FFT** (2343 cases, worst 3.6e-7): every supported n (8-128), k (1-11) and d (1, 2, 3, 5),
    real and compact layouts.
    * Lengths 1, 2, k +- 1, d +- 1, M +- 1, d M +- 1 and longer.
    * Impulses on tile boundaries of the first and last phase.
    * The fused prologue, residual and MRF epilogue, and the statistics.
  * **Winograd tails** (106 cases, worst 1.6e-6).
  * **Upsampling epilogue** against a direct transposed conv (56 cases, worst 1.6e-7).
  * Rejection of every unsupported constructor argument and malformed launcher operand.
* Kernel-boundary validation (review 1.2) is on every safe function that launches a custom kernel.

## f16 range (review 1.11, `examples/f16_range.rs`, `bench/results/session_f/f16_range.txt`)

Over all 8 fixtures, with the style at 1x and as a stress at 2x and 4x:
* No non-finite value in any spectrum, weight or product, in f16 or f32.
* Worst headroom against 65504: **8.0x** at fixture style (stage-1 k = 11, d = 1 products,
  25 s case), 2.9x under the 4x style stress.
* Subnormal share <= 1.4 % of weights and <= 0.7 % of spectra; flush-to-zero <= 0.0035 %.

## Integration needed outside these files

* None for the new defaults: `Kokoro` gets Winograd and compact weights through
  `Decoder::set_fast_dtype` -> `Generator::enable_fft`.
* Optional: expose `Decoder::set_side_stream(true)` for an interactive / latency mode in the CLI.
  It is bit-identical and 2-5 % on short single utterances; keep it off for throughput runs.
* Done by the other engineer: `Kokoro::seal_acoustic` (model.rs) walks
  `F0NPredictor::for_each_array` and `Decoder::for_each_array` and evaluates every stored array
  twice. It runs from `from_weights_with` and `set_precision` (docs/THREADING.md).
* Batching (review 3.3), if ever pursued: a `Decoder::forward_batch` with segmented tile tables,
  called by the scheduler only for queued throughput work. The bound is <= ~7 %.

## Remaining floor

See `ACOUSTIC_LOG.md` R3.9:
* stage 1's GEMM and spectrum traffic (only a fused transform GEMM attacks it);
* weight streaming at stage 0 for k = 7 / 11;
* the ~445-kernel dependent chain per utterance;
* for short sentences, the ~12 ms CPU text side.
