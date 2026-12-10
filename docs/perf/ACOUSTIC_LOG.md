# Acoustic side performance log (F0/N predictor, decoder, iSTFTNet generator)

Machine: shared M4 Pro Mac mini (8P + 4E CPU, 16-core GPU, 48 GB), MLX 0.32.2 via mlx-rs 0.34.
Other engineers' jobs run on the same machine; every number below is a median of several runs and
the load is noted where it mattered. "c4_10s" is the 12.50 s fixture (F = 500 frames).

Tools:
* `examples/bench_acoustic.rs`: end-to-end throughput per configuration (fixture cases + a
  corpus-shaped sample of 32 utterances / 234.5 s whose lengths follow the Alice ch1-3 chunk
  distribution), forced evaluation, RTF; `--profile` gives per-stage times (eval forced per stage).
* `examples/microbench.rs`: matmul / conv1d / element-wise throughput at the generator's shapes.
* `examples/fftconv_parts.rs`: component times of one fused FFT conv vs MLX's direct conv.
* Equivalence: `tests/acoustic_side.rs` (every stage vs upstream PyTorch, chain + isolated, both
  the reference path and the fast path).

## 0. Starting point and the arithmetic

c4_10s, reference implementation: 256-272 ms end to end (RTF 0.0205-0.022); corpus sample RTF
0.0214. Stage profile: F0N 14 ms (LSTM 8.6), decoder front 13 ms, generator stage 0 70 ms
(noise branch 16.4 + MRF 52.6), stage 1 158 ms (noise 43.5 + MRF 110), conv_post + iSTFT 5-8 ms.

Generator resblock convolutions: stage 1 (C = 128, T = 60 001): MRF 6 convs x (3 + 7 + 11) taps
= 126 C^2 per sample -> 124 G MAC, noise resblock (k = 11) 65 G MAC; stage 0 (C = 256, T = 10 000):
82.6 + 27.5 G MAC. Total ~300 G MAC = 600 GFLOP per 12.5 s, as the brief said.

Microbenchmarks (`microbench.rs`, idle machine):

| op | f32 | f16 | bf16 |
|---|---|---|---|
| matmul 4096^3 | 5.35 TFLOPS | 6.03 | 6.02 |
| matmul 60000x1408x128 | 3.96 | 5.64 | 5.62 |
| conv1d T=60k C=128 k=11 | 5.04 | 5.54 | 5.55 |
| conv1d T=60k C=128 k=3 | 4.31 | 4.92 | 4.91 |
| conv1d T=10k C=256 k=11 | 4.92 | 5.35 | 5.35 |
| element-wise x*a [60k,128] | 162 GB/s (r+w) | | |

Conclusions that shaped everything after:
1. MLX's conv1d (steel implicit GEMM, 64x64x16 tiles) already runs these shapes at ~90% of the
   achievable f32 matmul rate. The f32 floor for *direct* convolution is ~600 GFLOP / 5.35 TFLOPS
   = 112 ms per 12.5 s = RTF 0.009 -- above the 0.006 target, before any other work.
2. Half precision is only 10-15% faster on this GPU (no 2x f16 ALU rate). It cannot close a 4x gap.
3. So the number of multiply-adds has to go down: an algorithmic change, not tuning.

## 1. Overlap-save FFT convolution with fused prologue/epilogue -- KEPT (2.6x on c4_10s)

`src/fftconv.rs`. Each resblock conv (C -> C, stride 1, "same" padding) becomes
forward real DFT of 64-sample tiles -> per-frequency complex channel mixing (one batched MLX
matmul `[33, S, 2C] x [33, 2C, 2C]`, complex product as a real 2x2 block) -> inverse real DFT.
Cost per output sample: 4 * 33 / m * C^2 with m = 64 - k + 1 outputs per tile: 2.1 / 2.3 / 2.4 C^2
for k = 3 / 7 / 11, vs 3 / 7 / 11 C^2 direct. Dilated convs (d = 3, 5) are run on the d polyphase
components (tiles laid out phase-major), so dilation is free. The kernel's DFT is precomputed on
the host in f64.

Fusion: the forward transform kernel applies AdaIN (statistics -> per-channel affine) + Snake while
loading the tile; the inverse kernel adds bias and the residual, stores the result, and emits
per-tile (mean, M2, count) of what it stored; a tiny kernel merges those (Chan et al.) into the
next AdaIN's affine. So a resblock branch is 2 x (fwd, GEMM, inv) + 2 small affine kernels, and
the separate AdaIN / Snake / add passes disappear.

Iterations (component times at stage 1, k = 11, `fftconv_parts.rs`):

| version | fwd | GEMM | inv | whole | direct conv alone |
|---|---|---|---|---|---|
| naive 64-point DFT per thread (twiddle table lookups) | ~1.9 | 1.17 | ~1.9 | 5.2 ms | 4.3-4.9 |
| 8x8 Cooley-Tukey (explicit FFT-8 butterflies in registers, threadgroup exchange) | 0.49 | 1.17 | 1.30 | 2.8 | |
| inverse reads spectrum straight from device memory, one aliased 16 KB tg buffer (occupancy) | 0.50 | 1.12 | 0.59 | 2.05 | |

The fwd/inv kernels now move ~140-170 GB/s, close to the element-wise rate; the GEMM runs at
~4.3 TFLOPS. Tile size: n = 128 gives a slightly smaller GEMM (1.0 vs 1.17 ms) but the naive
128-point transforms were far slower and the gain is small -- not pursued; n = 32 loses (more
tiles, more overlap). n = 64 is used for every k (k = 3 included: fused 1.9 ms vs 1.6 ms direct
*without* its AdaIN/Snake/bias/residual passes, which cost more than the difference).

End to end, c4_10s stage profile (synced): stage 1 MRF 110 -> 31.5 ms, stage 1 noise branch
43.5 -> 10.9, stage 0 MRF 52.6 -> 16.5, stage 0 noise 16.4 -> 5.7; sum of stages 272 -> 104 ms.

Accuracy (vs upstream, max over the 8 fixtures): every generator stage 1e-7 .. 2.3e-6 on both
paths (FFT path within a few % of the direct path's own error), final audio 1.75e-5 (direct
1.76e-5). FFT path vs direct path: audio rel L2 3-5e-6.

Memory: the per-frequency weight blocks are 4 C^2 * 33 floats per conv: 8.6 MB (C = 128) /
34.6 MB (C = 256); 36 convs -> ~780 MB extra resident GPU memory. Acceptable on this machine; an
f16 copy would halve it. *(Correction, round 3: the generator has 48 such convs, not 36: 3
resblocks x 6 plus `noise_res` x 6 per stage. At the end of round 2 (n = 128 for the k = 11 convs
of stage 1) they held ~1.1 GB; after R3.2 (Winograd for the 12 k = 3 convs) ~0.88 GB. Stage 1
runs at length 120 F + 1 (F = decoder frames), not 24 F.)*

The reference path stays available (`Decoder::new_reference` / `set_fast(false)`) and is still
checked against upstream by `tests/acoustic_side.rs`.

## 2. conv_post output channels 22 -> 32 (zero-padded) -- KEPT (-2 ms)

MLX's implicit-GEMM conv needs `out % 16 == 0` (and `in % 16 == 0` or `in <= 4`); with 22 output
channels it falls back to explicit unfold + GEMM. Zero-padding the weights to 32 outputs and
slicing: conv_post (with its LeakyReLU) 4.35 -> 2.27 ms on c4_10s. Bit-identical outputs.

## 3. Fused MRF average and upsampling epilogue -- KEPT (small, ~3-4 ms)

* The MRF's `((r0 + r1) + r2) / 3` (upstream order) happens in the last inverse-transform kernel of
  the third resblock, and in the untraced path also the consumer's LeakyReLU (0.1 before ups[1],
  0.01 before conv_post). Recording a trace disables the LeakyReLU fold (the pre-activation tensor is
  what upstream records); the test checks the untraced output separately (bit-identical).
* Upsampling ConvTranspose1d: the tap GEMM stays an MLX matmul; overlap-add, bias, the final
  ReflectionPad1d, `+ x_source` and the per-tile statistics for the MRF's first AdaINs are one kernel
  (replaces ~8 MLX ops and the standalone statistics pass).

## 4. Half-precision frequency domain (opt-in) -- KEPT AS OPTION, NOT DEFAULT

`Generator::enable_fft(64, Dtype::Float16 | Bfloat16)`: tile spectra, weight blocks and product
spectra stored and multiplied in half precision (GEMM accumulates in f32; transforms, statistics,
AdaIN, Snake and everything else stay f32). Measured (configs interleaved, same load):

| | f32 | f16 | bf16 |
|---|---|---|---|
| c4_10s | 99.5 ms | 93.9 | 91.4 |
| corpus RTF | 0.0083 | 0.0080 | 0.0080 |
| audio rel L2 vs f32 path | 8e-6 (vs direct) | 1.3e-3 | 1.2e-2 |

Only 4-6 %: this GPU has no faster f16 ALU rate (microbench: GEMM +13 %), and the transforms
are a minority of the time. bf16 costs 10x the error of f16 for nothing. Not worth a default; f16
kept as an option. (Mel distance: see section 9.)

## 5. MLX buffer cache -- finding passed to integration

MLX's default cache limit here is 46.7 GB; with variable-length utterances the cache grew to 33 GB
in one bench process and pushed the shared machine into swap. `set_cache_limit(1 GB)` costs nothing
measurable (corpus RTF 0.0085 vs 0.0083). The CLI already sets it (`--mlx-cache-mb`).
`tests/acoustic_side.rs` sets 1 GB as well. Without the cap, the full test file tripped the
machine's memory-pressure breaker twice (swap 31 GB). With it, the file passes.

## 6. Load time of the fast path -- FIXED (5 s -> 0.1 s)

The first version precomputed the frequency-domain weight blocks on the host in f64 (36 convs; 48 in fact, see the section 1 correction):
4.5-5 s, which would count against the whole-command time. Now two small GPU matmuls per conv
against a tabulated cos/sin basis, evaluated conv by conv (evaluating all 36 at once kept every
intermediate alive, several GB of fresh allocations, ~2.5 s): `set_fast(true)` 0.09 s cold.

## 7. Fused AdainResBlk1d (F0/N predictor + decoder front end) -- KEPT

Each block was ~30 MLX ops on small tensors (T = F..2F, C up to 1090). Now: one kernel per
AdaIN + LeakyReLU (statistics and apply in one threadgroup per 32 channels; the upsampling blocks'
depthwise 2x transposed conv folded in), conv1's bias dropped (the InstanceNorm after it removes any
per-channel constant: exact in real arithmetic, ~1e-7 in f32), the 1x1 shortcut computed before
the nearest 2x repeat (it commutes; bit-identical), and one kernel for bias + shortcut + add +
rsqrt(2). Errors vs upstream unchanged in order (F0N blocks 1.5-5e-7, decoder blocks <= 1.3e-6).

## 8. Odd channel counts -> MLX's slow conv path -- KEPT

MLX's implicit-GEMM conv needs input channels % 16 == 0. Microbench (T = F = 500):

| conv | as is | padded |
|---|---|---|
| encode conv1 514 -> 1024, k = 3 | 2.78 ms | 0.61 ms (528) |
| decode conv1 1090 -> 1024, k = 3 | 1.60 | 1.23 (1104) |
| noise conv stage 0, 22 -> 256, k = 12, stride 6 (T = 60k) | 1.54 | 0.66 (32) |
| noise conv stage 1, 22 -> 128, k = 1 | 1.32 | 0.57 (32) |

The fused AdaIN kernel writes its output with a zero-padded row stride (free), conv1 weights are
padded once at load; `har` is padded to 32 channels once per utterance for both noise convs.

## 9. Half precision: mel distance (test `half_precision_option`) -- f16 OPTION, bf16 NOT RECOMMENDED

`Decoder::set_fast_dtype(Dtype::Float16)` is the opt-in entry point. `tests/acoustic_side.rs`
reimplements `oracle/audio_compare.py`'s log-mel distance (periodic Hann 1024, hop 256, 80 HTK
bands 0-12 kHz, dB clamped at max(ref) - 80, per-frame RMSE). On c4_10s and c7_25s it matches the
Python script to 4 decimals. The test runs every fixture with upstream F0/N and noise, checks that
the lengths are equal, and asserts median <= 0.1 dB and p95 <= 0.3 dB for f16 vs the f32 path.
Measured (dB, median / p95 / max):

| case | f32 path vs upstream | f16 vs f32 | bf16 vs f32 |
|---|---|---|---|
| c0_hi | 0.0001 / 0.0005 / 0.0009 | 0.0040 / 0.0167 / 0.024 | 0.035 / 0.133 / 0.243 |
| c4_10s | 0.0004 / 0.0019 / 0.0045 | 0.0100 / 0.0195 / 0.030 | 0.082 / 0.155 / 0.273 |
| c7_25s | 0.0003 / 0.0012 / 0.0028 | 0.0122 / 0.0216 / 0.058 | 0.095 / 0.167 / 0.437 |
| worst of 8 | 0.0004 / 0.0019 / 0.0045 | 0.0122 / 0.0216 / 0.058 | 0.095 / 0.167 / 0.437 |

For scale, two upstream runs with different noise seeds differ by ~0.5 dB median. f16 is ~40x
below that, and bf16 is ~8x worse than f16. Lengths are unaffected by construction: precision only
reaches the generator, and durations and frame counts are decided upstream of the decoder.

## 10. Fused iSTFT -- KEPT (~1 ms)

The output head was `exp(spec) * (cos, sin)(phase)` -> irfft(20) -> overlap-add -> envelope divide
-> trim, about 10 MLX ops. It is now one kernel with one thread per hop of output. Each thread
recomputes its 4 overlapping frames from the conv_post logits (precise exp/sin/cos, 11-bin
real DFT) and sums in upstream's frame order. conv_post + audio dropped from ~2.3 + 0.9 ms to
1.6 + 0.3 ms. Audio error vs upstream is unchanged (1.64e-5).

## 11. Threads: concurrent utterances -- MODEST WIN, NOT A SUBSTITUTE

`bench_acoustic --threads N` runs the corpus with N worker threads. Each thread uses MLX's
per-thread default stream. Two variants were tested: one engine per thread, and one shared engine
(`Array` is `!Send`; a wrapper asserts it). The shared engine ran without errors, and its outputs
were bit-identical to the sequential run in every run. Quiet machine (load 2-4):

| corpus RTF | 1 thread | 2 threads | 3 threads |
|---|---|---|---|
| fft64 (f32) | 0.0080 | 0.0071 | 0.0072 |
| fft64h (f16) | 0.0073 | 0.0064 | 0.0065 |
| direct | 0.0234 | 0.0227 | 0.0206 |

The shared engine and per-thread engines matched within noise, so weights do not need to be
duplicated. Two threads gain ~11 % by filling the GPU's gaps: small utterances, the LSTM, and
host-side graph building. A third thread adds nothing, so the GPU is busy. Earlier contradictory
numbers were measured under load 30-50. This is passed to integration as an option. The decoder
itself is not changed.

## 12. CPU (AMX / Accelerate) offload -- MEASURED, DEFERRED

MLX's CPU device on this machine: GEMM 1.6-2.5 TFLOPS, conv1d 0.64-1.15 TFLOPS, element-wise ops
slow (single-threaded loops). In principle the CPU could take a share of the per-frequency GEMMs,
which would be 30-40 % more matmul throughput. Using it needs CPU versions of the transform,
statistics and AdaIN kernels, which MLX CPU element-wise ops run too slowly. It would also compete
with the text side (ALBERT on CPU) and G2P for the same cores. Not done.

## 13. Final state (quiet machine, load 2-4, `bench_acoustic --reps 7 --cache-limit-mb 1024`)

| case (audio) | reference (direct) | fast f32 (default) | fast f16 (opt-in) | fast bf16 |
|---|---|---|---|---|
| c0_hi (1.25 s) | 27.7 ms / 0.0221 | 16.8 / 0.0135 | 15.5 / 0.0124 | 15.4 / 0.0123 |
| c1_fox (4.65 s) | 96.9 / 0.0208 | 40.8 / 0.0088 | 37.2 / 0.0080 | 36.2 / 0.0078 |
| c4_10s (12.5 s) | 267.4 / 0.0214 | 93.5 / 0.0075 | 85.1 / 0.0068 | 82.5 / 0.0066 |
| c7_25s (26.9 s) | 573.4 / 0.0213 | 198.3 / 0.0074 | 176.4 / 0.0066 | 185.0 / 0.0069 |
| corpus sample (234.5 s), sequential | 0.0214 | **0.0080** | 0.0073 | 0.0073 |
| corpus sample, 2 threads | 0.0227 | **0.0071** | **0.0064** | 0.0063 |

Speedup: 2.7x sequential and 3.0x with 2 threads (f32), or 3.3x with f16 and 2 threads. At 1867 s
of audio, f32 sequential is ~14.9 s, f32 with 2 threads ~13.3 s, and f16 with 2 threads ~12.0 s. The
target was RTF 0.006, so it is not reached. Its closest point is f16 with 2 threads (0.0064).

Profile of c4_10s (fast f32, synced per stage, sum 93.5 ms):

| part | ms | share |
|---|---|---|
| F0/N predictor (LSTM 8.6) | 13.4 | 14 % |
| decoder front (encode, decode0-3, asr_res) | 9.4 | 10 % |
| source (har_source + STFT) | 1.4 | 2 % |
| generator stage 0 (noise conv + noise resblock + ups + MRF) | 24.1 | 26 % |
| generator stage 1 | 43.9 | 47 % |
| conv_post + iSTFT | 1.9 | 2 % |

Distance from the hardware limit, generator resblocks (63 ms of the 93.5):
* FFT-conv multiply-adds: stage 1 MRF 40 G + noise 14 G, stage 0 MRF 27 G + noise 9 G, about 91 G
  MAC = 181 GFLOP (direct conv: 600). At the f32 GEMM peak of 5.35 TFLOPS that is 34 ms. Measured
  GEMM throughput is ~4.3 TFLOPS, so ~42 ms.
* Memory traffic: roughly 30 C bytes per output sample per conv (input, spectrum write and read,
  product spectrum write and read, residual, output), about 7 GB per 12.5 s. At ~160 GB/s that is
  ~45 ms. The GEMM's share overlaps with its compute.
* Measured 63 ms, against a combined floor of about 55-65 ms. The generator runs close to the
  roofline of this formulation. Further gains need fewer bytes or fewer multiply-adds, not tuning.

The LSTM (8.6 ms, serial over 500 steps, ~17 us per step, mostly dispatch latency) is the largest
item outside the roofline.

Next ideas, by expected value:
1. Fold the forward transform into the GEMM: a custom GEMM that builds the tile spectrum in its
   prologue. This removes the spectrum write and read, about a third of the traffic, for perhaps
   -10 ms on c4.
2. Store spectra in f16 but keep weights in f32: most of the f16 gain, at lower error.
3. A persistent-kernel LSTM (all 500 steps in one dispatch with a device-wide barrier), for -6 to
   -7 ms. Deadlock risk if not every threadgroup is resident.
4. n = 128 tiles for stage 1 k = 11/7 (GEMM -10 %), once a fast 128-point transform exists.
5. Two-thread scheduling in the integration (section 11), which is free.

Dead ends, all logged above: naive DFT transforms (section 1), host-side weight precompute
(section 6), evaluating every conv's weight prep at once (section 6), bf16 (sections 4 and 9), and
a third worker thread (section 11).

## Integration (CLI scheduler)
Section 11's two-thread scheduling is now the CLI default (`--acoustic-threads 2`, one shared
engine via `model::SharedAcoustic`). Whole corpus: the acoustic side runs at RTF 0.0073 (f32) and
0.0066 (`--precision f16`), and the whole command takes 14.02 s / 12.76 s. The output is
byte-identical for 1, 2 and 3 threads; 3 threads is a tie with 2. The acoustic side is now 97 % of
the command, so the generator ideas above are what remains. See `bench/RESULTS.md`.

## Round 2 (2026-12-09): hill-climbing the acoustic side

Same machine and tools as above, plus `examples/probe_shapes.rs` (GEMM layouts, conv_post shapes,
bandwidth vs working set, conv1d vs im2col vs Winograd, chained FFT convs vs T) and new
`bench_acoustic` flags: `--cpu-lstm` (F0/N LSTM on the CPU, as the CLI now does), `--hostprof`
(graph-build vs eval time per case), `--churn` (same vs varied lengths), `--memory-limit-mb`, and
config suffix `x` (`fft64x`: one tile length everywhere, i.e. the pre-n=128 layout). Every bench
run below used `--cache-limit-mb 1024`. Medians; the machine was shared (other heavy jobs and the
external TTS worker came and went), so each comparison was run interleaved.

### R2.0 Baseline (start of round 2, GPU LSTM, `bench_acoustic --configs fft64,fft64h`)

| case | f32 | f16 |
|---|---|---|
| c0_hi (1.25 s) | 17.9 ms | 16.9 ms |
| c1_fox (4.65 s) | 39.8 | 37.3 |
| c4_10s (12.5 s) | 90.6 | 84.3 |
| c7_25s (26.9 s) | 194.3 | 195.5 |
| corpus sample (234.5 s), sequential | 1874.7 | 1708.3 |
| corpus sample, 2 threads (own engines / one shared engine) | 1658.9 / 1651.2 | 1497.8 / 1498.2 |

Synced profile, c4 f32 (sum 103.3 ms; per-stage syncs inflate it): F0/N `shared` LSTM 8.87, gen
stage 0 16.37 + its source branch 5.70, stage 1 32.36 + source branch 13.30, ups1 3.86, conv_post
3.72. `fftconv_parts`, one stage-1 conv (C = 128): forward transform + prologue 0.5 ms, GEMM 1.17,
inverse + epilogue 0.6. Stage 0 (C = 256) is GEMM-bound (~0.85 ms per conv).

Deletion experiments (2-thread corpus, to size the prizes): skipping the F0/N LSTM 1653 -> 1575 ms
(-5 %), skipping the decoder front end 1653 -> 1527 ms (-8 %).

### R2.1 F0/N shared BiLSTM on the CPU -- KEPT (whole command 14.02 -> 13.47 s)

The text side already runs on the CPU (Accelerate sgemm input projection + NEON fast cell, a
batch's recurrences in lockstep). The F0/N predictor's `shared` BiLSTM has the same form, so the
CLI's text worker now runs it too (`CpuTextSide::f0n_lstm`: per-token projection of `d`, gathered
per frame by the alignment, then the recurrences) and hands `[F, 512]` to the GPU
(`HostTextOut::with_f0n_lstm`, `F0N::forward_shared`). The GPU's serial 500-step loop (~8.7 ms on
c4) disappears from the critical path *(correction, round 3: that loop was not dispatch-bound; the
GPU LSTM already iterates over time inside one kernel, one threadgroup per direction, so the 8.7 ms
is the latency of a serial recurrence on two threadgroups of a 16-core GPU)*; the text worker had the slack
(busy 4.14 -> 4.46 CPU-s, starvation still 0).
* Error vs upstream (`acoustic_side.rs::f0n_cpu_lstm_matches_upstream`): shared_out 1.4-2.7e-7,
  F0_pred 1.5-3.3e-7 (TOL 1e-4).
* Whole command, interleaved A/B, 3 runs each: GPU LSTM 14.02 / 13.64 / 14.21 s, CPU LSTM
  12.94 / 13.47 / 13.53 s (medians 14.02 -> 13.47).
* bench_acoustic `--cpu-lstm`: c4 86.0 -> 76.6 ms.

### R2.2 Pack DC and Nyquist into one slot (n = 64: 33 -> 32 slots) -- KEPT (-1.5 %)

A real signal's DC and Nyquist bins are both real, so slot 0 carries (X0, X32) and its weight block
is diag(G0, G32) per channel pair: 32 complex GEMM batches instead of 33 (3 % fewer flops and
spectrum bytes), and the batch count becomes a power of two. c4 90.6 -> 89.2 ms, corpus sequential
1874 -> 1851 ms. FFT test passes (audio chain ~1e-5).

### R2.3 Winograd F(4, 3) for the k = 3 convs of AdainResBlk1d -- KEPT (c4 -3.6 %, corpus -3.3 %)

The F0/N blocks and the decoder front end (encode, decode0-3) are k = 3, padding 1 convs at
C = 512-1090, T = F or 2F: GEMM-bound, run by MLX's conv1d. Winograd F(4, 3) (Lavin & Gray
points 0, +-1, +-2, inf) needs 6 GEMMs of [TT, Cin] x [Cin, Cout] with TT = T/4: 1.5 instead of 3
MACs per output. The input transform is fused into the AdaIN + LeakyReLU (+ pool) kernel
(`adain_act_wino`), the output transform into the residual combine (`combine_wino`) or a small
`wino_out` kernel. Probe: 0.346 vs 0.698 ms per conv. Bench: c4 89.2 -> 86.0 ms, corpus sequential
1851 -> 1790 ms. Error: F0/N blocks <= 7.7e-7, decoder blocks <= 1.7e-6 (was <= 1.3e-6), TOL 1e-4.
Combined with R2.1 (`--cpu-lstm`): c4 76.6 ms (f16 72.4), corpus sequential ~1646 ms, 2 threads
1514-1529 ms (RTF 0.0065) against 1651 at the start of the round.

### R2.4 128-point tiles for stage 1's k = 11 resblocks -- KEPT (long utterances -4 to -6 %)

New kernels: the 128-point real FFT as a 64-point complex FFT (8 x 8) of z = x_even + i x_odd plus
the real split through threadgroup memory, and the matching inverse (16 outputs per thread, same
fused epilogues). Slot packing as R2.2 (64 slots). With k = 11 a 128-tile yields 118 outputs
instead of 54 at dilation 1: per sample 64/118 vs 32/54 slots, ~8 % fewer GEMM flops and spectrum
bytes. Used for `resblocks[5]` and `noise_res[1]` (C = 128, T = 120 F + 1; corrected in round 3, was "24 F") by default
(`Generator::enable_fft(64, ..)` -> `enable_fft_with(64, 128, ..)`; `fft64x` keeps 64 everywhere).
* Transform rel. error vs direct conv 7.5e-7; the transforms run as fast as n = 64 per sample.
* c4 78.1 -> 74.7 ms, c5 -5 %, c7 172.3 -> 162.5 ms.
* Corpus roughly neutral (-0.5 to -1.6 %): for short and medium utterances the bigger GEMM
  (M = tiles) quantises worse. Kept because it never loses; a length-adaptive choice is possible.
* FFT test passes (c4 audio chain 1.2e-5).

### R2.5 MLX memory limit 3 GB (`--mlx-memory-mb`, default 3072) -- KEPT (-5 % under load, tie when quiet)

`--hostprof` showed graph building (host side, before the first dispatch) sometimes taking 2-10 ms
on long utterances instead of ~0.6 ms. With only the cache capped, completion handlers free
buffers beyond the 1 GB cap and remove them from the residency set under the allocator lock; the
graph-building thread's allocations wait on that lock. `mlx::set_memory_limit` makes eval wait for
in-flight work to retire buffers (which then go to the cache) instead of allocating fresh ones.

| memory limit | graph build | eval c4 | eval c7 |
|---|---|---|---|
| none | 2-10 ms | 74 ms | 158 ms |
| 3072 MB | ~0.65 ms | 76.7 | 161 |
| 2560 MB | ~0.65 ms | 76.2 | 163.7 |
| 2200 MB | ~0.7 ms | 80.6 | 253 |

Sequential single cases get slightly slower; what matters is concurrency. 2-thread corpus,
interleaved (ms): none 1585.9 / 1532.7, 4096 MB 1519.7 / 1475.4, 3072 MB 1520.6 / 1491.8.
Whole command, interleaved pairs (s): none 13.82 / 14.24 / 14.70 / 12.99 (median 14.03), 3072 MB
13.08 / 13.54 / 13.81 / 12.75 (median 13.31); 4 of 4 pairs won. MLX peak memory unchanged (3.20 GB
vs 3.21 GB). Short-sentence latency unchanged (42.5 vs 43.0 ms median; peak 2.95 GB never reaches
the limit). Below ~2.5 GB the waits serialise the GPU (c7 253 ms), so the default keeps headroom.

Re-checked after the session-e protocol run, on a quieter machine (load ~3.5-4.5):
* whole command, interleaved: none 12.23 / 12.50 / 12.40 / 12.46 s (median 12.43), 3072 MB
  12.41 / 12.51 / 12.56 / 12.49 (median 12.50): a tie. 3072 / 3584 / 4096 MB: medians 12.52 /
  12.54 / 12.52 s (3 runs each): a tie.
* where the knee is (one run each): 2560 MB 13.32 s, 2048 MB 14.64 s (peak 2.80 / 2.74 GB).
  `--acoustic-threads 3`: 12.76 s with the limit, 13.26 s without (MLX peak 3.30 vs 4.22 GB).
* bench_acoustic, one engine per process, corpus 2 threads: f32 1477.6 (none) vs 1482.3 ms (3072),
  f16 1309.3 vs 1306.4: a tie. With *two* engines loaded in one process (`--configs fft64,fft64h`,
  active memory 2.9 GB before any work) a 3072 MB limit is a disaster (c7 477 ms, corpus
  sequential 2847 ms): the limit is absolute, so it must be raised for anything that holds more
  weights or more utterances in flight.
Verdict: kept as the CLI default because it never lost in the CLI configurations measured, won
4 of 4 pairs under load, and caps the footprint with 3 threads; the gain under quiet conditions
is nil, and the session-e headline improvement is essentially R2.1-R2.4.

### R2.x Rejected / measured and dropped

* **Gauss 3-multiplication complex GEMM** (3 real GEMMs on (a, b, a + b) instead of 4): the
  stage-1 GEMM gets 18 % faster, but the extra spectrum planes add 50 % of the spectrum traffic;
  net loss on stage 1, no gain on stage 0.
* **SLC chunking** (run the chain of FFT convs on time chunks so the working set stays in the
  system-level cache): chained FFT convs cost 29 ns/sample at T = 60001, 34 at 15000, 57 at 3750.
  Smaller is slower (fixed costs dominate); no cache effect to win. Bandwidth probe: chained
  element-wise passes run ~420 GB/s up to a 24 MB working set and ~235 GB/s beyond, but the FFT
  convs are not traffic-only and stage 1's intermediates are 31 MB each.
* **Fast sin in the Snake prologue**: the precise sin costs ~0.07 ms per conv. Not worth the error.
* **Allocation churn** (`--churn`: same length repeated vs varied lengths): no difference.
* **3 or 4 worker threads** in the bench: corpus 1576 / 1626 ms vs 1495 ms with 2 (same config, same window).
* **conv_post**: the synced profile's 3.7-11 ms is an artefact. Isolated, the conv is 1.5 ms;
  the rest is host-side buffer release from the previous stage landing on the synced thread
  (the R2.5 lock effect).
* Stage 1 per conv is now GEMM ~0.93 ms + ~243 MB of traffic: at the roofline of this
  formulation (see section 13); stage 0 is GEMM-bound at ~4.9 TFLOPS.

### R2.9 State at the end of round 2

`bench_acoustic --configs fft64,fft64h --reps 7 --cache-limit-mb 1024 --cpu-lstm --threads 2`
(machine load ~3.5-4.5, no memory limit; 2-thread corpus with the 3072 MB limit and one engine per
process: f32 1482 ms, f16 1306 ms):

| case | f32 start | f32 end | change | f16 start | f16 end | change |
|---|---|---|---|---|---|---|
| c0_hi (1.25 s) | 17.9 ms | 14.9 | -17 % | 16.9 | 13.7 | -19 % |
| c1_fox (4.65 s) | 39.8 | 33.5 | -16 % | 37.3 | 30.1 | -19 % |
| c4_10s (12.5 s) | 90.6 | 75.3 | -17 % | 84.3 | 70.4 | -16 % |
| c7_25s (26.9 s) | 194.3 | 168.8 | -13 % | 195.5 | 158.8 | -19 % |
| corpus sample, sequential | 1874.7 | 1629.5 | -13 % | 1708.3 | 1455.1 | -15 % |
| corpus sample, 2 threads, shared engine | 1651.2 (RTF 0.0070) | 1482.3 (RTF 0.0063) | -10 % | 1498.2 (0.0064) | 1309.0 (0.0056) | -13 % |

(The start-of-round numbers ran the F0/N LSTM on the GPU; the end numbers on the CPU, as the CLI
does. Same-window noise is a few %, the 2-thread corpus varied 1477-1530 ms across this round's
quieter windows.)

Whole command (`bench/run_session.sh`, `bench/results/session_e/`, 5 runs each, all
uncontended; `bench/RESULTS.md`):
* f32: 12.71, 12.56, 12.40, 12.38, 12.67 s, median **12.56 s** (session d: 14.02 s, -10.4 %);
* f16: 11.29, 11.21, 11.10, 11.07, 11.06 s, median **11.10 s** (session d: 12.76 s, -13.0 %);
* same-session mlx-audio fp32 59.21 s: 4.71x (f32), 5.33x (f16);
* short-sentence latency median / p95: f32 43.2 / 60.7 ms (was 44.8 / 66.8), f16 38.9 / 55.8 ms
  (was 41.9 / 63.1).

Remaining floor:
* Generator stage 1 (C = 128, the longest signals, ~45 % of the acoustic time): per FFT conv
  ~0.93 ms of complex GEMM plus ~243 MB of traffic (input, spectra out and in, product spectra,
  residual, output) at 160-235 GB/s for large working sets. That is the roofline of overlap-save
  with materialised spectra; Gauss-3M and chunking for the SLC both lost. Going lower needs fewer
  bytes: the forward transform folded into the GEMM's prologue (a custom complex GEMM).
* Stage 0 (C = 256): GEMM-bound at ~4.9 TFLOPS vs the 5.35 f32 peak; only f16 operands help
  (the opt-in path).
* Per-utterance fixed cost: ~5-7 ms for ~280 dispatches and host-side graph work (c0_hi: 14.9 ms
  for 1.25 s of audio). It dominates short sentences and is ~10 % of the corpus; cutting it needs
  fewer, larger kernels (e.g. the MRF branches in lockstep), not faster ones.
* The text side (CPU, now incl. the F0/N LSTM) is 4.9 CPU-s and finishes ~0.6 s before the GPU, so
  it is off the critical path but no longer has much slack to absorb more work.

## Round 3 (2026-12-09): expert review, section 3, plus kernel-boundary validation

Input: the external review's section 3 (ranked opportunities) and items 1.2, 1.10, 1.11 and 2.2.
The review is a hypothesis list, not a result; each item below was measured. Tools are the same as
before, plus:
* `examples/probe_r3.rs`: one GEMM's time against tile count S for the real-block, compact and
  Winograd layouts.
* `examples/latency_breakdown.rs`: an aligned per-request short-sentence breakdown.
* `examples/f16_range.rs`: f16 range instrumentation.
* `bench_acoustic` options: `--loop <case> --loops N` (a steady loop for Metal System Trace),
  `KOKORO_BENCH_UNIFORM=F` (a corpus of equal-length utterances) and config modifiers `+bank`,
  `+fftk3`, `+w0`, `+w1`, `+c<N>`, `+ss`.

Every bench run used `--cache-limit-mb 1024 --cpu-lstm`. The figures are medians of 5-7 reps on a
shared machine (load 3-7), and every comparison was run interleaved in one process or window.
Corrections the review asked for are marked in place above: 48 FFT convs, not 36; stage 1 at
length 120 F + 1; the GPU LSTM loops inside one kernel.

### R3.0 Baseline (end of round 2, config `fft64+fftk3+c0`)

c0 15.1, c1 33.7, c2 31.9, c3 39.1, c4 75.7, c5 107.5, c6 132.0, c7 162.1 ms. Corpus sample:
sequential 1627 ms; 2 threads 1480.7 (own engines) and 1478.9 ms (shared engine), RTF 0.0063.
`--hostprof` (graph build / eval): c0 0.58 / 14.04 ms, c4 5.07 / 73.99, c7 4.32 / 158.67.

### R3.7 MLX command submission: measured, not the bottleneck (review 3.7)

What MLX 0.32 does here, from the source and confirmed with traces:
* `eval` walks the graph and encodes every op on the calling thread.
* A command buffer is committed when it reaches 50 ops or 50 MB (`MLX_MAX_OPS_PER_BUFFER`,
  `MLX_MAX_MB_PER_BUFFER`; 50 is the default for this GPU class). The GPU therefore starts after
  the first ~50 ops, while the host is still encoding.
* At most 10 command buffers are in flight (`MAX_ACTIVE_TASKS`); beyond that the encoding thread
  blocks.
* Kernels go to a concurrent-dispatch encoder, with barriers only where a buffer dependency exists.

Metal System Trace (`xcrun xctrace record --template 'Metal System Trace'` on
`bench_acoustic --loop c0_hi`, parsed by a small XML script):
* c0_hi submits 12 command buffers per utterance (about 445 kernels: ~66 in the decoder front end,
  ~310 in the generator, ~140 of them style projections).
* The command buffers run back to back with ~1 us gaps. The GPU never waits on the host; it is
  busy with a dependent chain of small kernels (~30-45 us each) that cannot fill it.
* The trace itself pins the GPU at its minimum performance state ("induced"), so its absolute
  durations are inflated. The shape of the timeline is the evidence.

Experiments:
* Larger or smaller command buffers, via `MLX_MAX_OPS_PER_BUFFER` 50 (default) / 10 / 200 / 1000:
  * c0: 13.3 / 13.7 / 13.9 / 13.7 ms;
  * corpus sequential: 1603 / 1666 / 1688 / 1684 ms.
  * The default is best. Fewer, larger submissions delay the GPU's start, and smaller ones add
    commits. **Rejected.**
* The async-eval split (`async_eval` = encode and commit; then `eval` = wait) inside
  `latency_breakdown`. "Encode" grows with length (3.5 ms at 78 frames, 17.7 ms at 236) because
  past 10 in-flight buffers the encoder blocks on the GPU. It is GPU time showing through, not
  host cost.
* Explicit streams: see R3.10.

Aligned short-sentence breakdown before round 3 (`examples/latency_breakdown.rs`, corpus_short,
f32, warm). Per-request median 43.39 ms, p95 60.75. Components (medians):

| G2P | CPU text side (ALBERT, duration, encoder) | CPU F0/N LSTM | graph build | GPU encode (async_eval) | GPU wait | host copy |
|---|---|---|---|---|---|---|
| 0.91 | 12.06 | 0.99 | 0.74 | 5.12 | 21.58 | <0.1 |

The acoustic side (build + encode + wait, ~27 ms) is GPU execution time. The CPU text side
(12 ms) is the second-largest piece and belongs to the text-side owner. The largest piece is the
GPU chain for a short signal, which R3.1-R3.3 and R3.10 attack.

### R3.1 Consolidated AdaIN style projections (`StyleBank`, review 3.1): opt-in, not default

All ~140 AdaIN `fc(s)` projections (F0/N, decoder, generator) are stacked into one `[128, N]`
matrix: one GEMV per utterance, and each AdaIN slices its rows at a fixed offset
(`istftnet::StyleBank`, `Decoder::set_style_bank`, `F0NPredictor::set_style_bank`).
* c0: 14.6 vs 14.4 ms. Corpus sequential: 1620 vs 1630 ms. 2 threads: 1562-1575 vs 1574-1598 ms.
  Within noise.
* The output is not bit-identical: MLX picks a different GEMV split for the stacked matrix, which
  gives audio rel. L2 2e-3 to 1e-2 against the default. The F0 difference (last-ulp level) is
  amplified by the harmonic source's phase integrator, so it is not a defect, but it is not
  bit-identical either. Both the addmm and the matmul + add forms were tried.
* The ~140 small GEMVs are cheap and run concurrently in MLX's concurrent encoder; they were not on
  the critical path. **Kept as opt-in only** (`+bank`): no measurable gain, and it changes outputs.

### R3.2 Winograd F(4, 3) for the generator's k = 3 resblocks (review 3.2): KEPT

`fftconv::WinoConv1d`: the polyphase (dilation d) Winograd F(4, 3) with the AdaIN + Snake prologue
fused into the input transform (`WFWD_SRC`: 32 channels x 8 tiles per threadgroup, the 34 inputs
in threadgroup memory). The output transform fuses bias, residual, MRF average + LeakyReLU and the
per-threadgroup statistics (`WINV_SRC`). In between are 6 batched GEMMs `[6, S, C] x [6, C, C]`.
The weights are 6 C^2 instead of 128 C^2 per conv. Short stage-0 signals are bound by streaming
the FFT path's 33.6 MB of weights per conv, so this is the lever.
* probe_r3, one C = 256 GEMM: S = 8: FFT 0.223 ms vs Winograd 0.035; S = 64: 0.234 vs 0.172;
  S = 1024: 3.28 vs 2.53.
* Config `fft64` (FFT everywhere) -> `+w0` -> `+w01`:
  * c0: 14.6 -> 13.5 -> 13.2 ms;
  * c1: 36.3 -> 34.9 -> 34.2;
  * c4: 76.5 -> 73.4 -> 74.5;
  * c7: 162.6 -> 169.6 -> 160.1;
  * corpus sequential: 1618 -> 1607 -> 1612.
* Error: audio rel. L2 2e-6 vs the FFT path. `acoustic_side_fft_matches_upstream` passes at the
  existing tolerances: chain audio 0.9-1.7e-5, isolated generator MRF ~1e-6.
* Resident memory: -240 MB (12 convs).

### R3.3 Compact complex weights for stage 0 (review 3.5): KEPT for <= 128 tiles

The real-block weight `[[Gr, Gi], [-Gi, Gr]]` duplicates every value. In compact mode the forward
kernel writes spectra as `[32, 2S, C]` (Re rows, then Im rows). The GEMMs are:
* slots 1-31: `[31, 2S, C] x [Gr | Gi]`, with `[Gr | Gi]` the top half of the existing weight,
  taken as a strided view (no extra copy);
* slot 0: one GEMM against `[G0 | G32]` (0.5 MB extra per conv).

The inverse kernel combines the four blocks (Re = P00 - P11, Im = P01 + P10). Half the weight
bytes, twice the product rows: it wins while the GEMM is weight-bound (short signals) and loses
once it is compute-bound.
* probe_r3, C = 256: S = 8: 0.119 vs 0.223 ms (real); S = 64: 0.236 vs 0.234; S = 256: 1.013 vs
  0.843.
* Threshold sweep with Winograd on (thresholds 0 / 64 / 128 / always):

  | case | 0 | 64 | 128 | always |
  |---|---|---|---|---|
  | c0 | 13.3 | 11.7 | 11.8 | 11.8 ms |
  | c1 | 33.7 | 35.4 | 32.3 | 31.9 |
  | c2 | 31.3 | 30.5 | 29.7 | 29.7 |
  | c3 | 37.0 | 37.0 | 36.2 | 35.6 |
  | c4 | 74.5 | 73.7 | 74.3 | 76.4 |
  | c7 | 160.8 | 161.4 | 161.2 | 164.0 |

  Corpus: about equal. Rel. 3e-6. **Default: compact up to 128 tiles**
  (`istftnet::COMPACT_MAX_TILES`, ~8000 samples, i.e. utterances up to ~10 s).
* The half-precision variants the review lists (f16 spectra with f32 weights, and the reverse):
  not built. `ops::matmul` promotes mixed operands to f32, so they need a custom complex GEMM,
  which is the same work as review 3.4.

A/B, round-2 equivalent (`fft64+fftk3+c0`) vs the new default, interleaved, load ~7:
* c0: 14.6 -> 13.2 ms; c3: 38.6 -> 36.9; c4: 76.4 -> 73.1; c6: 133.2 -> 130.4; c7: 162.7 -> 160.5.
* Corpus sequential: 1657.7 -> 1632.2.
* Corpus 2 threads (own engines / shared): 1567.4 / 1575.4 -> 1551.7 / 1524.3.

### R3.4 Batching short utterances (review 3.3): bounded first, not built

Upper bound, measured: a corpus of equal-length utterances of 1000 frames each, the same total
audio and 2 threads (`KOKORO_BENCH_UNIFORM=1000`), runs at RTF 0.0059, against 0.0063 for the
real corpus. That is with zero short utterances and so zero per-utterance fixed cost to amortise.
Batching can recover at most that difference, **<= ~7 %** of the acoustic side, and realistically
less: batched GEMMs of mixed lengths still pay the long utterances' cost.

The risk is large. The transform kernels need per-tile metadata:
* which utterance, local phase and tile, offsets and length;
* the style row for the affine.

Statistics must be segmented per utterance, the harmonic source's phase accumulation and noise must
stay per utterance, and reflection padding must not cross boundaries. It would also need the
equivalence-to-unbatched tests the brief asks for. For ≤ 7 % this is not worth it ahead of the
items above, so it was **not implemented**.

If it is pursued, the design is:
* `Decoder::forward_batch(&[Request]) -> Vec<Array>` in `decoder.rs`, with an
  `FftConv1d::transform_in_segmented` taking a `[S_total, 4]` tile table.
* The scheduler (`kokoro-cli`, not owned here) would call it only for queued work of the
  throughput class, keeping batch-1 for interactive requests.

### Not attempted (judged not worthwhile this round)

* **Review 3.4, transform fused into a custom complex GEMM.** Stage 0 at short lengths is bound by
  weight streaming, which R3.2 and R3.3 now address. Stage 1's remaining cost is spectrum traffic
  (~243 MB per conv). A custom SIMD-group GEMM that beats Steel while recomputing transforms per
  output tile is weeks of work, with the review's own estimate of 5-12 % unproven.
* **Review 3.6, real-input FFT-64 and a tile-size table.** The transforms are ~25 % of a stage-1
  conv and bandwidth-sensitive. The review bounds tile growth at ~8 % of GEMM MACs, 0-3 % of the
  whole command.

### R3.5 Kernel-boundary validation (review 1.2) and boundary property tests (1.10)

Validation: every safe function in these files that launches a custom kernel checks ranks,
shapes, lengths, dtypes and the 32-bit index bound before the `unsafe` launch. The checks use
`fftconv::check_act` (`[1, T >= 1, C]` f32 with T C < 2^31) and `check`. The functions are:
* in `fftconv.rs`: `partials`, `ups_epilogue`, `affine`, `transform_in`, `transform_out_parts`
  (product layout against the signal length, residual and MRF operands, slope), and the
  `WinoConv1d` transforms;
* in `adain.rs`: `wino_out`, `adain_act_wino`, `combine_wino`;
* in `stft.rs`: `transform_padded`, `inverse_from_logits`;
* `SourceModule::forward_padded`: f0 shape, D0 < 32768 for the fixed-point accumulator, noise
  dtype;
* `BiLstm::forward`.

`FftConv1d::from_conv` rejects:
* a weight that is not rank 3, or C % 32 != 0;
* an even k;
* dilation < 1, stride != 1, or padding other than "same";
* n outside {8, 16, 32, 64, 128}, or n <= k;
* a bias of the wrong shape.

`from_conv_dtype` rejects non-float dtypes. `set_compact` needs n = 64. `WinoConv1d::from_conv`
needs k = 3 and padding = dilation. The `FftConv1d` fields are now private, with getters.

`tests/conv_boundaries.rs` checks against an f64 CPU direct convolution with random asymmetric
weights. Tolerance: max |y - ref| <= 2e-5 * max(1, max |ref|).
* **FFT**: every n in {8, 16, 32, 64, 128}, k in {1, 3, 5, 7, 11} (k < n), d in {1, 2, 3, 5}, real
  and compact layouts.
  * Lengths 1, 2, k +- 1, d +- 1, M +- 1, d M +- 1, 2 d M + d/2 + 1, 3 d M - 1.
  * Impulses on the first and last valid sample of the first three tiles of the first and last
    phase, plus t = 0 and t = T - 1, each in its own channel.
  * The fused prologue, residual and MRF + LeakyReLU epilogue.
  * Merged per-tile statistics against the whole signal's mean and M2, with exact counts.
  * 2343 cases, worst 3.6e-7.
* **Winograd**: the same around its 4-sample tiles and 32-sample threadgroup blocks, including
  T < 4, T < d and every tail. 106 cases, worst 1.6e-6.
* **Upsampling epilogue**: against a direct transposed convolution (which also checks
  `ConvTranspose1d::forward`). Strides and kernels (10, 20), (6, 12), (2, 4) and (3, 3); T_in from
  1 to 40; with and without the reflect pad; statistics; plus `partials` alone. 56 cases, worst
  1.6e-7.
* **Rejection**: each unsupported constructor argument and each malformed launcher operand
  returns an error.

### R3.6 f16 range instrumentation (review 1.11)

`fftconv::range_probe` is off by default; `examples/f16_range.rs` turns it on. It records, per
generator conv, the input spectrum, the weights and the products: max |v|, non-finite count, the
share of nonzero values that would be subnormal in f16 (< 6.1e-5) and the share that would flush
to zero (< 3e-8). It ran over all 8 fixtures, with the style vector at 1x and, as an
out-of-distribution stress, at 2x and 4x. Both the f32 run (true magnitudes) and the f16 run (what
f16 does) are reported. Output: `bench/results/session_f/f16_range.txt`.
* Worst magnitude: stage 1's k = 11, d = 1 FFT conv (n = 128, C = 128) products. 8189 at fixture
  style on the 25 s case, i.e. **8.0x headroom** below 65504. Under the 4x style stress: 22545,
  i.e. 2.9x.
* Stage 0 products: <= 7874 (8.3x) under the stress. Spectra: <= 6514 (10x). Weights: <= 2.6
  (~25000x).
* Winograd operands: <= 531 (>= 123x).
* Non-finite: **0 in every operand**, in f16 as in f32, including the 4x stress. The audio is
  finite throughout.
* Subnormal in f16: <= 1.4 % of nonzero weight values (stage-1 k = 11) and <= 0.7 % of spectrum
  values. Flush to zero: <= 0.0035 %. Products: <= 0.13 % subnormal.
* Headroom shrinks with utterance length and loudness: the largest products come from the longest
  fixture. 8x at the fixtures is adequate for the opt-in f16 path, but it is not unbounded. The
  f16 path should keep rejecting non-finite audio (review 1.12, CLI side).

### R3.8 `Decoder::set_fast(false)` releases the frequency-domain weights (review)

`Generator::disable_fft` drops the kernels and every resblock's FFT and Winograd weights (~0.88 GB;
~1.1 GB before R3.2). `set_fast(false)` and `set_fast_dtype` use it, and it is documented on
`set_fast`. Every model struct in these files has `for_each_array` (docs/THREADING.md) so that the
model can seal its arrays.

### R3.10 Explicit second GPU stream for the source branch (review 3.7): opt-in

The trace in R3.7 shows one dependent chain of small kernels. The generator's source branch
depends only on f0, the noise and the style:
* the harmonic source and its STFT;
* both stages' noise convs and `noise_res`, 12 FFT/Winograd convs.

It can therefore run on a second command queue, concurrently with the decoder front end and
stage 0. Implementation:
* `Generator::set_side_stream` and `Decoder::set_side_stream`;
* a thread-local `Stream`, because `Stream` is neither `Send` nor `Sync` and a shared engine must
  stay both;
* MLX inserts the cross-stream fences;
* disabled while tracing.

Results (`bench_acoustic`, `fft64` vs `fft64+ss`, 9 reps). Outputs are **bit-identical** (0e0),
including the 2-thread shared-engine check.
* An early pair of runs overlapped an orphaned `run_session.sh` (the first session_f attempt kept
  running after its shell died). Those numbers are discarded.
* Clean runs, load ~2.5, both orders (default -> `+ss`):
  * c0: 14.1 -> 13.6 and 14.3 -> 13.6 ms;
  * c1: 33.8 -> 32.9 and 33.5 -> 32.7;
  * c2: 31.2 -> 30.5 and 31.9 -> 31.0;
  * c3 and longer cases: within noise either way (c4-c7 swing +-10 ms between reps);
  * corpus sequential: 1579.5 -> 1565.5 and 1602.9 -> 1611.4 (a tie);
  * corpus with 2 threads (own / shared engine): 1448.4 / 1447.8 -> 1462.8 / 1468.7 (+1 %).

Verdict: 2-5 % (0.5-0.9 ms) faster on short single utterances, where one stream leaves the GPU
underfilled. A tie sequentially on the corpus, ~1 % slower with 2 workers, which already overlap.
**Kept as opt-in** (`Decoder::set_side_stream`). It suits an interactive / latency mode, not the
throughput path.

### R3.9 State at the end of round 3

The final interleaved A/B: the round-2 defaults (`fft64+fftk3+c0`) against round 3 (`fft64`:
Winograd k = 3 plus compact stage 0), f32 and f16. Quiet machine (load 2.3-3.5), 7 reps, all four
engines in one process (`bench/results/session_f/bench_acoustic_final.txt`):

| case | f32 r2 | f32 r3 | f16 r2 | f16 r3 |
|---|---|---|---|---|
| c0_hi (1.25 s) | 16.6 ms | 16.1 | 15.2 | 13.9 |
| c1_fox (4.65 s) | 33.3 | 33.2 | 30.9 | 31.1 |
| c2_alice_short | 31.5 | 30.9 | 28.7 | 27.4 |
| c3_question | 38.9 | 38.2 | 35.8 | 32.9 |
| c4_10s | 74.7 | 74.5 | 69.3 | 64.5 |
| c5_15s | 103.6 | 101.1 | 93.4 | 88.0 |
| c6_20s | 130.8 | 127.9 | 126.0 | 112.6 |
| c7_25s | 163.2 | 160.4 | 145.3 | 142.7 |
| corpus, sequential | 1647.1 | 1598.1 (-3.0 %) | 1470.2 | 1395.5 (-5.1 %) |
| corpus, 2 threads (own / shared) | 1549.7 / 1541.8 | 1516.9 / 1524.0 (-1-2 %) | 1339.4 / 1333.8 | 1274.5 / 1273.9 (-4.5 %) |

Audio rel. L2 of r3 against r2: 2e-6 (f32). f16 against f32 stays at 1-2e-3, as before.

The whole command (`bench/run_session.sh`, `bench/results/session_f/`, 5 runs each, all
uncontended, load 2-3; session e = end of round 2):
* f32: 12.16, 12.11, 12.08, 12.04, 12.43 s, median **12.11 s** (session e: 12.56 s, -3.6 %).
* f16: 10.77, 10.74, 10.72, 10.66, 10.66 s, median **10.72 s** (session e: 11.10 s, -3.4 %).
* Model-resident passes (`--mode warm`, median of 3): f32 11.98 s, f16 10.10 s.
* Same-session mlx-audio fp32: 60.25 s, so 4.98x (f32) and 5.62x (f16).
* Short-sentence latency (`kokoro bench --mode latency`, 150 requests), median / p95:
  * f32: 41.5 / 58.6 ms (session e: 43.2 / 60.7);
  * f16: 37.1 / 52.9 ms (38.9 / 55.8).
* `bench/equivalence.sh`: pass. 44,808,600 samples, exactly upstream's. Per-line SNR median 19.53
  dB, unchanged to 1e-4 dB. Mel median excess 0.0005 dB; worst ratio 1.030 (round 2: 1.030).

Remaining floor:
* **Stage 1 (C = 128, the long signals, ~45 % of acoustic time)** is untouched by this round. Per
  FFT conv it costs ~0.93 ms of complex GEMM plus ~243 MB of spectrum and activation traffic. Only
  the fused transform GEMM (review 3.4) attacks this, against MLX Steel's already-near-peak GEMM,
  so it is a multi-week bet for <= 5-12 %.
* **Stage 0 at short lengths** now runs Winograd for k = 3 and half-weight compact FFT for k = 7 /
  11. Its remaining cost is still mostly streaming the k = 7 / 11 weights (16.8 MB per conv
  compact). Only f16 weights (the opt-in path) or a smaller transform reduce it.
* **The per-utterance chain** (c0_hi ~13-14 ms for 1.25 s of audio): ~445 small dependent kernels
  on a GPU the trace shows continuously busy. Submission is not the problem (R3.7). Only fewer,
  larger kernels help: the opt-in side stream gives 2-5 % on short single utterances, and batching
  across utterances would give <= 7 % on the corpus.
* **Short-sentence latency** is ~41 ms: ~27 ms GPU and ~12 ms CPU text side (another owner's area).
  The acoustic share for a 2-4 s sentence is near its chain floor. Further cuts mostly come from
  the CPU text side and from streaming, which the review notes is constrained by the bidirectional
  LSTMs and InstanceNorm.

## Round 4 (GPU), 2026-12-10: acoustic GPU path, goal 2x

Baseline: `bench_acoustic --configs fft64 --reps 5 --cpu-lstm --cache-limit-mb 1024 --threads 2`
with `bench/out/baseline_bin/bench_acoustic`. Every timing ran under `bench/excl.sh` + `heavy`, and
the A/B runs interleaved baseline and candidate binaries in one locked window. Accuracy tool:
`examples/acoustic_ref.rs` runs the library default (`F0NPredictor::new` + `Decoder::new`, GPU
LSTM, `Noise::Seeded(0)`) on all 8 fixtures. `--save` writes audio + F0 per case, and `--compare`
prints audio rel L2 and max |dF0|. The reference from the unmodified tree is
`bench/out/r4/ref_default.safetensors`.

Result up front: **the 2x goal was not reached.** The bench's `fft64` row got faster on short
cases (c0 -10 %, c1-c3 -2 to -4 %), but only because that config now matches the library
default. The library / CLI default path is bit-identical to the start of the round and
runs at the same speed. Long utterances and the corpus did not change beyond noise.

### R4.0 Where the time goes (measured, no code change)

* **Synced per-stage profile** (`latency_breakdown`-style, one eval per stage, so totals are
  inflated). c0: total 20.2 ms; gen0 4.33, gen1 3.70, gen0_x_source 2.13, gen1_x_source 1.78,
  decoder blocks ~0.7 each. c4: total 92.6 ms; gen1 30.0, gen0 14.8, gen1_x_source 11.5,
  gen0_x_source 5.5, front end ~6, F0N ~2.6.
* **Ablation** (temporary hooks that replaced a part with a cheap stand-in of the right shape;
  median of 11; c0 / c1 / c4 in ms; removed again after measuring):

  | variant | c0 | c1 | c4 |
  |---|---|---|---|
  | full | 13.50 | 31.01 | 75.25 |
  | no F0N blocks | 11.77 | 30.66 | 72.87 |
  | no decoder front end | 10.67 | 29.08 | 69.13 |
  | no stage-0 MRF | 9.62 | 24.12 | 58.16 |
  | no stage-1 MRF | 9.05 | 19.88 | 44.82 |
  | no noise resblocks | 9.85 | 24.75 | 58.22 |
  | no generator resblocks at all | 3.74 | 6.47 | 15.62 |
  | no F0N + no front end | 10.91 | 28.03 | 68.02 |
  | everything removed | 1.07 | 3.11 | 7.95 |

  The generator resblocks (MRF + noise) account for ~75-80 % of every case. Stage-1 MRF alone is
  ~40 % of c4. The F0N and front-end parts that run on generic MLX ops cost 1-3 ms (c0) to 6 ms (c4)
  together, so no rewrite of them can reach 2x.
* **Transforms are at copy bandwidth** (`probe_r4 --transforms`, stage-1 shapes, 60001 x 128):
  fwd n=64 188 GB/s, inv n=64 202, fwd n=128 160, inv n=128 227, Winograd in 195 / out 222,
  against 220 GB/s for a copy-like kernel of the same bytes. Stage 0 (10000 x 256): 190-212
  against 295 for the copy. Only fwd n=128 has a little room (<= 0.1 ms per conv).
* **Mixing GEMMs run at ~75 % of peak** (MLX Steel ~4.8 TF-equiv f32). Per conv: C=128 k=7
  0.91 ms, k=11 n=128 0.88, Winograd 0.63. C=256: 0.64 / 0.84 / 0.41. Stage-1 FFT conv whole
  (`fftconv_parts`): in 0.47 + gemm 1.13 + out 0.62 ms.
* **Dependent dispatch cost** (`probe_r4` default): a tiny op that depends on the previous one
  costs ~7.5 us, an independent one ~2.7 us. A 60000 x 128 elementwise chain runs at ~330 GB/s.

Conclusion: on long inputs the f32 path sits close to the roofline. Its bytes are at copy
speed, its flops are in a GEMM at ~75 % of peak, and f16 / bf16 storage fails the 1e-4 budget
(R1/R2). A 2x on long utterances would need roughly half the flops or half the bytes at f32
accuracy. None of the ideas below got there.

### R4.1 Bench `fft64` uses the stage-0 compact layout, as the library default does -- KEPT

`Generator::enable_fast` (which `bench_acoustic` calls directly) never turned on R3.3's compact
stage-0 weights. The library default (`enable_fft(64)`) did, so the bench measured a slower
config than the CLI uses. `enable_fft` now forwards to `enable_fast`, and `enable_fast(64, ..)`
sets `set_compact_stage0(COMPACT_MAX_TILES)` itself. Library outputs: bit-identical
(`acoustic_ref --compare`: 0 on all 8 fixtures). Bench fft64 output moves by 2-3e-6 (the R3.3
compact difference). Earlier A/B (fft64 vs fft64+c128): c0 13.8 -> 12.3, c1 32.6 -> 31.8,
c2 30.8 -> 30.2, c3 37.0 -> 36.4, c4 75.3 / 75.8, c7 160.4 / 160.1, corpus 1575.9 -> 1555.3 ms.

### R4.2 MRF branches on their own GPU streams -- REJECTED

Resblocks 0 and 1 of each MRF are independent, so I ran them on two extra streams (a
thread-local stream set used by `forward_fft_bank`), with or without R3.10's source-branch
stream. fft64 / +bs / +bs+ss: c0 13.6 / 13.9 / 13.4, c1 32.7 / 34.3 / 34.4, c3 36.8 / 42.0 /
40.9, c4 73.0 / 77.6 / 81.6, c6 127.2 / 149.3 / 133.7, c7 157.3 / 172.3 / 164.8, corpus seq
1589 / 1703 / 1655 ms. Outputs bit-identical. The cross-stream fences cost more than the
overlap gains; the GPU is already busy (the concurrent encoder overlaps independent
kernels within one stream).

### R4.3 MLX tape width (`MLX_BFS_MAX_WIDTH` 20 / 100 / 1000) -- no effect

A wider BFS order could interleave the three MRF branches more. Two interleaved rounds: c0
12.0 / 12.0 / 12.0 ms (one 16.7 warm-up outlier), c1 31.1-32.4 for every width, and c4
74.6-80.5, with the spread inside one width as large as the spread between widths. Left at
the default.

### R4.4 Gauss 3-multiply complex GEMM (custom simdgroup-MMA kernel) -- REJECTED

The idea: mix the spectra with 3 real GEMMs per complex product (Gr, Gi, Gr+Gi) in one Metal kernel,
instead of the [2C, 2C] real block (4 multiplies), for -25 % flops. It was correct (rel 4-6e-7).
Best variant (threadgroup-memory sums, register prefetch, fully unrolled): 3.79 TF-equiv,
against MLX Steel's 4.77 for the same complex product. C=128, S=1035: 1.147 vs 0.911 ms; C=256,
S=173: 0.782 vs 0.662; weight-bound C=256, S=8: 0.260 vs 0.217. The three operand pairs need
0.75 fragment loads per MMA against Steel's 0.5, and 22 KB of threadgroup memory limits
occupancy. Without explicit unrolling it was 5x slower, and register-side sums via
`thread_elements()` reached only 2.3-2.5 TF. (This is the round-2 "Gauss-3M" dead end, now
also as a hand-written kernel.)

### R4.5 Direct (MLX `conv1d`) front-end convs for short inputs -- REJECTED

`probe_r4 --frontend` predicted -0.06 ms per conv at T=50 for direct conv against the Winograd
GEMM (front-end shapes 1104->1024, 1024->1024, 1104->512). In the bench (fft64+fd0 vs fft64):
c0 12.2 / 12.3, c4 74.5 / 75.9, corpus 1551.6 / 1564.1 ms. That is within noise, and it changed
c0's audio by 7e-6. Reverted.

### R4.6 Stage-1 compact layout -- not useful

`probe_r3`: C=128 compact only helps at <= 32 tiles (F <= ~16 frames, shorter than any fixture).
The C=256 Steel GEMM has a step from S=64 to S=96 (0.234 -> 0.423 ms) because its 64-row blocks
re-stream the weights. The existing 128-tile compact cut-over already sits past that step.

### R4.7 Final A/B (interleaved: base, new, base, new; one locked window)

| case | baseline run 1 / 2 | final run 1 / 2 |
|---|---|---|
| c0_hi | 13.9 / 14.1 | 12.4 / 12.5 |
| c1_fox | 32.9 / 33.3 | 31.5 / 31.7 |
| c2_alice_short | 31.5 / 31.3 | 30.5 / 30.8 |
| c3_question | 38.0 / 37.9 | 36.5 / 37.2 |
| c4_10s | 74.8 / 74.6 | 74.0 / 75.7 |
| c5_15s | 101.0 / 101.2 | 101.1 / 103.9 |
| c6_20s | 130.2 / 127.6 | 130.2 / 133.5 |
| c7_25s | 162.3 / 168.4 | 160.3 / 179.1 |
| corpus seq (ms) | 1567.3 / 1589.1 | 1558.6 / 1604.0 |
| corpus 2 threads, own engines | 1448.7 / 1482.6 | 1434.2 / 1519.4 |
| corpus 2 threads, shared engine | 1444.9 / 1493.5 | 1435.1 / 1464.5 |

(`bench/out/r4/final_ab.txt`.) The machine drifted during the second pair: both binaries got
slower on long cases. Only c0-c3 show a real gain, and that comes from R4.1, which the
library default already had.

Accuracy: `acoustic_ref --compare bench/out/r4/ref_default.safetensors` gives audio rel L2 0
and max |dF0| 0 on all 8 fixtures. Tests: `acoustic_side` 6/6, `conv_boundaries` 4/4, `e2e` 1/1
pass, unchanged.

### R4.8 What is left (and why I stopped)

* The f32 long-utterance path is at its roofline: transforms at copy bandwidth, mixing at
  ~75 % of GEMM peak. The obvious ways to beat it are known dead ends: Gauss-3M (now twice),
  bf16 / f16 (accuracy), and a third worker thread.
* Short utterances are bound by streaming frequency-domain weights (stage 0 compact: 16 MB per
  k = 7 conv, 18 convs per utterance) plus ~450 dependent dispatches. Direct convs only win
  below ~250 samples at stage 0, and the c0 fixture is already past that. The f16 weight
  rounding alone (~3e-4 relative per conv) breaks the budget.
* Not attempted: a fused transform+GEMM kernel (R3's "multi-week bet"), cross-utterance
  batching (R3.4 bounded it at <= 7 % on the corpus), and Winograd F(6, 3). For F(6, 3), the f32
  error growth of the larger transform is the risk.

## Round 4: CPU engine, 2026-12-10 (second acoustic engine on the CPU, heterogeneous scheduling)

Goal: a native CPU acoustic engine (Rust + Accelerate + NEON, no MLX in its forward pass) that
computes the same function as `F0NPredictor::forward_shared` + `Decoder::forward`, so the
scheduler can vocode some utterances on the CPU while the GPU runs the rest. Round target: 2x
on every benchmark. **Result: -10 % whole command, not 2x** (details below).

### C4.1 Spike: stage-1 MRF on the CPU (go / no-go)

`examples/bench_cpu_vocoder.rs`: the stage-1 MRF chain (resblocks 3-5, C = 128, k = 3 / 7 / 11,
dilations 1 / 3 / 5, AdaIN + Snake) on c4_10s (T = 60001 rows), checked against the GPU's
`Generator::mrf(1, ..)` (rel. L2 4.7e-7).

Formulation: a transform-domain conv on blocks of 32 tiles. Dilation goes through polyphase
tiles, so a dilated conv is the plain conv on strided rows. The forward and inverse transforms
are one GEMM each. The mix is per transform point: Winograd F(4, 3) for k = 3 (6 real GEMMs
`[B, C] x [C, C]`), and 32-point real DFT overlap-save for k = 7 / 11 (4 real GEMMs per complex
frequency). The AdaIN + Snake prologue is NEON (Cephes sin, Cody-Waite by pi/2). The epilogue
does bias, residual and MRF accumulate / average, plus per-block f32 two-pass statistics merged
in f64 in block order, so the output does not depend on the team size.

| | stage-1 MRF, c4_10s | ns / sample / conv |
|---|---|---|
| GPU (fast path) | 36-42 ms | 33-39 |
| CPU, 8 workers, machine otherwise idle | 64-72 ms | 60-66 |
| CPU, 8 workers, GPU decoding c4_10s in a loop meanwhile | 93-106 ms | 86-99 |

Projected whole utterance: ~170 ms on the CPU against 73 ms on the GPU, i.e. 2.3x alone and
~3x under GPU load. The brief's bar was <= 2.5x, so this was a **marginal GO**.

BNNS was priced afterwards at the coordinator's request (`BNNSFilterCreateLayerConvolution`,
f32, C = 128, T = 60000, CHW). It reached ~3.5 TFLOPS direct-equivalent on 8 threads, with
error ~1e-6. Per conv that is 3.9 ms (k = 7) and 5.8 ms (k = 11). That
is not faster than the FFT path above (~3 ms per k = 11 conv, including the fused prologue,
epilogue and statistics). BNNS would also need CHW transposes and separate prologue and
epilogue passes. Not used. The Core ML figure of 4-5.6 TFLOPS was f16. BNNSGraph was not tried.

### C4.2 The engine (`crates/kokoro-mlx/src/cpu_vocoder/`)

Files:
* `team.rs`: SPMD team. The caller is worker 0. A barrier spins ~2000 iterations, then sleeps
  on a condvar. Work items are claimed dynamically from a counter.
* `conv.rs`: the generator convs (Direct / Winograd / FFT), prologue and epilogue as in C4.1.
* `blocks.rs`: `AdainResBlk1d` for the F0/N blocks and the decoder front end. Each phase splits
  work into column blocks, so the InstanceNorm statistics never cross workers.
* `source.rs` + `tables.rs`: ports of the harmonic source and of the STFT / iSTFT kernels. The
  brief said these were host-side; they are Metal kernels, so they were ported. The SLEEF
  `sinf_u35` / `tanhf_u10` replay, the 2^-48 fixed-point phase cumsum and pocketfft's
  radf5 / radf4 are reproduced operation for operation.
* `mod.rs`: `CpuAcoustic::new(&Weights, workers)` and `from_host(&HostWeights, ..)` (weights
  copied out once, so the build can run on another thread). Also `f0n(..)`, `forward(asr, f0, n,
  s_dec, noise)` and `acoustic_host(shared, asr, frames, ref_s, noise)`.

Noise: `Seeded` draws with MLX's PRNG on the CPU device (the same key schedule). That is the
only MLX call, and it agrees with the GPU path's draws (audio 9e-6 rel. L2 apart, same as with
provided noise).

Three measured changes after the first full build:
* **Dynamic work claiming** (`Ctx::items`): 340 -> 167 ms on c4_10s. With a static split, one or
  two workers sat on E-cores or busy cores and ran 2-3x slower, so the other workers spent
  60 % of every conv in the barrier. Which worker runs a block does not change what the block
  computes, so the output is still independent of team size and timing (tested).
* **Block size adapted to length** (at least 24 blocks per conv), so short signals still spread
  over the team.
* **Direct algorithm for stage 0 below 1500 rows** (`DIRECT_BELOW`). Streaming the FFT weights
  (8 MB per C = 256 conv, once per block) costs more there than the direct conv's extra flops.
  c0_hi stage 0: 10.8 -> 8.8 ms. Above ~2000 rows the FFT path wins (c1_fox / c4_10s get 13 % /
  25 % slower when forced direct).

Standalone (`examples/bench_cpu_acoustic.rs --gpu`, 8 workers, F0/N blocks + decoder, against
the GPU decoder alone):

| case | CPU | GPU decoder | ratio |
|---|---|---|---|
| c0_hi (1.25 s) | 32.4 ms | 11.2 ms | 2.9 |
| c1_fox (4.65 s) | 76.8 | 31.0 | 2.5 |
| c4_10s (12.5 s) | 161.3 | 76.1 | 2.1 |

Phases for c4_10s, in ms:

| front end | source + STFT | noise branch 0 | ups 0 | MRF 0 | noise branch 1 | ups 1 | MRF 1 | conv_post + iSTFT |
|---|---|---|---|---|---|---|---|---|
| 18 | 4 | 10 | 3 | 31 | 21 | 3 | 56 | 2 |


### C4.3 Equivalence (`crates/kokoro-mlx/tests/cpu_vocoder.rs`, all 8 fixtures, tolerance 1e-4)

* F0 / N predictor from upstream's BiLSTM output, against upstream: 1.8-3.3e-7. Against the GPU:
  1.4-2.6e-7.
* Decoder audio from upstream F0 / N with provided noise, against upstream: 1.0-1.9e-5. Against
  the GPU: 0.97-1.8e-5.
* Full CPU chain (CPU F0/N feeding the CPU decoder), against upstream: 0.6-3.6e-2. This is
  reported, not gated. The GPU's own full chain is at 0.7-2.4e-2 on the same fixtures: the
  phase integrator amplifies 1e-7 F0 differences on both paths.
* Determinism: the same bytes for 1, 2, 3, 5, 8, 8 and 12 workers, on c0_hi (direct stage 0) and
  c1_fox (FFT stage 0).
* `bench/equivalence.sh` with the CPU lane on (`rust_corpus_hetero`): **pass**. Mel median
  ratio 0.999, worst 1.035 (round 3: 1.030), 44,808,600 samples.

### C4.4 Scheduler integration (`crates/kokoro-cli/src/engine.rs`, `main.rs`)

Options: `--acoustic-cpu-workers N` (team size, default 8; 0 = GPU only) and
`--acoustic-cpu-ratio X` (default 4).

The CPU lane is one more acoustic worker with its own bounded queue. It does not wait for the GPU
warm-up, and it builds the engine on first use, in its own thread, from `HostWeights`. Those
are copied at model load through the new `Kokoro::load_with_extra` hook, ~30 ms. Text workers
route each result to the lane its job was assigned to.

Lane assignment is `lanes_for(tokens, ratio)`: a list schedule over the jobs in canonical order
(most tokens first, ties in input order). Each job goes to the lane that would finish it first,
with cost `tokens + 8` on the GPU and `ratio` times that on the CPU. This is a pure function of
the jobs' token counts and the ratio, never of timing, issue order, batch sizes or thread
counts.

The first version used the issue order. That made `--order input` change which jobs took the CPU
lane, and so changed the WAV. `cli_matches_upstream_chunks_and_durations` caught it, and it is
fixed: the test now passes.

Byte-determinism: identical WAVs across repeated runs, `--text-threads 2` and
`--acoustic-threads 3`. Against GPU-only output: 12.9 % of samples differ (the CPU lane's
chunks), 43 dB SNR. That is the same order as GPU against upstream.

Measured on Alice ch1-3, one process each, locked. Whole-command seconds:

| config | runs |
|---|---|
| GPU only | 11.87, 11.92, 12.64, 12.92 |
| 8 workers, ratio 3 | 11.25 |
| 8 workers, ratio 3.5 | 11.94 |
| 8 workers, ratio 4 | 10.73, 10.35, 11.13, 10.21, 10.54 |
| 8 workers, ratio 5 | 11.19 |
| 6 workers, ratio 3 | 12.26 |
| 10 workers, ratio 4 | 11.05 |

8 workers with ratio 4 became the default. The text team size (`KOKORO_TEXT_TEAM` 4 vs 8)
made no measurable difference with the lane on: 10.00 / 10.45 against 10.01 / 11.05. How
the SME units are shared between the text team and the CPU lane is left to the OS scheduler;
no explicit partition was tried.

Concurrent delivered rates (the consult's metric), from one hetero / GPU-only pair:
* The CPU lane takes 52 of 256 jobs, 20.1 % of the audio.
* GPU lane **g = 1.00**: the GPU lane is not slowed by the CPU lane and stays the bottleneck.
* CPU lane **c = 0.27**, g + c = 1.27.
* The model 0.35 + 11.8 / (g + c) predicts 9.6 s; measured 10.2-11 s.
* A 2x whole command needs c ~ 1, i.e. a CPU engine ~3.7x faster than this one.

### C4.5 Final numbers (`bench/results/session_g`)

* Whole command (`SKIP_BUILD=1 PHASES=cold REPS=3 SKIP_CACHEWARM=1 TAG=-hetero`), new default:
  10.48 / 10.90 / 10.99 s, median **10.90 s**. Baseline is 12.15 s (-10.3 %). Same window, GPU
  only (`TAG=-gpuonly`, `--acoustic-cpu-workers 0`): 11.92 / 12.11 / 12.12, median 12.11 (-10.0 %).
  No contention samples in any of the six runs. Load average was 5-8 from other agents' work.
  User CPU goes from ~21 s to 74-82 s per run: the CPU lane is busy for ~9 s on 8 threads.
* Latency (`PHASES=latency`): **34.9 / 52.1 ms** median / p95, against a baseline of 41.5 / 58.1.
  This gain is not from this work. The latency path (`synthesize_cpu`, one chunk at a time) does
  not use the CPU lane, and the CPU engine would be slower there (c0_hi 32 ms against the GPU's
  11 ms). The improvement comes from the text-side round. Weights are still copied at load,
  outside the timed region.
* Extra memory used by the lane (host weight copy, prepared transform-domain weights, reused
  activation buffers) was not measured.

### C4.6 Not done / next steps

* Gauss 3M complex mixing: -25 % of mix flops; the mix is ~40 % of conv time.
* `sme.rs`'s hand-written SME GEMM: ~2.0 against 1.65 TFLOPS per cluster.
* Winograd for the front end: 18 ms of 161 on c4_10s.
* Cluster-affine block claiming, as in `cpu_team.rs`.
* Latency ideas: tiny utterances entirely on the CPU loses as measured (2.9x slower). The
  source / noise branch on the CPU concurrently with the GPU main path was not tried.
* Together these might bring c from 0.27 to ~0.4 (whole command ~9 s), still far from 2x.

## Round 4b (GPU), 2026-12-10: four bounded experiments from the expert reviews

Protocol as round 4: `bench_acoustic --configs fft64 --reps 5 --cpu-lstm --cache-limit-mb 1024
--threads 2`, every timing under `bench/excl.sh` + `heavy`, binaries interleaved A B B A in one
locked window. Two references: `bench/out/baseline_bin/bench_acoustic` (start of round 4; its
`fft64` lacks R4.1's compact stage 0, so its c0-c3 are 1-2 ms slower) and `r4final`, the same
bench built from the round-4 tree before these changes (isolates this round). Accuracy:
`acoustic_ref --compare bench/out/r4/ref_default.safetensors`. New probe:
`examples/probe_r4b.rs` (`--check`, `--parts`, `--wino-check`, `--wino`, `--mem`, default = the
short-tile sweep). New tests: `tests/conv_variants.rs`. Raw outputs: `bench/out/r4b/`.

### R4b.1 No statistics for the last inverse transform of a resblock -- KEPT (bit-identical)

Every caller of the 8 generator resblocks (6 MRF + 2 `noise_res`) discarded the (mean, M2, count)
that the resblock's last inverse transform computes and stores. The inverse kernels (`INV_SRC`,
`INV64_SRC`, `INV128_SRC`, `WINV_SRC`, and the new ones below) take a `STATS` template flag; with
`STATS = false` they return right after storing the output (uniform per threadgroup, so no
barrier divergence) and the statistics output is a 1-element placeholder.
`AdaINResBlock1::forward_fft_out` is the no-statistics entry point the generator now uses;
`forward_fft_bank` keeps its signature. Output bit-identical (`acoustic_ref`: 0 on all 8). Time:
within noise (r4final vs this, A B B A: c0 12.7 / 12.5 vs 12.3 / 12.6 ms, c4 73.9 / 75.9 vs
75.4 / 74.9, corpus seq 1563 / 1577 vs 1551 / 1586). The removed work is 3 C floats per tile
and a short reduction, ~0.1-0.3 % of a stage-1 conv; kept because it is free and exact.

### R4b.2 Length-adaptive tiles for short signals -- KEPT (c0 -3 %, other fixtures unaffected)

New pieces (`fftconv.rs`):
* `ShortFftConv1d`: 16- and 32-point tiles in the compact layout, one tile per thread (8 tiles x
  32 channels per threadgroup, no threadgroup memory in the forward kernel): the n real samples
  are packed as n/2 complex values, FFT-8 / FFT-16 in registers, real split as in the n = 128
  kernels; the inverse kernel combines the compact products and has the full fused epilogue
  (bias, residual, MRF average + LeakyReLU, statistics per 8-tile threadgroup).
* `FftConv1d::derive(64)`: the n = 128 conv at n = 64.
* Weights cost nothing: for k < n_small, `G_n[f] = G_{2n}[2f]` (and slot 0 of every size is
  (G_0, G_Nyquist)), so the smaller transform's weights are a strided view of the existing ones
  (`wf.index((step..).stride_by(step), 0..C, ..)`), no copy, no DFT. Steel takes the strided batch
  without copying (times identical to contiguous copies in the probe).
* `GenConvSet`: a conv plus length-limited variants; `pick(T)` is a pure function of the signal
  length. `SHORT_TILES` holds the defaults; `Generator::set_short_tiles(bool)`.

Sweep (`probe_r4b`, a dependent chain of 12 complete convs -- affine, prologue + forward
transform, GEMM(s), inverse + residual + statistics -- with distinct weights, d = 1,1,3,1,5,1
twice; round-robin median of 21; ms per conv). Frames F = 25..500 cover n = 64 tile counts S
of 9..173 at stage 0 and n = 128 S of 26..510 at stage 1; F = 186 / 219 are c1 / c3:

| stage 0 (C = 256), k = 7, T = 20 F | 500 | 760 | 1000 | 1260 | 1500 | 2000 | 3720 | 4380 | 10000 |
|---|---|---|---|---|---|---|---|---|---|
| n = 64 compact (current) | 0.189 | 0.200 | 0.209 | (0.46*) | 0.226 | 0.356 | 0.489 | 0.567 | 1.089 |
| n = 32 | 0.161 | 0.163 | 0.208 | | 0.227 | 0.315 | 0.465 | 0.601 | 1.170 |
| n = 16 | 0.130 | 0.159 | 0.196 | | 0.233 | 0.324 | 0.483 | 0.608 | 1.239 |

| stage 0, k = 11 | 500 | 760 | 1000 | 1260 | 1500 | 2000 | 3720 | 10000 |
|---|---|---|---|---|---|---|---|---|
| n = 64 compact (current) | 0.192 | 0.206 | 0.212 | 0.222 | 0.230 | 0.333 | 0.565 | 0.975 |
| n = 32 | 0.167 | 0.205 | 0.203 | 0.223 | 0.280 | 0.300 | 0.595 | 1.271 |

| stage 1 (C = 128), k = 11, T = 120 F + 1 | 3001 | 4561 | 6001 | 7561 | 9001 | 10801 | 12001 | 22321 | 60001 |
|---|---|---|---|---|---|---|---|---|---|
| n = 128 (current) | 0.221 | 0.246 | 0.262 | 0.362 | 0.401 | 0.408 | 0.452 | 0.825 | 1.969 |
| n = 64 (derived, real-block) | 0.171 | 0.228 | 0.240 | 0.311 | 0.353 | 0.404 | 0.458 | 0.750 | 2.205 |
| n = 64 compact | 0.171 | 0.223 | 0.268 | 0.325 | 0.382 | 0.432 | 0.520 | 0.803 | 2.487 |
| n = 32 | 0.193 | 0.257 | 0.313 | 0.369 | 0.434 | 0.507 | 0.596 | 0.973 | 2.662 |

(* one load spike hit every variant at that point.) Stage 1 k = 7 (n = 64 real today): n = 64
compact, 32 and 16 all lost or tied at every length. Four earlier runs of the 6-conv version
(`short_tiles_sweep_early.txt`) agree. The k = 7 n = 32 wins at 2000 / 3720 are GEMM row-block
quantisation (2S just above a multiple of 64), not a trend, and too fragile to encode.

Defaults (`SHORT_TILES`): stage 0 k = 7 -> n = 16 for T <= 1260 (F <= 63); stage 0 k = 11 ->
n = 32 for T <= 1260; stage 1 k = 11 -> n = 64 for T <= 10801 (F <= 90). Of the fixtures only c0
(F = 50) is that short; 3 of the 32 corpus-sample utterances (23 of 256 in the full corpus) fall
under the stage-1 limit, none under the stage-0 ones.

* Accuracy: c0 audio rel L2 3.3e-6 vs the round-4 reference, the others 0. Kernel error vs an
  f64 direct conv (`tests/conv_variants.rs`, 2032 short-tile + 624 derived cases, lengths around
  tiles, phases and 8-tile threadgroups, impulses, prologue / residual / MRF epilogue): 3.2e-7
  and 2.8e-7 (tolerance 2e-5); statistics 8e-8.
* Bench (r4final vs this, A B B A): c0 12.6 / 12.5 -> 12.1 / 12.3 ms; c1-c7 and the corpus within
  noise, as expected.
* Memory: +0 (views; slot 0 shares the compact `wc0`). Load time: +~0 (views).

### R4b.3 Minimal filtering F(2, 7) for short stage-0 k = 7 convs -- NOT BUILT (premise gone)

The precondition was "only if R4b.2 leaves short cases weight-bound". `probe_r4b --parts`
times each component at stage-0 shapes with 12 GEMMs per eval on 12 distinct weight copies
(streamed from DRAM) against 12 GEMMs on one shared copy (cache-resident). At T = 500 / 1000
(F = 25 / 50): n = 16 GEMM streamed 0.093 / 0.146 ms vs shared 0.093 / 0.153; even the n = 64
compact path (16.8 MB per conv) is 0.160 streamed vs 0.158 shared at T = 1000. So weight bytes do
not bound these GEMMs; small-M tiling efficiency does. F(2, 7) would cut weight bytes (2.1 vs 4.2
MB) but raise MACs from 3.2 C^2 (n = 16) to 4 C^2, so it would lose.

### R4b.4 Winograd F(6, 3) for the k = 3 resblocks -- KEPT (-1 to -3 % across lengths)

`WinoConv1d::from_conv_tile(.., 6)`: 8-point transforms on 6-output tiles (points 0, +-1, +-2,
+-1/2, inf). The matrices were derived exactly with rational arithmetic; the same construction
reproduces the existing F(4, 3) matrices. Input transform in symmetric pairs (p +- q), output
transform via sums / differences of the point pairs. `WFWD6_SRC` / `WINV6_SRC` mirror the F(4, 3)
kernels (8 tiles x 32 channels per threadgroup, 50 shared inputs), with the same fused prologue
and epilogue. 1.33 instead of 1.5 MACs per output, and 8/6 instead of 6/4 transform values per
sample.

* Error vs an f64 direct conv (`probe_r4b --wino-check`, C = 128, asymmetric weights,
  dilations 1, 2, 3, 5, lengths around tiles and 48-sample threadgroups; normal, offset
  100 + 0.01 noise, alternating +-5 and impulse inputs): max |y - ref| / max(1, max |ref|)
  F(4, 3) 1.2e-6, **F(6, 3) 5.5e-6** (limit 3e-5); rel L2 5.2e-7 vs 1.4e-6.
  `tests/conv_variants.rs` (C = 32, with prologue / residual / MRF epilogue and a
  cancellation-heavy case): 1.3e-6.
* Complete conv (`probe_r4b --wino`, chain as above, ms per conv):

  | stage 0 (C = 256), T | 500 | 1000 | 2000 | 3720 | 4380 | 6000 | 10000 |
  |---|---|---|---|---|---|---|---|
  | F(4, 3) | 0.116 | 0.125 | 0.178 | 0.287 | 0.328 | 0.426 | 0.722 |
  | F(6, 3) | 0.128 | 0.126 | 0.177 | 0.264 | 0.296 | 0.390 | 0.669 |

  | stage 1 (C = 128), T | 3001 | 6001 | 12001 | 22321 | 26281 | 36001 | 60001 |
  |---|---|---|---|---|---|---|---|
  | F(4, 3) | 0.127 | 0.189 | 0.326 | 0.600 | 0.728 | 0.969 | 1.757 |
  | F(6, 3) | 0.121 | 0.178 | 0.296 | 0.547 | 0.663 | 0.934 | 1.593 |

  Default: F(6, 3) for both stages' k = 3 resblocks, keeping F(4, 3) at stage 0 for
  T <= 1000 (`WINO6_STAGE0_F43_MAX_T`; fewer tiles means fewer threadgroups there).
  `Generator::set_wino6(bool)` switches back.
* Audio vs the round-4 reference: 1.7-3.4e-6 rel L2 on all 8 fixtures, max |dF0| 0.
* Memory: +12.5 MB resident (F(6, 3) weights are 8 C^2 instead of 6 C^2, plus the F(4, 3)
  copies kept for short stage-0 signals), measured with `probe_r4b --mem`: the fast path's
  frequency-domain weights are 849.0 MB against 836.5 MB without the round-4b variants.

### R4b.5 Final state

A B B A windows, `bench/out/r4b/final_ab2.txt` (quiet, load ~2.5; `final_ab1.txt` overlapped
another agent's cargo test and agrees within its noise). Medians of 5 reps per run, two runs per
binary:

| case | baseline_bin | r4final (round-4 tree) | round 4b | vs r4final |
|---|---|---|---|---|
| c0_hi (1.25 s) | 13.9 / 13.9 ms | 12.4 / 12.7 | 12.1 / 12.1 | -3.6 % |
| c1_fox (4.65 s) | 33.3 / 33.0 | 31.8 / 32.4 | 31.3 / 31.1 | -2.8 % |
| c2_alice_short | 31.3 / 31.4 | 30.7 / 30.5 | 29.6 / 30.1 | -2.5 % |
| c3_question | 37.5 / 38.2 | 36.5 / 36.6 | 36.4 / 36.3 | -0.5 % |
| c4_10s | 75.2 / 74.1 | 73.8 / 74.5 | 73.0 / 73.7 | -1.1 % |
| c5_15s | 101.1 / 101.1 | 101.2 / 102.7 | 98.8 / 98.9 | -3.0 % |
| c6_20s | 129.1 / 129.6 | 128.7 / 130.2 | 128.6 / 128.3 | -0.8 % |
| c7_25s | 160.6 / 160.4 | 161.0 / 176.2 | 157.5 / 159.5 | -1.5 % (vs 161.0) |
| corpus seq | 1577.3 / 1583.0 | 1560.4 / 1555.6 | 1532.6 / 1528.9 | -1.7 % |
| corpus 2 threads, own engines | 1453.7 / 1451.7 | 1437.9 / 1438.8 | 1411.9 / 1413.4 | -1.8 % |
| corpus 2 threads, shared engine | 1453.5 / 1448.7 | 1433.9 / 1439.7 | 1405.1 / 1411.0 | -2.0 % |

* Accuracy: `acoustic_ref --compare`: worst audio rel L2 3.4e-6 (c0), max |dF0| 0, all 8 fixtures.
* Tests: `acoustic_side` 6/6, `conv_boundaries` 4/4, `e2e` 1/1 pass unchanged; new
  `conv_variants` 4/4.
* Resident memory +12.5 MB (+1.5 %); `set_fast(true)` 36-45 ms -> 42-49 ms (`load_time`, 3 runs
  each).

What this leaves: short utterances are now bound by small-M GEMM efficiency and the dependent
chain of ~450 small kernels, not weight bytes (R4b.3). Long utterances stay at the R4.0 roofline
minus F(6, 3)'s MAC cut on the 12 k = 3 convs. A larger Winograd tile (F(8, 3)) would cut MACs
again, to 1.25 C^2, but with points like +-4 or +-1/4 the f32 error grows several-fold per step.
That would need its own conditioning check before it is worth timing.

## Round 4c: hybrid decoder, 2026-12-10 (GPU main path + CPU side branch, one utterance)

Idea: the generator's noise branches (`noise_res[i](noise_convs[i](har))`) depend only on F0,
the noise and the style, and join the main path only at each stage's `+ x_source` add (inside
`ups_epilogue`). The CPU engine (round 4, C4) already computes them and is idle during a single
request. So the GPU runs F0/N -> harmonic source + STFT first, hands `har` to a CPU team, and
keeps going with the front end and stage 0, while the CPU computes a noise branch. Joins only at
the stage adds; no conv is split across devices.

New code:
* `cpu_vocoder/hybrid.rs` (new file; the CPU engine's internals are another agent's):
  `CpuAcoustic::noise_branch(i, har, frames, s, workers, out, scratch)` and
  `mrf_resblock(i, j, ..)` (one MRF resblock on a given stage input, for pricing only). Same
  blocks, kernels and block-order statistics merge as `CpuAcoustic::forward`, so the output does
  not depend on the team size.
* `Decoder::forward_hybrid` / `forward_hybrid_timed` + `decoder::Hybrid` (the CPU engine, team
  size, which stages run on the CPU) + `HybridTimes`. Generator pieces: `hybrid_taps` (LeakyReLU +
  the transposed conv's tap GEMM, i.e. everything before the join), `hybrid_join` (`ups_epilogue`
  with the branch + MRF with the fused LeakyReLU), `hybrid_noise_gpu`, `hybrid_post`.
* `hostarray.rs` (new): `PagePool::bind(t, c)` gives a page-aligned host buffer and an MLX
  `[1, t, c]` array that reads it in place (`mlx_array_new_data_managed_payload` ->
  `newBufferWithBytesNoCopy`; prefix view of a page-multiple `[1, t_pad, c]`). If MLX ever copies
  instead (pointer check), the code falls back to `Array::from_slice` after the CPU finishes.
* `SharedAcoustic::acoustic_host_with` / `Kokoro::synthesize_cpu_with` (an optional `&Hybrid`),
  `kokoro bench --mode latency --acoustic-hybrid on|off` (default on, uses the CPU lane's engine
  and `--acoustic-cpu-workers`), `bench_acoustic` config `hybrid` (= `fft64+hyb`, `+hyb<N>` sets
  the team size), `examples/probe_hybrid.rs`, `tests/hybrid_decoder.rs`.

Order of work in `forward_hybrid`: build F0/N -> `har`, `async_eval(har)`; build the front end
and stage 0's tap GEMM (plus any noise branch kept on the GPU), `async_eval`; `har.eval()` (the
GPU is already busy with the front end, so this sync does not idle it), spawn the side thread
(team of `workers`, the side thread is worker 0). Then build the stage-0 join, MRF and stage-1
taps, (wait for the stage-0 CPU branch only if it is on the CPU), `async_eval(ym1)`, build the
stage-1 join + MRF + post against the bound buffer, wait for the CPU branch, return the lazy
audio. Nothing that depends on a bound buffer is evaluated before its branch is done (the
`hostarray` contract); the buffers are declared outside the thread scope, so they outlive the
writer even on an error path. The side thread only reads `har`'s evaluated host data and writes
the page buffer; it never touches MLX.

### R4c.1 Branch timings (step 1)

`probe_hybrid` (`bench/out/r4c/`), medians, ms. GPU columns: from the call's start to `har`
on the host, to stage 0's join (front end + tap GEMM, no noise work), to stage 1's join with a
ready stage-0 branch and no noise work; then each GPU noise branch alone. The GPU needs stage
1's branch at "to join 1 + noise 0" when noise 0 stays on the GPU. CPU: 8 workers, GPU idle,
starting from `har`. "C4" = the round-4 engine (`probe0_c4engine.txt`, `probe1_short.txt`),
"now" = the CPU engine as the concurrent rewrite left it at 10:25 (`probe3_mid.txt`).

| case (F) | GPU whole | to har | to join 0 | to join 1 | GPU noise 0 / 1 | CPU noise 0 C4 / now | CPU noise 1 C4 / now |
|---|---|---|---|---|---|---|---|
| c0_hi (50) | 11.8 | 0.87 | 3.19 | 5.74 | 1.49 / 1.72 | 2.57 / 2.81 | 2.99 / 2.77 |
| c1_fox (186) | 30.1 | 2.22 | 4.43 | 11.52 | 3.40 / 4.23 | 7.37 / 5.76 | 8.40 / 8.85 |
| c3_question (219) | 35.2 | 2.17 | 4.71 | 12.60 | 3.43 / 5.17 | 8.09 / 5.94 | 9.88 / 10.61 |
| c4_10s (500) | 75.4 | 3.34 | 8.60 | 24.95 | 7.99 / 12.00 | 10.70 / 10.37 | 21.37 / 21.32 |
| c7_25s (1077) | 159.1 | 5.92 | 19.17 | 53.12 | 15.09 / 23.96 | - / 23.40 | - / 45.18 |

Reading: stage 0's branch on the CPU arrives too late everywhere (c1: har 1.2 + 5.8-7.4 ms of
CPU against a GPU that reaches join 0 at 4.4 ms). Stage 1's branch fits: c1 1.2 + 8.9 = ~10 ms
against ~14.9 ms, c4 3 + 21 = ~24-34 ms (measured in the hybrid run, under GPU load) against
~33 ms, c7 ~65 against ~68. So the plan is **stage-1 noise branch on the CPU, stage 0's on the
GPU** (`Hybrid::stage1`). With both on the CPU the GPU waits at both joins.

Full hybrid (same probe, 9 reps, ms; "now" engine; the CPU-side timeline is `HybridTimes`):

| case | GPU only | CPU stage 1 (kept) | CPU stage 0 | CPU both | stage-1 branch done at |
|---|---|---|---|---|---|
| c0_hi | 11.81 | **10.02** (-15 %) | 10.78 | 10.46 | 3.7 ms |
| c1_fox | 30.10 | **26.09** (-13 %) | 26.93 | 27.22 | 9.9 |
| c3_question | 35.19 | **29.85** (-15 %) | 32.20 | 32.76 | 13.0 |
| c4_10s | 75.40 | **69.64** (-8 %) | 70.47 | 75.49 | 33.6 |
| c7_25s | 159.14 | **149.12** (-6 %) | 172.3 | 171.8 | 64.5 |

With the C4 engine the kept plan gave c0 10.09, c1 25.96, c4 64.88 (-14 %). During the
rewrite the CPU engine was at one point ~45 % slower on noise branch 1 (c1 12.6, c4 31.5 ms,
`probe2_bound.txt`); then c4 tied (76.3 vs 75.3), c1 still won (26.0 vs 30.0). The win on long
utterances depends on the CPU branch finishing before the GPU's join 1; short ones have slack.
Synthetic very short inputs (first F frames of c4, 15 reps): F = 8: 7.97 -> 7.25 ms, F = 16:
8.98 -> 7.44, F = 25: 9.72 -> 8.44, F = 35: 12.52 -> 10.24. Team size (c1 / c4, hybrid): 8 workers
26.0 / 76.3, 10: 26.1 / 74.9, 12: 26.2 / 75.4 (that engine state); in the CLI latency run 6
workers 31.7-31.8 / 47.3-47.4 ms vs 8 workers 31.4-31.9 / 45.8-46.2, 4 workers 33.8-34.8 / 50.2-50.4
(no gain). Kept 8 (the CLI's `--acoustic-cpu-workers` default).

Decision rule (`Hybrid::wants`): hybrid for every length (`HYBRID_MIN_FRAMES = 1`), a pure
function of the length; whether a call is hybrid at all is a function of the mode (latency
path only, below). Never of timing.

### R4c.2 Handoff

* `Array::from_slice` of the branch (copy on the calling thread): stage 0 `[t0, 256]` 0.06 /
  0.16 / 0.61 / 1.22 ms, stage 1 `[th, 128]` 0.13 / 0.44 / 1.24 / 2.57 ms (c0 / c1 / c4 / c7).
  The first version copied after the CPU finished, then built the stage-1 graph: that copy + graph
  build (~1 ms in the CLI latency profile) sat on the critical path whenever the CPU branch was.
* Kept: bind the output buffer to its MLX array in place before the CPU starts (`hostarray`),
  build the whole stage-1 graph while the CPU works, and just return once the branch is done.
  Handoff after the CPU finishes is now a channel receive (`HybridTimes.handoff` 0.00 ms,
  `in_place = [false, true]`, asserted in the test). It removes ~1 ms only when the CPU is the
  critical path; no same-engine A/B was taken (the CPU engine changed in between).
* The only sync point is `har.eval()`, taken after the front end and stage 0 are submitted.

### R4c.3 MRF branch on the CPU: priced, not built

One MRF resblock (k = 11) per stage on the CPU (`mrf_resblock`, 8 workers, "now") against the
GPU's (ms): stage 0 c1 5.0 vs 3.1, c4 10.2 vs 7.1; stage 1 c1 8.0 vs 4.1, c4 21.6 vs 13.0, c7
46.0 vs 25.9. The CPU k = 11 would have to overlap the GPU's other two branches (stage 0 c1
k3 + k7 = 4.9, c4 13.7; stage 1 c1 7.8, c4 24.3, c7 56.0), but it needs the stage input (a GPU ->
host sync after `ups_epilogue`) and the CPU is busy with the stage-1 noise branch until ~10 ms
(c1) / ~34 ms (c4). Stage 0: the CPU is busy then, so no. Stage 1: c1 loses (8.0 + handoff
> 7.8). c4 / c7 might save a few ms (21.6 + sync + 30 MB back vs 24.3; c7 46.0 vs 56.0), on
lengths the latency path does not see. Its fused MRF average would also need an extra GPU
average pass. Not built.

### R4c.4 Accuracy and determinism (`tests/hybrid_decoder.rs`, 2 tests, pass)

* All 8 fixtures, upstream F0 / N and noise, every plan (stage 1 / both / stage 0 on the CPU):
  audio rel L2 against upstream 9.2e-6 to 1.7e-5 (the GPU path: 9.3e-6 to 1.7e-5), against the
  GPU path 1.8e-6 to 3.8e-6. Tolerance 1e-4.
* The same bytes for 1, 3, 8, 8 and 12 CPU workers (c0_hi and c1_fox, seeded noise, stage-1 and
  both-stages plans); the stage-1 branch reaches the GPU in place.
* `bench_acoustic`'s shared-engine check (2 threads, one `Hybrid`): outputs bit-identical to
  sequential.

### R4c.5 Results

`bench_acoustic --configs fft64,hybrid --reps 5 --cpu-lstm --cache-limit-mb 1024 --threads 2`
(`bench/out/r4c/bench_mid.txt`, one locked window, CPU engine "now"; the `fft64` rows are the
existing config, unchanged):

| case | fft64 | hybrid | |
|---|---|---|---|
| c0_hi (1.25 s) | 11.9 ms | 10.1 | -15 % |
| c1_fox (4.65 s) | 30.9 | 26.8 | -13 % |
| c2_alice_short (4.58 s) | 30.8 | 26.6 | -14 % |
| c3_question (5.47 s) | 36.3 | 33.5 | -8 % |
| c4_10s (12.5 s) | 72.8 | 67.3 | -8 % |
| c5_15s (17.2 s) | 100.4 | 88.0 | -12 % |
| c6_20s (22.0 s) | 128.3 | 114.0 | -11 % |
| c7_25s (26.9 s) | 157.0 | 141.7 | -10 % |
| corpus seq | 1553.8 | 1412.0 | -9 % |
| corpus 2 threads, own / shared engine | 1437.9 / 1449.4 | 1317.8 / 1312.0 | -8 / -9 % |

Audio rel L2 hybrid vs fft64 2-4e-6. (The bench corpus rows have an idle CPU; see below for
the real throughput path.) An earlier run during the slow phase of the CPU rewrite
(`bench_prelim.txt`): c0 -14 %, c1 -11 %, c2 -6 %, c3 -2 %, c4 +1 %, c7 +1 %, corpus seq tie.

Short-sentence latency (`kokoro bench --mode latency`, 30 sentences x 5, `bench/results/
session_g2/raw/latency-rust-*.json`, A B A B in one locked window), median / p95:
* GPU only (`--acoustic-hybrid off`): 34.1 / 49.6 and 34.1 / 49.7 ms;
* hybrid (default): **30.6 / 46.9 and 30.5 / 47.0 ms** (-10 % / -5.5 %).
* The first pair (C4 engine, copying handoff): 33.3 / 49.3, 33.9 / 49.8 -> 31.6 / 46.1, 31.9 /
  46.5. Per sentence -0.5 to -5.5 ms; only the shortest sentence got +0.3.
* `KOKORO_HYBRID_PROFILE=1` prints each call's timeline. In the CLI the stage-1 branch is
  done at 7-15 ms for F = 88-244.
Round baseline 41.5 / 58.1, start of this round 34.0 / 49.5 (here 34.1 / 49.6), goal 20.8 / 29.1:
**not reached**.

Throughput path (`kokoro synth` Alice ch1-3, whole command, s, `bench/out/r4c/throughput_cli.txt`;
a temporary env hook put the hybrid on the GPU lane, since removed): CPU lane (default) 11.62 /
10.92; lane + hybrid 12.33 / 12.72 (**loses**, +10-16 %: the side team competes with the lane's
team and the text workers); hybrid with the lane idle (`--acoustic-cpu-ratio 1000`) 11.03 /
11.26; GPU only 11.98 / 11.91. The hybrid beats GPU only by ~6 % but does not beat the lane, and
combining them loses, so **the throughput path stays as it was** (hybrid off; only `bench
--mode latency` uses it).

Not done / failed:
* Both noise branches on the CPU: the GPU waits at join 0 (and again at join 1); slower than
  stage 1 alone at every length.
* Hybrid together with the CPU lane in the throughput path: loses (above).
* MRF branches on the CPU: priced only (R4c.3).
* The side team is spawned per call (1 + 7 threads, scoped); a pooled team might save ~0.1 ms.
* The CPU engine changed under this round (SME rewrite by another agent); the numbers above
  are from its state at 10:25. The long-utterance win depends on its noise-branch speed.

## Round 4c: CPU engine on SME, 2026-12-10

Goal: make the CPU acoustic lane about 2x faster, so that the whole command reaches ~6.1 s
(round baseline 12.15 s). **Not reached.** The whole command went from 10.90 s (round-4
hetero) to **10.0 s**. Standalone, the CPU engine is 1.13-1.20x faster. The SME conv pipeline
built for this round is correct and faster on short inputs standalone. It is slower inside the
real workload, so it is **opt-in** (`KOKORO_CPU_SME_CONV=1`), and the default generator convs
stay on Accelerate.

Measurement rules: every timing ran under `bench/excl.sh heavy ...`, and
`bench_cpu_acoustic` used 8 workers unless noted. Raw files are in `bench/out/c4c/`, and the
whole-command runs are in `bench/results/session_g2/raw/cold-rust-cpu2-*`.

### C4c.1 Profile of the starting engine (c4_10s, 8 workers, 160 ms)

| phase | ms |
|---|---|
| front end | 18 |
| source + STFT | 4 |
| noise branch 0 | 10 |
| ups 0 | 3 |
| mrf 0 | 27 |
| noise branch 1 | 21 |
| ups 1 | 3 |
| mrf 1 | 54 |
| conv_post | 2 |

These add up to about 142 ms. The other ~19 ms turned out to be host-side work outside the
marks: the MLX draw of the source noise took 11 ms (C4c.6) and F0/N took 5.5 ms.

Single worker, the base engine took 596 ms. Every GEMM in it (the transforms too) is an
Accelerate `sgemm`, so it already ran on the SME/AMX units.

### C4c.2 The SME conv path (`conv.rs` `Alg::Sme`, `xform.rs`, `sme::kernel_planes`, `pipe.rs`)

* NEON transforms, 4 channels per vector:
  * k = 3 uses Winograd F(6, 3). `KOKORO_CPU_K3=wino4` switches to F(4, 3).
  * k = 7 / 11 use a 32-point real DFT (FFT16 + split) with Gauss's 3M product: 47 planes
    instead of 62.
  * The mixing scale is folded into the weights.
* `sme::kernel_planes` (added): per plane, the 16x64 FMOPA kernel over pre-packed weight
  panels. Bit-exact against an FMA chain (test).
  * Rate at the vocoder shapes (`probe_c4c mix`): C = 128, M = 64 runs at 1.82 TFLOP/s on one
    thread and 3.89 TFLOP/s with 8 threads (both P clusters). C = 256 runs at 1.64 and 3.38.
* SME inverse: for the DFT path, the inverse transform is a GEMM with the 47 planes. That cut
  inverse + epilogue from 192 to 127 ms (single worker, all convs).
* NEON transform costs per tile x 4 channels (`probe_c4c xform`):

  | transform | forward (ns) | inverse (ns) |
  |---|---|---|
  | Fft32 | 39.9 | 36.3 |
  | Wino6 | 6.9 | 4.8 |
  | Wino4 | 4.5 | 4.7 |

* Accuracy: 1.0-1.9e-5 rel L2 against upstream on all 8 fixtures, and
  `sme_path_matches_direct_f64` passes (k 3 / 7 / 11, d 1 / 3 / 5, every epilogue, workers
  1 / 3 / 5).

History on c4_10s:

| version | c4_10s (ms) |
|---|---|
| v1, one block per worker (F, S, E in turn) | 218 |
| v1 after layout fixes (plane stride padding, full-line stores; forward pass 334 -> 126 ms single) | ~170 |
| SME inverse | 165.6 |
| pipeline v1 | 178 |
| pipeline tuned | 158-162 |

* Pipeline v1: F / S / E tasks, one SME token per cluster, a ring of K = nw + 3 slots, and
  generation-tagged states. The trace showed that F tasks on E cores run ~3x slower and S tasks
  on the E cluster's SME ~5x slower.
* Pipeline tuning:
  * E-cluster S tasks are allowed only after a 2 ms idle spell. That is a progress guard, and
    afterwards 0 S tasks ran on E.
  * Block size (`KOKORO_CPU_SME_TILES` 32 / 64) and slots (`KOKORO_CPU_PIPE_SLOTS` 6 / 8 /
    11 / 16): 158-173 ms, no gain. 64 tiles and nw + 3 slots stay.
  * E-cluster workers skip the pass tail (`KOKORO_CPU_PIPE_TAIL_E` 0 / 1 / 2 / 4 / off):
    159.9-165 ms, noise.
  * User-interactive QoS for the team: 161.6 vs 163.4 ms. In the CLI: 11.08-11.38 vs
    11.14-11.36 s. No effect, so it is now opt-in (`KOKORO_CPU_AC_QOS=1`).
  * Cluster-affine claiming (S and E prefer blocks whose last stage ran on the same cluster):
    S time under GPU load fell from 327-338 to 305-313 ms summed, but the total did not move
    (222.8 vs 225.8 ms). It is kept (`KOKORO_CPU_PIPE_AFFINE=0` turns it off).
* Single worker after the tuning: the forward pass with prologue took 243 ms, S 120 and E 118.
  With 8 workers the summed task time was F 400, S 152, E 152, and the passes ran at 81 %
  utilisation (fill / drain: each conv is one pass behind an InstanceNorm barrier). E-core
  placement by macOS also costs: ~18 % of F tasks landed on E cores even on a quiet machine.
* What stopped it, measured with the GPU decoding at the same time
  (`bench_cpu_acoustic --gpu-load`, c4_10s):

  | engine | alone (ms) | with the GPU busy (ms) |
  |---|---|---|
  | SME pipeline | 133 | 213-216 |
  | Accelerate convs, same tree | 135 | 165-183 |

  * Under GPU load the S tasks take 2.2x longer (152 -> 330 ms summed). L2-resident SME
    kernels do not slow down: `probe_c4c mixg` gives C = 128 at 3.64 vs 3.89 TFLOP/s. So the
    pipeline's hand-offs through memory (each block's 47 planes go NEON -> SME -> NEON) are
    what the GPU's memory traffic hurts. Per-worker Accelerate blocks keep their data local.
  * Whole command, ratio 4, interleaved: SME pipeline 10.98 / 11.70 / 11.18 / 11.28 s;
    Accelerate convs 10.30 / 9.97 / 10.78 / 10.83 s.
  * Verdict: **opt-in** (`KOKORO_CPU_SME_CONV=1`).
  * Standalone it still wins on short inputs: c0_hi 22.6 vs 27.8 ms, c1_fox 54.6 vs 67.2 ms,
    c4_10s 133 vs 135 ms.
* Not tried: weight-stationary multi-block S tasks for C = 256 (they are compute-bound
  standalone, 116-122 us per task) and running the three MRF branches concurrently to fill
  the 19 % of pass bubbles. Neither addresses the GPU-load problem.

### C4c.3 Front end + F0/N blocks on the SME kernel (`blocks.rs` `forward_sme`) -- KEPT

* Weights are packed at load (`PackedB`, conv1 `[3 cin][cout]` + b1, conv2, shortcut), and the
  row-major copies are dropped, so there is no duplicate.
* Each conv packs its overlapping-row im2col A once over the team (3 `pack_block` calls per 16
  rows). GEMM items are 64 rows x one 64-column panel, using `sme::gemm_cols` into a shared
  output. AdaIN and the combine read the output. This adds 4 barriers per block.
* Before, the blocks used Accelerate `sgemm` on 32- or 64-column blocks.
* c4_10s: front end 18.0 -> 11.1 ms, F0/N 5.5 -> 3.6 ms. `KOKORO_CPU_SME_BLK=0` turns it off.

### C4c.4 Snake prologue: `sin^2` by period-pi reduction -- KEPT

`v = x sc + b0` with the affine folded into one FMA. `sin^2(al v) = r^2 P(r^2)` with
`r = y - round(y / pi) pi` (3-part Cody-Waite) and P a degree-5 fit. The maximum absolute
error is 2.1e-7, and the test `sin2_4_matches_f64` checks it to 4e-7. That is ~12 NEON ops
instead of ~22. The pipelined path's summed F time went from 400 to 300 ms, and c4_10s from 140
to 133.6 ms. The Accelerate path uses the same prologue.

### C4c.5 Gauss 3M in the Accelerate FFT path -- REJECTED

I folded the three products into 47 GEMM planes, with the (Re + Im) rows in the forward matrix
and the K1 / K2 / K3 combination in the inverse matrix. c4_10s took 134.3 ms against 134.8 ms
for the old 4-GEMM code: the mix saves 24 %, but the forward and inverse GEMMs grow by 47 %. The
same layout with 4M planes took 156 ms. Reverted.

### C4c.6 Source noise on a helper thread -- KEPT

`noise_host` (the MLX CPU-stream draw, ~11 ms for 10 s of audio) now runs on a scoped thread
from the start of `acoustic_host` / `forward`. Worker 0 joins it when the source stage starts.
The draw overlaps F0/N and the front end, which are SME-bound, and the bits are unchanged.
c4_10s went from 150 to 140.6 ms.

### C4c.7 Final standalone (`bench/out/c4c/final_ab.txt`, A B A B, 7 reps, ms)

| case | base, 8 workers | final, 8 workers | base, 6 workers | final, 6 workers |
|---|---|---|---|---|
| c0_hi (1.25 s) | 30.0 / 29.6 | 26.5 / 26.2 (-11 %) | 33.2 / 33.3 | 28.3 / 28.2 (-15 %) |
| c1_fox (4.65 s) | 76.7 / 76.9 | 65.9 / 66.1 (-14 %) | 86.7 / 86.6 | 72.9 / 73.5 (-15 %) |
| c4_10s (12.5 s) | 160.9 / 160.0 | 133.3 / 132.9 (-17 %) | 190.5 / 190.7 | 156.2 / 157.5 (-18 %) |

The GPU decoder runs c4_10s in 71 ms alone, and in 74.5-81 ms with the CPU engine running.

### C4c.8 Scheduler re-tune and core sharing (Alice ch1-3, whole command, `real` s)

| config | runs |
|---|---|
| GPU only | 11.99, 11.91, 11.85 (also 12.48 / 11.73 / 12.00, 12.09 / 11.95) |
| 8 workers, ratio 3 | 10.76, 10.42 |
| 8 workers, ratio 3.5 | 10.29, 10.66, 10.34, 10.24 |
| 8 workers, ratio 4 | 10.84, 10.75, 10.39, 10.34 |
| 4 workers, ratio 3.5 | 11.28, 11.13 |
| 6 workers, ratio 3 | 10.71, 10.74 |
| **6 workers, ratio 3.5 (new default)** | 9.99, 9.97, 10.10, 10.12; final 10.44, 9.99, 10.01 |
| 6 workers, ratio 4 | 10.17, 10.24 |
| 10 workers, ratio 3.5 | 10.09, 10.29 |

Delivered rates come from the new `pipeline.cpu_acoustic_samples` stat. The reference is
GPU-only acoustic time from first text to acoustic done (162.6 audio-s/s).

| config | CPU-lane audio | g | c |
|---|---|---|---|
| final default (6 workers, ratio 3.5) | 22.1 % | 0.93 | 0.27 |
| 8 workers, ratio 4, SME pipeline | 20.1 % | 0.84-0.86 | 0.22 |
| 8 workers, ratio 3, SME pipeline | 25 % | 0.72 | 0.24 |

For the final default, g + c = 1.20, and the model 0.35 + 11.8 / 1.20 predicts 10.2 s against
10.0 s measured.

How the lanes share the machine (measured, not assumed):
* The CPU lane runs ~2.5x slower inside the command than standalone. With the 6-worker
  default, 374-410 s of audio takes ~10 s of lane time, where the standalone rate would need
  ~4.5 s.
* The text side's elapsed work goes from 3.1 s (GPU only) to 7.7 s with the lane on. It still
  stays ahead (`text_blocked_s` > 0), except at ratio 3, where the GPU lane starves for 0.7 s.
* The GPU lane loses 7-16 % (g 0.84-0.94) when the CPU lane runs.
* More lane workers buy no lane speed (c 0.27 with 6, 8 or 10 workers) and cost the GPU lane
  (g 0.93 with 6 workers, 0.87-0.91 with 8). 6 workers is the new default.
* Text team size (`KOKORO_TEXT_TEAM=4`, 11.39 / 11.08 s) and `--text-qos user-interactive`
  (12.76 / 11.19 s) made no difference (SME-pipeline build).

Process CPU, user s per run: GPU only 23; lane, final default 72.6; round-4 hetero 74-82.

Memory, `/usr/bin/time -l`:

| run | max RSS | peak footprint |
|---|---|---|
| final hetero | 1.89 GB | 5.13 GB |
| round-4 hetero | 1.75 GB | 5.02 GB |
| GPU only | 0.95 GB | 4.26 GB |

The extra ~110-140 MB was not attributed. Candidates are the SME block buffers (~40 MB at
the longest chunk) and run-to-run variance.

### C4c.9 Checks

* Accuracy (`tests/cpu_vocoder.rs`), audio rel L2 against upstream over the 8 fixtures:
  * default: 0.99-1.86e-5;
  * `KOKORO_NO_SME=1` (Accelerate blocks too): 1.00-1.88e-5;
  * `KOKORO_CPU_SME_CONV=1`: 0.99-1.85e-5.
  * F0/N against upstream: <= 3.5e-7.
* Determinism:
  * `cpu_acoustic_is_deterministic` passes in all three configurations.
  * Pipeline results do not depend on the worker or timing (per-block geometry, block-order
    statistics merge), and the same holds for the SME blocks (fixed FMA chain per element).
  * `cli_matches_upstream_chunks_and_durations` passes.
  * Lane assignment is unchanged (`lanes_for`, a pure function of tokens and ratio).
* `heavy cargo test --release --workspace -- --test-threads=1`: all pass.

### C4c.10 What failed / not verified

* The 2x goal: c went from 0.27 to 0.27. The standalone gain (-11 to -18 %) mostly turns into
  a smaller GPU-lane loss (g 0.88 -> 0.93) and fewer lane threads, not into more lane
  throughput. Inside the command, the lane is limited by sharing memory bandwidth and cores
  with the GPU lane and the text side, not by its own compute.
* The SME conv pipeline, which was this round's main build (ideas 1-3), lost to Accelerate in
  the real workload and is opt-in. Concurrent MRF branches (idea 4) were not built. Fft64
  tiles were not tried.
* The cause of the SME path's slowdown under GPU load is inferred (S tasks 2.2x slower while
  L2-resident kernels are not), not measured with counters.
* The extra memory was not attributed. Latency mode and the hybrid path were not re-measured;
  the other agent's hybrid uses this engine's resblocks, so it picks up C4c.4.

## Round 5 (GPU), 2026-12-10: newer MLX, and a fused transform + mixing kernel (bounded)

Protocol as round 4b: `bench_acoustic --configs fft64 --reps 5 --cpu-lstm --cache-limit-mb 1024
--threads 2`, every timing under `bench/excl.sh` + `heavy`. Raw outputs and scripts:
`bench/out/r5_gpu/`. New probe: `examples/probe_r5.rs` (default: the fused-kernel stub; `--diag`,
`--conv1d`, `--affine`). Both experiments ran in a copy of the tree with its own target
directories, so the main tree's build was never touched. **Result: both rejected; no library
change, the pins stay at mlx-rs 0.34.0 / mlx-sys 0.7.0 / MLX 0.32.2.**

### R5.1 MLX 0.32.5 (newest release) -- REJECTED (no gain, outputs bit-identical)

What exists: crates.io's newest are mlx-sys 0.7.0 / mlx-rs 0.34.0 (MLX 0.32.2, the current pins).
mlx-c v0.8.0 pins MLX 0.32.4; MLX's newest tag is v0.32.5 (2026-11-25). The "thin N GEMM
kernels" and "thin M GEMM dispatch" are in 0.32.4 (#4640, #4654), `gemv_wide` (fp16/bf16 only,
irrelevant to f32) in 0.32.1 (already in our 0.32.2), the implicit-GEMM conv loader change is
for `C_per_group = 8` / depthwise (#4617, 0.32.4), and 0.32.5 adds gemv_t tuning, an addmm
precision fix and several threading / allocator fixes.

How it was built: mlx-sys 0.7.0 copied from the registry, mlx-c's `FetchContent` `GIT_TAG`
v0.32.2 -> v0.32.5, and two call sites in mlx-c's C++ adapted to signatures that changed
(`gather_qmm` gained `global_scale` in 0.32.4: pass `std::nullopt`; `fast::scaled_dot_product_attention`
gained `window_size` in 0.32.5: pass `-1`, its default). No header changed, so the bindings and
mlx-rs 0.34.0 are unchanged. Wired in with `cargo --config 'patch.crates-io.mlx-sys.path=...'`
(the version stays 0.7.0, so the `=` pins still resolve). Patch:
`bench/out/r5_gpu/mlx-sys-0.7.0_mlx-0.32.5.patch`. Old and new binaries were built from the same
source copy.

* Accuracy: `acoustic_ref` new vs old: audio rel L2 **0** and max |dF0| 0 on all 8 fixtures
  (bit-identical); vs `bench/out/r4/ref_default.safetensors` identical to the old build (worst
  3.4e-6). Tests on 0.32.5: `acoustic_side` 6/6, `conv_boundaries` 4/4, `conv_variants` 4/4,
  `e2e` 1/1, `hybrid_decoder` 2/2 pass.
* A/B, 5 locked windows (old new / new old / old new / new old / old new; load 3.4-6):

  | case | MLX 0.32.2 (5 runs) | MLX 0.32.5 (5 runs) | median old | median new | |
  |---|---|---|---|---|---|
  | c0_hi | 12.1 / 12.2 / 12.2 / 12.3 / 12.2 | 12.0 / 12.3 / 12.2 / 12.2 / 12.2 | 12.2 | 12.2 | 0 % |
  | c1_fox | 31.3 / 31.3 / 31.4 / 31.7 / 31.6 | 31.5 / 32.5 / 31.2 / 31.3 / 31.7 | 31.4 | 31.5 | +0.3 % |
  | c4_10s | 73.7 / 75.7 / 73.9 / 73.9 / 73.9 | 75.1 / 77.2 / 73.8 / 73.6 / 72.7 | 73.9 | 73.8 | -0.1 % |
  | c7_25s | 160.0 / 163.1 / 161.0 / 160.7 / 159.5 | 166.3 / 165.0 / 161.9 / 159.3 / 159.1 | 160.7 | 161.9 | +0.7 % |
  | corpus seq (ms) | 1552.8 / 1573.3 / 1580.3 / 1552.7 / 1554.5 | 1615.9 / 1591.8 / 1610.6 / 1558.0 / 1547.4 | 1554.5 | 1591.8 | +2.4 % |
  | corpus 2 threads, own engines | 1447.6 / 1500.7 / 1474.4 / 1437.3 / 1426.3 | 1621.0 / 1493.0 / 1469.0 / 1438.7 / 1420.1 | 1447.6 | 1469.0 | +1.5 % |
  | corpus 2 threads, shared engine | 1478.1 / 1492.7 / 1473.3 / 1436.6 / 1423.6 | 1514.4 / 1530.5 / 1443.1 / 1441.4 / 1423.5 | 1473.3 | 1443.1 | -2.0 % |

  (c2, c3, c5, c6 likewise within +-0.7 %.) A tie: the last two windows, the quietest, agree
  within 1 % on every row. The new GEMM dispatch does not touch our shapes (bit-identical outputs
  are consistent with the same Steel kernels being chosen: M = tiles is never "thin" except for
  the shortest signals, which round 4b already moved to the short-tile kernels, and N = 2C is
  256 / 512).
* Native conv1d vs our FFT conv on 0.32.5 (`probe_r5 --conv1d`, single dispatch, ms; old build
  in the same window, `conv1d_vs_fft.txt`): MLX conv1d did not change (0.32.2 -> 0.32.5: stage 1
  k = 11 T = 60001 4.56 -> 4.68, k = 7 3.43 -> 3.46; stage 0 k = 7 T = 10000 2.60 -> 2.58; c1
  shapes 0.90-1.84 -> 0.96-1.88). It stays 1.5-2.9x slower than the FFT conv *without* its
  prologue, and slower than the complete fused FFT conv (AdaIN + Snake + residual + statistics
  included) at every real stage-0 / stage-1 shape (e.g. stage 1 k = 11 at c4: conv1d 4.68 vs
  fused FFT 1.85; stage 0 k = 7 at c1: 1.01 vs 0.79 (0.66 old build)). The loader change is for
  8-channel groups, not C = 128 / 256.
* Not adopted (gain < 3 %, so the main tree's pins and `docs/THREADING.md` were left alone).
  If it is ever adopted, the audit would need redoing: mlx-c would have to be a patched v0.7.0
  or v0.8.0 (crates.io has no mlx-sys for MLX > 0.32.2), and 0.32.3-0.32.5 change code the audit
  cites: sibling-cycle breaking on array release (#4453), stream-context and thread-local stream
  lifetime (#4462, #4576), Metal fence deadlocks (#4552, #4689), eval committing GPU streams
  before waiting (#4556), command-queue retention when a worker thread initialises MLX (#4936),
  the allocator-stats race (#4885) and per-thread default random keys (#4857).

### R5.2 Fused transform + mixing kernel: bounded falsification -- REJECTED (stub 6-10x slower)

The idea (review 3.4 / R3, "multi-week bet"): the mixing GEMM builds each tile's spectrum in its
prologue from the time-domain input, so the spectrum's write and read (~67 of ~243 MB per stage-1
conv) disappear. Before writing any transform, I built the kernel with the intended fused
footprint and a stubbed transform (`probe_r5`, `FUSED_SRC`):
* one threadgroup = 8 SIMD-groups = (BM tiles, G = 8 frequency slots, BN output columns);
* per 8-channel K chunk, all 256 threads load the n input samples of one (tile, channel) each
  (the real transform needs all n), the stub does one add per sample (no twiddles), and writes
  slot-major A tiles to 16 KB of threadgroup memory;
* SIMD-group s then multiplies slot s's A fragments with that slot's weight fragments loaded
  straight from device memory (8x8 `simdgroup_matrix`), accumulators in registers;
* output: the product spectrum in the current layout, finished by the existing inverse kernel.
A `zin` mode of the same kernel reads the materialised spectrum instead (pure custom-GEMM
efficiency; rel. 2.7e-7 vs MLX's matmul, so the indexing is right).

Stage 1, k = 11, C = 128, T = 60001, dependent chain of 6 complete convs (prologue affine,
residual, statistics), ms per conv (`fused_stub_v2.txt`):

| | n = 128 (default) | n = 64 |
|---|---|---|
| current: fwd + Steel GEMM + inv | **1.687** | 1.846 |
| fused stub + inv, BM 32 BN 64 | 18.11 (+974 %) | 13.74 (+644 %) |
| fused stub + inv, BM 32 BN 32 | 19.44 | 12.75 (+590 %) |
| fused stub + inv, BM 64 BN 32 | 18.59 | 16.30 |

The kernel alone (`--diag`, n = 128, single dispatch; Steel's GEMM 1.09 ms = 3.9 TF in that run):

| BM, BN | 32, 64 | 32, 32 | 32, 16 | 32, 8 | 64, 16 | 64, 8 |
|---|---|---|---|---|---|---|
| zin (custom GEMM on the spectrum) | 11.8 | 10.0 | 1.98 | 3.03 | 2.80 | 3.47 |
| stub (fused footprint) | 19.3 | 19.5 | 25.6 | 55.6 | 15.4 | 38.3 |

Why it cannot work in this form:
* With >= 16 accumulator fragments per SIMD-group the registers spill (zin 0.4 TF); the
  spill-free tiles (<= 8 fragments, BN <= 16) reach ~2 TF, about half of Steel.
* Small BN multiplies the input re-reads: every (slot group, column block) threadgroup must
  rebuild its slots' spectra from x, so x is read (n/2 / G) x (2C / BN) times: 8 x 16 = 128 times
  at BN = 16, ~4 GB per conv, which is the ~25 ms above (~160 GB/s of producer loads). Sharing
  one transform across column blocks needs the spectra of BM tiles x 8 slots x 2C (64K floats)
  resident: 8x the threadgroup memory.
* The 10 % gate needs the fused kernel to finish in <= 0.92 ms, i.e. a custom GEMM at Steel's
  speed or better *plus* the transform. The best custom GEMMs here (R4.4, and this one's 2 TF)
  reach 50-80 % of Steel. The stub is 6-10x slower than the current complete conv, far from the
  10 % gate, so the real transform was not built.

### R5.3 Fusing transform-out of conv i with transform-in of conv i + 1 -- NOT BUILT (illegal / bounded)

What can legally fuse:
* conv1 -> conv2 inside a resblock branch: conv2's prologue is AdaIN2 + Snake of conv1's output,
  and AdaIN needs the whole utterance's per-channel mean and variance before the (nonlinear)
  Snake. An inverse-transform threadgroup only knows its own tiles, so it cannot apply the next
  prologue without a grid-wide barrier. Metal gives no co-residency guarantee for a persistent
  kernel's device-wide barrier, so that is not safe. The same holds after conv2 (the residual sum
  feeds the next pair's AdaIN1) and at the MRF average (the stage's LeakyReLU is already fused).
* Legal leftovers are small: (a) folding the tiny `affine` dispatch (statistics merge -> AdaIN
  rows) into the forward kernel (each threadgroup re-merges all S tile partials of its 32
  channels: cheap for short signals, 0.4-1.9 GB of redundant L2 reads per conv at T = 60001);
  (b) one forward kernel for the three MRF resblocks' first convs, which share the same input
  and statistics (saves 2 reads of the stage input, ~61 MB per stage-1 MRF, ~0.3 ms on c4).
* Bound for (a), `probe_r5 --affine` (`affine_cost.txt`): a chain of 6 convs with the affine
  dispatch between convs against the same chain with a fixed affine, three runs: C = 256,
  T = 1000: +0.012 / +0.039 / +0.108 ms per conv; C = 128, T = 6001: +0.013 / +0.017 / -0.050;
  T = 10000: -0.003 / +0.025 / +0.029; T = 60001: +0.034 / +0.052 / +0.096 (noisy). At ~0.015 ms
  x 48 convs that is <= ~0.7 ms per utterance on the shortest fixture (c0 12.2 ms, <= 6 %, and
  less in the real graph, where the style projections and the other branches fill those gaps)
  and ~1 % of the corpus. Below the 10 % gate, so not built.

### R5.4 State

No library change. Default audio is unchanged (bit-identical by construction); the main tree's
pins, `Cargo.lock` and `docs/THREADING.md` are untouched. Added: `examples/probe_r5.rs`. Not
verified: the whole CLI command on MLX 0.32.5 (bench_acoustic only), and MLX 0.32.4 on its own
(0.32.5 includes its GEMM changes).

## Round 5: CPU lane, 2026-12-10: why the lane slows down in the command, restructure, int8

Starting point: the whole command took 10.1 s with the CPU lane and 11.85 s GPU-only. The lane
used 6 workers with Accelerate `sgemm` and delivered c = 0.27 at g = 0.93. Inside the command
it runs ~2.5x slower than standalone. Two experiments:
1. Diagnose the slowdown, restructure the generator convs around the SME units, and re-tune the
   lane defaults.
2. An opt-in int8 lane.

Results:
* **Diagnosis:** the main cause is SME queueing with the text side. GPU-induced memory stalls
  come second. Preemption and E-core spill are minor.
* **Restructure:** none of the SME-restructured variants beat Accelerate inside the command, so
  they stay opt-in.
* **New defaults:** 8 workers, ratio 3.75. In interleaved runs the median whole command went
  from 10.59 s to 10.17 s (-4 %).
* **int8:** the kernel is 2.1x the f32 rate, but the quality misses the bar: mel median 0.40 dB
  (int16 x int8: 0.20 dB) against 0.05 dB allowed. It stays opt-in and is not recommended.

Rules: every timing ran under `bench/excl.sh heavy ...`, behind `bench/out/c5/quiet.sh`, which
waits until no other heavy job runs and the 1-min load is < 4-5. Raw files and scripts are in
`bench/out/c5/`, CLI runs in `bench/out/c5/cli/`, and the protocol runs in
`bench/results/session_g5/raw/cold-rust-cpu3*`.

### C5.1 Instruments (no root needed)

* `cpu_vocoder/diag.rs` (`KOKORO_CPU_DIAG=1`; off by default, one `OnceLock` load per item)
  reads libsystem_kernel's `thread_selfcounts(THSC_TIME_CPI_PER_PERF_LEVEL)` through `dlsym`. It
  gives instructions, cycles and user+system time per thread, split into P and E levels.
  Categories:
  * Accelerate conv: `conv.pre` (prologue + tile gather, NEON), `conv.gemm` (the block's
    `sgemm`s, SME through Accelerate), `conv.post` (epilogue + statistics).
  * SME path: `sme.F/S/E`.
  * Also `blk` (whole resblocks), `barrier`, and `team` (the team body).
* The lane prints the diag table to stderr at the end of `kokoro synth`. `bench_cpu_acoustic`
  prints it per case after the warm-up rep.
* Derived columns:
  * IPC and GHz per level;
  * on-CPU = CPU time / wall;
  * E share = E time / CPU time.
* Configurable PMU events, such as cache misses, need `kpc` (root). `sudo -n` asks for a
  password, so there are no miss counts. Memory stalls are inferred from "same instructions,
  same GHz, more cycles".
* `bench_cpu_acoustic --text-load` (new) runs the CPU text side (`forward_batch` +
  `with_f0n_lstm`, 8 x 150 tokens) in a loop beside the lane. `--gpu-load` already existed: it
  runs a GPU decode loop.
* `pipeline.gpu_acoustic_done_s` (new stat) records when the last GPU acoustic worker finished.
  g now uses the GPU lane's own span (`bench/out/c5/rates.py`).

### C5.2 Diagnosis (c4_10s, 6 workers, Accelerate default; `diag_*_q.txt`)

Lane wall time, ms (c1_fox in brackets):

| condition | standalone | + GPU decode loop | + text side loop | + both |
|---|---|---|---|---|
| wall | 158.7 (74.4) | 188.5 (88.4) | 230.7 (126.5) | 276.6 (155.9) |

IPC on P cores per category, with the whole `kokoro synth` command (diag run, 10.77 s) last:

| category | standalone | + GPU | + text | + both | in command |
|---|---|---|---|---|---|
| conv.pre (NEON) | 5.48 | 5.08 | 5.39 | 4.90 | 4.88 |
| conv.gemm (SME) | 1.69 | 1.48 | **1.07** | 0.92 | **1.11** |
| conv.post (NEON) | 2.59 | **2.03** | 2.59 | 1.97 | **1.98** |
| blk | 1.11 | 0.89 | 0.98 | 0.77 | 0.79 |

Across conditions:
* GHz stays the same everywhere: P 3.6-3.7, E 2.5. No clock drop.
* Instructions per category are the same (gemm 8.0-8.2 G P instructions).
* Items are on-CPU 0.95-1.00 of their wall time.
* E share is 0.23 standalone and 0.26 in the command.
* Barrier time grows from 5 % to 12 % of team wall.

Reading:
* **The text side causes SME queueing.** With the text loop beside the lane, only `conv.gemm`
  slows down: 1.52x the cycles for the same instructions. The NEON parts keep their IPC. The
  text side uses SME heavily (ALBERT GEMMs, LSTM GEMVs), and each P cluster has one SME unit
  (C5.6). Inside the command `conv.gemm` IPC is 1.11, which is the text-load signature.
* **The GPU causes memory stalls.** The GPU decode loop lowers IPC on every part that streams
  memory: post -22 %, pre -7 %, gemm -12 %, blk -20 %. Instructions and clock stay the same. In
  the command, pre and post show exactly this signature.
* **Preemption and E-core spill are minor.** On-CPU is about 1, and E share rises only 0.23 ->
  0.26. But ~23 % of the lane's cycles land on E cores even standalone, at 5x lower IPC in
  `conv.gemm` (0.46 vs 1.69). Barrier waits grow under load (0.23 -> 0.08-0.12 on-CPU).
* In-command totals: `conv.gemm` 26.8 s, `conv.pre` + `conv.post` 12.5 s, `blk` 5.6 s, and
  barrier 6.5 s of 55 s summed team wall.

### C5.3 Restructure around the SME units -- REJECTED (all variants opt-in)

The hypotheses were tested as knobs on the existing SME path (`Alg::Sme`: NEON transforms,
`sme::kernel_planes` with all four ZA tiles, streaming mode for a whole block) and on the
Accelerate path. c4_10s lane ms, 6 workers (c1_fox in brackets):

| variant | standalone | + GPU | + text | + both |
|---|---|---|---|---|
| Accelerate (default) | 158.7 (74.4) | 188.5 (88.4) | 230.7 (126.5) | 276.6 (155.9) |
| SME pipeline (`KOKORO_CPU_SME_CONV=1`, 1 SME token per cluster, F/E as NEON tasks) | 155.9 (63.1) | 236.0 (83.6) | 233.3 (93.0) | 397.7 (138.8) |
| same, 32-tile blocks, 3 in-flight per cluster, strict ownership (`smeB`) | 265.5 (95.2) | 324.9 (107.3) | 282.3 (123.8) | 364.5 (163.5) |
| SME block-by-block, no limit (`KOKORO_CPU_PIPE=0`) | 162.0 (65.6) | 214.4 (85.1) | 225.9 (106.9) | - |
| same, <= 2 SME threads per cluster (`KOKORO_CPU_SME_TOKENS_LOCAL=2`) | 162.2 (65.9) | 206.0 (83.7) | 236.4 (104.4) | - |
| same, 1 SME thread per cluster | 154.3 (64.6) | 203.8 (82.6) | 255.2 (116.7) | - |

* The SME path needs ~38 % of Accelerate's SME cycles: 2.55 G S-task cycles against 6.7 G
  `conv.gemm` cycles. That is why it wins standalone.
* Under GPU load, the S tasks lose more than Accelerate does: IPC 1.58 -> 0.82, so the cycles
  nearly double. Smaller blocks (`smeB`, 32 tiles) reduce this drop (1.63 -> 1.13), which
  partly supports the working-set (< 8 MB) hypothesis. But the pipeline then starves: too few
  tasks per thread.
* In local mode 30 % of S runs on E cores.
* The "both" run of the SME pipeline had GHz_P ~3.1 (all other runs 3.6-3.7). Treat its 397.7
  as suspect.

Whole command, interleaved (`ab1.txt`, `ab2.txt`), `real` s / acoustic done s:

| config | runs |
|---|---|
| default (6 w, 3.5) | 10.64, 10.59 / 9.85, 10.18 |
| SME pipeline | 11.97, 11.84 / 11.61, 11.49 (g 0.78, c 0.22) |
| SME block-by-block, 2 tokens per cluster | 10.73, 10.59 / 10.32, 10.19 |
| `KOKORO_CPU_LANE_LEASE=4` (lane takes 4 of the text side's 8 P-core budget) | 13.18, 10.27. Run 1 starved the GPU lane for 2.7 s. |
| Accelerate, `KOKORO_CPU_GEMM_TOKENS=1` (one worker per cluster inside the `sgemm` section) | 11.79, 11.56 |
| Accelerate, `KOKORO_CPU_GEMM_TOKENS=2` | 10.35, 10.35, 10.68, 10.45, 10.52 (median 10.45 against 10.59 for the default; within noise) |

All of these stay opt-in, default off. They are scheduling only: the arithmetic of a block does
not depend on which thread runs it. The GEMM token, the lease and the local SME token wait by
spinning with a yield.

The "text + GPU + lane <= 8 P cores" sizing rule was also tested. It does not hold: 5 lane
workers (10.68, 10.73) lost to 6, and 8 won (C5.5).

### C5.4 Why the restructure cannot win here

* The lane cannot reserve the SME units away from the text side. The text side has its own SME
  demand at user-interactive QoS. Limiting the lane's own SME threads (tokens 1 or 2) only
  leaves the unit idle, or hands it to the text side, while lane workers spin.
* The pipelined SME path keeps the units busier, but its S tasks are more sensitive to GPU
  memory traffic than Accelerate's GEMMs, and the NEON F/E work moves to more threads that then
  compete with the text side's helpers.
* What still helps is more lane threads. The extra workers fill SME and NEON slots whenever the
  text side leaves them, and the GPU lane loses little (g 0.93-0.94 either way).

### C5.5 Re-tuned defaults: 8 workers, ratio 3.75 -- KEPT

Interleaved whole-command runs (`ab2.txt` to `ab5.txt`), `real` s:

| config | n | runs | median |
|---|---|---|---|
| 6 w, ratio 3.5 (old default) | 13 | 10.36-10.84, one 11.68 | **10.59** |
| 5 w, 3.5 | 2 | 10.68, 10.73 | 10.71 |
| 6 w, 3.75 | 3 | 10.15, 10.62, 10.16 | 10.16 |
| 7 w, 3.75 | 3 | 10.07, 11.38, 10.27 | 10.27 |
| **8 w, 3.75 (new default)** | 6 | 10.07, 10.19, 10.17, 10.15, 10.17, 10.65 | **10.17** |
| 8 w, 4 | 11 | 10.09-10.61 | 10.21 |

* With 6 w / 3.5 the CPU lane is the tail: GPU lane done at 9.5-9.6 s, CPU lane at 10.0-10.2 s.
* With 8 w / 3.75 the GPU lane is the tail by 0.1-0.4 s. It ends ~0.5 s after the text side.
* `real` is about acoustic done + 0.4 s.

g and c (R0 = GPU-only 161.4-163.5 audio-s/s; g now uses the GPU lane's own span):

| config | CPU-lane audio | g | c | g + c |
|---|---|---|---|---|
| 6 w, 3.5 | 22.1 % | 0.91-0.94 | 0.25 | 1.16-1.20 |
| **8 w, 3.75** | 21.0 % | 0.93-0.94 | 0.25-0.26 | 1.18-1.20 |

The lane still delivers c ~0.25. The gain comes from balancing the two lanes (0.4-0.5 s less
idle tail), not from a faster lane.

Standalone lane, c4_10s ms (c1_fox in brackets), Accelerate default, diag on (`d_*_w8.txt`):

| workers | standalone | + GPU | + text | + both |
|---|---|---|---|---|
| 6 (old) | 158.7 (74.4) | 188.5 (88.4) | 230.7 (126.5) | 276.6 (155.9) |
| 8 (new) | 135.8 (66.9) | 167.9 (81.0) | 203.0 (113.5) | 247.2 (142.3) |

In the command the lane delivers 0.25 x R0 ~ 41 audio-s/s. Standalone, 8 workers would give
12.5 s / 0.136 s = 92 audio-s/s, so the lane is 2.3x slower in the command. With 6 workers the
ratio is 1.95x.

Protocol runs (`SKIP_BUILD=1 PHASES=cold REPS=3 SKIP_CACHEWARM=1 ... bench/run_rust.sh`,
`session_g5`), `real` s:

| tag | runs | median |
|---|---|---|
| `-cpu3` (new default) | 10.55, 10.26, 10.82 | 10.55 |
| `-cpu3-gpuonly` | 11.83, 11.92, 12.51 | 11.92 |
| `-cpu3-old` (6 w, 3.5) | 10.64, 11.37, 12.01 | 11.37 |
| `-cpu3b` (new default, after `-old`) | 10.17, 10.09, 10.48 | 10.17 |

The last run in each block was slower, and the `-old` block had 80-84 s user time against 73-74
in its first run, so the machine was busier. The interleaved table above is the fairer
comparison.

### C5.6 int8 lane (`KOKORO_CPU_PRECISION=int8|int16x8`, opt-in) -- FAILS the quality bar

Design:
* Quantisation is in the transform domain (Winograd F(6,3) planes, FFT32 Gauss planes), per
  (plane, output channel) for the weights and per (plane, tile row) for the activations. Each
  scale must factor out of the sum over input channels, which in the transform domain is
  exactly the per-plane GEMM.
* The direct domain was not used because the transforms are f32 linear maps. Quantising before
  them would put each plane's error through the inverse transform's gain.
* No mixed f32 x int product exists on M4 Pro. `sysctl` lists SME2, SME_I8I32, SME_I16I32,
  SME_F16F32 and SME_B16F32, with no SME2p1 and no F16F16. SMOPA, SUMOPA and USMOPA are all
  int x int. So both sides are quantised:
  * int8: 4-way SMOPA.
  * int16 x int8: the weights are widened to i16 for the 2-way SMOPA.
* i32 accumulates in ZA, f32 rescales in the epilogue, and the f32 SME inverse follows.

Kernel: `sme::kernel_planes_int` (added). Its test `kernel_planes_int_exact` is bit-exact
against an i64 reference.

Raw rate (`examples/probe_c5.rs rate`, 47 planes, M = 64; total G op/s at 1 / 2 / 4 / 8
threads):

| C | f32 FMOPA | i8 SMOPA | i16 SMOPA |
|---|---|---|---|
| 128 | 961* / 1694 / 3006 / 3338 | 3561 / 3639 / 4308 / 7653 | 1889 / 2626 / 3132 / 3950 |
| 256 | 1692 / 2797 / 2727 / 2561 | 3679 / 6137 / 7017 / 7993 | 1941 / 3447 / 3725 / 3589 |

\* The first configuration run; probably warm-up.

* **i8 is 2.1-2.2x f32 per SME unit**, which confirms the 2x. i16 runs at the f32 rate.
* **One SME unit per P cluster, confirmed.**
  * Two i8 threads on the same cluster give 3639 G op/s, the same as one thread (3561).
  * One f32 thread on each cluster (2797) equals two on each (2727).
  * One thread per cluster saturates its unit with this kernel.

Quality (`examples/quality_c5.rs`, all 8 fixtures, the fixtures' noise, against the f32 default
CPU path; `quality_int.txt`; worst fixture):

| mode | mel median dB | rel L2 | max abs | SNR |
|---|---|---|---|---|
| f32 SME path (floor) | 0.0001 | 5.1e-6 | 4.3e-6 | 105.9 dB |
| int16 x int8 | **0.204** (0.074-0.204) | 2.7e-2 | 8.8e-2 | 31.4 dB |
| int8 | **0.399** (0.127-0.399) | 4.8e-2 | 1.4e-1 | 26.3 dB |

The bar was <= ~0.05 dB (f16 mode 0.021 dB; seed-to-seed 0.544 dB). **Both fail**, so int8 was
not integrated for speed and its in-command speed was not measured. The quantise and dequantise
steps run as NEON inside the S step. It stays opt-in, documented as failing, and the default
path does not touch it.

### C5.7 Checks

* The default audio path is unchanged: the same Accelerate convs and the same arithmetic. Only
  the worker count and the lane split changed, and the lane's output does not depend on the
  worker count (`cpu_acoustic_is_deterministic`). The new knobs (GEMM / local SME tokens,
  lease, `KOKORO_CPU_PIPE=0`) are scheduling only.
* `tests/cpu_vocoder.rs` with `KOKORO_NO_SME=1`: audio rel L2 against upstream
  0.997-1.88e-5 on the 8 fixtures, and determinism passes.
* `sme::tests::kernel_planes_int_exact`: bit-exact against an i64 reference.
* `conv::tests::int_mixing_is_close_and_deterministic`: the same bits with 1 or 4 workers. On
  random data, rel L2 is 2.2e-2 / 8.6e-3 for int16 x int8 and 3.4e-2 / 1.2e-2 for int8 (k 3 /
  k 11).
* Lane assignment is still `lanes_for(tokens, ratio)`, a pure function of the job list. 8 w /
  3.75 puts 392 s of the 1867 s on the CPU lane, the same split in every run.
* Every new `unsafe` (inline asm in `kernel_planes_int`, the NEON quantise / dequantise in
  `int_mix`, `dlsym` / `thread_selfcounts`) has a SAFETY comment. The SME entry calls
  `require_sme2()`, and the int precisions fall back to f32 Accelerate when SME is absent.

* `heavy cargo test --release --workspace -- --test-threads=1`: all pass
  (`bench/out/c5/full_suite.txt`). This includes `cli_matches_upstream_chunks_and_durations`,
  `cpu_acoustic_is_deterministic` and the default-path upstream accuracy test.
* `--mode latency` also uses `--acoustic-cpu-workers` for the hybrid decoder's CPU branch, so it
  was re-measured (`session_g5/raw/latency-rust-c5lat-*`). Median of per-line medians: 8 w 31.2
  / 31.1 ms against 6 w 32.1 ms. No regression.

### C5.8 What failed / not verified

* The restructure (Experiment 1b) failed. No SME-restructured variant beats Accelerate inside
  the command:
  * pipeline, 1 token per cluster;
  * block-by-block with 1 or 2 SME threads per cluster;
  * 32-tile blocks;
  * GEMM tokens on the Accelerate path;
  * a P-core lease from the text side.
  The lane's in-command rate is c ~0.25 (from 0.25-0.26), not higher. The 4 % whole-command
  gain comes from re-balancing the lanes with more workers.
* The "<= 8 P cores in total" sizing rule did not hold. 8 lane workers beat 5 and 6.
* Memory stalls are inferred from cycles and instructions, not measured. Miss counters need
  `kpc` and root, which were not available.
* Measurement problems:
  * The first diagnosis runs were taken at load ~28 from other agents' builds and were
    discarded; the `_q` files are the clean reruns.
  * An early "local SME" run was really a 2-slot pipeline: `KOKORO_CPU_PIPE_SLOTS=1` is clamped
    to 2. It was discarded and `KOKORO_CPU_PIPE=0` was added.
  * One text-load run was discarded because the example binary was rebuilt under it.
  * The SME pipeline's GPU + text run had GHz_P 3.1, which is suspect.
* int8 and int16 x int8 miss the quality bar by 4-8x, so neither was integrated for speed.
  Their in-command speed and corpus-level mel distance were not measured. The NEON quantise /
  dequantise steps sit inside the S step and are not optimised.
* In the protocol runs the machine was busier late in each block, so the protocol medians are
  noisier than the interleaved A/B. The old default (6 w / 3.5) measured 10.59 s median this
  session against 10.0-10.1 s in round 4c. The standalone lane is unchanged (158.7 vs 157.5 ms),
  so the shift lies outside the lane. It was not chased.
