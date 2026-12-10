# Text-side performance log

Scope: ALBERT → bert_encoder → DurationEncoder (3 bi-LSTMs) → duration LSTM + proj → durations
→ alignment, plus the acoustic text encoder (3 convs + bi-LSTM). Machine: M4 Pro (8P + 4E,
16-core GPU, 48 GB), shared with two other engineers' GPU benchmarks and unrelated jobs.

**Noise warning.** The load average swung between 3 and 140 during this work, and the other
engineers ran GPU benchmarks at the same time as many of these measurements. GPU-dispatch-bound
code (per-step LSTMs) slowed down up to 10× under contention. Every number below is a median
of 5–9 reps (per-utterance) or of 3 corpus passes. Where a run overlapped a load spike I say so
and use the quiet run. Numbers within ~10% of each other should be treated as ties.

## How to reproduce

```
heavy cargo run --release -p kokoro-mlx --example bench_text_side -- <modes> --reps 7
heavy cargo run --release -p kokoro-mlx --example overlap_text_side -- 8 96     # pipeline vs vocoder
heavy cargo run --release -p kokoro-mlx --example accel_probe                   # BLAS / vForce probes
STAGES=1 ./target/release/examples/profile_text_cpu len200                      # CPU per-stage ms
heavy cargo test --release -p kokoro-mlx --test text_side -- --nocapture --test-threads=1
```

`bench_text_side` reports per-utterance latency for corpus chunks near T = 13, 30, 59, 100, 200, 302 and
505 tokens, then three passes over the whole 256-chunk corpus
(`bench/results/phonemes_torch_cpu_corpus_alice_ch1-3.jsonl`, af_heart, speed 1, 31,153 tokens).
Each pass forces every output (`en`/`asr` evaluated) and checks each chunk's durations against
upstream's.

Modes: `mlx` (TextSide::forward, GPU), `mlxb<B>` (TextSide::forward_batch, length-sorted padded
batches), `mlx-cpu` (the same MLX graph on MLX's CPU device), `cpu-host` / `cpu` (CpuTextSide,
without/with building the MLX en/asr arrays), `cpub<B>` (packed CPU batches), `cpuw<W>b<B>` (W
CPU worker threads).

## Baseline (previous engineer's MLX implementation, per-step LSTM graph)

Quiet machine, 17:40:

| T | 13 | 30 | 59 | 100 | 200 | 302 | 505 | corpus (256) |
|---|---|---|---|---|---|---|---|---|
| mlx (per-step LSTMs) | 6.9 ms | 8.9 | 12.5 | 19.4 | 36.2 | 51.5 | 87.2 | **6.37 s**, durations 256/256 exact |

About 70% of this was LSTM time steps: one small matmul per step, evaluated every 64 steps.

## Experiments

### 1. Accelerate primitives (accel_probe): what does the CPU give us?
- `cblas_sgemm` (new-LAPACK LP64 symbol `cblas_sgemm$NEWLAPACK`) on ALBERT shapes. One thread
  (one AMX unit) gives ~1.7 TFLOP/s. Multithreaded (Accelerate default) gives 2.1–2.3 TFLOP/s
  for M ≥ 512.
- A realistic sequence of 12 layers × (qkv, dense, ffn, ffn_out), 22 MB of weights re-read
  per layer:
  - M=13: 4.3 ms multithreaded, **2.8 ms single-threaded** (bandwidth bound)
  - M=200: **10.7 ms** multithreaded, 17.4 ms single
  - M=2048: 81 ms multithreaded (3.3 TFLOP/s, both clusters)
- ALBERT is about 130 MFLOP per token. On the CPU the whole corpus (4.1 TFLOP) therefore has a
  floor of about 1.3 s.
- LSTM recurrent step `[B,256]×[256,1024]`: B=1 takes 1.2–2.3 µs. B=4…16 takes ~5.5 µs (so
  0.35 µs per row at B=16), and B=64 takes 22 µs. A transposed formulation was 3–4× slower, and
  B separate GEMVs scale linearly. **Kept: row-major sgemm, M = active rows.**
- vForce: `vvtanhf` 0.6 ns/elem, `vvexpf` 0.36 ns/elem, libm tanhf 1.6 ns/elem.

### 2. CPU text side v0 (`text_cpu.rs`, Accelerate + plain Rust, packed batching)
The design is packed batching: utterances are concatenated along time with no padding anywhere.
- GEMMs run over all rows at once.
- Attention and convolutions (im2col) respect utterance boundaries.
- The LSTMs advance all rows in lockstep. The active set shrinks as rows end, and the reverse
  direction starts at each row's own last token, which matches `pack_padded_sequence`.

Result: correct on the first run. Durations matched on all 256 corpus chunks, and every fixture
stage was within ≤7e-6. But it was slow: T=200 took 57 ms and the corpus 9.0 s (cpu-host,
single utterances). Sequential per-stage profile at T=202 (ms):
`qkv 3.8 | attention 6.6 | dense 1.7 | LN 1.3 | ffn 3.9 | gelu 4.1 | ffn_out 3.7 | lstm in-proj 1.6 | lstm recurrence 7.5 | convs 1.6`.
Attention, GELU and the LSTM recurrences were single-threaded and dominated.

### 3. Intra-op parallelism with rayon
- Attention: one task per (utterance, head), and one `exp` call per head block instead of one
  per row. T=202 went 6.6 → 3.0 ms and T=512 35 → 10 ms. At T=12 it got **worse** (0.49 → 1.4 ms):
  waking rayon workers costs tens of µs per fork/join. **Kept, but only when Σlen² ≥ 64²;
  otherwise serial.**
- GELU in parallel chunks: T=202 4.1 → 1.7 ms. **Kept** for tensors > 128k elements.
- LayerNorm in parallel: T=202 1.26 → 2.26 ms, i.e. slower. **Rejected.** It stays serial
  because fork/join cost exceeds the work.
- Text encoder on its own thread, concurrent with ALBERT + duration path: **kept.**
- The two LSTM directions on two threads: **kept.** It roughly halves recurrence wall time.

### 4. LSTM cell nonlinearity
Measured split at T=202, all five LSTMs, per direction-step: sgemm 2.4 µs + cell 1.35 µs.
- vForce calls per gate block, original version: 7.5 ms total.
- Fused scalar cell using Cephes-style `exp`/`tanh` (`cpu_math.rs`): no change (7.8 ms). LLVM
  did not vectorise it.
- Explicit NEON (4 lanes) fused cell: cell 2.7 → 2.4 ms. This is a small win at B=1, where the
  sgemm dominates. In batch mode the cell is the larger part (16 rows × 1.2 µs vs a 5.5 µs
  sgemm). **Kept.**
- Accuracy: `exp` ≤0.99 ulp, `tanh` ≤1.24 ulp vs f64 over [-30, 30]. The NEON versions are
  bit-identical to the scalar ones (unit test `cpu_math::tests::accuracy`).
- Possible next step: remove the IEEE divisions (6 per 4 lanes) with `vrecpe` + Newton steps.
  Not tried; it would trade ~1 ulp.
- NEON `tanh`/`exp` also replaced vForce in GELU and softmax: neutral to slightly positive,
  kept for one consistent code path.

### 5. BLAS threading policy per GEMM
Tried switching Accelerate to single-threaded for GEMMs with M < 64 (`BLASSetThreading` per
call; probe 1 says small-M GEMMs run faster on one thread). The result was a tie at T=12/30
(within noise), and much worse at T=510: the AdaLN fc GEMMs with M=1 flip the global setting
back and forth. **Rejected.** The switch is left in `accel::BLAS_MULTI_MIN_ROWS` (default off).

### 6. CPU path after 2–5 (quiet window, 18:22)
| T | 13 | 30 | 59 | 100 | 200 | 302 | 505 | corpus |
|---|---|---|---|---|---|---|---|---|
| cpu-host (single utterances) | **4.9 ms** | 7.7 | 10.4 | 15.3 | 25.3 | 35.1 | 58.2 | 4.45 s |
| cpu (+ MLX en/asr arrays built + evaluated) | 4.9 | 7.7 | 12.5 | 15.6 | 26.3 | 36.0 | 59.2 | 4.69 s |
| cpub8 (packed batches of 8, length-sorted) | — | — | — | — | — | — | — | **3.02 s** |
| cpuw2b8 (2 workers × batches of 8) | — | — | — | — | — | — | — | **2.26 s** |
| cpuw4b8 | — | — | — | — | — | — | — | see 9 |

- The host→MLX conversion (`to_output`: gather into `[C, F]` + `Array::from_slice` + eval) costs
  ~0.25 s over the corpus, about 1 ms per chunk.
- Corpus durations were exact on 256/256 in every CPU mode.
- At small T (13–30 tokens) the CPU path is bounded by weight bandwidth. ALBERT re-reads 22 MB
  of weights per layer, ~264 MB per pass, so ~5 ms is close to its floor with fp32 weights.

### 7. Metal LSTM kernel for the MLX path (option b)
Adapted from the vocoder engineer's `predictor.shared` kernel (`f0n.rs`; their file was not
edited). The new kernel is batched and length-aware:
- One threadgroup per (direction, row), one thread per gate row, `h` in threadgroup memory.
- Zero-initialised output; steps at or beyond a row's length are never written.
- The reverse direction starts at each row's last token.

It now backs `nn::Lstm::forward` for all five text-side LSTMs (`nn::LSTM_METAL`, default on).
The per-step graph is still available as `Lstm::forward_steps`.

| T | 13 | 30 | 59 | 100 | 200 | 302 | 505 | corpus |
|---|---|---|---|---|---|---|---|---|
| mlx, per-step LSTMs (baseline) | 6.9 | 8.9 | 12.5 | 19.4 | 36.2 | 51.5 | 87.2 | 6.37 s |
| mlx, Metal LSTM kernel | **5.9** | 7.6 | 10.5 | 15.7 | **28.1** | 40.3 | **65.9** | 5.9–6.3 s |

This is a 20–25% win per utterance. The corpus total barely moves because the average chunk is
short (~120 tokens), where fixed per-call overhead dominates. Equivalence vs upstream is
unchanged (≤7.3e-6, durations exact).

Important side observation: under GPU contention from another process (the vocoder
engineer's bench), the per-step graph degraded 10× (T=200: 36 → 420–570 ms). The Metal-kernel
version degraded 1.5–2×. **Any GPU text side will slow down when it shares the GPU with the
vocoder in the real pipeline.**

### 8. MLX padded batches (`TextSide::forward_batch`, option "batched text side" on GPU)
- Padding plus the key mask is bit-exact: one row padded 302 → 512 tokens gives a 0.0
  difference (`mlx_batch_albert_drift`).
- Different batch shapes do pick different GEMM tilings, so batch vs single differs by up to
  1.2e-5 relative (len300, an LSTM-sensitive case). Typical is 2–3e-6, the same size as
  single-vs-upstream. Durations are exactly equal. The test tolerance is 2e-5 for this reason,
  and the s1.0 fixtures are additionally checked against upstream at 1e-4.
- Corpus throughput (Metal LSTMs): mlxb8 **3.1 s** (vs 5.9 single). mlxb16/32 runs were all
  under load; see 9.
- All of this costs GPU time that the vocoder needs.

### 9. MLX on the CPU device (option d)
`mlx-cpu`: T=13 16 ms, T=200 82 ms, T=505 227 ms, corpus 15 s. MLX's CPU backend pays graph and
dispatch overhead per LSTM step. **Rejected**; it is 3–4× slower than the hand-written CPU path.
(Custom Metal kernels are GPU-only, so this mode uses the per-step graph.)

(Quiet re-run of the per-step baseline, mlxb8/16/32 and cpuw4b8: see "Late re-runs" at the
end.)

### 10. The real question: overlap with GPU vocoding (`overlap_text_side`)
Whole pipeline on the first 96 corpus chunks: text side + F0N + decoder, audio copied to host.
Best-of-reps, because the GPU was shared with another engineer's bench and medians are
meaningless here:

| pipeline | 96 chunks |
|---|---|
| acoustic only (text side precomputed, the floor) | 6.66 s |
| seq-mlx: TextSide::forward then acoustic (what model.rs does today) | 8.89 s |
| seq-cpu: CpuTextSide::forward then acoustic, same thread | 8.63 s |
| **pipe-cpu: `CpuTextSide::spawn_pipeline` on a worker, max batch 8** | **6.77 s** |

- The pipelined CPU text side hides essentially all of its cost. The +0.1 s over the floor is
  the first chunk's text side plus queue start-up; the first audio chunk finished at
  160–220 ms, which is mostly the vocoder.
- Durations were exact for 96/96 chunks in every variant.
- The CPU worker did not measurably slow the GPU vocoder (pipe-cpu is within the noise of the
  floor).
- Extrapolated to all 256 chunks, today's sequential MLX text side adds ~6 s to the
  end-to-end time. The pipelined CPU text side adds ~0.1–0.3 s.

### Dead ends and things not done
- f16/bf16 anywhere: not attempted. Durations must match upstream bit-for-bit after rounding,
  and the margin to a .5 boundary is unknown per token.
- `compile` for the ALBERT layer: not measured. The GPU text side is no longer the recommended
  path, and contention dominates its cost.
- Column-splitting ALBERT GEMMs across rayon threads so each P-cluster's L2 keeps half the
  weights hot (probe 1): small gains at M=13 with multithreaded BLAS (4.3 → 3.2 ms). It was
  never better than single-threaded BLAS alone (2.8 ms) and worse at mid M. **Rejected.**
- Folding the style half of the DurationEncoder LSTM input (`s @ W[512:]`, constant per
  utterance) out of the per-token projection would save ~20% of those projections. Not done:
  it changes rounding order and the projections are not the bottleneck.

## Equivalence after the changes
`heavy cargo test --release -p kokoro-mlx --test text_side -- --nocapture --test-threads=1`
(all pass):

- `text_side_matches_upstream` (MLX path, now with the Metal LSTM kernel): worst relative L2
  per stage over 10 fixtures (5–510 phonemes, 5 voices, speeds 0.8/1.0/1.3):
  - bert_dur 4.5e-6, d_en 5.4e-6, d 6.9e-6, x 4.5e-6, logits 1.1e-6
  - duration 6.1e-6, t_en 3.5e-7, en 7.3e-6, asr 3.5e-7
  - pred_dur exact on 10/10
- `cpu_text_side_matches_upstream` (CPU path): worst over 10 fixtures:
  - bert_dur 4.3e-6, d_en 5.2e-6, d 6.5e-6, x 3.9e-6, logits 9.7e-7
  - duration 2.2e-6, t_en 5.9e-7, en 6.9e-6, asr 5.9e-7
  - pred_dur exact on 10/10
- `cpu_batch_matches_single`: all ten fixtures (7 … 512 tokens) in one shuffled packed batch.
  The result is **bit-identical** to single runs (0.0 difference; durations equal).
- `mlx_batch_matches_single`: the same ten in one padded MLX batch. Worst 1.16e-5 (len300;
  see 8), durations equal, s1.0 cases vs upstream ≤2.9e-6.
- `cpu_pipeline_in_order`: `spawn_pipeline` results equal `forward`, in order.
- Real corpus: durations equal upstream's on **256/256** chunks in every mode (mlx, mlx+Metal,
  mlxb*, mlx-cpu, cpu, cpub*, cpuw*). No chunk sits close enough to a .5 boundary to flip.

## Late re-runs (quiet window 18:33, load average ≈3, no other heavy jobs)

| mode | T=13 | 30 | 59 | 100 | 200 | 302 | 505 | corpus 256 (median of 3) |
|---|---|---|---|---|---|---|---|---|
| mlx, per-step LSTMs (baseline re-run) | 9.7 ms | 9.8 | 12.8 | 20.0 | 37.1 | 54.6 | 86.6 | 6.24 s |
| mlxb8, per-step LSTMs | — | — | — | — | — | — | — | 2.48 s |
| mlx, Metal LSTM (18:22 run) | 5.9 | 7.6 | 10.5 | 15.7 | 28.1 | 40.3 | 65.9 | 5.9–6.3 s |
| **mlxb8, Metal LSTM** | 5.6 | 7.4 | 10.3 | 15.5 | 28.2 | 40.2 | 65.7 | **2.03 s** |
| mlxb32, Metal LSTM | — | — | — | — | — | — | — | 2.29 s |
| cpu-host (18:22 run) | **4.9** | 7.7 | 10.4 | 15.3 | **25.3** | **35.1** | **58.2** | 4.45 s |
| cpub8 (18:22 run) | — | — | — | — | — | — | — | 3.02 s |
| cpub32 | — | — | — | — | — | — | — | 2.57 s |
| cpuw2b8 (18:22 run) | — | — | — | — | — | — | — | 2.26 s |
| **cpuw4b8** | — | — | — | — | — | — | — | **1.98 s** |
| mlx-cpu (MLX CPU device) | 16.5 | 22.4 | 31.7 | 47.0 | 87.0 | 129.7 | 214.0 | 14.8 s |

(In batch/worker modes the per-length columns are single-utterance calls and repeat the
corresponding single mode.) Durations were exact on 256/256 in every row.

Throughput vs batch size on the CPU, from the runs above: packed batches go B=1 4.45 s →
B=8 3.02 s → B=32 2.57 s. Two workers × B=8 gives 2.26 s, and four workers × B=8 gives 1.98 s.
On the GPU, B=1 5.9 s → B=8 2.03 s → B=32 2.29 s; past B≈8 the padding and the longer LSTM
lockstep stop paying off.

## Conclusions

1. **Raw corpus throughput.** The best standalone text side is now ~2.0 s, a 3.1× win over
   6.24 s. That holds both for GPU batched (mlxb8 + Metal LSTMs) and for CPU with 4 workers.
   The ALBERT FLOP count (4.1 TFLOP for the corpus) puts a ~1.3 s floor on the CPU at fp32
   (~0.7 s on the GPU at peak), so "1 s standalone" is not reachable without lower precision.
   Lower precision is excluded here because durations must match upstream exactly.
2. **What matters end to end is overlap.** On a worker thread the CPU text side costs
   ~0.1–0.3 s of wall time for the corpus instead of ~6 s (experiment 10). It uses no GPU
   time, so the vocoder keeps the whole GPU. A GPU text side, even batched, serialises with
   the vocoder on the same GPU and slows down under contention.
3. **Recommendation for the integrator:** `CpuTextSide::spawn_pipeline(jobs, 8, 2)` feeding the
   MLX thread, which calls `CpuTextOut::to_output()` then the acoustic side. Keep
   `TextSide::forward` (now with Metal LSTMs, 20–25% faster per utterance) as the reference
   and fallback.
4. **Short sentence.** CPU 4.9 ms at 13 tokens and 7.7 ms at 30 tokens; GPU+Metal 5.6–5.9 ms
   and 7.4–7.6 ms. Below ~5 ms both paths are weight-bandwidth bound (~300 MB of fp32 weights
   streamed per pass). On a shared GPU only the CPU number holds up.

## What to try next
- Remove IEEE divisions from the NEON LSTM cell (`vrecpe` + 2 Newton steps) and fuse the
  input-projection add for B > 1. In packed-batch mode the cell is now the larger part of each
  step.
- Pin the worker's QoS (`pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED)`) so the text
  worker stays on P-cores while the MLX thread is busy.
- Use length-sorted batches inside the pipeline. This needs reordering on the consumer side,
  which is cheap because results are tiny compared with audio. It brings cpub B=8 closer to
  the cpuw numbers.
- For long single utterances (T > 300) the GPU+Metal path is within 10–15% of the CPU path. A
  hybrid (ALBERT on GPU while idle, LSTMs on CPU) is possible but only pays off when the GPU
  is idle, which it is not in the pipeline.

## Integration (CLI scheduler)
Recommendation 3 is what the CLI now does, with packed batches issued longest first and frame
expansion done on the worker (`crates/kokoro-cli/src/engine.rs`). On the whole corpus the worker
is busy 4.1 s (sharing the CPU with two MLX threads). It finishes 0.7 s before the GPU, and the
acoustic threads waited for it 0.001 s in total. QoS `utility` and 2 workers × B=16 were ties.
See `bench/RESULTS.md`.

## Round 4: SME kernels and a P-core team for the CPU text side

Scope: `text_cpu.rs` (the SME back end, `predictor_sme`), new `sme.rs` (SME2 FMOPA GEMM in inline
asm), new `cpu_team.rs` (fork/join team, barrier, cluster-affine work claiming), `cpu_math.rs`
(`gelu_slice`, faster `exp_slice`), probes in `examples/text_r4_probe.rs`, diagnostics in
`examples/profile_text_cpu.rs`. The Accelerate path is unchanged and is still used when SME2
is missing or `KOKORO_NO_SME=1`. Timings: `bench/excl.sh heavy target/release/examples/bench_text_side
cpu-host cpub8 cpuw2b8 --reps 5`, A/B against `bench/out/baseline_bin/bench_text_side` in the same
session. The machine was shared with other agents, so single runs carry ~3–5% noise.

### Final A/B (same session, back to back; medians in ms, corpus in s)

| mode | T=13 | 30 | 59 | 100 | 200 | 302 | 505 | corpus |
|---|---|---|---|---|---|---|---|---|
| cpu-host baseline | 4.77 | 7.29 | 10.13 | 15.15 | 25.29 | 34.69 | 58.03 | 4.433 |
| cpu-host round 4 | 1.88 | 3.02 | 5.19 | 8.36 | 15.42 | 22.79 | 39.95 | 2.543 |
| speed-up | 2.54× | 2.41× | 1.95× | 1.81× | 1.64× | 1.52× | 1.45× | 1.74× |
| cpub8 baseline | 4.81 | 7.33 | 10.23 | 15.11 | 25.67 | 35.26 | 58.32 | 2.888 |
| cpub8 round 4 | 1.90 | 3.10 | 5.24 | 8.61 | 15.75 | 22.98 | 40.49 | 2.042 |
| speed-up | 2.53× | 2.36× | 1.95× | 1.75× | 1.63× | 1.53× | 1.44× | 1.41× |
| cpuw2b8 baseline | 4.87 | 7.17 | 10.24 | 15.31 | 25.59 | 35.67 | 58.13 | 2.199 |
| cpuw2b8 round 4 | 1.90 | 3.07 | 5.26 | 8.59 | 15.59 | 22.92 | 40.55 | 1.723 |
| speed-up | 2.56× | 2.34× | 1.95× | 1.78× | 1.64× | 1.56× | 1.43× | 1.28× |

Durations exact on 256/256 corpus chunks in every mode and run of this round. `cargo test
--release -p kokoro-mlx --test text_side -- --test-threads=1`: 6 passed, 1 ignored (as before);
worst rel L2 per stage over the 10 fixtures: bert_dur 3.9e-6, d_en 4.6e-6, d 3.7e-6, x 2.4e-6,
duration_logits 7.0e-7, duration 2.3e-6, t_en 5.9e-7, en 3.7e-6, asr 5.9e-7; durations exact
10/10; batch vs single 0.0. The same three CPU tests pass with `KOKORO_NO_SME=1`.

Short-sentence end to end (`latency_breakdown --reps 5`, corpus_short): median total 34.9 ms
(p95 51.6), CPU text side 5.3 ms median per line. The task brief's baseline was 41.5 ms total and
~12 ms text side; the acoustic side is other agents' work, so the total is not attributable to
this round alone.

The 2× goal is met for T ≤ 59 and missed for long utterances and corpus throughput. Why, below.

### Experiments (in order)

1. **Probe: is the CPU GEMM SME bound?** (`text_r4_probe split`) M=13 ALBERT-sized sgemms:
   Accelerate on one thread 3.14 ms per 12 layers' qkv+dense+ffn; split by output columns over
   2 threads that land on different P clusters, 0.92 ms. Each P cluster has its own SME unit and
   its own 16 MB L2. Accelerate's own threading does not use the second cluster for these shapes.
   macOS has no affinity API: threads of one process are co-located on one cluster unless there
   are more busy threads than it has cores, so placement has to be forced by team size.
2. **Own SME2 kernel** (`sme.rs`): FMOPA fp32, 16×64 output tile (za0–3), k unrolled ×2,
   bias by a rank-1 FMOPA, row/column predicated stores, the block loop inside the asm. About
   2.0 TFLOP/s per cluster with L2-resident B vs ~1.65 for Accelerate on the same shapes.
   Results are bit-identical to a sequential fp32 FMA chain (unit test), so batch and single
   stay bit-identical. Two pitfalls: `smstart`/`smstop` zero the vector registers, so the asm
   clobbers v0–v31 and p0–p15 (NaN timings before that); and a naive pack of A was 92 µs at
   K=2048 (55 µs with the kk-outer loop order).
3. **Team of threads + SME GEMMs, team 2** (first full version): T=505 53.4 ms, corpus cpu-host
   3.80 s, cpub8 2.72 s, cpuw2b8 3.51 s (two workers × 2 members oversubscribed and spun).
   Added a process-wide P-core budget (`hw.perflevel0.physicalcpu`) shared by concurrent teams.
4. **Dynamic, cluster-affine panel claiming** (members on P0 claim from one end, P1 from the
   other): keeps each cluster's share of the 28 MB ALBERT weights mostly in its own L2 across
   the 12 layer applications. Dynamic tiles over Accelerate calls were worse (probe `affine`).
5. **Team size.** team 4 vs 6 (corpus s, cpu-host / cpub8 / cpuw2b8): 2.80/2.19/1.75 vs
   2.58/2.17/1.92; T=505 47.0 vs 41.9 ms. Larger teams force members onto both clusters.
6. **Barrier.** Sleeping on a condvar after 40 µs of spinning made LN/pack and AdaLN phases
   slower (wake-ups 50–600 µs; AdaLN 1.1–2.4 ms per utterance). Now: spin 50 µs, then
   `yield_now` up to 50 ms, then sleep. Kept.
7. **E-core stragglers.** Members that the scheduler puts on the E cluster finished their GEMM
   panels long after the rest. They now skip `par_for` work entirely (member 0 always works).
8. **GELU** in the sigmoid form `x / (1 + exp(-2u))` (identical to `0.5 x (1 + tanh u)`):
   0.46 vs 0.96 ns/elem; `exp_slice` with 8-wide chunks 0.34 ns/elem (was 0.68 with a
   `step_by` loop). Applied on each FFN panel right after it is computed (still in cache).
9. **LSTM directions on separate clusters** (`Member::par_two`): when both directions ran on
   one cluster they shared its SME and each step took ~2× longer. A member claims the direction
   of its own cluster; any member may take a leftover after 30 µs. LSTM at T=200 3.6 → 2.2 ms.
   Diagnostics confirm the split (direction 0 on P0, 1 on P1). In-situ step 3.6 µs
   (Accelerate GEMV [1,256]×[256,1024] 2.7 µs + NEON cell 0.7 µs). The GEMV is L2-bandwidth
   bound; a 1-row FMOPA step is 8.0 µs, worse. fp16/bf16 recurrent weights would halve the
   traffic but cost ~3e-4 rel error on the gates, over the 1e-4 budget, so not tried.
10. **Attention on SME**: per (utterance, head, 128-query chunk) task: Q pre-scaled by 0.125
    (exact), S = Q K^T with column stores, column softmax on NEON (16 rows per lane group),
    P V. V copied contiguous first (no measurable change, kept for simpler addressing). Single
    task: len 512 × 128 rows 49.6 µs, 57% of it the softmax (0.43 ns/score). In the team at
    T=510 the same tasks average 70–72 µs (4 cores share one SME unit), 576 tasks 41 ms
    summed, phase 9.3 ms over 6 members.
11. **Softmax normalisation folded into P V** (scale the 64-wide output rows by 1/sum instead of
    every probability): softmax 0.43 → 0.38 ns/score, attention phase 9.3 → 9.1 ms at T=510.
    Rounding moves by ~1 ulp; tests unchanged. Kept.
12. **Fair share between concurrent callers** (`cpu_team::reserve`): with two workers the first
    took 6 members and left 2 to the second. Now, while more than one caller was active in the
    last 250 ms, each gets budget / callers. Team size does not change results (every output
    element is computed by one kernel call over the full K; attention per row is independent of
    chunking).
13. **Default team 8** (= the P-core budget; was 2). Team 6 vs 8 with fair share, corpus
    cpu-host 2.56/2.51 s, cpub8 2.17/2.06 s, cpuw2b8 1.74/1.72 s; T=505 42.1/39.9 ms.

### Where the time goes now (T=510, sequential profile, team 6, ms)

qkv 5.9, attention 9.1–9.3, dense 2.0–2.2, layer norms 1.1, ffn 7.2, ffn_out 5.3, LSTMs 9.1–9.3
(4 × 510 steps × 3.6 µs), text encoder convs 4.4 + LSTM 3.6 on its own thread (overlapped in
real runs). The four ALBERT GEMMs run at ~3.7–4.2 TFLOP/s, close to the two SME units' peak.
At T=12, ALBERT is weight-bandwidth bound: 28 MB of fp32 weights per layer application, qkv
21 µs per application ≈ L2→SME bandwidth of both clusters.

### Why 2× is not reached for long inputs and corpus throughput
- ALBERT GEMMs are already near the two SME units' fp32 peak; the corpus needs 4.1 TFLOP.
- LSTM steps are sequential and bound by the L2 bandwidth for 1 MB of fp32 recurrent weights
  per step and direction; 4 LSTMs × T steps × 3.6 µs is a floor without lower precision.
- Attention is limited by SME sharing within a cluster (task time +45% in the team).
- Corpus modes add scheduling: two workers split 8 P cores; the scheduler's placement cannot
  be pinned.

### Not tried / open
- A persistent team (threads are spawned per call; ~tens of µs per member, matters only at
  T ≲ 30).
- Giving the E cluster's SME a static share of GEMM panels.
- `vrecpe` + Newton in the LSTM cell (0.7 µs of the 3.6 µs step).
- Pre-packing K^T and V once per (utterance, head) instead of per 128-row chunk.

### Workspace tests at the end of round 4
`heavy cargo test --release --workspace --no-fail-fast -- --test-threads=1`: everything passes
except `kokoro-cli` `cli_matches_upstream_chunks_and_durations` at its "scheduling does not change
the output" check (`--acoustic-threads 1 --order input --text-batch 1` gives a different WAV).
It fails the same way with `KOKORO_NO_SME=1` and with the round-3 `text_cpu.rs`/`cpu_math.rs`
swapped back in, so the cause is outside the text side (the acoustic files were being changed by
other agents at the time). Durations and chunking in that test pass.

## Round 4b: lockstep LSTMs on SME + NEON, attention and FFN scheduling, a pooled team

Scope: `text_cpu.rs`, `cpu_math.rs`, `sme.rs`, `cpu_team.rs`; probes in
`examples/text_r4b_probe.rs`, diagnostics in `examples/profile_text_cpu.rs`. The Accelerate path
(no SME2, or `KOKORO_NO_SME=1`) is unchanged. Timings: `bench/excl.sh heavy
target/release/examples/bench_text_side cpu-host cpub8 cpuw2b8 --reps 5` (medians in ms, corpus
in s). The machine was shared (a CPU-vocoder agent benchmarked in the same hours), so single
runs carry ~2–5% noise. Goal: 2× vs the round-4 baseline column on every row.

### Final A/B (same session, back to back)

"baseline" is `bench/out/baseline_bin/bench_text_side` re-run right before "after"; "before" is
the end of round 4 (table above).

| mode | T=13 | 30 | 59 | 100 | 200 | 302 | 505 | corpus |
|---|---|---|---|---|---|---|---|---|
| cpu-host baseline | 4.76 | 7.29 | 10.12 | 15.15 | 25.48 | 34.90 | 57.87 | 4.455 |
| cpu-host before (round 4) | 1.88 | 3.02 | 5.19 | 8.36 | 15.42 | 22.79 | 39.95 | 2.543 |
| cpu-host after | 1.69 | 2.75 | 4.46 | 7.29 | 13.64 | 19.77 | 34.00 | 2.203 |
| speed-up vs baseline | 2.82× | 2.65× | 2.27× | 2.08× | 1.87× | 1.77× | 1.70× | 2.02× |
| cpub8 baseline | 4.84 | 7.55 | 10.36 | 15.24 | 25.78 | 35.29 | 58.64 | 2.887 |
| cpub8 before | 1.90 | 3.10 | 5.24 | 8.61 | 15.75 | 22.98 | 40.49 | 2.042 |
| cpub8 after | 1.69 | 2.67 | 4.47 | 7.37 | 13.75 | 20.14 | 34.43 | 1.812 |
| speed-up | 2.86× | 2.83× | 2.32× | 2.07× | 1.87× | 1.75× | 1.70× | 1.59× |
| cpuw2b8 baseline | 4.84 | 7.44 | 10.33 | 15.73 | 26.13 | 37.34 | 60.65 | 2.236 |
| cpuw2b8 before | 1.90 | 3.07 | 5.26 | 8.59 | 15.59 | 22.92 | 40.55 | 1.723 |
| cpuw2b8 after | 1.76 | 2.76 | 4.56 | 7.43 | 13.85 | 20.46 | 34.29 | 1.647 |
| speed-up | 2.75× | 2.70× | 2.27× | 2.12× | 1.89× | 1.83× | 1.77× | 1.36× |

A second run right after: cpu-host 1.68 / 2.63 / 4.38 / 7.24 / 13.55 / 19.71 / 33.72, corpus
2.203; cpub8 corpus 1.832; cpuw2b8 corpus 1.659.

Goals met: cpu-host T ≤ 100, and cpu-host corpus at the goal (2.203 s vs 2.2; 2.02× the
same-session baseline). Missed: cpu-host T=200 (13.6 vs 12.6), T=302 (19.8 vs 17.3), T=505
(34.0 vs 29.0); corpus cpub8 (1.81 vs 1.44) and cpuw2b8 (1.65 vs 1.10). Why, below.

Exactness: durations exact on 256/256 corpus chunks in every mode and run of this round.
`cargo test --release -p kokoro-mlx --test text_side -- --test-threads=1`: 6 passed, 1 ignored
(as before); worst rel L2 per stage unchanged from round 4 to the digit (bert_dur 3.9e-6, d_en
4.6e-6, d 3.7e-6, x 2.4e-6, duration_logits 7.0e-7, duration 2.3e-6, t_en 5.9e-7, en 3.7e-6,
asr 5.9e-7): the arithmetic per output element did not change. Durations exact 10/10, batch vs
single 0.0 (repeated 10× to stress the lockstep synchronisation). Lib tests 34 passed. With
`KOKORO_NO_SME=1`: the three CPU text-side tests and the lib tests pass.

### Experiments (in order)

1. **Probes** (`text_r4b_probe`). SME FMOPA: 1.84 TFLOP/s on one thread, 3.87 on two threads
   on the two P clusters, ~4.2 with a third thread on the E cluster (+0.3); a cluster's SME
   rate is the same whether 1 or 4 of its cores issue. Threads with background QoS still ran
   on P cores, so the E cluster cannot be targeted. One LSTM direction (W_hh 1 MB): SME
   FMLA-GEMV 2.6 µs per step from L2 (~400 GB/s); NEON on 8 threads with 128 KB slices
   1.33 µs (L1-resident) but 2.82 µs on 4 threads. A P cluster's L2 serves the SME unit and 3
   NEON cores at ~630 GB/s together. `smstart`/`smstop` + setup ≈ 75 ns per kernel call.
   Team barrier 0.81 µs (8 members), `sync` 0.29 µs.
2. **LSTM, 8-way NEON lockstep, directions one after the other** (L1-resident slices): T=100
   1.99 → 1.64 ms per LSTM, but T=510 11.3 ms, worse: two of the eight members usually land on
   E cores, so six members had 170 KB each (out of L1). Rejected.
3. **LSTM, both directions at once, NEON only, 32 groups**: 4.1 µs per step pair (L2 bound).
   Rejected.
4. **LSTM hybrid (kept)**: direction d on P cluster d's members; the cluster's lowest member
   runs the last `s` of the 16 gate groups on the SME unit (`sme::gemv_tail`: FMLA vgx4 into
   ZA, computed branch into an unrolled body, for one row; FMOPA on a grouped copy of W_hh for
   several rows), the others split the remaining groups on NEON
   (`cpu_math::neon::gemm_rows_x64`, one FMA chain from 0, the same bits as the SME kernels)
   plus the SME groups' cells (`lstm_cell16`). `s` comes from a small cost model (S sweep at
   T=100: 16 → 3.5 µs, 12 → 2.75, 10 → 2.42–2.5, 8 → 3.0, 0 → 3.1; override
   `KOKORO_LSTM_S`). Synchronisation: per-member step counters (`Member::sync_with`, only the
   members sharing a direction), `post`/`wait_post` for the SME groups' gates, an `epoch` every
   64 steps that re-reads where the members run and re-plans. Members on E get nothing. Step
   pair 3.9 → 2.4–2.6 µs; batch of 8 rows 17.3 → 10.9 µs per step. Bug found on the way: a
   member with no work ran ahead through `epoch` and overwrote its published cluster before the
   others had read it (different plans → `cpu_batch_matches_single` failed at len510); fixed
   with two slots by epoch parity. Bench after: cpu-host T=505 40.7 → 37.0, corpus 2.57 → 2.35.
5. **Attention: K^T / V packed once per (utterance, head)** in a phase of its own (one task
   per 64-key panel), shared by the query chunks: T=510 attention 7.17 → 6.59 ms; T=200 tie.
   Kept.
6. **FFN GELU interleaved with the SME panels** (`ffn_task`: S0..S3, then G0 S4 G1 S5 ..., a
   panel's GELU four tasks after it, waiting on a per-panel ready flag). Running GELU right
   after each panel, a cluster's members fell into step (all on the SME unit, then all on
   NEON with the unit idle). T=510 FFN 6.90 → 5.56 ms (no-GELU floor 5.63); GELU tasks queued
   after all SME tasks: 6.48. Batch of 8: 10.83 → 8.71. Kept.
7. **Attention desync**: a head's first query chunk has 32/64/96/128 rows by head, so equal
   tasks no longer keep a cluster's members in step: QK^T 16 → 10 µs and P V 15 → 9 µs per
   task; attention 6.59 → 5.85–5.92 ms at T=510. End to end within noise; kept.
8. **Expanding to frames** (`expand_host` + MLX arrays): 0.33 + 0.41 ms at T=510, ~1% of the
   forward. Not pursued.
9. **Hybrid GEMM: one SME issuer per cluster, NEON 16×64 tiles on the other cores**
   (cluster token, unit-granular claims, NEON tile kernel with K chunks of 128 kept in L1, bit
   identical to the SME kernel; 122 GFLOP/s per P core, SME tile 0.91 µs). Synthetic team GEMM
   (`teamgemm`, team 8, 2 NEON helpers per cluster): +6–27% (e.g. 510×768×2304 3.56 → 4.04
   TFLOP/s); with 3 helpers the SME unit slowed (0.95 → 1.15 µs per tile) and the gain went.
   In the pipeline nothing: T=510 qkv 5.91 → 6.12 ms, ffn_out 5.37 → 5.18; in situ the SME tile
   took 2.1 µs and the NEON tile 21.8 µs (the 22 MB of ALBERT weights do not stay in the two
   L2s next to the activations, and the extra traffic slows everyone). End to end a tie.
   Rejected, code removed.
10. **Two workers, larger budget** (8/10/12 members shared by the two teams): cpuw2b8 corpus
    1.75/1.67/1.67/1.69 s, noise. The fair share (4 + 4) stays.
11. **`exp4` scaling by exponent add** (`y` bits + `n << 23` instead of building `2^n` and
    multiplying; on the clamped range the result is always normal, so the bits are the same —
    unit test against the scalar `exp`) and `exp4_nonpos` without the upper clamp for the
    softmax (`s - max <= 0`): softmax 26.5 → 24.5 µs per attention task. Bit-identical; kept
    (also speeds up GELU, sigmoid and the LSTM cells slightly).
12. **No diagnostics in production**: the per-`par_for` `CLAIMS` atomics only count while
    `cpu_team::DIAG` is on (`profile_stages`); the barrier reads the clock only after 64 spins;
    per-step timers only under `profile_stages`.
13. **Persistent team** (`cpu_team::run` now hands members to pooled threads that spin 200 µs
    after a call and then park; panics still reach the caller after every member stopped;
    tests `run_reuses_workers_and_covers_tasks`, `worker_panic_reaches_caller`): `run(8)` +
    one barrier 106 → 30 µs back to back, 69 µs after 2 ms idle. T=13 1.80 → 1.69 ms, corpus
    cpu-host 2.23 → 2.20 s. Kept.
14. **E-cluster members**: letting members on E claim tasks while more than 16 are left in
    their half: attention 5.92 → 5.55 ms at T=510, FFN 5.52 → 5.87 (worse), GEMMs unchanged.
    Now only the attention phase uses it (`Member::par_for_e`): T=505 34.2 → 33.9, T=302 19.9
    → 19.7. Kept.

### Where the time goes now (T=510, sequential profile, ms)

qkv 5.9, attention 5.6 (softmax half of each task), dense 2.0, layer norms 1.0, FFN 5.5,
ffn_out 5.3, LSTMs 6.8–7.0 (4 × 510 steps × 2.5–2.6 µs + input projections 1.5), text encoder
4.4 + 3.8 on its own thread (overlapped; costs ~0.25 ms of the wall time).

### Why the long-input and batched rows miss 2×
- The four ALBERT GEMMs (~19 ms at T=505, ~57% of a batch of 8) run at 3.6–3.7 TFLOP/s, near
  the two SME units' fp32 peak; NEON help (experiment 9) does not survive in situ. fp16/bf16
  weights would halve the traffic but exceed the 1e-5 stage tolerance, so not tried.
- LSTM steps are sequential and bound by each cluster's L2 bandwidth for 1 MB of W_hh per step
  and direction (2.5 µs vs ~2.1 µs for 630 GB/s + cell + sync).
- The corpus modes are GEMM bound for the same reason; cpub8 gains less than cpu-host because
  batching already removed most of the per-call overheads this round attacked.

### Not done / open
- E-cluster SME share for GEMM panels (only attention uses the E cores).
- Text encoder conv packing and the F0/N LSTM copy: the text encoder is overlapped (~0.25 ms of
  wall time), the F0/N LSTM is outside these benchmarks.
